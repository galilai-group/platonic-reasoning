"""Visual question answering with no network trained on a pair: a decoder trained on text-only questions answers from
the mapped photo. VQAv2 questions on the Karpathy val and test images, scored by VQA accuracy.

    python -m scripts.vqa texts                                   # runs/gen-texts/coco.parquet (the captions, for vLLM)
    VIEWS_ENGINE=vllm runs/venv-vllm/bin/python -m platonic.generate vqa <shard> 16 file-coco   # 4 shards: 0-3
    python -m scripts.vqa textqa                                  # runs/gen-file-coco/vqa/*.pt -> data/vqa/textqa-coco.parquet
    python -m scripts.vqa feats <name> <text encoder>             # data/vqa/textqa-feats-<name>.pt (--features decoders)
    python -m scripts.vqa ours <name> <decoder ckpt> <encoder|-> [k ...]   # GPU -> runs/vqa/ours-<name>-k<k>.json
    python -m scripts.vqa prompts <none|nn|caption> [k ...]   # runs/vqa/prompts-<context>-k<k>.json
    python -m scripts.vqa score_llm <none|nn|caption>[@gptoss] [k ...]   # answers -> runs/vqa/llm-<context>-k<k>.json
    python -m scripts.vqa oracle <name> <decoder ckpt> <encoder>   # the decoder reading each photo's own first caption
    python -m scripts.vqa table                                   # data/vqa.csv
"""

import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT, VQA = ROOT / "runs/vqa", ROOT / "data/vqa"
DOM, TEXT = "coco-karpathy-gl7", "coco-karpathy"
KS = (10, 30, 100, 300, 1000, 3000, 10000, 30000, 82783)
ANSWER = ('Answer in one to three words, in lower case, as in a visual question answering dataset: "yes" or "no", a '
          "number in digits, a color, an object, an activity or a place. Reply with the answer only.")  # fmt: skip


# the official VQA answer normalization (github.com/GT-Vision-Lab/VQA, vqaEval.py)
_CONTRACTIONS = {"aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've", "couldnt": "couldn't",
                 "didnt": "didn't", "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't", "hasnt": "hasn't",
                 "havent": "haven't", "hed": "he'd", "hes": "he's", "howd": "how'd", "howll": "how'll", "hows": "how's",
                 "Id": "I'd", "Im": "I'm", "Ive": "I've", "isnt": "isn't", "itd": "it'd", "itll": "it'll", "lets": "let's",
                 "mightnt": "mightn't", "mightve": "might've", "mustnt": "mustn't", "mustve": "must've",
                 "neednt": "needn't", "oclock": "o'clock", "shant": "shan't", "shed": "she'd", "shes": "she's",
                 "shouldve": "should've", "shouldnt": "shouldn't", "somebodys": "somebody's", "someones": "someone's",
                 "somethings": "something's", "thats": "that's", "thered": "there'd", "theres": "there's",
                 "theyd": "they'd", "theyll": "they'll", "theyre": "they're", "theyve": "they've", "wasnt": "wasn't",
                 "wed": "we'd", "weve": "we've", "werent": "weren't", "whats": "what's", "whens": "when's",
                 "wheres": "where's", "whos": "who's", "whove": "who've", "whys": "why's", "wont": "won't",
                 "wouldve": "would've", "wouldnt": "wouldn't", "yall": "y'all", "youd": "you'd", "youll": "you'll",
                 "youre": "you're", "youve": "you've"}  # fmt: skip
_NUMBERS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
            "seven": "7", "eight": "8", "nine": "9", "ten": "10"}  # fmt: skip
_PUNCT = [";", "/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@", "`", ",", "?", "!"]
_PERIOD, _COMMA = re.compile(r"(?!<=\d)(\.)(?!\d)"), re.compile(r"(\d)(,)(\d)")


def normalize(a):
    a = a.replace("\n", " ").replace("\t", " ").strip()
    out = a
    for p in _PUNCT:
        out = out.replace(p, "") if (p + " " in a or " " + p in a) or _COMMA.search(a) else out.replace(p, " ")
    out = _PERIOD.sub("", out)
    words = [_NUMBERS.get(w, w) for w in out.lower().split() if w not in ("a", "an", "the")]
    return " ".join(_CONTRACTIONS.get(w, w) for w in words)


def accuracy(pred, gts):
    """VQA accuracy of one answer against the ten human ones."""
    p, g = normalize(pred), [normalize(x) for x in gts]
    return sum(min(1.0, sum(x == p for j, x in enumerate(g) if j != i) / 3) for i in range(len(g))) / len(g)


def questions():
    """VQAv2 validation questions on the Karpathy val and test images, in our rows' order."""
    from platonic import domain

    rows = domain.pairs(DOM)
    img = {int(re.search(r"(\d+)\.jpg", p).group(1)): i for i, p in enumerate(rows.path)}
    q = {x["question_id"]: x for x in json.loads((VQA / "v2_OpenEnded_mscoco_val2014_questions.json").read_text())["questions"]}
    out = []
    for a in json.loads((VQA / "v2_mscoco_val2014_annotations.json").read_text())["annotations"]:
        if a["image_id"] in img:
            i = img[a["image_id"]]
            out.append({"qid": a["question_id"], "row": i, "split": "test" if rows.test.iloc[i] else "val",
                        "question": q[a["question_id"]]["question"], "answers": [x["answer"] for x in a["answers"]],
                        "type": a["answer_type"]})  # fmt: skip
    return pd.DataFrame(out).sort_values(["split", "row", "qid"]).reset_index(drop=True)


#: answers saying the caption does not tell, dropped
NONANSWER = re.compile(r"specified|unknown|unclear|not (mentioned|stated|given|visible)|cannot|can't|n/a|^some$|^none mentioned", re.I)


def textqa():
    """Parse every shard's generated ``Q: ... A: ...`` lines into (caption, question, answer) rows."""
    from platonic.generate import gen_dir, train_captions

    texts, rows = train_captions("file-coco"), []  # written by ``texts``
    for f in sorted(gen_dir("vqa", "file-coco").glob("*.pt")):
        for i, samples in torch.load(f).items():
            for s in samples:
                for line in s.splitlines():
                    m = re.match(r"\s*\d*[.)]?\s*Q:\s*(.+?\?)\s*A:\s*(.+?)\s*$", line)
                    if m and 0 < len(m[2].split()) <= 3 and not NONANSWER.search(m[2]):
                        rows.append({"text": texts[i], "question": m[1].strip(), "answer": m[2].strip().rstrip(".").lower()})
    d = pd.DataFrame(rows).drop_duplicates()
    yes, no = d[d.answer == "yes"], d[d.answer == "no"]  # "no" is about twice as frequent: balance
    more, fewer = (no, yes) if len(no) > len(yes) else (yes, no)
    d = pd.concat([d.drop(more.index), more.sample(len(fewer), random_state=0)])
    d = d.sample(frac=1, random_state=0).reset_index(drop=True)
    d["text_id"], uniq = pd.factorize(d.text)  # row of its text in textqa-coco-texts.parquet
    pd.DataFrame({"text": uniq}).to_parquet(VQA / "textqa-coco-texts.parquet")
    d.to_parquet(VQA / "textqa-coco.parquet")
    print(f"{len(d)} questions on {d.text.nunique()} captions; answers: {d.answer.value_counts().head(15).to_dict()}")


def feats(name, model, texts=None):
    """Embeddings of every distinct training text by a text encoder, for ``--features`` decoders."""
    from platonic.runs import resolve

    model = resolve(model)
    import platonic  # noqa: F401  (puts prh-proof's prh on the path)
    from prh import features

    src = Path(texts) if texts else VQA / "textqa-coco-texts.parquet"
    x = features.embed_texts(model, pd.read_parquet(src).text.tolist()).float()
    torch.save(x, src.parent / f"textqa-feats-{name}.pt")
    print(name, model, tuple(x.shape), "->", src.parent / f"textqa-feats-{name}.pt")


def texts():
    """COCO's training captions as a table for the vLLM environment."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from platonic.generate import train_captions

    Path("runs/gen-texts").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"text": train_captions("coco")}), "runs/gen-texts/coco.parquet")


def vlmdata():
    """data/domains/vqa/{val,test}.parquet for the VLMs, one row per question."""
    from platonic import domain

    q, rows = questions(), domain.pairs(DOM)
    d = ROOT / "data/domains/vqa"
    d.mkdir(parents=True, exist_ok=True)
    for s in ("val", "test"):
        t = q[q.split == s]
        pd.DataFrame({"path": rows.path.iloc[t.row].to_numpy(), "captions": list(t.answers), "question_id": t.qid.to_numpy(),
                      "question_type": t.type.to_numpy(), "prompt": [f"{x}\n{ANSWER}" for x in t.question]}).to_parquet(d / f"{s}.parquet")  # fmt: skip
        print(s, len(t), "questions", flush=True)


def __getattr__(name):
    """``_same``: platonic.maps.same_encoder, loaded on first use."""
    if name == "_same":
        from platonic.maps import same_encoder

        return same_encoder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _weight():
    """The anchored weight the COCO curve chose on validation."""
    return json.loads((ROOT / "runs/domains/curves.json").read_text())["photo"]["weight"]


def _maps(k, model):
    """The COCO curve's maps at k pairs (draw 0) into the text encoder's space."""
    from platonic import domain
    from platonic import levels as bundle
    from platonic.maps import mapper
    from platonic.maps import same_encoder as _same

    out = {}
    for mapping, _, _, family in bundle.LEVELS["photo"][k]:
        if family == "rotation":
            out[family] = domain.rotation(DOM, model, mapping, TEXT)
        elif family == _weight() and _same(torch.load(mapping, weights_only=False)["model"], model):
            out[family] = mapper(DOM, model, mapping)[0]
    return out


@torch.no_grad()
def ours(name, ckpt, model="-", *ks):
    """Decoder answers from each photo through the maps at k pairs, and from the copy-nn and copy-caption baselines.
    ``model``: the decoder's text encoder (``-``: from the checkpoint)."""
    from platonic.runs import resolve

    ckpt, model = resolve(ckpt), resolve(model)
    from platonic import domain
    from prh import features
    from prh.models import load_decoder
    from platonic.data import qa_prompt

    q = questions()
    if os.environ.get("QA_LIMIT"):  # smoke test: first n questions per split
        q = q.groupby("split").head(int(os.environ["QA_LIMIT"])).reset_index(drop=True)
    dec = load_decoder(ckpt).to(features.DEVICE).eval()
    if model == "-":
        model = str(torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)["hyper_parameters"]["encoder"])
    a = domain.anchor(DOM).double()
    OUT.mkdir(parents=True, exist_ok=True)
    for k in map(int, ks or KS):
        res = {}
        inputs = {family: (False, f(a).float()) for family, f in _maps(k, model).items()}
        # no input: the corpus's mean embedding (language prior)
        prior = domain.corpus(TEXT, model).float().mean(0, keepdim=True).expand(len(q), -1)
        inputs["prior"] = (True, prior)
        for kind in ("nn", "caption"):  # baselines through the same decoder
            caps = _context(kind, k, q)
            uniq = sorted(set(caps))
            e = features.embed_texts(model, uniq).float()
            pos = {t: i for i, t in enumerate(uniq)}
            inputs[f"copy-{kind}"] = (True, e[torch.tensor([pos[t] for t in caps])])
        for family, (per_q, z) in inputs.items():
            c = dec.condition(z.to(features.DEVICE))
            preds = []
            for s in range(0, len(q), 64):
                b = q.iloc[s : s + 64]
                idx = torch.arange(s, min(s + 64, len(q))) if per_q else torch.tensor(b.row.to_numpy())
                preds += dec.generate(c[idx], max_len=8, prompts=[qa_prompt(x) for x in b.question])
            acc = [accuracy(p, g) for p, g in zip(preds, q.answers)]
            res[family] = {"preds": preds, "acc": acc}
            for s in ("val", "test"):
                m = (q.split == s).to_numpy()
                print(f"ours {name} k{k} {family} {s}: VQA accuracy {100 * sum(x for x, y in zip(acc, m) if y) / m.sum():.2f}", flush=True)
        (OUT / f"ours-{name}-k{k}.json").write_text(json.dumps({"qid": q.qid.tolist(), "split": q.split.tolist(), **res}))


@torch.no_grad()
def oracle(name, ckpt, model):
    """Diagnostic upper bound: the decoder reading each photo's own first caption."""
    from platonic import domain
    from platonic.data import qa_prompt
    from platonic.runs import resolve
    from prh import features
    from prh.models import load_decoder

    ckpt, model = resolve(ckpt), resolve(model)
    q, rows = questions(), domain.pairs(DOM)
    caps = [str(rows.captions.iloc[r][0]) for r in q.row]
    uniq = sorted(set(caps))
    e = features.embed_texts(model, uniq).float()
    pos = {t: i for i, t in enumerate(uniq)}
    dec = load_decoder(ckpt).to(features.DEVICE).eval()
    c = dec.condition(e[torch.tensor([pos[t] for t in caps])].to(features.DEVICE))
    preds = []
    for s in range(0, len(q), 64):
        preds += dec.generate(c[s : s + 64], max_len=8, prompts=[qa_prompt(x) for x in q.question.iloc[s : s + 64]])
    acc = [accuracy(p, g) for p, g in zip(preds, q.answers)]
    for s in ("val", "test"):
        m = (q.split == s).to_numpy()
        print(f"oracle {name} {s}: VQA accuracy {100 * sum(x for x, y in zip(acc, m) if y) / m.sum():.2f}", flush=True)
    (OUT / f"oracle-{name}.json").write_text(json.dumps({"preds": preds, "acc": acc}))


def _context(kind, k, q):
    """The description each question reads: none, the nearest pair's caption, or our caption at k pairs."""
    from platonic import domain
    from platonic import levels as bundle

    if kind == "none":
        return [None] * len(q)
    rows = domain.pairs(DOM)
    if kind == "nn":
        by = {s: json.loads((domain.RUNS / DOM / "nn" / f"nn-k{k}-d0-{s}.json").read_text()) for s in ("val", "test")}
    else:
        curve = json.loads((domain.RUNS / "curves.json").read_text())["photo"]["ours"][str(k)]
        fam = "rotation" if curve["method"] == "rotation" else _weight()
        _, tag, vtag, _ = next(c for c in bundle.LEVELS["photo"][curve["fitted_on"]] if c[3] == fam)
        by = {s: json.loads((domain.RUNS / DOM / f"captions-{t}.json").read_text()) for s, t in (("val", vtag), ("test", tag))}
    pos = {s: {p: i for i, p in enumerate(rows.path[(rows.test if s == "test" else ~rows.test).to_numpy()])} for s in by}
    return [by[s][pos[s][rows.path.iloc[r]]]["pred"] for s, r in zip(q.split, q.row)]


def prompts(kind, *ks):
    """The chats of a text-only baseline."""
    q = questions()
    OUT.mkdir(parents=True, exist_ok=True)
    for k in [0] if kind == "none" else map(int, ks or KS):
        ctx = _context(kind, k, q)
        chats = [[{"role": "user", "content": (f'Here is a description of a photo:\n\n"{c}"\n\nAnswer this question about '
                   f"the photo: {x}\nIf the description does not say, give your best guess. {ANSWER}" if c else
                   f"Answer this question about a photo you cannot see, with your best guess: {x}\n{ANSWER}")}]
                 for c, x in zip(ctx, q.question)]  # fmt: skip
        (OUT / f"prompts-{kind}-k{k}.json").write_text(json.dumps(chats))
        print(kind, k, len(chats), "chats", flush=True)


def score_llm(kind, *ks):
    q = questions()
    for k in [0] if kind == "none" else map(int, ks or KS):
        preds = json.loads((OUT / f"answers-{kind}-k{k}.json").read_text())
        acc = [accuracy(p, g) for p, g in zip(preds, q.answers)]
        for s in ("val", "test"):
            m = (q.split == s).to_numpy()
            print(f"llm {kind} k{k} {s}: VQA accuracy {100 * sum(x for x, y in zip(acc, m) if y) / m.sum():.2f}", flush=True)
        (OUT / f"llm-{kind}-k{k}.json").write_text(json.dumps({"qid": q.qid.tolist(), "split": q.split.tolist(), "preds": preds, "acc": acc}))

def table():
    """data/vqa.csv: VQA accuracy (val, test, per answer type) of every method and number of pairs."""
    q = questions()
    types = q.type.to_numpy()

    def row(method, k, acc, extra=None):
        acc = pd.Series(acc, dtype=float)
        r = {"method": method, "pairs": k}
        for s_ in ("val", "test"):
            m = (q.split == s_).to_numpy()
            r[f"{s_}"] = round(100 * acc[m].mean(), 2)
            for t in ("yes/no", "number", "other"):
                r[f"{s_}_{t}"] = round(100 * acc[m & (types == t)].mean(), 2)
        return r | (extra or {}) | {"source": "scripts/vqa.py table"}

    rows = []
    for f in sorted(OUT.glob("ours-*-k*.json")):
        name, k = f.stem[5:].rsplit("-k", 1)
        d = json.loads(f.read_text())
        fams = {x: v for x, v in d.items() if isinstance(v, dict) and "acc" in v}
        for fam, v in fams.items():
            rows.append(row(f"{name}:{fam}", int(k), v["acc"]))
        maps = {x: v for x, v in fams.items() if not x.startswith("copy-") and x != "prior"}  # our maps only
        if maps:  # ours: the best map on validation
            val = (q.split == "val").to_numpy()
            best = max(maps, key=lambda x: pd.Series(maps[x]["acc"])[val].mean())
            rows.append(row(f"{name}:ours", int(k), maps[best]["acc"], {"chosen": best}))
    for f in sorted(OUT.glob("llm-*-k*.json")):
        kind, k = f.stem[4:].rsplit("-k", 1)
        rows.append(row(f"llm-{kind}", int(k), json.loads(f.read_text())["acc"]))
    for f in sorted(OUT.glob("oracle-*.json")):  # diagnostic upper bound
        rows.append(row(f"{f.stem[7:]}:oracle", 0, json.loads(f.read_text())["acc"]))
    pos = {int(x): i for i, x in enumerate(q.qid)}
    for f in sorted((ROOT / "runs/domains/vqa").glob("vlm-*.json")):
        g = json.loads(f.read_text())
        acc = [float("nan")] * len(q)
        for x in g:
            acc[pos[int(x.get("uid", x.get("question_id")))]] = accuracy(x["pred"], list(x["refs"]))
        rows.append(row(f.stem, 0, acc))
    d = pd.DataFrame(rows).sort_values(["method", "pairs"])
    d.to_csv(ROOT / "data/vqa.csv", index=False)
    print(d.drop(columns="source").to_string(index=False))


if __name__ == "__main__":
    {"texts": texts, "textqa": textqa, "feats": feats, "vlmdata": vlmdata, "table": table, "oracle": oracle, "ours": ours, "prompts": prompts, "score_llm": score_llm}[sys.argv[1]](*sys.argv[2:])
