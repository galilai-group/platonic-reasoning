"""Open-ended question answering about inputs of an unpaired modality (CaReSound protocol): questions written from each
input's ground-truth description, answered from the mapped input, graded 0-10 by two LLM judges.

    python -m scripts.openqa gen <domain>                   # runs/openqa_blind/<d>/gen-{eval,train}.json (chats)
    python -m scripts.openqa split <domain> [parts]         # a large gen-train.json in contiguous parts gen-train-{a,b,..}.json
    runs/venv-vllm/bin/python scripts/llm_answer.py --pairs runs/openqa_blind/<d>/gen-eval.json=runs/openqa_blind/<d>/gen-eval-out.json ... --model openai/gpt-oss-120b --max-tokens 2048 --full
    python -m scripts.openqa merge <domain>                 # gen-train-{a,b,..}-out.json -> gen-train-out.json, in order
    python -m scripts.openqa collect <domain>               # data/openqa_blind/<d>/{val,test,textqa,textqa-texts}.parquet
    python -m scripts.openqa prompts <domain> <none|nn|caption> [k ...]   # answering chats for a strong text LLM
    python -m scripts.openqa ours <domain> <name> <decoder ckpt> <text JEPA> [k | k:d ...]
    python -m scripts.openqa judge <domain>                 # runs/openqa_blind/<d>/judge-<answers>.json chats, for each answer file
    python -m scripts.openqa table <domain|all>             # data/openqa_blind.csv
    python -m scripts.openqa matched <domain> [k] [draw ...]   # the VLMs' tables on our own pairs, per draw (--pairs-table)
    python -m scripts.openqa vlmdata <domain>               # the VLM evaluation tables (questions on each input's image)
    python -m scripts.openqa gentrain <domain> [k_max]      # runs/openqa_blind/<d>/gen-pairs.json: questions on the first k_max pairs
    python -m scripts.openqa vlmtrain <domain> [k_max]      # the VLM training tables from gen-pairs-out.json

Files go to runs/openqa_blind and data/openqa_blind; the launchers are scripts/slurm/openqa_*.sh.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from platonic import qa as oqa
from platonic.qa import JUDGE, parse  # noqa: F401  (re-exported)
from platonic.qa import draw_base as _draw_base  # noqa: F401
from platonic.qa import score as _score  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
#: the blind set: questions that state no fact about the input
OUT, RUNS, BLIND = ROOT / "data/openqa_blind", ROOT / "runs/openqa_blind", True
EXPERT = {"physics": "a physicist"}
KINDS = ("overview", "quantity or regime", "dynamics or cause", "counterfactual", "implication")
N_TEST, N_VAL, SETS = 600, 150, 3


def modality(dom):
    return (ROOT / f"data/domains/{dom}/modality.txt").read_text().strip()


BLIND_RULE = """
The person asking has NOT seen the description and knows nothing specific about this input: a question must not state or hint at any fact about it (no system or object names, parameter values, regimes, findings, diagnoses or species); it must be answerable only by someone who examined the input. For example, ask "Which physical system is this, and what governs it?" or "What would change if its main control parameter were ten times larger?", never "What does the dipole strength of -1 mean here?". The answers carry the specifics."""


def gen_chat(dom, text, variant=0):
    m = modality(dom)
    return [{"role": "user", "content": f"""Below is the ground-truth description of one {m}, written by an expert who examined it.

Description: {text}

Write five open-ended questions that {EXPERT.get(dom, 'a domain expert')} exploring this {m} with an AI assistant could ask, and the ideal answer to each{f' (question set {variant + 1}: vary the wording and focus from other sets)' if variant else ''}. One question of each kind, in this order:
1. what the {m} shows overall;
2. a specific quantity, parameter or regime, and what it means;
3. how it evolves over time, or what causes what;
4. a counterfactual: how it would differ if one stated condition changed;
5. a practical or interpretive implication.
Every answer must follow from the description and standard textbook knowledge of the field; never add details the description does not imply. Ask about the {m} itself and never mention "the description" or "the text". Answers: one to three specific sentences.{BLIND_RULE if BLIND else ''}
Format exactly:
Q1: <question>
A1: <answer>
Q2: ...
A2: ...
Q3: ...
A3: ...
Q4: ...
A4: ...
Q5: ...
A5: ..."""}]  # fmt: skip


def _eval_rows(dom):
    """Evaluated test and validation rows, stratified by system where there is one."""
    from platonic import domain

    rows = domain.pairs(dom)
    out = []
    for split, m, n in (("test", rows.test.to_numpy(), N_TEST), ("val", ~rows.test.to_numpy(), N_VAL)):
        idx = np.flatnonzero(m)
        sub = rows.iloc[idx]
        if "params" in sub:
            sys_ = sub.params.map(lambda p: (json.loads(p) if isinstance(p, str) else p)["system"]).to_numpy()
            per = {s: idx[sys_ == s] for s in sorted(set(sys_))}
            rng = np.random.default_rng(0)
            pick = np.concatenate([rng.choice(v, min(len(v), n // len(per)), replace=False) for v in per.values()])
        else:
            pick = np.random.default_rng(0).choice(idx, min(n, len(idx)), replace=False)
        out += [(split, int(i)) for i in sorted(pick)]
    return rows, out


def gen(dom):
    """Question-writing chats for the evaluated inputs and the corpus texts."""
    rows, ev = _eval_rows(dom)
    d = RUNS / dom
    d.mkdir(parents=True, exist_ok=True)
    meta = [{"split": s, "row": r, "text": str(rows.captions.iloc[r][0])} for s, r in ev]
    (d / "gen-eval-meta.json").write_text(json.dumps(meta))
    (d / "gen-eval.json").write_text(json.dumps([gen_chat(dom, m["text"]) for m in meta]))
    t = pd.read_parquet(ROOT / f"data/domains/{dom}/text.parquet")
    texts = sorted(set((t.text if "text" in t else t.captions.map(lambda c: c[0])).astype(str)))
    if len(texts) > 20000:
        texts = sorted(np.random.default_rng(0).choice(texts, 20000, replace=False).tolist())
    meta_t = [{"text": x, "set": v} for x in texts for v in range(SETS if len(texts) < 5000 else 1)]  # one set for a large corpus
    (d / "gen-train-meta.json").write_text(json.dumps(meta_t))
    (d / "gen-train.json").write_text(json.dumps([gen_chat(dom, m["text"], m["set"]) for m in meta_t]))
    print(dom, len(meta), "evaluated inputs,", len(texts), "distinct corpus texts x", SETS, flush=True)


def split(dom, parts=2):
    """Split gen-train.json into ``parts`` contiguous files, one per language-model instance."""
    d, parts = RUNS / dom, int(parts)
    chats = json.loads((d / "gen-train.json").read_text())
    n = -(-len(chats) // parts)
    for i in range(parts):
        (d / f"gen-train-{'abcdefghij'[i]}.json").write_text(json.dumps(chats[i * n : (i + 1) * n]))
    print(dom, len(chats), "chats in", parts, "parts of", n, flush=True)


def merge(dom):
    """Join the parts' answers in order into gen-train-out.json."""
    d = RUNS / dom
    out = [x for f in sorted(d.glob("gen-train-[a-j]-out.json")) for x in json.loads(f.read_text())]
    assert len(out) == len(json.loads((d / "gen-train.json").read_text())), "the parts do not cover gen-train.json"
    (d / "gen-train-out.json").write_text(json.dumps(out))
    print(dom, "merged", len(out), flush=True)


def collect(dom):
    from platonic import domain

    d, o = RUNS / dom, OUT / dom
    o.mkdir(parents=True, exist_ok=True)
    rows = domain.pairs(dom)
    meta, outs = json.loads((d / "gen-eval-meta.json").read_text()), json.loads((d / "gen-eval-out.json").read_text())
    ev, bad = [], 0
    for m, x in zip(meta, outs):
        qa = parse(x)
        bad += not qa
        for i, (q, a) in enumerate(qa):
            ev.append({"uid": f"{m['split']}/{m['row']}/{i}", "split": m["split"], "row": m["row"], "path": rows.path.iloc[m["row"]],
                       "text": m["text"], "kind": KINDS[i], "question": q, "reference": a})  # fmt: skip
    ev = pd.DataFrame(ev)
    for s in ("val", "test"):
        ev[ev.split == s].reset_index(drop=True).to_parquet(o / f"{s}.parquet")
    if not (d / "gen-train-out.json").exists():  # read only in context: no corpus questions
        print(f"{dom}: {len(ev)} evaluation questions ({bad} inputs unparsed); no corpus questions (gen-train-out.json absent)", flush=True)
        return
    meta_t, outs_t = json.loads((d / "gen-train-meta.json").read_text()), json.loads((d / "gen-train-out.json").read_text())
    texts = sorted({m["text"] for m in meta_t})
    tid = {x: i for i, x in enumerate(texts)}
    tr = [{"text": m["text"], "text_id": tid[m["text"]], "question": q, "answer": a, "kind": KINDS[i]}
          for m, x in zip(meta_t, outs_t) for i, (q, a) in enumerate(parse(x))]  # fmt: skip
    pd.DataFrame(tr).to_parquet(o / "textqa.parquet")
    pd.DataFrame({"text": texts}).to_parquet(o / "textqa-texts.parquet")
    print(f"{dom}: {len(ev)} evaluation questions ({bad} inputs unparsed), {len(tr)} training questions on {len(texts)} texts", flush=True)


def tables(dom):
    from platonic import domain

    q = pd.concat([pd.read_parquet(OUT / dom / f"{s}.parquet") for s in ("val", "test")], ignore_index=True)
    return q, domain.anchor(dom).double()


ANSWER = "Answer in one to three specific sentences."
#: encoders of ``topk<tag>`` (``topk<tag>:<model>`` names any encoder)
TOPK_MODELS = {"topkgte": "gte-base"}


def prompts(dom, kind, *ks):
    """Answering chats for a text LLM: the question alone or after a context (nn, caption, topk*, nn5, rand5)."""
    import torch.nn.functional as F

    from platonic import domain
    from platonic.maps import topk, topk_context

    q, a = tables(dom)
    m = modality(dom)
    kind, _, model = kind.partition(":")
    from platonic.runs import resolve

    model = resolve(model)
    hyp = kind in ("nn5", "rand5") or re.fullmatch(r"topk[a-z0-9]*", kind) is not None  # five hypotheses as context
    if hyp and kind not in ("nn5", "rand5") and not model:
        assert kind in TOPK_MODELS, f"{kind}: name its text encoder, {kind}:<model>"
        model = TOPK_MODELS[kind]
    for spec in [0] if kind == "none" else ks:  # k, or k:d (draw d)
        k, _, d = str(spec).partition(":")
        k, d = int(k), int(d or 0)
        ctx = [None] * len(q)
        if kind == "nn":
            fit, fk = domain.fit_pairs(dom, f"fit:{dom}-train:{k}")
            mu = domain.pool(dom).double().mean(0)
            nn = (F.normalize(a - mu, dim=1) @ F.normalize(fk.double() - mu, dim=1).T).argmax(1)
            ctx = [str(fit.captions.iloc[int(nn[r])][0]) for r in q.row]
        if kind == "caption":
            ctx = _our_captions(dom, k, q)
        if kind == "rand5":  # no-input control: five random corpus descriptions
            import numpy as np
            import pandas as pd

            df = pd.read_parquet(domain.DATA / dom / "text.parquet")
            texts = list(dict.fromkeys(str(c[0]) for c in df.captions) if "captions" in df else dict.fromkeys(df.text.astype(str)))
            rng = np.random.default_rng(d)
            pool = {r: texts for r in sorted(set(int(r) for r in q.row))}
            pick = {r: [pool[r][i] for i in rng.choice(len(pool[r]), 5, replace=False)] for r in sorted(pool)}
            ctx = [topk_context([(t, 0.0) for t in pick[int(r)]], "topk") for r in q.row]
        elif hyp:
            ctx = [topk_context(h, kind) for h in topk(dom, k, a, q.row, model, source="pairs" if kind == "nn5" else "ridge", draw=d)]
        if kind == "topkdemo":  # one worked example first: the nearest labelled pair
            fit, fk = domain.fit_pairs(dom, f"fit:{dom}-train:{k}" + (f":{d}" if d else ""))
            mu = domain.pool(dom).double().mean(0)
            nn = (F.normalize(a - mu, dim=1) @ F.normalize(fk.double() - mu, dim=1).T).argmax(1)
            demo = topk(dom, k, fk, range(len(fk)), model, draw=d)
            ctx = [f"For calibration, a labeled {m} whose encoding is the closest to this one received these candidate descriptions:\n"
                   + "\n".join(f"{i + 1}. {t}" for i, (t, _) in enumerate(demo[int(nn[r])]))
                   + f"\nIts true description: {fit.captions.iloc[int(nn[r])][0]}\n\nNow the {m} in question. {c}"
                   for r, c in zip(q.row, ctx)]  # fmt: skip
        lead = {"nn": "The description of the most similar labeled example: ", "caption": "A description of it written through an aligned encoder: "}.get(kind, "")
        chats = [[{"role": "user", "content": (f"{lead}{c}\n" if c else "") + f"Question about this {m}: {x}\n{ANSWER}"}]
                 for x, c in zip(q.question, ctx)]  # fmt: skip
        assert not d or hyp, "draws only for topk / nn5"
        (RUNS / dom / f"prompts-{kind}-k{k}{f'd{d}' if d else ''}.json").write_text(json.dumps(chats))
        print(dom, kind, k, d, len(chats), "chats", flush=True)


DRAWS = {10: (0, 1, 2), 100: (0, 1, 2)}  # three draws at k = 10 and 100


def _maps(dom, k, model, d):
    """Candidate maps at k pairs, draw d: rotation, ridge and (draw 0) the validation-chosen anchored alignment."""
    import torch

    from platonic import domain
    from platonic import levels as bundle
    from platonic.maps import mapper, ridge_map
    from platonic.maps import same_encoder as _same

    mapping = f"fit:{dom}-train:{k}" + (f":{d}" if d else "")
    out = {"rotation": domain.rotation(dom, model, mapping), "ridge": ridge_map(dom, mapping, model, 1.0)}
    if d == 0:
        weight = json.loads((ROOT / "runs/domains/curves.json").read_text())[dom]["weight"]
        for m, _, _, fam in bundle.LEVELS[dom].get(k, []):
            if fam == weight and _same(torch.load(m, weights_only=False)["model"], model):
                out["anchored"] = mapper(dom, model, m)[0]
    return out


def _copy(dom, k, d, q, a, model):
    """Decoder input from the nearest of the k pairs: its caption's embedding."""
    import torch
    import torch.nn.functional as F

    from platonic import domain
    from prh import features

    fit, fk = domain.fit_pairs(dom, f"fit:{dom}-train:{k}" + (f":{d}" if d else ""))
    mu = domain.pool(dom).double().mean(0)
    nn = (F.normalize(a - mu, dim=1) @ F.normalize(fk.double() - mu, dim=1).T).argmax(1)
    e = features.embed_texts(model, [str(c[0]) for c in fit.captions]).float()
    return e[nn[torch.tensor(q.row.to_numpy())]]


def _our_captions(dom, k, q):
    """The curve's caption at k pairs of each question's input."""
    from platonic import domain
    from platonic import levels as bundle

    cur = json.loads((ROOT / "runs/domains/curves.json").read_text())[dom]
    c = cur["ours"][str(k)]
    fam = "rotation" if c["method"] == "rotation" else cur["weight"]
    test_tag, val_tag = next((t, v) for _, t, v, f in bundle.LEVELS[dom][c["fitted_on"]] if f == fam)
    rows, cap = domain.pairs(dom), {}
    for tag in (test_tag, val_tag):
        for r in json.loads((domain.RUNS / dom / f"captions-{tag}.json").read_text()):
            cap[r["path"]] = r["pred"]
    return [cap[rows.path.iloc[r]] for r in q.row]


def ours(dom, name, ckpt, model, *ks):
    """Decoder answers from each candidate map's input and from the no-input and nearest-pair controls."""
    from platonic.runs import resolve

    ckpt, model = resolve(ckpt), resolve(model)
    import torch

    from platonic import domain
    from platonic.data import qa_prompt
    from prh import features
    from prh.models import load_decoder

    q, a = tables(dom)
    dec = load_decoder(ckpt).to(features.DEVICE).eval()
    rows = torch.tensor(q.row.to_numpy())

    def run(z, tag, res):
        with torch.no_grad():
            c, preds = dec.condition(z.to(features.DEVICE)), []
            for s in range(0, len(q), 32):
                preds += dec.generate(c[s : s + 32], max_len=96, prompts=[qa_prompt(x) for x in q.question.iloc[s : s + 32]])
        res[tag] = {"preds": preds}
        print(f"{dom} {name} {tag}: {preds[0][:120]}", flush=True)

    d = RUNS / dom
    head = {"uid": q.uid.tolist()}
    f = d / f"ours-{name}-k0-d0.json"
    if not f.exists():
        res = {}
        run(domain.corpus(dom, model).float().mean(0, keepdim=True).expand(len(q), -1), "prior", res)
        f.write_text(json.dumps(head | res))
    for spec in ks:  # k (its DRAWS), or k:d
        k, _, dd = str(spec).partition(":")
        k = int(k)
        for dr in (int(dd),) if dd else DRAWS.get(k, (0,)):
            f = d / f"ours-{name}-k{k}-d{dr}.json"
            if f.exists():
                continue
            res = {}
            for fam, mp in _maps(dom, k, model, dr).items():
                run(mp(a).float()[rows], fam, res)
            run(_copy(dom, k, dr, q, a, model), "copy-nn", res)
            f.write_text(json.dumps(head | res))


def _answer_files(dom):
    """{method: [answer per evaluation question]}."""
    q, _ = tables(dom)
    return oqa.answer_files(RUNS / dom, q, ROOT / f"runs/domains/{dom}-oqa")


def judge(dom):
    """Judging chats for every answer file not judged yet."""
    q, _ = tables(dom)
    jd = RUNS / dom / "judge"
    n = oqa.write_judging(jd, _answer_files(dom), q, modality(dom))
    print(dom, n, "judging files written to", jd, flush=True)


def leaks(q):
    """Whether each question leaks a number or a rare content word of its reference text."""
    words = lambda t: set(re.findall(r"[a-z][a-z\-]{3,}", str(t).lower()))  # noqa: E731
    qw = [words(x) for x in q.question]
    df = pd.Series([w for ws in qw for w in ws]).value_counts() / len(q)
    generic = set(df[df > 0.1].index)
    nums = lambda t: set(re.findall(r"\d+(?:\.\d+)?", str(t)))  # noqa: E731
    return np.array([bool(nums(x) & nums(t)) or bool((words(t) & w) - generic) for x, t, w in zip(q.question, q.text, qw)])


def table(dom="all"):
    """data/openqa[_<set>].csv: val and test scores per domain, method, judge and kind, with bootstrap intervals."""
    rows = []
    for d in sorted(p.name for p in RUNS.iterdir()) if dom == "all" else [dom]:
        if not (OUT / d / "test.parquet").exists():
            continue
        q, _ = tables(d)
        test = (q.split == "test").to_numpy()
        ecg = q.row.to_numpy()[test]  # bootstrap clusters
        blind = ~leaks(q)
        means, judges = oqa.judged(RUNS / d / "judge", test)
        for meth, mean in means.items():
            extra = {"test_blind": np.nanmean(mean[test & blind]) * 10, "n_blind": int((test & blind).sum()),
                     **{f"test_{k}": np.nanmean(mean[test & (q.kind == k).to_numpy()]) * 10 for k in KINDS}}  # fmt: skip
            rows.append({"domain": d, "method": meth, **oqa.summary(mean, judges[meth], test, ecg, extra), "source": "scripts/openqa.py"})
    out = pd.DataFrame(rows)
    if out.empty:
        return print("no judged answers yet")
    f, show = ROOT / "data/openqa_blind.csv", out
    if dom != "all" and f.exists():  # replace this domain's rows only
        old = pd.read_csv(f)
        out = pd.concat([old[old.domain != dom], out]).sort_values(["domain", "method"], kind="stable")
    out.to_csv(f, index=False)
    print(show.drop(columns="source").round(1).to_string(index=False))


VLM_SRC = {"physics": "physics-img", "eeg": "eeg-img", "wearable": "wearable-img"}  # rendered inputs


def vlmdata(dom):
    """The VLMs' open-ended tables (vlm_finetune --domain <d>-oqa): each evaluation question on its VLM input."""
    src = VLM_SRC.get(dom, dom)
    m = modality(dom)
    for split in ("val", "test"):
        q = pd.read_parquet(OUT / dom / f"{split}.parquet")
        base = pd.read_parquet(ROOT / f"data/domains/{dom}/{split}.parquet").path.tolist()
        vp = pd.read_parquet(ROOT / f"data/domains/{src}/{split}.parquet").path.tolist()
        assert len(base) == len(vp)
        idx = {p: i for i, p in enumerate(base)}
        d = pd.DataFrame({"path": [vp[idx[p]] for p in q.path], "captions": [[r] for r in q.reference], "uid": q.uid,
                          "question_id": range(len(q)), "prompt": [f"Question about this {m}: {x}\n{ANSWER}" for x in q.question]})  # fmt: skip
        out = ROOT / f"data/domains/{dom}-oqa"
        out.mkdir(parents=True, exist_ok=True)
        d.to_parquet(out / f"{split}.parquet")
    print(dom, "VLM open-ended tables ->", out, flush=True)


def gentrain(dom, k_max=300):
    """Question-writing chats on the first k_max pairs, for the VLMs' fine-tuning."""
    t = pd.read_parquet(ROOT / f"data/domains/{dom}-train/val.parquet").sample(frac=1, random_state=0).iloc[:k_max]
    (RUNS / dom / "gen-pairs.json").write_text(json.dumps([gen_chat(dom, str(c[0])) for c in t.captions]))
    print(dom, len(t), "pair chats", flush=True)


def vlmtrain(dom, k_max=300):
    """<d>-oqa-train/val.parquet: the first k_max pairs' VLM inputs with their questions and reference answers."""
    src = VLM_SRC.get(dom, dom)
    t = pd.read_parquet(ROOT / f"data/domains/{dom}-train/val.parquet").sample(frac=1, random_state=0).iloc[:k_max]
    v = pd.read_parquet(ROOT / f"data/domains/{src}-train/val.parquet").sample(frac=1, random_state=0).iloc[:k_max] if src != dom else t
    assert all(list(a) == list(b) for a, b in zip(t.captions, v.captions)), "VLM inputs not aligned with the pairs"
    outs, m = json.loads((RUNS / dom / "gen-pairs-out.json").read_text()), modality(dom)
    rows = [{"path": p, "captions": [a for _, a in qa], "prompts": [f"Question about this {m}: {q}\n{ANSWER}" for q, _ in qa]}
            for p, x in zip(v.path, outs) if (qa := parse(x))]  # fmt: skip
    (ROOT / f"data/domains/{dom}-oqa-train").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(ROOT / f"data/domains/{dom}-oqa-train/val.parquet")
    print(dom, len(rows), "pairs with open questions", flush=True)


def matched(dom, k=10, *draws):
    """data/domains/<d>-oqa-train/matched-k<k>-d<d>.parquet: the k pairs of each draw (default 0, 1, 2) with their
    questions. Rerun after answering gen-pairs-m.json with scripts/llm_answer.py --full."""
    from platonic import domain
    from platonic.qa import pair_questions

    src, m, k = VLM_SRC.get(dom, dom), modality(dom), int(k)
    picks = {d: domain.fit_rows(f"fit:{dom}-train:{k}" + (f":{d}" if d else ""))[1].tolist() for d in map(int, draws or (0, 1, 2))}
    t = pd.read_parquet(ROOT / f"data/domains/{dom}-train/val.parquet").sample(frac=1, random_state=0)
    v = pd.read_parquet(ROOT / f"data/domains/{src}-train/val.parquet").sample(frac=1, random_state=0) if src != dom else t
    pos = sorted({p for ps in picks.values() for p in ps})
    assert all(list(t.captions.iloc[p]) == list(v.captions.iloc[p]) for p in pos), "VLM inputs not aligned with the pairs"
    qa = pair_questions(RUNS / dom, {p: gen_chat(dom, str(t.captions.iloc[p][0])) for p in pos})
    for d, ps in picks.items():
        if all(p in qa for p in ps):
            rows = [{"path": v.path.iloc[p], "captions": [a for _, a in qa[p]], "prompts": [f"Question about this {m}: {q}\n{ANSWER}" for q, _ in qa[p]],
                     "pair": t.path.iloc[p], "pos": p} for p in ps]  # fmt: skip
            pd.DataFrame(rows).to_parquet(ROOT / f"data/domains/{dom}-oqa-train/matched-k{k}-d{d}.parquet")
        print(dom, f"draw {d}:", "table written" if all(p in qa for p in ps) else "waiting for gpt-oss (gen-pairs-m.json)", flush=True)


if __name__ == "__main__":
    {"gen": gen, "split": split, "merge": merge, "collect": collect, "prompts": prompts, "ours": ours, "judge": judge, "table": table, "vlmdata": vlmdata, "gentrain": gentrain, "vlmtrain": vlmtrain, "matched": matched}[sys.argv[1]](*sys.argv[2:])
