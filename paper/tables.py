"""Recompute the result tables ``data/<table>.csv`` from ``runs/``.

    python -m paper.tables <table> [...]       # any key of TABLES:
        pvs_rewards pvs_stability cxr_findings domain_captions domain_vlm coco_transfer sts readouts wit_models
    python -m paper.tables all
"""

import re
import sys
import time
from pathlib import Path

import pandas as pd

import platonic
from prh import data, features, metrics
from platonic import reward

#: Flickr text JEPAs, by views
BAD, ORACLE = "bad: spans of one caption", "oracle: other captions of the photo (lists)"
IMAGINE, DETAIL = "LLM: imagine the photo", "LLM: imagine-detail"
FOUR = [BAD, ORACLE, IMAGINE, DETAIL]


def seed0(v):
    """Run folder of the seed-0 Flickr text JEPA with views ``v``."""
    from platonic.runs import text_jepas

    runs = text_jepas()
    (run,) = runs[(runs.views == v) & (runs.seed == 0)].run
    return run


def ckpt(run):
    return str(Path(run) / "checkpoints" / "last.ckpt")


def frame(rows, columns, source, same):
    """Rows with a ``source`` column, given in full on the first row only."""
    d = pd.DataFrame(rows, columns=columns)
    d["source"] = [source] + [same] * (len(d) - 1)
    return d


def coco_transfer():
    rows = [[v, "flickr", Path(seed0(v)).name, *reward.coco(seed0(v)).values()] for v in FOUR]
    return frame(rows, ["views", "trained_on", "run", "coco_r1", "coco_r5", "coco_mknn"], "platonic/reward.py coco", "platonic/reward.py coco")


def sts():
    """STS-B test Spearman, no fine-tuning."""
    df, rows = data.stsb(), []
    for v in FOUR:
        a, b = (features.embed_texts(ckpt(seed0(v)), df[c].tolist()) for c in ("sentence1", "sentence2"))
        rows.append([v, Path(seed0(v)).name, metrics.sts_spearman(a, b, df.score)])
    return frame(rows, ["views", "run", "sts_b_spearman"], "prh-proof evaluate.py sts", "prh-proof evaluate.py sts")


#: run name -> (label, also trained on images)
LLMS = {
    "llama3.1-8b": ("Llama-3.1-8B", "text"), "llama3.1-70b": ("Llama-3.1-70B", "text"), "qwen3-8b": ("Qwen3-8B", "text"),
    "qwen3-14b": ("Qwen3-14B", "text"), "qwen3-30b": ("Qwen3-30B-A3B", "text"), "olmo3-7b": ("OLMo-3-7B", "text"),
    "olmo3-32b": ("OLMo-3-32B", "text"), "phi4-14b": ("Phi-4", "text"), "gpt-oss-20b": ("gpt-oss-20b", "text"),
    "gpt-oss-120b": ("gpt-oss-120b", "text"), "glm4.7-flash-31b": ("GLM-4.7-Flash", "text"),
    "deepseek-v4-flash-291b": ("DeepSeek-V4-Flash", "text"), "qwen3.5-0.8b": ("Qwen3.5-0.8B", "images"),
    "qwen3.5-9b": ("Qwen3.5-9B", "images"), "qwen3.5-27b": ("Qwen3.5-27B", "images"),
    "qwen3.8-27b": ("Qwen3.8-27B", "images"), "gemma4-12b": ("Gemma-4-12B", "images"),
    "gemma4-31b": ("Gemma-4-31B", "images"), "ministral3-14b": ("Ministral-3-14B", "images"),
    "mistral-small4-119b": ("Mistral-Small-4", "images"),
}  # fmt: skip
#: model-card sizes (billions) where the run name differs
CARD_SIZE = {"glm4.7-flash-31b": 30.0, "deepseek-v4-flash-291b": 284.0}
#: prh-proof's language models with a last-token readout
OLD_LAST = {"Qwen2.5-0.5B": "qwen2.5-0.5b", "Qwen2.5-1.5B": "qwen2.5-1.5b", "Qwen2.5-3B": "qwen2.5-3b", "Mistral-7B": "mistral7b",
            "Qwen2.5-7B": "qwen2.5-7b"}  # fmt: skip
#: run -> (label, kind[, size in billions])
JEPAS = {
    "wiki10m-imagine2-e29": ("ours: Platonic views, 10M Wikipedia sentences", "platonic"),
    "wiki10m-l-pre-e29": ("ours: Platonic views, 10M Wikipedia sentences, BERT-L from Google's BERT", "platonic", 0.335),
    "recap940m-oracle-s0": ("oracle: LLaVA recaptions, 940M images", "oracle"),
    "recap940m-oracle-s1": ("oracle: LLaVA recaptions, 940M images", "oracle"),
    "recap940m-oracle-s2": ("oracle: LLaVA recaptions, 940M images", "oracle"),
    "recap940m-bad": ("bad views (masking), the oracle's 940M texts", "bad-recap"),
    "recap940m-ntp": ("next-token, the oracle's 940M texts", "ntp-recap"),
    "wiki10m-bad-e29": ("bad views (masking), the same 10M Wikipedia sentences", "bad"),
    "wiki10m-ntp-e29": ("next-token, the same 10M Wikipedia sentences", "ntp"),
}
POOLS = {"mean": "token mean", "first": "first token ([CLS])", "last": "last token"}
#: prh-proof TEXT_MODELS keys
SENTENCE = {"gte": "gte-base", "mpnet": "all-mpnet-base-v2"}


def _wit(path):
    """``{(pool or model, image model): score}`` from ``evaluate.py wit`` output."""
    out = {}
    for m in re.finditer(r"mutual-kNN (dinov2(?:-g)?) x (\S+): ([0-9.]+)", Path(path).read_text()):
        key = re.fullmatch(r"text-views-.+-(mean|first|last)", m[2])
        out[(key[1] if key else m[2], m[1])] = float(m[3])
    return out


def readouts():
    """WIT-1024 mutual 10-NN of each text model read at each token."""
    rows, old = [], pd.read_csv(platonic.PRH_PROOF / "paper/data/llm_scale.csv")
    b, g = "WIT-1024_mutual-kNN_dinov2", "WIT-1024_mutual-kNN_dinov2-g"
    for _, r in old[~old.model.str.startswith("ours")].iterrows():
        rows.append([r.model, "text", r.params_B, "token mean", r[b], r[g], "prh-proof paper/data/llm_scale.csv"])
        last = Path(f"runs/lmeval/{OLD_LAST.get(r.model)}-last-wit.txt")
        if r.model in OLD_LAST and last.exists():
            w = _wit(last)
            rows.append([r.model, "text", r.params_B, "last token", w[(last.name[:-8], "dinov2")],
                         w[(last.name[:-8], "dinov2-g")], str(last)])  # fmt: skip
    for name, (label, kind) in LLMS.items():
        size = CARD_SIZE.get(name) or float(re.search(r"([\d.]+)b$", name)[1])  # total for mixtures of experts
        for tag, pool in [(name, "token mean"), (f"{name}-last", "last token")]:
            f = Path(f"runs/lmeval/{tag}-wit.txt")
            if f.exists():
                w = _wit(f)
                rows.append([label, kind, size, pool, w[(tag, "dinov2")], w[(tag, "dinov2-g")], str(f)])
    for name, label in SENTENCE.items():
        f = Path(f"runs/results/views-{name}.txt")  # scripts/slurm/report.sh
        if f.exists():
            w = _wit(f)
            rows.append([label, "sentence", 0.109, "token mean", w[(f"text-views-{name}", "dinov2")], w[(f"text-views-{name}", "dinov2-g")], str(f)])
    for name, (label, kind, *size) in JEPAS.items():
        f = Path(f"runs/results/readouts/{name}.txt")
        w = _wit(f)
        for p, pool in POOLS.items():
            rows.append([f"{label} ({name})", kind, (size or [0.109])[0], pool, w[(p, "dinov2")], w[(p, "dinov2-g")], str(f)])
    return pd.DataFrame(rows, columns=["model", "kind", "params_B", "readout", "wit_dinov2b", "wit_dinov2g", "source"])


def wit_models():
    """Each text model read at the token it trains ([CLS] for JEPAs, the mean otherwise)."""
    d = readouts()
    jepa = d.kind.isin(["platonic", "oracle", "bad", "bad-recap"])
    return d[(jepa & (d.readout == POOLS["first"])) | (~jepa & (d.readout == "token mean"))].reset_index(drop=True)


#: a line of runs/domains/<d>/captions.txt (older lines name no anchor)
DOMAIN_LINE = re.compile(r"^(?P<domain>\S+)(?P<val> \[VAL rows\])?(?: \[(?P<anchor>[^\]]+)\])? (?P<rest>.*)$")
CAP = ["BLEU-4", "CIDEr", "METEOR", "ROUGE-L", "words"]
ALIGN = ["mknn", "R@1", "R@5", "cos", "noise"]


def _scores(text, keys):
    """``"BLEU-4 0.1 CIDEr 0.5 ..."`` -> values of ``keys``, NaN when absent."""
    w = text.split()
    s = {k: float(v) for k, v in zip(w[::2], w[1::2])}
    return [s.get(k, float("nan")) for k in keys]


def domain_captions():
    """Last line of each setting in ``runs/domains/<d>/captions.txt``, pooled and per benchmark."""
    rows = {}
    for f in sorted(Path("runs/domains").glob("*/captions.txt")):
        for line in f.read_text().splitlines():
            m = DOMAIN_LINE.match(line)
            head, _, tail = m["rest"].partition(": ")
            dec, tag, beam = head.removeprefix("decoder=").replace(" map=", " ").replace(" beam ", " ").split()
            parts = tail.split(" | ")
            split = "val" if m["val"] else "test"
            for bench, text in [("all", parts[0])] + [tuple(p.split(" ", 1)) for p in parts[1:]]:
                rows[(m["domain"], split, dec, tag, beam, bench)] = [m["anchor"] or "", *_scores(text, CAP)]
    out = [[*k[:2], v[0], *k[2:], *v[1:]] for k, v in rows.items()]
    return frame(out, ["domain", "split", "anchor", "decoder", "map", "beam", "benchmark", *CAP], "platonic/domain.py caption", "same")


def domain_vlm():
    """Last line of each setting in ``runs/domains/<d>/vlm.txt``."""
    rows = {}
    for f in sorted(Path("runs/domains").glob("*/vlm.txt")):
        for line in f.read_text().splitlines():
            head, _, tail = line.partition(": ")
            bench, model, prompt, n = head.split()
            key = (bench, model.removeprefix("model="), prompt.removeprefix("prompt="))
            rows[key] = [int(n.removeprefix("n=")), *_scores(tail, CAP)]
    out = [[*k, *v] for k, v in rows.items()]
    return frame(out, ["benchmark", "model", "prompt", "n", *CAP], "scripts/vlm_baselines.py", "same")


#: (label, file stem in runs/domains/cxr); the VLMs' files are added after these
CXR_TAGS = [
    ("no input (corpus consensus)", "captions-consensus"),
]


def cxr_findings(min_support=10):
    """CheXbert micro-F1 (14 and 5 observations) and abnormal macro-F1 of the IU X-ray test reports."""
    import json

    from platonic import chexbert

    root = Path("runs/domains/cxr")
    files = [(lab, root / f"{t}.json") for lab, t in CXR_TAGS]
    files += [(f"VLM {p.stem.removeprefix('vlm-')}", p) for p in sorted(root.glob("vlm-*.json"))]
    abnormal = [c for c in chexbert.CONDITIONS if c != "No Finding"]
    rows, ref = [], None
    for label, path in files:
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        if ref is None:
            ref = chexbert.label([x["refs"][0] for x in d])
        pred = chexbert.label([x["pred"] for x in d])
        micro14, _, _ = chexbert.f1(pred, ref)
        micro5, _, _ = chexbert.f1(pred, ref, chexbert.FIVE)
        _, macro, n = chexbert.f1(pred, ref, abnormal, min_support)
        rows.append([label, micro14, micro5, macro, n, path.stem])
    cols = ["method", "micro_f1_14", "micro_f1_5", "macro_f1_abnormal", "observations", "file"]
    return frame(rows, cols, "runs/domains/cxr/<file>.json, CheXbert (platonic/chexbert.py)", "same")


#: (label, views domain, eval domain)
PVS = [("Photographs", "wikipedia", "coco-karpathy"), ("Satellite images", "remote_sensing", "remote_sensing"),
       ("Sounds (AudioCaps)", "audiocaps", "audiocaps"), ("Chest X-rays", "cxr-rex", "cxr"), ("Molecules", "chebi", "chebi"),
       ("Proteins", "protein", "protein"), ("Videos", "msrvtt", "msrvtt"),
       ("Physical simulations", "physics", "physics"), ("Galaxies", "galaxy", "galaxy"),
       ("EEG", "eeg", "eeg"), ("Wrist motion", "wearable", "wearable"), ("Lung sounds", "lungsound", "lungsound"),
       ("Bird calls", "bioacoustics", "bioacoustics"), ("Insect and frog calls", "insectfrog", "insectfrog")]  # fmt: skip
PVS_CANDIDATES = ["bad", "pvs-imagine", "pvs-paraphrase", "pvs-literal", "pvs-report", "pvs-caption"]


def pvs_rewards():
    """PVS reward (cR@1, mknn) of every candidate in every domain, and the pick."""
    rows = []
    for label, d, e in PVS:
        got = {}
        for line in (Path("runs/domains") / e / "reward.txt").read_text().splitlines():
            m = re.search(rf" pvs-{re.escape(d)}-(\S+): reward mknn ([0-9.]+) R@1 [0-9.]+ R@5 [0-9.]+ cR@1 ([0-9.]+)", line)
            if m and m[1] in PVS_CANDIDATES:
                got[m[1]] = (float(m[3]), float(m[2]))
        if not got:
            continue
        pick = max(got, key=got.get)
        rows += [[label, d, e, c, got[c][0], got[c][1], c == pick] for c in PVS_CANDIDATES if c in got]
    return frame(rows, ["domain", "views_domain", "eval_domain", "candidate", "reward_cr1", "reward_mknn", "picked"],
                 "runs/domains/<eval>/reward.txt (platonic/domain.py reward)", "same")  # fmt: skip


def pvs_stability():
    """How often each candidate has the highest reward on random subsets of n validation pairs."""
    rows = []
    for label, d, e in PVS:
        f = Path("runs/domains") / e / "stability.txt"
        if not f.exists():
            continue
        last = {}
        for line in f.read_text().splitlines():
            n, _, rest = line.partition(": ")
            last[int(n.split("n=")[1])] = rest
        for n, rest in sorted(last.items()):
            for part in rest.split(" | "):
                name, v = part.rsplit(" ", 1)
                c = name.removeprefix(f"pvs-{d}-")
                if c in PVS_CANDIDATES:
                    rows.append([label, d, n, c, float(v)])
    return frame(
        rows, ["domain", "views_domain", "n_pairs", "candidate", "win_rate"], "runs/domains/<eval>/stability.txt", "same"
    )


#: table -> (builder, decimals per column)
TABLES = {
    "pvs_rewards": (pvs_rewards, {"reward_cr1": 4, "reward_mknn": 4}),
    "pvs_stability": (pvs_stability, {"win_rate": 2}),
    "cxr_findings": (cxr_findings, {"micro_f1_14": 3, "micro_f1_5": 3, "macro_f1_abnormal": 3}),
    "domain_captions": (domain_captions, dict.fromkeys(CAP, 4)),
    "domain_vlm": (domain_vlm, dict.fromkeys(CAP, 4)),
    "coco_transfer": (coco_transfer, {"coco_r1": 4, "coco_r5": 4, "coco_mknn": 4}),
    "sts": (sts, {"sts_b_spearman": 3}),
    "readouts": (readouts, {"params_B": 3, "wit_dinov2b": 3, "wit_dinov2g": 3}),
    "wit_models": (wit_models, {"params_B": 3, "wit_dinov2b": 3, "wit_dinov2g": 3}),
}


def printed(d, decimals):
    """The table as text, with fixed decimals."""
    d = d.astype(object)
    for c, n in decimals.items():
        d[c] = [f"{x:.{n}f}" for x in d[c]]
    return d.astype(str)


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    failed = []
    for name in list(TABLES) if sys.argv[1:] == ["all"] else sys.argv[1:]:
        start, (fn, decimals) = time.time(), TABLES[name]
        try:
            printed(fn(), decimals).to_csv(f"data/{name}.csv", index=False)
            print(f"data/{name}.csv ({time.time() - start:.0f} s)", flush=True)
        except Exception as e:  # noqa: BLE001  (a missing input skips its table, not the others)
            failed.append(name)
            print(f"data/{name}.csv FAILED: {type(e).__name__}: {e}", flush=True)
    sys.exit(1 if failed else 0)
