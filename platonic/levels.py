"""Candidate maps per number of pairs (:data:`LEVELS`) and their choice on validation (:func:`choose_levels`)."""

import importlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from platonic import domain
from prh.align import Rotation

ROOT = Path(__file__).resolve().parents[1]  # platonic/domain.py reads data/ and runs/ relative to it


def zp_seed(dom):
    """Zero-pair seed of a domain: ``runs/domains/<dom>/zp_seed.txt``, else ``data/domains/zero_pair_seeds.txt``."""
    f = ROOT / "runs/domains" / dom / "zp_seed.txt"
    if f.exists():
        return int(f.read_text())
    lines = (ROOT / "data/domains/zero_pair_seeds.txt").read_text().splitlines()
    return dict(x.split() for x in lines if x.strip() and not x.startswith("#")).get(dom)


#: per number of pairs k: the zero-pair map (k = 0), the alignment anchored on the k pairs with weight w
#: (``+k<k>w<w>``) and the rotation fitted on them (``fit:<pairs>:<k>``)
WS = (1, 10, 100)
ANCHORED = (10, 30, 100, 300, 1000)
#: curves start at 10 pairs
KMIN = 10


def _photo():
    """Photograph levels: COCO through DINOv2-g + DINOv3-L + DINOv3-7B and the Qwen2.5-7B decoder."""
    s = zp_seed("coco-karpathy-gl7")
    zp = f"runs/domains/coco-karpathy-gl7/map-cocoV-B{{}}-wp-s{s}.pt"
    lv = {0: [(zp.format(""), f"coco-zp-q7B-e1-gl7-cocoV-B-wp-s{s}-mbr32", f"val-zp-q7B-e1-gl7-cocoV-B-wp-s{s}-mbr32", "zero-pair")]}
    for k in (*ANCHORED, 3000, 10000, 30000):
        lv[k] = [(f"fit:coco-train:{k}:0", f"curve-q7B-e1-gl7-coco{k}-d0-mbr32", f"val-curve-q7B-e1-gl7-coco{k}-d0-mbr32", "rotation")]
        lv[k] += [(zp.format(f"+k{k}w{w}"), f"coco-zpk-q7B-e1-gl7-k{k}w{w}-s{s}-mbr32",
                   f"val-zpk-q7B-e1-gl7-k{k}w{w}-s{s}-mbr32", f"anchored-w{w}") for w in WS if k <= 3000]  # fmt: skip
    lv[82783] = [("fit:coco-train:82783", "coco-capsdec-q7B-e1-gl7-coco82783-mbr32", "val-capsdec-q7B-e1-gl7-coco82783-mbr32", "rotation")]
    return lv


def _domain(tab, dom, seed, sfx, zp_tag, anchored_tag, ks):
    """Levels of a domain tab: zero-pair map, anchored maps and rotations, with their caption tags."""
    zp = f"runs/domains/{dom}/map-zpV-views{{}}-wp-s{seed}.pt"
    lv = {0: [(zp.format(""), zp_tag, f"val-{zp_tag}", "zero-pair")]}
    for k in ks:
        lv[k] = [(f"fit:{dom}-train:{k}", f"demo-{tab}-k{k}{sfx}", f"val-demo-{tab}-k{k}{sfx}", "rotation")]
        if k in ANCHORED:
            lv[k] += [(zp.format(f"+k{k}w{w}"), anchored_tag.format(k=k, w=w), "val-" + anchored_tag.format(k=k, w=w), f"anchored-w{w}")
                      for w in WS]  # fmt: skip
    return lv


def _new(tab, dom, decoder=False):
    """Levels of a tab as scripts/slurm/domain_levels.sh captions it, or None before its training pairs exist."""
    import pandas as pd

    f = ROOT / "data/domains" / f"{dom}-train" / "val.parquet"
    if not f.exists():
        return None
    n = len(pd.read_parquet(f, columns=["path"]))
    ks = tuple(sorted({k for k in (*ANCHORED, 3000, 10000) if k <= n} | {n}))
    how, sfx = ("dec", "-mbr32") if decoder else ("retrieve", "")
    return _domain(tab, dom, zp_seed(dom), sfx, f"{tab}-zp-views-{how}{sfx}", f"{tab}-zpk-views-{how[:3]}-k{{k}}w{{w}}{sfx}", ks)


#: signal tabs, each scored by its module's ``score``
SIGNAL_TABS = ("eeg", "wearable", "lungsound", "bioacoustics", "insectfrog")
LEVELS = {"photo": _photo()}
LEVELS |= {t: lv for t, lv in {"aerial": _new("aerial", "remote_sensing", decoder=True), "sound": _new("sound", "audiocaps"),
                                "physics": _new("physics", "physics")}.items() if lv}  # fmt: skip
LEVELS |= {t: lv for t in SIGNAL_TABS if (lv := _new(t, t))}


class WPMap:
    """A saved Wasserstein Procrustes map, applied as ``domain.caption`` does."""

    def __init__(self, W, mean_x, mu, scale):
        self.W, self.mean_x, self.mu, self.scale = W, mean_x, mu, scale

    def __call__(self, a):
        return self.mu + (F.normalize(a.float() - self.mean_x, dim=-1) @ self.W).double() * self.scale


def _load_level(path):
    d = torch.load(path)
    return WPMap(**d) if "W" in d else Rotation(**d)


def _level_map(dom, model, mapping, text_domain):
    """A level's map as tensors and, for a saved map, the ``(text domain, model)`` of its corpus."""
    if not mapping.endswith(".pt"):
        rot = domain.rotation(dom, model, mapping, text_domain)
        return {"R": rot.R, "mu_a": rot.mu_a, "mu_b": rot.mu_b}, None
    from prh import pairfree

    m, meta = pairfree.Map.load(ROOT / mapping), torch.load(ROOT / mapping)
    assert Path(meta["model"]).resolve() == Path(model).resolve(), f"{mapping} maps into {meta['model']}, not {model}"
    td = meta.get("text_domain", dom)
    y = domain.corpus(td, meta["model"]).double()
    return {"W": m.W, "mean_x": m.mean_x, "mu": y.mean(0), "scale": (y - y.mean(0)).norm(dim=1).median()}, (td, meta["model"])


#: score levels are chosen and reported by (default CIDEr)
METRIC = {"physics": "score"}
METRIC |= {t: importlib.import_module(f"platonic.modalities.{t}").PRIMARY for t in SIGNAL_TABS}


def _level_score(name, dom, tag, split):
    """Scores of a level's captions (:data:`METRIC`, else CIDEr), None if not scored yet."""
    log = domain.RUNS / dom / "captions.txt"
    if not tag or not log.exists() or f" map={tag} " not in log.read_text():
        return None
    m = _measured(dom, tag)
    if name not in METRIC:
        return {k: round(100 * v, 1) for k, v in m["scores"].items() if k == "CIDEr" or (k.islower() and k != "words")}
    d, cider = json.loads(Path(m["captions"]).read_text()), round(100 * m["scores"]["CIDEr"], 1)
    return score_rows(name, d, split) | {"CIDEr": cider}


def score_rows(name, d, split):
    """A tab's :data:`METRIC` scores of caption rows ``d`` (dicts with ``path``, ``pred``, ``refs``)."""
    from platonic import reports

    if name in SIGNAL_TABS:
        return {k: round(v, 3) for k, v in importlib.import_module(f"platonic.modalities.{name}").score(d).items() if isinstance(v, float)}
    r = reports.physics_scores(d, split)
    return {k: round(r[k], 3) for k in ("score", "system", "params")}


def choose_levels(name, dom, L=None):
    """Per number of pairs, the candidate chosen on validation; returns (levels, anchored weight, missing tags).

    A level keeps a smaller level's choice when that scores higher on validation."""
    import statistics

    key, L = METRIC.get(name, "CIDEr"), L or LEVELS[name]  # L: other candidates (another draw of the pairs)
    val = {(k, i): _level_score(name, dom, c[2], "val") if c[2] else None for k, cs in L.items() for i, c in enumerate(cs)}
    fams = sorted({c[3] for cs in L.values() for c in cs if c[3].startswith("anchored")})
    both = [k for k, cs in L.items() if fams and all(any(c[3] == f and val[k, i] for i, c in enumerate(cs)) for f in fams)]
    mean = {f: statistics.mean(val[k, i][key] for k in both for i, c in enumerate(L[k]) if c[3] == f) for f in fams if both}
    w = max(mean, key=mean.get) if mean else None
    print(f"[{name}] anchored weight on val (mean over {both}): {mean} -> {w}", flush=True)
    levels, prev, missing = [], None, []
    for k in sorted(k for k in L if k >= KMIN):
        cands = [(i, c) for i, c in enumerate(L[k]) if c[3] in ("rotation", w)]
        scored = [(val[k, i][key], i, c) for i, c in cands if val[k, i]]
        if scored:
            score, i, c = max(scored, key=lambda x: x[0])
        elif len(cands) == 1:  # never scored on val: kept
            score, i, c = None, *cands[0]
        else:
            print(f"[{name}] {k} pairs: no candidate scored on val yet, left out", flush=True)
            continue
        mapping, tag, vtag, fam = c
        lv = {"pairs": k, "method": fam.split("-w")[0], "mapping": mapping, "tag": tag, "val_tag": vtag, "val": val[k, i],
              "fitted_on": k}
        if prev and score is not None and prev["val"] and prev["val"][key] > score:  # a smaller level is better on val
            lv |= {kk: prev[kk] for kk in ("method", "mapping", "tag", "val_tag", "val", "fitted_on")}
        test = _level_score(name, dom, lv["tag"], "test")
        if test is None:
            print(f"[{name}] {k} pairs: {lv['tag']} not scored on test yet, left out", flush=True)
            missing.append(lv["tag"])
            continue
        lv |= {"test": test, "weight": w if lv["method"] == "anchored" else None}
        levels.append(lv)
        prev = lv if lv["val"] else prev
        print(f"[{name}] {k} pairs: {lv['method']} (fitted on {lv['fitted_on']}) {lv['mapping']} test {test} val {lv['val']}", flush=True)
    if missing:
        print(f"[{name}] missing test captions: {' '.join(missing)}", flush=True)
    return levels, w, missing


def _measured(dom, tag):
    """The ``captions.txt`` line of a tag, its scores and its captions file."""
    if not tag:
        return None
    line = [x for x in (domain.RUNS / dom / "captions.txt").read_text().splitlines() if f" map={tag} " in x][-1]
    parts = line.split(" | ")
    scores = dict(zip(parts[0].split(": ", 1)[1].split()[::2], map(float, parts[0].split(": ", 1)[1].split()[1::2])))
    for p in parts[1:]:  # "<dataset> BLEU-4 x CIDEr y"
        name, *kv = p.split()
        scores[name] = float(kv[kv.index("CIDEr") + 1])
    return {"line": line, "scores": scores, "captions": str(ROOT / domain.RUNS / dom / f"captions-{tag}.json")}
