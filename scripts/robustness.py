"""Robustness of the few-pair comparison -> runs/domains/robustness.json: corpus floors (``floors``), and means and
paired bootstraps over draws of the k pairs (``draws``) or over the 10 pairs chosen from the anchor (``sel``, after
``draws``; also data/comparison_sel.csv, beside the random draws).

    python -m scripts.robustness floors|draws|sel
"""

import importlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from platonic import reports
from platonic.modalities import physics

ROOT = Path(__file__).resolve().parents[1]

#: tab -> (our domain, VLM benchmark, corpus)
TABS = {"physics": ("physics", "physics-imglast", "physics"), "eeg": ("eeg", "eeg-img", "eeg"),
        "wearable": ("wearable", "wearable-img", "wearable"), "lungsound": ("lungsound", "lungsound", "lungsound"),
        "bioacoustics": ("bioacoustics", "bioacoustics", "bioacoustics"), "insectfrog": ("insectfrog", "insectfrog", "insectfrog")}  # fmt: skip
SIGNALS = ("eeg", "wearable", "lungsound", "bioacoustics", "insectfrog")
VLMS = ("qwen3.8-27b", "gemma-4-31b", "qwen3-omni-30b", "gemma-4-12b")
OUT = ROOT / "runs/domains/robustness.json"
B = 2000


class Metric:
    """A domain's reported metric(s) on any subset of a fixed list of test rows."""

    def __init__(self, tab, rows):
        self.tab, self.n = tab, len(rows)
        if tab == "lungsound":  # macro-F1 over findings with at least 20 references
            mod = importlib.import_module("platonic.modalities.lungsound")
            P, G = [mod.findings(r["pred"]) for r in rows], [mod.findings(r["refs"][0]) for r in rows]
            self.P = np.array([[f in p for f in mod.FINDINGS] for p in P])
            self.G = np.array([[f in g for f in mod.FINDINGS] for g in G])
        elif tab in SIGNALS:  # one label per row ("None": none named)
            mod = importlib.import_module(f"platonic.modalities.{tab}")
            if tab in ("bioacoustics", "insectfrog"):
                self.g = np.array([str(next(p for p in (mod.parse(x) for x in r["refs"]) if p)) for r in rows])
                self.p = np.array([str(mod.parse(r["pred"])) for r in rows])
            else:
                f = mod.stage if tab == "eeg" else mod.activity
                self.p, self.g = (np.array([str(f(t)) for t in ts]) for ts in ([r["pred"] for r in rows], [r["refs"][0] for r in rows]))
        else:
            ref = pd.read_parquet(ROOT / "data/domains/physics/test.parquet")
            ref = {i: json.loads(p) if isinstance(p, str) else p for i, p in zip(ref.id, ref.params)}
            keys = sorted({f"{s}/{p}" for s, (ps, *_) in physics.SYSTEMS.items() for p in ps})
            self.sys, self.H = np.zeros(len(rows)), np.full((len(rows), len(keys)), np.nan)
            for i, r in enumerate(rows):
                p, got = ref[Path(r["path"]).stem], physics.parse(r["pred"])
                self.sys[i] = got["system"] == p["system"]
                for q in physics.SYSTEMS[p["system"]][0]:
                    want = physics.bin_of(q, p[q]) if q in physics.GRIDS else p[q]
                    self.H[i, keys.index(f"{p['system']}/{q}")] = got[q] is not None and got[q] == want

    def __call__(self, idx=None):
        idx = np.arange(self.n) if idx is None else idx
        if self.tab == "lungsound":
            P, G = self.P[idx], self.G[idx]
            a, b, c = (P & G).sum(0), (P & ~G).sum(0), (~P & G).sum(0)
            return {"macro_f1": float((2 * a / np.maximum(2 * a + b + c, 1))[a + c >= 20].mean())}
        if self.tab in ("bioacoustics", "insectfrog"):
            return {"species_acc": float((self.p[idx] == self.g[idx]).mean())}
        if self.tab in SIGNALS:  # balanced accuracy over the reference classes
            p, g = self.p[idx], self.g[idx]
            cls = [c for c in np.unique(g) if self.tab == "eeg" or c != "None"]
            return {"stage_bal" if self.tab == "eeg" else "balanced": float(np.mean([(p[g == c] == c).mean() for c in cls]))}
        s, H = self.sys[idx].mean(), self.H[idx]
        return {"score": float((s + np.nanmean(np.nanmean(H, 0))) / 2)}

    def resample(self, rng):
        return rng.integers(0, self.n, self.n)


def check(tab, rows, m):
    """The per-row metric equals the reported one on the full test set."""
    full = m()
    if tab in SIGNALS:
        mod = importlib.import_module(f"platonic.modalities.{tab}")
        assert abs(mod.score(rows)[mod.PRIMARY] - full[mod.PRIMARY]) < 1e-3, (mod.score(rows)[mod.PRIMARY], full)
    else:
        assert abs(reports.physics_scores(rows)["score"] - full["score"]) < 1e-9, full
    return full


def ours(tab):
    """{k: caption rows} of the levels chosen on validation."""
    from platonic import levels as bundle

    if tab not in bundle.LEVELS:  # levels not made yet
        return {}
    levels, _, _ = bundle.choose_levels(tab, TABS[tab][0])
    return {lv["pairs"]: json.loads((ROOT / "runs/domains" / TABS[tab][0] / f"captions-{lv['tag']}.json").read_text()) for lv in levels if lv["pairs"] <= 3000}


def vlms(tab, arm):
    """{model: {k: test rows}} of each VLM's validation-chosen configuration."""
    bench = TABS[tab][1]
    f = ROOT / "runs/domains" / bench / f"vlm_choice-{arm}.json"
    choice = json.loads(f.read_text()) if f.exists() else {}
    out = {}
    for model in VLMS:
        for g in (ROOT / "runs/domains" / bench).glob(f"vlm-{model}-ft-k*-ft.json"):
            out.setdefault(model, {})[int(re.search(r"-k(\d+)-", g.name)[1])] = g
        for k, c in choice.get(model, {}).items():
            if "/" not in k and c.get("tested") is not False and (ROOT / c["test"]).exists():
                out.setdefault(model, {})[int(k)] = ROOT / c["test"]
    return {m: {k: json.loads(p.read_text()) for k, p in v.items()} for m, v in out.items()}


def floors():
    res = {}
    for tab, (dom, _, text) in TABS.items():
        rows = next(iter(next(iter(vlms(tab, "tuned").values())).values()))  # the same test rows in every file
        corpus = [" ".join(str(t).split()) for t in pd.read_parquet(ROOT / "data/domains" / text / "text.parquet", columns=["text"]).text]
        draws = []
        for seed in range(10):
            pick = np.random.default_rng(seed).integers(0, len(corpus), len(rows))
            r = [x | {"pred": corpus[j]} for x, j in zip(rows, pick)]
            draws.append(check(tab, r, Metric(tab, r)))
        mode = Counter(corpus).most_common(1)[0][0]
        const = [x | {"pred": mode} for x in rows]
        res[tab] = {"random_corpus": {k: [float(np.mean([d[k] for d in draws])), float(np.std([d[k] for d in draws]))] for k in draws[0]},
                    "constant": check(tab, const, Metric(tab, const)), "constant_text": mode[:200]}  # fmt: skip
        print(tab, json.dumps(res[tab]), flush=True)
    return res


def baselines(tab, dom, ks, ids):
    """(who, draw, k, test caption rows, validation score) of every training-free baseline and ours-plus found on the draws
    ``ids``."""
    seen = set()
    for f, folder, prefix in [(ROOT / "runs/domains" / dom / "baselines.json", "baselines", "base-"),
                              *[(f, "plus", "") for f in sorted((ROOT / "runs/domains" / dom).glob("plus-d*.json"))]]:
        res = json.loads(f.read_text()) if f.exists() else {}
        for tag, r in res.items():
            assert (prefix, tag) not in seen, f"{tag} in two registries of {dom}: stale file?"
            seen.add((prefix, tag))
            if r["k"] in ks and r["draw"] in ids:
                rows = json.loads((ROOT / "runs/domains" / dom / folder / f"{tag}-test.json").read_text())
                yield f"{prefix}{r['method']}", r["draw"], r["k"], rows, r["val_chosen"]


def compare(tab, o, by_d, key):
    """Paired bootstrap of the mean difference between ``o`` and ``by_d`` ({draw: caption rows}), resampled per draw."""
    common = sorted(set(o) & set(by_d))
    if not common:
        return None
    for d in common:  # paired by index: same test rows, same order
        assert [Path(r["path"]).stem for r in o[d]] == [Path(r["path"]).stem for r in by_d[d]], (tab, d)
    rng = np.random.default_rng(0)
    mo = {d: Metric(tab, o[d]) for d in common}
    mv = {d: Metric(tab, by_d[d]) for d in common}
    keys = list(mo[common[0]]())  # same resamples for every metric
    diffs = {m: [] for m in keys}
    for _ in range(B):
        pairs = [(mo[d](i), mv[d](i)) for d in common for i in [mo[d].resample(rng)]]
        for m in keys:
            diffs[m].append(np.mean([a[m] - b[m] for a, b in pairs]))
    by = {m: {"diff": float(np.mean([mo[d]()[m] - mv[d]()[m] for d in common])),
              "ci95": [float(np.percentile(diffs[m], 2.5)), float(np.percentile(diffs[m], 97.5))]} for m in keys}  # fmt: skip
    return {"draws": common, **by[key], "by_metric": by}


def draws(arm, ks=(10, 30, 100, 300), n=3, ids=None):
    """Ours, the VLMs and the baselines over draws of the k pairs: mean, standard deviation and paired bootstrap. ``ids``:
    the draws (default 0 .. n - 1; d >= 100: the pairs chosen from the anchor, on which each VLM fine-tune chose its epoch
    on validation itself)."""
    from platonic import levels as bundle

    res, ids = {}, tuple(range(n)) if ids is None else tuple(ids)
    for tab, (dom, bench, _) in TABS.items():
        per = {}
        fam = bundle.choose_levels(tab, dom)[1] if tab in bundle.LEVELS else None  # draw 0's anchored weight
        w = int(fam.split("-w")[1]) if fam else 100
        for d in ids:
            if d == 0:
                o = ours(tab)
            else:
                if tab not in bundle.LEVELS:
                    continue  # levels not made yet
                seed = bundle.zp_seed(dom)
                L = {k: [(f"fit:{dom}-train:{k}:{d}", f"demo-{tab}-k{k}-d{d}", f"val-demo-{tab}-k{k}-d{d}", "rotation"),
                         (f"runs/domains/{dom}/map-zpV-views+k{k}d{d}w{w}-wp-s{seed}.pt", f"{tab}-zpk-views-ret-k{k}d{d}w{w}",
                          f"val-{tab}-zpk-views-ret-k{k}d{d}w{w}", f"anchored-w{w}")] for k in ks}  # fmt: skip
                levels, _, missing = bundle.choose_levels(tab, dom, L)
                o = {lv["pairs"]: json.loads((ROOT / "runs/domains" / dom / f"captions-{lv['tag']}.json").read_text()) for lv in levels}
            for k in ks:
                if k in o:
                    per.setdefault(k, {}).setdefault("ours", {})[d] = o[k]
        f = ROOT / "runs/domains" / bench / "vlm_choice-draws.json"
        choice = json.loads(f.read_text()) if f.exists() else {}
        best = json.loads((ROOT / "runs/domains" / bench / f"vlm_choice-{arm}.json").read_text()) if (ROOT / "runs/domains" / bench / f"vlm_choice-{arm}.json").exists() else {}
        val = {}  # (model, draw) -> {k: validation score}
        for model, cs in choice.items():
            for kd, c in cs.items():
                k, d = int(kd.split("/")[0]), int(kd.split("/")[1].rsplit("-d", 1)[1])
                if d in ids and (ROOT / c["test"]).exists():
                    per.setdefault(k, {}).setdefault(model, {})[d] = json.loads((ROOT / c["test"]).read_text())
                    val.setdefault((model, d), {})[k] = c["val"]
            for k, c in best.get(model, {}).items():  # draw 0: the chosen configuration
                if 0 in ids and int(k) in per and (ROOT / c["test"]).exists():
                    per[int(k)].setdefault(model, {})[0] = json.loads((ROOT / c["test"]).read_text())
                    val.setdefault((model, 0), {})[int(k)] = c["val"]
        for d in (d for d in ids if d >= 100):  # selected pairs: one fine-tune per VLM and draw
            for model in VLMS:
                for k in ks:
                    g = sorted((ROOT / "runs/domains" / bench).glob(f"vlm-{model}-*-d{d}-k{k}-e*-ft.json"))
                    assert len(g) <= 1, g
                    if g:
                        per.setdefault(k, {}).setdefault(model, {})[d] = json.loads(g[0].read_text())
        for who, d, k, rows, v in baselines(tab, dom, ks, ids):
            per.setdefault(k, {}).setdefault(who, {})[d] = rows
            val.setdefault((who, d), {})[k] = v
        for (model, d), v in val.items():  # envelope, as in scripts/curves.py
            top = None
            for k in sorted(v):
                top = k if top is None or v[k] >= v[top] else top
                per[k][model][d] = per[top][model][d]
        for k, methods in sorted(per.items()):
            for who, by_d in methods.items():
                vals = {d: Metric(tab, rows)() for d, rows in by_d.items()}
                key = next(iter(next(iter(vals.values()))))
                res.setdefault(tab, {}).setdefault(str(k), {})[who] = {
                    "draws": {str(d): v for d, v in vals.items()}, "mean": float(np.mean([v[key] for v in vals.values()])),
                    "sd": float(np.std([v[key] for v in vals.values()])), "metric": key,
                    "complete": sorted(vals) == sorted(ids)}  # mean and sd over all n draws (as ours) or not  # fmt: skip
            if "ours" not in res.get(tab, {}).get(str(k), {}):
                continue
            key = res[tab][str(k)]["ours"]["metric"]
            for who, by_d in methods.items():
                if who != "ours" and (c := compare(tab, methods.get("ours", {}), by_d, key)):
                    res[tab][str(k)][who]["vs_ours"] = c
                if who not in ("ours", "ours-plus") and (c := compare(tab, methods.get("ours-plus", {}), by_d, key)):
                    res[tab][str(k)][who]["vs_ours_plus"] = c
            print(tab, k, {w: (round(v["mean"], 3), round(v["sd"], 3), v.get("vs_ours", {}).get("ci95")) for w, v in res[tab][str(k)].items()}, flush=True)
    return res


def sel(arm, ids=(100, 101, 102)):
    """The comparison at 10 pairs on the pairs chosen from the anchor (scripts/select_pairs.py) beside the random draws
    (``draws-<arm>``) -> data/comparison_sel.csv."""
    res, rand = draws(arm, ks=(10,), ids=ids), json.loads(OUT.read_text())[f"draws-{arm}"]
    r3 = lambda x: None if x is None else round(x, 3)  # noqa: E731

    def ci(c, p):  # ours-plus minus the method, and its 95% interval
        vals = (c["diff"], *c["ci95"]) if c else (None,) * 3
        return dict(zip((f"{p}_ours_plus_minus_it", f"{p}_ci95_low", f"{p}_ci95_high"), map(r3, vals)))

    rows = []
    for tab, by_k in res.items():
        for k, methods in by_k.items():
            old = rand.get(tab, {}).get(k, {})
            for who, r in methods.items():
                if who not in ("ours", "ours-plus", *VLMS):
                    continue
                o = old.get(who) if "ours-plus" in old and who in old and (old[who]["complete"] or who in VLMS) else None
                c, m = r.get("vs_ours_plus"), r["metric"]
                f1 = r3(c["by_metric"]["micro_f1"]["diff"]) if c and "micro_f1" in c["by_metric"] else None
                rows.append({"domain": tab, "pairs": int(k), "method": who, "metric": m, "sel_mean": r3(r["mean"]), "sel_sd": r3(r["sd"]),
                             "sel_draws": len(r["draws"]), **{f"sel_d{d}": r3(r["draws"].get(str(d), {}).get(m)) for d in ids},
                             "rand_mean": r3(o["mean"]) if o else None, "rand_sd": r3(o["sd"]) if o else None,
                             "rand_draws": len(o["draws"]) if o else None, "sel_minus_rand": r3(r["mean"] - r3(o["mean"])) if o else None,
                             **ci(c, "sel"), "sel_micro_f1_diff": f1,
                             **ci(o and o.get("vs_ours_plus"), "rand"), "source": f"scripts/robustness.py sel (random: draws-{arm})"})  # fmt: skip
    d = pd.DataFrame(rows).sort_values(["domain", "pairs", "method"]).reset_index(drop=True)
    d.to_csv(ROOT / "data/comparison_sel.csv", index=False)
    print(d.drop(columns="source").to_string(index=False), flush=True)
    return res


if __name__ == "__main__":
    cmd, arm = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "tuned")
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out[cmd if cmd == "floors" else f"{cmd}-{arm}"] = {"floors": floors, "draws": draws, "sel": sel}[cmd](*([] if cmd == "floors" else [arm]))
    OUT.write_text(json.dumps(out, indent=1))
