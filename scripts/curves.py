"""Every domain's pairs curve, ours against the open VLMs, on the domain's reported metric -> runs/domains/curves.json.

Ours from platonic.levels, the VLMs from runs/domains/vlm_summary.json, the X-rays from scripts/cxr_curve.py.

    python -m scripts.curves      # after scripts/vlm_summary.py (and scripts/cxr_curve.py for the X-rays)
"""

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "runs/domains"
#: tab -> (bundle domain, VLM benchmarks or renderings)
TABS = {"photo": ("coco-karpathy-gl7", ["coco-karpathy"]), "aerial": ("remote_sensing", ["remote_sensing"]),
        "sound": ("audiocaps", ["audiocaps"]), "physics": ("physics", ["physics-img", "physics-imglast"]),
        "eeg": ("eeg", ["eeg-img"]), "wearable": ("wearable", ["wearable-img"]), "lungsound": ("lungsound", ["lungsound"]),
        "bioacoustics": ("bioacoustics", ["bioacoustics"]), "insectfrog": ("insectfrog", ["insectfrog"])}  # fmt: skip
MODELS = ("qwen3.8-27b", "gemma-4-31b", "gemma-4-12b", "qwen3-omni-30b", "qwen2.5-vl-7b")
# configurations chosen on validation: chosen(), scripts/vlm_select.py


def vlm_rows(scores, model):
    """{k: score} of one model on one benchmark (k = 0: the better prompt)."""
    out = {}
    for name, v in scores.items():
        name = name.replace("|", "-")  # "<model>|<prompt>" / "<model>-ft-k<k>-e<e>|ft"
        if v is None:
            continue
        if re.fullmatch(rf"{re.escape(model)}-(zs|hint)", name):
            out[0] = max(out.get(0, v), v)
        elif m := re.fullmatch(rf"{re.escape(model)}-ft-k(\d+)-e\d+(-ft)?", name):
            out[int(m[1])] = v
    return out


def val_by_k(model, bench):
    """{k: validation score of the chosen fine-tune}."""
    from scripts.vlm_finetune import select

    pre = "" if model == "qwen2.5-vl-7b" else f"{model}-"
    out = {}
    for d in (ROOT / "runs/vlm_ft").glob(f"{pre}{bench}-k*"):
        m = re.fullmatch(rf"{re.escape(pre + bench)}-k(\d+)", d.name)
        es = [select(bench, json.loads(f.read_text())) for f in d.glob("val-e*.json")] if m else []
        if es:
            out[int(m[1])] = max(es)
    return out


def envelope(test, val):
    """{k: test score}, where a fine-tune worse on validation than one on fewer pairs keeps that one's score."""
    out, best = {}, None
    for k in sorted(test):
        if k == 0:
            out[0] = test[0]
            continue
        if best is None or val.get(k, -1.0) >= val.get(best, -1.0):
            best = k
        out[k] = test[best]
    return out


def chosen(summary, bench, model, arm, test, val):
    """The validation-chosen configurations (scripts/vlm_select.py) and the k they cover."""
    f = D / bench / f"vlm_choice-{arm}.json"
    if not f.exists():
        return test, val, []
    test, val, ks = dict(test), dict(val), []
    for k, c in json.loads(f.read_text()).get(model, {}).items():
        name = Path(c["test"]).stem.removeprefix("vlm-")
        if "/" not in k and summary.get(bench, {}).get(name) is not None:
            test[int(k)], val[int(k)] = summary[bench][name], c["val"]
            ks.append(int(k))
    return test, val, sorted(ks)


def main():
    from platonic import levels as bundle

    summary = json.loads((D / "vlm_summary.json").read_text())
    res = {}
    for tab, (dom, benches) in TABS.items():
        r = res[tab] = {"ours": {}, "vlm": {}}
        if tab in bundle.LEVELS:
            key = bundle.METRIC.get(tab, "CIDEr")
            levels, w, missing = bundle.choose_levels(tab, dom)
            r["ours"] = {lv["pairs"]: {"test": lv["test"][key], "val": lv["val"][key] if lv["val"] else None,
                                       "method": lv["method"], "fitted_on": lv["fitted_on"]} for lv in levels}  # fmt: skip
            r["weight"], r["missing"] = w, missing
        for model in MODELS:
            rows = {b: vlm_rows(summary.get(b, {}), model) for b in benches}
            rows = {b: x for b, x in rows.items() if x}
            if not rows:
                continue
            # the rendering with the better mean validation score
            byk = {b: val_by_k(model, b) for b in rows if any(k for k in rows[b])}
            common = set.intersection(*(set(v) for v in byk.values())) if byk else set()
            ft = {b: statistics.mean(v[k] for k in common) if common else None for b, v in byk.items()}
            pick = max(ft, key=lambda b: ft[b] if ft[b] is not None else -1) if ft else next(iter(rows))
            test, val = {k: v for k, v in rows[pick].items() if v is not None}, val_by_k(model, pick)
            test, val, tuned = chosen(summary, pick, model, "tuned", test, val)
            curve = envelope(test, val)
            curve[0] = max(x[0] for x in rows.values() if 0 in x) if any(0 in x for x in rows.values()) else None
            r["vlm"][model] = {"rendering": pick, "val_by_rendering": ft, "tuned_k": tuned, **{str(k): v for k, v in sorted(curve.items()) if v is not None}}
    cxr = D / "cxr/findings_curve.json"
    if cxr.exists():
        c = json.loads(cxr.read_text())
        r = res["cxr"] = {"ours": {int(k): {"test": v["test"][0], "val": v["val"][0], "method": v["method"]} for k, v in c["ours"].items()},
                          "vlm": {}, "weight": c.get("weight")}  # fmt: skip
        for model in MODELS:
            rows = vlm_rows({k: v["test"][0] for k, v in c.get("VLM", {}).items()}, model)
            if rows:
                r["vlm"][model] = {str(k): v for k, v in sorted(rows.items())}
    (D / "curves.json").write_text(json.dumps(res, indent=1, default=str))
    for tab, r in res.items():
        print(f"== {tab}  ours " + "  ".join(f"{k}:{v['test']:.3g}" for k, v in sorted(r["ours"].items())))
        for model, c in r["vlm"].items():
            print(f"   {model:<16} " + "  ".join(f"{k}:{v:.3g}" for k, v in c.items() if k.isdigit()) + f"  [{c.get('rendering', '')}]")


if __name__ == "__main__":
    main()
