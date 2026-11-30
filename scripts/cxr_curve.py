"""Chest X-ray pairs curve of ours and the fine-tuned VLMs, scored by CheXbert findings (paper/tables.py cxr_findings).

    python -m scripts.cxr_curve      # -> runs/domains/cxr/findings_curve.json, printed table
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from platonic import chexbert  # noqa: E402

D = ROOT / "runs/domains/cxr"
KS, WS = (10, 30, 100, 300, 1000), (1, 10, 100)
ABNORMAL = [c for c in chexbert.CONDITIONS if c != "No Finding"]
_refs = {}


def score(tag, split):
    """(macro-F1 abnormal, micro-F1 14) of ``captions-[val-]<tag>.json``, or None."""
    f = D / f"captions-{'val-' if split == 'val' else ''}{tag}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    key = tuple(x["refs"][0] for x in d)
    if key not in _refs:
        _refs[key] = chexbert.label(list(key))
    pred = chexbert.label([x["pred"] for x in d])
    micro, _, _ = chexbert.f1(pred, _refs[key])
    _, macro, _ = chexbert.f1(pred, _refs[key], ABNORMAL, 10 if split == "test" else 3)
    return round(macro, 4), round(micro, 4)


def main():
    rows = {"zero-pair": {0: "cxr-zp-views-retrieve"}}
    rows |= {f"anchored-w{w}": {k: f"cxr-zpk-views-ret-k{k}w{w}" for k in KS} for w in WS}
    rows["rotation"] = {k: f"demo-cxr-k{k}" for k in (*KS, 2063)}
    res = {m: {k: {"tag": t, "val": score(t, "val"), "test": score(t, "test")} for k, t in r.items()} for m, r in rows.items()}
    for p in sorted(D.glob("vlm-*.json")):  # test only: their epoch is chosen inside
        d = json.loads(p.read_text())
        key = tuple(x["refs"][0] for x in d)
        if key not in _refs:
            _refs[key] = chexbert.label(list(key))
        pred = chexbert.label([x["pred"] for x in d])
        micro, _, _ = chexbert.f1(pred, _refs[key])
        _, macro, _ = chexbert.f1(pred, _refs[key], ABNORMAL, 10)
        res.setdefault("VLM", {})[p.stem.removeprefix("vlm-")] = {"test": (round(macro, 4), round(micro, 4))}
    # ours: w on validation, then per level the validation-best map, never falling
    means = {w: [res[f"anchored-w{w}"][k]["val"] for k in KS] for w in WS}
    means = {w: sum(v[0] for v in vs) / len(vs) for w, vs in means.items() if all(vs)}
    w = max(means, key=means.get) if means else None
    ours, best = {}, None
    for k in (0, *KS, 2063):
        cands = [(m, res[m][k]) for m in ("zero-pair", f"anchored-w{w}", "rotation") if k in res[m] and res[m][k]["val"]]
        if not cands:
            continue
        m, r = max(cands, key=lambda c: c[1]["val"][0])
        if best and best[1]["val"][0] > r["val"][0]:
            m, r = best
        best = (m, r)
        ours[k] = {"method": m, **r}
    res["ours"] = ours
    res["weight"] = w
    (D / "findings_curve.json").write_text(json.dumps(res, indent=1))
    print(f"w = {w} (mean val macro-F1 {means})")
    for k, r in ours.items():
        print(f"ours {k:>5} {r['method']:<14} val {r['val']} test {r['test']}")
    for name, r in sorted(res.get("VLM", {}).items()):
        print(f"VLM {name:<40} test {r['test']}")


if __name__ == "__main__":
    main()
