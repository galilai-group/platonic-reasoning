"""Every VLM test file of the comparison domains scored by the domain's reported metric (X-rays: scripts/cxr_curve.py).

    python -m scripts.vlm_summary [domain ...]     # -> printed table, runs/domains/vlm_summary.json
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from platonic import reports  # noqa: E402

D = ROOT / "runs/domains"
METRIC = {"physics-img": "system + parameters", "physics-imglast": "system + parameters",
          "coco-karpathy": "CIDEr", "remote_sensing": "CIDEr", "audiocaps": "CIDEr",
          "eeg-img": "sleep stage balanced acc.", "wearable-img": "activity balanced acc.", "lungsound": "macro-F1",
          "bioacoustics": "species acc.", "insectfrog": "species acc."}  # fmt: skip
CAPTIONS = ("coco-karpathy", "remote_sensing", "audiocaps")


def score(dom, f):
    g = json.loads(f.read_text())
    if dom.startswith("physics-img"):
        return reports.physics_scores(g, "test")["score"]
    import importlib  # views.<corpus>.score of the signal domains

    from scripts.vlm_baselines import corpus_of

    m = importlib.import_module(f"platonic.modalities.{corpus_of(dom)}")
    return m.score(g)[m.PRIMARY]


def cider(dom):
    """{model=... prompt=...: CIDEr} from the last pooled line of each setting."""
    out = {}
    for line in (D / dom / "vlm.txt").read_text().splitlines():
        m = re.match(rf"{dom} model=(\S+) prompt=(\S+) n=\d+: .*CIDEr ([\d.]+)", line)
        if m:
            out[f"{m[1]}|{m[2]}"] = float(m[3]) * (100 if float(m[3]) < 5 else 1)
    return out


def main(doms):
    res = {}
    for dom in doms:
        if not (D / dom).exists():
            continue
        if dom in CAPTIONS:
            res[dom] = cider(dom)
        else:
            res[dom] = {f.stem.removeprefix("vlm-"): score(dom, f) for f in sorted((D / dom).glob("vlm-*.json"))}
        print(f"== {dom} ({METRIC[dom]})")
        for k, v in sorted(res[dom].items()):
            print(f"  {k:<48} {v:.4f}" if v is not None else f"  {k:<48} -")
    old = json.loads((D / "vlm_summary.json").read_text()) if (D / "vlm_summary.json").exists() else {}
    (D / "vlm_summary.json").write_text(json.dumps(old | res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or list(METRIC))
