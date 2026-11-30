"""Cross-modal retrieval with our captioners' maps, from 10 pairs on -> runs/domains/retrieval_ours.json.

Maps are chosen on validation as for captioning.

    python -m scripts.retrieval_ours [tab ...]     # default: eeg wearable physics lungsound
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from platonic import domain, reports
from platonic import levels as bundle
from platonic.runs import resolve
from prh import features

ROOT = Path(__file__).resolve().parents[1]
TABS = ("eeg", "wearable", "physics", "lungsound")
KMAX = 3000
#: validation metric: text->item R@10, which a constant answer cannot game
KEY = "t2i@10"


def jepa(tab):
    """The domain's Platonic JEPA and the domain of its texts."""
    return resolve(f"jepa-{tab}"), tab


def candidates(tab):
    """{k: [(mapping, family)]} for 10 <= k <= KMAX, without the zero-pair map."""
    return {k: [(c[0], c[3]) for c in cs if c[3] != "zero-pair"] for k, cs in bundle.LEVELS[tab].items() if 10 <= k <= KMAX}


def mapped(dom, model, mapping, td):
    """Anchor features of the val+test rows through a level's map, and the centre of the text side."""
    m, _ = bundle._level_map(dom, model, mapping, td)
    a = domain.anchor(dom).double()
    if "W" in m:  # a saved Wasserstein Procrustes map
        return bundle.WPMap(**m)(a).float(), m["mu"].float()
    return bundle.Rotation(**m)(a).float(), m["mu_b"].float()


def main(tabs):
    out_f = ROOT / "runs/domains/retrieval_ours.json"
    res = json.loads(out_f.read_text()) if out_f.exists() else {}
    for tab in tabs:
        dom = tab
        model, td = jepa(tab)
        rows = domain.pairs(dom)
        test = torch.tensor(rows.test.to_numpy())
        caps = [str(c[0]) for c in rows.captions]
        t = features.embed_texts(model, caps).float()
        scored = {}
        for k, cs in candidates(tab).items():
            for mapping, fam in cs:
                if mapping.endswith(".pt") and not (ROOT / mapping).exists():
                    continue
                try:
                    z, mu = mapped(dom, model, mapping, td)
                except FileNotFoundError as e:  # training features not cached yet
                    print(f"[{tab}] {k} {fam}: skipped ({e})", flush=True)
                    continue
                zz, tt = F.normalize(z - mu, dim=1), F.normalize(t - mu, dim=1)
                r = {}
                for split, mask in (("val", ~test), ("test", test)):
                    sim = zz[mask] @ tt[mask].T
                    r[split] = reports.retrieval_scores(sim, [c for c, m in zip(caps, mask.tolist()) if m])
                scored[(k, fam)] = {"mapping": mapping, **r}
                print(f"[{tab}] {k:>5} {fam:<14} val {r['val'][KEY]:.3f} test {r['test'][KEY]:.3f}", flush=True)
        # choice on validation only, by KEY
        ks = sorted({k for k, _ in scored})
        fams = sorted({f for _, f in scored if f.startswith("anchored")})
        both = [k for k in ks if all((k, f) in scored for f in fams)]
        mean = {f: sum(scored[k, f]["val"][KEY] for k in both) / len(both) for f in fams} if both else {}
        w = max(mean, key=mean.get) if mean else None
        curve, prev = {}, None
        for k in ks:
            cands = [(scored[k, f]["val"][KEY], f) for f in ("rotation", w) if (k, f) in scored]
            if not cands:
                continue
            score, fam = max(cands)
            pick = {"k": k, "family": fam, **scored[k, fam]}
            if prev and prev["val"][KEY] > score:
                pick = {**prev, "k": k, "fitted_on": prev.get("fitted_on", prev["k"])}
            curve[str(k)] = {kk: pick[kk] for kk in ("family", "mapping", "val", "test")} | {"fitted_on": pick.get("fitted_on", k)}
            prev = pick
        res[tab] = {"weight": w, "curve": curve, "candidates": {f"{k}/{f}": v for (k, f), v in scored.items()}}
        print(f"[{tab}] w={w}: " + "  ".join(f"{k}:{v['test'][KEY]:.3f}" for k, v in curve.items()), flush=True)
        out_f.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or list(TABS))
