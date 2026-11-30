"""Caption copy on COCO: each test image says the consensus caption of its K nearest pairs (Devlin et al., 2015).

Writes runs/domains/coco-karpathy-gl7/nn/nn-k<k>-d<d>-{val,test}.json and data/coco_nn.csv.

    python -m scripts.coco_nn [k ...]       # e.g. 10 100 1000
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
from platonic import domain  # noqa: E402
from prh import metrics  # noqa: E402

DOM = "coco-karpathy-gl7"
KS = (10, 30, 100, 300, 1000, 3000, 10000, 30000, 82783)
NEIGHBOURS = (1, 3, 5, 10, 25, 50)


def _pick(cands):
    return metrics.consensus(cands)


def main():
    sys.path.append(str(ROOT / "runs/pylib"))  # pycocoevalcap
    ks = tuple(int(k) for k in sys.argv[1:]) or KS
    rows = domain.pairs(DOM)
    test = torch.tensor(rows.test.to_numpy())
    a = domain.anchor(DOM).double()
    mu = domain.pool(DOM).double().mean(0)
    refs = {s: [list(c) for c in rows.captions[m.numpy()]] for s, m in (("val", ~test), ("test", test))}
    out_dir = domain.RUNS / DOM / "nn"
    out_dir.mkdir(exist_ok=True)
    res, pool = [], Pool(32)
    for k in ks:
        for d in (0,) if k == 82783 else (0, 1, 2):
            fit, fk = domain.fit_pairs(DOM, f"fit:coco-train:{k}" + (f":{d}" if d else ""))
            caps = [list(c) for c in fit.captions]
            scored, preds = {}, {}
            for centre in (True, False):
                c = mu if centre else torch.zeros_like(mu)
                kn = F.normalize(fk.double() - c, dim=1)
                for s, m in (("val", ~test), ("test", test)):
                    sim = F.normalize(a[m] - c, dim=1) @ kn.T
                    top = sim.topk(min(max(NEIGHBOURS), k), dim=1).indices.tolist()
                    for K in NEIGHBOURS:
                        if K > k:
                            continue
                        cands = [[t for j in row[:K] for t in caps[j]] for row in top]
                        preds[(centre, K), s] = pool.map(_pick, cands, chunksize=64)
                for K in NEIGHBOURS:
                    if K <= k:
                        scored[centre, K] = metrics.caption_scores(preds[(centre, K), "val"], refs["val"])["CIDEr"]
            best = max(scored, key=scored.get)  # ties: the first (centred, K = 1)
            t = metrics.caption_scores(preds[best, "test"], refs["test"])["CIDEr"]
            for s in ("val", "test"):
                rs = [{"path": p, "pred": q, "refs": r} for p, q, r in zip(rows.path[(~test if s == "val" else test).numpy()], preds[best, s], refs[s])]
                (out_dir / f"nn-k{k}-d{d}-{s}.json").write_text(json.dumps(rs, indent=1))
            res.append({"pairs": k, "draw": d, "centred": best[0], "K": best[1], "val_CIDEr": round(100 * scored[best], 2),
                        "test_CIDEr": round(100 * t, 2), "val_all": json.dumps({f"{c},{K}": round(100 * v, 2) for (c, K), v in scored.items()}),
                        "source": "scripts/coco_nn.py"})  # fmt: skip
            print(res[-1], flush=True)
            pd.DataFrame(res).to_csv(ROOT / "data/coco_nn.csv", index=False)


if __name__ == "__main__":
    main()
