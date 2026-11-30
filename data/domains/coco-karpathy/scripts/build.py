"""Build the coco-karpathy domain from COCO train2017 and the COCO Karpathy test split of prh-proof.

    python -I data/domains/coco-karpathy/scripts/build.py      # images, val, test and text.parquet (+ the -gl, -gl7 links)

The pool is 100,000 random train2017 photos minus the Karpathy test images, which give val (first 300) and test.
Text is the start of ``wiki-photos/text.parquet``, which must be built first.
"""

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
RAW, OUT = REPO / "runs/domains_raw/coco", REPO / "data/domains/coco-karpathy"
sys.path.insert(0, str(REPO))
import platonic  # noqa: E402,F401  (puts prh on the path)
from prh import data  # noqa: E402

k = data.coco5k_pairs()
k = pd.DataFrame({"path": [str(p) for p in k.path], "captions": list(k.captions)})
k[:300].to_parquet(OUT / "val.parquet", index=False)
k[300:].reset_index(drop=True).to_parquet(OUT / "test.parquet", index=False)
coco = sorted(glob.glob(str(RAW / "train2017/*.jpg")))
assert len(coco) == 118_287, len(coco)
held = {int(Path(p).stem.split("_")[-1]) for p in k.path}
pick = sorted(np.random.default_rng(0).choice(len(coco), 100_000, replace=False).tolist())
pool = [coco[i] for i in pick if int(Path(coco[i]).stem) not in held]
pd.DataFrame({"path": pool}).to_parquet(OUT / "images.parquet", index=False)
pd.read_parquet(OUT.parent / "wiki-photos/text.parquet")[:200_000].to_parquet(OUT / "text.parquet", index=False)
for d in ("coco-karpathy-gl", "coco-karpathy-gl7"):
    for f in ("images", "val", "test", "text"):
        link = OUT.parent / d / f"{f}.parquet"
        link.unlink(missing_ok=True)
        link.symlink_to(f"../coco-karpathy/{f}.parquet")
print(f"pool {len(pool):,} photos, val {300}, test {len(k) - 300:,}")
