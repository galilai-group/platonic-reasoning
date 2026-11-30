"""Unpaired COCO text pool: one caption of every COCO training image outside the zero-pair image pool.

python -m scripts.coco_unpaired    # -> data/domains/coco-caps-unpaired/{text.parquet,README.md}
"""

from pathlib import Path

import numpy as np
import pandas as pd

POOL = 20_000  # domain.pool's default size
OUT = Path("data/domains/coco-caps-unpaired")

if __name__ == "__main__":
    images = pd.read_parquet("data/domains/coco-karpathy/images.parquet").path
    pool = set(images.sample(min(POOL, len(images)), random_state=0).map(lambda p: Path(p).name))  # = domain.pool
    train = pd.read_parquet("data/domains/coco-train/val.parquet")
    test = pd.concat([pd.read_parquet(f"data/domains/coco-karpathy/{s}.parquet") for s in ("val", "test")]).path
    held = {Path(p).name.split("_")[-1] for p in test}  # COCO_val2014_000000158118.jpg -> 000000158118.jpg
    keep = train[~train.path.map(lambda p: Path(p).name).isin(pool | held)].reset_index(drop=True)
    rng = np.random.default_rng(0)
    text = [str(c[rng.integers(len(c))]).strip() for c in keep.captions]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"text": text}).to_parquet(OUT / "text.parquet", index=False)
    (OUT / "README.md").write_text(
        f"# coco-caps-unpaired: the text pool of the zero-pair COCO captioner\n\n{len(text):,} captions, one per COCO "
        f"training image (coco-train, {len(train):,}) that is not among the {POOL:,} pool images of coco-karpathy "
        f"(domain.pool, seed 0; {len(train) - len(keep):,} removed, of which pool images: "
        f"{train.path.map(lambda p: Path(p).name).isin(pool).sum():,}); Karpathy val/test images in neither. "
        "Built by scripts/coco_unpaired.py.\n"
    )
    print(f"{len(text):,} captions of {len(keep):,} images; pool overlap removed: {len(train) - len(keep):,}")
