"""Merge the IU pool with all NIH ChestX-ray14 images (no labels) into images.parquet; check every image opens.
Usage: python -I build_pool.py RAW OUT
"""
import glob, os, re, sys
from multiprocessing import Pool
import pandas as pd
from PIL import Image

RAW, OUT = sys.argv[1], sys.argv[2]
iu = pd.read_parquet(f"{RAW}/iu_meta/images_iu.parquet")
nih = sorted(p for p in glob.glob(f"{RAW}/nih/extracted/images/*.png") if re.fullmatch(r"\d{8}_\d{3}\.png", os.path.basename(p)))
nih = pd.DataFrame(dict(path=nih, study_id=None, source="nih_cxr14"))
pool = pd.concat([iu[["path", "study_id", "source"]], nih], ignore_index=True)
pool.to_parquet(f"{OUT}/images.parquet", index=False)
print(pool.source.value_counts().to_dict())


def check(p):
    try:
        with Image.open(p) as im:
            im.verify()
        return None
    except Exception as e:  # noqa: BLE001
        return f"{p}: {e}"


paths = pool.path.tolist() + [p for s in ("test", "val") for p in pd.read_parquet(f"{OUT}/{s}.parquet").path]
with Pool(16) as P:
    bad = [b for b in P.imap_unordered(check, paths, chunksize=256) if b]
print("opened", len(paths), "bad", len(bad), bad[:5])
