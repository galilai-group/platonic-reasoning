"""Build data/domains/galaxy from Smith42/galaxies_captioned, downloaded by ``download.sh``.

    python -I data/domains/galaxy/scripts/build.py runs/domains_raw/galaxy data/domains/galaxy

The ``test`` split gives test.parquet; the ``validation`` split gives val.parquet and halves A (text) and B (images).
Duplicates (equal pixels or sky positions within ``ARCSEC``) of held-out galaxies are dropped.
"""

import hashlib
import io
import json
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from scipy.spatial import cKDTree

R, D = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
SEED, N_VAL, N_TEST, ARCSEC = 0, 300, 2000, 3.0
GALAXIES = "datasets/Smith42/galaxies@2a68f03547e568d1fd70957f450b3ec254f03d0a"  # v2.0, AstroPT v2.0's training data


def extract(f):
    """Write one shard's PNGs untouched; return one decoded record per galaxy."""
    split, rows = f.name.split("-")[0], []
    t = pq.read_table(f, columns=["dr8_id", "caption", "image_crop"])
    for g, c, im in zip(*(t.column(k).to_pylist() for k in ("dr8_id", "caption", "image_crop"))):
        x = Image.open(io.BytesIO(im["bytes"]))
        a = np.asarray(x.convert("RGB"))
        p = R / "images" / split / f"{g}.{x.format.lower()}"
        if not p.exists() or p.stat().st_size != len(im["bytes"]):
            p.write_bytes(im["bytes"])
        rows.append(dict(dr8_id=g, split=split, caption=c, path=str(p), format=x.format, mode=x.mode, w=x.width,
                         h=x.height, md5=hashlib.md5(a.tobytes()).hexdigest()))  # fmt: skip
    return pd.DataFrame(rows)


def opens(p):
    try:
        with Image.open(p) as x:
            x.load()
        return True
    except Exception:
        return False


def train_ids(k):  # dr8_ids of one train shard, read by byte ranges
    from huggingface_hub import HfFileSystem

    f = HfFileSystem().open(f"{GALAXIES}/data/train-{k:05d}-of-01533.parquet", "rb", block_size=2**16)
    return pq.read_table(f, columns=["dr8_id"]).column("dr8_id").to_pylist()


if __name__ == "__main__":
    cpus = len(os.sched_getaffinity(0))
    for s in ("validation", "test"):
        (R / "images" / s).mkdir(parents=True, exist_ok=True)
    with Pool(cpus) as pool:
        df = pd.concat(pool.map(extract, sorted((R / "hf/data").glob("*.parquet"))), ignore_index=True)
    st = {"rows": df.split.value_counts().to_dict()}
    assert df.dr8_id.str.fullmatch(r"\d+_\d+").all()  # brickid_objid: safe as a file name
    st["dr8_id_repeated_within_a_split"] = int(df.duplicated(["split", "dr8_id"]).sum())
    st["dr8_id_in_both_splits"] = int((df.groupby("dr8_id").split.nunique() > 1).sum())
    assert st["dr8_id_repeated_within_a_split"] == st["dr8_id_in_both_splits"] == 0
    st["image_formats"] = {" ".join(map(str, k)): int(v) for k, v in df.groupby(["format", "mode", "w", "h"]).size().items()}
    df["text"] = df.caption.fillna("").str.split().str.join(" ")
    ok = df.text.str.len() > 0
    st["no_caption"] = df[~ok].split.value_counts().to_dict()

    # duplicates: equal pixels, or sky positions within ARCSEC
    meta = pq.read_table(R / "meta/metadata.parquet", columns=["dr8_id", "ra", "dec"]).to_pandas()
    st["metadata_rows"], st["metadata_repeated_ids"] = len(meta), int(meta.dr8_id.duplicated().sum())
    df = df.merge(meta.drop_duplicates("dr8_id"), on="dr8_id", how="left")
    st["no_position"] = int(df.ra.isna().sum())
    ra, dec = np.radians(df.ra.to_numpy()), np.radians(df.dec.to_numpy())
    xyz = np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    has = np.flatnonzero(~np.isnan(xyz).any(1))
    tree = cKDTree(xyz[has])
    chord = lambda s: 2 * np.sin(np.radians(s / 3600) / 2)  # noqa: E731
    near = has[tree.query_pairs(chord(ARCSEC), output_type="ndarray")]
    st["position_pairs_within_arcsec"] = {str(s): int(len(tree.query_pairs(chord(s), output_type="ndarray")))
                                          for s in (1, ARCSEC, 10, 30)}  # fmt: skip
    same = [(g[i], g[j]) for g in df.groupby("md5").indices.values() for i in range(len(g)) for j in range(i + 1, len(g))]
    st["pixel_identical_pairs"] = len(same)
    nbr = defaultdict(set)
    for i, j in [*map(tuple, near), *same]:
        nbr[i].add(j)
        nbr[j].add(i)
    s = df.split.to_numpy()
    st["duplicate_pairs_across_splits"] = sum(s[i] != s[j] for i in nbr for j in nbr[i] if i < j)
    touches = lambda i, S: any(j in S for j in nbr.get(i, ()))  # noqa: E731

    # roles
    df["role"] = np.where(ok, "", "excluded:no_caption")
    tst = df[(df.split == "test") & ok].sort_values("dr8_id").index.to_numpy()
    test = tst[np.sort(np.random.default_rng(SEED).choice(len(tst), N_TEST, replace=False))]
    pool = df[(df.split == "validation") & ok].sort_values("dr8_id").index.to_numpy()
    perm = pool[np.random.default_rng(SEED).permutation(len(pool))]
    test_split = set(df.index[df.split == "test"])  # every test-split galaxy, sampled or not
    cand = [i for i in perm if not touches(i, test_split)]
    val = cand[:N_VAL]
    rest = [i for i in cand[N_VAL:] if not touches(i, set(val))]
    A, B = rest[: len(rest) // 2], rest[len(rest) // 2 :]
    keep = [i for i in B if not touches(i, set(A))]
    df.loc[test, "role"], df.loc[val, "role"], df.loc[A, "role"], df.loc[keep, "role"] = "test", "val", "A", "B"
    df.loc[[i for i in perm if touches(i, test_split)], "role"] = "excluded:dup_of_test"
    df.loc[[i for i in cand[N_VAL:] if touches(i, set(val))], "role"] = "excluded:dup_of_val"
    df.loc[sorted(set(B) - set(keep)), "role"] = "excluded:dup_of_A"
    df.loc[(df.split == "test") & (df.role == ""), "role"] = "unused:test_not_sampled"
    assert (df.role != "").all()
    st["roles"] = df.role.value_counts().to_dict()

    # tables
    def pairs(role):
        d = df[df.role == role].sort_values("dr8_id")
        return pd.DataFrame({"path": d.path, "captions": d.text.map(lambda t: [t]), "id": d.dr8_id}).reset_index(drop=True)

    text = df[df.role == "A"].sort_values("dr8_id").text.reset_index(drop=True).to_frame()
    images = df[df.role == "B"].sort_values("dr8_id").path.reset_index(drop=True).to_frame()
    val_t, test_t = pairs("val"), pairs("test")
    D.mkdir(parents=True, exist_ok=True)
    text.to_parquet(D / "text.parquet", index=False)
    images.to_parquet(D / "images.parquet", index=False)
    val_t.to_parquet(D / "val.parquet", index=False)
    test_t.to_parquet(D / "test.parquet", index=False)
    st |= {k: len(v) for k, v in dict(text=text, images=images, val=val_t, test=test_t).items()}

    # checks
    ids = {r: set(df.dr8_id[df.role == r]) for r in ("A", "B", "val", "test")}
    st["id_overlap"] = {f"{a}&{b}": len(ids[a] & ids[b]) for a in ids for b in ids if a < b}
    paths = [*images.path, *val_t.path, *test_t.path]
    st["path_repeats"] = len(paths) - len(set(paths))
    assert sum(st["id_overlap"].values()) == st["path_repeats"] == 0
    with Pool(cpus) as pool:
        good = pool.map(opens, paths, chunksize=256)
    st["paths_checked"], st["paths_failed"] = len(paths), len(paths) - sum(good)
    refs = set(test_t.captions.str[0]) | set(val_t.captions.str[0])
    st["text_rows_equal_to_a_test_or_val_caption"] = int(text.text.isin(refs).sum())
    st["text_repeated_strings"] = int(text.text.duplicated().sum())
    w = text.text.str.split().str.len()
    st["text_words"] = dict(mean=round(w.mean(), 1), median=int(w.median()), min=int(w.min()), max=int(w.max()))
    c = df.text[ok]
    st["caption_content_all_galaxies"] = {k: int(c.str.contains(p, case=False, regex=True).sum()) for k, p in dict(
        redshift="redshift", digit=r"\d", markdown=r"\*\*|^#", first_person=r"\bI (?:can|cannot|am)\b",
        coordinates=r"\bRA\b|\bDec\b|right ascension|declination").items()}  # fmt: skip
    st["caption_contains_own_dr8_id"] = int(sum(g in t for g, t in zip(df.dr8_id, df.text)))

    # check that these galaxies are not in AstroPT's training split
    try:
        shards = np.linspace(0, 1532, 8).astype(int).tolist()
        with ThreadPool(8) as tp:
            seen = {g for ids_ in tp.map(train_ids, shards) for g in ids_}
        st["astropt_train_spot_check"] = dict(shards=shards, train_ids=len(seen), overlap=len(seen & set(df.dr8_id)))
    except Exception as e:  # network: recorded, not fatal
        st["astropt_train_spot_check"] = f"not run: {e!r}"

    keep_cols = ["dr8_id", "split", "role", "path", "md5", "ra", "dec", "text"]
    df[keep_cols].to_parquet(R / "split_manifest.parquet", index=False)
    (D / "stats.json").write_text(json.dumps(st, indent=1, default=int) + "\n")
    print(json.dumps(st, indent=1, default=int))
    assert st["paths_failed"] == 0
