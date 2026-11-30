"""Training pairs of the sound, satellite and X-ray domains: ``data/domains/<domain>-train/val.parquet``.

Training rows only, used to fit maps (``fit:<domain>-train:<k>``). NWPU is capped at RSICD's size.

    python -m scripts.train_pairs [<domain>...]   # default: audiocaps, remote_sensing, cxr
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RAW = ROOT / "data/domains", ROOT / "runs/domains_raw"


def audiocaps():
    c = pd.read_parquet(RAW / "audio/audiocaps/all_captions.parquet")
    c = c[c.split == "train"]
    c = c.assign(path=[str(RAW / "audio/audiocaps/audio/train" / f"{k}.wav") for k in c.key])
    c = c[c.path.map(lambda p: Path(p).exists())]
    out = c.groupby("path", sort=True).caption.apply(lambda s: [" ".join(t.split()) for t in s]).reset_index()
    held = set(pd.read_parquet(DATA / "audiocaps/test.parquet").id) | set(pd.read_parquet(DATA / "audiocaps/val.parquet").id)
    assert not held & {Path(p).stem for p in out.path}, "a test or validation clip among the training pairs"
    return out.rename(columns={"caption": "captions"}), "AudioCaps training clips on disk, each with its caption"


def remote_sensing():
    roles = pd.read_parquet(RAW / "remote_sensing/split_manifest.parquet")[["path", "role"]]
    recs = pd.read_parquet(RAW / "remote_sensing/manifest_records.parquet")[["path", "captions", "dataset"]]
    df = recs.merge(roles, on="path", validate="1:1")
    df = df[df.role.isin(["A", "B"])]
    rsicd = int((df.dataset == "rsicd").sum())
    nwpu = df[df.dataset == "nwpu"].sample(n=rsicd, random_state=0)
    df = pd.concat([df[df.dataset != "nwpu"], nwpu]).sort_values("path")
    df = df.assign(captions=[[" ".join(t.split()) for t in c] for c in df.captions])
    held = set(pd.read_parquet(DATA / "remote_sensing/test.parquet").path) | set(pd.read_parquet(DATA / "remote_sensing/val.parquet").path)
    assert not held & set(df.path), "a test or validation image among the training pairs"
    counts = ", ".join(f"{k} {v:,}" for k, v in df.dataset.value_counts().items())
    return df[["path", "captions", "dataset"]].reset_index(drop=True), f"training images of both halves with their captions ({counts}; NWPU capped at RSICD's count, seed 0)"


def cxr():
    df = pd.read_csv(RAW / "cxr/iu_meta/iu_r2gen_images_views.csv")  # build_iu.py's image table
    d = df[(df.split == "train") & (df.view == "Frontal")].sort_values(["study_id", "idx"]).drop_duplicates("study_id")
    out = pd.DataFrame(dict(path=d.path.values, captions=[[t] for t in d.report], study_id=d.study_id.values))
    held = set(pd.read_parquet(DATA / "cxr/test.parquet").study_id) | set(pd.read_parquet(DATA / "cxr/val.parquet").study_id)
    assert not held & set(out.study_id), "a test or validation study among the training pairs"
    return out, "IU X-ray studies of the R2Gen training split, one frontal image each, with their findings"


if __name__ == "__main__":
    import sys

    builds = {"audiocaps": audiocaps, "remote_sensing": remote_sensing, "cxr": cxr}
    for name, build in [(n, builds[n]) for n in sys.argv[1:] or builds]:
        df, what = build()
        dest = DATA / f"{name}-train"
        dest.mkdir(exist_ok=True)
        df.to_parquet(dest / "val.parquet", index=False)
        (dest / "README.md").write_text(
            f"# {name}-train: {len(df):,} pairs that only fit maps\n\n{what}. Only fits maps "
            f"(`fit:{name}-train:<k>`, platonic/levels.py); never a test or validation row. Built by scripts/train_pairs.py.\n"
        )
        print(f"{name}-train: {len(df):,} pairs ({what})", flush=True)
