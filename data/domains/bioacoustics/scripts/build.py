"""Build the ``bioacoustics`` domain from iNatSounds (Chasmai et al. 2024): animal sounds and their species.

    python -I data/domains/bioacoustics/scripts/build.py plan     # metadata only: roles, species, manifest.parquet
    python -I data/domains/bioacoustics/scripts/build.py fetch    # stream the 3 archives, keep only the planned files
    python -I data/domains/bioacoustics/scripts/build.py write    # 16 kHz mono clips + the parquets + stats.json

Every recordist is in exactly one role (text, pool, train, val, test); ``text`` recordings give captions only.
"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
RAW, OUT, TRAIN = ROOT / "runs/domains_raw/bioacoustics", ROOT / "data/domains/bioacoustics", ROOT / "data/domains/bioacoustics-train"
URL = "https://ml-inat-competition-datasets.s3.amazonaws.com/sounds/2024/{}.tar.gz"
ROLES = {"text": 0.30, "pool": 0.30, "train": 0.20, "test": 0.16, "val": 0.04}  # share of recordists per role
QUOTA = {"test": 12, "val": 2, "train": 24, "pool": 40}  # recordings per species and role
CAP = {"test": 2, "val": 1, "train": 3, "pool": 5}  # per (recordist, species) and role
TEXT_MIN, TEXT_MAX = 20, 300  # caption rows per species in text.parquet
SPECIES = 150  # most-recorded species meeting every quota
MIN_DUR, CLIP, RATE = 3.0, 20.0, 16_000  # s, s, Hz
CELL = 0.01  # degrees (~1 km): val/test is dropped in train/pool cells
GROUP = {"Aves": "bird", "Amphibia": "frog", "Insecta": "insect", "Mammalia": "mammal", "Reptilia": "reptile"}


def metadata():
    """All iNatSounds recordings with their taxonomy."""
    rows = []
    for split in ("train", "val", "test"):
        d = json.load(open(RAW / f"inat/ann/{split}.json"))
        a = pd.DataFrame(d["audio"]).merge(pd.DataFrame(d["annotations"])[["audio_id", "category_id"]], left_on="id", right_on="audio_id")
        rows.append(a.drop(columns="audio_id").assign(archive=split))
    cats = pd.DataFrame(d["categories"]).rename(columns={"id": "category_id", "name": "scientific", "common_name": "common"})
    return pd.concat(rows, ignore_index=True).merge(cats[["category_id", "scientific", "common", "class", "order", "family", "genus"]], on="category_id")


def capped(df, cap, seed):
    """Shuffle and keep at most ``cap`` rows per (species, recordist)."""
    df = df.sample(frac=1, random_state=seed)
    return df[df.groupby(["scientific", "rights_holder"]).cumcount() < cap]


def plan():
    df = metadata()
    n0 = len(df)
    df = df[(df.common != "") & (df.duration >= MIN_DUR)].copy()
    people = np.array(sorted(df.rights_holder.unique()))
    role = dict(zip(people, np.random.default_rng(0).choice(list(ROLES), len(people), p=list(ROLES.values()))))
    df["role"] = df.rights_holder.map(role)
    df["cell"] = np.floor(df.latitude / CELL).astype(int).astype(str) + "_" + np.floor(df.longitude / CELL).astype(int).astype(str)
    seen = set(df[df.role.isin(["train", "pool"])].cell)
    near = df.role.isin(["val", "test"]) & df.cell.isin(seen)
    print(f"val/test recordings in a ~1 km cell with train/pool audio: {near.sum()} of {df.role.isin(['val', 'test']).sum()} (dropped)")
    df = df[~near]
    count = {r: capped(df[df.role == r], CAP[r], 0).groupby("scientific").size() for r in QUOTA}
    count["text"] = df[df.role == "text"].groupby("scientific").size()
    c = pd.DataFrame(count).fillna(0).astype(int)
    ok = np.all([c[r] >= q for r, q in QUOTA.items()], 0) & (c.text >= TEXT_MIN)
    total = df.groupby("scientific").size()
    keep = total[ok.reindex(total.index, fill_value=False)].sort_values(ascending=False, kind="stable").index[:SPECIES]
    print(f"species meeting every quota: {ok.sum()}; kept {len(keep)}")
    picks = [capped(df[(df.role == r) & df.scientific.isin(keep)], CAP[r], 0).groupby("scientific").head(q) for r, q in QUOTA.items()]
    text = df[(df.role == "text") & df.scientific.isin(keep)].sample(frac=1, random_state=0).groupby("scientific").head(TEXT_MAX)
    m = pd.concat(picks + [text], ignore_index=True)
    m["clip"] = m.id.map(lambda i: str(RAW / f"clips/{i % 100:02d}/{i}.wav"))
    m.loc[m.role == "text", "clip"] = ""
    m.to_parquet(RAW / "manifest.parquet")
    OUT.mkdir(parents=True, exist_ok=True)
    tax = m.drop_duplicates("scientific").sort_values(["class", "order", "family", "scientific"])
    tax[["common", "scientific", "class", "order", "family", "genus"]].to_csv(OUT / "species.csv", index=False)
    print(m.groupby(["role", "class"]).size().unstack(0), m.groupby("role").size(), sep="\n")
    print(f"{n0} recordings, {len(df)} after filters; recordists per role:", m.groupby("role").rights_holder.nunique().to_dict())
    for a in ("train", "val", "test"):
        (RAW / f"members-{a}.txt").write_text("".join(f + "\n" for f in sorted(m[(m.role != "text") & (m.archive == a)].file_name)))


def fetch():
    """Extract the planned members from the streamed archives."""
    (RAW / "inat/audio").mkdir(parents=True, exist_ok=True)

    def one(a):
        cmd = f"curl -sS --retry 5 {URL.format(a)} | tar -xz -C {RAW / 'inat/audio'} --files-from {RAW / f'members-{a}.txt'}"
        return a, subprocess.run(["bash", "-o", "pipefail", "-c", cmd]).returncode

    with ThreadPoolExecutor(3) as ex:
        print(list(ex.map(one, ("train", "val", "test"))))


def clip(src, dst):
    """Write the first CLIP s of a recording as mono 16-bit WAV; return (source rate, seconds)."""
    import torch
    import torchaudio
    from scipy.io import wavfile

    r, w = wavfile.read(src)
    w = torch.as_tensor(w.astype(np.float32) / (32768.0 if w.dtype == np.int16 else 2.0**31 if w.dtype == np.int32 else 1.0))
    w = (w.mean(1) if w.dim() == 2 else w)[: int(CLIP * r)]
    w = torchaudio.functional.resample(w, r, RATE)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(dst, RATE, (w.clamp(-1, 1) * 32767).round().short().numpy())
    return r, len(w) / RATE


def an(word):
    return ("an " if word[0].lower() in "aeiou" and not word.lower().startswith("eu") else "a ") + word


def caption(row, k):
    """Caption template ``k`` (0-3) of a recording."""
    g, name, sci = GROUP[row["class"]], row["common"], row["scientific"]
    return [f"The sound of {an(name)} ({sci}).",
            f"{an(name)[0].upper()}{an(name)[1:]}, {sci}, calling: {an(g)} of the family {row['family']}.",
            f"Recording of {sci}, the {name}.",
            f"{an(g)[0].upper()}{an(g)[1:]} calling: {name} ({sci}, order {row['order']}, family {row['family']})."][k]  # fmt: skip


def write():
    """Drop duplicated audio (multi-species recordings entirely), then write the clips and tables."""
    import hashlib

    m = pd.read_parquet(RAW / "manifest.parquet")
    audio = m[m.role.isin(list(QUOTA))]
    with ThreadPoolExecutor(32) as ex:
        md5 = pd.Series(list(ex.map(lambda f: hashlib.md5(open(RAW / "inat/audio" / f, "rb").read()).hexdigest(), audio.file_name)), audio.index)
    dup = (audio.common.groupby(md5).transform("nunique") > 1) | md5.duplicated()
    print("duplicated audio dropped:", audio[dup].groupby("role").size().to_dict())
    m.loc[dup[dup].index, "role"] = "dup"
    m.to_parquet(RAW / "manifest.parquet")
    audio = m[m.role.isin(list(QUOTA))]
    with ThreadPoolExecutor(32) as ex:
        res = list(ex.map(lambda a: clip(RAW / "inat/audio" / a[0], a[1]), zip(audio.file_name, audio["clip"])))
    audio = audio.assign(rate=[r for r, _ in res], seconds=[s for _, s in res])
    caps = lambda d: [[caption(r, k) for k in range(4)] for r in d.to_dict("records")]  # noqa: E731
    cols = ["path", "captions", "species", "scientific", "class", "order", "family", "id", "rights_holder"]
    out = lambda d: d.assign(path=d["clip"], captions=caps(d), species=d.common)[cols].reset_index(drop=True)  # noqa: E731
    text = m[m.role == "text"]
    k = np.random.default_rng(0).integers(0, 4, len(text))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"text": [caption(r, i) for r, i in zip(text.to_dict("records"), k)], "species": text.common.to_numpy()}).to_parquet(OUT / "text.parquet")
    audio[audio.role == "pool"][["clip", "id"]].rename(columns={"clip": "path"}).reset_index(drop=True).to_parquet(OUT / "images.parquet")
    for role, d in (("val", OUT / "val.parquet"), ("test", OUT / "test.parquet"), ("train", TRAIN / "val.parquet")):
        out(audio[audio.role == role].sample(frac=1, random_state=0)).to_parquet(d)
    audio[["id", "role", "rate", "seconds", "duration"]].to_parquet(RAW / "clips.parquet")
    print(audio.groupby("role")[["rate", "seconds"]].describe().T)


def check():
    """Check clips and role disjointness; write ``stats.json``."""
    import hashlib

    from scipy.io import wavfile

    m = pd.read_parquet(RAW / "manifest.parquet")
    ndup, m = int((m.role == "dup").sum()), m[m.role.isin(list(ROLES))]
    tabs = {"text": pd.read_parquet(OUT / "text.parquet"), "pool": pd.read_parquet(OUT / "images.parquet"),
            "val": pd.read_parquet(OUT / "val.parquet"), "test": pd.read_parquet(OUT / "test.parquet"),
            "train": pd.read_parquet(TRAIN / "val.parquet")}  # fmt: skip
    audio = m[m.role != "text"].set_index("clip")
    paths = [p for r in ("pool", "val", "test", "train") for p in tabs[r].path]
    assert set(paths) == set(audio.index) and len(paths) == len(set(paths))

    def read(p):
        r, w = wavfile.read(p)
        src = hashlib.md5(open(RAW / "inat/audio" / audio.at[p, "file_name"], "rb").read()).hexdigest()
        return r, w.ndim, str(w.dtype), len(w) / r, bool(np.abs(w).max() > 0), hashlib.md5(w.tobytes()).hexdigest(), src

    with ThreadPoolExecutor(32) as ex:
        res = pd.DataFrame(list(ex.map(read, paths)), columns=["rate", "ndim", "dtype", "seconds", "nonzero", "md5", "src_md5"], index=paths)
    res["role"] = audio.loc[paths, "role"].to_numpy()
    st = {"rows": {r: len(t) for r, t in tabs.items()}, "format": res.groupby(["rate", "ndim", "dtype"]).size().to_dict(),
          "seconds": res.seconds.describe().round(3).to_dict(), "silent": int((~res.nonzero).sum()), "dropped_duplicates": ndup}  # fmt: skip
    st["format"] = {str(k): v for k, v in st["format"].items()}
    for col in ("md5", "src_md5"):
        g = res.groupby(col).role.agg(lambda r: len(set(r)))
        st[f"{col}_shared_across_roles"], st[f"{col}_duplicate_files"] = int((g > 1).sum()), int((res[col].duplicated()).sum())
    people = m.groupby("role").rights_holder.agg(set)
    st["recordists"] = {r: len(s) for r, s in people.items()}
    st["recordists_shared"] = {f"{a}&{b}": len(people[a] & people[b]) for i, a in enumerate(people.index) for b in people.index[i + 1 :]}
    st["recordings_shared"] = int(m.id.duplicated().sum())
    sp = {r: set(t.species) for r, t in tabs.items() if "species" in t}
    sp["pool"] = set(m[m.role == "pool"].common)
    st["species"] = {r: len(s) for r, s in sp.items()}
    assert all(s == sp["test"] for s in sp.values())
    st["per_species"] = {r: m[m.role == r].groupby("common").size().describe().to_dict() for r in ROLES}

    def km(a, b):  # haversine distances [len(a), len(b)]
        la, lo = (np.radians(a[c].to_numpy(float))[:, None] for c in ("latitude", "longitude"))
        lb, lob = (np.radians(b[c].to_numpy(float))[None] for c in ("latitude", "longitude"))
        h = np.sin((lb - la) / 2) ** 2 + np.cos(la) * np.cos(lb) * np.sin((lob - lo) / 2) ** 2
        return 6371 * 2 * np.arcsin(np.sqrt(h))

    fitpool, train = m[m.role.isin(["train", "pool"])], m[m.role == "train"]
    for r in ("val", "test"):
        e = m[m.role == r]
        any_ = km(e, fitpool).min(1)
        same = pd.concat([pd.Series(km(g, train[train.common == s]).min(1), g.index) for s, g in e.groupby("common")])
        st[f"{r}_km_to_nearest_train_or_pool"] = {"min": float(any_.min()), "median": float(np.median(any_)), "under_5km": int((any_ < 5).sum())}
        st[f"{r}_km_to_nearest_train_same_species"] = {"min": float(same.min()), "median": float(np.median(same)), "under_5km": int((same < 5).sum())}
    t = tabs["text"].text
    refs = {c for cs in tabs["test"].captions for c in cs}
    st["text"] = {"rows": len(t), "distinct": int(t.nunique()), "rows_equal_to_a_test_caption": int(t.isin(refs).sum()),
                  "words_mean": float(t.str.split().map(len).mean())}  # fmt: skip
    json.dump(st, open(OUT / "stats.json", "w"), indent=1, default=str)
    print(json.dumps(st, indent=1, default=str))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
