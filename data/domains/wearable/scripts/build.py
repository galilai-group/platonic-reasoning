"""Build data/domains/wearable and wearable-train from Capture-24 (runs/domains_raw/wearable/capture24/data/capture24).

    python -I data/domains/wearable/scripts/build.py windows   # per participant: 30-s windows, index + signals (CPU job)
    python -I data/domains/wearable/scripts/build.py build     # splits, .npy files, parquets, stats.json

Clean 30-s windows are resampled to 30 Hz (float32 g, [3, 900]). Participants are split into test, val, text (half A)
and pool (half B); test and val are class-balanced.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from platonic.modalities import wearable  # noqa: E402

RAW = ROOT / "runs/domains_raw/wearable"
SRC = RAW / "capture24/data/capture24"
OUT, TRAIN = ROOT / "data/domains/wearable", ROOT / "data/domains/wearable-train"
HZ, SEC, N_TEST, MIN_VAL = 100, wearable.SECONDS, 50, 10
PER_CLASS = {"test": 200, "val": 30}


def splits():
    pids = sorted(pd.read_csv(SRC / "metadata.csv").pid)
    p = [pids[i] for i in np.random.default_rng(0).permutation(len(pids))]
    count = lambda q: pd.read_parquet(RAW / "index" / f"{q}.parquet").label.value_counts()  # noqa: E731
    total, m = pd.Series(0, index=wearable.CLASSES), 0
    while m < MIN_VAL or (total < PER_CLASS["val"]).any():  # fewest val participants covering every class
        total, m = total.add(count(p[N_TEST + m]).reindex(wearable.CLASSES, fill_value=0)), m + 1
    rest = p[N_TEST + m :]
    return {"test": p[:N_TEST], "val": p[N_TEST : N_TEST + m], "text": rest[: len(rest) // 2], "pool": rest[len(rest) // 2 :]}


def windows(pid, keep_signal):
    """Index (and signals) of the good 30-s windows of one participant."""
    import pyarrow.csv as pc

    t = pc.read_csv(SRC / f"{pid}.csv.gz", convert_options=pc.ConvertOptions(
        column_types={"x": "float32", "y": "float32", "z": "float32", "annotation": "string"}, strings_can_be_null=True))  # fmt: skip
    time = t["time"].combine_chunks().cast("timestamp[us]").cast("int64").to_numpy()  # microseconds
    xyz = np.stack([t[c].combine_chunks().to_numpy(zero_copy_only=False) for c in "xyz"], 1)
    ann = t["annotation"].combine_chunks().dictionary_encode()
    names, code = ann.dictionary.to_pylist(), ann.indices.fill_null(-1).to_numpy()
    L = HZ * SEC
    n = len(time) // L
    tw, xw, cw = time[: n * L].reshape(n, L), xyz[: n * L].reshape(n, L, 3), code[: n * L].reshape(n, L)
    dur = (tw[:, -1] - tw[:, 0]) / 1e6
    good = (cw[:, 0] >= 0) & (cw == cw[:, :1]).all(1) & np.isfinite(xw).all((1, 2)) & (np.abs(dur - SEC) <= 0.01 * SEC)
    idx = np.flatnonzero(good)
    lab = pd.read_csv(SRC / "annotation-label-dictionary.csv", index_col="annotation")["label:WillettsSpecific2018"]
    annotation = [names[c] for c in cw[idx, 0]]
    df = pd.DataFrame({"pid": pid, "start": pd.to_datetime(tw[idx, 0], unit="us").strftime("%Y-%m-%dT%H:%M:%S"),
                       "annotation": annotation, "label": [lab[a] for a in annotation], "row": np.arange(len(idx))})  # fmt: skip
    df["caption"] = [wearable.caption(a, lb) for a, lb in zip(df.annotation, df.label)]
    (RAW / "index").mkdir(exist_ok=True)
    df.to_parquet(RAW / "index" / f"{pid}.parquet", index=False)
    if keep_signal:  # linear resampling, as ssl-wearables
        m = wearable.RATE * SEC
        pos = np.linspace(0, 1, m) * (L - 1)
        i0 = np.minimum(np.floor(pos).astype(int), L - 2)
        w = (pos - i0)[None, :, None]
        x = xw[idx]
        x = (x[:, i0] * (1 - w) + x[:, i0 + 1] * w).astype(np.float32).transpose(0, 2, 1)
        (RAW / "windows").mkdir(exist_ok=True)
        np.save(RAW / "windows" / f"{pid}.npy", np.ascontiguousarray(x))
    return pid, n, len(idx)


def _windows(args):
    return windows(*args)


def write(args):
    pid, rows = args
    x = np.load(RAW / "windows" / f"{pid}.npy", mmap_mode="r")
    (RAW / "npy" / pid).mkdir(parents=True, exist_ok=True)
    out = []
    for r, s in rows:
        p = RAW / "npy" / pid / f"{pid}_{s.replace('-', '').replace(':', '')}.npy"
        if not p.exists():
            np.save(str(p) + ".tmp.npy", np.ascontiguousarray(x[r]))
            Path(str(p) + ".tmp.npy").rename(p)
        out.append(str(p))
    return pid, out


def build():
    sp = splits()
    for pid in sp["text"]:  # half A needs no signals
        (RAW / "windows" / f"{pid}.npy").unlink(missing_ok=True)
    idx = {s: pd.concat([pd.read_parquet(RAW / "index" / f"{p}.parquet") for p in ps], ignore_index=True) for s, ps in sp.items()}
    rng = np.random.default_rng(0)
    pick = {}
    for s in ("test", "val"):
        d = idx[s]
        rows = [d[d.label == c].iloc[np.sort(rng.choice((d.label == c).sum(), min(PER_CLASS[s], (d.label == c).sum()), replace=False))]
                for c in wearable.CLASSES]  # fmt: skip
        pick[s] = pd.concat(rows).sample(frac=1, random_state=0).reset_index(drop=True)
    pick["pool"] = idx["pool"]
    jobs = [(pid, list(zip(g.row, g.start))) for s in ("test", "val", "pool") for pid, g in pick[s].groupby("pid")]
    with Pool(16) as pool:
        paths = {}
        for pid, out in pool.imap_unordered(write, jobs):
            paths.update({(pid, Path(p).stem.split("_")[1]): p for p in out})
    key = lambda d: [paths[(p, s.replace("-", "").replace(":", ""))] for p, s in zip(d.pid, d.start)]  # noqa: E731
    cols = ["path", "captions", "pid", "start", "annotation", "label"]
    OUT.mkdir(exist_ok=True)
    TRAIN.mkdir(exist_ok=True)
    for s in ("test", "val"):
        d = pick[s].assign(path=key(pick[s]), captions=[[c] for c in pick[s].caption])
        d[cols].to_parquet(OUT / f"{s}.parquet", index=False)
    pool_df = idx["pool"].assign(path=key(idx["pool"]), captions=[[c] for c in idx["pool"].caption])
    pool_df[["path", "pid", "start"]].to_parquet(OUT / "images.parquet", index=False)
    pool_df[cols].to_parquet(TRAIN / "val.parquet", index=False)
    text = idx["text"].rename(columns={"caption": "text"})
    text[["text", "pid", "start", "annotation", "label"]].to_parquet(OUT / "text.parquet", index=False)

    sets = {s: set(v) for s, v in sp.items()}
    assert all(not (sets[a] & sets[b]) for a in sets for b in sets if a < b), "participant overlap"
    for name, d in [("test", pick["test"]), ("val", pick["val"]), ("pool", idx["pool"]), ("text", idx["text"])]:
        assert set(d.pid) <= sets[name], name
    first = pool_df.sample(frac=1, random_state=0).head(3000)
    stats = {
        "participants": {s: len(v) for s, v in sp.items()},
        "participant_ids": sp,
        "rows": {"text": len(text), "images": len(pool_df), "train_pairs": len(pool_df), "test": len(pick["test"]), "val": len(pick["val"])},
        "windows_per_split_by_class": {s: idx[s].label.value_counts().reindex(wearable.CLASSES, fill_value=0).to_dict() for s in idx},
        "test_by_class": pick["test"].label.value_counts().reindex(wearable.CLASSES, fill_value=0).to_dict(),
        "test_participants_by_class": pick["test"].groupby("label").pid.nunique().reindex(wearable.CLASSES, fill_value=0).to_dict(),
        "val_by_class": pick["val"].label.value_counts().reindex(wearable.CLASSES, fill_value=0).to_dict(),
        "train_first3000_by_class": first.label.value_counts().reindex(wearable.CLASSES, fill_value=0).to_dict(),
        "distinct_captions": {"text": int(text.text.nunique()), "pool": int(pool_df.caption.nunique()), "test": int(pick["test"].caption.nunique())},
        "test_captions_in_text": round(float(pick["test"].caption.isin(set(text.text)).mean()), 4),
        "parser_agrees_with_dictionary": round(float(np.mean([wearable.activity(c) == lb for c, lb in zip(
            pd.concat([text.text, pool_df.caption]), pd.concat([text.label, pool_df.label]))])), 4),  # fmt: skip
        "disjoint_participants": True,
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "participant_ids"}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "windows":
        todo = [(p, True) for p in sorted(pd.read_csv(SRC / "metadata.csv").pid)]  # splits() reads these indexes
        with Pool(16) as pool:
            for pid, n, k in pool.imap_unordered(_windows, todo):
                print(f"{pid}: {k}/{n} good windows", flush=True)
    else:
        build()
