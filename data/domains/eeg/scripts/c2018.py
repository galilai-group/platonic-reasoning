"""Build the `eeg` domain from the PhysioNet/CinC Challenge 2018 polysomnograms: 30-s epochs and their scoring.

    python -I c2018.py select   <raw>            # splits by subject (seed 0), epochs, captions -> <raw>/epochs.parquet
    python -I c2018.py download <raw> [par=16]   # .mat signals of the test/val/B records (S3 mirror), SHA256-checked
    python -I c2018.py build    <raw> <data>     # .npy segments + data/domains/{eeg,eeg-train} parquets + stats.json

<raw> = runs/domains_raw/eeg/c2018; run with runs/eeg_venv/bin/python. A record is a subject. An epoch's caption
(fixed before any result) is its stage sentence then one sentence per overlapping scored event.
"""

import hashlib
import json
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

FS, EPOCH, MIN_OVERLAP = 200, 6000, 600  # Hz, samples per 30-s epoch, 3 s
STAGES = {"W": "Wake.", "N1": "Stage N1 sleep.", "N2": "Stage N2 sleep.", "N3": "Stage N3 sleep.", "R": "REM sleep."}
EVENTS = {  # annotation label -> sentence
    "arousal_spontaneous": "Spontaneous arousal.", "arousal_rera": "Respiratory effort-related arousal.",
    "arousal_plm": "Arousal with limb movement.", "arousal_bruxism": "Arousal with bruxism.",
    "arousal_snore": "Arousal with snoring.", "arousal_noise": "Arousal with noise.",
    "resp_obstructiveapnea": "Obstructive apnea.", "resp_centralapnea": "Central apnea.", "resp_mixedapnea": "Mixed apnea.",
    "resp_hypopnea": "Hypopnea.", "resp_partialobstructive": "Partial airway obstruction.",
    "resp_hypoventilation": "Hypoventilation.", "resp_cheynestokesbreath": "Cheyne-Stokes breathing.",
}  # fmt: skip
CHANNELS = ["F3-M2", "F4-M1", "C3-M2", "C4-M1", "O1-M2", "O2-M1", "E1-M2", "Chin1-Chin2"]  # the .npy rows (uV)
N_TEST, N_VAL, N_B, PER_EVAL, PER_B = 200, 30, 300, 10, 40  # subjects; epochs per test/val subject, per B subject
URL = "https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0/"


def epochs(raw, rec):
    """Scored epochs of a record: [(epoch, stage, caption)]."""
    import wfdb

    base = f"{raw}/training/{rec}/{rec}"
    a, n = wfdb.rdann(base, "arousal"), wfdb.rdheader(base).sig_len // EPOCH
    stage, events, open_ = [None] * n, [set() for _ in range(n)], {}
    marks = [(s, x) for s, x in zip(a.sample.tolist(), a.aux_note) if x in STAGES]
    for i, (s, x) in enumerate(marks):  # a stage holds until the next mark
        for k in range(s // EPOCH, min((marks[i + 1][0] if i + 1 < len(marks) else n * EPOCH) // EPOCH, n)):
            stage[k] = x
    for s, x in zip(a.sample.tolist(), a.aux_note):
        if x.startswith("("):
            open_[x[1:]] = s
        elif x.endswith(")") and x[:-1] in open_:
            lab, on, off = x[:-1], open_.pop(x[:-1]), s
            assert lab in EVENTS, lab
            for k in range(on // EPOCH, min(off // EPOCH, n - 1) + 1):
                if min(off, (k + 1) * EPOCH) - max(on, k * EPOCH) >= min(MIN_OVERLAP, off - on):
                    events[k].add(lab)
    assert not open_, (rec, open_)
    return [(k, st, " ".join([STAGES[st]] + [EVENTS[e] for e in EVENTS if e in events[k]])) for k, st in enumerate(stage) if st]


def select(raw):
    recs = sorted(r.split("/")[1] for r in open(f"{raw}/meta/RECORDS").read().split() if r.startswith("training/"))
    rng = np.random.default_rng(0)
    order = rng.permutation(recs)
    split = {r: "test" for r in order[:N_TEST]} | {r: "val" for r in order[N_TEST : N_TEST + N_VAL]}
    split |= {r: "B" for r in order[N_TEST + N_VAL : N_TEST + N_VAL + N_B]} | {r: "A" for r in order[N_TEST + N_VAL + N_B :]}
    with Pool(16) as p:
        ep = p.starmap(epochs, [(raw, r) for r in recs])
    rows = []
    for r, e in zip(recs, ep):  # one generator, sorted records
        m = {"test": PER_EVAL, "val": PER_EVAL, "B": PER_B, "A": 0}[split[r]]
        pick = set(rng.choice(len(e), m, replace=False).tolist()) if m else set()
        rows += [dict(record=r, epoch=k, stage=st, caption=c, split=split[r], selected=i in pick) for i, (k, st, c) in enumerate(e)]
    df = pd.DataFrame(rows)
    df.to_parquet(f"{raw}/epochs.parquet", index=False)
    print(df.groupby("split").agg(records=("record", "nunique"), epochs=("epoch", "size"), selected=("selected", "sum")))
    print(df[df.selected].groupby("split").stage.value_counts(normalize=True).unstack().round(3))


def download(raw, par=16):
    df = pd.read_parquet(f"{raw}/epochs.parquet")
    recs = sorted(df[df.selected].record.unique())
    sums = dict(line.split()[::-1] for line in open(f"{raw}/meta/SHA256SUMS.txt") if line.strip())
    rel = [f"training/{r}/{r}.mat" for r in recs]

    def ok(f):
        p = f"{raw}/{f}"
        if not os.path.exists(p):
            return False
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        if h.hexdigest() != sums[f]:
            os.remove(p)
            return False
        return True

    for attempt in range(3):
        todo = [f for f in rel if not ok(f)]
        print(f"attempt {attempt}: {len(rel) - len(todo)}/{len(rel)} verified, {len(todo)} to fetch", flush=True)
        if not todo:
            return
        cfg = f"{raw}/curl.cfg"
        with open(cfg, "w") as fh:
            fh.writelines(f'url = "{URL}{f}"\noutput = "{raw}/{f}"\n' for f in todo)
        subprocess.run(["curl", "-s", "-f", "--create-dirs", "--retry", "5", "-Z", "--parallel-max", str(par), "-K", cfg])
    sys.exit(f"{sum(not ok(f) for f in rel)} files still missing or corrupt")


def segments(raw, rec, ks):
    """Save epochs ``ks`` of a record as float16 [8, 6000] uV arrays; return their checks."""
    import wfdb

    base = f"{raw}/training/{rec}/{rec}"
    x = wfdb.rdrecord(base, channels=list(range(len(CHANNELS))), physical=False)
    assert x.sig_name == CHANNELS and x.fs == FS and set(x.units) == {"uV"}, (rec, x.sig_name, x.units)
    d = x.d_signal.astype(np.float32)
    v = (d - np.array(x.baseline, np.float32)) / np.array(x.adc_gain, np.float32)
    os.makedirs(f"{raw}/npy/{rec}", exist_ok=True)
    out = []
    for k in ks:
        s = v[k * EPOCH : (k + 1) * EPOCH].T
        path = f"{raw}/npy/{rec}/{rec}_e{k:04d}.npy"
        np.save(path, s.astype(np.float16))
        out.append(dict(record=rec, epoch=k, path=path, finite=bool(np.isfinite(s).all()), flat=int((s[:6].std(1) == 0).sum()),
                        max_abs=float(np.abs(s[:6]).max())))  # fmt: skip
    return out


def build(raw, data):
    df = pd.read_parquet(f"{raw}/epochs.parquet")
    sel = df[df.selected]
    with Pool(16) as p:
        chk = pd.DataFrame([c for cs in p.starmap(segments, [(raw, r, g.epoch.tolist()) for r, g in sel.groupby("record")]) for c in cs])
    sel = sel.merge(chk, on=["record", "epoch"], validate="1:1")
    bad = ~sel.finite | (sel.flat > 0)  # non-finite or flat (disconnected) channel
    keep = sel[~bad]
    os.makedirs(f"{data}/eeg", exist_ok=True)
    os.makedirs(f"{data}/eeg-train", exist_ok=True)
    cols = ["path", "captions", "record", "epoch", "stage"]
    tab = lambda s: keep[keep.split == s].assign(captions=lambda d: d.caption.map(lambda c: [c]))[cols].reset_index(drop=True)  # noqa: E731
    ev = {s: tab(s) for s in ("test", "val", "B")}
    ev["test"].to_parquet(f"{data}/eeg/test.parquet", index=False)
    ev["val"].to_parquet(f"{data}/eeg/val.parquet", index=False)
    ev["B"].to_parquet(f"{data}/eeg-train/val.parquet", index=False)
    ev["B"][["path", "record", "epoch"]].to_parquet(f"{data}/eeg/images.parquet", index=False)
    text = df[df.split == "A"].rename(columns={"caption": "text"})[["text", "record", "epoch", "stage"]].reset_index(drop=True)
    text.to_parquet(f"{data}/eeg/text.parquet", index=False)
    subj = {s: set(df[df.split == s].record) for s in ("test", "val", "A", "B")}
    stats = dict(
        rows={"text": len(text), "images": len(ev["B"]), "test": len(ev["test"]), "val": len(ev["val"]), "train_pairs": len(ev["B"])},
        subjects={s: len(v) for s, v in subj.items()},
        disjoint=all(not (subj[a] & subj[b]) for a in subj for b in subj if a < b),
        dropped={s: int(bad[sel.split == s].sum()) for s in ("test", "val", "B")},
        stage_share={s: ev[s].stage.value_counts(normalize=True).round(4).to_dict() for s in ev} | {"text": text.stage.value_counts(normalize=True).round(4).to_dict()},
        distinct_captions={"text": int(text.text.nunique()), "test": int(ev["test"].captions.map(tuple).nunique())},
        test_captions_in_text=float(ev["test"].captions.map(lambda c: c[0]).isin(set(text.text)).mean()),
        max_abs_uV_median=float(keep.max_abs.median()),
    )  # fmt: skip
    json.dump(stats, open(f"{data}/eeg/stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    cmd, raw = sys.argv[1], sys.argv[2]
    {"select": lambda: select(raw), "download": lambda: download(raw, *map(int, sys.argv[3:])),
     "build": lambda: build(raw, sys.argv[3])}[cmd]()  # fmt: skip
