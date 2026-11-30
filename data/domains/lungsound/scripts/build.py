"""Build data/domains/lungsound{,-train} from SPRSound (all releases 2022-2025).

    python -I build.py <RAW = runs/domains_raw/lungsound> <OUT = data/domains/lungsound>

Recordings are resampled to 16 kHz mono and captioned by platonic.modalities.lungsound.report (template fixed before
any result). Patients are split into test, val, A (text) and B (audio pool and training pairs).
"""

import json
import sys
import wave
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import resample_poly

RAW, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(OUT.parents[2]))  # repository root
from platonic.modalities.lungsound import findings, report  # noqa: E402

RATE, N_TEST, N_VAL = 16_000, 2000, 300
LOCATIONS = {f"p{i}": n for i, n in enumerate(["left posterior", "left lateral", "right posterior", "right lateral"], 1)}


def convert(args):
    """Resample one recording to RATE mono (stdlib wave, as scipy rejects SPRSound headers)."""
    src, dst = args
    with wave.open(str(src)) as f:
        assert f.getsampwidth() == 2 and f.getcomptype() == "NONE", src
        r, ch = f.getframerate(), f.getnchannels()
        w = np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(-1, ch).astype(np.float64) / 32768.0
    w = w.mean(1)
    if not dst.exists():
        g = np.gcd(RATE, r)
        y = resample_poly(w, RATE // g, r // g) if r != RATE else w
        tmp = dst.with_suffix(".tmp.wav")
        wavfile.write(tmp, RATE, (np.clip(y, -1, 1 - 2**-15) * 32768).astype(np.int16))
        tmp.rename(dst)
    return r, len(w) / r, ch


def main():
    js = {p.stem: p for p in (RAW / "SPRSound").glob("BioCAS20*/**/*.json")}
    wavs = sorted((RAW / "SPRSound").glob("BioCAS20*/**/*.wav"), key=lambda p: p.stem)
    assert len({p.stem for p in wavs}) == len(wavs), "duplicate recording names across releases"
    (RAW / "wav16k").mkdir(exist_ok=True)
    with Pool(16) as pool:
        info = pool.map(convert, [(p, RAW / "wav16k" / f"{p.stem}.wav") for p in wavs], chunksize=16)
    rows = []
    for p, (rate, dur, ndim) in zip(wavs, info):
        patient, age, sex, loc, num = p.stem.split("_")
        a = json.loads(js[p.stem].read_text())
        ev = [e["type"] for e in a.get("event_annotation", [])]
        rec = a.get("record_annotation")
        labelled = bool(ev) and rec != "Poor Quality"
        rows.append(dict(path=str(RAW / "wav16k" / f"{p.stem}.wav"), stem=p.stem, patient=patient, age=float(age),
                         sex=int(sex), location=loc, release=p.relative_to(RAW / "SPRSound").parts[0],
                         source=str(p.relative_to(RAW)), orig_rate=rate, duration=round(dur, 3), record=rec,
                         events=ev, caption=report(ev) if labelled else None))  # fmt: skip
    df = pd.DataFrame(rows)
    noid = df.patient == ""  # no patient number
    lab = df.caption.notna() & ~noid
    # annotators' record label vs the one implied by the events
    implied = df[lab & df.record.notna()].apply(lambda r: _record(findings(r.caption)), axis=1)
    agree = (implied == df[lab & df.record.notna()].record).mean()

    pats = np.array(sorted(df.patient[~noid].unique()))
    order = pats[np.random.default_rng(0).permutation(len(pats))]
    nlab = df[lab].groupby("patient").size().reindex(order, fill_value=0)
    split, i, cum = {}, 0, 0
    for name, target in (("test", N_TEST), ("val", N_VAL)):
        cum = 0
        while cum + nlab.iloc[i] <= target:
            split[order[i]], cum, i = name, cum + nlab.iloc[i], i + 1
    rest = order[i:]
    n_a = len(rest) // 3
    split.update({p: "A" for p in rest[:n_a]} | {p: "B" for p in rest[n_a:]})
    df["split"] = df.patient.map(split).fillna("excluded (no patient number)")
    sets = {s: set(df.patient[df.split == s]) for s in ("A", "B", "val", "test")}
    assert all(not (sets[a] & sets[b]) for a in sets for b in sets if a < b)

    cols = ["path", "captions", "patient", "age", "sex", "location", "release", "duration", "stem"]
    caps = df.assign(captions=df.caption.map(lambda c: [c]))
    test = caps[lab & (df.split == "test")][cols].reset_index(drop=True)
    val = caps[lab & (df.split == "val")][cols].reset_index(drop=True)
    train = caps[lab & (df.split == "B")][cols].reset_index(drop=True)
    text = df[lab & (df.split == "A")].rename(columns={"caption": "text"})[["text", "patient", "stem"]].reset_index(drop=True)
    images = df[df.split == "B"][["path", "patient", "stem"]].reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT.parent / f"{OUT.name}-train").mkdir(exist_ok=True)
    for d, f in ((test, OUT / "test.parquet"), (val, OUT / "val.parquet"), (text, OUT / "text.parquet"),
                 (images, OUT / "images.parquet"), (train, OUT.parent / f"{OUT.name}-train" / "val.parquet")):  # fmt: skip
        d.to_parquet(f, index=False)
    df.drop(columns=["path"]).to_parquet(OUT / "recordings.parquet", index=False)

    def counts(d, col="captions"):
        return Counter(f for c in d[col] for f in findings(c[0] if col == "captions" else c))

    stats = dict(
        recordings=len(df), patients=len(pats), no_patient_number_excluded=int(noid.sum()), labelled=int(lab.sum()),
        unlabelled=Counter("poor quality" if r == "Poor Quality" else "no events" for r, c in zip(df.record[~noid], df.caption[~noid]) if pd.isna(c)),
        orig_rates=Counter(map(int, df.orig_rate)), channels=Counter(i[2] for i in info),
        duration_s=dict(zip(["min", "median", "mean", "max"], np.round([df.duration.min(), df.duration.median(), df.duration.mean(), df.duration.max()], 2).tolist())),
        rows=dict(text=len(text), images=len(images), test=len(test), val=len(val), train=len(train)),
        patients_per_split={s: len(v) for s, v in sets.items()},
        patient_sets_pairwise_disjoint=True, stems_unique=bool(df.stem.is_unique),
        record_label_agreement_2022_2023=round(float(agree), 4),
        distinct_reports=dict(text=text.text.nunique(), test=test.captions.map(tuple).nunique(), all=df.caption.nunique()),
        text_rows_equal_to_a_test_caption=int(text.text.isin({c[0] for c in test.captions}).sum()),
        findings=dict(test=counts(test), val=counts(val), train=counts(train), text=counts(text, "text")),
        reports_test=Counter(c[0] for c in test.captions).most_common(),
        event_types=Counter(e for ev in df.events for e in ev),
        locations=Counter(df.location), releases=Counter(df.release),
    )  # fmt: skip
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1, default=int))
    print(json.dumps(stats, indent=1, default=int))


def _record(f):
    cas, das = "continuous adventitious sounds" in f, "discontinuous adventitious sounds" in f
    return "CAS & DAS" if cas and das else "CAS" if cas else "DAS" if das else "Normal"


if __name__ == "__main__":
    main()
