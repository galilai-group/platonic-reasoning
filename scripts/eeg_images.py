"""Sleep-EEG epochs drawn as 30-s pages of the 6 EEG channels, for the VLM comparison.

Writes PNGs to runs/domains_raw/eeg/png and the domains ``eeg-img`` and ``eeg-img-train``.

    python -m scripts.eeg_images [k=3000]
    python -m scripts.eeg_images 3000 draws    # also the pairs of draws 1, 2 (k <= 300) and the selected pairs: PNGs only
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, PNG = ROOT / "data/domains", ROOT / "runs/domains_raw/eeg/png"
NAMES, FS, GAP = ["F3-M2", "F4-M1", "C3-M2", "C4-M1", "O1-M2", "O2-M1"], 200, 150.0


def eeg_figure(x):
    """The 6 EEG rows of a segment ([>= 6, 6000] uV at 200 Hz) on a 30-s page."""
    from matplotlib.figure import Figure
    from scipy.signal import butter, sosfiltfilt

    y = sosfiltfilt(butter(4, [0.3, 35], btype="band", fs=FS, output="sos"), x[:6].astype(np.float64), axis=1)
    y = np.clip(y - np.median(y, 1, keepdims=True), -GAP, GAP)
    t = np.arange(y.shape[1]) / FS
    paper, minor, major, ink = "#ffffff", "#ececec", "#c9c9c9", "#111111"
    fig = Figure(figsize=(10, 5.6), dpi=100, facecolor=paper)
    ax = fig.add_axes([0.075, 0.08, 0.915, 0.9])
    for s in range(31):
        ax.axvline(s, color=major if s % 5 == 0 else minor, lw=0.8 if s % 5 == 0 else 0.5, zorder=0)
    for i, name in enumerate(NAMES):
        base = (len(NAMES) - i) * GAP * 1.4
        ax.plot(t, base + y[i], color=ink, lw=0.5)
        ax.text(-0.4, base, name, ha="right", va="center", fontsize=9, family="DejaVu Sans Mono", color=ink)
    ax.plot([29.6, 29.6], [0.15 * GAP, 0.15 * GAP + 75], color="#b00020", lw=2)  # 75 uV scale bar
    ax.text(29.45, 0.15 * GAP + 37, "75 µV", ha="right", va="center", fontsize=8, color="#b00020")
    ax.set_xlim(0, 30), ax.set_ylim(0, (len(NAMES) + 1) * GAP * 1.4)
    ax.set_xticks(range(0, 31, 5)), ax.set_yticks([])
    ax.tick_params(labelsize=8, length=0, colors="#555555")
    ax.set_xlabel("seconds", fontsize=8, color="#555555")
    for side in ax.spines.values():
        side.set_visible(False)
    return fig


def draw(args):
    src, dst = args
    if not Path(dst).exists():
        eeg_figure(np.load(src)).savefig(dst + ".tmp.png")
        Path(dst + ".tmp.png").rename(dst)
    return dst


if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    PNG.mkdir(parents=True, exist_ok=True)
    png = lambda p: str(PNG / (Path(p).stem + ".png"))  # noqa: E731
    ev = {s: pd.read_parquet(DATA / "eeg" / f"{s}.parquet") for s in ("val", "test")}
    train = pd.read_parquet(DATA / "eeg-train" / "val.parquet")
    first = train.sample(frac=1, random_state=0).head(k)
    todo = [(p, png(p)) for df in (ev["val"], ev["test"], first) for p in df.path]
    if "draws" in sys.argv[2:]:
        import torch

        shuffled = train.sample(frac=1, random_state=0)
        rows = [p for d in (1, 2) for p in shuffled.iloc[torch.randperm(len(shuffled), generator=torch.Generator().manual_seed(d))[:300].numpy()].path]
        rows += [shuffled.path.iloc[i] for f in sorted((DATA / "eeg-train").glob("select-k*-d*.json")) for i in json.loads(f.read_text())]
        todo = [(p, png(p)) for p in dict.fromkeys(rows)]
    with Pool(32) as pool:
        for i, _ in enumerate(pool.imap_unordered(draw, todo, chunksize=16)):
            if i % 1000 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    if "draws" in sys.argv[2:]:
        sys.exit(print(f"drew {len(todo)} windows of draws 1, 2 into {PNG}"))
    for name in ("eeg-img", "eeg-img-train"):
        (DATA / name).mkdir(exist_ok=True)
    for s in ("val", "test"):
        ev[s].assign(path=ev[s].path.map(png)).to_parquet(DATA / "eeg-img" / f"{s}.parquet", index=False)
    train.assign(path=train.path.map(png)).to_parquet(DATA / "eeg-img-train" / "val.parquet", index=False)
    (DATA / "eeg-img" / "README.md").write_text(
        "# eeg-img: the eeg epochs drawn as 30-s pages of their 6 EEG channels (scripts/eeg_images.py), for the VLM\n"
        "comparison only. val/test: the rows of data/domains/eeg with `path` = the epoch's PNG; same captions.\n"
    )
    (DATA / "eeg-img-train" / "README.md").write_text(
        f"# eeg-img-train: data/domains/eeg-train with `path` = the epoch's PNG (scripts/eeg_images.py); only the first\n"
        f"{k} pairs after a seed-0 shuffle are drawn (the pairs a VLM fine-tunes on, as fit:eeg-train:<k>).\n"
    )
    print(f"drew {len(todo)} epochs into {PNG}")
