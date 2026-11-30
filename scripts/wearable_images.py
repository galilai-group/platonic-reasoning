"""Wrist accelerometer windows drawn as line plots of x, y, z, for the VLM comparison.

Writes PNGs (y range -2 to 2 g unless exceeded) and the domains ``wearable-img`` and ``wearable-img-train``.

    python -m scripts.wearable_images [k=3000] [redraw]
    python -m scripts.wearable_images 3000 draws    # also the pairs of draws 1, 2 (k <= 300) and the selected pairs: PNGs only
"""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/domains"
PNG = ROOT / "runs/domains_raw/wearable/png"
REDRAW = "redraw" in sys.argv[2:]
DPI, W, H, RATE = 100, 10.0, 6.0, 30


def figure(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.load(path).astype(np.float32)  # [3, 900], g
    t = np.arange(x.shape[1]) / RATE
    lim = max(2.0, np.ceil(np.abs(x).max() * 2) / 2)
    fig, axes = plt.subplots(3, 1, figsize=(W, H), dpi=DPI, sharex=True)
    for ax, a, name, color in zip(axes, x, "xyz", ("tab:blue", "tab:orange", "tab:green")):
        ax.plot(t, a, color=color, lw=1.0)
        ax.axhline(0, color="0.6", lw=0.6, ls=":")
        ax.set(ylim=(-lim, lim), xlim=(0, t[-1]))
        ax.set_ylabel(f"{name} (g)", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="0.9", lw=0.6)
    axes[-1].set_xlabel("time (s)", fontsize=11)
    axes[-1].set_xticks(range(0, 31, 5))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.09, hspace=0.12)
    return fig


def draw(args):
    src, dst = args
    if REDRAW or not Path(dst).exists():
        import matplotlib.pyplot as plt

        fig = figure(src)
        fig.savefig(dst + ".tmp.png", dpi=DPI)
        plt.close(fig)
        Path(dst + ".tmp.png").rename(dst)
    return dst


if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    PNG.mkdir(parents=True, exist_ok=True)
    png = lambda p: str(PNG / (Path(p).stem + ".png"))  # noqa: E731
    out = {s: pd.read_parquet(DATA / "wearable" / f"{s}.parquet") for s in ("val", "test")}
    train = pd.read_parquet(DATA / "wearable-train" / "val.parquet")
    first = train.sample(frac=1, random_state=0).head(k)
    todo = [(p, png(p)) for df in (out["val"], out["test"], first) for p in df.path]
    if "draws" in sys.argv[2:]:  # PNGs only, no parquet
        import torch

        shuffled = train.sample(frac=1, random_state=0)
        rows = [p for d in (1, 2) for p in shuffled.iloc[torch.randperm(len(shuffled), generator=torch.Generator().manual_seed(d))[:300].numpy()].path]
        rows += [shuffled.path.iloc[i] for f in sorted((DATA / "wearable-train").glob("select-k*-d*.json")) for i in json.loads(f.read_text())]
        todo = [(p, png(p)) for p in dict.fromkeys(rows)]
    with Pool(min(32, len(os.sched_getaffinity(0)))) as pool:
        for i, _ in enumerate(pool.imap_unordered(draw, todo, chunksize=16)):
            if i % 500 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    if "draws" in sys.argv[2:]:
        sys.exit(print(f"drew {len(todo)} windows of draws 1, 2 into {PNG}"))
    for name in ("wearable-img", "wearable-img-train"):
        (DATA / name).mkdir(exist_ok=True)
    for split in ("val", "test"):
        out[split].assign(path=out[split].path.map(png)).to_parquet(DATA / "wearable-img" / f"{split}.parquet", index=False)
    train.assign(path=train.path.map(png)).to_parquet(DATA / "wearable-img-train" / "val.parquet", index=False)
    (DATA / "wearable-img" / "README.md").write_text(
        "# wearable-img: data/domains/wearable windows drawn as line plots (scripts/wearable_images.py), for the VLM\n"
        "comparison only.\n\n"
        "val/test: the rows of data/domains/wearable with `path` = the PNG of the window; same `captions` and other columns.\n"
        "Drawn: what ssl-wearables reads, i.e. the 30-s window of x, y, z wrist acceleration (g) at 30 Hz, three stacked\n"
        "panels over time (0-30 s), y range +-2 g (wider only if the window exceeds it). No title, participant, time of day\n"
        "or annotation. 1000 x 600 px (100 dpi).\n"
    )
    (DATA / "wearable-img-train" / "README.md").write_text(
        "# wearable-img-train: data/domains/wearable-train with `path` = the window's PNG (scripts/wearable_images.py);\n"
        f"only the first {k} pairs after a seed-0 shuffle are drawn (the pairs a VLM fine-tunes on, as\n"
        "fit:wearable-train:<k>).\n"
    )
    print(f"drew {len(todo)} windows into {PNG}")
