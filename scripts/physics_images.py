"""Physics windows drawn as images of their channels and snapshots, for the VLM comparison.

Writes PNGs and the domains ``physics-img`` and ``physics-img-train``; ``redraw`` overwrites existing PNGs.

    python -m scripts.physics_images [k=3000] [layout: grid | last]
    # grid: one row per channel, the 4 snapshots as columns
    # last: the last snapshot only, one panel per channel (domains physics-imglast[-train])
"""

import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/domains"
LAYOUT = sys.argv[2] if len(sys.argv) > 2 else "grid"
PNG = ROOT / "runs/domains_raw/physics" / ("png-grid" if LAYOUT == "grid" else "png-last")
NAME = "physics-img" if LAYOUT == "grid" else "physics-imglast"
REDRAW = len(sys.argv) > 3 and sys.argv[3] == "redraw"
MAX_IN, DPI = 12.8, 100  # longest side of a figure, inches


def channels(path):
    """The window ``[T, H, W, C]`` and a label per channel ("velocity x", "D xy")."""
    x, meta = np.load(path), json.loads(Path(path).with_suffix(".json").read_text())
    comps = [[""], ["x", "y"], ["xx", "xy", "yx", "yy"]]
    labels = [f"{f} {c}".strip() for o, fs in enumerate(meta["fields"]) for f in fs for c in comps[o]]
    assert len(labels) == x.shape[-1], (path, labels, x.shape)
    return x, labels


def colours(v):
    """Colormap and limits of one channel: RdBu_r centred at 0 if signed, else viridis over [min, max]."""
    if (v < 0).mean() > 0.01 and v.min() < -0.05 * np.abs(v).max():
        m = float(np.percentile(np.abs(v), 99.5)) or 1.0
        return "RdBu_r", -m, m
    lo, hi = float(v.min()), float(v.max())
    return "viridis", lo, hi if hi > lo else lo + 1e-6


def figure(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, labels = channels(path)
    T, X, Y, C = x.shape
    aspect = Y / X  # arrays are (x, y), drawn transposed with y up
    lab, cb, gap, top = 1.15, 0.75, 0.06, 0.3  # inches: row labels, colorbar column, gaps, column titles
    if LAYOUT == "grid":
        rows, cols, frames = C, T, list(range(T))
        pw = (MAX_IN - lab - cb - gap * cols) / cols
        if rows * (pw * aspect + gap) + top > MAX_IN:
            pw = ((MAX_IN - top) / rows - gap) / aspect
        ph = pw * aspect
        fig = plt.figure(figsize=(lab + cols * (pw + gap) + cb, top + rows * (ph + gap)), dpi=DPI)
        W, H = fig.get_size_inches()
        for r in range(rows):
            v = x[..., r]
            cmap, vmin, vmax = colours(v)
            y0 = H - top - (r + 1) * (ph + gap) + gap / 2
            for c in frames:
                ax = fig.add_axes([(lab + c * (pw + gap)) / W, y0 / H, pw / W, ph / H])
                im = ax.imshow(v[c].T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="antialiased")
                ax.set_xticks([]), ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"t{c}", fontsize=10)
                if c == 0:
                    ax.set_ylabel(labels[r], fontsize=10, rotation=0, ha="right", va="center", labelpad=6)
            cax = fig.add_axes([(lab + cols * (pw + gap) + 0.05) / W, y0 / H, 0.12 / W, ph / H])
            fig.colorbar(im, cax=cax).ax.tick_params(labelsize=7)
    else:  # last: one panel per channel
        head = 0.3
        best = None
        for cols in range(1, C + 1):
            rows = math.ceil(C / cols)
            pw = (MAX_IN - 0.1) / cols - cb - gap
            if rows * (pw * aspect + head + gap) > MAX_IN:
                pw = ((MAX_IN - 0.1) / rows - head - gap) / aspect
            if best is None or pw > best[0]:
                best = (pw, rows, cols)
        pw, rows, cols = best
        ph = pw * aspect
        fig = plt.figure(figsize=(0.1 + cols * (pw + cb + gap), rows * (ph + head + gap)), dpi=DPI)
        W, H = fig.get_size_inches()
        for i in range(C):
            r, c = divmod(i, cols)
            v = x[-1, ..., i]
            cmap, vmin, vmax = colours(v)
            x0, y0 = 0.05 + c * (pw + cb + gap), H - (r + 1) * (ph + head + gap) + gap / 2
            ax = fig.add_axes([x0 / W, y0 / H, pw / W, ph / H])
            im = ax.imshow(v.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="antialiased")
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(labels[i], fontsize=11)
            cax = fig.add_axes([(x0 + pw + 0.05) / W, y0 / H, 0.12 / W, ph / H])
            fig.colorbar(im, cax=cax).ax.tick_params(labelsize=7)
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
    out = {s: pd.read_parquet(DATA / "physics" / f"{s}.parquet") for s in ("val", "test")}
    train = pd.read_parquet(DATA / "physics-train" / "val.parquet")
    first = train.sample(frac=1, random_state=0).head(k)
    todo = [(p, png(p)) for df in (out["val"], out["test"], first) for p in df.path]
    if sys.argv[3:] == ["draws"]:  # PNGs only, no parquet
        import torch

        shuffled = train.sample(frac=1, random_state=0)
        rows = [p for d in (1, 2) for p in shuffled.iloc[torch.randperm(len(shuffled), generator=torch.Generator().manual_seed(d))[:300].numpy()].path]
        rows += [shuffled.path.iloc[i] for f in sorted((DATA / "physics-train").glob("select-k*-d*.json")) for i in json.loads(f.read_text())]
        todo = [(p, png(p)) for p in dict.fromkeys(rows)]
    with Pool(32) as pool:
        for i, _ in enumerate(pool.imap_unordered(draw, todo, chunksize=8)):
            if i % 500 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    if sys.argv[3:] == ["draws"]:
        sys.exit(print(f"drew {len(todo)} windows of draws 1, 2 into {PNG}"))
    for name in (NAME, f"{NAME}-train"):
        (DATA / name).mkdir(exist_ok=True)
    for split in ("val", "test"):
        out[split].assign(path=out[split].path.map(png)).to_parquet(DATA / NAME / f"{split}.parquet", index=False)
    train.assign(path=train.path.map(png)).to_parquet(DATA / f"{NAME}-train" / "val.parquet", index=False)
    what = ("each channel as a row, the window's 4 snapshots t0..t3 as columns, one colour scale per row"
            if LAYOUT == "grid" else "the window's last snapshot, one panel per channel")  # fmt: skip
    (DATA / NAME / "README.md").write_text(
        f"# {NAME}: data/domains/physics windows drawn as images (scripts/physics_images.py {LAYOUT}), for the VLM comparison only.\n\n"
        f"val/test: the rows of data/domains/physics with `path` = the PNG of the window ({what}; labels are the field\n"
        "names and components only, as Walrus gets them); same `captions`, `params`, `id`. RdBu_r centred at 0 for\n"
        "signed channels (>1% negative values and min < -5% of max |value|), viridis over [min, max] otherwise; at most\n"
        "1,280 px on the long side (100 dpi).\n"
    )
    (DATA / f"{NAME}-train" / "README.md").write_text(
        f"# {NAME}-train: data/domains/physics-train with `path` = the window's PNG (scripts/physics_images.py {LAYOUT});\n"
        f"only the first {k} pairs after a seed-0 shuffle are drawn (the pairs a VLM fine-tunes on, as fit:physics-train:<k>).\n"
    )
    print(f"drew {len(todo)} windows into {PNG}")
