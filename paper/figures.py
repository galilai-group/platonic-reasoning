"""The main paper's figures, from ``data/`` and ``runs/domains/``.

    python -m paper.figures [out]      # all figures into out (default paper/figs)
    python -c "from paper import figures; figures.vlm_curves('paper/figs/vlm_curves.pdf')"   # one figure
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import platonic  # noqa: F401  (puts prh on the path)
from prh import plots

PURPLE = "#9467bd"
#: (views, label, colour), bottom to top
ARMS = [
    ("bad: spans of one caption", "spans of one caption (bad)", plots.RED),
    ("control: same texts as imagine with bad views", "imagine's texts, bad views", plots.RED),
    ("neighbours (no pair)", "neighbours, no pair", PURPLE),
    ("certified neighbours", "certified neighbours", PURPLE),
    ("LLM: literal", "LLM: literal rewrite", PURPLE),
    ("LLM: paraphrase", "LLM: paraphrase", PURPLE),
    ("oracle: other captions of the photo", "other captions of the photo (oracle)", plots.BLUE),
    ("LLM: another observer", "LLM: another observer", PURPLE),
    ("LLM: imagine the photo", "LLM: imagine the photo", PURPLE),
    ("LLM: imagine-detail", "LLM: imagine, with details", PURPLE),
]


#: labels of the column-wide version
SHORT = {"spans of one caption (bad)": "spans (bad views)", "imagine's texts, bad views": "imagine's texts, bad views",
         "neighbours, no pair": "neighbours, no pair", "certified neighbours": "certified neighbours",
         "certified neighbours, round 2": "certified, round 2", "LLM: literal rewrite": "literal rewrite",
         "LLM: paraphrase": "paraphrase", "other captions of the photo (oracle)": "co-captions (oracle)",
         "LLM: another observer": "another observer", "LLM: imagine the photo": "imagine the photo",
         "LLM: imagine, with details": "imagine, with details"}  # fmt: skip


@plots.styled
def flickr(out, width=4.4, short=False):
    d = pd.read_csv("data/flickr.csv")
    d = d[~d.collapsed]
    fig, ax = plt.subplots(figsize=(width, 2.9))
    for y, (arm, label, color) in enumerate(ARMS):
        r = d[d.views == arm]["test R@1"]
        ax.barh(y, r.mean(), color=plots.light(color, 0.35), edgecolor=color, lw=0.6, height=0.7)
        ax.plot(r, [y] * len(r), "o", color=color, ms=2.5, zorder=3)
        ax.annotate(f"{r.mean():.3f}", (r.max(), y), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_yticks(range(len(ARMS)), [SHORT[label] if short else label for _, label, _ in ARMS])
    oracle = d[d.views == "oracle: other captions of the photo"]["test R@1"].mean()
    ax.axvline(oracle, color=plots.BLUE, lw=0.8, ls="--")
    ax.set_xlabel(r"R@1 with DINOv2, test pairs $\uparrow$")
    ax.set_xlim(0, 0.36)
    ax.grid(axis="y", visible=False)
    fig.savefig(out)


@plots.styled
def pairs(out):
    d = pd.read_csv("data/pairs.csv")
    fig, ax = plt.subplots(figsize=(plots.COLUMN, 2.0))
    better = {"LLM: imagine the photo", "LLM: another observer"}
    for arm, label, color in [("LLM: imagine the photo", "imagine the photo", PURPLE),
                                ("LLM: another observer", "another observer", plots.light(PURPLE, 0.45))]:  # fmt: skip
        r = d[d.views == arm].set_index("pairs").picked
        ax.plot(r.index, r.values, "o-", color=color, label=label)
    total = d[d.views.isin(better)].groupby("pairs").picked.sum()
    ax.plot(total.index, total.values, "s--", color=plots.GREEN, label="either: beats the oracle")
    ax.set_xscale("log"), plots.plain_log(ax.xaxis)
    ax.set_xlabel("validation pairs (log-scale)"), ax.set_ylabel(r"picked by the reward $\rightarrow$")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="center right", fontsize=7)
    fig.savefig(out)


@plots.styled
def models(out):
    """WIT-1024 alignment with DINOv2-g against model size."""
    d = pd.read_csv("data/wit_models.csv")
    fig, ax = plt.subplots(figsize=(plots.COLUMN, 3.1))
    llm = d[d.kind.isin(["text", "images"])]
    for kind, face, label in [("text", plots.MUTED, "language models"), ("images", "white", "LLMs that also saw images")]:
        r = llm[llm.kind == kind]
        ax.plot(r.params_B, r.wit_dinov2g, "o", ms=3.5, mfc=face, mec=plots.MUTED, mew=0.8, ls="", label=label)
    for kind, marker, color, label in [("sentence", "P", plots.GREEN, "sentence encoders (1B text pairs)"),
                                       ("bad", "v", plots.RED, "bad views, same sentences"),
                                       ("ntp", "s", plots.ORANGE, "next-token, same sentences"),
                                       ("oracle", "D", plots.BLUE, "oracle views (captioner saw pairs)"),
                                       ("platonic", "*", PURPLE, "Platonic views (ours, text only)")]:  # fmt: skip
        r = d[d.kind == kind]
        if len(r):
            ax.plot(r.params_B, r.wit_dinov2g, marker, color=color, ms=7 if marker == "*" else 4, ls="", label=label)
        for _, x in r.iterrows() if kind == "platonic" else []:  # which BERT
            ax.annotate("BERT-L" if x.params_B > 0.2 else "BERT-B", (x.params_B, x.wit_dinov2g), xytext=(5, -2),
                        textcoords="offset points", fontsize=7, color=PURPLE)  # fmt: skip
    top = llm.loc[llm.wit_dinov2g.idxmax()]
    ax.axhline(top.wit_dinov2g, color=plots.MUTED, lw=0.6, ls="--", zorder=0)
    ax.annotate(f"best LLM: {top.model}", (top.params_B, top.wit_dinov2g), xytext=(-2, 3), textcoords="offset points",
                ha="right", fontsize=7, color=plots.MUTED)  # fmt: skip
    ax.set_xscale("log"), plots.plain_log(ax.xaxis)
    ax.set_xlabel("parameters of the text model (billions, log-scale)")
    ax.set_ylabel(r"WIT-1024 mutual 10-NN, DINOv2-g $\rightarrow$")
    fig.legend(loc="outside upper center", ncol=2, fontsize=6.3, frameon=False, handletextpad=0.3, columnspacing=0.6)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)  # the legend is wider than the axes


@plots.styled
def captioner_pairs(out):
    """COCO test CIDEr against the number of pairs: ours, a rotation on the pairs only, and fine-tuned VLMs."""
    import re

    from platonic.levels import zp_seed

    seed = zp_seed("coco-karpathy-gl7")  # picked by the unpaired objective
    zero_pair = f"coco-zp-q7B-e1-gl7-cocoV-B-wp-s{seed}-mbr32"
    d = pd.read_csv("data/domain_captions.csv")
    d = d[(d.domain == "coco-karpathy-gl7") & (d.benchmark == "all")]
    test, val = (d[d.split == s].groupby("map").CIDEr.last() * 100 for s in ("test", "val"))
    ks = [10, 30, 100, 300, 1000, 3000, 10000, 30000]
    rot = {k: [test[f"curve-q7B-e1-gl7-coco{k}-d{i}-mbr32"] for i in range(3)] for k in ks}
    rot[82783] = [test["coco-capsdec-q7B-e1-gl7-coco82783-mbr32"]]
    tag = lambda k, w, s="coco": f"{s}-zpk-q7B-e1-gl7-k{k}w{w}-s{seed}-mbr32"  # noqa: E731
    both = [k for k in ks if all(tag(k, w, "val") in val for w in (1, 10, 100))]
    w = max((1, 10, 100), key=lambda w: sum(val[tag(k, w, "val")] for k in both)) if both else 10
    ours, best = {0: test[zero_pair]} if zero_pair in test else {}, (val.get(zero_pair.replace("coco-", "val-", 1)), zero_pair)
    for k in ks + [82783]:
        rv = f"val-curve-q7B-e1-gl7-coco{k}-d0-mbr32" if k < 82783 else "val-capsdec-q7B-e1-gl7-coco82783-mbr32"
        rt = rv.replace("val-", "", 1) if k < 82783 else "coco-capsdec-q7B-e1-gl7-coco82783-mbr32"
        cands = [(val[v], t) for v, t in [(rv, rt), (tag(k, w, "val"), tag(k, w))] if v in val and t in test]
        if not cands:
            continue
        cand = max(cands)
        best = cand if best[0] is None or cand[0] >= best[0] else best
        ours[k] = test[best[1]]
    vlm = pd.read_csv("data/domain_vlm.csv")
    vlm = vlm[vlm.benchmark == "coco-karpathy"]
    ft = {name: {int(re.search(r"-k(\d+)-", m)[1]) if "-ft-" in m else 0: 100 * c
                 for m, c in zip(vlm.model, vlm.CIDEr) if m == name or m.startswith(f"{name}-ft-k")}
          for name in ("qwen2.5-vl-7b", "qwen3.8-27b")}  # fmt: skip
    ours.pop(0, None)  # curves start at KMIN pairs
    for f in ft.values():
        f.pop(0, None)
    fig, ax = plt.subplots(figsize=(plots.COLUMN, 2.5))
    xs = sorted(rot)
    ax.fill_between(xs, [min(rot[k]) for k in xs], [max(rot[k]) for k in xs], color=plots.BLUE, alpha=0.15, lw=0)
    ax.plot(xs, [sum(rot[k]) / len(rot[k]) for k in xs], "-", color=plots.BLUE, lw=0.6, alpha=0.6,
            label="ours, rotation on the pairs only (3 draws)")  # fmt: skip
    if ours:
        ax.plot(sorted(ours), [ours[k] for k in sorted(ours)], "*-", color=PURPLE, ms=5, lw=1.4,
                label="ours (no network trained on pairs)")  # fmt: skip
    for (name, f), mk in zip(ft.items(), "^v"):
        if f:
            ax.plot(sorted(f), [f[k] for k in sorted(f)], f"{mk}:", color=plots.MUTED, ms=2.5, lw=0.8,
                    label=f"{'Qwen2.5-VL-7B' if '2.5' in name else 'Qwen3.8-27B'} (web-scale pairs), fine-tuned")  # fmt: skip
    ax.axhline(54.9, color=plots.MUTED, lw=0.6, ls=":", zorder=0)
    ax.annotate("Feng et al. 2019, unpaired (labelled detector)", (82783, 54.9), xytext=(0, 2), textcoords="offset points",
                ha="right", fontsize=7, color=plots.MUTED)  # fmt: skip
    ax.set_xscale("log"), ax.set_xlim(KMIN / 1.4, 1.3e5), ax.minorticks_off()
    ax.set_xticks([10, 100, 1000, 10000, 100000], ["10", "100", "1k", "10k", "100k"])
    ax.set_xlabel("COCO image-caption pairs (log-scale)")
    ax.set_ylabel(r"COCO test CIDEr $\rightarrow$")
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    fig.savefig(out)


#: colour, marker and label per model
VS = {"ours": ("#7b4fbf", "*", "ours (no network trained on pairs)"), "qwen3.8-27b": ("#c96a00", "^", "Qwen3.8-27B"),
      "gemma-4-31b": ("#22917a", "s", "Gemma-4-31B"), "gemma-4-12b": ("#22917a", "D", "Gemma-4-12B (audio)"),
      "qwen3-omni-30b": ("#c96a00", "D", "Qwen3-Omni-30B (audio)"), "qwen2.5-vl-7b": (plots.MUTED, "v", "Qwen2.5-VL-7B")}  # fmt: skip
#: panel order and titles
PANELS = {"eeg": "EEG (sleep stage $\\uparrow$)", "wearable": "Wrist motion (activity $\\uparrow$)",
          "physics": "Simulations (score $\\uparrow$)",
          "insectfrog": "Insects, frogs (species $\\uparrow$)", "bioacoustics": "Bird calls (species $\\uparrow$)",
          "lungsound": "Lung sounds (macro-F1 $\\uparrow$)", "aerial": "Satellite, 4 sets (CIDEr $\\uparrow$)",
          "cxr": "Chest X-ray (findings $\\uparrow$)", "sound": "Sound (CIDEr $\\uparrow$)", "photo": "Photos (CIDEr $\\uparrow$)"}  # fmt: skip


def _curve(ax, xs, ys, who, ms=3.0, lw=1.0):
    color, mk, label = VS[who]
    ls = "-" if who == "ours" else (":" if color == plots.MUTED else "--")
    ax.plot(xs, ys, ls, marker=mk, color=color, ms=ms * (1.6 if mk == "*" else 1), lw=lw * (1.4 if who == "ours" else 1),
            label=label, zorder=3 if who == "ours" else 2)  # fmt: skip


#: fewest pairs shown
KMIN = 10


def _pairs_axis(ax, kmax):
    ax.set_xscale("log"), ax.set_xlim(KMIN / 1.4, kmax * 1.5)
    ticks = [t for t in (10, 100, 1000, 10000, 100000) if t <= kmax * 1.5]
    ax.set_xticks(ticks, [{10: "10", 100: "100", 1000: "1k", 10000: "10k", 100000: "100k"}[t] for t in ticks])
    ax.minorticks_off()


@plots.styled
def vlm_curves(out, src="runs/domains/curves.json", kmax=3000):
    """Every domain's test score against the number of pairs, ours and fine-tuned VLMs."""
    import json

    res = json.loads(Path(src).read_text())
    floors = json.loads(Path("data/noinput_floors.json").read_text()) if Path("data/noinput_floors.json").exists() else {}
    tabs = [t for t in PANELS if t in res and res[t]["ours"]]
    n = len(tabs)
    cols = min(4, n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(plots.PAGE, 1.45 * rows + 0.35), squeeze=False)
    for ax, tab in zip(axes.flat, tabs):
        r = res[tab]
        ours = {int(k): v["test"] for k, v in r["ours"].items() if KMIN <= int(k) <= kmax}
        _curve(ax, sorted(ours), [ours[k] for k in sorted(ours)], "ours")
        for who, c in r["vlm"].items():
            pts = {int(k): v for k, v in c.items() if k.isdigit() and KMIN <= int(k) <= kmax}
            if pts and who in VS:
                _curve(ax, sorted(pts), [pts[k] for k in sorted(pts)], who, ms=2.4, lw=0.8)
        if tab in floors:  # caption that reads no input
            ax.axhline(floors[tab], color="0.45", ls=":", lw=0.9, label="no input")
        _pairs_axis(ax, kmax)
        ax.set_title(PANELS[tab], fontsize=7)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("paired samples (log)", fontsize=7)
    seen = {}
    for ax in axes.flat[:n]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    ncol = len(seen) if len(seen) <= 4 else -(-len(seen) // 2)  # at most two legend rows
    fig.legend(seen.values(), seen.keys(), loc="upper center", ncol=ncol, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 1.0))  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.3 if ncol == len(seen) else 0.45) / (1.45 * rows + 0.35)))
    fig.savefig(out)


def _spectrogram_png(path, out, seconds=5.0):
    """Save a clip's spectrogram (first ``seconds``, up to 12 kHz) as a PNG."""
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import spectrogram

    r, w = wavfile.read(path)
    w = (w.mean(1) if w.ndim == 2 else w)[: int(seconds * r)].astype("float32")
    f, _, s = spectrogram(w, r, nperseg=512, noverlap=384)
    db = 10 * np.log10(s[f <= 12000] + 1e-10)
    lo, hi = np.percentile(db, [5, 99.5])
    plt.imsave(out, np.clip((db - lo) / (hi - lo), 0, 1)[::-1], cmap="magma")


def teaser_assets(out="paper/figs/teaser", k=100):
    """Teaser retrieval panel: the top-3 insect and frog calls for a species, with the map fitted on ``k`` pairs."""
    import json

    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    from platonic import domain
    from scripts import retrieval_ours as ro
    from prh import features

    model, td = ro.jepa("insectfrog")
    z, mu = ro.mapped("insectfrog", model, f"fit:insectfrog-train:{k}", td)
    rows = domain.pairs("insectfrog")
    test = torch.tensor(rows.test.to_numpy())
    t = rows[rows.test.to_numpy()].reset_index(drop=True)
    zz = torch.nn.functional.normalize(z[test] - mu, dim=1)
    for name in t.species.value_counts().index:
        query = next(c[0] for c, s in zip(t.captions, t.species) if s == name)
        q = torch.nn.functional.normalize(features.embed_texts(model, [query]).float() - mu, dim=1)
        top = (zz @ q.T).squeeze(1).topk(3).indices.tolist()
        if all(t.species[i] == name for i in top):
            break
    for j, i in enumerate(top):
        _spectrogram_png(t.path[i], out / f"call{j + 1}.png")
    ex = {"retrieval": {"query": query, "species": name, "top": [t.species[i] for i in top], "n": len(t)}}
    (out / "examples.json").write_text(json.dumps(ex, indent=1))
    print(json.dumps(ex, indent=1)[:1500])


def teaser_captions(out="paper/figs/teaser", k=10):
    """Teaser captions of a simulation, an EEG epoch and a wrist-motion window, with the map fitted on ``k`` pairs."""
    import json

    from PIL import Image

    from platonic.modalities import wearable

    out = Path(out)
    first = lambda rows, ok: next(x for x in rows if ok(x))  # noqa: E731
    sim = json.loads(Path(f"runs/domains/physics/captions-demo-physics-k{k}.json").read_text())
    s = first(sim, lambda x: x["pred"] == x["refs"][0] and "Rayleigh" in x["pred"])
    Image.open(Path("runs/domains_raw/physics/png-last") / (Path(s["path"]).stem + ".png")).convert("RGB").save(out / "sim.png")  # last step, four fields stacked
    eeg = json.loads(Path(f"runs/domains/eeg/captions-demo-eeg-k{k}.json").read_text())
    e = first(eeg, lambda x: x["pred"] == x["refs"][0] and not x["pred"].startswith("Wake"))
    Image.open(Path("runs/domains_raw/eeg/png") / (Path(e["path"]).stem + ".png")).convert("RGB").save(out / "eeg.png")
    wea = json.loads(Path(f"runs/domains/wearable/captions-demo-wearable-k{k}.json").read_text())
    w = first(wea, lambda x: wearable.activity(x["pred"]) == wearable.activity(x["refs"][0])
              and wearable.activity(x["refs"][0]) in ("walking", "cycling", "sports", "vehicle"))
    Image.open(Path("runs/domains_raw/wearable/png") / (Path(w["path"]).stem + ".png")).convert("RGB").save(out / "wrist10.png")
    f = out / "examples.json"
    ex = json.loads(f.read_text()) if f.exists() else {}
    ex[f"captions_k{k}"] = {"sim": {"id": Path(s["path"]).stem, "ours": s["pred"], "truth": s["refs"][0]},
                            "eeg": {"id": Path(e["path"]).stem, "ours": e["pred"], "truth": e["refs"][0]},
                            "wrist": {"id": Path(w["path"]).stem, "ours": w["pred"], "truth": w["refs"][0],
                                      "label": wearable.activity(w["refs"][0])}}  # fmt: skip
    f.write_text(json.dumps(ex, indent=1))
    print(json.dumps(ex[f"captions_k{k}"], indent=1))


def _shade(ax, patch, extent, base, light):
    """Fill ``patch`` with ``base``, lit from ``light``."""
    import matplotlib
    import numpy as np

    x0, x1, y0, y1 = extent
    xx, yy = np.meshgrid(np.linspace(x0, x1, 90), np.linspace(y1, y0, 90))
    t = np.clip(np.hypot(xx - light[0], yy - light[1]) / max(x1 - x0, y1 - y0), 0, 1)[..., None]
    rgb = np.array(matplotlib.colors.to_rgb(base))
    img = np.where(t < 0.55, 1 - (1 - rgb) * (0.25 + t / 0.55 * 0.75), rgb * (1 - 0.5 * (t - 0.55) / 0.45))
    ax.add_patch(patch)
    ax.imshow(img, extent=extent, clip_path=patch, zorder=patch.get_zorder(), interpolation="bilinear", aspect="auto")


def _object(ax, kind, x, y, s, color, z=3):
    """A shaded cone, cube or sphere of size ``s`` (inches) centred at (x, y)."""
    import matplotlib
    import numpy as np
    from matplotlib.patches import Circle, Polygon

    if kind == "sphere":
        _shade(ax, Circle((x, y), 0.45 * s, ec="none", fc=color, zorder=z), (x - 0.45 * s, x + 0.45 * s, y - 0.45 * s, y + 0.45 * s),
               color, (x - 0.17 * s, y + 0.17 * s))  # fmt: skip
    elif kind == "cone":
        a = np.linspace(np.pi, 2 * np.pi, 30)
        pts = [(x, y + 0.5 * s), *zip(x + 0.36 * s * np.cos(a), y - 0.4 * s + 0.09 * s * np.sin(a))]
        _shade(ax, Polygon(pts, closed=True, ec="none", fc=color, zorder=z), (x - 0.36 * s, x + 0.36 * s, y - 0.5 * s, y + 0.5 * s),
               color, (x - 0.14 * s, y))  # fmt: skip
    else:  # cube
        a, d, rgb = 0.32 * s, 0.14 * s, np.array(matplotlib.colors.to_rgb(color))
        x0, y0 = x - d / 2, y - d / 2
        ax.add_patch(Polygon([(x0 - a, y0 + a), (x0 - a + d, y0 + a + d), (x0 + a + d, y0 + a + d), (x0 + a, y0 + a)],
                             fc=1 - 0.55 * (1 - rgb), ec="none", zorder=z))  # fmt: skip
        ax.add_patch(Polygon([(x0 + a, y0 - a), (x0 + a + d, y0 - a + d), (x0 + a + d, y0 + a + d), (x0 + a, y0 + a)],
                             fc=0.7 * rgb, ec="none", zorder=z))  # fmt: skip
        _shade(ax, Polygon([(x0 - a, y0 - a), (x0 + a, y0 - a), (x0 + a, y0 + a), (x0 - a, y0 + a)], ec="none", fc=color, zorder=z),
               (x0 - a, x0 + a, y0 - a, y0 + a), color, (x0 - 0.4 * a, y0 + 0.4 * a))  # fmt: skip


@plots.styled
def ceiling(out):
    """Theorem 1 on a toy world: a good and a bad image anchor, and where the text JEPA lands."""
    from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle

    W, H = plots.PAGE, 2.25
    fig = plt.figure(figsize=(W, H), layout="none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W), ax.set_ylim(0, H), ax.axis("off")
    gold, teal, gray = "#E6A11F", "#17BECF", "#9a9a9a"
    states = [("cone", 0.5, ["a cone", "a pointy cone"]), ("cube", 0.3, ["a cube", "a box"]), ("sphere", 0.2, ["a ball", "a sphere"])]
    arrow = lambda a, b, c="black", ls="-", both=False, lw=0.9: ax.annotate(  # noqa: E731
        "", xy=b, xytext=a, arrowprops={"arrowstyle": "<|-|>" if both else "-|>", "color": c, "lw": lw, "ls": ls,
                                        "shrinkA": 1, "shrinkB": 1, "mutation_scale": 7})  # fmt: skip
    # (a)
    ax.text(0.03, H - 0.05, "(a) One world, two modalities", va="top", fontsize=9)
    ax.text(1.3, 1.86, r"world $z\sim p$", ha="center", va="bottom")
    ax.text(0.45, 1.86, "texts", color=plots.ORANGE, ha="center", va="bottom")
    ax.text(2.16, 1.86, "images", color=plots.BLUE, ha="center", va="bottom")
    arrow((0.93, 1.92), (0.66, 1.92)), arrow((1.67, 1.92), (1.9, 1.92))
    for i, (kind, p, words) in enumerate(states):
        y = 1.55 - 0.52 * i
        _object(ax, kind, 1.18, y, 0.34, gray)
        ax.text(1.42, y, f"${p:.1f}$".replace("0.", "."), va="center", color=plots.MUTED)
        ax.text(0.45, y, r"\texttt{" + words[0] + r"}" + "\n" + r"\texttt{" + words[1] + r"}", ha="center", va="center",
                linespacing=1.15, bbox={"boxstyle": "round,pad=0.2", "fc": plots.light(plots.ORANGE, 0.9), "ec": plots.ORANGE, "lw": 0.6})  # fmt: skip
        for x0, c in ((1.78, gold), (2.18, teal)):
            ax.add_patch(Rectangle((x0, y - 0.19), 0.36, 0.38, fc="white", ec="black", lw=0.6, zorder=2))
            _object(ax, kind, x0 + 0.18, y, 0.27, c)
    ax.text(0.45, 0.12, r"$\nu_1$: the wording", color=plots.ORANGE, ha="center", va="bottom")
    ax.text(2.16, 0.12, r"$\nu_2$: the color", color=plots.BLUE, ha="center", va="bottom")
    # (b), (c)
    spots = [("cone", 0.45, 1.0), ("cube", 1.05, 1.4), ("sphere", 1.65, 0.95)]
    for k, (x0, title, color) in enumerate([(2.62, r"(b) Good anchor: $g$ encodes $z$", plots.GREEN),
                                            (4.84, r"(c) Bad anchor: $g$ encodes $z$ and $\nu_2$", plots.RED)]):  # fmt: skip
        ax.add_patch(FancyBboxPatch((x0, 0.06), 2.12, H - 0.38, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=plots.light(color, 0.95), ec=color, lw=0.7))  # fmt: skip
        ax.text(x0 + 0.06, H - 0.05, title, va="top", fontsize=9, color=color)
        for kind, sx, sy in spots:
            x, y = x0 + sx, sy
            if k == 0:  # both colors at one point
                _object(ax, kind, x - 0.05, y + 0.03, 0.26, gold), _object(ax, kind, x + 0.05, y - 0.03, 0.26, teal, z=4)
                ax.add_patch(Ellipse((x, y), 0.5, 0.42, fc="none", ec=plots.ORANGE, lw=0.9, ls="--", zorder=5))
            else:  # the color splits the state
                ax.plot([x - 0.22, x + 0.22], [y, y], color=plots.MUTED, lw=0.7, ls=":", zorder=2)
                _object(ax, kind, x - 0.22, y, 0.26, gold), _object(ax, kind, x + 0.22, y, 0.26, teal)
                ax.plot(x, y, marker="x", color="black", ms=5, mew=1.3, zorder=6)
                ax.add_patch(Ellipse((x, y), 0.2, 0.2, fc="none", ec=plots.ORANGE, lw=0.9, ls="--", zorder=5))
        if k == 0:
            ax.text(x0 + 1.06, 0.36, r"$b=g$, $\rho=1$: the text JEPA (dashed)" + "\n" + r"matches $g$ up to one rotation",
                    ha="center", va="center", linespacing=1.2)  # fmt: skip
        else:
            arrow((x0 + 0.45 - 0.22, 1.25), (x0 + 0.45 + 0.22, 1.25), c=plots.RED, both=True, lw=0.8)
            ax.text(x0 + 0.45, 1.28, "$N(g)$", ha="center", va="bottom", color=plots.RED)
            ax.annotate(r"$b(x_1)=\mathbb{E}[g\mid x_1]$", (x0 + 1.65, 0.93), xytext=(x0 + 1.5, 0.6), ha="center", va="center",
                        arrowprops={"arrowstyle": "-", "color": "black", "lw": 0.5, "shrinkB": 3})  # fmt: skip
            ax.text(x0 + 1.06, 0.3, r"$\rho<1$: no text predicts the color;" + "\n" + r"misalignment $\geq 2k(1-\rho)$ for every $f$",
                    ha="center", va="center", linespacing=1.2)  # fmt: skip
    fig.savefig(out)


#: (label, robustness.json tab, pairs)
TEASER_BARS = [("EEG", "eeg", 10), ("simulations", "physics", 10), ("lung sounds", "lungsound", 10)]
TEASER_VLMS = ("qwen3.8-27b", "gemma-4-31b", "gemma-4-12b", "qwen3-omni-30b")
TEASER_BASELINES = ("base-nn", "base-knn", "base-probe", "base-best")


@plots.styled
def teaser_bars(out, src="runs/domains/robustness.json"):
    """Teaser bars: ours, the best fine-tuned VLM and the best training-free baseline, means over three draws."""
    import json

    res = json.loads(Path(src).read_text())["draws-tuned"]
    colors = [PURPLE, "0.3", "0.68"]
    fig, axes = plt.subplots(1, len(TEASER_BARS), figsize=(2.15, 1.1), gridspec_kw=dict(wspace=0.1))
    for ax, (label, tab, k) in zip(axes, TEASER_BARS):
        r = res[tab][str(k)]
        vlm = max((w for w in TEASER_VLMS if w in r), key=lambda w: r[w]["mean"])
        base = max((w for w in TEASER_BASELINES if w in r), key=lambda w: r[w]["mean"])
        vals = [r["ours-plus"]["mean"], r[vlm]["mean"], r[base]["mean"]]
        print(f"{tab} k={k}: ours-plus {vals[0]:.3f} ({len(r['ours-plus']['draws'])} draws), {vlm} {vals[1]:.3f} "
              f"({len(r[vlm]['draws'])}), {base} {vals[2]:.3f} ({len(r[base]['draws'])})")  # fmt: skip
        top = max(vals)
        ax.bar(range(3), vals, 0.8, color=colors)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.025 * top, f"{v:.3f}".lstrip("0"), ha="center", va="bottom", fontsize=5.4,
                    fontweight="bold" if i == 0 else "normal", color="0.1")  # fmt: skip
        ax.set_ylim(0, 1.16 * top), ax.set_xlim(-0.5, 2.5), ax.set_xticks([]), ax.set_yticks([])
        ax.set_xlabel(f"{label}\n{k} pairs", fontsize=6.6, labelpad=2)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(handles, ["ours", "best fine-tuned VLM", "best baseline"], ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, 1.0), fontsize=6.2, frameon=False, handlelength=0.9, handletextpad=0.3,
               columnspacing=0.7)  # fmt: skip
    fig.savefig(out, bbox_inches="tight", pad_inches=0.01, transparent=True)


#: (title, views in data/search.csv, prompt in data/views_gallery.json or None)
TEASER_SAMPLERS = [("bad views", "bad: spans of one caption", None), ("paraphrase", "LLM: paraphrase", "para"),
                   ("imagine", "LLM: imagine-detail", "imagine-detail")]  # fmt: skip


@plots.styled
def teaser_training(out="paper/figs/teaser", clusters=6, seed=0, row=0):
    """Teaser training row: t-SNE of the anchor and of three candidates' text JEPAs, and one caption with its views."""
    import json

    import torch
    from PIL import Image
    from sklearn.cluster import KMeans
    from sklearn.manifold import TSNE

    from prh import data as prh_data
    from prh import features
    from platonic.reward import DINOV2

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv("data/search.csv")
    d = d[(d.domain == "flickr") & ~d.collapsed & (d.recipe == "search")]
    img, pid, test = features.last_embeddings(DINOV2)
    an = torch.nn.functional.normalize(img[~test].float(), dim=1).numpy()
    lab = KMeans(clusters, n_init=10, random_state=seed).fit_predict(an)
    colors = [plt.get_cmap("Dark2")(i) for i in lab]

    a = img[~test].float()
    fold = torch.zeros(len(a), dtype=torch.bool)
    fold[torch.randperm(len(a), generator=torch.Generator().manual_seed(seed))[: len(a) // 2]] = True

    def hits(t):  # out-of-fold R@1 hits, as in platonic/reward.py
        from prh import metrics

        out = torch.zeros(len(a), dtype=torch.bool)
        for held in (fold, ~fold):
            va, vb = a[~held] - a[~held].mean(0), t[~held] - t[~held].mean(0)
            ta, tb = a[held] - a[~held].mean(0), t[held] - t[~held].mean(0)
            sim = torch.nn.functional.normalize(ta @ metrics.procrustes(va, vb), dim=1) @ torch.nn.functional.normalize(tb, dim=1).T
            out[held] = (sim >= sim.diag()[:, None]).sum(1) - 1 == 0
        return out.numpy()

    def panel(x, name, hit=None):
        y = TSNE(2, perplexity=30, init="pca", random_state=seed).fit_transform(x)
        fig, ax = plt.subplots(figsize=(1.35, 1.35))
        if hit is None:
            ax.scatter(y[:, 0], y[:, 1], c=colors, s=3.2, lw=0)
        else:
            ax.scatter(y[~hit, 0], y[~hit, 1], c="#d4d4d4", s=2.6, lw=0)
            ax.scatter(y[hit, 0], y[hit, 1], c=PURPLE, s=4.0, lw=0)
        ax.set_xticks([]), ax.set_yticks([]), ax.axis("off")
        fig.savefig(out / f"tsne_{name}.pdf", bbox_inches="tight", pad_inches=0.01)
        plt.close(fig)

    panel(an, "anchor")
    meta = {"samplers": []}
    for title, views_name, prompt in TEASER_SAMPLERS:
        r = d[d.views == views_name]
        txt, pt, _ = features.last_embeddings(Path(r.run.iloc[0]))
        assert torch.equal(pid, pt), "the two sides were embedded on different pairs"
        name = title.split()[0]
        panel(torch.nn.functional.normalize(txt[~test].float(), dim=1).numpy(), name, hits(txt[~test].float()))
        meta["samplers"].append({"title": title, "file": f"tsne_{name}.pdf", "reward": float(r["reward R@1"].mean()), "prompt": prompt})
    ex = json.loads(Path("data/views_gallery.json").read_text())["flickr"]["examples"][row]
    ann = pd.read_csv(prh_data.FLICKR / "flickr_annotations_30k.csv").query("split == 'train'").reset_index(drop=True)
    caps = [(c, i) for i, cs in enumerate(json.loads(x) for x in ann.raw) for c in cs]  # analysis.gallery's order
    fname = ann.filename[caps[ex["row"]][1]]
    photo = next(p for p in (prh_data.FLICKR / "flickr30k-images" / fname, prh_data.FLICKR / "Images" / fname, prh_data.FLICKR / fname) if p.exists())
    im = Image.open(photo).convert("RGB")
    im.thumbnail((480, 480))
    im.save(out / "photo.jpg", quality=92)
    meta["caption"] = ex["source"]
    for s in meta["samplers"]:
        s["view"] = ex["bad_views"]["global"][0] if s["prompt"] is None else ex["views_by_prompt"][s["prompt"]]
    (out / "training.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    out = Path(sys.argv[1] if sys.argv[1:] else "paper/figs")
    (out / "teaser").mkdir(parents=True, exist_ok=True)
    flickr(out / "flickr_column.pdf", plots.COLUMN, short=True)
    pairs(out / "pairs.pdf")
    models(out / "models.pdf")
    captioner_pairs(out / "captioner_pairs.pdf")
    vlm_curves(out / "vlm_curves.pdf")
    ceiling(out / "ceiling.pdf")
    teaser_bars(out / "teaser/bars.pdf")
    teaser_training(out / "teaser")
    teaser_assets(out / "teaser")
    teaser_captions(out / "teaser")
