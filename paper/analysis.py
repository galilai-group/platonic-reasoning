"""Analyses of existing runs: example views, and the reward against the test score.

    python -m paper.analysis gallery      # data/views_gallery.json (tab:views_main, the teaser)
    python -m paper.analysis search       # data/search.csv, figs/reward_vs_test.pdf (fig:reward_vs_test)
"""

import itertools
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

import platonic  # noqa: F401  (puts prh on the path)
from prh import plots

PURPLE = "#9467bd"
WIKIGEN = Path("runs/wikigen")

#: domain -> (views folder, view prompt, title, source name)
DOMAINS = {
    "remote_sensing": ("remote_sensing-pvs-imaginex4", "pvs-imagine", "Satellite images: captions (RSICD, UCM, Sydney, NWPU)", "Caption"),
    "molecules": ("chebi-pvs-reportx4", "pvs-report", "Molecules: ChEBI-20 descriptions", "Description"),
}
#: Flickr30k prompts, the selected one first
FLICKR = {"imagine-detail": "Imagine, details", "imagine": "Imagine", "para": "Paraphrase", "literal": "Literal"}


def pick(n, ok, k=3, seed=0):
    """``k`` of ``range(n)`` drawn at random, skipping those ``ok`` rejects."""
    return list(itertools.islice((i for i in np.random.default_rng(seed).permutation(n).tolist() if ok(i)), k))


def bad_views(texts, seed=0):
    """The 8 bad views (2 global, 6 local) of each text, decoded."""
    from transformers import AutoTokenizer

    from prh.models import TOKENIZER
    from prh.views import view_transforms

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    tf, special = view_transforms("text", tok)[0], {tok.pad_token_id, tok.cls_token_id, tok.sep_token_id}
    torch.manual_seed(seed)
    ids = [torch.tensor(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    return [[tok.decode([i for i in v["text"].tolist() if i not in special]) for v in tf({"text": x})["views"]] for x in ids]


@lru_cache(maxsize=64)
def _shard(prompt, shard):
    from platonic.generate import gen_dir

    return torch.load(gen_dir(prompt) / f"{shard}.pt")


def _filled(prompt, folder):
    """A generic PVS prompt filled with its domain's modality."""
    f = Path("data/domains") / folder.split("-pvs-")[0] / "modality.txt"
    return prompt.replace("<MODALITY>", f.read_text().splitlines()[0]) if f.exists() else prompt


def gallery():
    import pyarrow.parquet as pq

    from platonic.generate import PROMPTS, gen_dir
    from prh import data

    out = {}
    lists = [json.loads(r) for r in pd.read_csv(data.FLICKR / "flickr_annotations_30k.csv").query("split == 'train'").raw]
    caps = [(c, i) for i, captions in enumerate(lists) for c in captions]  # generate.train_captions' order
    shards = {p: len(list(gen_dir(p).glob("*.pt"))) for p in FLICKR}
    rows = pick(len(caps), lambda i: True)
    bad = bad_views([caps[i][0] for i in rows])
    out["flickr"] = {
        "title": "Flickr30k training captions", "source_name": "Caption", "views_file": "runs/gen/<prompt>/<row % 8>.pt",
        "n_texts": len(caps), "views_per_text": 4, "prompt_name": "imagine-detail", "prompt": PROMPTS["imagine-detail"],
        "other_prompts": {p: PROMPTS[p] for p in FLICKR if p != "imagine-detail"},
        "examples": [{"row": i, "source": caps[i][0], "views": _shard("imagine-detail", i % shards["imagine-detail"])[i],
                      "views_by_prompt": {p: _shard(p, i % shards[p])[i] for p in FLICKR},
                      "co_captions": [c for c in lists[caps[i][1]] if c != caps[i][0]],
                      "bad_views": {"global": b[:2], "local": b[2:]}} for i, b in zip(rows, bad)],
    }  # fmt: skip
    for name, (folder, prompt, title, source) in DOMAINS.items():
        files = sorted((WIKIGEN / folder / "data/train_data").glob("train-*.parquet"))
        t = pq.read_table(files[0]).to_pydict()
        cols = [c for c in t if c.startswith("alt_gen")]
        rows = pick(len(t["org_caption"]), lambda i: bool(t["org_caption"][i]) and all(t[c][i] for c in cols))
        out[name] = {
            "title": title, "source_name": source, "views_file": str(files[0]),
            "n_texts": sum(pq.ParquetFile(f).metadata.num_rows for f in files), "views_per_text": len(cols),
            "prompt_name": prompt, "prompt": _filled(PROMPTS[prompt], folder),
            "examples": [{"row": i, "source": t["org_caption"][i], "views": [t[c][i] for c in cols]} for i in rows],
        }  # fmt: skip
    Path("data/views_gallery.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("written: data/views_gallery.json")


_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}", ">": r"\textgreater{}",
        "≥": r"$\geq$", "≤": r"$\leq$", "→": r"$\to$", "°": r"\textdegree{}", "µ": r"\textmu{}", "×": r"$\times$",
        "±": r"$\pm$", "…": r"\ldots{}", "\n": " "}  # fmt: skip


def tex(s, words=None):
    """``s`` escaped for LaTeX, cut at ``words`` words."""
    w = s.split()
    s = " ".join(w[:words]) if words else " ".join(w)
    s = "".join(_TEX.get(c, c if ord(c) < 0x250 or 0x2010 <= ord(c) <= 0x2027 else "") for c in s)
    return s.replace("[MASK]", r"\msk{}") + (r"~\ldots" if words and len(w) > words else "")


#: candidate families and their colour
FAMILIES = {"corruption (bad views)": plots.RED, "certified neighbours": plots.ORANGE, "prompt, by hand": PURPLE,
            "uses the pairs": plots.BLUE}  # fmt: skip
#: arms besides the oracle that use pairs
USES_PAIRS = {"certified neighbours (val pairs)", "certified neighbours round 2", "certified neighbours of the oracle JEPA"}
SELECTED = {"flickr": "LLM: imagine-detail", "wiki1m": "Wikipedia 1M: LLM imagines a photograph"}


def family(v):
    v = re.sub(r"^(clip|stable): ", "", v)
    if v.startswith(("bad", "control", "Wikipedia 1M: sentence")):
        return "corruption (bad views)"
    if v.startswith("oracle") or v in USES_PAIRS:
        return "uses the pairs"
    if v.startswith(("certified", "neighbours")):
        return "certified neighbours"
    return "prompt, by hand"


def recipe(h):
    """The run's recipe: ``search``, ``clip`` (gradient clipping) or ``stable`` (lower lr)."""
    clip = h.get("clip") or 0
    return "stable" if h["lr"] < 5e-4 else "clip" if clip > 0 else "search"


def search_table():
    from platonic.runs import text_jepas

    d = pd.read_csv("data/flickr.csv").merge(text_jepas()[["tag", "run"]], on="tag", how="left")
    d["domain"] = ["wiki1m" if v.startswith("Wikipedia 1M") else "flickr" for v in d.views]
    d["recipe"] = [recipe(yaml.safe_load(Path(r, "hparams.yaml").read_text())) for r in d.run]
    d["family"] = d.views.map(family)
    d["selected"] = d.views.isin(SELECTED.values())
    cols = ["domain", "views", "family", "selected", "recipe", "tag", "seed", "reward R@1", "reward mknn", "test R@1",
            "test R@5", "test mknn", "collapsed", "run"]  # fmt: skip
    return d[cols].sort_values(["domain", "views", "seed"]).reset_index(drop=True)


def _mean(d, by):
    return d[~d.collapsed].groupby(by, sort=False)[["reward R@1", "test R@1"]].mean()


@plots.styled
def scatter_fig(d, out, stats):
    fig, ax = plt.subplots(figsize=(plots.COLUMN, 2.7))
    ok = d[~d.collapsed]
    for (dom, rec, fam), g in ok.groupby(["domain", "recipe", "family"]):
        color = FAMILIES[fam]
        marker = "^" if dom == "wiki1m" else "s" if rec == "stable" else "o"
        face = color if rec == "search" or dom == "wiki1m" else "white"
        ax.plot(g["reward R@1"], g["test R@1"], marker, mfc=face, mec=color, ms=3.5, mew=0.8, ls="")
    sel = _mean(ok[ok.views == SELECTED["flickr"]], "views").iloc[0]
    ax.plot(sel["reward R@1"], sel["test R@1"], "*", color=PURPLE, mec=plots.INK, mew=0.5, ms=10, zorder=4)
    ax.annotate("imagine-detail", (sel["reward R@1"], sel["test R@1"]), xytext=(-4, 6), textcoords="offset points",
                ha="right", fontsize=7)  # fmt: skip
    ax.text(0.97, 0.04, "Spearman $\\rho$\n" + "\n".join(f"{k}: {v:.2f}" for k, v in stats.items()),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", lw=0.5))  # fmt: skip
    handles = [Line2D([], [], marker="o", ls="", color=c, ms=3.5, label=k) for k, c in FAMILIES.items()]
    handles += [Line2D([], [], marker="^", ls="", color=plots.MUTED, ms=3.5, label="Wikipedia 1M")]
    ax.legend(handles=handles, loc="upper left", fontsize=7, handletextpad=0.2)
    ax.set_xlabel(r"reward: R@1, validation halves $\uparrow$"), ax.set_ylabel(r"R@1, test pairs $\rightarrow$")
    fig.savefig(out)


def search(fresh=1):
    """Write data/search.csv and its figure; ``fresh=0`` only redraws the figure."""
    d = search_table() if fresh else pd.read_csv("data/search.csv")
    if fresh:
        d.to_csv("data/search.csv", index=False, float_format="%.4f")
    ok = d[~d.collapsed]
    fl = ok[ok.domain == "flickr"]
    m = _mean(fl, "views")
    rho = lambda x: spearmanr(x["reward R@1"], x["test R@1"]).statistic  # noqa: E731
    stats = {f"Flickr30k, {len(fl)} runs": rho(fl), f"Flickr30k, {len(m)} arms (seed means)": rho(m),
             f"+ Wikipedia 1M, {len(ok)} runs": rho(ok)}  # fmt: skip
    for k, v in stats.items():
        print(f"Spearman reward vs test R@1, {k}: {v:.3f}")
    print(f"search recipe only, {len(fl[fl.recipe == 'search'])} runs: {rho(fl[fl.recipe == 'search']):.3f}")
    print(f"collapsed runs left out: {int(d.collapsed.sum())} of {len(d)}")
    Path("figs").mkdir(exist_ok=True)
    scatter_fig(d, "figs/reward_vs_test.pdf", stats)
    print("written: data/search.csv, figs/reward_vs_test.pdf")


if __name__ == "__main__":
    {"gallery": gallery, "search": search}[sys.argv[1]](*map(int, sys.argv[2:]))
