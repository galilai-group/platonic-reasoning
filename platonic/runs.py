"""Run names: ``runs.csv`` gives each name's recipe, ``runs/registry.csv`` (local) its checkpoint once trained.

    python -m platonic.runs register <name> <job or run folder> [epoch]   # checkpoints/epoch=<epoch>-*.ckpt, else last.ckpt
    python -m platonic.runs ckpt <name>                                   # its checkpoint, e.g. $(python -m platonic.runs ckpt jepa-physics)
    python -m platonic.runs [name ...]                                    # recipes, and which names are registered
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECIPES, REGISTRY = ROOT / "runs.csv", ROOT / "runs/registry.csv"


def table():
    """``{name: checkpoint}`` of the local registry (last row wins)."""
    if not REGISTRY.exists():
        return {}
    with open(REGISTRY) as f:
        return {r["name"]: r["ckpt"] for r in csv.DictReader(f)}


def ckpt(name):
    """The absolute checkpoint path of a registered run."""
    t = table()
    if name not in t:
        raise KeyError(f"{name}: not registered; train it (runs.csv), then python -m platonic.runs register {name} <job>")
    return str(ROOT / t[name])


def run(name):
    """The run folder of a registered run."""
    return str(Path(ckpt(name)).parents[1])


def resolve(arg):
    """The checkpoint of a registered name, else ``arg`` itself."""
    arg, t = str(arg), table()
    return arg if Path(arg).exists() or arg not in t else str(ROOT / t[arg])


def text_jepas():
    """Registered text JEPAs of plain ``train.py`` recipes (``tag``, ``views``, ``seed``, ``recipe``, ``run``)."""
    import pandas as pd

    t, d = table(), pd.read_csv(RECIPES)
    d = d[d.recipe.str.startswith("python train.py") & d.name.isin(t)]
    return d.assign(run=[str((ROOT / t[n]).parents[1]) for n in d.name]).rename(columns={"name": "tag"})


def register(name, job, epoch=None):
    """Register ``name`` as the checkpoint of run ``job`` (a SLURM job id or a run folder)."""
    folder = Path(job) if Path(job).is_dir() else Path((ROOT / "runs/.slurm_index" / str(job)).read_text().strip())
    c = folder / "checkpoints" / "last.ckpt" if epoch is None else next((folder / "checkpoints").glob(f"epoch={epoch}-*.ckpt"))
    c, new = c.resolve(strict=True), not REGISTRY.exists()
    REGISTRY.parent.mkdir(exist_ok=True)
    with open(REGISTRY, "a", newline="") as f:
        w = csv.writer(f)
        w.writerows(([["name", "ckpt"]] if new else []) + [[name, c.relative_to(ROOT) if c.is_relative_to(ROOT) else c]])
    print(f"{name}: {c}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["register"]:
        register(*sys.argv[2:])
    elif sys.argv[1:2] == ["ckpt"]:
        print(ckpt(sys.argv[2]))
    else:
        t = table()
        with open(RECIPES) as f:
            for r in csv.DictReader(f):
                if not sys.argv[1:] or r["name"] in sys.argv[1:]:
                    print(f"{r['name']} [{'registered' if r['name'] in t else 'not registered'}]: {r['recipe']}")
