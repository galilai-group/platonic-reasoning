"""Reward and test scores of every finished text JEPA of ``runs.csv`` -> ``data/flickr.csv``; collapsed runs are flagged.

    python -m scripts.results
"""

from pathlib import Path

import pandas as pd
import yaml

import platonic  # noqa: F401  (puts prh on the path)
from prh import features
from platonic.reward import score
from platonic.runs import text_jepas


def finished(run):
    """The run validated after its last epoch (``last.ckpt`` is also written mid-training)."""
    if not Path(run, "hparams.yaml").exists() or not list(Path(run).rglob("validation_epoch=*")):
        return False
    return max(features.load_embeddings(run)) == yaml.safe_load(Path(run, "hparams.yaml").read_text())["epochs"] - 1


if __name__ == "__main__":
    runs = text_jepas()
    done = [finished(r) for r in runs.run]
    rows = [{**r, **score(r["run"])} for r, d in zip(runs.to_dict("records"), done) if d]
    Path("data").mkdir(exist_ok=True)
    d = pd.DataFrame(rows).drop(columns=["run", "recipe"])
    d["collapsed"] = d["reward mknn"] < 0.03
    d.to_csv("data/flickr.csv", index=False, float_format="%.4f")
    ok = d[~d.collapsed].groupby("views", sort=False)[["reward R@1", "test R@1"]].agg(["mean", "count"]).round(3)
    ok.columns = [" ".join(c) for c in ok.columns]
    print(ok.join(d.groupby("views", sort=False).collapsed.sum().rename("collapsed")).to_string())
