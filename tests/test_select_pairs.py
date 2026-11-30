"""scripts/select_pairs.py and the selected draws (d >= 100) of platonic/domain.py and platonic/qa.py, on synthetic data."""

import json

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

from platonic import domain, qa
from scripts.select_pairs import typiclust


def test_typiclust_picks_the_most_typical_member_of_each_cluster():
    rng = np.random.default_rng(0)
    x = np.concatenate([3 * np.eye(8)[c] + rng.normal(0, 0.3, (40, 8)) for c in range(5)])  # five blobs of 40
    pick = typiclust(x, 5, seed=0, nn=10)
    assert pick == typiclust(x, 5, seed=0, nn=10)
    assert sorted(i // 40 for i in pick) == list(range(5))
    z = x - x.mean(0)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    lab = KMeans(5, n_init=10, random_state=0).fit_predict(z)
    assert [lab[i] for i in pick] == list(range(5))  # one member of each cluster, in cluster order
    for c, i in enumerate(pick):  # slow reference: inverse mean distance to the 10 nearest other members
        idx = np.flatnonzero(lab == c)
        dist = np.sort(np.linalg.norm(z[idx, None] - z[None, idx], axis=-1), 1)[:, 1:11]
        assert i == idx[(1 / dist.mean(1)).argmax()]


def test_selected_draws_read_the_selection_and_group_apart(tmp_path, monkeypatch):
    monkeypatch.setattr(domain, "DATA", tmp_path)
    (tmp_path / "toy-train").mkdir()
    rows = pd.DataFrame({"path": [f"p{i}" for i in range(20)], "captions": [[f"c{i}"] for i in range(20)]})
    rows.to_parquet(tmp_path / "toy-train/val.parquet")
    (tmp_path / "toy-train/select-k3-d101.json").write_text(json.dumps([7, 2, 15]))
    allfit, pick = domain.fit_rows("fit:toy-train:3:101")
    assert allfit.path.tolist() == rows.sample(frac=1, random_state=0).path.tolist()
    assert pick.tolist() == [7, 2, 15]
    assert domain.fit_rows("fit:toy-train:3")[1].tolist() == [0, 1, 2]
    perm = torch.randperm(20, generator=torch.Generator().manual_seed(1))[:3]
    assert domain.fit_rows("fit:toy-train:3:1")[1].tolist() == perm.tolist()
    for meth, base, draw in [("q3-rotation-k10-d2", "q3-rotation-k10", 2), ("q3-rotation-k10-d101", "q3-rotation-k10-sel", 1),
                             ("llm-topk@gptoss-k10d100", "llm-topk@gptoss-k10-sel", 0),
                             ("vlm-gemma-4-31b-v2lr1e-4-m102-k10-e14-ft", "vlm-gemma-4-31b-v2lr1e-4-k10-ft-matched-sel", 2)]:  # fmt: skip
        assert qa.draw_base(meth) == (base, draw)
