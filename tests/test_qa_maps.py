"""platonic/maps.py and platonic/qa.py on synthetic data."""

import json

import numpy as np
import pytest
import torch

from platonic import maps, qa


def test_ridge_is_the_closed_form_of_linear_kernel_ridge_regression():
    g = torch.Generator().manual_seed(0)
    Zk, Zq, E = (torch.randn(n, d, generator=g, dtype=torch.double) for n, d in ((12, 30), (5, 30), (12, 7)))
    gamma, D = 0.3, Zk.shape[1]
    K = Zk @ Zk.T / D
    lam = gamma * torch.trace(K) / len(K)
    primal = Zq @ torch.linalg.solve(Zk.T @ Zk / D + lam * torch.eye(D, dtype=torch.double), Zk.T @ E / D)  # push-through
    assert torch.allclose(maps.ridge(Zk, Zq, E, gamma), primal, atol=1e-10)
    assert torch.allclose(maps.ridge(Zk, Zk, E, 1e-9), E, atol=1e-5)  # fewer pairs than dimensions: it interpolates


def test_nearest_texts_are_distinct_ranked_and_per_row():
    texts = ["a", "b", "a", "c", "d"]  # "a" twice: the first row's direction counts
    dirs = torch.tensor([[1.0, 0], [0.8, 0.6], [-1, 0], [0, 1], [-0.6, 0.8]], dtype=torch.double)
    z = torch.tensor([[1.0, 0], [0, 1]], dtype=torch.double)
    out = maps.nearest(z, dirs, texts, keys=[7, 9], rows=[9, 7, 9], n=3)
    assert [[t for t, _ in h] for h in out] == [["c", "d", "b"], ["a", "b", "c"], ["c", "d", "b"]]
    assert all(s[0][1] >= s[1][1] >= s[2][1] for s in out)
    assert maps.topk_context(out[1]).endswith("1. a\n2. b\n3. c")


@pytest.mark.parametrize("meth,base,draw", [("q3-rotation-k10-d1", "q3-rotation-k10", 1), ("q3-rotation-k10-d12", "q3-rotation-k10", 12),
                                            ("llm-topk@gptoss-k10", "llm-topk@gptoss-k10", 0), ("llm-topk@gptoss-k10d12", "llm-topk@gptoss-k10", 12),
                                            ("llm-topkgte@gptoss-k10d2", "llm-topkgte@gptoss-k10", 2), ("vlm-qwen3.8-27b-zs", None, None)])
def test_draw_base(meth, base, draw):
    assert qa.draw_base(meth) == (base, draw)


def test_judged_tables_draws_vlms_and_the_bootstrap(tmp_path):
    n_in, per = 40, 5  # 40 inputs x 5 questions; the first 10 inputs are validation
    rng = np.random.default_rng(0)
    test = np.repeat(np.arange(n_in) >= 10, per)
    inputs = np.repeat(np.arange(n_in), per)
    for meth, lo in [("q3-rotation-k10-d0", 3), ("q3-rotation-k10-d1", 4), ("q3-rotation-k10-d2", 5), ("llm-topkgte@gptoss-k10", 6),
                     ("llm-topkgte@gptoss-k10d1", 6), ("llm-topkgte@gptoss-k10d2", 6), ("vlm-gemma-zs", 1)]:
        for j in qa.JUDGES:
            grades = [str(x) for x in rng.integers(lo, lo + 4, len(test))]
            if j == "gptoss":
                grades[-1] = "no grade"  # unparsed: left out of the mean and of the interval
            (tmp_path / f"{meth}@{j}.json").write_text(json.dumps(grades))
    means, judges = qa.judged(tmp_path, test)
    assert {"q3-rotation-k10-draws", "llm-topkgte@gptoss-k10-draws"} <= set(means)
    assert np.allclose(means["q3-rotation-k10-draws"], np.nanmean([means[f"q3-rotation-k10-d{d}"] for d in range(3)], 0), equal_nan=True)
    assert np.isnan(means["vlm-gemma-zs"][~test]).all()  # VLMs answer the test questions only
    row = qa.summary(means["q3-rotation-k10-d0"], judges["q3-rotation-k10-d0"], test, inputs[test], {"test_x": 1.0})
    assert list(row) == ["val", "test", "test_gptoss", "test_qwen38", "test_x", "judge_corr", "test_lo", "test_hi"]
    assert row["test_lo"] < row["test"] < row["test_hi"]
    assert row["test"] == pytest.approx(np.nanmean(means["q3-rotation-k10-d0"][test]) * 10)
    assert np.isnan(qa.summary(means["vlm-gemma-zs"], judges["vlm-gemma-zs"], test, inputs[test])["val"])
    assert qa.score("Score: 12") == 10 and np.isnan(qa.score("none"))


def test_topkgte_reads_the_hypotheses_through_gte_base():
    from scripts import openqa

    assert openqa.TOPK_MODELS["topkgte"] == "gte-base"
    assert openqa.parse("Q1: a?\nA1: b\nQ2: c?\nA2: d\nQ3: e?\nA3: f\nQ4: g?\nA4: h\nQ5: i?\nA5: j") == [("a?", "b"), ("c?", "d"), ("e?", "f"), ("g?", "h"), ("i?", "j")]
