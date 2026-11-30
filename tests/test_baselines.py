"""scripts/baselines.py: its templates say exactly what the domain's parser reads, and its kNN vote."""
import itertools

import torch

from platonic.modalities import lungsound as ls
from scripts import baselines as bl


def test_lung_template_reads_back():
    """Every predicted finding set reads back as the parser closes it."""
    names = ls.FINDINGS
    for r in range(len(names) + 1):
        for s in itertools.combinations(names, r):
            s = set(s)
            want = set(s)
            if want & set(ls.CAS):
                want.add("continuous adventitious sounds")
            if want & {"fine crackles", "coarse crackles"}:
                want.add("discontinuous adventitious sounds")
            if want - {"normal breath sounds"}:
                want.discard("normal breath sounds")
            else:
                want = {"normal breath sounds"}
            assert ls.findings(bl.lung_text(s)) == want, (s, bl.lung_text(s))


def test_knn_vote_and_nearest_of_winner():
    S = torch.tensor([[0.9, 0.1, 0.8, 0.7], [0.1, 0.2, 0.3, 0.95]])
    lab = ["a", "b", "b", "b"]
    assert bl.knn(S, lab, 1) == [0, 3]
    assert bl.knn(S, lab, 3) == [2, 3]  # row 0: b wins 2-1 among the 3 nearest, its nearest is pair 2
