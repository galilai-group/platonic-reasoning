"""The k pairs to label, chosen from the frozen anchor alone with TypiClust (Hacohen et al., 2022): k-means with k clusters
on the anchor features of the pair set (centred, unit norm), then in each cluster the member of highest inverse mean
distance to its 20 nearest neighbours. No caption is read. Draw d >= 100 of ``fit:<pairs>:<k>:<d>`` reads these
positions (k-means seed d - 100).

    python -m scripts.select_pairs <domain> <pairs domain> <k> [draw ...]   # data/domains/<pairs>/select-k<k>-d<d>.json
"""

import json
import sys

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from platonic.domain import DATA, RUNS, anchor_name


def typiclust(x, k, seed, nn=20):
    """Positions of the k picks, one per cluster, in cluster order."""
    x = x - x.mean(0)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    lab = KMeans(k, n_init=10, random_state=seed).fit_predict(x)
    pick = []
    for c in range(k):
        idx = np.flatnonzero(lab == c)
        m = min(nn, len(idx) - 1)
        dist = NearestNeighbors(n_neighbors=m + 1).fit(x[idx]).kneighbors(x[idx])[0][:, 1:] if m else None
        typ = 1 / (dist.mean(1) + 1e-8) if m else np.ones(1)
        pick.append(int(idx[typ.argmax()]))
    return pick


if __name__ == "__main__":
    dom, src, k, *draws = sys.argv[1:]
    feats = torch.load(RUNS / dom / f"fit-{src}-{anchor_name(dom).replace('/', '_')}.pt").double().numpy()
    for d in map(int, draws or (100, 101, 102)):
        pos = typiclust(feats, int(k), d - 100)
        (DATA / src / f"select-k{k}-d{d}.json").write_text(json.dumps(pos))
        print(src, k, d, pos, flush=True)
