"""How many pairs the reward needs: how often each round-1 view generator wins on n random validation pairs.

Writes ``data/pairs.csv``.

    python -m scripts.pairs
"""

from pathlib import Path

import pandas as pd
import torch

import platonic
from prh import features, metrics
from platonic.runs import text_jepas

#: round-1 candidates (the oracle is not text-only)
CANDIDATES = ["bad-s0", "nopair-s0", "cert32-s0", "para-s0", "literal-s0", "other-s0", "imagine-s0"]


def main(sizes=(50, 100, 200, 300, 500, 1014), draws=200):
    img, _, test = features.last_embeddings(platonic.PRH_PROOF / "runs/ref/flickr_dinov2")
    runs = text_jepas().set_index("tag")
    names = runs.views[CANDIDATES].tolist()
    text = [features.last_embeddings(runs.run[t])[0][~test].float() for t in CANDIDATES]
    img, g, rows = img[~test].float(), torch.Generator().manual_seed(0), []
    for n in sizes:
        wins = torch.zeros(len(CANDIDATES))
        for _ in range(draws):
            pick = torch.randperm(len(img), generator=g)[:n]
            held = torch.zeros(n, dtype=torch.bool)
            held[torch.randperm(n, generator=g)[: n // 2]] = True
            r = [metrics.alignment(img[pick], t[pick], held)["R@1"] for t in text]
            wins[int(torch.tensor(r).argmax())] += 1
        rows += [{"pairs": n, "views": v, "picked": w.item() / draws} for v, w in zip(names, wins)]
        print(n, {v: round(w.item() / draws, 2) for v, w in zip(names, wins) if w}, flush=True)
    Path("data").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv("data/pairs.csv", index=False)


if __name__ == "__main__":
    main()
