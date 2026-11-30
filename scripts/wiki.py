"""A text-only corpus: sentences of English Wikipedia (20231101) of 8 to 60 words, WIT-1024 captions removed.

    python -m scripts.wiki sentences <n> [<seed>]   # runs/wiki/sentences-<n>.parquet: n random sentences, WIT-free
    python -m scripts.wiki blocks [<n>]             # runs/wikigen/sentences/: sentences-<n> in blocks of 250,000 (n = 10000000)

With the same seed, the first n sentences of a larger draw are the smaller draw.
"""

import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

import platonic  # noqa: F401  (puts prh on the path)
from prh import data

SRC = Path("data/wikipedia/20231101.en")
OUT = Path("runs/wiki")
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")


def _norm(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).split()


def _pool(f, banned):
    """The sentences of 8 to 60 words of one file of articles that match no WIT-1024 caption."""
    pool = []
    for article in pq.read_table(f, columns=["text"])["text"].to_pylist():
        for para in article.split("\n"):
            for s in _SPLIT.split(para.strip()):
                w = _norm(s)
                if 8 <= len(s.split()) <= 60 and " ".join(w) not in banned and " ".join(w[:8]) not in banned:
                    pool.append(s.strip())
    return pool


def _banned():
    wit = [_norm(t[0]) for t in data.wit1024()["text"]]
    return {" ".join(w) for w in wit} | {" ".join(w[:8]) for w in wit if len(w) >= 8}


def sentences(n, seed=0, per_file=400_000):
    n, seed = int(n), int(seed)
    banned = _banned()
    g, out = torch.Generator().manual_seed(seed), []
    for f in sorted(SRC.glob("*.parquet")):
        pool = _pool(f, banned)
        pick = torch.randperm(len(pool), generator=g)[:per_file].tolist()
        out += [pool[i] for i in pick]
        print(f.name, len(pool), "sentences", flush=True)
    keep = torch.randperm(len(out), generator=g)[:n].tolist()
    OUT.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"text": [out[i] for i in keep]}), OUT / f"sentences-{n}.parquet")
    print(len(keep), "sentences kept", flush=True)


def blocks(n=10_000_000, rows=250_000):
    """``sentences-<n>`` in blocks of ``rows`` (column ``org_caption``), the training data of ``wikigen-sentences``."""
    from platonic.generate import _rows

    out = Path("runs/wikigen/sentences/data/train_data")
    out.mkdir(parents=True, exist_ok=True)
    for i in range(int(n) // rows):
        pq.write_table(pa.table({"org_caption": _rows(OUT / f"sentences-{n}.parquet", i * rows, rows)}), out / f"train-{i:05d}.parquet")
    print(int(n) // rows, "blocks", flush=True)


if __name__ == "__main__":
    {"sentences": sentences, "blocks": blocks}[sys.argv[1]](*sys.argv[2:])
