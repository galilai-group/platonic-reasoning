"""Positive lists for the Flickr30k training captions, one file per candidate view generator.

    python -m platonic.discover oracle                      # the other captions of the same photo (good views)
    python -m platonic.discover gen <prompt> [coco]         # a caption and its rewrites by a text-only language model
    python -m platonic.discover knn <emb> <r> [<K> [<pairs>]]  # neighbours in the r directions of <emb> certified by alignment
    python -m platonic.discover knn <emb> 0 [<K>]           # neighbours in the whole embedding (no pair at all)
    python -m platonic.discover union <name> <name> ...     # every positive of several of the files above
    python -m platonic.discover solo <name>                 # control: every text of a file on its own (bad views of each)
    python -m platonic.discover plain <corpus>              # a corpus's texts on their own (e.g. wiki-1000000): bad views
    python -m platonic.discover select <name> <emb> <m> [<r>]   # the m positives of each list whose certified directions agree
                                                       # most with the caption's (scripts/embed.py lists <name> <emb>=<ckpt>)
"""

import sys
from pathlib import Path

import torch

import platonic  # noqa: F401  (puts prh on the path)
from platonic.generate import gen_dir, train_captions
from platonic.certify import certified_directions

OUT = Path("runs/lists")
EMB = Path("runs/emb")
DINOV2 = platonic.PRH_PROOF / "runs/ref/flickr_dinov2_all/embeddings/validation_epoch=0_batch=0_device=0.pt"


def oracle():
    texts = train_captions()
    return texts, [[i] + [j for j in range(i - i % 5, i - i % 5 + 5) if j != i] for i in range(len(texts))]


def gen(prompt, corpus="flickr"):
    texts = train_captions(corpus)
    rewrites = {}
    for f in sorted(gen_dir(prompt, corpus).glob("*.pt")):
        rewrites.update(torch.load(f))
    assert len(rewrites) == len(texts), f"{len(rewrites)} of {len(texts)} captions rewritten"
    n, m = len(texts), len(rewrites[0])  # rewrites per text: SAMPLES (captions) or 1 (Wikipedia)
    texts = texts + [t for i in range(n) for t in rewrites[i]]
    return texts, [[i] + list(range(n + m * i, n + m * (i + 1))) for i in range(n)]


def certification(emb, pairs="train1000"):
    """Training caption embeddings and the inputs of the certify maps, fitted on ``val`` or ``train<n>`` pairs."""
    e = torch.load(EMB / f"{emb}.pt", weights_only=False)
    x, split = e["embedding"].double(), e["split"]
    train = x[split == 0].reshape(-1, x.shape[-1])
    image = torch.load(DINOV2, weights_only=False)["embedding"].double()
    if pairs == "val":
        rows = torch.nonzero(split == 1).squeeze(1)
    else:
        rows = torch.nonzero(split == 0).squeeze(1)
        rows = rows[torch.randperm(len(rows), generator=torch.Generator().manual_seed(0))[: int(pairs[5:])]]
    return train, (train, x[rows, 0], image[split == 0], image[rows])


@torch.no_grad()
def knn(emb, r, K=4, pairs="train1000"):
    train, args = certification(emb, pairs)
    if int(r):
        z = certified_directions(*args, int(r))(train)
    else:
        z = train - train.mean(0)
    z = torch.nn.functional.normalize(z.float(), dim=1)
    lists = []
    for s in range(0, len(z), 4096):
        sim = z[s : s + 4096] @ z.T
        sim[torch.arange(len(sim)), torch.arange(s, s + len(sim))] = -2  # the caption itself comes first anyway
        lists += [[s + i] + nn for i, nn in enumerate(sim.topk(int(K), dim=1).indices.tolist())]
    return train_captions(), lists


def union(*names):
    """Merge the positives of several lists files of the same captions."""
    files = [torch.load(OUT / f"{n}.pt", weights_only=False) for n in names]
    n = len(files[0]["lists"])
    texts, lists = list(files[0]["texts"]), [list(x) for x in files[0]["lists"]]
    for f in files[1:]:
        shift = len(texts) - n
        texts += f["texts"][n:]
        for i, own in enumerate(f["lists"]):
            lists[i] += [j if j < n else j + shift for j in own[1:]]
    return texts, lists


def plain(corpus):
    """A corpus's texts, each its own item (bad views)."""
    texts = train_captions(corpus)
    return texts, [[i] for i in range(len(texts))]


def solo(name):
    """A lists file's texts, each its own item (bad views)."""
    texts = torch.load(OUT / f"{name}.pt", weights_only=False)["texts"]
    return texts, [[i] for i in range(len(texts))]


@torch.no_grad()
def select(name, emb, m, r=32):
    """Best-of-N: the ``m`` positives of each list nearest the caption in ``r`` certified directions.

    A negative ``m`` keeps the farthest instead."""
    f = torch.load(OUT / f"{name}.pt", weights_only=False)
    x = torch.load(EMB / f"{emb}-texts-{name}.pt", weights_only=False)["embedding"].double()
    train, args = certification(emb, "train1000")
    z = torch.nn.functional.normalize(certified_directions(*args, int(r))(x).float(), dim=1)
    lists = []
    for own in f["lists"]:
        cand = torch.tensor(own[1:])
        best = (z[cand] @ z[own[0]]).topk(abs(int(m)), largest=int(m) > 0).indices
        lists.append([own[0]] + cand[best].tolist())
    return f["texts"], lists


if __name__ == "__main__":
    torch.set_num_threads(8)
    kind, *args = sys.argv[1:]
    texts, lists = {"oracle": oracle, "gen": gen, "knn": knn, "union": union, "select": select, "solo": solo, "plain": plain}[
        kind
    ](*args)
    OUT.mkdir(parents=True, exist_ok=True)
    name = "-".join([kind, *args])
    torch.save({"texts": texts, "lists": lists}, OUT / f"{name}.pt")
    print(name, len(texts), "texts", len(lists), "lists of", len(lists[0]))
