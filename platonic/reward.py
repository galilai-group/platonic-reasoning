"""Reward (validation halves) and test R@1 of text JEPAs against frozen DINOv2 on Flickr30k.

    python -m platonic.reward <name>=<run dir> [...]
    python -m platonic.reward coco <name>=<run dir> [...]     # COCO-5k test images with DINOv2-B instead
"""

import sys
from pathlib import Path

import torch

import platonic
from prh import features, metrics

DINOV2 = platonic.PRH_PROOF / "runs/ref/flickr_dinov2"


def score(run, splits=5):
    (img, pi, test), (txt, pt, _) = features.last_embeddings(DINOV2), features.last_embeddings(run)
    assert torch.equal(pi, pt), "the two sides were embedded on different pairs"
    val = ~test
    halves = []
    for s in range(splits):
        held = torch.zeros(int(val.sum()), dtype=torch.bool)
        held[torch.randperm(len(held), generator=torch.Generator().manual_seed(s))[: len(held) // 2]] = True
        halves.append(metrics.alignment(img[val], txt[val], held))
    final = metrics.alignment(img, txt, test)
    return {
        "reward R@1": sum(h["R@1"] for h in halves) / splits,
        "reward mknn": sum(h["mknn"] for h in halves) / splits,
        "test R@1": final["R@1"],
        "test R@5": final["R@5"],
        "test mknn": final["mknn"],
    }


def coco(run):
    """Mutual 10-NN on the COCO-5k test pairs, and R@1 through a rotation fitted on one half."""
    from prh import data

    img, pid, _ = features.last_embeddings(platonic.PRH_PROOF / "runs/ref/coco5k_dinov2")
    pairs = data.coco5k_pairs().set_index("pair_id").loc[pid.tolist()]  # the stored images are sorted by pair id
    txt = features.embed_texts(str(Path(run) / "checkpoints" / "last.ckpt"), [c[0] for c in pairs.captions])
    held = torch.zeros(len(img), dtype=torch.bool)
    held[torch.randperm(len(img), generator=torch.Generator().manual_seed(0))[: len(img) // 2]] = True
    img, txt = img.float(), txt.float()
    half = metrics.alignment(img, txt, held)
    return {"coco R@1": half["R@1"], "coco R@5": half["R@5"], "coco mknn": metrics.mutual_knn(img, txt)}


if __name__ == "__main__":
    fns = {"coco": coco}
    fn, specs = (fns[sys.argv[1]], sys.argv[2:]) if sys.argv[1] in fns else (score, sys.argv[1:])
    for spec in specs:
        name, _, run = spec.partition("=")
        print(name, {k: round(v, 4) for k, v in fn(run).items()}, flush=True)
