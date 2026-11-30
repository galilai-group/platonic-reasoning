"""Scores that n-gram metrics miss: the simulation a caption names, and cross-modal retrieval."""

from pathlib import Path

import pandas as pd


def physics_scores(rows, split="test"):
    """System and parameter accuracies of simulation descriptions, and ``score``, their mean."""
    from platonic.modalities import physics

    ref = pd.read_parquet(Path(__file__).resolve().parents[1] / "data/domains/physics" / f"{split}.parquet")
    ref = dict(zip(ref.id, ref.params))
    r = physics.physics_scores([(x["pred"], ref[Path(x["path"]).stem]) for x in rows])
    return r | {"score": (r["system"] + r["params"]) / 2}


def retrieval_scores(sim, captions, ks=(1, 5, 10)):
    """Retrieval ``i2t@k``, ``t2i@k`` and ``mean@1`` from item-caption similarities, texts de-duplicated."""
    import torch

    sim = torch.as_tensor(sim, dtype=torch.float32)
    norm = [" ".join(str(c).lower().split()) for c in captions]
    uniq = sorted(set(norm))
    col = {t: j for j, t in enumerate(uniq)}
    owner = torch.tensor([col[t] for t in norm])
    # [items, unique texts]: a text's best column
    s = torch.full((sim.shape[0], len(uniq)), -torch.inf).scatter_reduce(1, owner.expand(sim.shape[0], -1), sim, "amax")
    out = {"n_items": sim.shape[0], "n_texts": len(uniq)}
    true = s.gather(1, owner[:, None])
    above, ties = (s > true).sum(1), (s == true).sum(1)  # texts ranked above the true one; texts tied with it (>= 1)
    order = s.argsort(0, descending=True)  # items ranked for each text
    for k in ks:  # item->text: expected hit under random tie-breaking
        out[f"i2t@{k}"] = float(((k - above) / ties).clamp(0, 1).mean())
        top = order[:k]  # [k, texts]
        out[f"t2i@{k}"] = float((owner[top] == torch.arange(len(uniq))[None]).any(0).float().mean())
    out["mean@1"] = (out["i2t@1"] + out["t2i@1"]) / 2
    return out


