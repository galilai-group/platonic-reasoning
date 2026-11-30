"""PRH score of a language model: WIT-1024 mutual 10-NN with DINOv2-S/B/L/g, best layer pair.

    python -m scripts.lmeval align <hf dir or name> <name> [mean|last]   # runs/lmeval/<name>[-last]-wit.txt
"""

import sys
from pathlib import Path

import torch

OUT = Path("runs/lmeval")


def align(model, name, pool="mean"):
    """WIT-1024 mutual 10-NN with DINOv2 over every layer pair; ``pool``: ``mean`` or ``last`` token."""
    import argparse
    import os

    import platonic

    out, model = OUT.resolve(), str(Path(model).resolve()) if Path(model).exists() else model
    torch.backends.cuda.enable_cudnn_sdp(False)  # cuDNN SDPA plans fail to build on some GPUs
    os.chdir(platonic.PRH_PROOF)  # evaluate.py's caches are relative to prh-proof
    import evaluate
    from prh import features

    features.TEXT_MODELS[name] = model
    tag = name if pool == "mean" else f"{name}-{pool}"
    evaluate.wit_embed(argparse.Namespace(model=name, name=tag, bench="wit", pool=pool))
    pairs = [f"{m}:{tag}" for m in ("dinov2-s", "dinov2", "dinov2-l", "dinov2-g")]
    lines = evaluate.wit(argparse.Namespace(pairs=pairs, bench="wit", metric="mknn", drop=None, subsample=0, subset_size=0))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}-wit.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"align": align}[sys.argv[1]](*sys.argv[2:])
