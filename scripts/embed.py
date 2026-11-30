"""Embeddings of every Flickr30k caption, one file per text encoder.

    python -m scripts.embed runs/emb bad0=<ckpt> good0=<ckpt> bert qwen7b@14,21 ...
    python -m scripts.embed lists <lists name> <name>=<ckpt>   # every text of runs/lists/<lists name>.pt: runs/emb/<name>-texts.pt

``<model>@<layers>``: masked mean of those hidden layers. Files hold ``embedding [images, 5, d]``, ``pair_id`` and
``split`` (0 train, 1 val, 2 test).
"""

import sys
from pathlib import Path

import pandas as pd
import torch
from prh import data, features

SPLITS = ("train", "val", "test")
features.TEXT_MODELS.setdefault("qwen-it-7b", "Qwen/Qwen2.5-7B-Instruct")  # the rewriter


def main(out, *models):
    pairs = data.flickr_pairs(SPLITS)
    split = pd.read_csv(data.FLICKR / "flickr_annotations_30k.csv").set_index("img_id").split.map(SPLITS.index)
    texts = [c for cs in pairs.captions for c in cs[:5]]

    def save(name, x):
        meta = {"pair_id": torch.tensor(pairs.pair_id.values), "split": torch.tensor(split.loc[pairs.pair_id].values)}
        torch.save({"embedding": x.view(len(pairs), 5, -1), **meta}, Path(out) / f"{name}.pt")
        print(name, tuple(x.shape), flush=True)

    for spec in models:
        if "@" in spec:
            model, _, layers = spec.partition("@")
            layers, net, kept = [int(i) for i in layers.split(",")], features._text_net(model, True), []
            with torch.no_grad():
                for chunk in features._batches(texts, 256):
                    hs, mask, _ = net(chunk)
                    kept.append([features._mean(hs[i], mask).float().cpu() for i in layers])
            for i, x in zip(layers, zip(*kept)):
                save(f"{model}-L{i}", torch.cat(x))
            continue
        name, _, model = spec.partition("=") if "=" in spec else (spec, "", spec)
        save(name, features.embed_texts(model, texts, batch_size=512))


def lists(name, spec):
    """Embeddings ``[texts, d]`` of every text of a lists file."""
    texts = torch.load(Path("runs/lists") / f"{name}.pt", weights_only=False)["texts"]
    model_name, _, model = spec.partition("=")
    x = features.embed_texts(model, texts, batch_size=1024)
    torch.save({"embedding": x}, Path("runs/emb") / f"{model_name}-texts-{name}.pt")
    print(model_name, name, tuple(x.shape), flush=True)


if __name__ == "__main__":
    torch.backends.cuda.enable_cudnn_sdp(False)  # cuDNN SDPA plans fail to build on some GPUs
    (lists(*sys.argv[2:]) if sys.argv[1] == "lists" else main(*sys.argv[1:]))
