"""Animal-sound anchor and species scorer: BirdAVES-biox-large, a HuBERT self-supervised on unlabeled audio.

A recording is a 16 kHz mono WAV; the readout is the time-averaged last layer (``<name>:<i>``: layer i). Scoring
(:func:`score`, fixed before any result): the species a caption names first."""

import functools
import json
import re
import unicodedata
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from prh import features

ROOT = Path(__file__).resolve().parents[2]
AVES = ROOT / "runs/domains_raw/bioacoustics/aves"
SHA256 = "63050b721c103a37cd2fba91c7b744b80075b819f02dbc867344138e2a92c5bf"
PRIMARY = "species_acc"  # the reported score
MODELS = {"earthspecies/birdaves-biox-large"}  # 24 layers x 1024
RATE = 16_000


@functools.cache
def _net(name):
    from torchaudio.models import wav2vec2_model

    stem = AVES / name.split("/")[-1]
    net = wav2vec2_model(**json.load(open(f"{stem}.torchaudio.model_config.json")), aux_num_out=None)
    net.load_state_dict(torch.load(f"{stem}.torchaudio.pt", map_location="cpu", weights_only=True))
    return net.eval().to(features.DEVICE)


def _wave(path):
    """A WAV file as a mono float32 waveform at :data:`RATE`."""
    from scipy.io import wavfile

    r, w = wavfile.read(path)
    w = torch.as_tensor(w, dtype=torch.float32) / (32768.0 if w.dtype.kind == "i" else 1.0)
    w = w.mean(1) if w.dim() == 2 else w
    if r != RATE:
        import torchaudio

        w = torchaudio.functional.resample(w, r, RATE)
    return w


def _frames(path):  # samples of a WAV at RATE, from its header
    with wave.open(str(path)) as f:
        return round(f.getnframes() * RATE / f.getframerate())


@torch.no_grad()
def layers(name, paths, which=None, batch=16, workers=16):
    """``[N, len(which), D]`` time-averaged outputs of layers ``which`` (1-based; default all)."""
    net = _net(name.split(":")[0])
    which = which or list(range(1, len(net.encoder.transformer.layers) + 1))
    paths = list(paths)
    with ThreadPoolExecutor(workers) as ex:
        n = np.array(list(ex.map(_frames, paths)))
        order = np.argsort(n, kind="stable")
        groups = [g for _, g in pd.Series(order).groupby(n[order], sort=False)]  # equal lengths: no padding
        chunks = [g.to_numpy()[i : i + batch] for g in groups for i in range(0, len(g), batch)]
        out = torch.empty(len(paths), len(which), net.encoder.transformer.layers[0].attention.embed_dim)
        for idx in chunks:
            x = torch.stack(list(ex.map(_wave, [paths[i] for i in idx]))).to(features.DEVICE)
            h, _ = net.extract_features(x, num_layers=max(which))
            out[torch.tensor(idx)] = torch.stack([h[i - 1].mean(1) for i in which], 1).float().cpu()
    return out


def embed(name, paths):
    """``[N, 1024]`` clip embeddings by ``name`` of :data:`MODELS` (last layer, or ``:<layer>``)."""
    base, _, layer = name.partition(":")
    assert base in MODELS, name
    return layers(base, paths, [int(layer) if layer else 24])[:, 0]


QUALIFIERS = {"common", "eurasian", "european", "northern", "eastern", "western", "southern", "american"}
PLAIN = {"swift", "flicker"}  # ordinary words


def norm(s):
    """Lower-case ASCII words, with grey -> gray and tree frog -> treefrog."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", re.sub(r"['`]", "", s))
    s = re.sub(r"\bgrey\b", "gray", s)
    return " ".join(re.sub(r"\btree frog\b", "treefrog", s).split())


TABLE = ROOT / "data/domains/bioacoustics/species.csv"  # the label space


@functools.cache
def species(table=TABLE):
    """A domain's species table, by common name."""
    return pd.read_csv(table).set_index("common", drop=False)


@functools.cache
def names(table=TABLE):
    """Accepted name (English, scientific, or English without an unambiguous leading qualifier) -> species."""
    sp = species(table)
    full = {norm(c): c for c in sp.common} | {norm(s): c for c, s in zip(sp.common, sp.scientific)}
    out = dict(full)
    for key, c in list(full.items()):
        first, _, rest = key.partition(" ")
        if first in QUALIFIERS and rest not in PLAIN and rest and not any(k != key and (k == rest or k.endswith(" " + rest)) for k in full):
            out[rest] = c
    return out


@functools.cache
def _pattern(table=TABLE):
    alts = sorted(names(table), key=len, reverse=True)  # longest name wins
    return re.compile(r"\b(?:" + "|".join(map(re.escape, alts)) + r")\b")


def parse(text, table=TABLE):
    """The species mentioned first in ``text`` (longest name at that position), or None."""
    m = _pattern(table).search(norm(text))
    return names(table)[m.group(0)] if m else None


def score(rows, table=TABLE):
    """Species accuracy, balanced accuracy and taxonomic accuracies of ``rows`` (``pred``, ``refs``)."""
    ref = [next(p for p in (parse(x, table) for x in r["refs"]) if p) for r in rows]
    pred = [parse(r["pred"], table) for r in rows]
    tax = species(table)
    hit = np.array([p == r for p, r in zip(pred, ref)])
    out = {"n": len(rows), "species_acc": hit.mean(), "species_bacc": pd.Series(hit).groupby(ref).mean().mean(),
           "named": np.mean([p is not None for p in pred]), "chance": 1 / len(tax)}  # fmt: skip
    for level in ("genus", "family", "order", "class"):
        out[f"{level}_acc"] = np.mean([p is not None and tax.at[p, level] == tax.at[r, level] for p, r in zip(pred, ref)])
    return {k: float(v) if k != "n" else v for k, v in out.items()}
