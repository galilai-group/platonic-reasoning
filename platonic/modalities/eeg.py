"""EEG anchors (REVE, CBraMod, LaBraM; self-supervised on EEG only) and the sleep-stage caption scorer.

A segment is a ``.npy`` ``[8, 6000]``, one 30-s epoch at 200 Hz in uV; the anchors read its 6 EEG rows, band-passed
0.3-35 Hz, through braindecode's ports (``runs/eeg_venv``). Scoring (:func:`score`) was fixed before any EEG result."""

import functools
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from prh import features

ROOT = Path(__file__).resolve().parents[2]
VENV = ROOT / "runs/eeg_venv"
EEG = ["F3", "F4", "C3", "C4", "O1", "O2"]  # rows 0-5, contralateral mastoid
REVISIONS = {"brain-bzh/reve-base": "33841986f6cc1438d9dcdbca5a2137d60f6007d9",
             "braindecode/cbramod-pretrained": "20102c9bf86fe1112e9d0542b33315bd0c5bbc94",
             "braindecode/labram-pretrained": "c644177b77f70f46705897482d5e47f91bdcdc3a"}  # fmt: skip
PRIMARY = "stage_bal"  # the reported score
MODELS = set(REVISIONS) | {"brain-bzh/reve-base/mean"}  # REVE's mean token


@functools.cache
def _net(name):
    site = str(next(VENV.glob("lib/python*/site-packages"), ""))  # the isolated venv, if any
    if site and site not in sys.path:
        sys.path.append(site)
    from braindecode.models import REVE, CBraMod, Labram

    torch.backends.cuda.enable_cudnn_sdp(False)  # cuDNN SDPA plans fail to build on some GPUs
    kw = dict(revision=REVISIONS[name])
    if name == "brain-bzh/reve-base":
        net = REVE.from_pretrained(name, n_outputs=1, n_chans=6, n_times=6000, sfreq=200, chs_info=[{"ch_name": c} for c in EEG],
                                   attention_pooling=True, **kw)  # fmt: skip
        net.pos = net.get_positions(EEG)
    elif name == "braindecode/cbramod-pretrained":
        import ctypes  # its rfft needs nvrtc builtins, off the path

        for f in Path(torch.__file__).parents[1].glob(f"nvidia/*/lib/libnvrtc-builtins.so.{torch.version.cuda.split('.')[0]}*"):
            ctypes.CDLL(str(f), mode=ctypes.RTLD_GLOBAL)
        net = CBraMod.from_pretrained(name, return_encoder_output=True, **kw)
    else:
        net = Labram.from_pretrained(name, **kw)
    return net.eval().to(features.DEVICE)


def _segment(path):
    import mne

    x = np.load(path)[:6].astype(np.float64)
    return (mne.filter.filter_data(x, 200.0, 0.3, 35.0, fir_design="firwin", verbose=False) / 100).astype(np.float32)


def _batch(paths):  # in loader workers
    return torch.from_numpy(np.stack([_segment(p) for p in paths]))


@torch.no_grad()
def _forward(net, name, x):
    if name.startswith("brain-bzh/reve-base"):
        h = net(x, pos=net.pos[None].expand(len(x), -1, -1).to(x.device), return_features=True)["features"]  # [B, 6, 33, 512]
        return h.flatten(1, 2).mean(1) if name.endswith("/mean") else net._attention_pooling(h)
    if name.startswith("braindecode/cbramod"):
        return net.encoder(net.patch_embedding(net.rearrange(x), None)).mean((1, 2))  # [B, 6, 30, 200] -> [B, 200]
    return torch.stack([net(h, ch_names=EEG) for h in x.split(3000, dim=2)]).mean(0)  # two 15-s halves


@torch.no_grad()
def embed(name, paths, batch=128, workers=None):
    """``[N, D]`` features of 30-s EEG epochs (``.npy`` segments) by ``name`` of :data:`MODELS`."""
    net = _net(name.removesuffix("/mean"))
    workers = min(8, len(os.sched_getaffinity(0))) if workers is None else workers
    loader = torch.utils.data.DataLoader(list(paths), batch, num_workers=workers, collate_fn=_batch)
    return torch.cat([_forward(net, name, x.to(features.DEVICE)).float().cpu() for x in loader])


#: stage phrases; the earliest match wins
STAGE_PATTERNS = {
    "R": r"(?<!non-)(?<!non )(?<!n)\brem\b|rapid[- ]eye[- ]movement sleep|\bstage r\b",
    "N3": r"\bn3\b|\bn4\b|\bstage (?:3|4|iii|iv)\b|slow[- ]wave sleep|deep sleep",
    "N2": r"\bn2\b|\bstage (?:2|ii)\b",
    "N1": r"\bn1\b|\bstage (?:1|i)\b",
    "W": r"\bwake\b|\bawake\b|\bwakefulness\b|\bstage w\b",
}


def stage(text):
    """The sleep stage (W, N1, N2, N3, R) a text names first, or None."""
    t, hits = str(text).lower(), []
    for s, p in STAGE_PATTERNS.items():
        m = re.search(p, t)
        if m:
            hits.append((m.start(), s))
    return min(hits)[1] if hits else None


def statements(text):
    return {x.strip().lower() for x in re.split(r"[.;]\s*", str(text)) if x.strip()}


def score(rows, min_count=20):
    """Stage balanced accuracy (primary), accuracy, share naming a stage, and statement micro/macro-F1."""
    ref, pred = [stage(r["refs"][0]) for r in rows], [stage(r["pred"]) for r in rows]
    by = defaultdict(list)
    for p, g in zip(pred, ref):
        by[g].append(p == g)
    P, G = [statements(r["pred"]) for r in rows], [statements(r["refs"][0]) for r in rows]
    tp, fp, fn = (sum(len(f(p, g)) for p, g in zip(P, G)) for f in (set.__and__, set.__sub__, lambda p, g: g - p))
    common = [k for k, c in Counter(x for g in G for x in g).items() if c >= min_count]
    f1 = [2 * sum(k in p and k in g for p, g in zip(P, G)) / (sum(k in p for p in P) + sum(k in g for g in G)) for k in common]
    return {"stage_bal": round(sum(sum(v) / len(v) for v in by.values()) / len(by), 4),
            "stage_acc": round(sum(p == g for p, g in zip(pred, ref)) / len(rows), 4),
            "named": round(sum(p is not None for p in pred) / len(rows), 4),
            "macro_f1": round(sum(f1) / len(f1), 4), "micro_f1": round(2 * tp / (2 * tp + fp + fn), 4),
            "statements": len(common), "exact": round(sum(p == g for p, g in zip(P, G)) / len(rows), 4)}  # fmt: skip
