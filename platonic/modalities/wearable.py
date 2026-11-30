"""Wrist accelerometry in words: the ssl-wearables anchor, caption format and scorer of ``data/domains/wearable``.

An input is a 30-s Capture-24 window, a ``.npy`` ``[3, 900]`` of acceleration in g at 30 Hz. Scoring (:func:`score`,
fixed before any wearable result): the activity class a caption names first."""

import functools
import hashlib
import importlib.util
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "runs/domains_raw/wearable/ssl-wearables"
COMMIT = "150550ea5d41800229c95e36f88f5bf0d2e7cf04"
PRIMARY = "balanced"  # the reported score
#: name -> (window seconds, checkpoint, sha256 prefix)
MODELS = {"OxWearables/ssl-wearables/harnet30": (30, "mtl_30_best.mdl", "885a4e3a"),
          "OxWearables/ssl-wearables/harnet10": (10, "mtl_best.mdl", "c64f9135")}  # fmt: skip
RATE, SECONDS = 30, 30  # the windows of the domain: [3, 900]

#: activity classes (label:WillettsSpecific2018) and their words
CLASSES = ["sleep", "sitting", "standing", "walking", "vehicle", "bicycling", "sports", "household-chores", "manual-work",
           "mixed-activity"]  # fmt: skip
ALIASES = {
    "sleep": r"sleep\w*|asleep",
    "sitting": r"sitting|seated",
    "standing": r"standing",
    "walking": r"walking|walks?",
    "vehicle": r"vehicles?|driving|car|bus|train",
    "bicycling": r"bicycl\w*|cycling|biking",
    "sports": r"sports?|gym|running|jogging|exercis\w*",
    "household-chores": r"household chores?|chores?",
    "manual-work": r"manual work|manual labou?r",
    "mixed-activity": r"mixed activit(y|ies)",
}
_RE = {c: re.compile(rf"\b(?:{a})\b") for c, a in ALIASES.items()}


def _norm(text):
    return " ".join(str(text).lower().replace("-", " ").replace("_", " ").split())


def activity(text):
    """The class a text names first (ties: the longer match, then :data:`CLASSES` order), or None."""
    t, best = _norm(text), None
    for i, c in enumerate(CLASSES):
        if m := _RE[c].search(t):
            key = (m.start(), -len(m.group()), i)
            best = min(best, (key, c)) if best else (key, c)
    return best[1] if best else None


#: annotation shorthand, in words
SHORT = {"sitstand+activity": "sit/stand with activity", "sitstand+lowactivity": "sit/stand with low activity",
         "walking+activity": "walking with activity"}  # fmt: skip


def caption(annotation, label):
    """Caption of a Capture-24 annotation: its class, then the description without code and MET value."""
    parts = []
    for p in annotation.split(";"):
        p = " ".join(p.split())
        if not p or re.fullmatch(r"MET [\d.]+", p):
            continue
        p = re.sub(r"^\d{4,5}\s+", "", p).replace("(generic)", "")
        p = SHORT.get(p, p)
        if p in CLASSES:  # household-chores -> household chores
            p = p.replace("-", " ")
        parts.append(" ".join(p.split()))
    word = label.replace("-", " ")
    if not _norm(parts[0]).startswith(word):
        parts.insert(0, word)
    return "; ".join(parts)


def score(rows):
    """Accuracy and balanced accuracy (primary) of the class of ``pred`` against ``refs[0]``, macro-F1, named, exact."""
    ref = [activity(r["refs"][0]) for r in rows]
    pred = [activity(r["pred"]) for r in rows]
    by = defaultdict(list)
    for p, g in zip(pred, ref):
        by[g].append(p == g)
    classes = [g for g in by if g]
    f1 = []
    for c in classes:
        tp = sum(p == c and g == c for p, g in zip(pred, ref))
        fp = sum(p == c and g != c for p, g in zip(pred, ref))
        fn = sum(p != c and g == c for p, g in zip(pred, ref))
        f1.append(2 * tp / max(1, 2 * tp + fp + fn))
    return {
        "acc": round(sum(p == g for p, g in zip(pred, ref)) / len(rows), 4),
        "balanced": round(sum(sum(by[g]) / len(by[g]) for g in classes) / len(classes), 4),
        "macro_f1": round(sum(f1) / len(f1), 4),
        "named": round(sum(p is not None for p in pred) / len(rows), 4),
        "exact": round(sum(_norm(r["pred"]) == _norm(r["refs"][0]) for r in rows) / len(rows), 4),
    }


@functools.cache
def _net(name):
    """The feature extractor of the self-supervised checkpoint (sha256 checked)."""
    from prh import features

    seconds, ckpt, sha = MODELS[name]
    assert hashlib.sha256((REPO / "model_check_point" / ckpt).read_bytes()).hexdigest().startswith(sha), ckpt
    spec = importlib.util.spec_from_file_location("ssl_wearables_accnet", REPO / "sslearning/models/accNet.py")
    accnet = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(accnet)
    net = accnet.Resnet(output_size=2, is_eva=True, epoch_len=seconds, resnet_version=1).feature_extractor
    sd = torch.load(REPO / "model_check_point" / ckpt, map_location="cpu", weights_only=True)
    pre = "module.feature_extractor."
    net.load_state_dict({k[len(pre) :]: v for k, v in sd.items() if k.startswith(pre)}, strict=True)
    return net.eval().to(features.DEVICE), seconds


def _batch(paths):
    return torch.from_numpy(np.stack([np.load(p).astype(np.float32) for p in paths]))


@torch.no_grad()
def embed(name, paths, batch=1024, workers=None):
    """``[N, 1024]`` features of ``[3, 900]`` accelerometer windows by ``name`` of :data:`MODELS`."""
    from prh import features

    net, seconds = _net(name)
    workers = min(8, len(os.sched_getaffinity(0))) if workers is None else workers
    loader = torch.utils.data.DataLoader(list(paths), batch, num_workers=workers, collate_fn=_batch)
    out = []
    for x in loader:
        assert x.shape[1:] == (3, RATE * SECONDS), f"{tuple(x.shape)}: windows are [3, {RATE * SECONDS}]"
        n, parts = len(x), SECONDS // seconds  # harnet10: the three 10-s thirds of the window
        x = x.view(n, 3, parts, RATE * seconds).transpose(1, 2).reshape(n * parts, 3, RATE * seconds)
        out.append(net(x.to(features.DEVICE)).view(n, parts, -1).mean(1).float().cpu())
    return torch.cat(out)
