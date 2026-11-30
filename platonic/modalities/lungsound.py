"""Lung-sound anchors (OPERA-CT, -CE, -GT, self-supervised on respiratory audio) and the report scorer.

A recording is a 16 kHz SPRSound ``.wav``; the networks and preprocessing are the authors' code (evelyn0414/OPERA,
extra packages in ``runs/lungsound_venv``). Reports and metric were fixed before any lungsound result."""

import functools
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
VENV, SRC, CKPT = ROOT / "runs/lungsound_venv", ROOT / "runs/domains_raw/lungsound/opera/src", ROOT / "runs/domains_raw/lungsound/opera/ckpt"
COMMIT, REVISION = "3622310e667afb8aa40169050b4dd45de75946a2", "d8de4322870b596f0a6ff6ea907b9a6996cd243a"
PRIMARY = "macro_f1"  # the reported score
MODELS = {"evelyn0414/OPERA/operaCT": 768, "evelyn0414/OPERA/operaCE": 1280, "evelyn0414/OPERA/operaGT": 384}

#: findings a report can state; members imply their class
FINDINGS = ("normal breath sounds", "continuous adventitious sounds", "discontinuous adventitious sounds", "wheezes",
            "rhonchi", "stridor", "fine crackles", "coarse crackles")  # fmt: skip
CAS, DAS = ("wheezes", "rhonchi", "stridor"), ("fine crackles", "coarse crackles", "crackles")
EVENTS = {"Normal", "Wheeze", "Rhonchi", "Stridor", "Fine Crackle", "Coarse Crackle", "Wheeze+Crackle"}


def report(events):
    """The report of a recording from its SPRSound event types ("Normal breath sounds." if none is adventitious)."""
    t = set(events)
    assert t <= EVENTS, t - EVENTS
    on = {"wheezes": bool(t & {"Wheeze", "Wheeze+Crackle"}), "rhonchi": "Rhonchi" in t, "stridor": "Stridor" in t,
          "fine crackles": "Fine Crackle" in t, "coarse crackles": "Coarse Crackle" in t}  # fmt: skip
    on["crackles"] = "Wheeze+Crackle" in t and not (on["fine crackles"] or on["coarse crackles"])
    cas, das = [k for k in CAS if on[k]], [k for k in DAS if on[k]]
    out = [f"Continuous adventitious sounds: {', '.join(cas)}."] * bool(cas) + [f"Discontinuous adventitious sounds: {', '.join(das)}."] * bool(das)
    return " ".join(out) or "Normal breath sounds."


_NEG_BEFORE = re.compile(r"\b(no|not|without|absent|absence of|negative for|free of|nor|none)\b")
_NEG_AFTER = re.compile(r"\b(not (heard|present|detected|audible|appreciated|noted|identified)|absent)\b")
_TERMS = [  # (finding, pattern)
    ("fine crackles", r"fine (crackl|crepitat|rale)"), ("coarse crackles", r"coarse (crackl|crepitat|rale)"),
    ("crackles", r"crackl|crepitat|\brales?\b"), ("wheezes", r"wheez"), ("rhonchi", r"rhonch"), ("stridor", r"strid"),
    ("continuous adventitious sounds", r"(?<!dis)continuous (and discontinuous )?adventitious"),
    ("discontinuous adventitious sounds", r"discontinuous adventitious"),
]  # fmt: skip
_NORMAL = re.compile(r"normal (breath|lung|respiratory|vesicular)|vesicular breath|clear (lung|breath|to auscultation)"
                     r"|lungs? (are |is )?clear|no adventitious")  # fmt: skip


def findings(text):
    """The :data:`FINDINGS` a free-text report states (negation aware; members imply their class)."""
    out, normal = set(), False
    for clause in re.split(r"[.;:\n]|\bbut\b|\bhowever\b", str(text).lower().replace("-", " ")):
        clause = clause.replace(",", " ,")
        normal |= bool(_NORMAL.search(clause))
        for name, pat in _TERMS:
            for m in re.finditer(pat, clause):
                if not (_NEG_BEFORE.search(clause[: m.start()]) or _NEG_AFTER.search(clause[m.end() :])):
                    out.add(name)
    if out & set(CAS):
        out.add("continuous adventitious sounds")
    if out & set(DAS):
        out.add("discontinuous adventitious sounds")
    out.discard("crackles")
    if normal and not out:
        out.add("normal breath sounds")
    return out


def record(f):
    """SPRSound's record-level class of a finding set (None when the set states nothing)."""
    cas, das = "continuous adventitious sounds" in f, "discontinuous adventitious sounds" in f
    return "CAS & DAS" if cas and das else "CAS" if cas else "DAS" if das else "Normal" if "normal breath sounds" in f else None


def score(rows, min_count=20):
    """Finding-level macro-F1 (findings with ``min_count`` references), micro-F1, record accuracy and more."""
    P, G = [findings(r["pred"]) for r in rows], [findings(r["refs"][0]) for r in rows]
    f1, tp, fp, fn = {}, 0, 0, 0
    for k in FINDINGS:
        a = sum(k in p and k in g for p, g in zip(P, G))
        b = sum(k in p and k not in g for p, g in zip(P, G))
        c = sum(k in g and k not in p for p, g in zip(P, G))
        tp, fp, fn = tp + a, fp + b, fn + c
        if a + c >= min_count:
            f1[k] = 2 * a / (2 * a + b + c)
    n = len(rows)
    return {"macro_f1": round(sum(f1.values()) / len(f1), 4), "micro_f1": round(2 * tp / max(1, 2 * tp + fp + fn), 4),
            "n_findings": len(f1), "record_acc": round(sum(record(p) == record(g) for p, g in zip(P, G)) / n, 4),
            "exact": round(sum(p == g for p, g in zip(P, G)) / n, 4), "named": round(sum(bool(p) for p in P) / n, 4),
            "f1": {k: round(v, 4) for k, v in f1.items()}}  # fmt: skip


@functools.cache
def _net(name):
    """OPERA network ``name`` with every encoder weight of its checkpoint."""
    _paths()
    from src.benchmark.model_util import initialize_pretrained_model

    from prh import features

    which = name.rsplit("/", 1)[1]
    ck = torch.load(CKPT / f"encoder-{which}.ckpt", map_location="cpu", weights_only=True)  # Lightning checkpoint
    if which == "operaGT":  # the Swin decoder fails under timm 1.x
        from src.model.models_mae import mae_vit_small

        net = mae_vit_small(norm_pix_loss=False, in_chans=1, audio_exp=True, img_size=(256, 64), alpha=0.0, mode=0,
                            use_custom_patch=False, split_pos=False, pos_trainable=False, use_nce=False, decoder_mode=0,
                            mask_2d=False, mask_t_prob=0.7, mask_f_prob=0.3, no_shift=False).float()  # fmt: skip
    else:
        net = initialize_pretrained_model(which)
    missing, unexpected = net.load_state_dict(ck["state_dict"], strict=False)
    enc = ("encoder.", "patch_embed.", "blocks.", "norm.", "cls_token", "pos_embed")  # encoder weights
    assert not [k for k in missing if k.startswith(enc)] and not [k for k in unexpected if k.startswith(enc)], (missing, unexpected)
    return net.eval().to(features.DEVICE)


def _paths():
    site = str(next(VENV.glob("lib/python*/site-packages"), ""))  # the isolated venv, if any
    for p in (site, str(SRC)):
        if p and p not in sys.path:
            sys.path.append(p)


def _prep(which, batch):  # in loader workers
    _paths()
    from src.util import get_entire_signal_librosa, get_split_signal_librosa

    stem = str(batch[0])[:-4]
    if which == "operaGT":
        return [x for x in get_split_signal_librosa("", stem, spectrogram=True, input_sec=8) if x.shape[0] >= 16]
    return [get_entire_signal_librosa("", stem, spectrogram=True, input_sec=8, pad=True)]


@torch.no_grad()
def embed(name, paths, workers=None):
    """``[N, D]`` features of 16 kHz ``.wav`` recordings by ``name`` of :data:`MODELS`."""
    from prh import features

    torch.backends.cuda.enable_cudnn_sdp(False)  # cuDNN SDPA fails on some GPUs
    net, which = _net(name), name.rsplit("/", 1)[1]
    workers = min(8, len(os.sched_getaffinity(0))) if workers is None else workers
    loader = torch.utils.data.DataLoader(list(paths), 1, num_workers=workers, collate_fn=functools.partial(_prep, which))
    out = []
    for chunks in loader:
        x = [torch.tensor(np.asarray(c)[None], dtype=torch.float32, device=features.DEVICE) for c in chunks]
        if which == "operaGT":
            out.append(torch.stack([net.forward_feature(c)[0] for c in x]).mean(0).float().cpu())
        else:
            out.append(net.extract_feature(x[0], MODELS[name])[0].float().cpu())
    return torch.stack(out)
