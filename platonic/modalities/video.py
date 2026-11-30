"""Video anchors: V-JEPA 2 encoders (stock ``transformers``), mean over the tokens of :data:`FRAMES` uniform frames."""

import functools
import os

import numpy as np
import torch

from prh import features

MODELS = {
    "facebook/vjepa2-vitl-fpc64-256",  # ViT-L/16, 300M parameters, 1,024-d
    "facebook/vjepa2-vith-fpc64-256",  # ViT-H/16, 600M, 1,280-d
    "facebook/vjepa2-vitg-fpc64-256",  # ViT-g/16, 1B, 1,408-d
}
FRAMES = 64  # clip length in pretraining ("fpc64")


def frames(path, n=FRAMES):
    """``n`` uint8 RGB frames ``[n, 3, H, W]`` uniformly spaced over the clip."""
    import decord

    vr = decord.VideoReader(path, num_threads=1)
    return torch.from_numpy(vr.get_batch(np.linspace(0, len(vr) - 1, n).round().astype(int)).asnumpy()).permute(0, 3, 1, 2)


def _clips(proc, paths):  # in loader workers
    return proc([frames(p) for p in paths], return_tensors="pt")["pixel_values_videos"]


@functools.cache
def _net(name):
    from transformers import AutoModel, AutoVideoProcessor

    return AutoVideoProcessor.from_pretrained(name), AutoModel.from_pretrained(name).eval().to(features.DEVICE)


@torch.no_grad()
def embed(name, paths, batch=4, workers=None):
    """``[N, d]`` features of video files by ``name`` of :data:`MODELS`."""
    proc, net = _net(name)
    torch.backends.cuda.enable_cudnn_sdp(False)  # cuDNN SDPA fails on some GPUs
    workers = min(8, len(os.sched_getaffinity(0))) if workers is None else workers
    loader = torch.utils.data.DataLoader(paths, batch, num_workers=workers, collate_fn=functools.partial(_clips, proc))
    out = []
    for x in loader:
        with torch.autocast(features.DEVICE, torch.bfloat16):
            out.append(net.get_vision_features(x.to(features.DEVICE)).mean(1).float().cpu())
    return torch.cat(out)
