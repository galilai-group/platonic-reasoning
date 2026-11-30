"""Galaxy-image anchors: AstroPT v2.0 (Smith et al. 2024; HF Smith42/astroPT_v2.0, CC-BY-SA-4.0), images only.

The authors' ``astropt`` 2.0.9 lives in ``runs/astropt_venv``. Preprocessing and readout (mean token after block
``n_layer // 2``) follow the model card."""

import functools
import os
import sys
from pathlib import Path

import numpy as np
import torch

from prh import features

VENV = Path(__file__).resolve().parents[2] / "runs/astropt_venv"
REVISION = "8b7f1ad36098b62720f326f4e76368d23de059ff"
MODELS = {
    "Smith42/astroPT_v2.0/astropt/015M",  # 6 layers x 384
    "Smith42/astroPT_v2.0/astropt/095M",  # 12 x 768
    "Smith42/astroPT_v2.0/astropt/850M",  # 16 x 2048
}


def _load(path):
    """A checkpoint read with ``weights_only``, astropt's venv appended to the path."""
    site = str(next(VENV.glob("lib/python*/site-packages"), ""))  # the isolated venv, if any
    if site and site not in sys.path:
        sys.path.append(site)
    from astropt.model import ModalityConfig, ModalityRegistry

    allowed = [ModalityConfig, ModalityRegistry, np.dtype, type(np.dtype("float32")), type(np.dtype("float64")),
               (np._core.multiarray.scalar, "numpy.core.multiarray.scalar")]  # fmt: skip
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _normalise(x):  # each patch to zero mean, unit std
    std, mean = torch.std_mean(x, dim=1, keepdim=True)
    return (x - mean) / (std + 1e-8)


@functools.cache
def _net(name):
    """The network and the authors' patcher (``GalaxyImageDataset``)."""
    from huggingface_hub import hf_hub_download
    from torchvision import transforms

    parts = name.split("/")
    ck = _load(hf_hub_download("/".join(parts[:2]), "/".join(parts[2:]) + "/ckpt.pt", revision=REVISION))
    from astropt.local_datasets import GalaxyImageDataset
    from astropt.model import GPT, GPTConfig

    net = GPT(GPTConfig(**ck["model_args"]), ck["modality_registry"], master_process=False)
    net.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    proc = GalaxyImageDataset(None, spiral=True, transform={"images": transforms.Compose([transforms.Lambda(_normalise)])},
                              modality_registry=net.modality_registry)  # fmt: skip
    return net.eval().to(features.DEVICE), proc


def _batch(proc, paths):  # in loader workers: [B, 256, 768]
    from PIL import Image

    ims = [np.array((p if isinstance(p, Image.Image) else Image.open(p)).convert("RGB")) for p in paths]
    return torch.stack([proc.process_galaxy(torch.from_numpy(x.swapaxes(0, 2)).to(float)).to(torch.float) for x in ims])


@torch.no_grad()
def embed(name, paths, batch=256, workers=None):
    """``[N, d]`` features of 256 x 256 RGB galaxy images (files or PIL images) by ``name`` of :data:`MODELS`."""
    net, proc = _net(name)
    torch.backends.cuda.enable_cudnn_sdp(False)  # cuDNN SDPA fails on some GPUs
    workers = min(8, len(os.sched_getaffinity(0))) if workers is None else workers
    loader = torch.utils.data.DataLoader(list(paths), batch, num_workers=workers, collate_fn=functools.partial(_batch, proc))
    out = []
    for x in loader:
        x = x.to(features.DEVICE)
        pos = torch.arange(x.shape[1], device=x.device).expand(len(x), -1)
        out.append(net.generate_embeddings({"images": x, "images_positions": pos})["images"].float().cpu())
    return torch.cat(out)
