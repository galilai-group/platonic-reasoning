"""Platonic Reasoning: open-world multimodal reasoning without training on paired data.

Every model loads from a Hugging Face repo id or a local folder, with its domain's preprocessor and frozen anchor:

    import platonic_reasoning as pr
    r = pr.from_pretrained("galilai-group/platonic-reasoner-physics")    # dispatched on config.json's "kind"
    r.hypotheses(features)                                               # base install: numpy, safetensors, pyarrow
    r.ask("Which physical system is this?", features, client=pr.OpenAIChat(base_url=..., api_key=...))

Kinds: ``reasoner`` (:class:`PlatonicReasoner`), ``captioner`` (:class:`PlatonicCaptioner`), ``decoder``
(:class:`PlatonicDecoder`), ``jepa`` (:class:`PlatonicJEPA`).
"""

import json
from pathlib import Path

from .captioner import PlatonicCaptioner, PlatonicDecoder, PlatonicJEPA, load_corpus, load_decoder, load_map
from .memory import EpisodicMemory, MemoryEntry
from .reasoner import HF_ROUTER, OpenAIChat, PlatonicReasoner, RidgeMap
from .anchors import embed

__version__ = "0.1.0"
__all__ = ["from_pretrained", "kind", "embed", "PlatonicReasoner", "PlatonicCaptioner", "PlatonicDecoder", "PlatonicJEPA",
           "EpisodicMemory", "MemoryEntry", "OpenAIChat", "RidgeMap", "HF_ROUTER", "load_map", "load_corpus",
           "load_decoder"]  # fmt: skip
KINDS = {"reasoner": PlatonicReasoner, "captioner": PlatonicCaptioner, "decoder": PlatonicDecoder, "jepa": PlatonicJEPA}


def _layout(name_or_path, revision=None):
    """A repo's ``config.json`` (``{}`` if it has none) and the ``<folder>/config.json`` files beside it."""
    p = Path(name_or_path)
    if p.is_dir():
        f = p / "config.json"
        return (json.loads(f.read_text()) if f.exists() else {}), sorted(x.relative_to(p).as_posix() for x in p.glob("*/config.json"))
    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi().list_repo_files(name_or_path, revision=revision)
    cfg = json.loads(Path(hf_hub_download(name_or_path, "config.json", revision=revision)).read_text()) if "config.json" in files else {}
    return cfg, sorted(f for f in files if f.count("/") == 1 and f.endswith("/config.json"))


def kind(name_or_path, revision=None):
    """The kind of a model repo: its ``config.json`` ``"kind"``, else inferred from its layout."""
    cfg, sub = _layout(name_or_path, revision)
    if cfg.get("kind"):
        return cfg["kind"]
    if "platonic_jepa" in cfg:
        return "jepa"
    if {"maps", "corpus", "prompt"} <= cfg.keys():
        return "reasoner"
    if "levels" in cfg or "anchor_refs" in cfg:
        return "captioner"
    if any(s.startswith("decoder") for s in sub):
        return "decoder"
    raise ValueError(f"{name_or_path}: not a Platonic Reasoning model (no kind in config.json, layout not recognized)")


def from_pretrained(name_or_path, revision=None, **kw):
    """The model of a Hugging Face repo id or local folder, as the class of its :func:`kind`."""
    return KINDS[kind(name_or_path, revision)].from_pretrained(name_or_path, revision=revision, **kw)
