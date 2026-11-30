"""Frozen anchors with each domain's preprocessing, a thin entry point into ``platonic`` (extra ``anchors``)."""

INSTALL = 'pip install "platonic-reasoning[anchors]"  (Walrus: [physics], see docs/USAGE.md)'


def embed(anchor, inputs, **kw):
    """Anchor features ``[N, d]`` of PIL images or file paths by ``anchor``, a model repo's ``config.json`` anchor.

    ``kw`` go to the modality's own ``embed`` (e.g. ``batch``, ``workers`` for Walrus)."""
    try:
        from PIL import Image

        from platonic import domain
        from platonic.modalities import physics
        from prh import features
    except ImportError as e:
        raise ImportError(f"embedding raw inputs needs the anchors' dependencies ({e}): {INSTALL}") from e
    import torch

    inputs = list(inputs)
    with torch.no_grad():
        if isinstance(inputs[0], Image.Image):
            if all(m in features.IMAGE_MODELS for m in anchor.split(",")):
                return features.embed_images(anchor, inputs)
            return domain._hf_images(anchor, inputs)
        paths = [str(p) for p in inputs]
        if kw and anchor.split(":")[0] in physics.MODELS:
            return physics.embed(anchor, paths, **kw)
        return domain._embed(anchor, paths)
