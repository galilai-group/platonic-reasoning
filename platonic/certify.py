"""Certify world content by cross-modal agreement (Corollary D): canonical directions fitted on a few pairs."""

import torch


def _whitening(x: torch.Tensor, k: int):
    """Mean and top-``k`` PCA whitening of ``x``."""
    mean = x.mean(0)
    _, s, v = torch.linalg.svd(x - mean, full_matrices=False)
    return mean, v[:k].T / s[:k] * len(x) ** 0.5


def canonical_correlation(a: torch.Tensor, b: torch.Tensor, ridge: float = 1e-3):
    """Canonical directions of ``a`` (unit-variance columns) and their correlations with paired ``b``."""
    a, b = a - a.mean(0), b - b.mean(0)
    n, eye = len(a), lambda d: torch.eye(d, dtype=a.dtype)
    la = torch.linalg.cholesky(a.T @ a / n + ridge * eye(a.shape[1]))
    lb = torch.linalg.cholesky(b.T @ b / n + ridge * eye(b.shape[1]))
    wa, wb = torch.linalg.inv(la).T, torch.linalg.inv(lb).T
    u, c, _ = torch.linalg.svd(wa.T @ (a.T @ b / n) @ wb)
    return wa @ u, c


def certified_directions(text, text_pairs, image, image_pairs, r: int, k: int = 64):
    """Map onto the ``r`` text directions best correlated with the paired images, scaled by the correlations.

    ``text`` and ``image`` (unpaired) fit the ``k``-dimensional PCAs; ``*_pairs`` are the paired rows."""
    mt, pt = _whitening(text, k)
    mi, pi = _whitening(image, k)
    w, c = canonical_correlation((text_pairs - mt) @ pt, (image_pairs - mi) @ pi)
    proj = pt @ w[:, :r] * c[:r]
    return lambda x: (x - mt) @ proj


def world_swap(text, text_pairs, image, image_pairs, r: int, k: int = 64):
    """``swap(x, donor)``: ``x`` with its ``r`` certified coordinates kept and the others taken from ``donor``."""
    mt, pt = _whitening(text, k)
    mi, pi = _whitening(image, k)
    w, _ = canonical_correlation((text_pairs - mt) @ pt, (image_pairs - mi) @ pi)
    back = torch.linalg.inv(w) @ torch.linalg.pinv(pt)

    def swap(x, donor):
        v, vd = (x - mt) @ pt @ w, (donor - mt) @ pt @ w
        new = torch.cat([v[:, :r], vd[:, r:]], 1)
        return x + (new - v) @ back

    return swap
