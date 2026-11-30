"""Maps fitted on k pairs from anchor features into a text encoder's space, and the hypotheses read through them."""

from pathlib import Path

import torch
import torch.nn.functional as F

from platonic import domain
from platonic.domain import rotation  # noqa: F401  (the rotation fitted on the k pairs)


def same_encoder(a, b):
    """Whether two text encoders, named by a path or a key, are the same."""
    return Path(str(a)).resolve() == Path(str(b)).resolve() if Path(str(a)).exists() and Path(str(b)).exists() else str(a) == str(b)


def ridge(Zk, Zq, E, gamma):
    """Linear-kernel ridge regression of ``E`` on ``Zk``, evaluated at ``Zq``."""
    D = Zk.shape[1]
    K, kq = Zk @ Zk.T / D, Zq @ Zk.T / D
    lam = gamma * torch.trace(K) / len(K)
    return kq @ torch.linalg.solve(K + lam * torch.eye(len(K), dtype=K.dtype), E)


def _ridge_fit(dom, mapping, model):
    """Standardized pair features, unit pair text embeddings, anchor mean and spread, corpus mean and scale."""
    from prh import features

    fit, fk = domain.fit_pairs(dom, mapping)
    pool = domain.pool(dom).double()
    mu_a, sd_a = pool.mean(0), pool.std(0) + 1e-6
    corpus = domain.corpus(dom, model).double()
    mu = corpus.mean(0)
    E = F.normalize(features.embed_texts(model, [str(c[0]) for c in fit.captions]).double() - mu, dim=1)
    Zk, scale = (fk.double() - mu_a) / sd_a, (corpus - mu).norm(dim=1).median()
    return Zk, E, mu_a, sd_a, mu, scale


def ridge_map(dom, mapping, model, g=1.0):
    """The conditional-expectation map at shrinkage ``g``, rescaled about the corpus mean."""
    Zk, E, mu_a, sd_a, mu, scale = _ridge_fit(dom, mapping, model)
    return lambda a: mu + F.normalize(ridge(Zk, (a - mu_a) / sd_a, E, g), dim=1) * scale


def linear_map(dom, mapping, model, g=1.0):
    """The ridge map solved in feature space, for many pairs; returns ``(map, text mean)``."""
    from prh import features

    rot = domain.rotation(dom, model, mapping)
    mu_a, mu_b = rot.mu_a.double(), rot.mu_b.double()
    fit, fa = domain.fit_pairs(dom, mapping)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = (fa.double() - mu_a).to(dev)
    Y = (features.embed_texts(model, [str(c[0]) for c in fit.captions]).double() - mu_b).to(dev)
    G = X.T @ X
    W = torch.linalg.solve(G + g * torch.trace(G) / len(G) * torch.eye(len(G), dtype=G.dtype, device=dev), X.T @ Y).cpu()
    return (lambda a: (a.double() - mu_a) @ W + mu_b), mu_b


def ridge_maps(dom, mapping, model, gammas=(0.1, 1.0, 10.0), rbf=True):
    """``{ridge-g<g>: map}`` per shrinkage, plus Gaussian-kernel ``ridge-rbf-g<g>`` maps with ``rbf``."""
    Zk, E, mu_a, sd_a, mu, scale = _ridge_fit(dom, mapping, model)
    out = {f"ridge-g{g}": (lambda a, g=g: mu + F.normalize(ridge(Zk, (a - mu_a) / sd_a, E, g), dim=1) * scale) for g in gammas}
    if not rbf:
        return out
    sigma2 = torch.cdist(Zk, Zk).median() ** 2

    def gauss(a, g):
        K = torch.exp(-torch.cdist(Zk, Zk) ** 2 / (2 * sigma2))
        kq = torch.exp(-torch.cdist((a - mu_a) / sd_a, Zk) ** 2 / (2 * sigma2))
        pred = kq @ torch.linalg.solve(K + g * torch.trace(K) / len(K) * torch.eye(len(K), dtype=K.dtype), E)
        return mu + F.normalize(pred, dim=1) * scale

    return out | {f"ridge-rbf-g{g}": (lambda a, g=g: gauss(a, g)) for g in gammas}


def mapper(dom, model, mapping):
    """A level's map (rotation or saved anchored alignment) and the text domain it retrieves from."""
    from prh import pairfree

    if mapping.startswith("fit:"):
        return domain.rotation(dom, model, mapping), dom
    m, meta = pairfree.Map.load(mapping), torch.load(mapping)
    td = meta.get("text_domain", dom)
    y = domain.corpus(td, meta["model"]).double()
    mean, scale = y.mean(0), (y - y.mean(0)).norm(dim=1).median()
    return (lambda a: mean + m.transform(a).double() * scale), td


def topk(dom, k, a, rows, model, n=5, source="ridge", draw=0):
    """The ``n`` distinct corpus texts nearest each input mapped by the k-pair ridge map, with their cosines.

    ``source="pairs"``: the nearest descriptions of the k pairs instead; ``draw``: the k pairs of draw d."""
    uniq = sorted(set(int(r) for r in rows))
    x = a[torch.tensor(uniq)].double()
    mapping = f"fit:{dom}-train:{k}" + (f":{draw}" if draw else "")
    if source == "pairs":
        fit, fk = domain.fit_pairs(dom, mapping)
        mu = domain.pool(dom).double().mean(0)
        texts, dirs = [str(c[0]) for c in fit.captions], F.normalize(fk.double() - mu, dim=1)
        z = F.normalize(x - mu, dim=1)
    else:
        mean, dirs, texts = domain.retrieval(dom, model)
        z = F.normalize(ridge_map(dom, mapping, model)(x) - mean, dim=1)
    return nearest(z, dirs, texts, uniq, rows, n)


def nearest(z, dirs, texts, keys, rows, n=5):
    """Per row, the ``n`` distinct ``texts`` of highest cosine ``z @ dirs.T``, as ``[(text, cosine)]``."""
    first = {}
    for i, t in enumerate(texts):
        first.setdefault(t, i)
    dirs, texts = dirs[torch.tensor(list(first.values()))], list(first)
    sim, idx = (z @ dirs.T).topk(min(n, len(texts)), dim=1)
    hyp = {r: [(texts[i], s) for i, s in zip(ix, sx)] for r, ix, sx in zip(keys, idx.tolist(), sim.tolist())}
    return [hyp[int(r)] for r in rows]


def topk_context(h, kind="topk"):
    """The hypotheses as the reasoner reads them, ranked (``topkscore``: with their cosines)."""
    src = "the most similar labeled examples" if kind == "nn5" else "retrieved from unlabeled text through an aligned encoder"
    score = (lambda c: f"(similarity {c:.3f}) ") if kind == "topkscore" else (lambda c: "")  # noqa: E731
    return (f"Candidate descriptions of it, {src}, most likely first; they are hypotheses, not certainties:\n"
            + "\n".join(f"{i + 1}. {score(c)}{t}" for i, (t, c) in enumerate(h)))


_same = same_encoder
