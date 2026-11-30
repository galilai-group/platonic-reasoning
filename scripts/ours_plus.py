"""Ours plus a ridge (conditional-expectation) map and a CSLS hubness correction, chosen on validation per k and draw.

The ridge map is kernel ridge regression from the standardized anchor features onto the pairs' caption embeddings:

    z(x) = k(x)^T (K + gamma tr(K)/k I)^(-1) E,   K = Z Z^T / D,  k(x) = Z z_x / D

Writes runs/domains/<dom>/plus/ours-plus-k<k>-d<d>-{val,test}.json and runs/domains/<dom>/plus-d<draws>.json.

    python -m scripts.ours_plus <draws, e.g. 0,1,2> <tab> ... [--ks <k,...>]   # default k: 10,30,100,300
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from platonic import domain
from platonic import levels as bundle
from platonic.labels import SPECIES, labeler
from platonic.maps import mapper, ridge
from platonic.runs import resolve
from prh import features
from scripts.baselines import rows_of, scorer
from scripts.robustness import TABS

ROOT = Path(__file__).resolve().parents[1]

KS = (10, 30, 100, 300)
GAMMAS = (0.01, 0.1, 1.0, 10.0)
HUB_POOL, HUB_K = 5000, 10  # CSLS: pool inputs (seed 0), neighbours


def crowding(qp, Y):
    """CSLS's r(y) (Conneau et al., 2018): each text's mean cosine with its HUB_K nearest mapped pool inputs."""
    qp, out = F.normalize(qp, dim=1).float(), []
    for i in range(0, len(Y), 4096):
        out.append((Y[i : i + 4096].float() @ qp.T).topk(HUB_K, dim=1).values.mean(1))
    return torch.cat(out).double()


def retrieve(q, Y, T, r=None):
    """Nearest text of Y to each row of q by cosine, or by CSLS given r."""
    out = []
    for i in range(0, len(q), 256):  # chunked: rows x corpus is too large
        c = F.normalize(q[i : i + 256], dim=1) @ Y.T
        out += (c if r is None else 2 * c - r).argmax(1).tolist()
    return [T[j] for j in out]


def levels(tab, dom, k, d, w, seed):
    """The (mapping, tag, val tag, family) candidates of ours at k pairs, draw d."""
    if d == 0:
        return [c for c in bundle.LEVELS[tab][k] if c[3] in ("rotation", f"anchored-w{w}")]
    return [(f"fit:{dom}-train:{k}:{d}", f"demo-{tab}-k{k}-d{d}", f"val-demo-{tab}-k{k}-d{d}", "rotation"),
            (f"runs/domains/{dom}/map-zpV-views+k{k}d{d}w{w}-wp-s{seed}.pt", f"{tab}-zpk-views-ret-k{k}d{d}w{w}",
             f"val-{tab}-zpk-views-ret-k{k}d{d}w{w}", f"anchored-w{w}")]  # fmt: skip


def run(tab, draws, ks=KS):
    """Ours-plus of a tab over draws of the pairs."""
    dom = TABS[tab][0]
    key, score = scorer(tab)
    label = labeler(tab)
    rows = domain.pairs(dom)
    test = torch.tensor(rows.test.to_numpy())
    a = domain.anchor(dom).double()
    pool = domain.pool(dom).double()
    mu_a, sd_a = pool.mean(0), pool.std(0) + 1e-6
    w = int(bundle.choose_levels(tab, dom)[1].split("-w")[1])
    seed, M = bundle.zp_seed(dom), resolve(f"jepa-{tab}")
    mu, y, texts = (x.double() if torch.is_tensor(x) else x for x in domain.retrieval(dom, M))
    hub = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(0))[:HUB_POOL]]
    method, out_dir = "ours-plus", domain.RUNS / dom / "plus"
    out_dir.mkdir(exist_ok=True)
    res, corpora = {}, {(dom, M): (mu, y, texts)}
    for k in (k for k in ks if k in bundle.LEVELS[tab]):
        for d in draws:
            outputs = {}
            for mapping, tag, vtag, family in levels(tab, dom, k, d, w, seed):  # ours: rotation, anchored map
                if not (mapping.startswith("fit:") or (ROOT / mapping).exists()):
                    continue
                if not all((domain.RUNS / dom / f"captions-{t_}.json").exists() for t_ in (tag, vtag)):
                    print(f"{tab} k{k} d{d} {family}: ours never captioned this level, left out", flush=True)
                    continue
                f_map, td = mapper(dom, M, mapping)
                if (td, M) not in corpora:
                    m_, y_, t_ = domain.retrieval(td, M)
                    corpora[td, M] = (m_.double(), y_.double(), t_)
                mu_t, y_t, texts_t = corpora[td, M]
                r = crowding(f_map(hub) - mu_t, y_t)
                for s, msk in (("val", ~test), ("test", test)):
                    mine = retrieve(f_map(a[msk]) - mu_t, y_t, texts_t)
                    f = domain.RUNS / dom / f"captions-{vtag if s == 'val' else tag}.json"
                    stored = [r["pred"] for r in json.loads(f.read_text())]
                    assert len(stored) == len(mine), (tab, k, d, family, s)
                    same = sum(x == z for x, z in zip(mine, stored)) / len(stored)
                    # keep the stored captions: with fewer pairs than dimensions, recomputing can move near-ties
                    print(f"{tab} k{k} d{d} {family} {s}: recomputed = ours on {same:.4f} of the rows", flush=True)
                    outputs[family, s] = stored  # ours first: ties keep it
                    outputs[f"{family},hub=True", s] = retrieve(f_map(a[msk]) - mu_t, y_t, texts_t, r)
            fit, fk = domain.fit_pairs(dom, f"fit:{dom}-train:{k}" + (f":{d}" if d else ""))
            caps = [[str(c) for c in cs] for cs in fit.captions]
            said = [next((c for c in cs if label(c)), cs[0]) if tab in SPECIES else cs[0] for cs in caps]
            E = F.normalize(features.embed_texts(M, said).double() - mu, dim=1)
            Zk = (fk.double() - mu_a) / sd_a
            for gamma in GAMMAS:
                zh = ridge(Zk, (hub - mu_a) / sd_a, E, gamma)
                for pairs_in in (False, True):
                    Y, T = (torch.cat([y, E]), texts + said) if pairs_in else (y, texts)
                    r = crowding(zh, Y)
                    for s, msk in (("val", ~test), ("test", test)):
                        z = ridge(Zk, (a[msk] - mu_a) / sd_a, E, gamma)
                        outputs[f"ridge,gamma={gamma},pairs={pairs_in}", s] = retrieve(z, Y, T)
                        outputs[f"ridge,gamma={gamma},pairs={pairs_in},hub=True", s] = retrieve(z, Y, T, r)
            scored = {n: score(rows_of(rows, (~test).numpy(), p), "val") for (n, s), p in outputs.items() if s == "val"}
            best = max(scored, key=lambda n: scored[n])  # ties: ours' maps come first
            rv, rt = rows_of(rows, (~test).numpy(), outputs[best, "val"]), rows_of(rows, test.numpy(), outputs[best, "test"])
            tag = f"{method}-k{k}-d{d}"
            (out_dir / f"{tag}-val.json").write_text(json.dumps(rv, indent=1))
            (out_dir / f"{tag}-test.json").write_text(json.dumps(rt, indent=1))
            t = score(rt, "test")
            res[tag] = {"method": method, "k": k, "draw": d, "metric": key, "val": scored, "chosen": best,
                        "val_chosen": scored[best], "test": t}  # fmt: skip
            print(f"{tab} {tag}: chose {best} (val {scored[best]:.3f}) -> test {t:.3f}", flush=True)
    return res


def main():
    args, ks = sys.argv[1:], KS
    if "--ks" in args:
        i = args.index("--ks")
        ks, args = tuple(int(x) for x in args[i + 1].split(",")), args[:i] + args[i + 2 :]
    draws = tuple(int(x) for x in args[0].split(","))
    for tab in args[1:]:
        res = run(tab, draws, ks)
        (domain.RUNS / TABS[tab][0] / f"plus-d{''.join(map(str, draws))}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
