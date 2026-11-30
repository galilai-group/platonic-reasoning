"""Training-free baselines (nn, knn, logistic probe) on the same k pairs, rows and metric as ours.

Every configuration is chosen on validation. Writes runs/domains/<dom>/baselines/<method>-k<k>-d<d>-{val,test}.json
and runs/domains/<dom>/baselines.json.

    python -m scripts.baselines [tab ...]        # default: every domain of scripts/robustness.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from platonic import domain
from platonic.labels import SPECIES, item_label, labeler
from scripts.robustness import TABS

ROOT = Path(__file__).resolve().parents[1]

KS, DRAWS = (10, 30, 100, 300), (0, 1, 2)
KNN = (1, 3, 5, 10, 20)
CS = (1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1e3)
WEIGHTS = (None, "balanced")  # balanced: inverse class frequency
TAUS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
METHODS = ("nn", "knn", "probe")  # and "best", the validation choice among them


def lung_text(s):
    """A lung report stating exactly the findings ``s``."""
    from platonic.modalities import lungsound as ls

    cas = [x for x in ls.CAS if x in s]
    das = [x for x in ("fine crackles", "coarse crackles") if x in s]
    out = []
    if cas or "continuous adventitious sounds" in s:
        out.append("Continuous adventitious sounds" + (f": {', '.join(cas)}." if cas else "."))
    if das or "discontinuous adventitious sounds" in s:
        out.append("Discontinuous adventitious sounds" + (f": {', '.join(das)}." if das else "."))
    return " ".join(out) or "Normal breath sounds."


def atoms_of(tab):
    """Findings parser and text writer of a multi-label domain, else None."""
    if tab == "lungsound":
        from platonic.modalities import lungsound as ls

        return ls.findings, lung_text
    return None


def scorer(tab):
    from platonic import levels as bundle

    key = bundle.METRIC[tab]
    return key, lambda rows, split: bundle.score_rows(tab, rows, split)[key]


def unit(x, mu):
    return F.normalize(x - mu if mu is not None else x, dim=1)


def order(c):
    """Sort key of a label, stable across processes."""
    return repr(sorted(c)) if isinstance(c, frozenset) else repr(c)


def knn(S, lab, K, keep=None):
    """Per row of ``S`` (rows x pairs): the majority label of the K nearest pairs and the nearest pair naming it."""
    keep = list(range(S.shape[1])) if keep is None else keep
    out = []
    for s in S[:, keep]:
        top = [keep[j] for j in s.topk(min(K, len(s))).indices.tolist()]
        s = torch.zeros(len(lab)).index_put_((torch.tensor(keep),), s)
        votes, mass = Counter(lab[j] for j in top), Counter()
        for j in top:
            mass[lab[j]] += float(s[j])
        win = max(votes, key=lambda c: (votes[c], mass[c]))
        out.append(max((j for j in range(len(s)) if lab[j] == win), key=lambda j: float(s[j])))
    return out


def probe_single(Xk, lab, X, C, weight=None):
    """Predicted label per row of X, by logistic regression over the labels of the k pairs."""
    from sklearn.linear_model import LogisticRegression

    classes = sorted(set(lab), key=order)
    if len(classes) == 1:
        return [classes[0]] * len(X)
    y = np.array([classes.index(c) for c in lab])
    clf = LogisticRegression(C=C, max_iter=5000, class_weight=weight).fit(Xk, y)
    return [classes[i] for i in clf.predict(X)]


def probe_multi(Xk, sets, X, C, weight=None):
    """Per row of X, each atom's probability (one logistic regression per atom; 1 if all k pairs name it)."""
    from sklearn.linear_model import LogisticRegression

    atoms = sorted(set().union(*sets))
    P = {}
    for a in atoms:
        y = np.array([a in s for s in sets])
        P[a] = np.ones(len(X)) if y.all() else LogisticRegression(C=C, max_iter=5000, class_weight=weight).fit(Xk, y).predict_proba(X)[:, 1]
    return P


def knn_multi(S, sets, K):
    """Per row of similarities, each atom's similarity-weighted share among the K nearest pairs."""
    atoms = sorted(set().union(*sets))
    w = torch.zeros_like(S)
    top = S.topk(min(K, S.shape[1]), dim=1)
    w.scatter_(1, top.indices, top.values.clamp(min=0) + 1e-9)
    w = w / w.sum(1, keepdim=True)
    return {a: (w[:, [j for j, s in enumerate(sets) if a in s]].sum(1)).numpy() for a in atoms}


def rows_of(rows, mask, preds):
    return [{"path": p, "pred": t, "refs": [str(c) for c in caps]} for p, t, caps in
            zip(rows.path[mask], preds, rows.captions[mask])]  # fmt: skip


def run(tab, ks=KS, draws=DRAWS):
    dom = TABS[tab][0]
    label, multi = labeler(tab), atoms_of(tab)
    key, score = scorer(tab)
    rows = domain.pairs(dom)
    test = rows.test.to_numpy()
    a = domain.anchor(dom).float()
    pool = domain.pool(dom).float()
    mu, sd = pool.mean(0), pool.std(0) + 1e-6
    path = domain.RUNS / dom / f"fit-{dom}-train-{domain.anchor_name(dom).replace('/', '_')}.pt"
    assert path.exists(), f"{path}: the k pairs' anchor features are cached by our rotations; not recomputed here"
    out_dir = domain.RUNS / dom / "baselines"
    out_dir.mkdir(exist_ok=True)
    ours0 = {k: json.loads(f.read_text()) for k in ks if (f := domain.RUNS / dom / f"captions-demo-{tab}-k{k}.json").exists()}
    res = {}
    n_fit = len(pd.read_parquet(domain.DATA / f"{dom}-train" / "val.parquet"))
    for k in (k for k in ks if k <= n_fit):
        for d in draws:
            mapping = f"fit:{dom}-train:{k}" + (f":{d}" if d else "")
            fit, fk = domain.fit_pairs(dom, mapping)
            fk = fk.float()
            caps = [[str(c) for c in cs] for cs in fit.captions]
            lab = [item_label(tab, label, cs) for cs in caps]
            said = [next((c for c in cs if label(c)), cs[0]) if tab in SPECIES else cs[0] for cs in caps]
            split = {"val": ~test, "test": test}
            X = {s: a[m] for s, m in split.items()}
            Z = {s: ((X[s] - mu) / sd).numpy() for s in split}
            Zk = ((fk - mu) / sd).numpy()
            cands = {}  # method -> {config: (callable split -> preds)}
            sims = {(s, c): unit(X[s], mu if c else None) @ unit(fk, mu if c else None).T for s in split for c in (True, False)}
            cands["nn"] = {f"centred={c}": (lambda s, c=c: [said[j] for j in sims[s, c].argmax(1).tolist()]) for c in (True, False)}
            named = [j for j in range(k) if lab[j]]  # pairs whose caption names a label
            vote = named if named else list(range(k))
            cands["knn"] = {f"K={K},centred={c}": (lambda s, K=K, c=c: [said[j] for j in knn(sims[s, c], lab, K, vote)])
                            for K in KNN if K <= len(vote) for c in (True, False)}  # fmt: skip

            def single(s, C, w):
                pred = probe_single(Zk[vote], [lab[j] for j in vote], Z[s], C, w)
                near = sims[s, True]
                return [said[max((j for j in vote if lab[j] == p), key=lambda j: float(near[i, j]))] for i, p in enumerate(pred)]

            cands["probe"] = {f"C={C},weight={w}": (lambda s, C=C, w=w: single(s, C, w)) for C in CS for w in WEIGHTS}
            if multi:
                parse, text = multi
                sets = [frozenset(parse(said[j])) for j in range(k)]
                cache = {}

                def say(P, n, tau):
                    out = []
                    for i in range(n):
                        on = {x for x, p in P.items() if p[i] >= tau} or ({max(P, key=lambda x: P[x][i])} if P else set())
                        out.append(text(on))  # read back exactly: tests/test_baselines.py
                    return out

                def many(s, C, w, tau):
                    if (s, C, w) not in cache:
                        cache[s, C, w] = probe_multi(Zk, sets, Z[s], C, w)
                    return say(cache[s, C, w], len(Z[s]), tau)

                def vote_multi(s, K, c, tau):
                    if (s, K, c) not in cache:
                        cache[s, K, c] = knn_multi(sims[s, c], sets, K)
                    return say(cache[s, K, c], len(Z[s]), tau)

                cands["probe"] |= {f"multi,C={C},weight={w},tau={tau}": (lambda s, C=C, w=w, tau=tau: many(s, C, w, tau))
                                   for C in CS for w in WEIGHTS for tau in TAUS}  # fmt: skip
                cands["knn"] |= {f"multi,K={K},centred={c},tau={tau}": (lambda s, K=K, c=c, tau=tau: vote_multi(s, K, c, tau))
                                 for K in KNN if K <= k for c in (True, False) for tau in TAUS}  # fmt: skip
            vals = {}
            for method, configs in cands.items():
                vals[method] = {name: score(rows_of(rows, split["val"], f("val")), "val") for name, f in configs.items()}
            # best: the validation choice among all methods
            cands["best"] = {f"{m}:{n}": f for m, configs in cands.items() for n, f in configs.items()}
            vals["best"] = {f"{m}:{n}": v for m, vs in vals.items() for n, v in vs.items()}
            for method, configs in cands.items():
                val = vals[method]
                best = max(val, key=lambda n: val[n])  # ties: first in grid order
                pv, pt = configs[best]("val"), configs[best]("test")
                rv, rt = rows_of(rows, split["val"], pv), rows_of(rows, split["test"], pt)
                if k in ours0:  # same test rows and order as ours (paired bootstrap)
                    assert [r["path"] for r in rt] == [r["path"] for r in ours0[k]], (tab, k)
                tag = f"{method}-k{k}-d{d}"
                (out_dir / f"{tag}-val.json").write_text(json.dumps(rv, indent=1))
                (out_dir / f"{tag}-test.json").write_text(json.dumps(rt, indent=1))
                t = score(rt, "test")
                res[tag] = {"method": method, "k": k, "draw": d, "metric": key, "val": val, "chosen": best,
                            "val_chosen": val[best], "test": t}  # fmt: skip
                print(f"{tab} {tag}: chose {best} (val {val[best]:.3f}) -> test {t:.3f}", flush=True)
    return res


def main():
    """``--ks``/``--draws``: other pairs or draws, written to baselines-k<ks>-d<draws>.json."""
    args, ks, draws = sys.argv[1:], KS, DRAWS
    for opt in ("--ks", "--draws"):
        if opt in args:
            i = args.index(opt)
            v = tuple(int(x) for x in args[i + 1].split(","))
            ks, draws = (v, draws) if opt == "--ks" else (ks, v)
            args = args[:i] + args[i + 2 :]
    name = "baselines.json" if (ks, draws) == (KS, DRAWS) else f"baselines-k{'-'.join(map(str, ks))}-d{''.join(map(str, draws))}.json"
    for tab in args or list(TABS):
        res = run(tab, ks, draws)
        (domain.RUNS / TABS[tab][0] / name).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
