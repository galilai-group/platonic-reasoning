"""Open questions about one window of a physics simulation, answered by a slot decoder from mapped Walrus features.

    python -m scripts.dynqa corpus                # fetch the corpus windows (half A) -> data/dynqa/corpus-windows.parquet
    python -m scripts.dynqa describe [split ...]  # data/dynqa/{pool,val,test,corpus}.parquet
    python -m scripts.dynqa gen <eval|train>      # runs/dynqa/gen-{eval,pairs}.json | gen-train.json (gpt-oss chats)
    python -m scripts.dynqa shard <n> | unshard <n>  # gen-train.json split over n GPUs (every n-th chat) and joined back
    python -m scripts.dynqa collect <eval|train>  # data/dynqa/{val,test}-qa.parquet | textqa.parquet
    python -m scripts.dynqa textfeats <text JEPA> [split ...]  # runs/dynqa/slots-<split>.pt, data/dynqa/textqa-feats.pt
    python -m scripts.dynqa walrus                # runs/dynqa/walrus-<split>.pt (GPU)
    python -m scripts.dynqa ours <name> <decoder ckpt> <text JEPA> [k | k:d ...]
    python -m scripts.dynqa prompts <none|nn|topk|rand5> [k | k:d ...]
    python -m scripts.dynqa judge | table | vlmdata | vlmtrain
    python -m scripts.dynqa matched [k] [draw ...]   # the VLMs' tables on our own pairs, per draw (vlm_finetune --pairs-table)

The launchers are scripts/slurm/dynqa_*.sh.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import platonic  # noqa: F401  (puts prh-proof's prh on the path)
from platonic import qa as oqa

ROOT = Path(__file__).resolve().parents[1]

OUT, RUNS = ROOT / "data/dynqa", ROOT / "runs/dynqa"
PHYS = ROOT / "data/domains/physics"
SLOTS = ["system", "organisation", "structures", "evolution"] + [f"region {r}" for r in
         ["bottom-left", "left", "top-left", "bottom", "center", "top", "bottom-right", "right", "top-right"]]  # fmt: skip
KINDS = ("where", "organisation", "evolution", "cause", "prediction")
N_TEST, N_VAL, SETS, K_MAX = 595, 147, 2, 300
M = "snapshot sequence of a physics simulation"
ANSWER = "Answer in one to three specific sentences."


def _build():
    """The physics build module, its ``views`` import shimmed."""
    import importlib.util
    import types

    from platonic.modalities import physics

    sys.modules.setdefault("views", types.SimpleNamespace(physics=physics))
    spec = importlib.util.spec_from_file_location("physics_build", PHYS / "scripts/build.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["physics_build"] = mod  # its functions pickle into worker processes
    spec.loader.exec_module(mod)
    return mod


def corpus(workers="48", per_system="3000"):
    """``per_system`` new windows per system from half A's trajectories -> data/dynqa/corpus-windows.parquet."""
    import concurrent.futures
    import hashlib
    import time

    from platonic.modalities import physics

    b = _build()
    df = pd.read_parquet(b.RAW / "trajectories.parquet")
    rng, rows = np.random.default_rng(1), []
    for s in sorted(b.DATASETS):
        for i, t0 in b._cycle(df[(df.system == s) & (df.role == "A")], int(per_system), rng, windows=True):
            r = df.loc[i]
            key = f"{r.url}|{r.traj}|{t0}|{b.T}"
            rows.append(dict(system=s, url=r.url, traj=int(r.traj), t0=int(t0), params=r["params"], fields=r["fields"], bcs=r["bcs"],
                             id=hashlib.sha1(key.encode()).hexdigest()[:16]))  # fmt: skip
    m = pd.DataFrame(rows)
    m["path"] = [str(b.RAW / "inputs" / i[:2] / f"{i}.npy") for i in m.id]
    m["captions"] = [[physics.describe(json.loads(p), k, k % 3) for k in range(4)] for p in m["params"]]
    jobs = [(url, [(i, int(j), int(t0), f, bc) for i, j, t0, f, bc in zip(g.id, g.traj, g.t0, g.fields, g.bcs)], [])
            for url, g in m.groupby("url")]  # fmt: skip
    jobs.sort(key=lambda x: -len(x[1]))
    t, total = time.time(), 0
    with concurrent.futures.ProcessPoolExecutor(int(workers)) as ex:
        for k, (_, nbytes) in enumerate(ex.map(b._fetch_file, jobs)):
            total += nbytes
            if k % 50 == 0:
                print(f"{k + 1}/{len(jobs)} files, {total / 1e9:.1f} GB, {total / 1e6 / (time.time() - t):.0f} MB/s", flush=True)
    assert all(Path(x).exists() for x in m.path)
    OUT.mkdir(parents=True, exist_ok=True)
    m.to_parquet(OUT / "corpus-windows.parquet")
    print(m.groupby("system").size().to_dict(), f"{total / 1e9:.1f} GB in {(time.time() - t) / 60:.1f} min", flush=True)


def _describe_one(args):
    from platonic.modalities import physics_dynamics as pdx

    path, system, style = args
    d = pdx.describe(path, system, style)
    return {k: d[k] for k in ("regions", "field", "organisation", "structures", "evolution")}


def describe(*splits, workers="32"):
    """Each split's window descriptions -> data/dynqa/<split>.parquet."""
    from multiprocessing import Pool

    from platonic.modalities import physics_dynamics as pdx

    OUT.mkdir(parents=True, exist_ok=True)
    for s in splits or ("pool", "val", "test", "corpus"):
        if s == "corpus":
            t = pd.read_parquet(OUT / "corpus-windows.parquet")
        elif s == "pool":
            t = pd.read_parquet(ROOT / "data/domains/physics-train/val.parquet").sample(frac=1, random_state=0).reset_index(drop=True)
            t["order"] = range(len(t))  # fit:physics-train's draw order
        else:
            t = pd.read_parquet(PHYS / f"{s}.parquet")
        t["system"] = t.params.map(lambda p: json.loads(p)["system"])
        t["style"] = np.arange(len(t)) % 6 if s == "corpus" else 0
        t["template"] = [str(c[st % 4]) for c, st in zip(t.captions, t["style"])]
        with Pool(int(workers)) as pool:
            ds = pool.map(_describe_one, list(zip(t.path, t.system, t["style"])), chunksize=4)
        for key in ("organisation", "structures", "evolution", "field"):
            t[key] = [d[key] for d in ds]
        t["regions"] = [d["regions"] for d in ds]
        t["full"] = [f"{tp} {d['field']} Region by region: " + "; ".join(f"{r}: {ph}" for r, ph in zip(pdx.REGIONS, d["regions"])) + "."
                     for tp, d in zip(t.template, ds)]  # fmt: skip
        t.drop(columns=["captions"]).to_parquet(OUT / f"{s}.parquet")
        print(s, len(t), "windows described", flush=True)


def tab(split):
    return pd.read_parquet(OUT / f"{split}.parquet")


def slot_texts(t):
    return [[tp, o, st, ev, *rg] for tp, o, st, ev, rg in zip(t.template, t.organisation, t.structures, t.evolution, t.regions)]


def gen_chat(full, variant=0):
    return [{"role": "user", "content": f"""Below is an expert's description of one window (four consecutive snapshots) of a physics simulation: which system it is, and what its fields show, region by region (the domain drawn with x from left to right and y from bottom to top).

Description: {full}

Write five open-ended questions that a physicist looking at THIS simulation with an AI assistant could ask, and the ideal answer to each{f' (question set {variant + 1}: vary the wording and focus from other sets)' if variant else ''}. One question of each kind, in this order:
1. where the activity is located in the domain, and where it is calm;
2. how the activity is organised (banding, localisation, coherent structures);
3. how it evolves over the window (growth or decay, energy, drift);
4. why: the physical mechanism behind what is seen, given the system and its conditions;
5. a prediction: what will likely happen next in this run, and where.
Every answer must follow from the description and standard textbook physics; never add details the description does not imply. Ask about the simulation itself and never mention "the description" or "the text". Answers: one to three specific sentences.
The person asking has NOT seen the description and knows nothing specific about this simulation: a question must not state or hint at any fact about it (no system names, parameter values, locations, patterns or trends); it must be answerable only by someone who examined the simulation. The answers carry the specifics.
Format exactly:
Q1: <question>
A1: <answer>
Q2: ...
A2: ...
Q3: ...
A3: ...
Q4: ...
A4: ...
Q5: ...
A5: ..."""}]  # fmt: skip


def _eval_rows(split, n):
    t = tab(split)
    per = sorted(t.system.unique())
    rng = np.random.default_rng(0)
    return sorted(int(i) for s in per for i in rng.choice(np.flatnonzero(t.system == s), min(n // len(per), (t.system == s).sum()), replace=False))


def gen(what="eval"):
    """Question-writing chats for the evaluated windows (``eval``) or the corpus (``train``)."""
    RUNS.mkdir(parents=True, exist_ok=True)
    if what == "eval":
        meta = [{"split": s, "row": r} for s, n in (("test", N_TEST), ("val", N_VAL)) for r in _eval_rows(s, n)]
        full = {s: tab(s).full.tolist() for s in ("test", "val")}
        (RUNS / "gen-eval-meta.json").write_text(json.dumps(meta))
        (RUNS / "gen-eval.json").write_text(json.dumps([gen_chat(full[m["split"]][m["row"]]) for m in meta]))
        (RUNS / "gen-pairs.json").write_text(json.dumps([gen_chat(x) for x in tab("pool").full.tolist()[:K_MAX]]))
        print(len(meta), "evaluated windows,", K_MAX, "pair chats", flush=True)
        return
    full = tab("corpus").full.tolist()
    meta_t = [{"row": i, "set": v} for i in range(len(full)) for v in range(SETS)]
    (RUNS / "gen-train-meta.json").write_text(json.dumps(meta_t))
    (RUNS / "gen-train.json").write_text(json.dumps([gen_chat(full[m["row"]], m["set"]) for m in meta_t]))
    print(len(meta_t), "corpus chats", flush=True)


def shard(n):
    """Split gen-train.json into n files of every n-th chat."""
    n, chats = int(n), json.loads((RUNS / "gen-train.json").read_text())
    for i in range(n):
        (RUNS / f"gen-train-{i}.json").write_text(json.dumps(chats[i::n]))


def unshard(n):
    """Join the n answer files back into gen-train-out.json."""
    n, chats = int(n), json.loads((RUNS / "gen-train.json").read_text())
    out = [None] * len(chats)
    for i in range(n):
        out[i::n] = json.loads((RUNS / f"gen-train-{i}-out.json").read_text())
    assert all(x is not None for x in out)
    (RUNS / "gen-train-out.json").write_text(json.dumps(out))


def collect(what="eval"):
    from platonic.qa import parse

    if what == "eval":
        meta, outs = json.loads((RUNS / "gen-eval-meta.json").read_text()), json.loads((RUNS / "gen-eval-out.json").read_text())
        tabs = {s: tab(s) for s in ("val", "test")}
        ev, bad = [], 0
        for m, x in zip(meta, outs):
            qa, t = parse(x), tabs[m["split"]]
            bad += not qa
            for i, (q, a) in enumerate(qa):
                ev.append({"uid": f"{m['split']}/{m['row']}/{i}", "split": m["split"], "row": m["row"], "path": t.path.iloc[m["row"]],
                           "system": t.system.iloc[m["row"]], "text": t.full.iloc[m["row"]], "kind": KINDS[i], "question": q, "reference": a})  # fmt: skip
        ev = pd.DataFrame(ev)
        for s in ("val", "test"):
            ev[ev.split == s].reset_index(drop=True).to_parquet(OUT / f"{s}-qa.parquet")
        print(f"{len(ev)} evaluation questions ({bad} windows unparsed)", flush=True)
        return
    meta_t, outs_t = json.loads((RUNS / "gen-train-meta.json").read_text()), json.loads((RUNS / "gen-train-out.json").read_text())
    c = tab("corpus")
    tr = [{"text": c.full.iloc[m["row"]], "text_id": m["row"], "question": q, "answer": a, "kind": KINDS[i]}
          for m, x in zip(meta_t, outs_t) for i, (q, a) in enumerate(parse(x))]  # fmt: skip
    pd.DataFrame(tr).to_parquet(OUT / "textqa.parquet")
    print(f"{len(tr)} training questions on {len(c)} corpus windows", flush=True)


def textfeats(model, *splits):
    """[windows, 13, d] text-JEPA embeddings of each window's slot texts, for every table."""
    from platonic.runs import resolve

    model = resolve(model)
    import torch

    from prh import features

    RUNS.mkdir(parents=True, exist_ok=True)
    for s in splits or ("corpus", "pool", "val", "test"):
        st = slot_texts(tab(s))
        uniq = sorted({x for row in st for x in row})
        e = features.embed_texts(model, uniq).float()
        idx = {x: i for i, x in enumerate(uniq)}
        x = e[torch.tensor([[idx[y] for y in row] for row in st])]
        torch.save(x, RUNS / f"slots-{s}.pt")
        if s == "corpus":
            torch.save(x, OUT / "textqa-feats.pt")
        print(s, tuple(x.shape), len(uniq), "distinct slot texts", flush=True)


def walrus():
    """[windows, 10, 1408] Walrus features: mean token, then 3 x 3 regions (x-major)."""
    import torch

    from platonic.modalities import physics

    for s in ("pool", "val", "test"):
        f = RUNS / f"walrus-{s}.pt"
        if not f.exists():
            torch.save(physics.embed(physics.REPO, tab(s).path.tolist(), grid=3), f)
        print(s, tuple(torch.load(f).shape), flush=True)


def _load(name):
    import torch

    return torch.load(RUNS / f"{name}.pt").double()


def pair_rows(k, d=0):
    """The k pool windows of draw d (draw 0: fit:physics-train's first k; d >= 100: its pairs chosen from the anchor)."""
    import torch

    if d == 0:
        return list(range(k))
    if d >= 100:
        return json.loads((ROOT / f"data/domains/physics-train/select-k{k}-d{d}.json").read_text())
    return torch.randperm(3000, generator=torch.Generator().manual_seed(d))[:k].tolist()


def fit_maps(k, d=0):
    """``{family: f}``, f mapping Walrus features [N, 10, 1408] to slots [N, 13, d]."""
    import torch
    import torch.nn.functional as F

    from prh.align import procrustes
    from platonic.maps import ridge

    A, T, C = _load("walrus-pool"), _load("slots-pool"), _load("slots-corpus")
    rows = torch.tensor(pair_rows(k, d))
    mu_g, mu_r = A[:, 0].mean(0), A[:, 1:].reshape(-1, A.shape[-1]).mean(0)  # unlabeled pool means
    sd_g, sd_r = A[:, 0].std(0) + 1e-6, A[:, 1:].reshape(-1, A.shape[-1]).std(0) + 1e-6
    mu_t = torch.cat([C[:, :4].mean(0), C[:, 4:].reshape(-1, C.shape[-1]).mean(0).expand(9, -1)])  # corpus means
    scale = torch.cat([(C[:, :4] - mu_t[:4]).norm(dim=-1).median(0).values,
                       (C[:, 4:] - mu_t[4]).norm(dim=-1).median().expand(9)])  # fmt: skip
    Xg, Xr = A[rows, 0], A[rows, 1:].reshape(-1, A.shape[-1])
    Tg = [T[rows, s] - mu_t[s] for s in range(4)]
    Tr = (T[rows, 4:] - mu_t[4]).reshape(-1, T.shape[-1])

    def rotation(a):
        g = torch.stack([(a[:, 0] - mu_g) @ procrustes(Xg - mu_g, Tg[s]) for s in range(4)], 1)
        R = procrustes(Xr - mu_r, Tr)
        r = (a[:, 1:] - mu_r) @ R
        return torch.cat([g, r], 1) + mu_t

    def ridge_map(a, gamma=1.0):
        g = torch.stack([ridge((Xg - mu_g) / sd_g, (a[:, 0] - mu_g) / sd_g, Tg[s], gamma) for s in range(4)], 1)
        r = ridge((Xr - mu_r) / sd_r, (a[:, 1:].reshape(-1, a.shape[-1]) - mu_r) / sd_r, Tr, gamma).view(len(a), 9, -1)
        return mu_t + F.normalize(torch.cat([g, r], 1), dim=-1) * scale[:, None]

    return {"rotation": rotation} | {f"ridge-g{g}": (lambda a, g=g: ridge_map(a, g)) for g in (0.1, 1.0, 10.0)}


def choose(k, d=0):
    """Per group of slots, the map family with the best validation cosine; returns names, composed map, cosines."""
    import torch
    import torch.nn.functional as F

    maps, A, T, C = fit_maps(k, d), _load("walrus-val"), _load("slots-val"), _load("slots-corpus")
    mu = C.mean(0)
    cos = {f: F.cosine_similarity(m(A) - mu, T - mu, dim=-1).mean(0) for f, m in maps.items()}  # per slot
    g = max(cos, key=lambda f: float(cos[f][:4].mean()))
    r = max(cos, key=lambda f: float(cos[f][4:].mean()))
    both = lambda a: torch.cat([maps[g](a)[:, :4], maps[r](a)[:, 4:]], 1)  # noqa: E731
    return f"global {g}, regions {r}", both, {f: [round(float(c[:4].mean()), 4), round(float(c[4:].mean()), 4)] for f, c in cos.items()}


def ours(name, ckpt, model, *ks):
    """Decoder answers from the mapped slots and from the oracle, prior, copy-nn and no-regions controls."""
    from platonic.runs import resolve

    ckpt, model = resolve(ckpt), resolve(model)
    import torch
    import torch.nn.functional as F

    from platonic.data import qa_prompt
    from prh import features
    from prh.models import load_decoder

    q = pd.concat([pd.read_parquet(OUT / f"{s}-qa.parquet") for s in ("val", "test")], ignore_index=True)
    dec = load_decoder(ckpt).to(features.DEVICE).eval()
    W = {s: _load(f"walrus-{s}") for s in ("val", "test")}
    S = {s: _load(f"slots-{s}") for s in ("val", "test")}
    C = _load("slots-corpus")

    def per_question(X):  # X: {split: [windows, 13, d]} -> [questions, 13, d]
        return torch.stack([X[s][r] for s, r in zip(q.split, q.row)])

    def run(z, tag, res):
        prompts = [qa_prompt(x) for x in q.question]
        preds = []
        with torch.no_grad():
            c = dec.condition(z.float().to(features.DEVICE))
            for i in range(0, len(q), 64):
                preds += dec.generate(c[i : i + 64], max_len=96, prompts=prompts[i : i + 64])
        res[tag] = {"preds": preds}
        print(name, tag, preds[:2], flush=True)

    RUNS.mkdir(parents=True, exist_ok=True)
    head = {"uid": q.uid.tolist()}
    f = RUNS / f"ours-{name}-k0-d0.json"
    if not f.exists():
        res = {}
        run(per_question(S), "oracle", res)
        run(C.mean(0).expand(len(q), -1, -1), "prior", res)
        f.write_text(json.dumps(head | res))
    for spec in ks:  # k (three draws at k = 10), or k:d
        k, _, dr = str(spec).partition(":")
        k = int(k)
        for d in [int(dr)] if dr else (0, 1, 2) if k == 10 else (0,):
            f = RUNS / f"ours-{name}-k{k}-d{d}.json"
            if f.exists():
                continue
            fam, mapped, cos = choose(k, d)
            res = {"chosen": fam, "val_cos": cos}
            z = per_question({s: mapped(W[s]) for s in W})
            run(z, "ours", res)
            if d:  # the controls on draw 0 only
                f.write_text(json.dumps(head | res))
                continue
            nr = z.clone()
            nr[:, 4:] = C[:, 4:].mean(0)
            run(nr, "no-regions", res)
            A, T = _load("walrus-pool"), _load("slots-pool")
            rows = torch.tensor(pair_rows(k, d))
            mu = A[:, 0].mean(0)
            near = {s: T[rows][(F.normalize(W[s][:, 0] - mu, dim=1) @ F.normalize(A[rows, 0] - mu, dim=1).T).argmax(1)] for s in W}
            run(per_question(near), "copy-nn", res)
            f.write_text(json.dumps(head | res))


def prompts(kind, *ks):
    """Chats for gpt-oss: the question alone, or after the nearest pair's description (nn) or the map's hypotheses."""
    import torch
    import torch.nn.functional as F

    from platonic.maps import topk_context

    q = pd.concat([pd.read_parquet(OUT / f"{s}-qa.parquet") for s in ("val", "test")], ignore_index=True)
    for spec in [0] if kind == "none" else ks:
        k, _, d = str(spec).partition(":")
        k, d = int(k), int(d or 0)
        ctx = [None] * len(q)
        rows = torch.tensor(pair_rows(k, d))
        if kind == "nn":
            A, P = _load("walrus-pool"), tab("pool")
            mu = A[:, 0].mean(0)
            near = {s: (F.normalize(_load(f"walrus-{s}")[:, 0] - mu, dim=1) @ F.normalize(A[rows, 0] - mu, dim=1).T).argmax(1) for s in ("val", "test")}
            ctx = [f"The expert description of the most similar labeled simulation window: {P.full.iloc[int(rows[near[s][r]])]}" for s, r in zip(q.split, q.row)]
        if kind == "topk":
            _, mapped, _ = choose(k, d)
            C, full = _load("slots-corpus"), tab("corpus").full.tolist()
            mu = C.mean(0)
            Cn = F.normalize(C - mu, dim=-1)
            hyp = {}
            for s in ("val", "test"):
                Z = F.normalize(mapped(_load(f"walrus-{s}")) - mu, dim=-1)
                sim = torch.einsum("nsd,msd->nm", Z.float(), Cn.float()) / Z.shape[1]
                top = sim.topk(50, dim=1).indices
                hyp[s] = []
                for row in top.tolist():
                    seen = []
                    for i in row:
                        if full[i] not in seen:
                            seen.append(full[i])
                        if len(seen) == 5:
                            break
                    hyp[s].append(topk_context([(t, 0) for t in seen]))
            ctx = [hyp[s][r] for s, r in zip(q.split, q.row)]
        if kind == "rand5":  # no-input control: five random corpus descriptions
            import numpy as np

            c = tab("corpus")
            rng = np.random.default_rng(d)
            pool = {key: list(dict.fromkeys(c.full.tolist())) for key in sorted(set(zip(q.split, q.row)))}
            pick = {key: [pool[key][i] for i in rng.choice(len(pool[key]), 5, replace=False)] for key in sorted(pool)}
            ctx = [topk_context([(t, 0) for t in pick[(s, r)]]) for s, r in zip(q.split, q.row)]
        chats = [[{"role": "user", "content": (f"{c}\n" if c else "") + f"Question about this {M}: {x}\n{ANSWER}"}]
                 for x, c in zip(q.question, ctx)]  # fmt: skip
        (RUNS / f"prompts-{kind}-k{k}{f'd{d}' if d else ''}.json").write_text(json.dumps(chats))
        print(kind, k, d, len(chats), "chats", flush=True)


def _answer_files():
    q = pd.concat([pd.read_parquet(OUT / f"{s}-qa.parquet") for s in ("val", "test")], ignore_index=True)
    return q, oqa.answer_files(RUNS, q, ROOT / "runs/domains/physdyn-oqa")


def judge():
    q, files = _answer_files()
    n = oqa.write_judging(RUNS / "judge", files, q, M)
    print(n, "judging files written to", RUNS / "judge", flush=True)


def table():
    """data/dynqa.csv: val and test scores per method, judge and kind, with bootstrap intervals by window."""
    q, _ = _answer_files()
    test = (q.split == "test").to_numpy()
    win = q.row.to_numpy()[test]  # bootstrap clusters
    means, judges = oqa.judged(RUNS / "judge", test)
    rows = [{"method": meth, **oqa.summary(mean, judges[meth], test, win,
                                           {f"test_{k}": np.nanmean(mean[test & (q.kind == k).to_numpy()]) * 10 for k in KINDS}),
             "source": "scripts/dynqa.py"} for meth, mean in means.items()]  # fmt: skip
    out = pd.DataFrame(rows)
    if out.empty:
        return print("no judged answers yet")
    out.to_csv(ROOT / "data/dynqa.csv", index=False)
    print(out.drop(columns="source").round(1).to_string(index=False))


def _png(paths, split):
    """Each window's VLM rendering."""
    src = "physics-img-train" if split == "train" else "physics-img"
    base = pd.read_parquet(ROOT / ("data/domains/physics-train/val.parquet" if split == "train" else f"data/domains/physics/{split}.parquet"))
    img = pd.read_parquet(ROOT / f"data/domains/{src}/{'val' if split == 'train' else split}.parquet")
    png = dict(zip(img.id, img.path))
    m = {p: png[i] for p, i in zip(base.path, base.id)}
    out = [m[p] for p in paths]
    assert all(Path(x).exists() for x in out), "a window without a rendering"
    return out


def vlmdata():
    """data/domains/physdyn-oqa/{val,test}.parquet: each evaluation question on its window's image."""
    out = ROOT / "data/domains/physdyn-oqa"
    out.mkdir(parents=True, exist_ok=True)
    for s in ("val", "test"):
        q = pd.read_parquet(OUT / f"{s}-qa.parquet")
        pd.DataFrame({"path": _png(q.path, s), "captions": [[r] for r in q.reference], "uid": q.uid, "question_id": range(len(q)),
                      "prompt": [f"Question about this {M}: {x}\n{ANSWER}" for x in q.question]}).to_parquet(out / f"{s}.parquet")  # fmt: skip
    (out.parent / "physdyn-oqa" / "modality.txt").write_text(M + "\n")
    print("VLM tables ->", out, flush=True)


def vlmtrain():
    """data/domains/physdyn-oqa-train/val.parquet: the first K_MAX pool pairs with their questions and answers."""
    from platonic.qa import parse

    p = tab("pool").iloc[:K_MAX]
    assert (p.order < 3000).all(), "a pair without a VLM rendering"
    outs = json.loads((RUNS / "gen-pairs-out.json").read_text())
    rows = [{"path": png, "captions": [a for _, a in qa], "prompts": [f"Question about this {M}: {x}\n{ANSWER}" for x, _ in qa]}
            for png, o in zip(_png(p.path, "train"), outs) if (qa := parse(o))]  # fmt: skip
    (ROOT / "data/domains/physdyn-oqa-train").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(ROOT / "data/domains/physdyn-oqa-train/val.parquet")
    print(len(rows), "pairs with questions", flush=True)


def matched(k=10, *draws):
    """data/domains/physdyn-oqa-train/matched-k<k>-d<d>.parquet: the k pairs of each draw (default 0, 1, 2) with their
    questions. Rerun after answering gen-pairs-m.json with scripts/llm_answer.py --full."""
    from platonic.qa import pair_questions

    p, k = tab("pool"), int(k)
    picks = {d: pair_rows(k, d) for d in map(int, draws or (0, 1, 2))}
    pos = sorted({x for ps in picks.values() for x in ps})
    qa, png = pair_questions(RUNS, {x: gen_chat(p.full.iloc[x]) for x in pos}), dict(zip(pos, _png(p.path.iloc[pos], "train")))
    for d, ps in picks.items():
        if all(x in qa for x in ps):
            pd.DataFrame([{"path": png[x], "captions": [a for _, a in qa[x]], "prompts": [f"Question about this {M}: {q}\n{ANSWER}" for q, _ in qa[x]],
                           "pair": p.path.iloc[x], "pos": x} for x in ps]).to_parquet(ROOT / f"data/domains/physdyn-oqa-train/matched-k{k}-d{d}.parquet")  # fmt: skip
        print(f"draw {d}:", "table written" if all(x in qa for x in ps) else "waiting for gpt-oss (gen-pairs-m.json)", flush=True)


if __name__ == "__main__":
    {f.__name__: f for f in (corpus, describe, gen, shard, unshard, collect, textfeats, walrus, ours, prompts, judge, table, vlmdata, vlmtrain, matched)}[sys.argv[1]](*sys.argv[2:])
