"""Build ``data/domains/physics`` from The Well, read over HTTP byte ranges.

    python -I build.py index [workers]   # one row per trajectory -> RAW/trajectories.parquet
    python -I build.py plan              # roles A/B/val/test, windows, texts -> RAW/manifest.parquet (private provenance record)
    python -I build.py fetch [workers]   # windows -> RAW/inputs/<id[:2]>/<id>.npy + .json; frame hashes -> RAW/hashes.parquet
    python -I build.py write             # the domain's parquets, stats.json, checks
    python -I build.py train             # data/domains/physics-train: the pool (half B) with its captions, for fit:physics-train:<k>

RAW = runs/domains_raw/physics. Files come from The Well's registry (``RAW/registry.yaml``); shear_flow is v2.0.
"""

import concurrent.futures
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from platonic.modalities import physics  # noqa: E402

RAW, OUT = ROOT / "runs/domains_raw/physics", ROOT / "data/domains/physics"
DATASETS = {"gray_scott": ["gray_scott_reaction_diffusion"], "active_matter": ["active_matter"],
            "rayleigh_benard": ["rayleigh_benard"], "shear_flow": ["shear_flow"],
            "turbulent_radiative_layer": ["turbulent_radiative_layer_2D"], "viscoelastic": ["viscoelastic_instability_v2"],
            "euler": ["euler_multi_quadrants_periodicBC", "euler_multi_quadrants_openBC"]}  # fmt: skip
SEED, T = 0, physics.WINDOW
N = {"B": 1200, "A": 3000}  # per system
TOTAL = {"val": 300, "test": 2000}  # split evenly over the systems
GAS = {"C3H8_16": "propane at 16 °C", "C2H6_15": "ethane at 15 °C", "CO2_20": "carbon dioxide at 20 °C",
       "H2O_20": "water vapour at 20 °C", "Dry_air_1000": "dry air at 1000 °C", "Dry_air_20": "dry air at 20 °C",
       "H2_100_Dry_air_-15": "hydrogen at 100 °C or dry air at -15 °C", "H2_-76": "hydrogen at -76 °C",
       "H2_-181": "hydrogen at -181 °C", "Ar_-180": "argon at -180 °C"}  # fmt: skip
VE = {"AH": ("SAR", None), "CAR": ("CAR", None), "EIT": ("EIT", None), "transtochaos_EIT_L": ("edge_EIT_laminar", "chaos"),
      "transtononchaos_EIT_L": ("edge_EIT_laminar", "laminar"), "transtochaos_EIT_SAR": ("edge_EIT_SAR", "chaos"),
      "transtononchaos_EIT_SAR": ("edge_EIT_SAR", "SAR")}  # fmt: skip


def _open(url):
    import fsspec
    import h5py

    fh = fsspec.filesystem("https").open(url, "rb", block_size=2 << 20)
    return fh, h5py.File(fh, "r")


def _g(v):  # undo float32 rounding
    return float(f"{float(v):.6g}")


def _params(system, dataset, name, attrs, scalars, j):
    p = {"system": system}
    if system == "gray_scott":
        p |= {"pattern": name.split("_")[4], "F": _g(attrs["F"]), "k": _g(attrs["k"])}
    elif system == "active_matter":
        p |= {"alpha": _g(attrs["alpha"]), "zeta": _g(attrs["zeta"])}
    elif system == "rayleigh_benard":
        p |= {"Rayleigh": _g(attrs["Rayleigh"]), "Prandtl": _g(attrs["Prandtl"])}
    elif system == "shear_flow":
        p |= {"Reynolds": _g(attrs["Reynolds"]), "Schmidt": _g(attrs["Schmidt"])}
        p |= {k: (int(v[j]) if k.startswith("n_") else _g(v[j])) for k, v in scalars.items()}  # width, n_shear, n_blobs
    elif system == "turbulent_radiative_layer":
        p |= {"tcool": _g(attrs["tcool"])}
    elif system == "viscoelastic":
        state, toward = VE[name.removeprefix("viscoelastic_instability_v2_").removesuffix(".hdf5")]
        p |= {"state": state, "toward": toward, "Re": _g(attrs["Re"]), "Wi": _g(attrs["Wi"]), "beta": _g(attrs["beta"])}
    elif system == "euler":
        gas = name.removesuffix(".hdf5").split("_gamma_")[1].split("_", 1)[1]
        p |= {"gamma": _g(attrs["gamma"]), "gas": GAS[gas], "boundary": "periodic" if "periodicBC" in dataset else "open"}
    return p


def _bcs(f):
    """[[lo, hi] per axis] with 0 wall, 1 open, 2 periodic, as the_well's ``WellDataset._padding_bcs``."""
    dims = list(f["dimensions"].attrs["spatial_dims"])
    out = [[1, 1] for _ in dims]
    for bc in f["boundary_conditions"].values():
        code = {"WALL": 0, "OPEN": 1, "PERIODIC": 2}[bc.attrs["bc_type"].upper()]
        mask, agg = bc["mask"][:], np.min if bc.attrs["bc_type"].upper() == "WALL" else np.max
        for d in bc.attrs["associated_dims"]:
            i = dims.index(d)
            out[i] = [code if agg(mask[0]) else out[i][0], code if agg(mask[-1]) else out[i][1]]
    return out


def _index_file(job):
    system, dataset, split, url = job
    for attempt in range(5):
        try:
            fh, f = _open(url)
            with fh, f:
                fields = [list(f[f"t{o}_fields"].attrs["field_names"]) for o in range(3)]
                first = f[f"t0_fields/{fields[0][0]}"]
                n_traj, n_steps, shape = first.shape[0], first.shape[1], first.shape[2:]
                attrs = dict(f.attrs)
                scalars = {k: v[()] for k, v in f["scalars"].items() if v.attrs.get("sample_varying")}
                name = url.rsplit("/", 1)[1]
                return [dict(system=system, dataset=dataset, split=split, url=url, file=name, traj=j, n_steps=int(n_steps),
                             shape=json.dumps([int(s) for s in shape]), fields=json.dumps(fields), bcs=json.dumps(_bcs(f)),
                             params=json.dumps(_params(system, dataset, name, attrs, scalars, j)))
                        for j in range(n_traj)]  # fmt: skip
        except Exception as e:  # noqa: BLE001  (flaky HTTP: retry)
            print("retry", url, repr(e), flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(url)


def index(workers=16):
    reg = yaml.safe_load(open(RAW / "registry.yaml"))
    jobs = [(s, d, sp, u) for s, ds in DATASETS.items() for d in ds for sp in ("train", "valid", "test") for u in sorted(reg[d][sp])]
    with concurrent.futures.ProcessPoolExecutor(int(workers)) as ex:  # h5py serialises threads
        rows = [r for rs in ex.map(_index_file, jobs) for r in rs]
    df = pd.DataFrame(rows)
    df.to_parquet(RAW / "trajectories.parquet")
    print(df.groupby(["system", "split"]).size().unstack(), flush=True)


def _cycle(trajs, n, rng, windows):
    """``n`` (trajectory, start) draws for one system and role, cycling over files and their trajectories."""
    files = {f: list(rng.permutation(g.index.to_numpy())) for f, g in trajs.groupby("file", sort=True)}
    starts = {}
    for i, r in trajs.iterrows():
        lo = max(1, math.ceil(0.1 * r.n_steps))  # skip the shared initial conditions
        starts[i] = list(rng.permutation(np.arange(lo, r.n_steps - T + 1))) if windows else [None] * n
    out, turn = [], {f: 0 for f in files}
    while len(out) < n and files:
        for f in list(files):
            if len(out) == n:
                break
            ts = files[f]
            while ts and not starts[ts[turn[f] % len(ts)]]:
                ts.pop(turn[f] % len(ts))
            if not ts:
                del files[f]
                continue
            i = ts[turn[f] % len(ts)]
            turn[f] += 1
            out.append((i, starts[i].pop()))
    return out


def plan():
    df = pd.read_parquet(RAW / "trajectories.parquet")
    rng = np.random.default_rng(SEED)
    df["role"] = df.split.map({"valid": "val", "test": "test"})
    for (s, f), g in df[df.split == "train"].groupby(["system", "file"], sort=True):  # halves A (text) / B (inputs)
        perm = rng.permutation(g.index.to_numpy())
        df.loc[perm[: len(g) // 2], "role"], df.loc[perm[len(g) // 2 :], "role"] = "A", "B"
    systems, rows = sorted(DATASETS), []
    for s in systems:
        for role in ("A", "B", "val", "test"):
            n = N.get(role) or TOTAL[role] // len(systems) + (systems.index(s) < TOTAL[role] % len(systems))
            for i, t0 in _cycle(df[(df.system == s) & (df.role == role)], n, rng, windows=role != "A"):
                r = df.loc[i]
                key = f"{r.url}|{r.traj}|{t0}|{T}" if role != "A" else None
                rows.append(dict(role=role, system=s, dataset=r.dataset, split=r.split, file=r.file, url=r.url, traj=int(r.traj),
                                 t0=None if t0 is None else int(t0), params=r["params"], shape=r["shape"], fields=r["fields"], bcs=r["bcs"],
                                 id=key and hashlib.sha1(key.encode()).hexdigest()[:16],
                                 template=int(rng.integers(4)), numstyle=int(rng.integers(3))))  # fmt: skip
    m = pd.DataFrame(rows)
    m["path"] = [str(RAW / "inputs" / i[:2] / f"{i}.npy") if isinstance(i, str) else None for i in m.id]
    m["text"] = [physics.describe(json.loads(p), k, st) for p, k, st in zip(m["params"], m["template"], m["numstyle"])]
    df.to_parquet(RAW / "trajectories.parquet")
    m.to_parquet(RAW / "manifest.parquet")
    print(m.groupby(["system", "role"]).size().unstack(), flush=True)


def _read(f, fields, j, t0, n):
    """``[n, H, W, C]`` float32 of trajectory ``j`` from step ``t0``."""
    out = []
    for o, names in enumerate(fields):
        for name in names:
            x = f[f"t{o}_fields/{name}"][j, t0 : t0 + n]
            out.append(x.reshape(*x.shape[:3], -1))
    return np.concatenate(out, -1).astype(np.float32)


def _fetch_file(job):
    url, windows, hashes = job
    for attempt in range(5):
        try:
            fh, f = _open(url)
            got, nbytes = [], 0
            with fh, f:
                for i, j, t0, fields, bcs in windows:
                    p = RAW / "inputs" / i[:2] / f"{i}.npy"
                    if p.exists() and p.with_suffix(".json").exists():
                        continue
                    x = _read(f, json.loads(fields), j, t0, T)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.with_suffix(".json").write_text(json.dumps({"fields": json.loads(fields), "bcs": json.loads(bcs)}))
                    tmp = p.with_suffix(".tmp.npy")
                    np.save(tmp, x)
                    tmp.rename(p)
                    nbytes += x.nbytes
                for j, t in hashes:  # fingerprint frames
                    fields0 = f["t0_fields"].attrs["field_names"][0]
                    x = f[f"t0_fields/{fields0}"][j, t]
                    got.append((url, j, hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()))
                    nbytes += x.nbytes
            return got, nbytes
        except Exception as e:  # noqa: BLE001
            print("retry", url, repr(e), flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(url)


def fetch(workers=24):
    m, df = pd.read_parquet(RAW / "manifest.parquet"), pd.read_parquet(RAW / "trajectories.parquet")
    used = df[df.role.notna()].merge(m[["url", "traj"]].drop_duplicates(), on=["url", "traj"])
    jobs = []
    for url, g in m[m.role != "A"].groupby("url"):
        h = used[used.url == url]
        jobs.append((url, [(i, int(j), int(t0), f, b) for i, j, t0, f, b in zip(g.id, g.traj, g.t0, g.fields, g.bcs)],
                     [(int(j), max(1, math.ceil(0.1 * n))) for j, n in zip(h.traj, h.n_steps)]))  # fmt: skip
    for url, h in used[~used.url.isin(m[m.role != "A"].url)].groupby("url"):  # files with text trajectories only
        jobs.append((url, [], [(int(j), max(1, math.ceil(0.1 * n))) for j, n in zip(h.traj, h.n_steps)]))
    jobs.sort(key=lambda j: -len(j[1]))
    t, total, hashes = time.time(), 0, []
    with concurrent.futures.ProcessPoolExecutor(int(workers)) as ex:
        for k, (got, nbytes) in enumerate(ex.map(_fetch_file, jobs)):
            hashes += got
            total += nbytes
            if k % 20 == 0:
                print(f"{k + 1}/{len(jobs)} files, {total / 1e9:.1f} GB, {total / 1e6 / (time.time() - t):.0f} MB/s", flush=True)
    pd.DataFrame(hashes, columns=["url", "traj", "md5"]).to_parquet(RAW / "hashes.parquet")
    print(f"done: {total / 1e9:.1f} GB read in {(time.time() - t) / 60:.1f} min", flush=True)


def write():
    m, df, h = (pd.read_parquet(RAW / f) for f in ("manifest.parquet", "trajectories.parquet", "hashes.parquet"))
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"window": T, "per_system_role": m.groupby(["system", "role"]).size().unstack().to_dict()}
    # trajectories and fingerprint frames are disjoint across roles
    roles = m.groupby(["url", "traj"]).role.nunique()
    assert roles.max() == 1, "a trajectory in two roles"
    h = h.merge(m[["url", "traj", "role"]].drop_duplicates(), on=["url", "traj"])
    clash = h.groupby("md5").role.nunique()
    stats["fingerprint_frames"] = {"trajectories": len(h), "distinct": int(h.md5.nunique()),
                                   "shared_across_roles": int((clash > 1).sum())}  # fmt: skip
    stats["fingerprint_shared_examples"] = h[h.md5.isin(clash[clash > 1].index)].head(20).to_dict("records")
    # every input loads with the expected shape
    bad, nbytes = [], 0
    w = m[m.path.notna()]
    for p, shape, fields in zip(w["path"], w["shape"], w["fields"]):
        x = np.load(p)
        side = json.loads(Path(p).with_suffix(".json").read_text())
        c = sum(len(fs) * 2**o for o, fs in enumerate(side["fields"]))
        if x.shape != (T, *json.loads(shape), c) or x.dtype != np.float32 or not np.isfinite(x).all() or side["fields"] != json.loads(fields):
            bad.append(p)
        nbytes += x.nbytes
    stats["inputs"] = {"n": int(m.path.notna().sum()), "bad": bad[:20], "n_bad": len(bad), "GB": nbytes / 1e9}
    assert not bad, bad[:5]
    caps = lambda g: [[physics.describe(json.loads(p), k, k % 3) for k in range(4)] for p in g.params]  # noqa: E731
    for role, name in (("val", "val"), ("test", "test")):
        g = m[m.role == role]
        g.assign(captions=caps(g))[["path", "captions", "params", "id"]].reset_index(drop=True).to_parquet(OUT / f"{name}.parquet")
    m[m.role == "B"][["path"]].reset_index(drop=True).to_parquet(OUT / "images.parquet")
    m[m.role == "A"][["text"]].reset_index(drop=True).to_parquet(OUT / "text.parquet")
    a = m[m.role == "A"]
    stats["text"] = {"rows": len(a), "distinct": int(a.text.nunique()),
                     "distinct_per_system": a.groupby("system").text.nunique().to_dict(),
                     "rows_equal_to_a_test_caption": int(a.text.isin({c for cs in caps(m[m.role == "test"]) for c in cs}).sum())}  # fmt: skip
    # the scorer parses every reference
    stats["scores_text"] = physics.physics_scores(zip(a.text, a.params))
    t = m[m.role == "test"]
    stats["scores_test_captions"] = physics.physics_scores([(c, p) for cs, p in zip(caps(t), t.params) for c in cs])
    stats["trajectories"] = {r: int(m[m.role == r].groupby(["url", "traj"]).ngroups) for r in ("A", "B", "val", "test")}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1, default=str))
    print(json.dumps({k: v for k, v in stats.items() if k != "fingerprint_shared_examples"}, indent=1, default=str), flush=True)


def train():
    """Write ``physics-train/val.parquet``: the pool windows with their 4 captions."""
    m, h = pd.read_parquet(RAW / "manifest.parquet"), pd.read_parquet(RAW / "hashes.parquet")
    b = m[m.role == "B"].reset_index(drop=True)
    assert b.path.tolist() == pd.read_parquet(OUT / "images.parquet").path.tolist()
    b["captions"] = [[physics.describe(json.loads(p), k, k % 3) for k in range(4)] for p in b.params]
    held = m[m.role.isin(["val", "test"])]
    keys = lambda d: set(zip(d.url, d.traj))  # noqa: E731
    fp = h.merge(m[["url", "traj", "role"]].drop_duplicates(), on=["url", "traj"])
    checks = {"rows": len(b), "trajectories": len(keys(b)), "trajectories_in_val_or_test": len(keys(b) & keys(held)),
              "fingerprints_shared_with_val_or_test": len(set(fp.md5[fp.role == "B"]) & set(fp.md5[fp.role.isin(["val", "test"])])),
              "scores": physics.physics_scores([(c, p) for cs, p in zip(b.captions, b.params) for c in cs])}  # fmt: skip
    assert checks["trajectories_in_val_or_test"] == 0 and checks["fingerprints_shared_with_val_or_test"] == 0
    assert checks["scores"]["system"] == 1 and checks["scores"]["params"] == 1
    out = ROOT / "data/domains/physics-train"
    out.mkdir(exist_ok=True)
    b[["path", "captions", "params", "id"]].to_parquet(out / "val.parquet", index=False)
    print(json.dumps(checks, indent=1), flush=True)


if __name__ == "__main__":
    {"index": index, "plan": plan, "fetch": fetch, "write": write, "train": train}[sys.argv[1]](*sys.argv[2:])
