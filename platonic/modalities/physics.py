"""Physics simulations of The Well in words: the Walrus anchor, text templates and scorer of ``data/domains/physics``.

An input is a window of :data:`WINDOW` snapshots, a ``.npy`` ``[T, H, W, C]`` of raw values with a ``.json`` sidecar
of field names and boundary conditions. Walrus (``runs/walrus_venv``) reads it as in its training code."""

import collections
import functools
import itertools
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

from prh import features

VENV = Path(__file__).resolve().parents[2] / "runs/walrus_venv"
REPO, REVISION = "polymathic-ai/walrus", "f8fd578e7d8a15d2e510d32d5952b9eddc37548c"
MODELS = {REPO}
WINDOW, LAYER = 4, -1

#: swept parameters: sweep values and bin scale (``abs``: sign ignored)
GRIDS = {
    "Rayleigh": ([1e6, 1e7, 1e8, 1e9, 1e10], "log"),
    "Prandtl": ([0.1, 0.2, 0.5, 1, 2, 5, 10], "log"),
    "Reynolds": ([1e4, 5e4, 1e5, 5e5], "log"),
    "Schmidt": ([0.1, 0.2, 0.5, 1, 2, 5, 10], "log"),
    "tcool": ([0.03, 0.06, 0.1, 0.18, 0.32, 0.56, 1.0, 1.78, 3.16], "log"),
    "alpha": ([1, 2, 3, 4, 5], "abs"),
    "zeta": ([1, 3, 5, 7, 9, 11, 13, 15, 17], "lin"),
    "gamma": ([1.13, 1.22, 1.3, 1.33, 1.365, 1.4, 1.404, 1.453, 1.597, 1.76], "lin"),
}
#: Gray-Scott (F, k) of each pattern (dataset card)
PATTERNS = {"gliders": (0.014, 0.054), "bubbles": (0.098, 0.057), "maze": (0.029, 0.057), "worms": (0.058, 0.065),
            "spirals": (0.018, 0.051), "spots": (0.03, 0.062)}  # fmt: skip
#: system -> (scored parameters, keywords)
SYSTEMS = {
    "gray_scott": (["pattern"], [r"gr[ae]y[- ]?scott", r"reaction[- ]diffusion"]),
    "active_matter": (["alpha", "zeta"], [r"active (?:matter|nematic|fluid|suspension|particle|rod|liquid)", r"micro-?swimmer",
                                          r"self-propelled"]),  # fmt: skip
    "rayleigh_benard": (["Rayleigh", "Prandtl"], [r"rayleigh[- ]b[eé]nard", r"b[eé]nard", r"rayleigh number", r"\bconvect(?:ion|ive)\b"]),
    "shear_flow": (["Reynolds", "Schmidt"], [r"shear(?:ed|ing)? (?:flow|layer)", r"schmidt number", r"kelvin[- ]helmholtz"]),
    "turbulent_radiative_layer": (["tcool"], [r"radiative", r"cooling time", r"t_?\{?cool", r"multiphase gas",
                                              r"interstellar|circumgalactic"]),  # fmt: skip
    "viscoelastic": (["state"], [r"visco-?elastic", r"polymer", r"elasto-?inertial", r"weissenberg"]),
    "euler": (["gamma", "boundary"], [r"\beuler\b", r"riemann problem", r"quadrant", r"compressible (?:inviscid )?(?:gas|flow)",
                                      r"inviscid gas", r"adiabatic index", r"ratio of specific heats", r"heat capacity ratio"]),  # fmt: skip
}
#: viscoelastic states and their words
STATES = {"EIT": "elasto-inertial turbulence (EIT), a chaotic state",
          "CAR": "the chaotic arrowhead regime (CAR), a chaotic state with a weak polymer arrowhead structure",
          "SAR": "the steady arrowhead regime (SAR), a simple periodic solution",
          "edge_EIT_laminar": "an edge state between the laminar state and elasto-inertial turbulence (EIT)",
          "edge_EIT_SAR": "an edge state between elasto-inertial turbulence (EIT) and the steady arrowhead regime (SAR)"}  # fmt: skip


def _num(v, style):
    """A number as text; from 1,000 on: style 0 ``5 × 10^4``, 1 ``5e4``, 2 ``50,000``."""
    if abs(v) < 1000:
        return f"{v:g}"
    e = math.floor(math.log10(abs(v)))
    m = round(v / 10**e, 3)
    return [f"10^{e}" if m == 1 else f"{m:g} × 10^{e}", f"{m:g}e{e}", f"{round(v):,}"][style]


def _diffuse(v, what):
    return {v < 1: f"{what} diffuses faster than momentum", v == 1: f"{what} and momentum diffuse at the same rate",
            v > 1: f"momentum diffuses faster than {what}"}[True]  # fmt: skip


def describe(p, k, style=0):
    """Template ``k`` (0-3) of system ``p["system"]`` filled with its parameters ``p``."""
    s, n = p["system"], functools.partial(_num, style=style)
    if s == "gray_scott":
        pat, F, kk = p["pattern"], p["F"], p["k"]
        look = {"gliders": "moving gliders", "bubbles": "bubbles", "maze": "a labyrinthine maze of stripes",
                "worms": "worm-like segments", "spirals": "rotating spirals", "spots": "stationary spots"}[pat]  # fmt: skip
        return [f"A Gray-Scott reaction-diffusion simulation of two chemical species A and B on a periodic square domain, with feed rate F = {F} and kill rate k = {kk}, which forms the {pat} pattern.",
                f"Two chemicals that react and diffuse following the Gray-Scott model (F = {F}, k = {kk}); at these feed and kill rates their concentrations organize into {look}.",
                f"Pattern formation in the Gray-Scott reaction-diffusion equations: the {pat} regime, with a feed rate of {F} and a kill rate of {kk}.",
                f"A snapshot of the Gray-Scott system, two chemical concentrations evolving by reaction and diffusion with periodic boundaries; the parameters F = {F} and k = {kk} give {look}."][k]  # fmt: skip
    if s == "active_matter":
        a, z = p["alpha"], p["zeta"]
        return [f"Active matter: a continuum kinetic model of rod-like active particles in a Stokes fluid, with active dipole strength α = {a:g} and alignment strength ζ = {z:g}.",
                f"A two-dimensional suspension of active rod-like particles in a periodic box, with dipole strength α = {a:g} and alignment strength ζ = {z:g}, showing concentration, velocity, orientation and strain-rate fields.",
                f"Simulation of biological active matter (microswimmers in a viscous fluid) with dipole strength {a:g} and alignment parameter {z:g}.",
                f"Rod-like active particles immersed in a Stokes fluid, where the active stress has dipole strength α = {a:g} and the particles align with strength ζ = {z:g}, in a periodic 10 by 10 domain."][k]  # fmt: skip
    if s == "rayleigh_benard":
        ra, pr = n(p["Rayleigh"]), p["Prandtl"]
        d = _diffuse(pr, "heat")
        return [f"Two-dimensional Rayleigh-Bénard convection: a horizontally periodic fluid layer heated from below and cooled from above, at Rayleigh number {ra} and Prandtl number {pr:g}.",
                f"Buoyancy-driven thermal convection between two horizontal walls (Rayleigh-Bénard setup) with Ra = {ra} and Pr = {pr:g}; {d}.",
                f"A Rayleigh-Bénard convection cell with Rayleigh number {ra} and Prandtl number {pr:g}, where warm fluid rises and cool fluid sinks.",
                f"Simulation of a fluid layer heated from below (Rayleigh-Bénard convection) at a Rayleigh number of {ra} and a Prandtl number of {pr:g}, so {d}."][k]  # fmt: skip
    if s == "shear_flow":
        re_, sc, ns = n(p["Reynolds"]), p["Schmidt"], p["n_shear"]
        d = _diffuse(sc, "the tracer")
        return [f"A two-dimensional periodic shear flow of an incompressible fluid carrying a passive tracer, at Reynolds number {re_} and Schmidt number {sc:g}, started from {ns} shear layers.",
                f"Incompressible Navier-Stokes shear flow in a doubly periodic box with Re = {re_} and Sc = {sc:g}; {d}.",
                f"Shearing layers of fluid sliding past each other and rolling up into vortices, with a dye-like tracer: Reynolds number {re_}, Schmidt number {sc:g}.",
                f"A periodic shear flow simulation (tracer, pressure and velocity fields) with {ns} initial shear layers at a Reynolds number of {re_} and a Schmidt number of {sc:g}."][k]  # fmt: skip
    if s == "turbulent_radiative_layer":
        t = p["tcool"]
        speed = "fast cooling" if t <= 0.1 else "intermediate cooling" if t <= 0.56 else "slow cooling"
        return [f"A two-dimensional turbulent radiative mixing layer: hot dilute gas moving over cold dense gas, where turbulent mixing creates intermediate-temperature gas that cools radiatively, with cooling time t_cool = {t:g}.",
                f"Astrophysical multiphase gas with radiative cooling: a turbulent layer between a hot and a cold phase with a cooling time of {t:g} ({speed}).",
                f"Turbulent radiative layer simulation of interstellar or circumgalactic gas, with density, pressure and velocity fields and a cooling time of {t:g}.",
                f"Hot and cold gas in relative motion become turbulent and mix, and the mixed gas radiates its energy away; this turbulent radiative layer has t_cool = {t:g}, i.e. {speed}."][k]  # fmt: skip
    if s == "viscoelastic":
        st = STATES[p["state"]] + ({"chaos": ", leaving it toward chaos", "laminar": ", leaving it toward the laminar state",
                                    "SAR": ", leaving it toward the steady arrowhead"}[p["toward"]] if p.get("toward") else "")  # fmt: skip
        return [f"Viscoelastic channel flow of a dilute polymer solution (Re = 1000, Wi = 50, viscosity ratio β = 0.9) in {st}.",
                f"A two-dimensional polymer-laden channel flow between no-slip walls at Reynolds number 1000 and Weissenberg number 50, observed in {st}.",
                f"Multistable viscoelastic flow in a 2D channel; this trajectory is in {st}.",
                f"A viscoelastic polymer fluid in a periodic channel, with pressure, velocity and polymer conformation tensor fields; the flow is in {st}."][k]  # fmt: skip
    if s == "euler":
        g, gas, bc = p["gamma"], p["gas"], p["boundary"]
        walls = "periodic boundaries" if bc == "periodic" else "open outflow boundaries"
        return [f"Compressible Euler equations for an inviscid gas: a two-dimensional four-quadrant Riemann problem with adiabatic index γ = {g:g} ({gas}) and {walls}.",
                f"Shocks and contact waves from piecewise-constant initial states in four quadrants (Euler gas dynamics), for a gas with ratio of specific heats {g:g}, like {gas}, on a domain with {walls}.",
                f"Inviscid compressible gas dynamics (Euler equations) in a square box with {walls}: interacting waves from a multi-quadrant Riemann problem, heat capacity ratio γ = {g:g}.",
                f"A Riemann problem for the 2D Euler equations of a compressible gas with γ = {g:g}, corresponding to {gas}; the boundaries are {bc}."][k]  # fmt: skip
    raise KeyError(s)


_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?"
_VALUE = re.compile(rf"(?:({_NUM})\s*(?:x|×|\*|·)\s*)?10\s*(?:\^|\*\*)\s*\(?([-+]?\d+)\)?|({_NUM})(?:\s*(thousand|million|billion)\b)?")
_FILL = r"(?:[\s=≈~:≃(),]|\b(?:of|is|was|at|equal|equals|to|set|about|around|approximately|roughly|near|close|order|on|the|value|a|an|number)\b)*"
#: parameter -> (names, symbols) regexes
ALIASES = {
    "Rayleigh": (r"rayleigh numbers?", r"ra"),
    "Prandtl": (r"prandtl numbers?", r"pr"),
    "Reynolds": (r"reynolds numbers?", r"re"),
    "Schmidt": (r"schmidt numbers?", r"sc"),
    "tcool": (r"cooling times?", r"t_?\{?cool\}?|τ_?cool"),
    "alpha": (r"(?:active )?dipole strength|activity", r"α|alpha"),
    "zeta": (r"alignment (?:strength|parameter)", r"ζ|zeta"),
    "gamma": (r"adiabatic (?:index|exponent)|ratio of specific heats|(?:specific )?heat capacity ratio|specific heat ratio", r"γ|gamma"),
    "F": (r"feed rate", r"f"),
    "k": (r"kill rate", r"k"),
}
#: gases and their adiabatic index
GASES = {r"\bargon\b": 1.76, r"\bpropane\b": 1.13, r"\bethane\b": 1.22, r"carbon dioxide|\bco2\b": 1.3, r"water vapou?r|\bsteam\b|\bh2o\b": 1.33}


def _norm(text):
    t = text.lower().replace("−", "-").replace("–", "-")
    t = re.sub(r"10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)", lambda m: "10^" + m.group(1).translate(_SUP), t)
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)  # thousands separators


def _value(t, pos):
    m = _VALUE.match(t, pos)
    if not m:
        return None
    if m.group(2) is not None:
        return float(m.group(1) or 1) * 10 ** int(m.group(2))
    return float(m.group(3)) * {None: 1, "thousand": 1e3, "million": 1e6, "billion": 1e9}[m.group(4)]


def _number(t, param):
    """The first value written after one of the parameter's names or symbols."""
    names, sym = ALIASES[param]
    pat = rf"(?:{names})(?:\s*\(?(?:{sym})\)?)?{_FILL}|(?<![a-z0-9])(?:{sym})\)?\s*(?:=|≈|~|≃|:|\bof\b|\bis\b)\s*"
    for m in re.finditer(pat, t):
        v = _value(t, m.end())
        if v is not None:
            return v
    return None


def bin_of(param, v):
    """The sweep value whose bin holds ``v``, or None."""
    if v is None:
        return None
    grid, scale = GRIDS[param]
    f = math.log10 if scale == "log" else abs if scale == "abs" else float
    if scale == "log" and v <= 0:
        return None
    x, g = f(v), [f(u) for u in grid]
    i = min(range(len(g)), key=lambda j: abs(g[j] - x))
    step = (g[1] - g[0]) if i == 0 else (g[-1] - g[-2]) if i == len(g) - 1 else 0
    return grid[i] if not step or abs(x - g[i]) <= step / 2 else None


def _first(t, words):
    """The key of ``words`` whose regex occurs first in ``t``, or None."""
    hits = [(m.start(), k) for k, w in words.items() if (m := re.search(w, t))]
    return min(hits)[1] if hits else None


def parse(text):
    """System (first keyword) and parameter bins (first value after a name or symbol) read from free text.

    Gas names give gamma, pattern names or (F, k) the Gray-Scott pattern; a parameter not read is wrong."""
    t = _norm(text)
    out = {"system": _first(t, {s: "|".join(w) for s, (_, w) in SYSTEMS.items()})}
    for p in GRIDS:
        out[p] = bin_of(p, _number(t, p))
    if out["gamma"] is None:
        out["gamma"] = _first(t, {g: w for w, g in GASES.items()})
    pat = _first(t, {"gliders": r"glider", "bubbles": r"bubble", "maze": r"maze|labyrinth", "worms": r"\bworm",
                     "spirals": r"spiral", "spots": r"\bspot"})  # fmt: skip
    F, k = _number(t, "F"), _number(t, "k")
    if pat is None and F is not None and k is not None:
        pat = min(PATTERNS, key=lambda q: math.hypot(PATTERNS[q][0] - F, PATTERNS[q][1] - k))
    out["pattern"] = pat
    if re.search(r"\bedge\b", t):
        out["state"] = "edge_EIT_laminar" if "laminar" in t else "edge_EIT_SAR" if re.search(r"arrowhead", t) or re.search(r"\bSAR\b", text) else None
    elif "chaotic arrowhead" in t or re.search(r"\bCAR\b", text):
        out["state"] = "CAR"
    elif "arrowhead" in t or re.search(r"\bSAR\b", text):
        out["state"] = "SAR"
    elif re.search(r"elasto-?inertial turbulence", t) or re.search(r"\bEIT\b", text):
        out["state"] = "EIT"
    else:
        out["state"] = None
    out["boundary"] = _first(t, {"periodic": r"periodic", "open": r"\bopen\b|outflow|extrapolat|transmissive|non-?reflecting|absorbing|zero[- ]gradient"})
    return out


def physics_scores(rows):
    """Accuracy of the system and of each parameter bin over ``(text, reference params)`` rows; ``params``: mean."""
    hits = collections.defaultdict(list)
    for text, ref in rows:
        ref = json.loads(ref) if isinstance(ref, str) else ref
        got, s = parse(text), ref["system"]
        hits["system"].append(got["system"] == s)
        for p in SYSTEMS[s][0]:
            hits[f"{s}/{p}"].append(got[p] is not None and got[p] == (bin_of(p, ref[p]) if p in GRIDS else ref[p]))
    out = {"n": len(hits["system"])} | {k: float(np.mean(v)) for k, v in hits.items()}
    out["params"] = float(np.mean([v for k, v in out.items() if "/" in k]))
    return out


@functools.cache
def _net():
    """Walrus, its field ids and its normaliser."""
    site = str(next(VENV.glob("lib/python*/site-packages"), ""))  # the isolated venv, if any
    if site and site not in sys.path:
        sys.path.append(site)
    import safetensors.torch
    from huggingface_hub import hf_hub_download
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(hf_hub_download(REPO, "extended_config.yaml", revision=REVISION))
    index = dict(cfg.data.field_index_map_override)
    cfg.model.gradient_checkpointing_freq = 0  # no activation checkpointing
    net = instantiate(cfg.model, n_states=max(index.values()) + 1)
    net.load_state_dict(safetensors.torch.load_file(hf_hub_download(REPO, "walrus.safetensors", revision=REVISION)))
    return net.eval().to(features.DEVICE), index, instantiate(cfg.trainer.revin)()


def _inflate(path):
    """A window as Walrus's 3D input ``[T, H, W, 1, C]``, its field names and boundary conditions."""
    x, meta = np.load(path), json.loads(Path(path).with_suffix(".json").read_text())
    zero, chans, names, c = np.zeros_like(x[..., 0]), [], [], 0
    for order, fields in enumerate(meta["fields"]):
        for f in fields:
            for comp in ["".join(a) for a in itertools.product("xyz", repeat=order)]:
                names.append(f"{f}_{comp}" if comp else f)
                chans.append(zero if "z" in comp else x[..., c])
                c += "z" not in comp
    assert c == x.shape[-1], (path, c, x.shape)
    return np.stack(chans, -1)[:, :, :, None], names, meta["bcs"] + [[2, 2]]


def _batch(paths):  # in loader workers
    items = [_inflate(p) for p in paths]
    return torch.from_numpy(np.stack([i[0] for i in items])), items[0][1], items[0][2]


class _Stop(Exception):
    pass


@torch.no_grad()
def embed(name, paths, batch=16, workers=None, grid=0):
    """``[N, 1408]`` Walrus features of windows: mean token of block :data:`LAYER` (``:<k>``: block k), last step.

    ``grid=G``: ``[N, 1 + G * G, 1408]``, the mean token then those of G x G regions, x-major (y up)."""
    net, index, revin = _net()
    from the_well.data.datasets import WellMetadata  # after _net(): the venv

    layer = int(name.split(":")[1]) if ":" in name else LAYER
    torch.backends.cuda.enable_cudnn_sdp(False)  # cuDNN SDPA fails on some GPUs
    workers = min(8, len(os.sched_getaffinity(0))) if workers is None else workers
    groups = collections.defaultdict(list)  # batch by shape, fields and BCs
    for i, p in enumerate(paths):
        groups[(np.load(p, mmap_mode="r").shape, Path(p).with_suffix(".json").read_text())].append(i)
    out, feats = [None] * len(paths), []

    def hook(module, args, output):  # output[0]: [T, B, C, h, w, d]
        o = output[0][-1].float()
        if grid:  # [B, C, G, G] region means -> [B, 1 + G * G, C]
            cells = torch.nn.functional.adaptive_avg_pool2d(o.mean(4), grid).flatten(2).transpose(1, 2)
            feats.append(torch.cat([o.mean((2, 3, 4))[:, None], cells], 1).cpu())
        else:
            feats.append(o.mean((2, 3, 4)).cpu())
        raise _Stop

    handle, precision = net.blocks[layer].register_forward_hook(hook), torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for (shape, _), idx in groups.items():
            loader = torch.utils.data.DataLoader([paths[i] for i in idx], batch, num_workers=workers, collate_fn=_batch)
            for x, names, bcs in loader:
                ids = torch.tensor([index[f] for f in names], device=features.DEVICE)
                meta = WellMetadata("physics", 3, tuple(x.shape[2:5]), [], [], {0: names}, {0: [], 1: [], 2: []}, [], 0, [], [])
                x = x.to(features.DEVICE).permute(1, 0, 5, 2, 3, 4)  # [T, B, C, H, W, 1], channels first
                x = revin.normalize_stdmean(x, revin.compute_stats(x, meta, epsilon=1e-5))
                state = np.random.get_state()
                with torch.random.fork_rng(devices=[features.DEVICE] if torch.cuda.is_available() else []):
                    torch.manual_seed(0)
                    np.random.seed(0)
                    try:
                        net(x, ids, [bcs] * x.shape[1], metadata=meta)
                    except _Stop:
                        pass
                    finally:
                        np.random.set_state(state)
            for i, f in zip(idx, torch.cat(feats)):
                out[i] = f
            feats.clear()
    finally:
        handle.remove()
        torch.set_float32_matmul_precision(precision)
    return torch.stack(out)
