"""What happens in one window of a physics simulation, region by region, in words, from its fields alone.

Activity is the vorticity magnitude (Gray-Scott: the gradient of species B) on a 3 x 3 grid of regions, x-major
with y up as the VLM renderings draw it."""

import json
from pathlib import Path

import numpy as np

#: regions, x-major (index = 3 * ix + iy), y up
REGIONS = ["bottom-left", "left", "top-left", "bottom", "center", "top", "bottom-right", "right", "top-right"]
#: (lower bound of a region's level, word), checked in order
LEVELS = [(1.6, "intense"), (1.15, "strong"), (0.85, "moderate"), (0.5, "weak"), (0.0, "nearly quiet")]
#: (lower bound of last / first, word)
TRENDS = [(1.1, "growing"), (0.9, "steady"), (0.0, "fading")]
WHAT = {"gray_scott": "pattern activity", "default": "vortical activity"}


def channels(meta):
    """Channel names of a window in The Well's flattened order."""
    names = []
    for order, fields in enumerate(meta["fields"]):
        for f in fields:
            names += [f] if order == 0 else [f"{f}_{c}" for c in (("x", "y") if order == 1 else ("xx", "xy", "yx", "yy"))]
    return names


def _velocity(x, names):
    if "velocity_x" in names:
        return x[..., names.index("velocity_x")], x[..., names.index("velocity_y")]
    if "momentum_x" in names:
        rho = np.maximum(x[..., names.index("density")], 1e-6)
        return x[..., names.index("momentum_x")] / rho, x[..., names.index("momentum_y")] / rho
    return None


def activity(x, names):
    """``[T, X, Y]`` activity of a window ``[T, X, Y, C]``, and its velocity (or None)."""
    v = _velocity(x, names)
    if v is None:  # Gray-Scott: edges of the B pattern
        b = x[..., names.index("B")]
        gx, gy = np.gradient(b, axis=1), np.gradient(b, axis=2)
        return np.hypot(gx, gy), None
    vx, vy = v
    return np.abs(np.gradient(vy, axis=1) - np.gradient(vx, axis=2)), v


def _word(table, value):
    return next(w for lo, w in table if value >= lo)


def _region_means(a):
    """``[T, 9]`` mean of ``a`` ``[T, X, Y]`` over each region, x-major."""
    T, X, Y = a.shape
    xs, ys = np.array_split(np.arange(X), 3), np.array_split(np.arange(Y), 3)
    return np.stack([a[:, ix][:, :, iy].mean((1, 2)) for ix in xs for iy in ys], 1)


def _drift(a0, a1):
    """Shift (dx, dy), in fractions of the domain, best mapping ``a0`` onto ``a1`` (phase correlation)."""
    f = np.fft.fft2(a0 - a0.mean()) * np.conj(np.fft.fft2(a1 - a1.mean()))
    r = np.fft.ifft2(f / (np.abs(f) + 1e-12)).real
    i, j = np.unravel_index(np.argmax(r), r.shape)
    dx, dy = -(i if i <= r.shape[0] // 2 else i - r.shape[0]), -(j if j <= r.shape[1] // 2 else j - r.shape[1])
    return dx / r.shape[0], dy / r.shape[1], float(r.max()), float(r[0, 0])  # the peak and the no-shift value


def _structures(a):
    from scipy import ndimage

    lab, n = ndimage.label(a > 2 * a.mean())
    if not n:
        return 0
    sizes = np.bincount(lab.ravel())[1:]
    return int((sizes >= max(4, 1e-4 * a.size)).sum())


def numbers(path):
    """Everything :func:`describe` says about the window at ``path``, as numbers."""
    x = np.load(path).astype(np.float64)
    names = channels(json.loads(Path(path).with_suffix(".json").read_text()))
    a, v = activity(x, names)
    r = _region_means(a)
    level, trend = r[-1] / max(a[-1].mean(), 1e-12), r[-1] / np.maximum(r[0], 1e-12)
    last = a[-1]
    prof_y, prof_x = last.mean(0), last.mean(1)  # along y and along x
    cv = lambda p: float(p.std() / max(p.mean(), 1e-12))  # noqa: E731
    flat = np.sort(last.ravel())[::-1]
    half = float(np.searchsorted(np.cumsum(flat), flat.sum() / 2) / flat.size)
    dx, dy, peak, still = _drift(a[0], a[-1])
    out = {"level": level.tolist(), "trend": trend.tolist(), "band_y": cv(prof_y), "band_x": cv(prof_x), "half_area": half,
           "structures": _structures(last), "activity_trend": float(a[-1].mean() / max(a[0].mean(), 1e-12)),
           "drift": [dx, dy], "drift_peak": peak, "drift_still": still}  # fmt: skip
    if v is not None:
        ke = (v[0] ** 2 + v[1] ** 2).mean((1, 2))
        out["energy_trend"] = float(ke[-1] / max(ke[0], 1e-12))
    return out


def _pct(r):
    return f"{abs(r - 1) * 100:.0f}%"


def describe(path, system, style=0):
    """Region phrases, whole-field paragraph and its parts, and the numbers of the window at ``path``."""
    n = numbers(path)
    what = WHAT.get(system, WHAT["default"])
    lv = [_word(LEVELS, v) for v in n["level"]]
    tr = [_word(TRENDS, v) for v in n["trend"]]
    regions = [f"{a} {what}, {t}" if style % 2 == 0 else f"{what} {a} and {t}" for a, t in zip(lv, tr)]
    order = np.argsort(n["level"])[::-1]
    top, calm = [REGIONS[i] for i in order[:2]], REGIONS[order[-1]]
    s = []
    s.append(f"The {what} is strongest in the {top[0]} and {top[1]} of the domain, and weakest in the {calm}."
             if style % 3 != 1 else f"Most of the {what} sits in the {top[0]}, then the {top[1]}; the {calm} is the calmest part.")
    by, bx = n["band_y"], n["band_x"]
    if max(by, bx) < 0.15:
        s.append("It is spread evenly, without a preferred direction.")
    elif by > 1.5 * bx:
        s.append("It is organised in horizontal bands (it varies mostly from bottom to top).")
    elif bx > 1.5 * by:
        s.append("It is organised in vertical columns (it varies mostly from left to right).")
    else:
        s.append("It is patchy, with no clear banding.")
    h = n["half_area"]
    s.append("Half of it is packed into " + (f"thin, localised structures covering {h:.0%} of the area." if h < 0.15 else
             f"{h:.0%} of the area: fairly localised." if h < 0.3 else f"{h:.0%} of the area: spread over much of the domain."))
    k = n["structures"]
    s.append("There is no distinct coherent structure." if k == 0 else "There is one distinct coherent structure." if k == 1 else
             f"There are about {k} distinct coherent structures." if k <= 30 else "It forms a fine-grained pattern of many small structures.")
    at = n["activity_trend"]
    trend = (f"Over the window the overall {what} grows by {_pct(at)}" if at > 1.03 else
             f"Over the window the overall {what} decays by {_pct(at)}" if at < 0.97 else f"Over the window the overall {what} stays steady")
    if "energy_trend" in n:
        et = n["energy_trend"]
        trend += (f", and the kinetic energy rises by {_pct(et)}." if et > 1.03 else
                  f", and the kinetic energy falls by {_pct(et)}." if et < 0.97 else ", and the kinetic energy is nearly constant.")
    else:
        trend += "."
    s.append(trend)
    pieces = {"organisation": f"{s[1]} {s[2]}", "structures": s[3]}
    grow = [REGIONS[i] for i, t in enumerate(tr) if t == "growing"]
    fade = [REGIONS[i] for i, t in enumerate(tr) if t == "fading"]
    if grow or fade:
        s.append(" ".join(([f"It builds up in the {', '.join(grow)}."] if grow else []) +
                          ([f"It fades in the {', '.join(fade)}."] if fade else [])))  # fmt: skip
    dx, dy = n["drift"]
    shift = max(abs(dx), abs(dy))
    if n["drift_peak"] >= 0.15 and n["drift_peak"] >= n["drift_still"] + 0.1 and 0.01 <= shift <= 0.45:  # a clear shift
        horiz = "right" if dx > 0 else "left"
        vert = "up" if dy > 0 else "down"
        d = (horiz if abs(dx) > 2 * abs(dy) else vert if abs(dy) > 2 * abs(dx) else f"{vert} and to the {horiz}")
        s.append(f"The pattern drifts {('to the ' + d) if d in ('left', 'right') else d} by about {max(abs(dx), abs(dy)):.0%} of the domain.")
    elif n["drift_still"] >= 0.15:
        s.append("The pattern stays in place.")
    else:
        s.append("The pattern reorganises too fast between snapshots to follow a single drift.")
    pieces["evolution"] = f"{trend} {s[-1]}"
    return {"regions": regions, "field": " ".join(s), **pieces, "numbers": n}
