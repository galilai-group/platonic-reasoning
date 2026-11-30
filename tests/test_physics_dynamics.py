"""The per-window describer of a simulation (platonic/modalities/physics_dynamics.py) on synthetic windows."""

import json

import numpy as np
import pytest

from platonic.modalities import physics_dynamics as pdx

T, N = 4, 48


def window(tmp_path, x, fields, name="w"):
    path = tmp_path / f"{name}.npy"
    np.save(path, x.astype(np.float32))
    path.with_suffix(".json").write_text(json.dumps({"fields": fields}))
    return path


def vortex(cx, cy, s=0.08, amp=1.0):
    """Velocity ``[N, N, 2]`` of a Gaussian vortex at (cx, cy), in fractions of the domain."""
    x, y = np.meshgrid(np.linspace(0, 1, N), np.linspace(0, 1, N), indexing="ij")
    g = amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s**2))
    return np.stack([-(y - cy) * g, (x - cx) * g], -1)


def test_a_vortex_in_the_top_right_corner_is_said_to_be_there(tmp_path):
    v = np.stack([vortex(0.83, 0.83)] * T)  # [T, X, Y, 2]: velocity_x, velocity_y
    d = pdx.describe(window(tmp_path, v, [[], ["velocity"], []]), "shear_flow")
    assert int(np.argmax(d["numbers"]["level"])) == pdx.REGIONS.index("top-right")
    assert d["field"].startswith("The vortical activity is strongest in the top-right")
    assert d["regions"][pdx.REGIONS.index("top-right")].startswith("intense")
    assert d["regions"][pdx.REGIONS.index("bottom-left")].startswith("nearly quiet")
    assert "The pattern stays in place." in d["field"]  # the same field at every snapshot


def test_a_growing_vortex_grows_and_momentum_reads_as_velocity(tmp_path):
    rho = np.full((T, N, N, 1), 2.0)
    v = np.stack([vortex(0.17, 0.5, amp=1 + t) for t in range(T)])  # left, middle; four times stronger at the end
    x = np.concatenate([rho, rho * v], -1)  # density, momentum_x, momentum_y (Euler)
    d = pdx.describe(window(tmp_path, x, [["density"], ["momentum"], []]), "euler")
    assert int(np.argmax(d["numbers"]["level"])) == pdx.REGIONS.index("left")
    assert d["regions"][pdx.REGIONS.index("left")].endswith("growing")
    assert "grows by" in d["evolution"] and "kinetic energy rises" in d["evolution"]


@pytest.mark.parametrize("shift,word", [(6, "to the right"), (-6, "to the left")])
def test_a_pattern_translated_along_x_drifts_that_way(tmp_path, shift, word):
    rng = np.random.default_rng(0)
    b = rng.random((N, N))
    for _ in range(3):  # smooth it: a pattern with structure, not white noise
        b = (b + np.roll(b, 1, 0) + np.roll(b, 1, 1) + np.roll(b, -1, 0) + np.roll(b, -1, 1)) / 5
    x = np.stack([np.roll(b, round(shift * t / (T - 1)), 0) for t in range(T)])[..., None]  # Gray-Scott: species B
    d = pdx.describe(window(tmp_path, x, [["B"], [], []]), "gray_scott")
    assert d["numbers"]["drift"][0] == pytest.approx(shift / N)
    assert f"The pattern drifts {word} by about {abs(shift) / N:.0%} of the domain." in d["field"]


def test_unrelated_snapshots_reorganise(tmp_path):
    x = np.random.default_rng(1).random((T, N, N, 1))
    d = pdx.describe(window(tmp_path, x, [["B"], [], []]), "gray_scott")
    assert d["numbers"]["drift_peak"] < 0.15 and d["numbers"]["drift_still"] < 0.15
    assert "reorganises too fast" in d["field"]
