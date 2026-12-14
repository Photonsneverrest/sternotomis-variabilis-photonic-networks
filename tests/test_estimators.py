"""Unit tests of the structural estimators on shapes with known answers."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svar import structure as st  # noqa: E402
from svar.colour import lab_of, de00  # noqa: E402


def _ball(r=30, n=90):
    g = np.indices((n, n, n)) - n // 2
    return (g ** 2).sum(0) <= r ** 2


def test_minkowski_ball():
    """Digitised ball, pitch 1 um: S = 4 pi r^2, M = 4 pi r, Euler = 1 (within 3 %)."""
    b = _ball(); r = 30; V = b.size
    m = st.minkowski(b, 1000.0)
    assert abs(m["S_V"] * V / (4 * np.pi * r ** 2) - 1) < 0.03
    assert abs(m["M_V"] * V / (4 * np.pi * r) - 1) < 0.03
    assert round(m["chi_V"] * V) == 1


def test_spectral_density_uncorrelated_voxels():
    """Uncorrelated voxels: chi_V(k) is flat and equals v_vox * phi1 * phi2 (Torquato 2018, Eqs. 34, 36)."""
    rng = np.random.default_rng(0)
    b = rng.random((64, 64, 64)) < 0.3
    k, c = st.spectral_density(b, 10.0)
    phi = b.mean(); vvox = (10.0 / 1000) ** 3
    sel = k > 5 * (k[1] - k[0])
    assert abs(np.mean(c[sel]) / (vvox * phi * (1 - phi)) - 1) < 0.02


def test_peak_position_of_lamellae():
    """Lamellae of period 20 voxels at 10 nm pitch: maximum of chi_V at k = 2 pi / 0.2 um (31.4 rad/um)."""
    z = np.arange(200)
    b = np.broadcast_to(((z // 10) % 2 == 0)[:, None, None], (200, 40, 40)).copy()
    k, c = st.spectral_density(b, 10.0)
    kmax = k[np.argmax(c)]; dk = k[1] - k[0]
    assert abs(kmax - 2 * np.pi / 0.2) <= dk


def test_colour_white_and_identity():
    w = np.arange(365, 951, 5.0)
    lab, _, _ = lab_of(w, np.ones_like(w))
    assert abs(lab[0] - 100) < 0.5 and abs(lab[1]) < 0.5 and abs(lab[2]) < 0.5
    assert de00(lab, lab) == 0.0
