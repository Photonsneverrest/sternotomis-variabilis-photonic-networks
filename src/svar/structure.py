"""Structural descriptors of digitised two-phase media.

Conventions follow S. Torquato, Phys. Rep. 745, 1 (2018):
phase 1 = solid (beetle material), phase 2 = void; spectral density
chi_V(k) = v_vox/N |FFT(I - phi_1)|^2 (Eq. 36 estimator); k in rad/um.

All functions take a boolean array ``b`` (True = solid) in z, y, x order and the
isotropic voxel pitch in nm.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import euler_number

# ----------------------------------------------------------------------------
# Spectral density
# ----------------------------------------------------------------------------

def spectral_density(b: np.ndarray, pitch_nm: float):
    """Radially averaged spectral density chi_V(k).

    Unwindowed FFT of the zero-mean indicator, shell width 2*pi/L_max, rfft
    multiplicity weights. Returns (k [rad/um], chi_V [um^3]).
    """
    f = b.astype(np.float32)
    f -= f.mean()
    F = np.fft.rfftn(f)
    P = (F.real ** 2 + F.imag ** 2).astype(np.float64)
    del F
    sh = b.shape
    d = pitch_nm / 1000.0
    L = np.array(sh) * d
    kz = 2 * np.pi * np.fft.fftfreq(sh[0], d=d)
    ky = 2 * np.pi * np.fft.fftfreq(sh[1], d=d)
    kx = 2 * np.pi * np.fft.rfftfreq(sh[2], d=d)
    K = np.sqrt(kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2)
    w = np.full(P.shape, 2.0)
    w[..., 0] = 1
    if sh[2] % 2 == 0:
        w[..., -1] = 1
    dk = 2 * np.pi / L.max()
    kmax = np.pi / d
    edges = np.arange(0, kmax, dk)
    idx = np.digitize(K.ravel(), edges)
    S = np.bincount(idx, weights=(P * w).ravel(), minlength=len(edges) + 1)
    C = np.bincount(idx, weights=w.ravel(), minlength=len(edges) + 1)
    vvox = d ** 3
    N = b.size
    with np.errstate(invalid="ignore", divide="ignore"):
        chi = S / C * vvox / N
    chi = chi[1:len(edges)]
    kc = (edges[:-1] + dk / 2)[: len(chi)]
    m = (C[1:len(edges)] > 0) & np.isfinite(chi)
    return kc[m], chi[m]


def peak_metrics(k: np.ndarray, c: np.ndarray, kmin: float = 8.0, kmax: float = 60.0):
    """Main peak k* of chi_V(k), its height and FWHM.

    k* from a Gaussian (log-parabola) fit to the points above 0.6 of the
    maximum of the 3-point-smoothed curve; FWHM from half-maximum crossings.
    """
    sel = (k > kmin) & (k < kmax)
    kk, cc = k[sel], c[sel]
    cs = np.convolve(cc, np.ones(3) / 3, "same")
    i = int(np.argmax(cs))
    lo = i
    while lo > 0 and cs[lo - 1] > 0.6 * cs[i]:
        lo -= 1
    hi = i
    while hi < len(cs) - 1 and cs[hi + 1] > 0.6 * cs[i]:
        hi += 1
    if hi - lo >= 2:
        p = np.polyfit(kk[lo:hi + 1], np.log(cc[lo:hi + 1]), 2)
        kp = -p[1] / (2 * p[0])
    else:
        kp = kk[i]
    half = cs[i] / 2
    l = i
    while l > 0 and cs[l] > half:
        l -= 1
    r = i
    while r < len(cs) - 1 and cs[r] > half:
        r += 1
    fw = (np.interp(half, [cs[r], cs[r - 1]], [kk[r], kk[r - 1]])
          - np.interp(half, [cs[l], cs[l + 1]], [kk[l], kk[l + 1]]))
    return float(kp), float(cs[i]), float(fw)

# ----------------------------------------------------------------------------
# Minkowski functionals
# ----------------------------------------------------------------------------

# 13 lattice directions with the isotropic weights of Lang, Ohser & Hilfer (2001)
W13 = [((1, 0, 0), 0.04577789), ((0, 1, 0), 0.04577789), ((0, 0, 1), 0.04577789),
       ((1, 1, 0), 0.03698062), ((1, -1, 0), 0.03698062), ((1, 0, 1), 0.03698062),
       ((1, 0, -1), 0.03698062), ((0, 1, 1), 0.03698062), ((0, 1, -1), 0.03698062),
       ((1, 1, 1), 0.03519563), ((1, 1, -1), 0.03519563), ((1, -1, 1), 0.03519563),
       ((1, -1, -1), 0.03519563)]


def _shifted_pair(b, d):
    sl1, sl2 = [], []
    for di, n in zip(d, b.shape):
        if di >= 0:
            sl1.append(slice(0, n - di)); sl2.append(slice(di, n))
        else:
            sl1.append(slice(-di, n)); sl2.append(slice(0, n + di))
    return b[tuple(sl1)], b[tuple(sl2)]


def minkowski(b: np.ndarray, pitch_nm: float) -> dict:
    """Volume fraction, specific surface S_V [1/um], integral mean curvature
    density M_V [1/um^2] and Euler characteristic density chi_V [1/um^3].

    S_V = 2 P_L over 13 directions; M_V = 2 pi chi_A from 2D Euler numbers
    (8-connectivity) of all planar sections in 3 orientations; chi_V from the
    3D Euler number (26-connected solid). No cleaning is applied here.
    """
    p = pitch_nm / 1000.0
    V = b.size * p ** 3
    PL = 0.0
    for d, w in W13:
        a1, a2 = _shifted_pair(b, d)
        n = np.count_nonzero(a1 != a2)
        L = a1.size * np.linalg.norm(d) * p
        PL += 2 * w * n / L
    SV = 2 * PL
    chiA = []
    for ax in range(3):
        tot = 0
        A = 0.0
        for i in range(b.shape[ax]):
            s = np.take(b, i, axis=ax)
            tot += euler_number(s, connectivity=2)
            A += s.size * p ** 2
        chiA.append(tot / A)
    MV = 2 * np.pi * float(np.mean(chiA))
    chiV = euler_number(b, connectivity=3) / V
    return dict(phi=float(b.mean()), S_V=SV, M_V=MV, chi_V=chiV, chiA_xyz=chiA)


def clean_islands(b: np.ndarray, minvox: int = 64) -> np.ndarray:
    """Remove isolated clusters smaller than ``minvox`` voxels of either phase
    (solid 26-connected, void 6-connected)."""
    out = b.copy()
    for phase in (True, False):
        lab, _ = ndi.label(out == phase, structure=np.ones((3, 3, 3)) if phase else None)
        sz = np.bincount(lab.ravel())
        small = np.where(sz < minvox)[0]
        small = small[small > 0]
        out[np.isin(lab, small)] = not phase
    return out


def connectivity_audit(b: np.ndarray, pitch_nm: float, ell_um: float, minvox: int = 64) -> dict:
    ls, ns = ndi.label(b, structure=np.ones((3, 3, 3)))
    lv, nv = ndi.label(~b)
    fs = np.bincount(ls.ravel())[1:].max() / b.sum()
    fv = np.bincount(lv.ravel())[1:].max() / (~b).sum()
    bc = clean_islands(b, minvox)
    p = pitch_nm / 1000.0
    V = b.size * p ** 3
    e = euler_number(bc, connectivity=3)
    return dict(n_solid_clusters=int(ns), n_void_clusters=int(nv), largest_solid_frac=float(fs),
                largest_void_frac=float(fv), phi_clean=float(bc.mean()), chi_V_ell3_clean=e / V * ell_um ** 3)
