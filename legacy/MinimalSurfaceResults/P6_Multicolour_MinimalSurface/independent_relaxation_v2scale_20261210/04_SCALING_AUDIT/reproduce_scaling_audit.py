#!/usr/bin/env python3
"""Reproduce the P6 independent-relaxation scaling audit (10 Dec 2026).

Recomputes the radial spectral density of each independently relaxed 522^3 TIFF,
fits the peak with the beetle-specific model used for the tomography reference,
and derives the corrected cell size / voxel pitch:

    L_cell [um] = k_peak_geometry [rad per cell] / k_peak_tomography [rad/um]
    pitch [nm]  = 1000 * L_cell / 522

Usage:
    python reproduce_scaling_audit.py --campaign E:/Rocca/MinimalSurface/P6_IndependentEvolver_FourColour
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, tifffile, scipy.fft as sf
from scipy.optimize import curve_fit
from scipy.special import voigt_profile

TOMO = {  # fitted full-volume (Voxel126A) tomography peaks, fit_20261130_211220
    'DB': (19.198159109620462, 'voigt'),
    'DarkGreen': (28.443533399881996, 'gaussian'),
    'Turquoise': (26.275269804465868, 'lorentzian'),
    'Yellow': (20.084468042849213, 'lorentzian'),
}

def radial(vol, n):
    fx = np.fft.fftfreq(n) * n; fz = np.fft.rfftfreq(n) * n
    mult = np.where((fz == 0) | (fz == n / 2), 1.0, 2.0)
    r = np.sqrt(fx[:, None, None]**2 + fx[None, :, None]**2 + fz[None, None, :]**2)
    ib = np.rint(r).astype(np.int32); W = np.broadcast_to(mult[None, None, :], r.shape)
    cnt = np.bincount(ib.ravel(), weights=W.ravel())
    solid = (vol == 0).astype(np.float32)
    F = sf.rfftn(solid - solid.mean(), workers=-1)
    P = (F.real**2 + F.imag**2) / solid.size
    s = np.bincount(ib.ravel(), weights=(P * W).ravel()) / np.maximum(cnt, 1)
    return 2 * np.pi * np.arange(len(cnt)), s, cnt

def g(k, b0, b1, A, mu, s): return b0 + b1*k + A*np.exp(-0.5*((k-mu)/s)**2)
def l(k, b0, b1, A, mu, w): return b0 + b1*k + A*w**2/((k-mu)**2 + w**2)
def v(k, b0, b1, A, mu, s, w): return b0 + b1*k + A*voigt_profile(k-mu, abs(s), abs(w))

def fit(k, s, cnt, model, f=1.0):
    j = np.argmax(np.where((k > 20) & (k < 300), s, 0)); kp = k[j]
    sel = (k >= kp*(1-0.35*f)) & (k <= kp*(1+0.35*f)) & (cnt > 0)
    x, y = k[sel], s[sel]; sig = y.max() / np.sqrt(cnt[sel])
    fn, p0 = {'gaussian': (g, [0, 0, y.max(), kp, kp*.15]),
              'lorentzian': (l, [0, 0, y.max(), kp, kp*.15]),
              'voigt': (v, [0, 0, y.max()*kp*.3, kp, kp*.1, kp*.1])}[model]
    p, C = curve_fit(fn, x, y, p0=p0, sigma=sig, maxfev=40000)
    return p[3], np.sqrt(C[3, 3])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--campaign', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path(__file__).with_name('scaling_audit_reproduced.csv'))
    a = ap.parse_args(); rows = []
    for c, (kt, model) in TOMO.items():
        tif = a.campaign / c / 'volume522' / f'P6_G2_{c}_independent_relaxed_g522.tif'
        vol = tifffile.imread(tif); n = vol.shape[0]
        k, s, cnt = radial(vol, n)
        mu, se = fit(k, s, cnt, model)
        spread = max(abs(fit(k, s, cnt, model, f)[0] - mu) for f in (0.8, 1.2))
        L = mu / kt
        rows.append(dict(case=c, model=model, fitted_peak_rad_per_cell=mu, fit_se=se,
                         interval_spread=spread, tomo_peak_rad_per_um=kt,
                         corrected_cell_um=L, corrected_pitch_nm=1000*L/n))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)

if __name__ == '__main__':
    main()
