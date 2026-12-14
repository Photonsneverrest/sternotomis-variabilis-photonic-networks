"""Reflectance spectrum -> CIE XYZ -> CIELAB, and CIEDE2000 differences.

CIE 1931 2-degree observer, illuminant D65 (colour-science), 380-780 nm at
1 nm via PCHIP interpolation; negative reflectance clipped to 0. Measured
microscope spectra are in percent relative to a white diffuser (divide by 100).
"""
from __future__ import annotations

import numpy as np
import colour
from scipy.interpolate import PchipInterpolator

CMFS = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]
ILL = colour.SDS_ILLUMINANTS["D65"]
WHITE = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"]
WL = np.arange(380, 781, 1.0)


def lab_of(w, r):
    """Return (Lab, sRGB in [0,1], R on the 1 nm grid)."""
    w = np.asarray(w, float); r = np.asarray(r, float)
    o = np.argsort(w); w = w[o]; r = r[o]
    m = np.isfinite(r)
    ri = PchipInterpolator(w[m], r[m], extrapolate=False)(WL)
    ri = np.clip(np.nan_to_num(ri, nan=0.0), 0, None)
    sd = colour.SpectralDistribution(dict(zip(WL, ri)))
    XYZ = colour.sd_to_XYZ(sd, CMFS, ILL) / 100
    Lab = colour.XYZ_to_Lab(XYZ, WHITE)
    rgb = np.clip(colour.XYZ_to_sRGB(XYZ), 0, 1)
    return Lab, rgb, ri


def de00(lab1, lab2) -> float:
    return float(colour.delta_E(np.asarray(lab1), np.asarray(lab2), method="CIE 2000"))


def band_mean(w, r, lo=400.0, hi=700.0) -> float:
    w = np.asarray(w); r = np.asarray(r)
    m = (w >= lo) & (w <= hi)
    o = np.argsort(w[m])
    return float(np.trapezoid(r[m][o], w[m][o]) / (hi - lo))
