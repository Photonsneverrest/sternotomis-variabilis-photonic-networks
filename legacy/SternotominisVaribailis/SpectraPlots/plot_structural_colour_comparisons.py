#!/usr/bin/env python3
"""General comparison plotting for S. variabilis structural-colour datasets.

Creates publication/PowerPoint-ready plots and exports the exact plotted data
(CSV) plus complete provenance/settings (JSON). The four supported presets are:
  saxs-measured-q       SAXS vs measured reflectance, both against q
  tomography-mrj       tomography FDTD vs inverse-MRJ FDTD, against wavelength or q
  spectral-density     tomography vs inverse-MRJ spectral density, against q
  skeleton-tomography  skeleton vs tomography FDTD, against wavelength or q
  overview-2x4         top: MRJ vs tomography FDTD; bottom: MRJ vs tomography SD

Panel order: Blue, Green, Yellow, Orange.
"""
from __future__ import annotations
import argparse
import json
import math
import re
import sys
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

ROOT = Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
DEFAULT_OUTPUT = ROOT / r"SternotominisVaribailis\SpectraPlots"
SAXS_DIR = ROOT / r"SternotominisVaribailis\ViolaB_Measurements\SAXS"

ORDER = ["DarkGreen", "Turquoise", "Yellow", "DB"]
DISPLAY = {"DB": "Orange", "DarkGreen": "Blue", "Turquoise": "Green", "Yellow": "Yellow"}
COLORS = {"DB": "#C47429", "DarkGreen": "#36808A", "Turquoise": "#9BD4B0", "Yellow": "#E5B700"}
IDS = {
    "DB": ("00400", "norm_cavehv", "00021"),
    "DarkGreen": ("00394", "norm_cavehv", "00010"),
    "Turquoise": ("00404", "norm_cavehv", "00009"),
    "Yellow": ("00406", "norm_cavehv", "00001"),
}

NEFF_REL = {
    "DB": r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\DB_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv",
    "DarkGreen": r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\DG_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv",
    "Turquoise": r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\T_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv",
    "Yellow": r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\Y_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv",
}
MEASURED = {
    "DB": ROOT / r"SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\orange_100x_average_std.csv",
    "DarkGreen": ROOT / r"SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\darkgreen_100x_average_std.csv",
    "Turquoise": ROOT / r"SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\turquoise_100x_average_std.csv",
    "Yellow": ROOT / r"SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\yellow_100x_average_std.csv",
}
TOMO_FDTD = {
    "DB": ROOT / r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\DB_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv",
    "DarkGreen": ROOT / r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\DG_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv",
    "Turquoise": ROOT / r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\T_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv",
    "Yellow": ROOT / r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\Y_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv",
}
SKELETON_FDTD = {
    "DB": ROOT / r"FDTD_Reciprocal_NA\SVariabilis_Skeletons_gscale_126\DB_skeleton_air_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv",
    "DarkGreen": ROOT / r"FDTD_Reciprocal_NA\SVariabilis_Skeletons_gscale_126\DG_skeleton_air_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv",
    "Turquoise": ROOT / r"FDTD_Reciprocal_NA\SVariabilis_Skeletons_gscale_126\T_skeleton_air_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv",
    "Yellow": ROOT / r"FDTD_Reciprocal_NA\SVariabilis_Skeletons_gscale_126\Y_skeleton_air_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv",
}
TOMO_SD = {s: ROOT / rf"SternotominisVaribailis\SpectralDensity_Results\Voxel126A\{s}\spectral_density_radial.csv" for s in ORDER}
MRJ_SD = {s: ROOT / rf"MRJ_inverse_four_beetles_comparative_summary\SpectralDensities\{DISPLAY[s]}\unit_cell\spectral_density.csv" for s in ORDER}
MRJ_FDTD = {
    "DB": ROOT / r"MRJ_inverse_DB_jammed_idx0000\FDTD_results\MRJ_inverse_jammed_idx0000_DB_yp1_d25_t20\processed\spectra.csv",
    "DarkGreen": ROOT / r"MRJ_inverse_other_beetles_idx0000\DarkGreen\FDTD_results\MRJ_inverse_jammed_idx0000_DarkGreen_yp1_d25_t20\processed\spectra.csv",
    "Turquoise": ROOT / r"MRJ_inverse_other_beetles_idx0000\Turquoise\FDTD_results\MRJ_inverse_jammed_idx0000_Turquoise_yp1_d25_t20\processed\spectra.csv",
    "Yellow": ROOT / r"MRJ_inverse_other_beetles_idx0000\Yellow\FDTD_results\MRJ_inverse_jammed_idx0000_Yellow_yp1_d25_t20\processed\spectra.csv",
}


SHU4000_FDTD = {
    "DB": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_PRI~1\FDTD_P~1\SHU400~2\07_FDT~1\ORANGE~1\ORANGE~2\PROCES~1\spectra.csv"),
    "DarkGreen": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Periodic_UnitCells\SHU4000_Multicolour_Corrected\07_FDTD_RESULTS\selected_multicolour_20261202_111636\Blue_cfg0000_sphere_air_yp1_d20_t20\processed\spectra.csv"),
    "Turquoise": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Periodic_UnitCells\SHU4000_Multicolour_Corrected\07_FDTD_RESULTS\selected_multicolour_20261202_111636\Green_cfg0000_sphere_air_yp1_d20_t20\processed\spectra.csv"),
    "Yellow": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Periodic_UnitCells\SHU4000_Multicolour_Corrected\07_FDTD_RESULTS\selected_multicolour_20261202_111636\Yellow_cfg0000_sphere_air_yp1_d20_t20\processed\spectra.csv"),
}


def parser():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("preset", choices=("saxs-measured-q", "tomography-mrj", "tomography-mrj-shu", "spectral-density", "skeleton-tomography", "overview-2x4", "all"))
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--x-axis", choices=("lambda", "q"), default=None, help="For reflectance presets. Defaults: lambda except SAXS and overview q.")
    p.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--norm-min", type=float, default=None)
    p.add_argument("--norm-max", type=float, default=None)
    p.add_argument("--x-min", type=float, default=None)
    p.add_argument("--x-max", type=float, default=None)
    p.add_argument("--y-min", type=float, default=0.0)
    p.add_argument("--y-max", type=float, default=None)
    p.add_argument("--panel-y-limits", default=None, help='Semicolon-separated limits in Blue,Green,Yellow,Orange order, e.g. "0,1.1;0,1.2;0,1.1;0,1.3"')
    p.add_argument("--figure-width", type=float, default=None)
    p.add_argument("--figure-height", type=float, default=None)
    p.add_argument("--line-width", type=float, default=3.0)
    p.add_argument("--font-size", type=float, default=13.0)
    p.add_argument("--legend-size", type=float, default=11.0)
    p.add_argument("--dpi", type=int, default=400)
    p.add_argument("--show-measured-std", action="store_true")
    p.add_argument("--strict-missing", action="store_true", help="Fail instead of skipping pending SHU4000 files.")
    p.add_argument("--title", default=None)
    return p


def read_csv(path):
    path = Path(path)
    if not path.is_file(): raise FileNotFoundError(path)
    return pd.read_csv(path, encoding="utf-8-sig", comment="#")


def numeric_table(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        vals = []
        for token in line.replace(",", " ").replace(";", " ").split():
            try: vals.append(float(token))
            except ValueError: pass
        if len(vals) >= 2: rows.append(vals)
    if not rows: raise ValueError(f"No numeric columns in {path}")
    n = min(map(len, rows)); return np.asarray([r[:n] for r in rows], float)


def clean(x, y, err=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    err = None if err is None else np.asarray(err, float)[ok]
    order = np.argsort(x)
    x, y = x[order], y[order]
    err = None if err is None else err[order]
    unique, idx = np.unique(x, return_index=True)
    return unique, y[idx], None if err is None else err[idx]


def find_col(columns, exact=(), contains=(), excludes=()):
    for name in exact:
        if name in columns: return name
    for col in columns:
        low = col.lower()
        if all(s.lower() in low for s in contains) and not any(s.lower() in low for s in excludes): return col
    return None


def reflectance_csv(path, measured=False):
    d = read_csv(path); cols = list(d.columns)
    wcol = find_col(cols, exact=("wavelength_nm", "wavelength"), contains=("wavelength",)) or cols[0]
    if measured:
        rcol = find_col(cols, exact=("mean_reflectance",), contains=("mean",), excludes=("std", "sd", "error"))
        ecol = find_col(cols, exact=("std_reflectance",), contains=("std",))
    else:
        rcol = find_col(cols, exact=("r_na_unpolarized", "R_unpolarized", "R", "reflectance"), contains=("reflect",))
        ecol = None
    if rcol is None: raise KeyError(f"Cannot identify reflectance in {path}; columns={cols}")
    w = pd.to_numeric(d[wcol], errors="coerce").to_numpy(float)
    r = pd.to_numeric(d[rcol], errors="coerce").to_numpy(float)
    e = None if ecol is None else np.abs(pd.to_numeric(d[ecol], errors="coerce").to_numpy(float))
    finite = r[np.isfinite(r)]
    if finite.size and np.nanmedian(np.abs(finite)) > 1.5:
        r /= 100.0
        if e is not None: e /= 100.0
    w, r, e = clean(w, r, e)
    return {"x": w, "y": r, "err": e, "path": str(Path(path).resolve()), "x_unit": "nm"}


def neff(sample):
    d = read_csv(ROOT / NEFF_REL[sample])
    wcol = find_col(d.columns, exact=("wavelength_nm",), contains=("wavelength",))
    ncol = find_col(d.columns, exact=("n_eff_bruggeman",), contains=("n_eff",))
    if wcol is None or ncol is None: raise KeyError(f"Missing wavelength/n_eff in {ROOT / NEFF_REL[sample]}")
    return interp1d(d[wcol].to_numpy(float), d[ncol].to_numpy(float), bounds_error=False, fill_value=np.nan)


def wavelength_to_q(item, sample):
    wl, y, err = item["x"], item["y"], item["err"]
    n = neff(sample)(wl)
    q = 4.0 * np.pi * n / wl  # nm^-1, normal-incidence backscattering mapping
    q, y, err = clean(q, y, err)
    return {**item, "x": q, "y": y, "err": err, "x_unit": "nm^-1", "q_mapping": "q=4*pi*n_eff(lambda)/lambda"}


def load_saxs(sample):
    num, kind, az = IDS[sample]
    path = SAXS_DIR / f"Beetle_eiger2_{num}_{kind}_azim_{az}_c.dat"
    a = numeric_table(path)
    q, y, _ = clean(a[:, 0], a[:, 1])
    return {"x": q, "y": y, "err": None, "path": str(path.resolve()), "x_unit": "nm^-1"}


def load_sd(path):
    d = read_csv(path); cols = list(d.columns)
    qcol = find_col(cols, exact=("q_nm^-1", "q_nm-1", "k_nm^-1", "k_nm-1"), contains=("nm",))
    scale = 1.0
    if qcol is None:
        qcol = find_col(cols, exact=("k_rad_per_um", "q_rad_per_um"), contains=("rad", "um"))
        scale = 1e-3
    if qcol is None:
        qcol = find_col(cols, contains=("q",)) or find_col(cols, contains=("k",))
    ycol = find_col(cols, exact=("spectral_density_um3", "spectral_density", "chi_v"), contains=("spectral", "density"))
    if ycol is None:
        numeric = [c for c in cols if c != qcol and pd.api.types.is_numeric_dtype(d[c])]
        if numeric: ycol = numeric[0]
    if qcol is None or ycol is None: raise KeyError(f"Cannot identify q/value columns in {path}; columns={cols}")
    q = pd.to_numeric(d[qcol], errors="coerce").to_numpy(float) * scale
    y = pd.to_numeric(d[ycol], errors="coerce").to_numpy(float)
    q, y, _ = clean(q, y)
    return {"x": q, "y": y, "err": None, "path": str(Path(path).resolve()), "x_unit": "nm^-1", "source_q_column": qcol, "q_scale": scale, "source_value_column": ycol}


def peak_normalize(item, lo, hi):
    mask = np.isfinite(item["x"]) & np.isfinite(item["y"]) & (item["x"] >= lo) & (item["x"] <= hi)
    if not np.any(mask): raise ValueError(f"No data in normalization range [{lo}, {hi}] for {item['path']}")
    local = np.flatnonzero(mask); idx = local[int(np.nanargmax(item["y"][mask]))]
    peak = float(item["y"][idx])
    if not np.isfinite(peak) or peak <= 0: raise ValueError(f"Invalid peak {peak} in {item['path']}")
    return {**item, "y": item["y"] / peak, "err": None if item["err"] is None else item["err"] / peak}, {"peak_x": float(item["x"][idx]), "peak_value": peak, "norm_min": lo, "norm_max": hi}


def parse_panel_limits(text):
    if text is None: return None
    parts = text.split(";")
    if len(parts) != 4: raise ValueError("--panel-y-limits requires four semicolon-separated min,max pairs")
    return [tuple(map(float, p.split(","))) for p in parts]


def defaults(preset, axis):
    if preset == "saxs-measured-q": return (0.01, 0.042, 0.015, 0.04)
    if preset in ("spectral-density",): return (0.0, 0.06, 0.005, 0.05)
    if preset == "overview-2x4": return (0.0, 0.06, 0.005, 0.05)
    if axis == "q": return (0.005, 0.06, 0.005, 0.05)
    return (365.0, 950.0, 365.0, 950.0)


def entities(preset, sample, axis):
    if preset == "saxs-measured-q":
        return [("SAXS", load_saxs(sample), "-"), ("Measured\nreflectance", wavelength_to_q(reflectance_csv(MEASURED[sample], True), sample), "--")]
    if preset == "tomography-mrj":
        a, b = reflectance_csv(TOMO_FDTD[sample]), reflectance_csv(MRJ_FDTD[sample])
        if axis == "q": a, b = wavelength_to_q(a, sample), wavelength_to_q(b, sample)
        return [("Tomography\nFDTD", a, "-"), ("Inverse\nMRJ FDTD", b, "--")]
    if preset == "tomography-mrj-shu":
        specs = [("Tomography\nFDTD", TOMO_FDTD[sample], "-"), ("Inverse\nMRJ FDTD", MRJ_FDTD[sample], "--"), ("UD-SHU sphere-air\nFDTD", SHU4000_FDTD[sample], "-.")]
        curves = []
        for label, path, linestyle in specs:
            if not Path(path).is_file():
                curves.append((label, {"missing": True, "path": str(Path(path).resolve())}, linestyle))
            else:
                item = reflectance_csv(path)
                if axis == "q": item = wavelength_to_q(item, sample)
                curves.append((label, item, linestyle))
        return curves
    if preset == "spectral-density":
        return [("Tomography\nspectral\ndensity", load_sd(TOMO_SD[sample]), "-"), ("Inverse MRJ\nspectral\ndensity", load_sd(MRJ_SD[sample]), "--")]
    if preset == "skeleton-tomography":
        a, b = reflectance_csv(TOMO_FDTD[sample]), reflectance_csv(SKELETON_FDTD[sample])
        if axis == "q": a, b = wavelength_to_q(a, sample), wavelength_to_q(b, sample)
        return [("Tomography\nFDTD", a, "-"), ("Skeleton\nFDTD", b, "--")]
    raise ValueError(preset)


def exact_export(rows, output):
    pd.DataFrame(rows).to_csv(output, index=False)


def run_2x2(preset, a):
    axis = a.x_axis or ("q" if preset in ("saxs-measured-q", "spectral-density") else "lambda")
    dx0, dx1, dn0, dn1 = defaults(preset, axis)
    x0, x1 = (dx0 if a.x_min is None else a.x_min), (dx1 if a.x_max is None else a.x_max)
    n0, n1 = (dn0 if a.norm_min is None else a.norm_min), (dn1 if a.norm_max is None else a.norm_max)
    width, height = (10.0 if a.figure_width is None else a.figure_width), (10.0 if a.figure_height is None else a.figure_height)
    fig, axes = plt.subplots(2, 2, figsize=(width, height), sharex=True, sharey=a.panel_y_limits is None, constrained_layout=True)
    panel_limits = parse_panel_limits(a.panel_y_limits); rows, report = [], {"panels": {}}
    line_styles = [("-", 1.0), ("--", 0.92)]
    for pi, (ax, sample) in enumerate(zip(axes.flat, ORDER)):
        curves = entities(preset, sample, axis); report["panels"][DISPLAY[sample]] = {}
        missing_labels = []
        for ci, (label, item, ls) in enumerate(curves):
            raw = item
            if item.get("missing"):
                missing_labels.append(label.replace("\n", " "))
                report["panels"][DISPLAY[sample]][label] = {"path": item["path"], "status": "missing/skipped"}
                if a.strict_missing: raise FileNotFoundError(item["path"])
                continue
            peak = None
            if a.normalize: item, peak = peak_normalize(item, n0, n1)
            mask = (item["x"] >= x0) & (item["x"] <= x1) & np.isfinite(item["y"])
            color = COLORS[sample]
            alpha = 1.0 if ci == 0 else (0.92 if ci == 1 else 0.98)
            ax.plot(item["x"][mask], item["y"][mask], color=color, lw=a.line_width, ls=ls, alpha=alpha, label=label)
            if a.show_measured_std and item["err"] is not None:
                ax.fill_between(item["x"][mask], item["y"][mask]-item["err"][mask], item["y"][mask]+item["err"][mask], color=color, alpha=.13, lw=0)
            for x, y in zip(item["x"][mask], item["y"][mask]): rows.append({"panel":DISPLAY[sample], "sample_key":sample, "entity":label, "x":x, "y":y, "x_axis":axis, "normalized":a.normalize})
            report["panels"][DISPLAY[sample]][label] = {"path":raw["path"], "peak":peak, "x_unit":item["x_unit"], "q_mapping":item.get("q_mapping")}
        if missing_labels: ax.text(0.98, 0.03, "Pending: " + ", ".join(missing_labels), transform=ax.transAxes, ha="right", va="bottom", fontsize=max(8, a.legend_size-1), color="0.45")
        ax.set_title(DISPLAY[sample], color=COLORS[sample], fontweight="bold", fontsize=a.font_size+2)
        ax.set_xlim(x0, x1)
        if panel_limits: ax.set_ylim(*panel_limits[pi])
        elif a.y_max is not None: ax.set_ylim(a.y_min, a.y_max)
        elif a.normalize: ax.set_ylim(a.y_min, 1.08)
        ax.grid(alpha=.2); ax.tick_params(direction="in", top=True, right=True, labelsize=a.font_size-1)
        ax.legend(fontsize=a.legend_size, frameon=False)
    xlabel = r"q (nm$^{-1}$)" if axis == "q" else "Wavelength (nm)"
    ylabel = "Peak-normalized intensity" if a.normalize else ("Spectral density / reflectance" if preset == "spectral-density" else "Reflectance / intensity")
    for ax in axes[1]: ax.set_xlabel(xlabel, fontsize=a.font_size)
    for ax in axes[:,0]: ax.set_ylabel(ylabel, fontsize=a.font_size)
    title = a.title or {"saxs-measured-q":"SAXS and measured reflectance", "tomography-mrj":"Tomography and inverse-MRJ FDTD reflectance", "tomography-mrj-shu":"Tomography, inverse-MRJ and UD-SHU sphere-air FDTD reflectance", "spectral-density":"Tomography and inverse-MRJ spectral density", "skeleton-tomography":"Skeleton and tomography FDTD reflectance"}[preset]
    fig.suptitle(title, fontsize=a.font_size+4, fontweight="bold")
    stem = f"{preset}_{axis}_{'normalized' if a.normalize else 'absolute'}"
    save_outputs(fig, stem, rows, {**report, "preset":preset, "axis":axis, "x_limits":[x0,x1], "normalization_range":[n0,n1] if a.normalize else None}, a)


def run_overview(a):
    axis = "q"; dx0, dx1, dn0, dn1 = defaults("overview-2x4", axis)
    x0, x1 = (dx0 if a.x_min is None else a.x_min), (dx1 if a.x_max is None else a.x_max)
    n0, n1 = (dn0 if a.norm_min is None else a.norm_min), (dn1 if a.norm_max is None else a.norm_max)
    width, height = (33.0 if a.figure_width is None else a.figure_width), (14.0 if a.figure_height is None else a.figure_height)
    fig, axes = plt.subplots(2, 4, figsize=(width, height), sharex="col", sharey="row", constrained_layout=True)
    rows, report = [], {"panels":{}}
    for col, sample in enumerate(ORDER):
        pairs = [entities("tomography-mrj", sample, "q"), entities("spectral-density", sample, "q")]
        report["panels"][DISPLAY[sample]] = {}
        for row, curves in enumerate(pairs):
            ax = axes[row, col]
            for label, item, ls in curves:
                raw = item; peak = None
                if a.normalize: item, peak = peak_normalize(item, n0, n1)
                mask = (item["x"] >= x0) & (item["x"] <= x1) & np.isfinite(item["y"])
                ax.plot(item["x"][mask], item["y"][mask], color=COLORS[sample], lw=a.line_width, ls=ls, label=label)
                for x,y in zip(item["x"][mask],item["y"][mask]): rows.append({"row":"reflectance" if row==0 else "spectral_density", "panel":DISPLAY[sample], "sample_key":sample, "entity":label, "q_nm^-1":x, "y":y, "normalized":a.normalize})
                report["panels"][DISPLAY[sample]][label] = {"path":raw["path"], "peak":peak, "q_mapping":item.get("q_mapping")}
            ax.set_xlim(x0,x1)
            if a.y_max is not None: ax.set_ylim(a.y_min,a.y_max)
            elif a.normalize: ax.set_ylim(a.y_min,1.08)
            ax.grid(alpha=.2); ax.tick_params(direction="in",top=True,right=True,labelsize=a.font_size-1)
            ax.legend(fontsize=a.legend_size,frameon=False)
            if row==0: ax.set_title(DISPLAY[sample], color=COLORS[sample], fontweight="bold", fontsize=a.font_size+2)
            if row==1: ax.set_xlabel(r"q (nm$^{-1}$)",fontsize=a.font_size)
        axes[0,col].set_ylabel("Peak-normalized reflectance" if a.normalize else "Reflectance",fontsize=a.font_size)
        axes[1,col].set_ylabel("Peak-normalized spectral density" if a.normalize else "Spectral density",fontsize=a.font_size)
    fig.suptitle(a.title or "Inverse-MRJ and tomography comparison",fontsize=a.font_size+4,fontweight="bold")
    stem=f"overview_2x4_q_{'normalized' if a.normalize else 'absolute'}"
    save_outputs(fig,stem,rows,{**report,"preset":"overview-2x4","axis":"q","x_limits":[x0,x1],"normalization_range":[n0,n1] if a.normalize else None},a)


def save_figure_unicode_safe(fig, target, dpi=None):
    """Save through an ASCII-only temporary path, then copy to Unicode/OneDrive target.

    Some Windows Pillow/Matplotlib combinations fail when a Unicode OneDrive
    path is passed directly to Image.save, even though Python can otherwise
    read and write the directory. This avoids passing that path to the backend.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix.lower()
    fmt = suffix.lstrip(".")
    with tempfile.TemporaryDirectory(prefix="spectraplots_") as tmp:
        temporary = Path(tmp) / ("figure" + suffix)
        fig.savefig(temporary, format=fmt, dpi=dpi, transparent=True, bbox_inches="tight")
        previous = Path.cwd()
        try:
            os.chdir(target.parent)
            shutil.copyfile(str(temporary), target.name)
        finally:
            os.chdir(previous)
    if not target.is_file() or target.stat().st_size == 0:
        raise OSError(f"Figure output was not written correctly: {target}")



def copy_text_output_unicode_safe(text, target):
    target=Path(target); target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="spectraplots_text_") as td:
        tmp=Path(td)/"output.txt";tmp.write_text(text,encoding="utf-8")
        previous=Path.cwd()
        try:
            os.chdir(target.parent);shutil.copyfile(str(tmp),target.name)
        finally:os.chdir(previous)

def write_frame_unicode_safe(frame,target):
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="spectraplots_csv_") as td:
        tmp=Path(td)/"data.csv";frame.to_csv(tmp,index=False)
        previous=Path.cwd()
        try:
            os.chdir(target.parent);shutil.copyfile(str(tmp),target.name)
        finally:os.chdir(previous)

def save_outputs(fig, stem, rows, report, a):
    out = a.output_dir.expanduser().resolve(); out.mkdir(parents=True,exist_ok=True)
    for ext in ("png","pdf","svg"):
        save_figure_unicode_safe(fig, out/f"{stem}.{ext}", dpi=a.dpi if ext=="png" else None)
    plt.close(fig)
    write_frame_unicode_safe(pd.DataFrame(rows),out/f"{stem}_plotted_data.csv")
    report.update({"created_utc":datetime.now(timezone.utc).isoformat(),"script":str(Path(__file__).resolve()),"python_executable":sys.executable,"python_version":sys.version,"sample_order":[DISPLAY[s] for s in ORDER],"colors":{DISPLAY[s]:COLORS[s] for s in ORDER},"line_width":a.line_width,"font_size":a.font_size,"legend_size":a.legend_size,"output_files":[f"{stem}.{x}" for x in ("png","pdf","svg")]})
    copy_text_output_unicode_safe(json.dumps(report,indent=2,default=str),out/f"{stem}_metadata.json")
    print(f"Saved {stem} to {out}")


def main():
    a=parser().parse_args()
    plt.rcParams.update({"font.size":a.font_size,"axes.labelsize":a.font_size,"axes.titlesize":a.font_size+2,"legend.fontsize":a.legend_size,"axes.linewidth":1.2,"xtick.major.width":1.1,"ytick.major.width":1.1,"pdf.fonttype":42,"ps.fonttype":42})
    presets=("saxs-measured-q","tomography-mrj","tomography-mrj-shu","spectral-density","skeleton-tomography","overview-2x4") if a.preset=="all" else (a.preset,)
    for preset in presets:
        if preset=="overview-2x4": run_overview(a)
        else: run_2x2(preset,a)
    return 0

if __name__=="__main__":
    try: raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}",file=sys.stderr)
        raise
