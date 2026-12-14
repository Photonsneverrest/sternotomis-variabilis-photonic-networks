#!/usr/bin/env python
"""Compare experimental and simulated attenuation for air- and oil-filled voids.

Scientific definitions
----------------------
Experimental attenuation:
    alpha(lambda) = -ln(T(lambda)) / d
where T is fractional finite-NA transmittance and d is the full sample thickness.
The script independently averages replicate transmittance spectra and replicate
thickness measurements, represents both means and sample standard deviations as
uncertain values, and propagates them with ``uncertainties``.

Simulated attenuation:
    alpha_sim(lambda) = -ln(T_NA,FP-corrected(lambda)) / d_sim
where d_sim is read automatically from physical_size_um_xyz[1] in the nearest
ancestor metadata.json belonging to that simulation.

No solid fill-fraction correction is applied to alpha. This deliberately treats
alpha as an attenuation coefficient per full geometric sample thickness for both
experiment and simulation.
"""
from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from uncertainties import ufloat
from uncertainties import unumpy as unp

# ============================================================================
# USER SETTINGS: EDIT THESE PATHS
# ============================================================================
WL_MIN = 369.0
WL_MAX = 870.0
EXPERIMENTAL_GRID_STEP_NM = 1.0
NUM_EXPERIMENTAL_FILES = 10
EXPERIMENTAL_FIRST_INDEX = 1
EXPERIMENTAL_TRANSMISSION_SCALE = "auto"  # auto, fraction, or percent
MIN_POSITIVE_TRANSMITTANCE = 1e-12
OUTPUT_DIR = Path(__file__).resolve().parent / "attenuation_model_comparison_results"

# The 16 simulated FP-corrected CSVs: 4 samples x 2 solid models x 2 void media.
# Replace every Path("...") with the corresponding CSV path.
SIMULATION_FILES = {
    "DB": {
        "sample_specific": {
            "oil": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_155FluidVoid_126scaled\DB_155fluid_gscale126_snk_fnk_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv"),
            "air": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\DB_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv"),
        },
        "chitin": {
            "oil": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\Chitin_155FluidVoid_126scaled\DB_Chitin_155fluid_gscale126_snk_fnk_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv"),
            "air": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\Chitin_AirVoid_126scaled\DB_Chitin_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv"),
        },
    },
    "DG": {
        "sample_specific": {
            "oil": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_155FluidVoid_126scaled\DG_155fluid_gscale126_snk_fnk_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv"),
            "air": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\DG_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv"),
        },
        "chitin": {
            "oil": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\Chitin_155FluidVoid_126scaled\DG__Chitin_155fluid_gscale126_snk_fnk_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv"),
            "air": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\Chitin_AirVoid_126scaled\DG__Chitin_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv"),
        },
    },
    "T": {
        "sample_specific": {
            "oil": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_155FluidVoid_126scaled\T_155fluid_gscale126_snk_fnk_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv"),
            "air": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\T_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv"),
        },
        "chitin": {
            "oil": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\Chitin_155FluidVoid_126scaled\T__Chitin_155fluid_gscale126_snk_fnk_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv"),
            "air": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\Chitin_AirVoid_126scaled\T__Chitin_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv"),
        },
    },
    "Y": {
        "sample_specific": {
            "oil": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_155FluidVoid_126scaled\Y_155fluid_gscale126_snk_fnk_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv"),
            "air": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\Y_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv"),
        },
        "chitin": {
            "oil": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\Chitin_155FluidVoid_126scaled\Y__Chitin_155fluid_gscale126_snk_fnk_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv"),
            "air": Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\SVariabilis_gscale_126\Chitin_AirVoid_126scaled\Y__Chitin_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv"),
        },
    },
}

RI_FOLDER = Path(
    r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution"
    r"\P6_Princeton\SternotominisVaribailis\OpticalComputations"
)

# Main n,k files. Files may contain either:
#   wavelength, n, k
# or
#   wavelength, n, k, n_std, k_std
RI_FILES = {
    "DB": RI_FOLDER / "RI_DB_extended.txt",
    "DG": RI_FOLDER / "RI_DG_extended.txt",
    "T": RI_FOLDER / "RI_T_extended.txt",
    "Y": RI_FOLDER / "RI_Y_extended.txt",
    "Chitin": RI_FOLDER / "ri_chitin.txt",
    "155_fluid": RI_FOLDER / "Transmission" / "ri_fluid_155_tabulated.txt",
}

# Optional uncertainty sidecars. If supplied, accepted formats are:
#   wavelength, n_std, k_std
# or
#   wavelength, n_mean, n_std, k_mean, k_std
# Set a value to None when no uncertainty file is available. In that case the
# line is plotted without a visible band and a warning is issued.
RI_UNCERTAINTY_FILES = {
    "DB": None,
    "DG": None,
    "T": None,
    "Y": None,
    "Chitin": None,
    "155_fluid": None,
}

EXPERIMENTAL_DIRECTORY = RI_FOLDER / "Transmission"
EXPERIMENTAL_CONFIG = {
    "DG": {
        "subdirectory": "20230726_Svar_DG",
        "oil": "20230726_Svar_DG_50x_oil155_Transmission_{}.txt",
        "air": "20230726_Svar_DG_50x_air_Transmission_{}.txt",
    },
    "DB": {
        "subdirectory": "20230726_Svar_O",
        "oil": "20230726_Svar_O_50x_oil155_Transmission_{}.txt",
        "air": "20230726_Svar_O_50x_air_Transmission_{}.txt",
    },
    "T": {
        "subdirectory": "20230726_Svar_T",
        "oil": "20230726_Svar_T_50x_oil155_Transmission_{}.txt",
        "air": "20230726_Svar_T_50x_air_Transmission_{}.txt",
    },
    "Y": {
        "subdirectory": "20230726_Svar_Y",
        "oil": "20230726_Svar_Y_50x_oil155_Transmission_{}.txt",
        "air": "20230726_Svar_Y_50x_air_Transmission_{}.txt",
    },
}

# Independent thickness measurements, in micrometres. These are not paired with
# individual spectra; the uncertainty model therefore treats mean T and mean d
# as independent uncertain quantities.
EXPERIMENTAL_THICKNESSES_UM = {
    "DG": np.array([3.075, 3.322, 3.473, 3.218, 3.257, 3.547,
                    4.031, 3.280, 3.465, 3.826, 3.396, 2.657]),
    "T": np.array([5.306, 4.630, 4.630, 5.596, 2.717, 5.074,
                   4.041, 4.091, 4.662, 4.569, 5.356, 4.024]),
    "Y": np.array([7.264, 6.580, 7.955, 6.220, 9.584, 6.001,
                   4.883, 4.535, 5.726, 5.976, 6.832, 5.639]),
    "DB": np.array([5.251, 5.651, 5.187, 6.200, 5.612, 6.085,
                    2.936, 4.404, 5.183, 5.233, 4.879, 3.488]),
}

# Comparison interval and minimum uncertainty used only for reduced chi-square.
FIT_MIN_NM = 380.0
FIT_MAX_NM = 850.0
MIN_ALPHA_SIGMA_FOR_CHI2 = 1e-6

# ============================================================================
# LABELS AND STYLE
# ============================================================================
SAMPLE_ORDER = ["DB", "DG", "T", "Y"]
COLORS = {"DB": "#C47429", "DG": "#36808A", "T": "#79C99E", "Y": "#E8B93F"}
LABELS = {"DB": "DB", "DG": "DG", "T": "Turquoise", "Y": "Yellow"}
MODEL_STYLES = {
    "sample_specific": {"linestyle": "-", "linewidth": 2.0, "label": "Sample-specific solid RI"},
    "chitin": {"linestyle": "--", "linewidth": 2.0, "label": "Chitin solid RI"},
}
MEDIUM_LABELS = {"oil": "Oil-filled voids", "air": "Air-filled voids"}

plt.rcParams.update({
    "font.size": 9.5,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "legend.fontsize": 8.2,
    "figure.dpi": 120,
    "savefig.dpi": 400,
    "axes.linewidth": 0.9,
})

# ============================================================================
# HELPERS
# ============================================================================
def attenuation_from_transmittance(transmittance, thickness_um):
    """Return alpha=-ln(T)/d in um^-1."""
    T = np.asarray(transmittance, dtype=float)
    alpha = np.full(T.shape, np.nan)
    valid = np.isfinite(T) & (T > 0) & np.isfinite(thickness_um) & (thickness_um > 0)
    alpha[valid] = -np.log(np.clip(T[valid], MIN_POSITIVE_TRANSMITTANCE, None)) / float(thickness_um)
    return alpha


def normalize_experimental_transmission(values, filepath):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError(f"No finite transmission values in {filepath}")
    if EXPERIMENTAL_TRANSMISSION_SCALE == "percent":
        return values / 100.0
    if EXPERIMENTAL_TRANSMISSION_SCALE == "fraction":
        return values
    if EXPERIMENTAL_TRANSMISSION_SCALE == "auto":
        return values / 100.0 if np.nanpercentile(np.abs(finite), 95) > 1.5 else values
    raise ValueError("EXPERIMENTAL_TRANSMISSION_SCALE must be auto, fraction, or percent")


def read_experimental_spectrum(filepath):
    filepath = Path(filepath)
    if not filepath.is_file():
        raise FileNotFoundError(filepath)
    rows = []
    with filepath.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            text = line.strip()
            if not text or text.startswith(("#", "%")):
                continue
            parts = [p for p in re.split(r"[;\t, ]+", text) if p]
            numbers = []
            for part in parts:
                try:
                    numbers.append(float(part.replace(",", ".")))
                except ValueError:
                    pass
            if len(numbers) >= 2:
                rows.append(numbers[:2])
    if len(rows) < 2:
        raise ValueError(f"Could not identify numeric spectrum in {filepath}")
    data = np.asarray(rows, dtype=float)
    wl = data[:, 0]
    T = normalize_experimental_transmission(data[:, 1], filepath)
    valid = np.isfinite(wl) & np.isfinite(T) & (T > 0)
    wl, T = wl[valid], T[valid]
    order = np.argsort(wl)
    wl, T = wl[order], T[order]
    wl, idx = np.unique(wl, return_index=True)
    return wl, T[idx]


def experimental_alpha_with_uncertainty(sample, medium, common_wavelength):
    """Propagate independent replicate-T and replicate-thickness spreads.

    At each wavelength:
        T_u = ufloat(mean(T_i), sample_std(T_i))
        d_u = ufloat(mean(d_j), sample_std(d_j))
        alpha_u = -log(T_u)/d_u

    The standard deviations describe specimen/measurement spread, not standard
    errors of the means. Set ddof=1 consistently.
    """
    cfg = EXPERIMENTAL_CONFIG[sample]
    folder = EXPERIMENTAL_DIRECTORY / cfg["subdirectory"]
    spectra = []
    for offset in range(NUM_EXPERIMENTAL_FILES):
        idx = EXPERIMENTAL_FIRST_INDEX + offset
        path = folder / cfg[medium].format(idx)
        wl, T = read_experimental_spectrum(path)
        valid = (wl >= WL_MIN) & (wl <= WL_MAX)
        if np.count_nonzero(valid) < 2:
            raise ValueError(f"Insufficient valid data in {path}")
        spectra.append(np.interp(common_wavelength, wl[valid], T[valid], left=np.nan, right=np.nan))
    T_all = np.asarray(spectra, dtype=float)
    counts = np.sum(np.isfinite(T_all), axis=0)
    T_mean = np.full(common_wavelength.shape, np.nan)
    T_std = np.full(common_wavelength.shape, np.nan)
    for j in range(len(common_wavelength)):
        finite = T_all[:, j][np.isfinite(T_all[:, j])]
        if finite.size:
            T_mean[j] = np.mean(finite)
        if finite.size >= 2:
            T_std[j] = np.std(finite, ddof=1)

    thicknesses = np.asarray(EXPERIMENTAL_THICKNESSES_UM[sample], dtype=float)
    d_mean = float(np.mean(thicknesses))
    d_std = float(np.std(thicknesses, ddof=1))
    d_u = ufloat(d_mean, d_std)

    alpha_mean = np.full(common_wavelength.shape, np.nan)
    alpha_std = np.full(common_wavelength.shape, np.nan)
    for j, (tm, ts) in enumerate(zip(T_mean, T_std)):
        if np.isfinite(tm) and tm > 0 and np.isfinite(ts):
            T_u = ufloat(max(tm, MIN_POSITIVE_TRANSMITTANCE), ts)
            alpha_u = -unp.log(T_u) / d_u
            alpha_mean[j] = alpha_u.n
            alpha_std[j] = alpha_u.s

    return {
        "mean": alpha_mean,
        "std": alpha_std,
        "T_mean": T_mean,
        "T_std": T_std,
        "T_all": T_all,
        "thickness_mean_um": d_mean,
        "thickness_std_um": d_std,
        "n_transmission": NUM_EXPERIMENTAL_FILES,
        "n_thickness": int(thicknesses.size),
    }


def find_simulation_metadata(csv_path):
    """Find the nearest ancestor metadata.json, including the run directory."""
    path = Path(csv_path).resolve()
    for parent in [path.parent, *path.parents]:
        candidate = parent / "metadata.json"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No ancestor metadata.json found for {csv_path}")


def simulation_thickness_from_metadata(csv_path):
    metadata_path = find_simulation_metadata(csv_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    size = metadata.get("physical_size_um_xyz")
    if not isinstance(size, list) or len(size) < 2:
        raise KeyError(f"physical_size_um_xyz missing or invalid in {metadata_path}")
    thickness = float(size[1])
    if not np.isfinite(thickness) or thickness <= 0:
        raise ValueError(f"Invalid y thickness {thickness} in {metadata_path}")
    return thickness, metadata_path


def load_simulated_alpha(csv_path):
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    df = pd.read_csv(csv_path)
    preferred = "t_na_unpolarized_fp_corrected"
    fallback = "t_na_unpolarized"
    if preferred in df.columns:
        column = preferred
    elif fallback in df.columns:
        column = fallback
        warnings.warn(f"{preferred} absent in {csv_path}; using raw {fallback}")
    else:
        raise KeyError(f"Neither {preferred} nor {fallback} found in {csv_path}")
    wl = pd.to_numeric(df["wavelength_nm"], errors="coerce").to_numpy(float)
    T = pd.to_numeric(df[column], errors="coerce").to_numpy(float)
    thickness, metadata_path = simulation_thickness_from_metadata(csv_path)
    alpha = attenuation_from_transmittance(T, thickness)
    valid = np.isfinite(wl) & np.isfinite(alpha) & (wl >= WL_MIN) & (wl <= WL_MAX)
    order = np.argsort(wl[valid])
    return {
        "wavelength_nm": wl[valid][order],
        "alpha": alpha[valid][order],
        "transmittance": T[valid][order],
        "thickness_um": thickness,
        "metadata_path": metadata_path,
        "transmittance_column": column,
    }


def read_numeric_table(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    for delimiter in ("\t", None, ",", ";"):
        try:
            data = np.genfromtxt(path, delimiter=delimiter, skip_header=1, invalid_raise=False)
            if data.ndim == 1:
                data = data[None, :]
            if data.ndim == 2 and data.shape[0] >= 3 and data.shape[1] >= 2:
                return data
        except Exception:
            pass
    raise ValueError(f"Could not parse numeric table {path}")


def load_ri_with_uncertainty(key):
    data = read_numeric_table(RI_FILES[key])
    wl, n, k = data[:, 0], data[:, 1], data[:, 2]
    n_std = np.zeros_like(n)
    k_std = np.zeros_like(k)
    uncertainty_source = None
    if data.shape[1] >= 5:
        n_std, k_std = data[:, 3], data[:, 4]
        uncertainty_source = RI_FILES[key]
    elif RI_UNCERTAINTY_FILES.get(key) is not None:
        udata = read_numeric_table(RI_UNCERTAINTY_FILES[key])
        uwl = udata[:, 0]
        if udata.shape[1] >= 5:
            un_std, uk_std = udata[:, 2], udata[:, 4]
        elif udata.shape[1] >= 3:
            un_std, uk_std = udata[:, 1], udata[:, 2]
        else:
            raise ValueError(f"Uncertainty table needs at least 3 columns: {RI_UNCERTAINTY_FILES[key]}")
        n_std = np.interp(wl, uwl, un_std)
        k_std = np.interp(wl, uwl, uk_std)
        uncertainty_source = RI_UNCERTAINTY_FILES[key]
    else:
        warnings.warn(f"No n,k uncertainty supplied for {key}; uncertainty band has zero width.")
    valid = np.isfinite(wl + n + k + n_std + k_std) & (wl >= WL_MIN) & (wl <= WL_MAX)
    order = np.argsort(wl[valid])
    return {
        "wavelength_nm": wl[valid][order],
        "n": n[valid][order],
        "k": k[valid][order],
        "n_std": np.abs(n_std[valid][order]),
        "k_std": np.abs(k_std[valid][order]),
        "uncertainty_source": uncertainty_source,
    }


def comparison_metrics(exp_wl, exp_mean, exp_std, sim_wl, sim_alpha):
    lo = max(FIT_MIN_NM, np.nanmin(exp_wl), np.nanmin(sim_wl))
    hi = min(FIT_MAX_NM, np.nanmax(exp_wl), np.nanmax(sim_wl))
    valid = np.isfinite(exp_mean) & np.isfinite(exp_std) & (exp_wl >= lo) & (exp_wl <= hi)
    x = exp_wl[valid]
    measured = exp_mean[valid]
    sigma = np.maximum(exp_std[valid], MIN_ALPHA_SIGMA_FOR_CHI2)
    simulated = np.interp(x, sim_wl, sim_alpha)
    residual = simulated - measured
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    weighted_rmse = float(np.sqrt(np.average(residual**2, weights=1.0 / sigma**2)))
    reduced_chi2 = float(np.sum((residual / sigma)**2) / max(1, len(residual) - 1))
    correlation = float(np.corrcoef(measured, simulated)[0, 1]) if len(residual) > 1 else np.nan
    return {
        "comparison_min_nm": lo,
        "comparison_max_nm": hi,
        "n_points": len(residual),
        "rmse_um-1": rmse,
        "mae_um-1": mae,
        "uncertainty_weighted_rmse_um-1": weighted_rmse,
        "reduced_chi_square": reduced_chi2,
        "pearson_r": correlation,
    }

def shape_comparison_metrics(
    exp_wl,
    exp_mean,
    exp_std,
    sim_wl,
    sim_alpha,
    comparison_min_nm=380.0,
    comparison_max_nm=850.0,
    tail_min_nm=800.0,
    tail_max_nm=850.0,
):
    valid = (
        np.isfinite(exp_mean)
        & np.isfinite(exp_std)
        & (exp_wl >= comparison_min_nm)
        & (exp_wl <= comparison_max_nm)
    )

    wl = exp_wl[valid]
    experimental = exp_mean[valid]
    sigma = exp_std[valid]

    simulated = np.interp(
        wl,
        sim_wl,
        sim_alpha,
    )

    raw_residual = (
        simulated
        - experimental
    )

    # Best constant offset over the entire comparison interval.
    best_offset = np.mean(
        experimental
        - simulated
    )

    simulated_offset_corrected = (
        simulated
        + best_offset
    )

    offset_residual = (
        simulated_offset_corrected
        - experimental
    )

    # Long-wavelength tail matching.
    tail_mask = (
        (wl >= tail_min_nm)
        & (wl <= tail_max_nm)
    )

    if np.count_nonzero(tail_mask) < 2:
        raise ValueError(
            "Insufficient points in the selected tail interval."
        )

    tail_offset = np.mean(
        experimental[tail_mask]
        - simulated[tail_mask]
    )

    simulated_tail_matched = (
        simulated
        + tail_offset
    )

    tail_residual = (
        simulated_tail_matched
        - experimental
    )

    # Affine fit: experimental = a * simulated + b.
    design = np.column_stack(
        [
            simulated,
            np.ones_like(simulated),
        ]
    )

    scale, affine_offset = np.linalg.lstsq(
        design,
        experimental,
        rcond=None,
    )[0]

    simulated_affine = (
        scale
        * simulated
        + affine_offset
    )

    affine_residual = (
        simulated_affine
        - experimental
    )

    # Tail-subtracted shape correlation.
    experimental_shape = (
        experimental
        - np.mean(
            experimental[tail_mask]
        )
    )

    simulated_shape = (
        simulated
        - np.mean(
            simulated[tail_mask]
        )
    )

    shape_correlation = np.corrcoef(
        experimental_shape,
        simulated_shape,
    )[0, 1]

    return {
        "raw_mean_bias_um-1": float(
            np.mean(raw_residual)
        ),
        "raw_rmse_um-1": float(
            np.sqrt(
                np.mean(raw_residual**2)
            )
        ),
        "best_constant_offset_um-1": float(
            best_offset
        ),
        "offset_corrected_rmse_um-1": float(
            np.sqrt(
                np.mean(offset_residual**2)
            )
        ),
        "tail_min_nm": float(tail_min_nm),
        "tail_max_nm": float(tail_max_nm),
        "tail_offset_um-1": float(
            tail_offset
        ),
        "tail_matched_rmse_um-1": float(
            np.sqrt(
                np.mean(tail_residual**2)
            )
        ),
        "affine_scale": float(scale),
        "affine_offset_um-1": float(
            affine_offset
        ),
        "affine_rmse_um-1": float(
            np.sqrt(
                np.mean(affine_residual**2)
            )
        ),
        "shape_correlation": float(
            shape_correlation
        ),
    }

# ============================================================================
# MAIN ANALYSIS
# ============================================================================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    common_wl = np.arange(WL_MIN, WL_MAX + 0.5 * EXPERIMENTAL_GRID_STEP_NM, EXPERIMENTAL_GRID_STEP_NM)

    # Experimental alpha with uncertainty propagation.
    experimental = {sample: {} for sample in SAMPLE_ORDER}
    uncertainty_rows = []
    for sample in SAMPLE_ORDER:
        for medium in ("oil", "air"):
            result = experimental_alpha_with_uncertainty(sample, medium, common_wl)
            experimental[sample][medium] = result
            pd.DataFrame({
                "wavelength_nm": common_wl,
                "transmittance_mean": result["T_mean"],
                "transmittance_sample_std": result["T_std"],
                "attenuation_mean_um-1": result["mean"],
                "attenuation_propagated_std_um-1": result["std"],
            }).to_csv(OUTPUT_DIR / f"{sample}_{medium}_experimental_attenuation.csv", index=False)
            uncertainty_rows.append({
                "sample": sample,
                "medium": medium,
                "mean_thickness_um": result["thickness_mean_um"],
                "sample_std_thickness_um": result["thickness_std_um"],
                "n_thickness_measurements": result["n_thickness"],
                "n_transmission_spectra": result["n_transmission"],
                "uncertainty_interpretation": "propagated independent sample SDs, not SEMs",
            })
    pd.DataFrame(uncertainty_rows).to_csv(OUTPUT_DIR / "experimental_uncertainty_inputs.csv", index=False)

    # Sixteen simulations; thicknesses are read from each metadata.json.
    simulations = {sample: {model: {} for model in ("sample_specific", "chitin")} for sample in SAMPLE_ORDER}
    metadata_rows = []
    for sample in SAMPLE_ORDER:
        for model in ("sample_specific", "chitin"):
            for medium in ("oil", "air"):
                path = SIMULATION_FILES[sample][model][medium]
                result = load_simulated_alpha(path)
                simulations[sample][model][medium] = result
                metadata_rows.append({
                    "sample": sample,
                    "solid_model": model,
                    "void_medium": medium,
                    "simulation_csv": str(Path(path).resolve()),
                    "metadata_json": str(result["metadata_path"]),
                    "thickness_y_um": result["thickness_um"],
                    "transmittance_column": result["transmittance_column"],
                })
    pd.DataFrame(metadata_rows).to_csv(OUTPUT_DIR / "simulation_thicknesses_and_sources.csv", index=False)

    # RI data with optional forward-propagated SD columns/sidecars.
    ri = {key: load_ri_with_uncertainty(key) for key in RI_FILES}

    # --------------------------------------------------------------------
    # Quantitative matching metrics and model rankings
    # --------------------------------------------------------------------

    metric_rows = []

    for sample in SAMPLE_ORDER:
        for medium in ("oil", "air"):
            exp = experimental[sample][medium]

            for model in ("sample_specific", "chitin"):
                sim = simulations[sample][model][medium]

                raw_metrics = comparison_metrics(
                    common_wl,
                    exp["mean"],
                    exp["std"],
                    sim["wavelength_nm"],
                    sim["alpha"],
                )

                shape_metrics = shape_comparison_metrics(
                    common_wl,
                    exp["mean"],
                    exp["std"],
                    sim["wavelength_nm"],
                    sim["alpha"],
                    comparison_min_nm=FIT_MIN_NM,
                    comparison_max_nm=FIT_MAX_NM,
                    tail_min_nm=800.0,
                    tail_max_nm=850.0,
                )

                row: dict[str, object] = {
                    "sample": sample,
                    "void_medium": medium,
                    "solid_model": model,
                    **raw_metrics,
                    **shape_metrics,
                }

                metric_rows.append(row)


    metrics_df = pd.DataFrame(metric_rows)

    # Rank models by absolute agreement.
    metrics_df[
        "rank_by_raw_rmse"
    ] = (
        metrics_df
        .groupby(
            [
                "sample",
                "void_medium",
            ]
        )["rmse_um-1"]
        .rank(
            method="min",
            ascending=True,
        )
    )

    # Rank models after removing the best constant offset.
    metrics_df[
        "rank_by_offset_corrected_rmse"
    ] = (
        metrics_df
        .groupby(
            [
                "sample",
                "void_medium",
            ]
        )["offset_corrected_rmse_um-1"]
        .rank(
            method="min",
            ascending=True,
        )
    )

    # Rank models after matching the 800-850 nm tail.
    metrics_df[
        "rank_by_tail_matched_rmse"
    ] = (
        metrics_df
        .groupby(
            [
                "sample",
                "void_medium",
            ]
        )["tail_matched_rmse_um-1"]
        .rank(
            method="min",
            ascending=True,
        )
    )

    # Highest correlation receives rank 1.
    metrics_df[
        "rank_by_shape_correlation"
    ] = (
        metrics_df
        .groupby(
            [
                "sample",
                "void_medium",
            ]
        )["shape_correlation"]
        .rank(
            method="min",
            ascending=False,
        )
    )

    metrics_path = (
        OUTPUT_DIR
        / "simulation_experiment_match_metrics.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
    )


    # --------------------------------------------------------------------
    # Best model for absolute attenuation
    # --------------------------------------------------------------------

    best_raw_indices = (
        metrics_df
        .groupby(
            [
                "sample",
                "void_medium",
            ]
        )["rmse_um-1"]
        .idxmin()
    )

    best_raw = (
        metrics_df
        .loc[
            best_raw_indices,
            [
                "sample",
                "void_medium",
                "solid_model",
                "rmse_um-1",
                "mae_um-1",
                "raw_mean_bias_um-1",
                "reduced_chi_square",
                "pearson_r",
            ],
        ]
        .sort_values(
            [
                "sample",
                "void_medium",
            ]
        )
        .reset_index(drop=True)
    )

    best_raw.to_csv(
        OUTPUT_DIR
        / "best_solid_model_by_absolute_attenuation.csv",
        index=False,
    )


    # --------------------------------------------------------------------
    # Best model after constant-offset correction
    # --------------------------------------------------------------------

    best_offset_indices = (
        metrics_df
        .groupby(
            [
                "sample",
                "void_medium",
            ]
        )[
            "offset_corrected_rmse_um-1"
        ]
        .idxmin()
    )

    best_offset = (
        metrics_df
        .loc[
            best_offset_indices,
            [
                "sample",
                "void_medium",
                "solid_model",
                "best_constant_offset_um-1",
                "offset_corrected_rmse_um-1",
                "shape_correlation",
            ],
        ]
        .sort_values(
            [
                "sample",
                "void_medium",
            ]
        )
        .reset_index(drop=True)
    )

    best_offset.to_csv(
        OUTPUT_DIR
        / "best_solid_model_by_offset_corrected_shape.csv",
        index=False,
    )


    # --------------------------------------------------------------------
    # Best model after matching the 800-850 nm tail
    # --------------------------------------------------------------------

    best_tail_indices = (
        metrics_df
        .groupby(
            [
                "sample",
                "void_medium",
            ]
        )[
            "tail_matched_rmse_um-1"
        ]
        .idxmin()
    )

    best_tail = (
        metrics_df
        .loc[
            best_tail_indices,
            [
                "sample",
                "void_medium",
                "solid_model",
                "tail_offset_um-1",
                "tail_matched_rmse_um-1",
                "shape_correlation",
            ],
        ]
        .sort_values(
            [
                "sample",
                "void_medium",
            ]
        )
        .reset_index(drop=True)
    )

    best_tail.to_csv(
        OUTPUT_DIR
        / "best_solid_model_by_tail_matched_shape.csv",
        index=False,
    )


    # ------------------------------------------------------------------
    # Best model according to correlation alone
    # ------------------------------------------------------------------
    group_columns = [
        "sample",
        "void_medium",
    ]
    best_correlation_indices = (
        metrics_df
        .groupby(group_columns)[
            "shape_correlation"
        ]
        .idxmax()
    )

    best_shape_correlation = metrics_df.loc[
        best_correlation_indices,
        [
            "sample",
            "void_medium",
            "solid_model",
            "shape_correlation",
            "tail_matched_rmse_um-1",
            "offset_corrected_rmse_um-1",
            "raw_rmse_um-1",
        ],
    ].sort_values(group_columns)

    best_shape_correlation.to_csv(
        OUTPUT_DIR
        / "best_solid_model_by_shape_correlation.csv",
        index=False,
    )

    # Figure: oil comparison, air comparison, n, k.
    fig, axes = plt.subplots(
        4, 1, figsize=(10.0, 12.2), sharex=True, constrained_layout=True,
        gridspec_kw={"height_ratios": [1.25, 1.25, 0.9, 0.9], "hspace": 0.10},
    )
    ax_oil, ax_air, ax_n, ax_k = axes

    for axis, medium in ((ax_oil, "oil"), (ax_air, "air")):
        for sample in SAMPLE_ORDER:
            exp = experimental[sample][medium]
            axis.plot(common_wl, exp["mean"], color=COLORS[sample], lw=2.4,
                      label=f"{LABELS[sample]} experiment")
            axis.fill_between(common_wl, exp["mean"] - exp["std"], exp["mean"] + exp["std"],
                              color=COLORS[sample], alpha=0.15, linewidth=0)
            for model in ("sample_specific", "chitin"):
                sim = simulations[sample][model][medium]
                style = MODEL_STYLES[model]
                axis.plot(sim["wavelength_nm"], sim["alpha"], color=COLORS[sample],
                          ls=style["linestyle"], lw=style["linewidth"], alpha=0.95,
                          label=f"{LABELS[sample]} simulation, {style['label']}")
        axis.set_ylabel(r"Attenuation $\alpha$ ($\mu$m$^{-1}$)")
        axis.set_title(MEDIUM_LABELS[medium], loc="left", fontweight="bold")
        axis.grid(alpha=0.18)

    # Compact legends separated by sample color and model line style.
    from matplotlib.lines import Line2D
    sample_handles = [Line2D([0], [0], color=COLORS[s], lw=2.6, label=LABELS[s]) for s in SAMPLE_ORDER]
    style_handles = [
        Line2D([0], [0], color="0.15", lw=2.5, ls="-", label="Experiment mean"),
        Line2D([0], [0], color="0.15", lw=2.0, ls="-", marker=None, label="Simulation: sample-specific RI"),
        Line2D([0], [0], color="0.15", lw=2.0, ls="--", label="Simulation: chitin RI"),
    ]
    leg1 = ax_oil.legend(handles=sample_handles, frameon=False, ncol=4, loc="upper right")
    ax_oil.add_artist(leg1)
    ax_oil.legend(handles=style_handles, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.88))

    # RI panels. Bands are visible when 5-column RI files or sidecars provide SDs.
    for key in ["DB", "DG", "T", "Y", "Chitin", "155_fluid"]:
        data = ri[key]
        color = COLORS.get(key, "0.35" if key == "Chitin" else "0.60")
        label = LABELS.get(key, "Chitin" if key == "Chitin" else "Fluid (n=1.55)")
        ls = "--" if key in {"Chitin", "155_fluid"} else "-"
        ax_n.plot(data["wavelength_nm"], data["n"], color=color, lw=2.0, ls=ls, label=label)
        ax_n.fill_between(data["wavelength_nm"], data["n"] - data["n_std"], data["n"] + data["n_std"],
                          color=color, alpha=0.16, linewidth=0)
        ax_k.plot(data["wavelength_nm"], data["k"], color=color, lw=2.0, ls=ls, label=label)
        ax_k.fill_between(data["wavelength_nm"], np.maximum(0, data["k"] - data["k_std"]),
                          data["k"] + data["k_std"], color=color, alpha=0.16, linewidth=0)
    ax_n.set_ylabel(r"Refractive index $n$")
    ax_k.set_ylabel(r"Extinction coefficient $k$")
    ax_k.set_xlabel("Wavelength (nm)")
    ax_n.legend(frameon=False, ncol=3, loc="best")
    ax_n.grid(alpha=0.18)
    ax_k.grid(alpha=0.18)

    for axis in axes:
        axis.set_xlim(WL_MIN, WL_MAX)
        axis.tick_params(direction="in", top=True, right=True)
        axis.spines["top"].set_visible(True)
        axis.spines["right"].set_visible(True)
    ax_k.set_xticks(np.arange(400, 871, 50))
    fig.align_ylabels(axes)
    png = OUTPUT_DIR / "attenuation_oil_air_model_comparison_and_RI.png"
    pdf = OUTPUT_DIR / "attenuation_oil_air_model_comparison_and_RI.pdf"
    fig.savefig(png, dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Console summary.
    print("\nExperimental uncertainty propagation:")
    for row in uncertainty_rows:
        print(f"  {row['sample']} {row['medium']}: d = {row['mean_thickness_um']:.4f} "
              f"+/- {row['sample_std_thickness_um']:.4f} um "
              f"(sample SD, n={row['n_thickness_measurements']})")
    print(
        "\nBest solid model by absolute attenuation "
        "(lowest raw RMSE):"
    )

    print(
        best_raw.to_string(
            index=False
        )
    )

    print(
        "\nBest solid model by spectral shape "
        "(lowest offset-corrected RMSE):"
    )

    print(
        best_offset.to_string(
            index=False
        )
    )

    print(
        "\nBest solid model after matching the "
        "800-850 nm attenuation tail:"
    )

    print(
        best_tail.to_string(
            index=False
        )
    )

    print(
        "\nComplete metrics written to:"
    )

    print(
        metrics_path
    )
    print(f"\nOutputs written to:\n{OUTPUT_DIR}")
    print(f"Main figure:\n{png}")


if __name__ == "__main__":
    main()
