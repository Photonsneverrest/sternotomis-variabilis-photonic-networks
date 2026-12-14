#!/usr/bin/env python
"""Extract Fabry-Perot-suppressed finite-NA transmission and reflection envelopes.

Minimal use
-----------
python fabry_perot_envelope_analysis.py "C:\\path\\to\\processed\\unpolarized_....csv"

The script automatically looks for metadata.json one directory above the CSV
folder. If sample thickness, solid fraction, and usable solid/fluid refractive-
index information are available, it uses a dispersive Bruggeman effective-index
phase model. Otherwise it falls back to a general constant-optical-delay model
initialized by an FFT in reciprocal wavelength.

Outputs are written beside the input CSV in a new ``fabry_perot_analysis``
folder. Raw FDTD columns are never overwritten.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import find_peaks, savgol_filter

WL_COL = "wavelength_nm"
R_COL = "r_na_unpolarized"
T_COL = "t_na_unpolarized"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Fit and remove finite-thickness Fabry-Perot modulation from "
            "unpolarized FDTD transmission and reflection spectra."
        )
    )
    p.add_argument("csv_path", type=Path, help="Unpolarized processed-spectrum CSV.")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--metadata", type=Path, default=None)
    p.add_argument("--min-nm", type=float, default=None)
    p.add_argument("--max-nm", type=float, default=None)
    p.add_argument("--baseline-order", type=int, default=5)
    p.add_argument("--amplitude-order", type=int, default=2)
    p.add_argument("--n-uniform", type=int, default=4096)
    p.add_argument("--nk-skiprows", type=int, default=1)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument(
        "--phase-scale-min", type=float, default=0.5,
        help="Lower bound for dispersive phase-scale correction."
    )
    p.add_argument(
        "--phase-scale-max", type=float, default=1.5,
        help="Upper bound for dispersive phase-scale correction."
    )
    return p.parse_args()


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def locate_metadata(csv_path: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        return path if path.exists() else None
    candidates = [
        csv_path.parent.parent / "metadata.json",
        csv_path.parent / "metadata.json",
    ]
    for path in candidates:
        if path.exists():
            return path.resolve()
    return None


def load_metadata(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_spectrum(path: Path, min_nm: float | None, max_nm: float | None) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = [WL_COL, R_COL, T_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns {missing}. Available: {list(df.columns)}")
    df = (
        df.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=required)
        .sort_values(WL_COL)
        .drop_duplicates(subset=WL_COL)
        .reset_index(drop=True)
    )
    if min_nm is not None:
        df = df[df[WL_COL] >= min_nm]
    if max_nm is not None:
        df = df[df[WL_COL] <= max_nm]
    if len(df) < 20:
        raise ValueError("Fewer than 20 valid spectral points remain after range selection.")
    return df.reset_index(drop=True)


def load_nk(path: Path, skiprows: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    errors = []
    for delimiter in ("\t", None, ",", ";"):
        try:
            data = np.genfromtxt(
                path,
                delimiter=delimiter,
                skip_header=skiprows,
                comments="#",
                invalid_raise=False,
            )
            if data.ndim == 1:
                data = data[None, :]
            data = data[np.all(np.isfinite(data[:, : min(data.shape[1], 3)]), axis=1)]
            if data.ndim == 2 and data.shape[0] >= 3 and data.shape[1] >= 2:
                break
        except Exception as exc:
            errors.append(str(exc))
    else:
        raise ValueError(f"Could not load n,k table {path}. Errors: {errors}")
    wl = data[:, 0].astype(float)
    n = data[:, 1].astype(float)
    k = data[:, 2].astype(float) if data.shape[1] >= 3 else np.zeros_like(n)
    if np.nanmedian(wl) < 10.0:
        wl = wl * 1000.0
    valid = np.isfinite(wl + n + k) & (wl > 0) & (n > 0)
    wl, n, k = wl[valid], n[valid], k[valid]
    order = np.argsort(wl)
    wl, n, k = wl[order], n[order], k[order]
    wl, unique = np.unique(wl, return_index=True)
    return wl, n[unique], k[unique]


def material_nk_from_metadata(
    material: dict[str, Any], wavelength_nm: np.ndarray, skiprows: int
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    mode = material.get("mode")
    if mode == "tabulated" and material.get("file"):
        path = Path(material["file"]).expanduser()
        if not path.exists():
            raise FileNotFoundError(path)
        wl, n, k = load_nk(path, skiprows=skiprows)
        if wavelength_nm.min() < wl.min() or wavelength_nm.max() > wl.max():
            raise ValueError(
                f"Requested spectrum {wavelength_nm.min():.1f}-{wavelength_nm.max():.1f} nm "
                f"extends beyond RI table {path} ({wl.min():.1f}-{wl.max():.1f} nm)."
            )
        return (
            np.interp(wavelength_nm, wl, n),
            np.interp(wavelength_nm, wl, k),
            {"mode": "tabulated", "file": str(path.resolve())},
        )
    if mode == "fixed" and material.get("n") is not None:
        n = np.full_like(wavelength_nm, float(material["n"]), dtype=float)
        return n, np.zeros_like(n), {"mode": "fixed", "n": float(material["n"])}
    raise ValueError(f"No usable refractive-index information in material metadata: {material}")


def passive_sqrt(z: np.ndarray) -> np.ndarray:
    root = np.sqrt(np.asarray(z, dtype=complex))
    root = np.where(np.imag(root) < 0, -root, root)
    root = np.where(np.isclose(np.imag(root), 0.0) & (np.real(root) < 0), -root, root)
    return root


def bruggeman_two_component(
    eps_s: np.ndarray, eps_f: np.ndarray, solid_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    f = float(solid_fraction)
    B = (3.0 * f - 1.0) * eps_s + (2.0 - 3.0 * f) * eps_f
    disc_root = np.sqrt(B**2 + 8.0 * eps_s * eps_f)
    candidates = np.stack(((B + disc_root) / 4.0, (B - disc_root) / 4.0), axis=0)
    n_candidates = passive_sqrt(candidates)
    chosen = np.empty(eps_s.shape, dtype=complex)
    previous = None
    for i in range(eps_s.size):
        local = n_candidates[:, i]
        passive = np.where(np.imag(local) >= -1e-12)[0]
        pool = passive if passive.size else np.arange(2)
        if previous is None:
            target = f * passive_sqrt(eps_s[i]) + (1.0 - f) * passive_sqrt(eps_f[i])
            idx = pool[np.argmin(np.abs(local[pool] - target))]
        else:
            idx = pool[np.argmin(np.abs(local[pool] - previous))]
        chosen[i] = local[idx]
        previous = chosen[i]
    return chosen**2, chosen


def extract_physical_phase_inputs(
    metadata: dict[str, Any] | None,
    wavelength_nm: np.ndarray,
    skiprows: int,
) -> tuple[dict[str, Any] | None, str | None]:
    if metadata is None:
        return None, "metadata.json was not found"
    try:
        size = metadata["physical_size_um_xyz"]
        thickness_um = float(size[1])
        solid_fraction_value = metadata.get("solid_fraction")
        if solid_fraction_value is None:
            solid_fraction_value = metadata.get("input", {}).get("solid_fraction")
        if solid_fraction_value is None:
            raise KeyError("solid_fraction was not found at metadata root or metadata['input']")
        solid_fraction = float(solid_fraction_value)
        solid = metadata["solid_material"]
        fluid = metadata["fluid_material"]
        n_s, k_s, solid_info = material_nk_from_metadata(solid, wavelength_nm, skiprows)
        n_f, k_f, fluid_info = material_nk_from_metadata(fluid, wavelength_nm, skiprows)
        eps_s = (n_s + 1j * k_s) ** 2
        eps_f = (n_f + 1j * k_f) ** 2
        eps_eff, n_eff_complex = bruggeman_two_component(eps_s, eps_f, solid_fraction)
        return {
            "thickness_um": thickness_um,
            "solid_fraction": solid_fraction,
            "n_solid": n_s,
            "k_solid": k_s,
            "n_fluid": n_f,
            "k_fluid": k_f,
            "epsilon_eff": eps_eff,
            "n_eff_complex": n_eff_complex,
            "n_eff_real": np.real(n_eff_complex),
            "k_eff": np.imag(n_eff_complex),
            "solid_info": solid_info,
            "fluid_info": fluid_info,
        }, None
    except Exception as exc:
        return None, str(exc)


def normalize_coordinate(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    center = 0.5 * (float(np.min(x)) + float(np.max(x)))
    half_range = 0.5 * (float(np.max(x)) - float(np.min(x)))
    if half_range <= 0:
        raise ValueError("Independent coordinate has zero range.")
    return (x - center) / half_range, center, half_range


def interpolate_uniform_q(
    wavelength_nm: np.ndarray, values: np.ndarray, n_uniform: int
) -> tuple[np.ndarray, np.ndarray]:
    q = 1000.0 / np.asarray(wavelength_nm, dtype=float)
    order = np.argsort(q)
    q, values = q[order], np.asarray(values, dtype=float)[order]
    q_uniform = np.linspace(q.min(), q.max(), n_uniform)
    return q_uniform, np.interp(q_uniform, q, values)


def fft_delay_guess(
    wavelength_nm: np.ndarray, values: np.ndarray, n_uniform: int
) -> dict[str, Any]:
    q, y = interpolate_uniform_q(wavelength_nm, values, n_uniform)
    window_length = min(1001, len(y) - (1 if len(y) % 2 == 0 else 2))
    window_length = max(7, window_length)
    if window_length % 2 == 0:
        window_length -= 1
    baseline = savgol_filter(y, window_length=window_length, polyorder=3)
    detrended = (y - baseline) * np.hanning(len(y))
    dq = float(np.median(np.diff(q)))
    fft = np.fft.rfft(detrended)
    delay = np.fft.rfftfreq(len(detrended), d=dq)
    amp = np.abs(fft)
    mask = (delay >= 0.5) & (delay <= 30.0)
    local_peaks, _ = find_peaks(amp[mask], prominence=0.02 * np.max(amp[mask]))
    indices = np.where(mask)[0][local_peaks]
    if indices.size:
        index = indices[np.argmax(amp[indices])]
    else:
        index = np.where(mask)[0][np.argmax(amp[mask])]
    return {
        "delay_um": float(delay[index]),
        "q_uniform": q,
        "detrended_uniform": detrended,
        "fft_delay_um": delay,
        "fft_amplitude": amp,
        "dominant_index": int(index),
    }


def metrics(observed: np.ndarray, fitted: np.ndarray) -> dict[str, float]:
    residual = np.asarray(observed) - np.asarray(fitted)
    ss_res = float(np.sum(residual**2))
    centered = observed - np.mean(observed)
    ss_tot = float(np.sum(centered**2))
    return {
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "maximum_absolute_residual": float(np.max(np.abs(residual))),
        "r_squared": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "residual_mean": float(np.mean(residual)),
        "residual_std": float(np.std(residual)),
    }


def fit_additive_with_phase(
    wavelength_nm: np.ndarray,
    values: np.ndarray,
    phase_base: np.ndarray,
    baseline_order: int,
    amplitude_order: int,
    fit_phase_scale: bool,
    initial_phase_scale: float,
    initial_phase_offset: float,
    phase_scale_bounds: tuple[float, float],
) -> dict[str, Any]:
    wavelength_um = wavelength_nm / 1000.0
    q = 1.0 / wavelength_um
    x, _, _ = normalize_coordinate(q)
    n_b = baseline_order + 1
    n_a = amplitude_order + 1
    b0 = np.polynomial.polynomial.polyfit(x, values, deg=baseline_order)
    a0 = np.zeros(n_a)
    a0[0] = np.std(values) * np.sqrt(2.0)
    if fit_phase_scale:
        p0 = np.concatenate([b0, a0, [initial_phase_scale, initial_phase_offset]])
    else:
        p0 = np.concatenate([b0, a0])

    def unpack(p: np.ndarray):
        b = p[:n_b]
        a = p[n_b:n_b+n_a]
        if fit_phase_scale:
            scale, offset = float(p[-2]), float(p[-1])
        else:
            scale, offset = float(initial_phase_scale), float(initial_phase_offset)
        return b, a, scale, offset

    def evaluate(p: np.ndarray):
        b, a, scale, offset = unpack(p)
        baseline = np.polynomial.polynomial.polyval(x, b)
        amplitude = np.polynomial.polynomial.polyval(x, a)
        phase = scale * phase_base + offset
        fp = amplitude * np.cos(phase)
        return baseline + fp, baseline, fp, amplitude, phase

    if fit_phase_scale:
        lower = np.full_like(p0, -np.inf)
        upper = np.full_like(p0, np.inf)
        lower[-2], upper[-2] = phase_scale_bounds
        lower[-1], upper[-1] = -4.0 * np.pi, 4.0 * np.pi
        bounds = (lower, upper)
    else:
        bounds = (-np.inf, np.inf)

    result = least_squares(
        lambda p: evaluate(p)[0] - values,
        p0,
        bounds=bounds,
        loss="soft_l1",
        max_nfev=100000,
    )
    model, baseline, fp, amplitude, phase = evaluate(result.x)
    b, a, scale, offset = unpack(result.x)
    return {
        "optimizer": result,
        "model": model,
        "baseline": baseline,
        "fp_component": fp,
        "amplitude": amplitude,
        "phase_rad": phase,
        "phase_scale": scale,
        "phase_offset_rad": offset,
        "baseline_coefficients": b,
        "amplitude_coefficients": a,
        "metrics": metrics(values, model),
    }


def save_figure(fig: plt.Figure, path: Path, dpi: int) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    csv_path = args.csv_path.expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    out = args.output_dir.expanduser().resolve() if args.output_dir else csv_path.parent / "fabry_perot_analysis"
    out.mkdir(parents=True, exist_ok=True)

    df = load_spectrum(csv_path, args.min_nm, args.max_nm)
    wl = df[WL_COL].to_numpy(float)
    T = df[T_COL].to_numpy(float)
    R = df[R_COL].to_numpy(float)

    metadata_path = locate_metadata(csv_path, args.metadata)
    metadata = load_metadata(metadata_path)
    physical, fallback_reason = extract_physical_phase_inputs(metadata, wl, args.nk_skiprows)
    fft_info = fft_delay_guess(wl, T, args.n_uniform)

    if physical is not None:
        method = "dispersive_bruggeman_additive"
        phase_base = 4.0 * np.pi * physical["thickness_um"] * physical["n_eff_real"] / (wl / 1000.0)
        T_fit = fit_additive_with_phase(
            wl, T, phase_base,
            args.baseline_order, args.amplitude_order,
            True, 1.0, 0.0,
            (args.phase_scale_min, args.phase_scale_max),
        )
        phase_description = (
            "4*pi*phase_scale*n_eff_Bruggeman(lambda)*thickness/lambda + phase_offset"
        )
    else:
        method = "general_constant_delay_additive"
        delay_um = fft_info["delay_um"]
        phase_base = 2.0 * np.pi * delay_um * (1000.0 / wl)
        T_fit = fit_additive_with_phase(
            wl, T, phase_base,
            args.baseline_order, args.amplitude_order,
            True, 1.0, 0.0,
            (0.5, 1.5),
        )
        phase_description = (
            "2*pi*phase_scale*FFT_delay*(1/lambda_um) + phase_offset"
        )

    # Reflection fit uses exactly the transmission-derived phase. Its polynomial
    # amplitude may become negative, naturally representing anticorrelation.
    shared_phase = T_fit["phase_rad"]
    R_fit = fit_additive_with_phase(
        wl, R, shared_phase,
        args.baseline_order, args.amplitude_order,
        False, 1.0, 0.0,
        (1.0, 1.0),
    )

    T_res = T - T_fit["model"]
    R_res = R - R_fit["model"]
    fp_corr = float(np.corrcoef(T_fit["fp_component"], R_fit["fp_component"])[0, 1])
    raw_corr = float(np.corrcoef(T - T_fit["baseline"], R - R_fit["baseline"])[0, 1])

    output = pd.DataFrame({
        WL_COL: wl,
        "t_na_unpolarized_raw": T,
        "t_na_unpolarized_fp_corrected": T_fit["baseline"],
        "t_na_unpolarized_fitted_model": T_fit["model"],
        "t_na_unpolarized_fp_component": T_fit["fp_component"],
        "t_na_unpolarized_fit_residual": T_res,
        "r_na_unpolarized_raw": R,
        "r_na_unpolarized_fp_corrected": R_fit["baseline"],
        "r_na_unpolarized_fitted_model": R_fit["model"],
        "r_na_unpolarized_fp_component": R_fit["fp_component"],
        "r_na_unpolarized_fit_residual": R_res,
        "shared_fp_phase_rad": shared_phase,
    })
    if physical is not None:
        output["n_solid"] = physical["n_solid"]
        output["k_solid"] = physical["k_solid"]
        output["n_fluid"] = physical["n_fluid"]
        output["k_fluid"] = physical["k_fluid"]
        output["n_eff_bruggeman"] = physical["n_eff_real"]
        output["k_eff_bruggeman"] = physical["k_eff"]

    corrected_csv = out / f"{csv_path.stem}_FP_corrected.csv"
    output.to_csv(corrected_csv, index=False)

    # Publication figure 1: raw, model, and corrected R/T.
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 7.4), sharex=True)
    axes[0].plot(wl, R, color="#D95F02", alpha=0.42, lw=1.1, label="Raw coherent FDTD")
    axes[0].plot(wl, R_fit["model"], color="#7F2704", lw=1.3, ls="--", label="FP model")
    axes[0].plot(wl, R_fit["baseline"], color="#B2182B", lw=2.6, label="FP-suppressed envelope")
    axes[0].set_ylabel("Finite-NA reflectance")
    axes[0].legend(frameon=False, ncol=3, fontsize=8.5)
    axes[0].grid(alpha=0.2)
    axes[1].plot(wl, T, color="#56B4E9", alpha=0.50, lw=1.1, label="Raw coherent FDTD")
    axes[1].plot(wl, T_fit["model"], color="#08519C", lw=1.3, ls="--", label="FP model")
    axes[1].plot(wl, T_fit["baseline"], color="#08306B", lw=2.6, label="FP-suppressed envelope")
    axes[1].set_xlabel("Wavelength (nm)")
    axes[1].set_ylabel("Finite-NA transmittance")
    axes[1].legend(frameon=False, ncol=3, fontsize=8.5)
    axes[1].grid(alpha=0.2)
    fig.suptitle("Coherent FDTD spectra and Fabry-Perot-suppressed envelopes", fontsize=12)
    fig.tight_layout()
    save_figure(fig, out / "FP_corrected_spectra.png", args.dpi)
    save_figure(plt.figure(), out / ".discard.png", args.dpi) if False else None

    # Publication figure 2: components and residuals.
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 7.0), sharex=True)
    axes[0].plot(wl, R_fit["fp_component"], color="#B2182B", lw=1.8, label="Reflection FP component")
    axes[0].plot(wl, T_fit["fp_component"], color="#2166AC", lw=1.8, label="Transmission FP component")
    axes[0].axhline(0, color="0.25", lw=0.8)
    axes[0].set_ylabel("Fitted FP contribution")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.2)
    axes[1].plot(wl, R_res, color="#D95F02", lw=1.2, label="Reflection residual")
    axes[1].plot(wl, T_res, color="#56B4E9", lw=1.2, label="Transmission residual")
    axes[1].axhline(0, color="0.25", lw=0.8)
    axes[1].set_xlabel("Wavelength (nm)")
    axes[1].set_ylabel("Data - fitted model")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.2)
    fig.suptitle("Fabry-Perot components and fit residuals", fontsize=12)
    fig.tight_layout()
    save_figure(fig, out / "FP_fit_diagnostics.png", args.dpi)

    # Publication figure 3: effective optical constants or FFT fallback.
    if physical is not None:
        fig, axes = plt.subplots(2, 1, figsize=(8.0, 7.0), sharex=True)
        axes[0].plot(wl, physical["n_solid"], color="#B2182B", lw=1.6, label="Solid")
        axes[0].plot(wl, physical["n_fluid"], color="#1B7837", lw=1.6, label="Void fluid")
        axes[0].plot(wl, physical["n_eff_real"], color="#2166AC", lw=2.3, label="Bruggeman effective")
        axes[0].set_ylabel("Real refractive index n")
        axes[0].legend(frameon=False)
        axes[0].grid(alpha=0.2)
        axes[1].plot(wl, physical["k_solid"], color="#B2182B", lw=1.6, label="Solid")
        axes[1].plot(wl, physical["k_fluid"], color="#1B7837", lw=1.6, label="Void fluid")
        axes[1].plot(wl, physical["k_eff"], color="#762A83", lw=2.3, label="Bruggeman effective")
        axes[1].set_xlabel("Wavelength (nm)")
        axes[1].set_ylabel("Extinction coefficient k")
        axes[1].legend(frameon=False)
        axes[1].grid(alpha=0.2)
        fig.suptitle("Constituent and effective optical constants", fontsize=12)
        fig.tight_layout()
        save_figure(fig, out / "effective_optical_constants.png", args.dpi)
    else:
        delay = fft_info["fft_delay_um"]
        amp = fft_info["fft_amplitude"]
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        ax.plot(delay, amp, color="black", lw=1.2)
        ax.axvline(fft_info["delay_um"], color="#B2182B", ls="--", lw=1.5, label=f"Selected L = {fft_info['delay_um']:.3f} um")
        ax.set_xlim(0, min(30.0, 2.5 * fft_info["delay_um"]))
        ax.set_xlabel("Fourier coordinate L (um)")
        ax.set_ylabel("FFT amplitude")
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        save_figure(fig, out / "FFT_delay_diagnostic.png", args.dpi)

    report = {
        "input_csv": str(csv_path),
        "metadata_json": str(metadata_path) if metadata_path else None,
        "output_csv": str(corrected_csv),
        "fit_method": method,
        "fallback_reason": fallback_reason,
        "phase_model": phase_description,
        "wavelength_range_nm": [float(wl.min()), float(wl.max())],
        "number_of_points": int(len(wl)),
        "settings": {
            "baseline_order": args.baseline_order,
            "amplitude_order": args.amplitude_order,
            "robust_loss": "soft_l1",
            "n_uniform_fft": args.n_uniform,
        },
        "fft_initialization": {
            "dominant_delay_um": fft_info["delay_um"],
            "optical_thickness_um_if_constant_delay": fft_info["delay_um"] / 2.0,
        },
        "transmission_fit": {
            "phase_scale": T_fit["phase_scale"],
            "phase_offset_rad": T_fit["phase_offset_rad"],
            "metrics": T_fit["metrics"],
            "optimizer_success": bool(T_fit["optimizer"].success),
            "optimizer_message": str(T_fit["optimizer"].message),
        },
        "reflection_fit_shared_phase": {
            "metrics": R_fit["metrics"],
            "optimizer_success": bool(R_fit["optimizer"].success),
            "optimizer_message": str(R_fit["optimizer"].message),
        },
        "fp_component_correlations": {
            "fitted_fp_R_vs_T": fp_corr,
            "raw_detrended_R_vs_T": raw_corr,
        },
        "normalization_note": (
            "Input r_na_unpolarized and t_na_unpolarized are already normalized by the FDTD pipeline. "
            "The corrected envelopes must not be divided by reference columns again."
        ),
    }
    if physical is not None:
        report["physical_phase_inputs"] = {
            "thickness_um": physical["thickness_um"],
            "solid_fraction": physical["solid_fraction"],
            "solid_material": physical["solid_info"],
            "fluid_material": physical["fluid_info"],
            "n_eff_min": float(np.min(physical["n_eff_real"])),
            "n_eff_max": float(np.max(physical["n_eff_real"])),
            "n_eff_mean": float(np.mean(physical["n_eff_real"])),
            "effective_optical_path_scale_um": float(
                T_fit["phase_scale"] * physical["thickness_um"]
            ),
        }
    report_path = out / "FP_analysis_report.json"
    report_path.write_text(json.dumps(json_safe(report), indent=2), encoding="utf-8")

    print(json.dumps(json_safe({
        "fit_method": method,
        "output_directory": out,
        "corrected_csv": corrected_csv,
        "report_json": report_path,
        "transmission_metrics": T_fit["metrics"],
        "reflection_metrics": R_fit["metrics"],
        "fitted_fp_R_vs_T_correlation": fp_corr,
        "fallback_reason": fallback_reason,
    }), indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
