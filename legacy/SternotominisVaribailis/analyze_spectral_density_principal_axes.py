#!/usr/bin/env python
"""3D spectral-density analysis for binary bicontinuous tomography.

Designed for Sternotomis variabilis binary TIFF stacks with array order (z,y,x).
Outputs spherical and principal-axis (x/y/z cone-averaged) spectral densities,
directional anisotropy diagnostics, low-k fits, QC figures, and comparisons.

Run:
    python analyze_spectral_density.py
or:
    python analyze_spectral_density.py --input-root "C:\\...\\3D_Binary" --output-root "C:\\...\\SpectralDensity_Results"
"""
from __future__ import annotations

from io import BytesIO
import argparse
import csv
import gc
import json
import math
import platform
import sys
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import fft
from scipy.stats import linregress
import tifffile
from matplotlib.lines import Line2D

DEFAULT_PROJECT_ROOT = Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\SternotominisVaribailis")
DEFAULT_INPUT_ROOT = DEFAULT_PROJECT_ROOT / "3D_Binary"
DEFAULT_OUTPUT_ROOT = DEFAULT_PROJECT_ROOT / "SpectralDensity_Results"
EXPECTED_FULL_STEMS = ("DarkGreen", "DB", "Turquoise", "Yellow")
VOXEL_UM = (0.01, 0.01, 0.01)  # dz, dy, dx; 10 nm isotropic
SOLID_VALUE = None

@dataclass
class Settings:
    voxel_um: tuple[float, float, float] = VOXEL_UM
    solid_value: int = SOLID_VALUE
    bins: int = 300
    window: str = "none"       # "none", "hann", or "tukey"
    tukey_alpha: float = 0.25
    min_fit_bins: int = 6
    max_fit_bins: int = 14
    min_modes_per_fit_bin: int = 20
    cone_half_angle_deg: float = 30.0
    workers: int = -1


def parse_args():
    p = argparse.ArgumentParser(description="Compute 3D spectral density of binary TIFF tomography stacks.")
    p.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--voxel-nm", type=float, nargs=3, metavar=("DZ", "DY", "DX"), default=(10, 10, 10))
    p.add_argument("--solid-value", type=int, default=SOLID_VALUE, help="Intensity value to treat as solid. If omitted, the larger of the two binary values is used.")
    p.add_argument("--bins", type=int, default=300)
    p.add_argument("--window", choices=("none", "hann", "tukey"), default="none")
    p.add_argument("--tukey-alpha", type=float, default=0.25)
    p.add_argument("--workers", type=int, default=-1)
    p.add_argument("--only", nargs="*", help="Optional TIFF stems to analyze, e.g. DB DB_UpperHalf")
    return p.parse_args()


def discover_files(root: Path, only=None):
    files = sorted(list(root.glob("*.tif")) + list(root.glob("*.tiff")))
    wanted = set(only or [])
    if wanted:
        files = [p for p in files if p.stem in wanted]
    recognized = []
    for p in files:
        if any(p.stem == s or p.stem in (f"{s}_UpperHalf", f"{s}_LowerHalf") for s in EXPECTED_FULL_STEMS):
            recognized.append(p)
    if not recognized:
        raise FileNotFoundError(f"No expected TIFF files found in: {root}")
    return recognized

def read_binary(path: Path):
    try:
        arr = tifffile.memmap(path)
        read_mode = "tifffile.memmap"
    except Exception:
        arr = tifffile.imread(path)
        read_mode = "tifffile.imread"

    if arr.ndim != 3:
        raise ValueError(
            f"{path.name}: expected 3D (z,y,x), received shape {arr.shape}"
        )

    vals = np.unique(arr)

    if len(vals) != 2:
        raise ValueError(
            f"{path.name}: expected exactly two binary values; "
            f"found {vals[:20]}"
        )

    return arr, vals.tolist(), read_mode


def one_dimensional_window(n, kind, alpha):
    if kind == "hann":
        return np.hanning(n).astype(np.float32)
    if kind == "tukey":
        from scipy.signal.windows import tukey
        return tukey(n, alpha=alpha).astype(np.float32)
    return np.ones(n, dtype=np.float32)


def prepare_field(arr, solid_value, window, tukey_alpha):
    # float32 keeps peak RAM low. Indicator is 1 for solid and 0 for pore.
    field = np.equal(arr, solid_value).astype(np.float32)
    phi = float(field.mean(dtype=np.float64))
    field -= np.float32(phi)
    window_power = 1.0
    if window != "none":
        wz = one_dimensional_window(field.shape[0], window, tukey_alpha)
        wy = one_dimensional_window(field.shape[1], window, tukey_alpha)
        wx = one_dimensional_window(field.shape[2], window, tukey_alpha)
        # Separable in-place multiplication avoids a full 3D window allocation.
        field *= wz[:, None, None]
        field *= wy[None, :, None]
        field *= wx[None, None, :]
        window_power = float(np.mean(wz*wz) * np.mean(wy*wy) * np.mean(wx*wx))
    return field, phi, window_power


def choose_edges(shape, voxel_um, bins):
    dz, dy, dx = voxel_um
    kz = 2*np.pi*np.fft.fftfreq(shape[0], d=dz)
    ky = 2*np.pi*np.fft.fftfreq(shape[1], d=dy)
    kx = 2*np.pi*np.fft.rfftfreq(shape[2], d=dx)
    # Uniform shell width no finer than the smallest fundamental spacing.
    fundamental = min(2*np.pi/(shape[0]*dz), 2*np.pi/(shape[1]*dy), 2*np.pi/(shape[2]*dx))
    kmax = float(np.sqrt(np.max(np.abs(kz))**2 + np.max(np.abs(ky))**2 + np.max(kx)**2))
    nbins = min(bins, max(20, int(math.ceil(kmax / fundamental))))
    return np.linspace(0.0, kmax, nbins + 1), kz, ky, kx


def rfft_multiplicity(nx):
    n = nx//2 + 1
    w = np.full(n, 2.0, dtype=np.float32)
    w[0] = 1.0
    if nx % 2 == 0:
        w[-1] = 1.0
    return w


def accumulate_spectra(F, shape, voxel_um, edges, kz, ky, kx, window_power, cone_deg):
    """Accumulate spherical and three Cartesian-axis cone averages.

    A directional spectrum for axis i contains Fourier modes whose wavevector
    lies within ``cone_deg`` of either +i or -i.  The use of abs(k_i) therefore
    combines both senses of an axis, as appropriate for a real scalar field.

    The rFFT stores only kx >= 0. Multiplicity weights restore the omitted
    negative-kx partner in spherical statistics. This is exact for the mean
    power of a real field. Counts are consequently symmetry-restored mode
    counts, not counts of statistically independent Fourier coefficients.
    """
    nvox = int(np.prod(shape))
    voxel_volume = float(np.prod(voxel_um))
    normalization = voxel_volume / (nvox * window_power)
    mult = rfft_multiplicity(shape[2]).astype(np.float64)
    nb = len(edges) - 1

    names = ("radial", "x", "y", "z")
    sums = {name: np.zeros(nb, dtype=np.float64) for name in names}
    sums2 = {name: np.zeros(nb, dtype=np.float64) for name in names}
    counts = {name: np.zeros(nb, dtype=np.float64) for name in names}
    cos_cone = math.cos(math.radians(cone_deg))

    ky_grid = ky[:, None]
    kx_grid = kx[None, :]
    ky2 = ky_grid**2
    kx2 = kx_grid**2

    def add(mask, name, idx, power, weights):
        jj = idx[mask].ravel()
        ww = weights[mask].ravel()
        pp = power[mask].ravel()
        sums[name] += np.bincount(jj, weights=pp * ww, minlength=nb)
        sums2[name] += np.bincount(jj, weights=pp * pp * ww, minlength=nb)
        counts[name] += np.bincount(jj, weights=ww, minlength=nb)

    # Process one z plane at a time to avoid full 3D k-grid allocations.
    for iz, kzv in enumerate(kz):
        kmag = np.sqrt(kzv*kzv + ky2 + kx2)
        power = (
            F[iz].real.astype(np.float64)**2
            + F[iz].imag.astype(np.float64)**2
        ) * normalization
        weights = np.broadcast_to(mult[None, :], power.shape)
        idx = np.searchsorted(edges, kmag, side="right") - 1
        valid = (idx >= 0) & (idx < nb) & (kmag > 0)
        add(valid, "radial", idx, power, weights)

        with np.errstate(divide="ignore", invalid="ignore"):
            x_cos = np.divide(np.abs(kx_grid), kmag, out=np.zeros_like(kmag), where=kmag > 0)
            y_cos = np.divide(np.abs(ky_grid), kmag, out=np.zeros_like(kmag), where=kmag > 0)
            z_cos = np.divide(abs(kzv), kmag, out=np.zeros_like(kmag), where=kmag > 0)
        add(valid & (x_cos >= cos_cone), "x", idx, power, weights)
        add(valid & (y_cos >= cos_cone), "y", idx, power, weights)
        add(valid & (z_cos >= cos_cone), "z", idx, power, weights)

    output = {}
    for name in names:
        mean = np.divide(sums[name], counts[name], out=np.full(nb, np.nan), where=counts[name] > 0)
        second = np.divide(sums2[name], counts[name], out=np.full(nb, np.nan), where=counts[name] > 0)
        variance = np.maximum(second - mean**2, 0.0)
        # Descriptive uncertainty of the binned mode population. Because an
        # rFFT symmetry partner is restored by weighting, do not interpret this
        # as an independent-sample inferential standard error.
        stderr = np.divide(np.sqrt(variance), np.sqrt(counts[name]),
                           out=np.full(nb, np.nan), where=counts[name] > 0)
        output[name] = {"mean": mean, "stderr": stderr, "count": counts[name]}
    return output


def spectrum_peak(k, density, counts, min_modes=1):
    """Return the discrete peak, excluding k=0 and under-populated bins."""
    valid = np.isfinite(k) & np.isfinite(density) & (k > 0) & (density > 0) & (counts >= min_modes)
    if not np.any(valid):
        return {"k_rad_per_um": float("nan"), "length_um": float("nan"), "density_um3": float("nan")}
    indices = np.flatnonzero(valid)
    i = indices[np.argmax(density[indices])]
    kp = float(k[i])
    return {"k_rad_per_um": kp, "length_um": float(2*np.pi/kp), "density_um3": float(density[i])}


def directional_anisotropy(k, axis_spectra, axis_counts, min_modes):
    """Compute axis spread at every k from max/min and coefficient of variation."""
    stack = np.vstack([axis_spectra[a] for a in ("x", "y", "z")])
    reliable = np.vstack([axis_counts[a] >= min_modes for a in ("x", "y", "z")])
    stack = np.where(reliable, stack, np.nan)
    finite_n = np.sum(np.isfinite(stack), axis=0)
    mean = np.divide(np.nansum(stack, axis=0), finite_n,
                     out=np.full_like(k, np.nan), where=finite_n > 0)
    std = np.sqrt(np.divide(np.nansum((stack-mean)**2, axis=0), finite_n,
                            out=np.full_like(k, np.nan), where=finite_n > 0))
    cv = np.divide(std, mean, out=np.full_like(k, np.nan), where=(finite_n == 3) & (mean > 0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        vmax = np.nanmax(stack, axis=0)
        vmin = np.nanmin(stack, axis=0)
    ratio = np.divide(vmax, vmin, out=np.full_like(k, np.nan),
                      where=(finite_n == 3) & (vmin > 0))
    return ratio, cv

def fit_low_k(k, density, counts, settings):
    finite = np.isfinite(k) & np.isfinite(density) & (k > 0) & (density > 0) & (counts >= settings.min_modes_per_fit_bin)
    indices = np.flatnonzero(finite)
    if len(indices) < settings.min_fit_bins:
        return {"status": "insufficient reliable low-k bins"}
    # Avoid fitting through/above the main spectral peak.
    peak_idx = int(np.nanargmax(density))
    indices = indices[indices < peak_idx]
    if len(indices) < settings.min_fit_bins:
        return {"status": "spectral peak too close to lowest accessible k"}
    indices = indices[:settings.max_fit_bins]
    best = None
    # Report sensitivity across nested low-k fitting windows.
    fits = []
    for n in range(settings.min_fit_bins, len(indices)+1):
        ix = indices[:n]
        r = linregress(np.log(k[ix]), np.log(density[ix]))
        fits.append({"n_bins": n, "alpha": float(r.slope), "alpha_stderr": float(r.stderr),
                     "r_squared": float(r.rvalue**2), "k_min": float(k[ix[0]]), "k_max": float(k[ix[-1]])})
    selected = max(
        fits,
        key=lambda x: (x["r_squared"], x["n_bins"])
    )

    # Make an independent copy before attaching the complete list of fits.
    # Otherwise the selected dictionary indirectly contains itself,
    # which cannot be serialized to JSON.
    best = dict(selected)

    best["status"] = (
        "fit completed; finite-volume diagnostic, "
        "not a binary proof of hyperuniformity"
    )
    best["fit_sensitivity"] = fits

    return best


def write_csv(path, columns):
    keys = list(columns)
    n = len(columns[keys[0]])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(n):
            w.writerow([columns[k][i] for k in keys])


def analyze(path: Path, output_root: Path, settings: Settings):
    print(f"\nAnalyzing {path.name}")
    out = output_root / path.stem
    out.mkdir(parents=True, exist_ok=True)
    arr, values, read_mode = read_binary(path)
    solid_value = max(values) if settings.solid_value is None else settings.solid_value
    if solid_value not in values:
        raise ValueError(f"{path.name}: solid value {solid_value} absent; found {values}")

    shape = tuple(int(v) for v in arr.shape)
    field, phi, window_power = prepare_field(arr, solid_value, settings.window, settings.tukey_alpha)
    del arr; gc.collect()
    edges, kz, ky, kx = choose_edges(shape, settings.voxel_um, settings.bins)
    print(f"  shape={shape}; solid fraction={phi:.5f}; FFT...")
    F = fft.rfftn(field, workers=settings.workers)
    field_variance_sum = float(np.sum(field.astype(np.float64)**2))
    del field; gc.collect()

    spectra = accumulate_spectra(F, shape, settings.voxel_um, edges, kz, ky, kx,
                                 window_power, settings.cone_half_angle_deg)
    del F; gc.collect()
    k = 0.5 * (edges[:-1] + edges[1:])
    radial = spectra["radial"]
    fit = fit_low_k(k, radial["mean"], radial["count"], settings)

    axes = ("x", "y", "z")
    axis_density = {a: spectra[a]["mean"] for a in axes}
    axis_counts = {a: spectra[a]["count"] for a in axes}
    axis_peaks = {a: spectrum_peak(k, axis_density[a], axis_counts[a],
                                   settings.min_modes_per_fit_bin) for a in axes}
    radial_peak = spectrum_peak(k, radial["mean"], radial["count"],
                                settings.min_modes_per_fit_bin)
    anisotropy_ratio, anisotropy_cv = directional_anisotropy(
        k, axis_density, axis_counts, settings.min_modes_per_fit_bin)

    write_csv(out / "spectral_density_radial.csv", {
        "k_rad_per_um": k,
        "spatial_frequency_cycles_per_um": k/(2*np.pi),
        "structural_wavelength_um": np.divide(2*np.pi, k, out=np.full_like(k, np.nan), where=k>0),
        "spectral_density_um3": radial["mean"],
        "standard_error_um3": radial["stderr"],
        "symmetry_weighted_mode_count": radial["count"],
    })
    write_csv(out / "spectral_density_principal_axes.csv", {
        "k_rad_per_um": k,
        "spatial_frequency_cycles_per_um": k/(2*np.pi),
        "structural_wavelength_um": np.divide(2*np.pi, k, out=np.full_like(k, np.nan), where=k>0),
        "x_density_um3": spectra["x"]["mean"], "x_standard_error_um3": spectra["x"]["stderr"], "x_mode_count": spectra["x"]["count"],
        "y_density_um3": spectra["y"]["mean"], "y_standard_error_um3": spectra["y"]["stderr"], "y_mode_count": spectra["y"]["count"],
        "z_density_um3": spectra["z"]["mean"], "z_standard_error_um3": spectra["z"]["stderr"], "z_mode_count": spectra["z"]["count"],
        "max_to_min_axis_ratio": anisotropy_ratio,
        "axis_coefficient_of_variation": anisotropy_cv,
    })

    physical_size = [shape[i]*settings.voxel_um[i] for i in range(3)]
    meta = {
        "input_file": str(path), "shape_zyx": shape, "physical_size_um_zyx": physical_size,
        "binary_values": values, "solid_value": solid_value, "solid_volume_fraction": phi,
        "array_order": "z,y,x", "voxel_um_zyx": settings.voxel_um, "read_mode": read_mode,
        "window": settings.window, "window_power_correction": window_power,
        "normalization": "voxel_volume/N/window_power * abs(unnormalized FFT)^2",
        "fft": "scipy.fft.rfftn; omitted negative-x modes restored by multiplicity weights",
        "directional_definition": f"double cones around +/-x, +/-y, +/-z; half-angle {settings.cone_half_angle_deg} degrees",
        "radial_peak": radial_peak, "principal_axis_peaks": axis_peaks,
        # Keep old keys for backward compatibility with comparison_plot.
        "peak_k_rad_per_um": radial_peak["k_rad_per_um"],
        "peak_structural_length_um_2pi_over_k": radial_peak["length_um"],
        "low_k_fit": fit, "settings": asdict(settings),
        "software": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                     "tifffile": tifffile.__version__, "platform": platform.platform()},
        "notes": [
            "k=0 is excluded from peaks and fits.",
            "Principal-axis spectra are cone averages, not single-line FFT cuts; this gives much better mode statistics.",
            "Directional spectra describe wavevector directions: a z-cone probes structural variation along z.",
            "Cone averages overlap if half-angle exceeds 45 degrees; keep the default 30 degrees for disjoint principal-axis cones.",
            "The highest-k radial shells are geometrically incomplete on a Cartesian FFT grid and should not be used for isotropy claims.",
            "Low-k fitting is a finite-volume diagnostic, not standalone proof of hyperuniformity.",
            "Windowing is a boundary-leakage sensitivity analysis and can broaden peaks.",
            "Mode counts include restored rFFT symmetry partners; reported standard errors are descriptive bin measures.",
        ],
        "field_squared_sum_for_QC": field_variance_sum,
    }
    (out / "analysis_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    colors = {"x": "#D55E00", "y": "#009E73", "z": "#0072B2"}
    labels = {"x": "x axis", "y": "y axis", "z": "z axis"}
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.2))

    vr = (k > 0) & np.isfinite(radial["mean"]) & (radial["mean"] > 0)
    ax[0,0].loglog(k[vr], radial["mean"][vr], color="black", lw=2.2, label="spherical average")
    for a in axes:
        v = (k > 0) & np.isfinite(axis_density[a]) & (axis_density[a] > 0) & (axis_counts[a] >= settings.min_modes_per_fit_bin)
        ax[0,0].loglog(k[v], axis_density[a][v], color=colors[a], lw=2.0, label=labels[a])
    ax[0,0].set(title=f"{path.stem}: radial and principal-axis spectra",
                xlabel=r"$k$ (rad µm$^{-1}$)", ylabel=r"spectral density (µm$^3$)")
    ax[0,0].legend(); ax[0,0].grid(True, which="both", alpha=.25)

    for a in axes:
        v = np.isfinite(axis_density[a]) & (axis_counts[a] >= settings.min_modes_per_fit_bin)
        ax[0,1].plot(k[v], axis_density[a][v], color=colors[a], lw=2.0, label=labels[a])
        pk = axis_peaks[a]
        if np.isfinite(pk["k_rad_per_um"]):
            ax[0,1].axvline(pk["k_rad_per_um"], color=colors[a], ls="--", alpha=.75)
    ax[0,1].set(title="Principal-axis spectra and discrete peaks",
                xlabel=r"$k$ (rad µm$^{-1}$)", ylabel=r"spectral density (µm$^3$)")
    ax[0,1].legend(); ax[0,1].grid(True, alpha=.25)
    ax[0,1].set_xlim(left=10.0, right=60)

    va = np.isfinite(anisotropy_ratio)
    ax[1,0].plot(k[va], anisotropy_ratio[va], color="#7A3E9D", lw=2)
    ax[1,0].axhline(1.0, color="0.35", ls="--", lw=1)
    ax[1,0].set(title="Directional anisotropy: max/min axis spectrum",
                xlabel=r"$k$ (rad µm$^{-1}$)", ylabel="max / min")
    ax[1,0].grid(True, alpha=.25)

    lengths = []
    resolutions = []

    k_bin_width = float(np.mean(np.diff(edges)))

    for a in axes:
        pk = axis_peaks[a]

        if np.isfinite(pk["k_rad_per_um"]):
            k_peak = pk["k_rad_per_um"]

            length_nm = 1000 * (2 * np.pi / k_peak)

            resolution_nm = (
                1000
                * np.pi
                * k_bin_width
                / k_peak**2
            )
        else:
            length_nm = np.nan
            resolution_nm = np.nan

        lengths.append(length_nm)
        resolutions.append(resolution_nm)

    bars = ax[1,1].bar(
        list(axes),
        lengths,
        yerr=resolutions,
        capsize=4,
        color=[colors[a] for a in axes],
    )

    ax[1,1].set(
        title="Peak structural length by axis",
        xlabel="Wavevector axis",
        ylabel=r"$2\pi/k_{peak}$ (nm)",
    )

    ax[1,1].grid(True, axis="y", alpha=.25)

    for bar, value, resolution in zip(bars, lengths, resolutions):
        if np.isfinite(value):
            ax[1,1].text(
                bar.get_x() + bar.get_width()/4,
                value + resolution,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(out / "spectral_density_principal_axes.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("  axis peak lengths (nm): " + ", ".join(f"{a}={1000*axis_peaks[a]['length_um']:.1f}" for a in axes))
    print(f"  saved {out}; radial peak length={1000*radial_peak['length_um']:.1f} nm; low-k: {fit.get('status')}")
    return meta


def comparison_plot(metas, output_root):
    """
    Compare spectral densities using:

    Colour:
        DB          dark brown
        DarkGreen   dark green
        Turquoise   turquoise
        Yellow      yellow

    Line style:
        full volume solid
        upper half  dashed
        lower half  dotted
    """

    sample_colors = {
        "DB": "#C47429",
        "DarkGreen": "#36808A",
        "Turquoise": "#9BD4B0",
        "Yellow": "#FADE8C",
    }

    line_styles = {
        "full": "-",
        "upper": "--",
        "lower": ":",
    }

    def identify_sample(stem):
        """
        Determine the colour patch and volume section from the filename stem.

        Examples:
            DB                  -> DB, full
            DB_UpperHalf        -> DB, upper
            DB_LowerHalf        -> DB, lower
            DarkGreen_UpperHalf -> DarkGreen, upper
        """

        if stem.endswith("_UpperHalf"):
            base_name = stem.removesuffix("_UpperHalf")
            section = "upper"
            display_section = "upper half"

        elif stem.endswith("_LowerHalf"):
            base_name = stem.removesuffix("_LowerHalf")
            section = "lower"
            display_section = "lower half"

        else:
            base_name = stem
            section = "full"
            display_section = "full volume"

        return base_name, section, display_section

    # Sort samples consistently:
    # DB full, DB upper, DB lower, DarkGreen full, ...
    color_order = {
        "DB": 0,
        "DarkGreen": 1,
        "Turquoise": 2,
        "Yellow": 3,
    }

    section_order = {
        "full": 0,
        "upper": 1,
        "lower": 2,
    }

    def sorting_key(metadata):
        stem = Path(metadata["input_file"]).stem
        base_name, section, _ = identify_sample(stem)

        return (
            color_order.get(base_name, 999),
            section_order.get(section, 999),
        )

    metas = sorted(metas, key=sorting_key)

    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    summary = []

    for metadata in metas:
        stem = Path(metadata["input_file"]).stem
        base_name, section, display_section = identify_sample(stem)

        csv_path = (
            output_root
            / stem
            / "spectral_density_radial.csv"
        )

        data = np.genfromtxt(
            csv_path,
            delimiter=",",
            names=True,
        )

        k = data["k_rad_per_um"]
        spectral_density = data["spectral_density_um3"]

        valid = (
            (k > 0)
            & (spectral_density > 0)
            & np.isfinite(k)
            & np.isfinite(spectral_density)
        )

        color = sample_colors.get(base_name, "#555555")
        linestyle = line_styles[section]

        ax.loglog(
            k[valid],
            spectral_density[valid],
            color=color,
            linestyle=linestyle,
            linewidth=2.2,
            label=f"{base_name}, {display_section}",
        )

        low_k_fit = metadata["low_k_fit"]

        summary.append({
            "sample": stem,
            "patch": base_name,
            "section": section,
            "solid_volume_fraction":
                metadata["solid_volume_fraction"],
            "peak_k_rad_per_um":
                metadata["peak_k_rad_per_um"],
            "peak_structural_length_nm":
                1000
                * metadata[
                    "peak_structural_length_um_2pi_over_k"
                ],
            "low_k_alpha":
                low_k_fit.get("alpha", ""),
            "low_k_alpha_stderr":
                low_k_fit.get("alpha_stderr", ""),
            "low_k_r_squared":
                low_k_fit.get("r_squared", ""),
            "fit_status":
                low_k_fit.get("status", ""),
        })

    ax.set_xlabel(r"$k$ (rad µm$^{-1}$)")
    ax.set_ylabel(r"spectral density (µm$^3$)")
    ax.set_title("Spectral-density comparison")

    ax.grid(
        True,
        which="both",
        alpha=0.25,
    )

    # First legend: patch colours
    patch_handles = [
        Line2D(
            [0],
            [0],
            color=sample_colors["DB"],
            linewidth=2.5,
            linestyle="-",
            label="DB",
        ),
        Line2D(
            [0],
            [0],
            color=sample_colors["DarkGreen"],
            linewidth=2.5,
            linestyle="-",
            label="Dark green",
        ),
        Line2D(
            [0],
            [0],
            color=sample_colors["Turquoise"],
            linewidth=2.5,
            linestyle="-",
            label="Turquoise",
        ),
        Line2D(
            [0],
            [0],
            color=sample_colors["Yellow"],
            linewidth=2.5,
            linestyle="-",
            label="Yellow",
        ),
    ]

    patch_legend = ax.legend(
        handles=patch_handles,
        title="Patch",
        loc="upper right",
        fontsize=9,
        title_fontsize=9,
        frameon=True,
    )

    ax.add_artist(patch_legend)

    # Second legend: volume-section line styles
    section_handles = [
        Line2D(
            [0],
            [0],
            color="#333333",
            linewidth=2.2,
            linestyle=line_styles["full"],
            label="Full volume",
        ),
        Line2D(
            [0],
            [0],
            color="#333333",
            linewidth=2.2,
            linestyle=line_styles["upper"],
            label="Upper half",
        ),
        Line2D(
            [0],
            [0],
            color="#333333",
            linewidth=2.2,
            linestyle=line_styles["lower"],
            label="Lower half",
        ),
    ]

    ax.legend(
        handles=section_handles,
        title="Depth section",
        loc="lower left",
        fontsize=9,
        title_fontsize=9,
        frameon=True,
    )

    fig.tight_layout()

    comparison_png = (
        output_root
        / "comparison_spectral_density.png"
    )

    # Save into memory first. This avoids occasional Pillow/Windows
    # problems with OneDrive paths containing non-ASCII characters.
    image_buffer = BytesIO()

    fig.savefig(
        image_buffer,
        format="png",
        dpi=240,
        bbox_inches="tight",
    )

    image_buffer.seek(0)
    comparison_png.write_bytes(image_buffer.getvalue())
    image_buffer.close()

    plt.close(fig)

    print(f"Saved comparison plot: {comparison_png}")

    keys = list(summary[0])

    with (
        output_root / "comparison_metrics.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=keys,
        )
        writer.writeheader()
        writer.writerows(summary)



def half_volume_peak_length_plot(metas, output_root):
    """Compare x, y, and z peak structural lengths of upper/lower halves.

    Each panel contains all four samples for one Fourier-space principal axis.
    Sample identity is encoded by colour. Upper and lower halves are separated
    horizontally and additionally distinguished by hatch and edge style.

    The error bars represent half of one radial-k bin transformed to structural
    length around the discrete peak. They are resolution indicators, not
    statistical confidence intervals.
    """
    sample_colors = {
        "DB": "#C47429",
        "DarkGreen": "#36808A",
        "Turquoise": "#9BD4B0",
        "Yellow": "#FADE8C",
    }
    sample_labels = {
        "DB": "DB",
        "DarkGreen": "Dark green",
        "Turquoise": "Turquoise",
        "Yellow": "Yellow",
    }
    sample_order = ["DB", "DarkGreen", "Turquoise", "Yellow"]
    axes_order = ["x", "y", "z"]

    def identify_half(stem):
        if stem.endswith("_UpperHalf"):
            return stem.removesuffix("_UpperHalf"), "upper"
        if stem.endswith("_LowerHalf"):
            return stem.removesuffix("_LowerHalf"), "lower"
        return stem, "full"

    # Collect only half-volume results. Values come from the metadata generated
    # in this same run, so the bars exactly match the reported discrete peaks.
    records = {}
    csv_rows = []
    for metadata in metas:
        stem = Path(metadata["input_file"]).stem
        sample, section = identify_half(stem)
        if section not in ("upper", "lower") or sample not in sample_colors:
            continue

        peaks = metadata.get("principal_axis_peaks", {})
        settings = metadata.get("settings", {})
        shape = metadata.get("shape_zyx", ())
        voxel_um = tuple(metadata.get("voxel_um_zyx", ()))
        requested_bins = int(settings.get("bins", 0))

        # Reconstruct the actual uniform k-bin width exactly as used by the
        # analysis. This avoids treating the nominal requested number of bins
        # as the actual number when choose_edges limits it by FFT resolution.
        if len(shape) == 3 and len(voxel_um) == 3 and requested_bins > 0:
            edges, _, _, _ = choose_edges(shape, voxel_um, requested_bins)
            k_bin_width = float(np.mean(np.diff(edges)))
        else:
            k_bin_width = float("nan")

        records[(sample, section)] = {}
        for axis_name in axes_order:
            peak = peaks.get(axis_name, {})
            k_peak = float(peak.get("k_rad_per_um", np.nan))
            length_um = float(peak.get("length_um", np.nan))
            length_nm = 1000.0 * length_um

            # Propagate +/- half a k-bin through L=2*pi/k. Because the mapping
            # is nonlinear, calculate asymmetric lower/upper length errors.
            if np.isfinite(k_peak) and k_peak > 0 and np.isfinite(k_bin_width):
                k_low = max(k_peak - 0.5 * k_bin_width, np.finfo(float).eps)
                k_high = k_peak + 0.5 * k_bin_width
                length_at_k_low_nm = 1000.0 * 2.0 * np.pi / k_low
                length_at_k_high_nm = 1000.0 * 2.0 * np.pi / k_high
                error_low_nm = max(0.0, length_nm - length_at_k_high_nm)
                error_high_nm = max(0.0, length_at_k_low_nm - length_nm)
            else:
                error_low_nm = np.nan
                error_high_nm = np.nan

            values = {
                "k_peak_rad_per_um": k_peak,
                "peak_length_nm": length_nm,
                "resolution_error_low_nm": error_low_nm,
                "resolution_error_high_nm": error_high_nm,
                "k_bin_width_rad_per_um": k_bin_width,
            }
            records[(sample, section)][axis_name] = values
            csv_rows.append({
                "sample": sample,
                "section": section,
                "axis": axis_name,
                **values,
            })

    expected = [(sample, section) for sample in sample_order
                for section in ("upper", "lower")]
    missing = [f"{sample}_{section}" for sample, section in expected
               if (sample, section) not in records]
    if missing:
        warnings.warn(
            "Half-volume peak plot is missing: " + ", ".join(missing)
            + ". Missing bars will be left empty."
        )

    fig, panel_axes = plt.subplots(
        1, 3, figsize=(15.5, 5.4), sharey=True, constrained_layout=True
    )
    x_positions = np.arange(len(sample_order), dtype=float)
    bar_width = 0.34
    section_offsets = {"upper": -bar_width / 2, "lower": bar_width / 2}
    section_hatches = {"upper": "///", "lower": "..."}
    section_edgecolors = {"upper": "#222222", "lower": "#666666"}

    all_finite_lengths = []
    all_upper_errors = []

    for panel_axis, axis_name in zip(panel_axes, axes_order):
        for sample_index, sample in enumerate(sample_order):
            for section in ("upper", "lower"):
                result = records.get((sample, section), {}).get(axis_name, {})
                value = float(result.get("peak_length_nm", np.nan))
                error_low = float(result.get("resolution_error_low_nm", np.nan))
                error_high = float(result.get("resolution_error_high_nm", np.nan))
                x = sample_index + section_offsets[section]

                if not np.isfinite(value):
                    continue

                panel_axis.bar(
                    x,
                    value,
                    width=bar_width,
                    color=sample_colors[sample],
                    edgecolor=section_edgecolors[section],
                    linewidth=1.15,
                    hatch=section_hatches[section],
                    alpha=0.96,
                    zorder=3,
                )
                if np.isfinite(error_low) and np.isfinite(error_high):
                    panel_axis.errorbar(
                        x,
                        value,
                        yerr=np.array([[error_low], [error_high]]),
                        fmt="none",
                        ecolor="#222222",
                        elinewidth=1.1,
                        capsize=3.5,
                        capthick=1.1,
                        zorder=5,
                    )
                panel_axis.text(
                    x,
                    value + (error_high if np.isfinite(error_high) else 0.0) + 1.5,
                    f"{value:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    rotation=90,
                )
                all_finite_lengths.append(value)
                all_upper_errors.append(error_high if np.isfinite(error_high) else 0.0)

        importance = " (primary comparison)" if axis_name == "y" else ""
        panel_axis.set_title(
            f"{axis_name.upper()}-axis peak lengths{importance}",
            fontweight="bold" if axis_name == "y" else "normal",
        )
        panel_axis.set_xticks(x_positions)
        panel_axis.set_xticklabels([sample_labels[s] for s in sample_order], rotation=20, ha="right")
        panel_axis.set_xlabel("Sample")
        panel_axis.grid(True, axis="y", alpha=0.25, zorder=0)
        panel_axis.set_axisbelow(True)

        if axis_name == "y":
            for spine in panel_axis.spines.values():
                spine.set_linewidth(1.8)
                spine.set_color("#333333")

    panel_axes[0].set_ylabel(r"Peak structural length $2\pi/k_{peak}$ (nm)")

    if all_finite_lengths:
        ymax = max(v + e for v, e in zip(all_finite_lengths, all_upper_errors))
        for panel_axis in panel_axes:
            panel_axis.set_ylim(0, 1.18 * ymax)

    sample_handles = [
        Line2D([0], [0], marker="s", linestyle="none", markersize=10,
               markerfacecolor=sample_colors[sample], markeredgecolor="#333333",
               label=sample_labels[sample])
        for sample in sample_order
    ]
    section_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=section_edgecolors[section],
                      hatch=section_hatches[section], linewidth=1.2,
                      label=f"{section.capitalize()} half")
        for section in ("upper", "lower")
    ]

    sample_legend = panel_axes[2].legend(
        handles=sample_handles, title="Sample", loc="upper right",
        fontsize=8.5, title_fontsize=9, frameon=True,
    )
    panel_axes[2].add_artist(sample_legend)
    panel_axes[2].legend(
        handles=section_handles,
        title="Depth section",
        loc="lower right",
        fontsize=8.5,
        title_fontsize=9,
        frameon=True,
    )

    fig.suptitle(
        "Principal-axis peak structural lengths of upper and lower half volumes",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.015,
        "Error bars show half-bin peak-location resolution, not statistical uncertainty.",
        ha="center",
        fontsize=9,
    )

    output_png = output_root / "comparison_half_volume_principal_axis_peak_lengths.png"
    image_buffer = BytesIO()
    fig.savefig(image_buffer, format="png", dpi=260, bbox_inches="tight")
    image_buffer.seek(0)
    output_png.write_bytes(image_buffer.getvalue())
    image_buffer.close()
    plt.close(fig)

    output_csv = output_root / "comparison_half_volume_principal_axis_peak_lengths.csv"
    if csv_rows:
        with output_csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)

    print(f"Saved half-volume principal-axis peak plot: {output_png}")
    print(f"Saved half-volume principal-axis peak table: {output_csv}")

def main():
    a = parse_args()
    settings = Settings(voxel_um=tuple(v/1000 for v in a.voxel_nm), solid_value=a.solid_value,
                        bins=a.bins, window=a.window, tukey_alpha=a.tukey_alpha, workers=a.workers)
    a.output_root.mkdir(parents=True, exist_ok=True)
    files = discover_files(a.input_root, a.only)
    print(f"Found {len(files)} volume(s). Output: {a.output_root}")
    metas, failures = [], []
    for path in files:
        try:
            metas.append(analyze(path, a.output_root, settings))
        except Exception as exc:
            warnings.warn(f"FAILED {path.name}: {exc}")
            failures.append({"file": str(path), "error": repr(exc)})
            gc.collect()
    if metas:
        comparison_plot(metas, a.output_root)
        half_volume_peak_length_plot(metas, a.output_root)
    run = {"analyzed": [m["input_file"] for m in metas], "failures": failures, "settings": asdict(settings)}
    (a.output_root / "run_summary.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nCompleted: {len(metas)} succeeded, {len(failures)} failed.")
    if failures:
        print("See run_summary.json for errors.")

if __name__ == "__main__":
    main()
