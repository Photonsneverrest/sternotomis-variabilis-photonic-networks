#!/usr/bin/env python3
"""
Compare full-volume beetle tomography spectral densities with the radial
UD-SHU centre structure factor multiplied by the absolute-square sphere
form factor, for configurations 0000-0006.

Uses the physical scales recorded by the previous direct decorated-geometry
comparison so the two comparison figures use identical horizontal scaling.
Because S(q)|F(q)|^2 is dimensionless while tomography spectral density has
units of volume, each proxy curve receives one fitted positive amplitude
factor in log space. This is a shape comparison, not an absolute prediction
of tomography spectral-density amplitude.

No FDTD simulations are launched. Inputs are read-only. Results are written
to a new timestamped directory beneath 03_PRE_FDTD_SPECTRAL_COMPARISON.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(
    r"C:\Users\SchwarzN\OneDrive - Université de Fribourg"
    r"\Institution\P6_Princeton"
)
PREPARATION_PLAN = (
    PROJECT_ROOT / "FDTD_Periodic_UnitCells"
    / "SHU4000_Multicolour_Orange_Ensemble"
    / "00_MANIFESTS" / "preparation_plan.json"
)
COORDINATE_DIRECTORY = (
    PROJECT_ROOT / "SternotominisVaribailis"
    / "SamDawley_ReferenceStructures" / "N_4000"
)
TOMOGRAPHY_ROOT = (
    PROJECT_ROOT / "SternotominisVaribailis"
    / "SpectralDensity_Results" / "Voxel126A"
)
OUTPUT_ROOT = (
    PROJECT_ROOT / "Structural_Analysis_Results"
    / "SHU4000_Multicolour_Rework"
    / "03_PRE_FDTD_SPECTRAL_COMPARISON"
)

CONFIGS = list(range(7))
SAMPLES = {
    "DarkGreen": 28.443533,
    "Turquoise": 26.275270,
    "Yellow": 20.084468,
    "DB": 19.198159,
}
PHI = 0.63
NMAX = 14
MIN_MULTIPLICITY = 12
K_RANGE = (10.0, 100.0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_previous_scales():
    manifests = list(OUTPUT_ROOT.glob("comparison_*/comparison_manifest.json"))
    if not manifests:
        raise FileNotFoundError(
            "No previous direct-geometry comparison manifest found beneath "
            f"{OUTPUT_ROOT}. Run compare_shu4000_decorated_spectral_density.py first."
        )
    manifest_path = max(manifests, key=lambda p: p.stat().st_mtime)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scales = {}
    for sample in SAMPLES:
        try:
            scales[sample] = float(
                manifest["sample_scales"][sample]["scale_um_per_source_unit"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Previous manifest {manifest_path} has no usable scale for {sample}."
            ) from exc
    return manifest_path, manifest, scales


def load_coordinates():
    plan = json.loads(PREPARATION_PLAN.read_text(encoding="utf-8"))
    entries = plan.get("coordinates")
    if not isinstance(entries, list):
        raise ValueError("Preparation plan has no 'coordinates' list.")
    by_config = {int(x["config"]): x for x in entries}

    data = {}
    for config in CONFIGS:
        if config not in by_config:
            raise ValueError(f"Preparation plan lacks config {config}.")
        entry = by_config[config]
        path = Path(entry["path"])
        if not path.is_file():
            path = COORDINATE_DIRECTORY / Path(entry["path"]).name
        if not path.is_file():
            raise FileNotFoundError(path)

        expected = str(entry["sha256"]).lower()
        actual = sha256_file(path).lower()
        if expected != actual:
            raise RuntimeError(
                f"Coordinate hash mismatch for config {config}: {path}\n"
                f"Expected {expected}\nActual   {actual}"
            )

        lines = [
            x.strip()
            for x in path.read_text(encoding="utf-8-sig").splitlines()
            if x.strip()
        ]
        if not lines or int(lines[0].split()[0]) != 3:
            raise ValueError(f"Invalid 3D coordinate file: {path}")
        basis = np.array(
            [[float(v) for v in lines[i].split()[:3]] for i in range(1, 4)],
            dtype=float,
        )
        points = np.array(
            [[float(v) for v in line.split()[:3]] for line in lines[4:]],
            dtype=float,
        )
        if points.shape != (4000, 3):
            raise ValueError(
                f"Config {config}: expected 4000 centres, found {points.shape}."
            )
        if not np.allclose(basis, np.diag(np.diag(basis)),
                           rtol=1e-10, atol=1e-12):
            raise ValueError(f"Config {config}: non-orthogonal basis unsupported.")
        lengths = np.diag(basis)
        fractional = (points / lengths) % 1.0
        radius = (
            3.0 * PHI * float(np.prod(lengths)) / (4.0 * np.pi * len(points))
        ) ** (1.0 / 3.0)
        data[config] = {
            "path": path,
            "hash": actual,
            "basis": basis,
            "points": points,
            "lengths": lengths,
            "radius": radius,
        }
    return data


def radial_structure_factor(basis, points):
    """
    Compute S(q)=|sum_j exp(-i q.r_j)|^2/N on reciprocal-lattice vectors,
    then radially average by reciprocal-shell multiplicity.
    """
    reciprocal = 2.0 * np.pi * np.linalg.inv(basis).T
    hkl = np.array(
        [
            (i, j, k)
            for i in range(-NMAX, NMAX + 1)
            for j in range(-NMAX, NMAX + 1)
            for k in range(-NMAX, NMAX + 1)
            if (i, j, k) != (0, 0, 0)
        ],
        dtype=int,
    )
    kv = hkl @ reciprocal.T
    q = np.linalg.norm(kv, axis=1)
    structure = np.empty(len(q), dtype=float)

    for start in range(0, len(q), 256):
        block = kv[start:start + 256]
        phase = points @ block.T
        rho = np.exp(-1j * phase).sum(axis=0)
        structure[start:start + 256] = np.abs(rho) ** 2 / len(points)

    dq = float(np.min(np.linalg.norm(reciprocal, axis=0)))
    edges = np.arange(0.0, q.max() + dq, dq)
    bins = np.digitize(q, edges) - 1
    q_centres = 0.5 * (edges[:-1] + edges[1:])
    radial = np.full(len(q_centres), np.nan)
    counts = np.zeros(len(q_centres), dtype=int)

    for i in range(len(q_centres)):
        values = structure[bins == i]
        counts[i] = len(values)
        if len(values):
            radial[i] = values.mean()

    # Sphere amplitude F(x)=3(sin(x)-x cos(x))/x^3; use |F|^2.
    x = q_centres * float(np.median([
        (3.0 * PHI * abs(np.linalg.det(basis)) / (4.0 * np.pi * 4000))
        ** (1.0 / 3.0)
    ]))
    form_factor_sq = np.ones_like(x)
    nonzero = np.abs(x) > 1e-12
    amplitude = np.empty_like(x)
    amplitude[nonzero] = (
        3.0 * (
            np.sin(x[nonzero]) - x[nonzero] * np.cos(x[nonzero])
        ) / x[nonzero] ** 3
    )
    amplitude[~nonzero] = 1.0
    form_factor_sq = np.abs(amplitude) ** 2

    proxy = radial * form_factor_sq
    valid = (
        np.isfinite(proxy)
        & (counts >= MIN_MULTIPLICITY)
        & (q_centres > 0)
        & (proxy > 0)
    )
    proxy[~valid] = np.nan

    return q_centres, radial, form_factor_sq, proxy, counts


def load_tomography(sample):
    path = TOMOGRAPHY_ROOT / sample / "spectral_density_radial.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path).replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["k_rad_per_um", "spectral_density_um3"])
    df = df[
        (df["k_rad_per_um"] >= K_RANGE[0])
        & (df["k_rad_per_um"] <= K_RANGE[1])
        & (df["spectral_density_um3"] > 0)
    ].copy()
    return df, path


def fit_amplitude(k_model, proxy_model, target):
    """
    Fit a single multiplicative amplitude in log space over the common
    10-100 rad/um interval. No horizontal rescaling is performed here.
    """
    valid = (
        np.isfinite(k_model)
        & np.isfinite(proxy_model)
        & (proxy_model > 0)
        & (k_model >= K_RANGE[0])
        & (k_model <= K_RANGE[1])
    )
    km = k_model[valid]
    ym = proxy_model[valid]
    if len(km) < 8:
        raise RuntimeError("Too few proxy points overlap the target k interval.")

    target_k = target["k_rad_per_um"].to_numpy(float)
    target_y = target["spectral_density_um3"].to_numpy(float)
    order = np.argsort(target_k)
    target_k, target_y = target_k[order], target_y[order]

    inside = (km >= target_k.min()) & (km <= target_k.max())
    km, ym = km[inside], ym[inside]
    if len(km) < 8:
        raise RuntimeError("Too few proxy points overlap the tomography data.")

    yt = np.interp(km, target_k, target_y)
    good = np.isfinite(yt) & (yt > 0) & np.isfinite(ym) & (ym > 0)
    if good.sum() < 8:
        raise RuntimeError("Too few positive points for amplitude fitting.")

    log_offset = float(np.mean(np.log(yt[good]) - np.log(ym[good])))
    amplitude = float(np.exp(log_offset))
    log_rmse = float(np.sqrt(np.mean(
        (np.log(yt[good]) - (np.log(ym[good]) + log_offset)) ** 2
    )))
    return amplitude, log_rmse, int(good.sum())


def main():
    if not PREPARATION_PLAN.is_file():
        raise FileNotFoundError(PREPARATION_PLAN)

    previous_manifest_path, previous_manifest, scales = load_previous_scales()
    structures = load_coordinates()

    # Calculate each configuration's source-space proxy once.
    source_curves = {}
    summary_rows = []
    print("Using physical scales from:")
    print(f"  {previous_manifest_path}")

    for config, item in structures.items():
        print(f"Calculating S(q)|F_sphere(q)|^2 for config {config:04d}")
        q, srad, fsq, proxy, counts = radial_structure_factor(
            item["basis"], item["points"]
        )
        source_curves[config] = {
            "q": q,
            "S": srad,
            "F2": fsq,
            "proxy": proxy,
        }
        summary_rows.append({
            "config": config,
            "coordinate_file": str(item["path"]),
            "coordinate_sha256": item["hash"],
            "sphere_radius_source_units": item["radius"],
            "reciprocal_shells": int(np.count_nonzero(counts)),
            "proxy_valid_shells": int(np.count_nonzero(np.isfinite(proxy))),
        })

    out_root = OUTPUT_ROOT / "STRUCTURE_FACTOR_FORM_FACTOR_COMPARISON"
    out_root.mkdir(parents=True, exist_ok=True)
    run_name = datetime.now().strftime("comparison_%Y%m%d_%H%M%S")
    out_dir = out_root / run_name
    out_dir.mkdir(parents=False, exist_ok=False)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    axes = axes.ravel()
    curve_rows = []
    fit_rows = []

    for ax, sample in zip(axes, SAMPLES):
        target, target_path = load_tomography(sample)
        ax.plot(
            target["k_rad_per_um"],
            target["spectral_density_um3"],
            color="black",
            linewidth=2.5,
            label="Tomography (full volume)",
            zorder=10,
        )

        scale = scales[sample]
        for config in CONFIGS:
            source = source_curves[config]
            k_physical = source["q"] / scale
            proxy = source["proxy"]

            amplitude, log_rmse, nfit = fit_amplitude(
                k_physical, proxy, target
            )
            scaled_proxy = proxy * amplitude

            valid = (
                np.isfinite(k_physical)
                & np.isfinite(scaled_proxy)
                & (k_physical >= K_RANGE[0])
                & (k_physical <= K_RANGE[1])
                & (scaled_proxy > 0)
            )
            ax.plot(
                k_physical[valid],
                scaled_proxy[valid],
                linewidth=1.1,
                alpha=0.82,
                label=f"UD-SHU {config:04d}",
            )

            fit_rows.append({
                "sample": sample,
                "config": config,
                "scale_um_per_source_unit": scale,
                "amplitude_factor_to_tomography_units": amplitude,
                "log_rmse": log_rmse,
                "fit_points": nfit,
            })
            for k, raw, scaled in zip(
                k_physical[valid], proxy[valid], scaled_proxy[valid]
            ):
                curve_rows.append({
                    "sample": sample,
                    "config": config,
                    "scale_um_per_source_unit": scale,
                    "k_rad_per_um": float(k),
                    "S_times_F2_dimensionless": float(raw),
                    "amplitude_factor": amplitude,
                    "scaled_proxy_for_shape_comparison_um3": float(scaled),
                })

        ax.axvline(
            SAMPLES[sample],
            color="black",
            linestyle="--",
            linewidth=1.0,
            alpha=0.65,
            label=f"Tomography fitted peak: {SAMPLES[sample]:.2f}",
        )
        ax.set_title(
            f"{sample} | scale = {scale:.5f} µm/source-unit",
            fontsize=11,
        )
        ax.set_xlim(*K_RANGE)
        ax.set_yscale("log")
        ax.set_xlabel(r"$k$ (rad/$\mu$m)")
        ax.set_ylabel(r"Scaled $S(k)|F_{\rm sphere}(k)|^2$ (shape comparison)")
        ax.grid(True, which="both", alpha=0.22)
        ax.legend(fontsize=7, ncol=2, loc="best")

    fig.suptitle(
        "UD-SHU centre structure factor × sphere form factor vs beetle tomography\n"
        "Configurations 0000-0006 | full-volume Voxel126A targets",
        fontsize=14,
    )

    png = out_dir / "UD_SHU_S_times_sphere_form_factor_vs_tomography.png"
    pdf = out_dir / "UD_SHU_S_times_sphere_form_factor_vs_tomography.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)

    pd.DataFrame(summary_rows).to_csv(
        out_dir / "configuration_input_summary.csv", index=False
    )
    pd.DataFrame(fit_rows).to_csv(
        out_dir / "per_sample_config_amplitude_fit.csv", index=False
    )
    pd.DataFrame(curve_rows).to_csv(
        out_dir / "scaled_structure_factor_form_factor_curves.csv", index=False
    )

    manifest = {
        "status": "PRE_FDTD_PROXY_COMPARISON_COMPLETE",
        "fdtd_launched": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "previous_direct_comparison_manifest": str(previous_manifest_path),
        "physical_scales_reused_um_per_source_unit": scales,
        "target_datasets": {
            sample: str(TOMOGRAPHY_ROOT / sample / "spectral_density_radial.csv")
            for sample in SAMPLES
        },
        "method": (
            "Radial average of centre structure factor S(q)=|sum exp(-iq.r)|^2/N "
            "multiplied by the absolute-square spherical form factor "
            "|3(sin(qR)-qR cos(qR))/(qR)^3|^2."
        ),
        "sphere_volume_fraction_used_for_radius": PHI,
        "reciprocal_lattice_index_limit": NMAX,
        "minimum_shell_multiplicity": MIN_MULTIPLICITY,
        "amplitude_treatment": (
            "Each sample/configuration curve is multiplied by one fitted positive "
            "amplitude factor minimizing log-space residuals over the common "
            "10-100 rad/um interval. This is necessary because S*|F|^2 is "
            "dimensionless whereas tomography spectral density has units um^3. "
            "It is a shape comparison, not an absolute-amplitude prediction."
        ),
        "output_files": [
            png.name,
            pdf.name,
            "configuration_input_summary.csv",
            "per_sample_config_amplitude_fit.csv",
            "scaled_structure_factor_form_factor_curves.csv",
        ],
    }
    (out_dir / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print("\nCOMPLETED — no FDTD simulations launched.")
    print(f"Output directory: {out_dir}")
    print(f"PNG: {png}")
    print(f"PDF: {pdf}")
    print("\nAmplitude-fit log-RMSE by sample/configuration:")
    print(pd.DataFrame(fit_rows).pivot(
        index="config", columns="sample", values="log_rmse"
    ).to_string())


if __name__ == "__main__":
    main()
