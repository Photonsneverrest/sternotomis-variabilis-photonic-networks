#!/usr/bin/env python
"""Validate periodic normal-incidence FDTD reflectance against an analytical DBR.

Designed for Tidy3D 2.12.x. The test uses a lossless quarter-wave distributed
Bragg reflector (DBR), periodic transverse boundaries, a -y plane wave, and
upper/lower flux monitors. It compares FDTD R/T with a transfer-matrix result.

Examples
--------
python validate_periodic_dbr.py analytic
python validate_periodic_dbr.py preview
python validate_periodic_dbr.py estimate
python validate_periodic_dbr.py run --yes-run
python validate_periodic_dbr.py postprocess
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import tidy3d as td
    from tidy3d import web
except Exception as exc:
    raise RuntimeError(
        "Tidy3D could not be imported. Activate tidy3d_env and set "
        "PYTHONNOUSERSITE=1 before running this script."
    ) from exc


def cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["analytic", "preview", "estimate", "run", "postprocess"])
    p.add_argument("--output-root", type=Path, default=Path("DBR_validation"))
    p.add_argument("--sample-name", default="DBR_QW_8pairs")
    p.add_argument("--lambda0-nm", type=float, default=650.0)
    p.add_argument("--n-high", type=float, default=2.00)
    p.add_argument("--n-low", type=float, default=1.45)
    p.add_argument("--n-ambient", type=float, default=1.00)
    p.add_argument("--n-substrate", type=float, default=1.00)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--first-layer", choices=["high", "low"], default="high")
    p.add_argument("--wavelength-min-nm", type=float, default=400.0)
    p.add_argument("--wavelength-max-nm", type=float, default=950.0)
    p.add_argument("--source-min-nm", type=float, default=350.0)
    p.add_argument("--source-max-nm", type=float, default=1050.0)
    p.add_argument("--n-wavelengths", type=int, default=251)
    p.add_argument("--grid-dl-nm", type=float, default=10.0)
    p.add_argument("--run-time-ps", type=float, default=10.0)
    p.add_argument("--shutoff", type=float, default=1e-7)
    p.add_argument("--air-buffer-um", type=float, default=0.8)
    p.add_argument("--pml-layers", type=int, default=12)
    p.add_argument("--yes-run", action="store_true")
    return p


def validate(a):
    for name in ("lambda0_nm", "n_high", "n_low", "n_ambient", "n_substrate",
                 "wavelength_min_nm", "wavelength_max_nm", "source_min_nm",
                 "source_max_nm", "grid_dl_nm", "run_time_ps", "air_buffer_um"):
        if getattr(a, name) <= 0:
            raise ValueError(f"--{name.replace('_','-')} must be positive")
    if a.pairs < 1 or a.n_wavelengths < 3:
        raise ValueError("--pairs must be >=1 and --n-wavelengths >=3")
    if not a.wavelength_min_nm < a.wavelength_max_nm:
        raise ValueError("wavelength minimum must be smaller than maximum")
    if not a.source_min_nm <= a.wavelength_min_nm or not a.source_max_nm >= a.wavelength_max_nm:
        raise ValueError("source band must cover the monitor wavelength band")


def wavelengths(a):
    return np.linspace(a.wavelength_min_nm, a.wavelength_max_nm, a.n_wavelengths)


def layer_stack(a):
    d_h_um = (a.lambda0_nm / 1000.0) / (4.0 * a.n_high)
    d_l_um = (a.lambda0_nm / 1000.0) / (4.0 * a.n_low)
    pair = [(a.n_high, d_h_um, "H"), (a.n_low, d_l_um, "L")]
    if a.first_layer == "low":
        pair = pair[::-1]
    return pair * a.pairs


def transfer_matrix_rt(wavelength_nm, layers, n0, ns):
    """Normal-incidence lossless characteristic-matrix R and T."""
    wavelength_um = np.asarray(wavelength_nm, dtype=float) / 1000.0
    R = np.empty_like(wavelength_um)
    T = np.empty_like(wavelength_um)
    for j, lam in enumerate(wavelength_um):
        M = np.eye(2, dtype=complex)
        for n_i, d_i, _ in layers:
            delta = 2.0 * np.pi * n_i * d_i / lam
            c, s = np.cos(delta), np.sin(delta)
            Mi = np.array([[c, 1j * s / n_i], [1j * n_i * s, c]], dtype=complex)
            M = M @ Mi
        B = M[0, 0] + M[0, 1] * ns
        C = M[1, 0] + M[1, 1] * ns
        r = (n0 * B - C) / (n0 * B + C)
        t = 2.0 * n0 / (n0 * B + C)
        R[j] = abs(r) ** 2
        T[j] = (ns / n0) * abs(t) ** 2
    return R, T


def frequencies(a):
    wl = wavelengths(a)
    return wl, td.C_0 / (wl / 1000.0)


def build_simulation(a, reference=False):
    layers = layer_stack(a)
    total_thickness = sum(d for _, d, _ in layers)
    sim_y = total_thickness + 2.0 * a.air_buffer_um + 2.0 * 0.45
    slab_top = total_thickness / 2.0
    slab_bottom = -total_thickness / 2.0
    source_y = slab_top + 0.55 * a.air_buffer_um
    refl_y = slab_top + 0.25 * a.air_buffer_um
    tran_y = slab_bottom - 0.25 * a.air_buffer_um

    wl, freqs = frequencies(a)
    fmin = td.C_0 / (a.source_max_nm / 1000.0)
    fmax = td.C_0 / (a.source_min_nm / 1000.0)
    freq0 = 0.5 * (fmin + fmax)
    fwidth = 0.5 * (fmax - fmin)

    source = td.PlaneWave(
        center=(0, source_y, 0), size=(td.inf, 0, td.inf), direction="-",
        source_time=td.GaussianPulse(freq0=freq0, fwidth=fwidth), pol_angle=0.0,
        name="plane_wave_minus_y",
    )
    monitors = [
        td.FluxMonitor(center=(0, refl_y, 0), size=(td.inf, 0, td.inf), freqs=freqs,
                       normal_dir="+", name="upper_flux"),
        td.FluxMonitor(center=(0, tran_y, 0), size=(td.inf, 0, td.inf), freqs=freqs,
                       normal_dir="-", name="lower_flux"),
    ]

    structures = []
    if not reference:
        y_top = slab_top
        for n_i, d_i, label in layers:
            y_center = y_top - d_i / 2.0
            structures.append(td.Structure(
                geometry=td.Box(center=(0, y_center, 0), size=(td.inf, d_i, td.inf)),
                medium=td.Medium(permittivity=n_i**2),
                name=f"layer_{len(structures):02d}_{label}",
            ))
            y_top -= d_i

    periodic = td.Boundary.periodic()
    pml = td.Boundary.pml(num_layers=a.pml_layers)
    sim = td.Simulation(
        center=(0, 0, 0), size=(1.0, sim_y, 1.0),
        medium=td.Medium(permittivity=a.n_ambient**2),
        structures=structures, sources=[source], monitors=monitors,
        boundary_spec=td.BoundarySpec(x=periodic, y=pml, z=periodic),
        grid_spec=td.GridSpec.uniform(dl=a.grid_dl_nm / 1000.0),
        run_time=a.run_time_ps * 1e-12, shutoff=a.shutoff,
        normalize_index=None,
    )
    geometry = {
        "total_thickness_um": total_thickness,
        "source_y_um": source_y, "reflection_monitor_y_um": refl_y,
        "transmission_monitor_y_um": tran_y, "sim_y_um": sim_y,
    }
    return sim, geometry


def output_paths(a):
    root = a.output_root / f"{a.sample_name}_N{a.pairs}_d{a.grid_dl_nm:g}_t{a.run_time_ps:g}"
    return root, root / "hdf5", root / "processed", root / "previews"


def flux(data, name):
    return np.asarray(data[name].flux, dtype=float).squeeze()


def finite_min(x):
    f = np.asarray(x)[np.isfinite(x)]
    return float(np.min(f)) if f.size else None


def finite_max(x):
    f = np.asarray(x)[np.isfinite(x)]
    return float(np.max(f)) if f.size else None


def postprocess(a, ref_path, sam_path, out):
    out.mkdir(parents=True, exist_ok=True)
    ref = td.SimulationData.from_file(ref_path)
    sam = td.SimulationData.from_file(sam_path)
    ref_up, ref_dn = flux(ref, "upper_flux"), flux(ref, "lower_flux")
    sam_up, sam_dn = flux(sam, "upper_flux"), flux(sam, "lower_flux")
    incident = -ref_up
    reflected = sam_up - ref_up
    scale = float(np.nanmax(np.abs(incident)))
    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("Reference incident spectrum is zero or non-finite")
    floor = scale * 1e-8
    balance = np.abs(incident - ref_dn) / np.maximum(np.abs(incident), floor)
    valid = (np.isfinite(incident) & np.isfinite(ref_dn) & (incident > floor) &
             (ref_dn > floor) & np.isfinite(balance) & (balance < 0.01))
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(valid, reflected / incident, np.nan)
        T = np.where(valid, sam_dn / ref_dn, np.nan)
    A = 1.0 - R - T

    wl = wavelengths(a)
    layers = layer_stack(a)
    Ra, Ta = transfer_matrix_rt(wl, layers, a.n_ambient, a.n_substrate)
    Aa = 1.0 - Ra - Ta

    with (out / "dbr_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["wavelength_nm", "R_fdtd", "T_fdtd", "A_fdtd", "R_analytic",
                    "T_analytic", "A_analytic", "delta_R", "delta_T",
                    "reference_balance_error", "valid_reference_band"])
        for row in zip(wl, R, T, A, Ra, Ta, Aa, R-Ra, T-Ta, balance, valid):
            w.writerow(row)

    mask = valid & np.isfinite(R) & np.isfinite(T)
    rmse_r = float(np.sqrt(np.mean((R[mask]-Ra[mask])**2)))
    rmse_t = float(np.sqrt(np.mean((T[mask]-Ta[mask])**2)))
    max_r = float(np.max(np.abs(R[mask]-Ra[mask])))
    max_t = float(np.max(np.abs(T[mask]-Ta[mask])))
    max_loss = float(np.max(np.abs(A[mask])))
    qc = {
        "valid_reference_fraction": float(np.mean(valid)),
        "rmse_R": rmse_r, "rmse_T": rmse_t,
        "max_abs_error_R": max_r, "max_abs_error_T": max_t,
        "max_abs_A_fdtd_lossless": max_loss,
        "R_fdtd_range": [finite_min(R), finite_max(R)],
        "T_fdtd_range": [finite_min(T), finite_max(T)],
        "accepted_screening": bool(np.mean(valid) > 0.99 and rmse_r < 0.03 and rmse_t < 0.03 and max_loss < 0.03),
        "criteria": "valid>99%, RMSE(R,T)<0.03, max|A|<0.03",
    }
    (out / "qc.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    axes[0].plot(wl, Ra, "k--", lw=2, label="Analytical R")
    axes[0].plot(wl, R, color="tab:blue", lw=1.6, label="Tidy3D R")
    axes[0].plot(wl, Ta, "0.45", ls="--", lw=2, label="Analytical T")
    axes[0].plot(wl, T, color="tab:orange", lw=1.6, label="Tidy3D T")
    axes[0].set_ylabel("Power fraction")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(alpha=0.25); axes[0].legend(ncol=2)
    axes[1].plot(wl, R-Ra, label="R FDTD - analytical")
    axes[1].plot(wl, T-Ta, label="T FDTD - analytical")
    axes[1].plot(wl, A, label="A FDTD (lossless DBR)")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xlabel("Wavelength (nm)"); axes[1].set_ylabel("Residual")
    axes[1].grid(alpha=0.25); axes[1].legend()
    fig.suptitle(f"Lossless quarter-wave DBR validation: {a.pairs} pairs, λ₀={a.lambda0_nm:g} nm")
    fig.tight_layout()
    fig.savefig(out / "dbr_comparison.png", dpi=300)
    fig.savefig(out / "dbr_comparison.pdf")
    plt.close(fig)
    print(json.dumps(qc, indent=2))
    return qc


def save_metadata(a, root, geometry):
    layers = layer_stack(a)
    meta = {
        "test": "lossless normal-incidence quarter-wave DBR",
        "purpose": "validate periodic plane-wave flux normalization and FDTD against transfer-matrix optics",
        "parameters": vars(a) | {"output_root": str(a.output_root)},
        "layer_stack": [{"n": n, "thickness_um": d, "type": lab} for n,d,lab in layers],
        "geometry": geometry,
        "tidy3d_version": td.__version__, "python": sys.version,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def main():
    a = cli().parse_args(); validate(a)
    root, h5, out, prev = output_paths(a)
    for p in (root, h5, out, prev): p.mkdir(parents=True, exist_ok=True)
    layers = layer_stack(a); wl = wavelengths(a)
    Ra, Ta = transfer_matrix_rt(wl, layers, a.n_ambient, a.n_substrate)

    # analytical-only mode requires no cloud work
    if a.action == "analytic":
        with (out / "analytic.csv").open("w", newline="", encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["wavelength_nm","R_analytic","T_analytic","A_analytic"])
            for row in zip(wl,Ra,Ta,1-Ra-Ta): w.writerow(row)
        fig, ax=plt.subplots(figsize=(8,5)); ax.plot(wl,Ra,label="R analytical"); ax.plot(wl,Ta,label="T analytical")
        ax.axvline(a.lambda0_nm,color="k",ls="--",lw=1,label="design λ₀")
        ax.set(xlabel="Wavelength (nm)",ylabel="Power fraction",ylim=(-0.02,1.02))
        ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(out/"analytic.png",dpi=300); plt.close(fig)
        print(f"Analytical outputs written to {out}"); return

    ref_sim, geometry = build_simulation(a, reference=True)
    sam_sim, _ = build_simulation(a, reference=False)
    save_metadata(a, root, geometry)

    if a.action == "preview":
        for name, sim in (("reference",ref_sim),("sample",sam_sim)):
            fig, ax=plt.subplots(figsize=(6,7)); sim.plot_eps(y=0, freq=td.C_0/(a.lambda0_nm/1000.0), ax=ax)
            ax.set_title(name); fig.tight_layout(); fig.savefig(prev/f"{name}_xz.png",dpi=220); plt.close(fig)
            fig, ax=plt.subplots(figsize=(5,8)); sim.plot_eps(z=0, freq=td.C_0/(a.lambda0_nm/1000.0), ax=ax)
            ax.set_title(name); fig.tight_layout(); fig.savefig(prev/f"{name}_xy.png",dpi=220); plt.close(fig)
        print(f"Previews written to {prev}"); return

    ref_file, sam_file = h5/"reference.hdf5", h5/"sample.hdf5"
    if a.action == "postprocess":
        if not ref_file.exists() or not sam_file.exists():
            raise FileNotFoundError("Expected hdf5/reference.hdf5 and hdf5/sample.hdf5")
        postprocess(a, ref_file, sam_file, out); return

    jobs = {}
    total = 0.0
    for kind, sim in (("reference",ref_sim),("sample",sam_sim)):
        job = web.Job(simulation=sim, task_name=f"{a.sample_name}_{kind}", verbose=True)
        jobs[kind] = job
        cost = job.estimate_cost(); total += cost
        print(f"{kind}: {cost:.4f} FlexCredits")
    print(f"Combined maximum estimated cost: {total:.4f} FlexCredits")
    if a.action == "estimate": return
    if not a.yes_run: raise RuntimeError("Refusing paid run without --yes-run")
    for kind, file in (("reference",ref_file),("sample",sam_file)):
        data = jobs[kind].run(path=str(file)); del data
    postprocess(a, ref_file, sam_file, out)

if __name__ == "__main__":
    main()
