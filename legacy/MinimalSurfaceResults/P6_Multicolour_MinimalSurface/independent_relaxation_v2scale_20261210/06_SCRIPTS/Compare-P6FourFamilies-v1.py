#!/usr/bin/env python3
"""Four-family structural-colour comparison for the P6 minimal-surface project.

Families per beetle colour:
  1. tomography      beetle-tomography FDTD (reciprocal-NA pipeline, r_na_unpolarized)
  2. parent_udshu    parent UD-SHU sphere-air FDTD (SHU4000 corrected)
  3. offset          volume-offset minimal surface, as run (parent scaling)
  4. independent     independently relaxed minimal surface, v2 corrected scaling
  5. offset_ownpeak  (optional) offset family re-run at its own fitted-peak scaling

Metrics (identical treatment for every spectrum):
  * each spectrum is interpolated (PCHIP, no extrapolation) onto one common
    1 nm grid over 365-950 nm, then smoothed with the same Gaussian kernel
    (sigma = --smooth-sigma-nm); raw finite differences between differently
    sampled spectra are never compared;
  * peak wavelength / peak R / FWHM / integrated R over 365-950 nm;
  * RMSE against tomography (absolute and peak-normalized) and peak shift;
  * Ex/Ez RMS difference where both polarizations are present;
  * spectral roughness S = integral |d2R/dlambda2|^2 dlambda on the smoothed grid;
  * CIE 1931 xy, CIELAB (D65, 2 deg) and sRGB, if colour-science is importable.

No Tidy3D import; runs in any env with numpy, pandas, scipy, matplotlib
(+ colour-science for colour metrics).
"""
from __future__ import annotations
import argparse, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.integrate import trapezoid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["DB", "DarkGreen", "Turquoise", "Yellow"]
FAMILY_STYLE = {
    "tomography":     dict(label="Beetle tomography FDTD",                 color="0.10", ls="-",  lw=2.2),
    "parent_udshu":   dict(label="Parent UD-SHU sphere-air",               color="#7F7F7F", ls="--", lw=1.6),
    "offset":         dict(label="Volume-offset minimal surface (as run)", color="#E69F00", ls="-.", lw=1.6),
    "offset_ownpeak": dict(label="Volume-offset, own-peak scale",          color="#CC79A7", ls=":",  lw=1.8),
    "independent":    dict(label="Independently relaxed (v2 scale)",       color="#0072B2", ls="-",  lw=1.8),
}

def default_paths(p6: Path, ms: Path):
    tomo = p6 / "FDTD_Reciprocal_NA" / "SVariabilis_gscale_126" / "TabulatedSolid_air_126scaled"
    tcode = {"DB": "DB", "DarkGreen": "DG", "Turquoise": "T", "Yellow": "Y"}
    shu = p6 / "FDTD_Periodic_UnitCells" / "SHU4000_Multicolour_Corrected" / "07_FDTD_RESULTS"
    sel = shu / "selected_multicolour_20261202_111636"
    parent = {
        "DB": shu / "Orange_cfg0000_two_phase_modes_d20_t20_20261201_154152" / "Orange_cfg0000_sphere_air_yp1_d20_t20" / "processed" / "spectra.csv",
        "DarkGreen": sel / "Blue_cfg0000_sphere_air_yp1_d20_t20" / "processed" / "spectra.csv",
        "Turquoise": sel / "Green_cfg0000_sphere_air_yp1_d20_t20" / "processed" / "spectra.csv",
        "Yellow": sel / "Yellow_cfg0000_sphere_air_yp1_d20_t20" / "processed" / "spectra.csv",
    }
    offs = {"DB": "P6_G2_DB_vf0.387_yp1_d20_t20", "DarkGreen": "P6_G2_DarkGreen_vf0.411_yp1_d20_t20",
            "Turquoise": "P6_G2_Turquoise_vf0.368_yp1_d20_t20", "Yellow": "P6_G2_Yellow_vf0.270_yp1_d20_t20"}
    return {
        "tomography": {c: tomo / f"{tcode[c]}_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6" / "processed" / "spectra.csv" for c in ORDER},
        "parent_udshu": parent,
        "offset": {c: ms / "P6_Multicolour_MinimalSurface" / "03_FDTD" / offs[c] / "processed_unpolarized" / "spectra_unpolarized.csv" for c in ORDER},
        "offset_ownpeak": {c: ms / "P6_Multicolour_MinimalSurface" / "03_FDTD_v2ownpeak" / f"P6_G2_{c}_offset_ownpeak_yp1_d20_t20" / "processed" / "spectra.csv" for c in ORDER},
        "independent": {c: ms / "P6_IndependentEvolver_FourColour" / "FDTD_v2scale" / f"P6_G128_{c}_indep_v2scale_yp1_d20_t20" / "processed" / "spectra.csv" for c in ORDER},
    }

def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def load(path: Path):
    d = pd.read_csv(path, encoding="utf-8-sig", comment="#")
    cols = list(d.columns)
    if "wavelength_nm" not in cols: raise KeyError(f"no wavelength_nm in {path}: {cols}")
    pick = lambda *names: next((n for n in names if n in cols), None)
    r = pick("R_unpolarized", "r_na_unpolarized", "R")
    ex = pick("R_Ex", "r_na_Ex"); ez = pick("R_Ez", "r_na_Ez")
    if r is None: raise KeyError(f"no reflectance column in {path}: {cols}")
    if "valid_final" in cols:
        bad = ~d["valid_final"].astype(str).str.lower().isin(["true", "1"])
        if bad.any(): print(f"WARNING {path}: {int(bad.sum())} rows with valid_final=False kept out", flush=True)
        d = d[~bad]
    d = d.sort_values("wavelength_nm")
    out = dict(wl=d["wavelength_nm"].to_numpy(float), R=d[r].to_numpy(float), column=r)
    if ex and ez:
        out["exez_rms"] = float(np.sqrt(np.nanmean((d[ex].to_numpy(float) - d[ez].to_numpy(float)) ** 2)))
    return out

def on_grid(wl, R, grid):
    ok = np.isfinite(wl) & np.isfinite(R)
    wl, R = wl[ok], R[ok]
    if wl.min() > grid.min() + 0.5 or wl.max() < grid.max() - 0.5:
        raise ValueError(f"spectrum covers {wl.min():.1f}-{wl.max():.1f} nm, not the full {grid.min():.0f}-{grid.max():.0f} nm window")
    return PchipInterpolator(wl, R, extrapolate=False)(grid)

def fwhm(grid, R, j):
    half = R[j] / 2
    left = np.flatnonzero(R[:j] < half); right = np.flatnonzero(R[j:] < half)
    if left.size == 0 or right.size == 0: return np.nan
    i0 = left[-1]; i1 = j + right[0]
    x0 = np.interp(half, [R[i0], R[i0 + 1]], [grid[i0], grid[i0 + 1]])
    x1 = np.interp(half, [R[i1], R[i1 - 1]], [grid[i1], grid[i1 - 1]])
    return float(x1 - x0)

def colour_metrics(grid, R):
    try:
        import colour
    except ImportError:
        return {}
    sd = colour.SpectralDistribution(dict(zip(grid, np.clip(R, 0, None))), name="R")
    shape = colour.SpectralShape(380, 780, 1)
    sd = sd.copy().align(shape)
    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy().align(shape)
    ill = colour.SDS_ILLUMINANTS["D65"].copy().align(shape)
    XYZ = colour.sd_to_XYZ(sd, cmfs, ill) / 100.0
    wp = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"]
    xy = colour.XYZ_to_xy(XYZ); Lab = colour.XYZ_to_Lab(XYZ, wp)
    rgb = np.clip(colour.XYZ_to_sRGB(XYZ), 0, 1)
    return dict(CIE_x=float(xy[0]), CIE_y=float(xy[1]), L=float(Lab[0]), a=float(Lab[1]), b=float(Lab[2]),
                sRGB_hex="#%02X%02X%02X" % tuple(int(round(255 * v)) for v in rgb))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p6-root", type=Path, required=True, help="...\\Institution\\P6_Princeton")
    ap.add_argument("--minimal-root", type=Path, default=Path(r"E:\Rocca\MinimalSurface"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--families", default="tomography,parent_udshu,offset,independent,offset_ownpeak")
    ap.add_argument("--strict-missing", action="store_true")
    ap.add_argument("--smooth-sigma-nm", type=float, default=5.0)
    ap.add_argument("--wl-min", type=float, default=365.0); ap.add_argument("--wl-max", type=float, default=950.0)
    a = ap.parse_args()
    if a.output_dir.exists(): raise FileExistsError(a.output_dir)
    a.output_dir.mkdir(parents=True)
    fams = [f.strip() for f in a.families.split(",") if f.strip()]
    paths = default_paths(a.p6_root, a.minimal_root)
    grid = np.arange(a.wl_min, a.wl_max + 0.5, 1.0)
    data, prov, rows, missing = {}, {}, [], []
    for f in fams:
        for c in ORDER:
            p = paths[f][c]
            if not p.is_file():
                missing.append(str(p)); print(f"MISSING {f} {c}: {p}", flush=True); continue
            s = load(p); Rg = on_grid(s["wl"], s["R"], grid)
            Rs = gaussian_filter1d(Rg, a.smooth_sigma_nm / 1.0, mode="nearest")
            data[(f, c)] = dict(raw=Rg, smooth=Rs, **{k: v for k, v in s.items() if k == "exez_rms"})
            prov[f"{f}/{c}"] = dict(path=str(p), sha256=sha(p), column=s["column"], native_points=int(s["wl"].size))
    if missing and a.strict_missing: raise FileNotFoundError("\n".join(missing))
    for (f, c), d in data.items():
        Rs = d["smooth"]; j = int(np.nanargmax(Rs))
        d2 = np.gradient(np.gradient(Rs, grid), grid)
        row = dict(colour=c, family=f, peak_wavelength_nm=float(grid[j]), peak_R=float(Rs[j]),
                   fwhm_nm=fwhm(grid, Rs, j), integrated_R_nm=float(trapezoid(d["raw"], grid)),
                   roughness=float(trapezoid(d2 ** 2, grid)), exez_rms=d.get("exez_rms", np.nan))
        t = data.get(("tomography", c))
        if t is not None:
            tj = int(np.nanargmax(t["smooth"]))
            row["peak_shift_vs_tomo_nm"] = float(grid[j] - grid[tj])
            row["rmse_vs_tomo_abs"] = float(np.sqrt(np.nanmean((d["raw"] - t["raw"]) ** 2)))
            row["rmse_vs_tomo_peaknorm"] = float(np.sqrt(np.nanmean((Rs / Rs[j] - t["smooth"] / t["smooth"][tj]) ** 2)))
        row.update(colour_metrics(grid, d["raw"]))
        rows.append(row)
    met = pd.DataFrame(rows)
    met["family"] = pd.Categorical(met["family"], [f for f in FAMILY_STYLE if f in fams]); met["colour"] = pd.Categorical(met["colour"], ORDER)
    met = met.sort_values(["colour", "family"])
    # offset vs independent difference
    diffs = []
    for c in ORDER:
        if ("offset", c) in data and ("independent", c) in data:
            o, i = data[("offset", c)], data[("independent", c)]
            diffs.append(dict(colour=c, rmse_independent_minus_offset_abs=float(np.sqrt(np.nanmean((i["raw"] - o["raw"]) ** 2))),
                              peak_shift_independent_minus_offset_nm=float(grid[np.nanargmax(i["smooth"])] - grid[np.nanargmax(o["smooth"])])))
    met.to_csv(a.output_dir / "four_family_metrics.csv", index=False)
    pd.DataFrame(diffs).to_csv(a.output_dir / "independent_vs_offset_differences.csv", index=False)
    plotted = pd.DataFrame({"wavelength_nm": grid, **{f"{f}__{c}__R": d["raw"] for (f, c), d in data.items()}})
    plotted.to_csv(a.output_dir / "plotted_data.csv", index=False)
    for norm in (False, True):
        fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True, constrained_layout=True)
        for ax, c in zip(axs.flat, ORDER):
            for f in FAMILY_STYLE:
                if (f, c) not in data: continue
                y = data[(f, c)]["raw"]; y = y / np.nanmax(data[(f, c)]["smooth"]) if norm else y
                st = FAMILY_STYLE[f]; ax.plot(grid, y, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
            ax.set_title(c, loc="left", fontsize=9); ax.set_xlim(a.wl_min, a.wl_max); ax.set_ylim(bottom=0)
            ax.tick_params(labelsize=7)
        for ax in axs[1]: ax.set_xlabel("Wavelength (nm)", fontsize=9)
        for ax in axs[:, 0]: ax.set_ylabel("Peak-normalized R" if norm else "Reflectance R", fontsize=9)
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False, fontsize=7)
        stem = "four_family_reflectance_" + ("peak_normalized" if norm else "absolute")
        for ext in ("png", "pdf", "svg"): fig.savefig(a.output_dir / f"{stem}.{ext}", dpi=400)
        plt.close(fig)
    meta = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), python=platform.python_version(), argv=sys.argv,
                grid_nm=[a.wl_min, a.wl_max, 1.0], smoothing=f"Gaussian sigma {a.smooth_sigma_nm} nm on PCHIP 1 nm grid",
                roughness="integral |d2R/dlambda2|^2 dlambda on smoothed common grid",
                colour="CIE 1931 2deg, D65, 380-780 nm, 1 nm (colour-science)" if "CIE_x" in met else "skipped: colour-science not importable",
                missing=missing, inputs=prov)
    (a.output_dir / "provenance.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220); print(met.round(4).to_string(index=False))

if __name__ == "__main__":
    main()
