#!/usr/bin/env python
"""Studies A, F, G and the FDTD convergence check, all from processed spectra.

Outputs (results/tables/):
  CIELAB_all_families.csv                 calculated colours, peaks, band means, dE00 to tomography
  tomography_NA_vs_hemispherical_colour.csv  effect of the NA 0.9 collection cone
  UDSHU_DB_chi005_period_convergence.csv  1-8 stacked periods (why six periods)
  scale_factor_SAXS_vs_tomography.csv     needs results of 10_structure_analysis.py
  colour_extra_checks.csv                 dE00 inverse MRJ vs inverse UD-SHU, absorption loss, minimal-surface plateaus
results/cache/convergence_spectra.csv     spectra used for the convergence figure
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svar.paths import DATA, RESULTS, CACHE, COLOURS, CODE, LONG, spectra_index  # noqa: E402
from svar.colour import lab_of, de00, band_mean, WL  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402


def read_spectrum(path, col, measured=False):
    d = pd.read_csv(path)
    w = d["wavelength_nm"].values.astype(float); r = d[col].values.astype(float)
    if measured:
        r = r / 100.0
        s = (w >= 370) & (w <= 800); w, r = w[s], r[s]
    return w, r


def main():
    T = RESULTS / "tables"; T.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)

    # --- CIELAB for all families (Study G)
    rows, spec = [], {}
    for (fam, c), (p, col) in spectra_index().items():
        w, r = read_spectrum(p, col, measured=fam.startswith("Measured"))
        Lab, rgb, _ = lab_of(w, r); spec[(fam, c)] = (w, r)
        band = (w >= 380) & (w <= 950); ipk = np.argmax(np.where(band, r, -1))
        rows.append(dict(family=fam, colour=c, L=Lab[0], a=Lab[1], b=Lab[2], C=np.hypot(Lab[1], Lab[2]),
                         hue_deg=np.degrees(np.arctan2(Lab[2], Lab[1])) % 360,
                         sRGB_hex="#%02X%02X%02X" % tuple((rgb * 255).round().astype(int)),
                         R_mean_400_700=band_mean(w, r), peak_nm=w[ipk], R_peak=r[ipk],
                         source=str(Path(p).resolve().relative_to(DATA.resolve())).replace("\\", "/"), column=col))
    lab = pd.DataFrame(rows)
    ref = lab[lab.family == "Tomography"].set_index("colour")
    lab["dE00_vs_tomography"] = [de00(ref.loc[r.colour, ["L", "a", "b"]].values, [r.L, r.a, r.b]) for r in lab.itertuples()]
    lab.to_csv(T / "CIELAB_all_families.csv", index=False)

    # --- NA 0.9 cone versus hemispherical reflectance of the same tomograms
    rows = []
    for c in COLOURS:
        p = DATA / "fdtd" / f"FDTD_Reciprocal_NA/SVariabilis_gscale_126/TabulatedSolid_air_126scaled/{CODE[c]}_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6/processed/spectra.csv"
        d = pd.read_csv(p); w = d.wavelength_nm.values
        a_ = lab_of(w, d.r_na_unpolarized.values)[0]; b_ = lab_of(w, d.r_hemisphere_unpolarized.values)[0]
        vis = (w >= 400) & (w <= 700)
        rows.append(dict(colour=c, L_NA=a_[0], a_NA=a_[1], b_NA=a_[2], L_hem=b_[0], a_hem=b_[1], b_hem=b_[2], dE00=de00(a_, b_),
                         Rvis_NA=band_mean(w, d.r_na_unpolarized.values), Rvis_hem=band_mean(w, d.r_hemisphere_unpolarized.values),
                         capture_vis=float(np.mean(d.capture_fraction_r_unpolarized.values[vis]))))
    pd.DataFrame(rows).to_csv(T / "tomography_NA_vs_hemispherical_colour.csv", index=False)

    # --- period convergence (Orange-matched UD-SHU, chi = 0.05)
    base = DATA / "fdtd" / "UD_SHU_thickness_sweep_DB_chi005"
    sp = {}
    for f in sorted(base.glob("DB_chi005_disp_yp*/processed/spectra.csv")):
        n = int(re.search(r"_yp(\d+)_d20", str(f)).group(1)); d = pd.read_csv(f)
        sp[n] = (d.wavelength_nm.values, d.R_unpolarized.values, d.T_unpolarized.values)
    w8, r8, _ = sp[8]
    L8 = lab_of(w8, r8)[0]
    cell = json.loads((base / "DB_chi005_disp_yp6_d20_t20_full_absorber_yp6_d20_t20/metadata.json").read_text())["geometry"]["cell_um_xyz"][0]

    def smooth(r, w, sig=10):
        dw = np.median(np.diff(w)); k = np.arange(-4 * sig, 4 * sig + dw, dw); g = np.exp(-k ** 2 / 2 / sig ** 2); g /= g.sum()
        return np.convolve(np.pad(r, len(k) // 2, mode="edge"), g, "valid")[: len(r)]

    rows, prev = [], None
    for n in sorted(sp):
        w, r, t = sp[n]; assert np.allclose(w, w8)
        row = dict(periods=n, thickness_um=n * cell, R_mean_400_700=band_mean(w, r),
                   R_mean_400_950=np.trapezoid(r, w) / (w[-1] - w[0]), MAE_vs_yp8=np.mean(np.abs(r - r8)),
                   RMSE_vs_yp8=np.sqrt(np.mean((r - r8) ** 2)),
                   RMSE_smoothed_vs_yp8=np.sqrt(np.mean((smooth(r, w) - smooth(r8, w)) ** 2)),
                   dE00_vs_yp8=de00(L8, lab_of(w, r)[0]), T_mean_400_950=np.trapezoid(t, w) / (w[-1] - w[0]))
        if prev is not None:
            row["RMSE_vs_previous"] = np.sqrt(np.mean((r - prev) ** 2))
        prev = r; rows.append(row)
    pd.DataFrame(rows).to_csv(T / "UDSHU_DB_chi005_period_convergence.csv", index=False)
    pd.DataFrame({"wavelength_nm": w8, **{f"R_yp{n}": sp[n][1] for n in sorted(sp)}}).to_csv(CACHE / "convergence_spectra.csv", index=False)

    # --- SAXS-implied scale factor (needs structure results)
    pk_file = T / "spectral_density_peaks_all_families.csv"
    if pk_file.exists():
        pk = pd.read_csv(pk_file); t = pk[pk.family == "Tomography"].set_index("colour")
        m = json.loads((DATA / "plot_metadata" / "saxs-measured-q_q_normalized_metadata.json").read_text())
        rows = []
        for c in COLOURS:
            qs = m["panels"][c]["SAXS"]["peak"]["peak_x"] * 1000
            qr = m["panels"][c]["Measured\nreflectance"]["peak"]["peak_x"] * 1000
            k126 = t.loc[c, "k_peak_rad_um"]; k100 = k126 * 1.26
            rows.append(dict(colour=c, k_tomo_100pct=k100, k_tomo_126pct=k126, q_SAXS=qs, q_measured_R=qr,
                             scale_from_SAXS=k100 / qs, scale_from_measured_R_mapping=k100 / qr))
        pd.DataFrame(rows).to_csv(T / "scale_factor_SAXS_vs_tomography.csv", index=False)
    else:
        print("skip SAXS scale factor: run 10_structure_analysis.py first")

    # --- extra checks quoted in the report
    rows = []
    for c in COLOURS:
        a_ = lab[(lab.family == "Inverse MRJ") & (lab.colour == c)][["L", "a", "b"]].values[0]
        b_ = lab[(lab.family == "Inverse UD-SHU") & (lab.colour == c)][["L", "a", "b"]].values[0]
        w, r = spec[("Tomography", c)]; w2, r2 = spec[("Tomography, chitin n,k", c)]
        m_ = (w >= 380) & (w <= 550); loss = 1 - r[m_] / np.interp(w[m_], w2, r2)
        p, col = spectra_index()[("UD-SHU minimal surface", c)]
        d = pd.read_csv(p); wm = d.filter(like="wavelength").iloc[:, 0].values; rm = d[col].values
        o = np.argsort(wm); wm, rm = wm[o], rm[o]
        rs = gaussian_filter1d(rm, 5 / np.median(np.diff(wm))); mm = (wm >= 380) & (wm <= 950)
        near = [wm[i] for i in range(1, len(wm) - 1) if mm[i] and rs[i] > rs[i - 1] and rs[i] > rs[i + 1] and rs[i] > 0.98 * rs[mm].max()]
        rows.append(dict(colour=c, dE00_invMRJ_vs_invUDSHU=de00(a_, b_), max_rel_R_loss_380_550=float(loss.max()),
                         wavelength_of_max_loss_nm=float(w[m_][np.argmax(loss)]), MS_peak_raw_nm=float(wm[mm][np.argmax(rm[mm])]),
                         MS_peak_smoothed5nm_nm=float(wm[mm][np.argmax(rs[mm])]), MS_maxima_within_2pct_nm=";".join(f"{x:.0f}" for x in near)))
    pd.DataFrame(rows).to_csv(T / "colour_extra_checks.csv", index=False)
    print(lab[["family", "colour", "L", "a", "b", "dE00_vs_tomography"]].round(2).to_string())


if __name__ == "__main__":
    main()
