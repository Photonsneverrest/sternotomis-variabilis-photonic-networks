#!/usr/bin/env python3
r"""absorbance_melanin_fits.py -- absorbance of single scales in index-matching oil, melanin test and kappa input audit.

What it does
  1. reads the 10 transmission spectra per colour (50x, oil n = 1.55) exactly as RI_Calcs(_improved).py does
     (np.loadtxt(skiprows=14), percent, interpolated to 360-800 nm in 0.5 nm steps), D = -log10(T) per scale, mean and SD;
  2. fits the mean absorbance with D0*exp(-lambda/lambda_m) for lambda_m = 175 nm (eumelanin) and 115 nm (pheomelanin)
     [Stavenga et al., PLoS ONE 7, e49743 (2012)] and with lambda_m free; R^2 = 1 - SS_res/SS_tot over the fit range;
  3. kappa input audit: ratio of the absorbing path used in RI_Calcs.py (rho_lower_half * mean of the first 12 SEM thicknesses)
     to a consistent one (full-volume phi_1 of the tomogram * mean of all SEM thicknesses) = factor by which kappa would change;
  4. writes tables/absorbance_melanin_fits.csv and figures/si/FigS_absorbance_melanin_fits.pdf/.svg (paper style).

Usage (repository root):
    python scripts/paper/absorbance_melanin_fits.py --transmission-dir "<P6>/SternotominisVaribailis/OpticalComputations/Transmission"
        --scale-xlsx data/scale_geometry/Svariabilis_scale_geometry_analysis.xlsx --out results/paper
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
COLS = ["Blue", "Green", "Yellow", "Orange"]
CODE = dict(Blue="DG", Green="T", Yellow="Y", Orange="O")            # sub-folder / file codes of the transmission data
CC = dict(Blue="#36808A", Green="#3F9A68", Yellow="#B08800", Orange="#C47429")
RHO_RI_CALCS = dict(Blue=0.38626, Green=0.36481, Yellow=0.3368, Orange=0.38979)   # rho_DG, rho_T, rho_Y, rho_DB in RI_Calcs*.py
PHI_FULL = dict(Blue=0.41, Green=0.37, Yellow=0.27, Orange=0.39)                  # Table 1 (minkowski_functionals_all_families.csv)
XLSX_COLS = dict(Blue=3, Green=6, Yellow=9, Orange=12)                            # thickness columns, sheet "Scale geometry"
LAMBDA_M = dict(eumelanin=175.0, pheomelanin=115.0)


def load(tdir, c, n=10, lam=np.arange(360, 800.5, 0.5)):
    D = []
    for i in range(1, n + 1):
        f = Path(tdir) / f"20230726_Svar_{CODE[c]}" / f"20230726_Svar_{CODE[c]}_50x_oil155_Transmission_{i}.txt"
        d = np.loadtxt(f, skiprows=14)
        D.append(-np.log10(np.interp(lam, d[:, 0], d[:, 1] / 100.0)))
    D = np.array(D)
    return lam, D.mean(0), D.std(0, ddof=1)


def r2(y, f):
    return 1.0 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transmission-dir", required=True)
    ap.add_argument("--scale-xlsx", default="data/scale_geometry/Svariabilis_scale_geometry_analysis.xlsx")
    ap.add_argument("--out", default="results/paper")
    ap.add_argument("--fit-min", type=float, default=360.0)
    ap.add_argument("--fit-max", type=float, default=800.0)
    A = ap.parse_args()
    out = Path(A.out); (out / "tables").mkdir(parents=True, exist_ok=True); (out / "figures" / "si").mkdir(parents=True, exist_ok=True)
    x = pd.ExcelFile(A.scale_xlsx).parse("Scale geometry", header=None)
    x = x.iloc[2:]; x = x[pd.to_numeric(x[0], errors="coerce").notna()]
    try:
        plt.style.use(str(HERE / "svar_paper.mplstyle"))
    except OSError:
        pass
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.15))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.36, wspace=0.32)
    rows = []
    for ax, c in zip(axs, COLS):
        lam, Dm, Ds = load(A.transmission_dir, c)
        m = (lam >= A.fit_min) & (lam <= A.fit_max)
        row = dict(colour=c, D430=float(np.interp(430, lam, Dm)), T430=float(10 ** -np.interp(430, lam, Dm)),
                   lambda_max_nm=float(lam[np.argmax(Dm)]))
        ax.fill_between(lam, Dm - Ds, Dm + Ds, color=CC[c], alpha=0.22, lw=0)
        ax.plot(lam, Dm, color=CC[c], lw=1.3, label="measured")
        for name, lm, ls in [("eumelanin", LAMBDA_M["eumelanin"], (0, (5, 2))), ("pheomelanin", LAMBDA_M["pheomelanin"], (0, (1, 1.2)))]:
            fun = lambda L, D0, lm=lm: D0 * np.exp(-L / lm)
            p, _ = curve_fit(fun, lam[m], Dm[m], p0=[1.0])
            row[f"R2_{name}"] = r2(Dm[m], fun(lam[m], *p)); row[f"D0_{name}"] = p[0]
            ax.plot(lam, fun(lam, *p), color="#1A1A1A", lw=0.9, ls=ls, label=f"{name} ($\\lambda_m$={lm:.0f} nm)")
        fun = lambda L, D0, lm: D0 * np.exp(-L / lm)
        p, _ = curve_fit(fun, lam[m], Dm[m], p0=[1.0, 150.0], maxfev=20000)
        row["R2_free"] = r2(Dm[m], fun(lam[m], *p)); row["lambda_m_free_nm"] = p[1]
        ax.plot(lam, fun(lam, *p), color="#6B6B6B", lw=0.9, label="free exponential")
        t_all = pd.to_numeric(x[XLSX_COLS[c]], errors="coerce").dropna().values
        t12 = t_all[:12]
        row.update(t_first12_um=t12.mean(), t_all_um=t_all.mean(), rho_RI_Calcs=RHO_RI_CALCS[c], phi_full=PHI_FULL[c],
                   kappa_factor_consistent=(RHO_RI_CALCS[c] * t12.mean()) / (PHI_FULL[c] * t_all.mean()))
        rows.append(row)
        ax.set_title(c, color=CC[c], fontweight="bold"); ax.set_xlabel("Wavelength (nm)"); ax.set_xlim(360, 800)
        if c == "Blue":
            ax.set_ylabel(r"Absorbance $D$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), columnspacing=1.2)
    # Shows: absorbance (mean +- SD, N = 10 scales) of single scales in index-matching oil and exponential melanin fits, per colour.
    # Methods:
    # 1. 50x transmission spectra in oil n = 1.55 (OpticalComputations/Transmission, 10 per colour), D = -log10 T per scale, mean and SD.
    # 2. Least-squares fits of D0 exp(-lambda/lambda_m) over 360-800 nm, lambda_m = 175 nm (eumelanin), 115 nm (pheomelanin) or free.
    fig.savefig(out / "figures" / "si" / "FigS_absorbance_melanin_fits.pdf"); fig.savefig(out / "figures" / "si" / "FigS_absorbance_melanin_fits.svg")
    plt.close(fig)
    t = pd.DataFrame(rows)
    t.round(4).to_csv(out / "tables" / "absorbance_melanin_fits.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
