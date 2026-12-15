#!/usr/bin/env python3
"""make_new_figures.py -- new main-text figures and tables of the S. variabilis paper (v2, 14 Dec 2026).

Produces (into --out, default results/paper/figures/main and results/paper/tables):
  Fig2d_SAXS_vs_tomogram_calibration.png  USAXS I(q) vs tomogram spectral density, as reconstructed and x1/1.18
  Fig3_single_scattering.png              single-scattering (first Born) prediction vs measured and FDTD spectra
  Fig4a_refractive_index.png              n(lambda), kappa(lambda) of the four scale materials and chitin
  Fig4c_CIELAB_beetle.png                 CIELAB a*b*: measured, tomogram FDTD (absorbing / lossless), skeleton
  Fig5c_models_vs_tomogram_spectra.png    peak-normalised total reflectance: tomogram (hemispherical) vs model families
  Fig5d_CIELAB_models.png                 CIELAB a*b*: model families vs tomogram (hemispherical)
  tables/single_scattering_Born_vs_measured_FDTD.csv
  tables/dE00_models_vs_tomogram_hemispherical.csv
  tables/peak_wavelengths_models_vs_tomogram_hemispherical.csv

Inputs (all read-only):
  --repo  = local clone of github.com/Photonsneverrest/sternotomis-variabilis-photonic-networks (C:\\Users\\SchwarzN\\GitHub\\s_var_rep)
            data/fdtd/**/processed/spectra.csv, data/measured/microspectrophotometry_100x/*.csv, data/materials/RI_*.txt,
            results/cache/spectral_densities.npz (126 %-scaled tomograms), results/reference_20261213/CIELAB_all_families.csv,
            results/reference_20261213/tomography_NA_vs_hemispherical_colour.csv
  --saxs  = data/saxs/saxs-measured-q_q_normalized_plotted_data.csv (default)
            azimuthally integrated, peak-normalised USAXS curves, produced by
            legacy/SternotominisVaribailis/SpectraPlots/plot_structural_colour_comparisons.py from the raw
            data/saxs/Beetle_eiger2_*_norm_cavehv_azim_*_c.dat files (sample IDs in data/saxs/SampleIDs.txt)

Usage (repository root):
    python scripts/paper/make_new_figures.py --repo . --out results/paper
  or everything at once:  python scripts/paper/make_all_paper_figures.py
Paper: Fig. 2d, 3, 4a, 4c, 5c, 5d and the numbers in Sections 2.3 and 2.5 (see docs/REPRODUCE_PAPER.md).
Requires numpy, pandas, matplotlib (no scipy, no colour-science; CIELAB values are read from the reference table,
the Lab->sRGB conversion for the background and the CIEDE2000 formula are implemented below and checked against it).
"""
import argparse, glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------------------------- style
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
    "ytick.direction": "out", "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 400,
    "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})
COLS = ["Blue", "Green", "Yellow", "Orange"]
CC = {"Blue": "#36808A", "Green": "#3F9A68", "Yellow": "#B08800", "Orange": "#C47429"}   # = cBlue... in main.tex
META = {"Blue": dict(code="DG", meas="darkgreen", phi=0.411, fd="DG_air", ch="DG__Chitin_air", mrj="MRJ_inverse_other_beetles_idx0000/DarkGreen",
                     shu="Blue_cfg0000", ms="DarkGreen"),
        "Green": dict(code="T", meas="turquoise", phi=0.368, fd="T_air", ch="T__Chitin_air", mrj="MRJ_inverse_other_beetles_idx0000/Turquoise",
                      shu="Green_cfg0000", ms="Turquoise"),
        "Yellow": dict(code="Y", meas="yellow", phi=0.270, fd="Y_air", ch="Y__Chitin_air", mrj="MRJ_inverse_other_beetles_idx0000/Yellow",
                       shu="Yellow_cfg0000", ms="Yellow"),
        "Orange": dict(code="DB", meas="orange", phi=0.387, fd="DB_air", ch="DB_Chitin_air", mrj="MRJ_inverse_DB_jammed_idx0000",
                       shu="Orange_cfg0000", ms="DB")}
# phi_1 of the tomograms: report Claude_2.tex Table 2 / results/reference_20261213/minkowski_functionals_all_families.csv
SCALE_SAXS = 1.18      # mean of scale_factor_SAXS_vs_tomography.csv (1.17, 1.16, 1.19, 1.18)
SCALE_FDTD = 1.26      # isotropic factor of the tomograms used in all FDTD runs ("Voxel126A")
NA = 0.9


def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def one(pattern):
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"{len(hits)} files for {pattern}")
    return hits[0]


def peak(x, y, lo=400, hi=880):
    m = (x >= lo) & (x <= hi)
    return float(x[m][np.argmax(y[m])])


def fwhm(x, y, lo=400, hi=880):
    m = (x >= lo) & (x <= hi)
    xx, yy = x[m], y[m] / np.nanmax(y[m])
    above = xx[yy >= 0.5]
    return float(above.max() - above.min())


def nrm(x, y, lo=400, hi=880):
    m = (x >= lo) & (x <= hi)
    return y / np.nanmax(y[m])


# ------------------------------------------------------------------------- single scattering model
def bruggeman(eps1, phi):
    """Effective permittivity of a two-phase medium (phase 1 eps1, phase 2 air), Bruggeman 1935."""
    b = (3 * phi - 1) * eps1 + (2 - 3 * phi)
    return (b + np.sqrt(b ** 2 + 8 * eps1)) / 4


def single_scattering(S, n_eff, lam, nang=60):
    """First-Born back-scattering into the NA cone: R ~ k0^4 * int S(q) w dOmega,
    q = 2 n_eff k0 cos(alpha/2), alpha the refracted collection angle, w = sin(alpha_ext)(1+cos^2 alpha)/2."""
    trap = getattr(np, "trapezoid", None) or np.trapz
    k0 = 2 * np.pi / lam
    a_ext = np.linspace(0, np.arcsin(NA), nang)
    out = np.zeros_like(lam)
    for i, (k, ne) in enumerate(zip(k0, n_eff)):
        a_int = np.arcsin(np.sin(a_ext) / ne)
        q = 2 * ne * k * np.cos(a_int / 2)
        w = np.sin(a_ext) * (1 + np.cos(a_int) ** 2) / 2
        out[i] = k ** 4 * trap(w * S(q), a_ext)
    return out


# ------------------------------------------------------------------------------- colour helpers
WHITE = np.array([0.95047, 1.0, 1.08883])
M_SRGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])


def lab2srgb(L, a, b):
    L, a, b = np.broadcast_arrays(np.asarray(L, float), np.asarray(a, float), np.asarray(b, float))
    fy = (L + 16) / 116; fx = fy + a / 500; fz = fy - b / 200; d = 6 / 29
    finv = lambda t: np.where(t > d, t ** 3, 3 * d ** 2 * (t - 4 / 29))
    xyz = np.stack([finv(fx) * WHITE[0], finv(fy) * WHITE[1], finv(fz) * WHITE[2]], -1)
    lin = xyz @ M_SRGB.T
    ok = np.all((lin >= -1e-6) & (lin <= 1 + 1e-6), axis=-1)
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055), ok


def hexof(L, a, b):
    c, _ = lab2srgb(L, a, b)
    return "#%02X%02X%02X" % tuple(np.round(255 * np.asarray(c)).astype(int))


def de2000(L1, a1, b1, L2, a2, b2):
    """CIEDE2000 (Sharma et al. 2005)."""
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2); Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360; h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp, dh = L2 - L1, C2p - C1p, h2p - h1p
    dh = np.where(C1p * C2p == 0, 0, np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh)))
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lbp, Cbp, hs = (L1 + L2) / 2, (C1p + C2p) / 2, h1p + h2p
    hbp = np.where(C1p * C2p == 0, hs, np.where(np.abs(h1p - h2p) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    T = 1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp)) + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63))
    dth = 30 * np.exp(-((hbp - 275) / 25) ** 2); RC = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25 ** 7))
    SL = 1 + 0.015 * (Lbp - 50) ** 2 / np.sqrt(20 + (Lbp - 50) ** 2); SC = 1 + 0.045 * Cbp; SH = 1 + 0.015 * Cbp * T
    RT = -np.sin(np.radians(2 * dth)) * RC
    return float(np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH)))


def lab_background(ax, AXL, L_bg=65.0, white=0.18):
    aa, bb = np.meshgrid(np.linspace(*AXL["a"], 541), np.linspace(*AXL["b"], 641))
    bg, ok = lab2srgb(np.full_like(aa, L_bg), aa, bb)
    bg = (1 - white) * bg + white
    bg[~ok] = 0.93
    ax.imshow(bg, origin="lower", extent=(*AXL["a"], *AXL["b"]), interpolation="bilinear", zorder=0)
    t = np.linspace(0, 2 * np.pi, 400)
    for C in (10, 20, 30, 40):
        ax.plot(C * np.cos(t), C * np.sin(t), color="white", lw=0.6, ls=(0, (2, 2)), zorder=1, alpha=0.9)
        ax.text(-0.5 * C - 0.6, 0.866 * C + 0.6, f"$C^*$={C}", fontsize=7, color="#4D4D4D", rotation=-30, ha="right",
                va="bottom", zorder=2, path_effects=[pe.withStroke(linewidth=1.6, foreground="white", alpha=0.7)])
    ax.axhline(0, color="#6B6B6B", lw=0.5, zorder=1); ax.axvline(0, color="#6B6B6B", lw=0.5, zorder=1)
    ax.set_xlim(*AXL["a"]); ax.set_ylim(*AXL["b"]); ax.set_aspect("equal")
    ax.set_xlabel(r"CIELAB $a^*$  (green $\leftrightarrow$ red)"); ax.set_ylabel(r"CIELAB $b^*$  (blue $\leftrightarrow$ yellow)")


def mark(ax, a, b, m, fc, s, lw=0.9, z=5):
    ax.scatter([a], [b], marker=m, s=s, facecolors=fc, edgecolors="#1A1A1A", linewidths=lw, zorder=z)


HALO = [pe.withStroke(linewidth=2.2, foreground="white")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--saxs", default=None, help="default: <repo>/data/saxs/saxs-measured-q_q_normalized_plotted_data.csv")
    ap.add_argument("--out", default="results/paper")
    A = ap.parse_args()
    if A.saxs is None:
        A.saxs = os.path.join(A.repo, "data", "saxs", "saxs-measured-q_q_normalized_plotted_data.csv")
    R = A.repo
    fig_dir = os.path.join(A.out, "figures", "main"); tab_dir = os.path.join(A.out, "tables")
    os.makedirs(fig_dir, exist_ok=True); os.makedirs(tab_dir, exist_ok=True)
    fd_root = os.path.join(R, "data", "fdtd")
    sd = np.load(os.path.join(R, "results", "cache", "spectral_densities.npz"))
    lab = pd.read_csv(os.path.join(R, "results", "reference_20261213", "CIELAB_all_families.csv"))
    hem = pd.read_csv(os.path.join(R, "results", "reference_20261213", "tomography_NA_vs_hemispherical_colour.csv"))
    sx = pd.read_csv(A.saxs)
    lam = np.arange(380.0, 900.1, 1.0)

    # ---------------------------------------------------------------- load spectra per colour
    D = {}
    for c, p in META.items():
        ri = pd.read_csv(os.path.join(R, "data", "materials", f"RI_{p['code']}.txt"), sep=None, engine="python")
        n = np.interp(lam, ri.iloc[:, 0].values, ri.iloc[:, 1].values)
        ne = np.sqrt(bruggeman(n ** 2, p["phi"]))
        s = sx[(sx.panel == c) & (sx.entity == "SAXS")].sort_values("x")
        kt = sd[f"Tomography|{c}|k"] / 1000.0; ct = sd[f"Tomography|{c}|chi"]            # nm^-1 at the 126 % scale
        me = pd.read_csv(os.path.join(R, "data", "measured", "microspectrophotometry_100x", f"{p['meas']}_100x_average_std.csv"))
        me = me[(me.wavelength_nm >= 380) & (me.wavelength_nm <= 900)]
        fd = pd.read_csv(one(f"{fd_root}/FDTD_Reciprocal_NA/SVariabilis_gscale_126/TabulatedSolid_air_126scaled/{p['fd']}_gscale126*/processed/spectra.csv"))
        ch = pd.read_csv(one(f"{fd_root}/FDTD_Reciprocal_NA/SVariabilis_gscale_126/Chitin_AirVoid_126scaled/{p['ch']}_gscale126*/processed/spectra.csv"))
        mrj = pd.read_csv(one(f"{fd_root}/{p['mrj']}/FDTD_results/MRJ_inverse_jammed_idx0000_*_yp1_d25_t20/processed/spectra.csv"))
        shu = pd.read_csv(one(f"{fd_root}/FDTD_Periodic_UnitCells/SHU4000_Multicolour_Corrected/07_FDTD_RESULTS/*/{p['shu']}_sphere_air_yp1_d20_t20/processed/spectra.csv"))
        ms = pd.read_csv(one(f"{fd_root}/MinimalSurfaceResults/P6_Multicolour_MinimalSurface/independent_relaxation_v2scale_20261210/03_FDTD/P6_G128_{p['ms']}_indep_v2scale_yp1_d20_t20/processed/spectra.csv"))
        D[c] = dict(n=n, ne=ne, ri=ri, s=s, kt=kt, ct=ct, mx=me.wavelength_nm.values,
                    my=me.mean_reflectance.rolling(15, center=True, min_periods=1).mean().values,
                    fd=fd, ch=ch, mrj=mrj, shu=shu, ms=ms)

    # ================================================================== Fig 2d: SAXS calibration
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.0), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    for ax, c in zip(axs, COLS):
        d = D[c]
        k100 = d["kt"] * SCALE_FDTD                    # as reconstructed (10 nm voxels)
        win = lambda k, y: y / np.nanmax(y[(k >= 0.012) & (k <= 0.045)])   # normalise inside the plotted window
        ax.plot(d["s"].x, d["s"].y, color="#1A1A1A", lw=1.4, label="USAXS $I(q)$")
        ax.plot(k100, win(k100, d["ct"]), color=CC[c], lw=1.2, ls=(0, (1, 1.3)), label=r"tomogram $\tilde\chi_V(k)$, as reconstructed")
        ax.plot(k100 / SCALE_SAXS, win(k100 / SCALE_SAXS, d["ct"]), color=CC[c], lw=1.4, ls=(0, (5, 2)), label=r"tomogram $\tilde\chi_V(k)$, $\times$1.18 in length")
        ax.set_xlim(0.012, 0.045); ax.set_ylim(0, 1.08)
        ax.set_title(f"{c}", color=CC[c]); ax.set_xlabel(r"$q$, $k$ (nm$^{-1}$)")
    axs[0].set_ylabel("Peak-normalised")
    h = [Line2D([], [], color="#1A1A1A", lw=1.4), Line2D([], [], color="#6B6B6B", lw=1.2, ls=(0, (1, 1.3))), Line2D([], [], color="#6B6B6B", lw=1.4, ls=(0, (5, 2)))]
    fig.legend(h, ["USAXS $I(q)$", r"tomogram $\tilde\chi_V(k)$, as reconstructed", r"tomogram $\tilde\chi_V(k)$, lengths $\times$1.18"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.2))
    # Shows: USAXS intensity and tomogram spectral density vs wavenumber, four panels (Blue, Green, Yellow, Orange); rescaling the tomograms by 1.18 aligns their peaks with USAXS.
    # Methods:
    # 1. USAXS: azimuthally integrated, peak-normalised curves (saxs-measured-q_q_normalized_plotted_data.csv).
    # 2. Tomogram spectral density chi_V(k) from s_var_rep results/cache/spectral_densities.npz (126 % scale), converted to the as-reconstructed scale (x1.26 in k).
    # 3. Dashed: the as-reconstructed curve with all lengths multiplied by 1.18 (mean SAXS/tomogram peak ratio).
    fig.savefig(os.path.join(fig_dir, "Fig2d_SAXS_vs_tomogram_calibration.png")); plt.close(fig)

    # ================================================================== Fig 3: single scattering
    rows = []
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.30, wspace=0.06)
    for ax, c, L in zip(axs.flat, COLS, "abcd"):
        d = D[c]
        Ssaxs = lambda q, s=d["s"]: np.interp(q, s.x.values, s.y.values)
        Stomo = lambda q, kt=d["kt"], ct=d["ct"]: np.interp(q, kt, ct)
        Rs = single_scattering(Ssaxs, d["ne"], lam); Rt = single_scattering(Stomo, d["ne"], lam)
        fx, fy = d["fd"].wavelength_nm.values, d["fd"].r_na_unpolarized.values
        ax.plot(d["mx"], nrm(d["mx"], d["my"]), color="#1A1A1A", lw=1.4)
        ax.plot(fx, nrm(fx, fy), color="#8C8C8C", lw=1.4)
        ax.plot(lam, nrm(lam, Rs), color=CC[c], lw=1.5, ls=(0, (5, 2)))
        ax.plot(lam, nrm(lam, Rt), color=CC[c], lw=1.3, ls=(0, (1, 1.3)))
        ax.set_title(f"{c} scales", color=CC[c]); ax.set_xlim(380, 900); ax.set_ylim(0, 1.08)
        letter(ax, L, dx=-0.12)
        rows.append(dict(colour=c, n_eff_550=round(float(np.interp(550, lam, d["ne"])), 3),
                         q_SAXS_peak_nm_inv=round(float(d["s"].x.values[np.argmax(d["s"].y.values)]), 5),
                         lam_meas=peak(d["mx"], d["my"]), lam_SAXS_single=peak(lam, Rs), lam_SAXS_single_noK4=peak(lam, Rs / (2 * np.pi / lam) ** 4),
                         lam_tomo_single=peak(lam, Rt), lam_FDTD_nk=round(peak(fx, fy), 1),
                         FWHM_meas=fwhm(d["mx"], d["my"]), FWHM_SAXS_single=fwhm(lam, Rs), FWHM_tomo_single=fwhm(lam, Rt), FWHM_FDTD_nk=round(fwhm(fx, fy), 1)))
    for ax in axs[1]: ax.set_xlabel("Wavelength (nm)")
    for ax in axs[:, 0]: ax.set_ylabel("Peak-normalised reflectance")
    h = [Line2D([], [], color="#1A1A1A", lw=1.4), Line2D([], [], color="#8C8C8C", lw=1.4),
         Line2D([], [], color="#4D4D4D", lw=1.5, ls=(0, (5, 2))), Line2D([], [], color="#4D4D4D", lw=1.3, ls=(0, (1, 1.3)))]
    fig.legend(h, ["Measured (MSP, NA 0.9)", r"FDTD of tomogram, measured $\tilde n(\lambda)$", r"Single scattering from USAXS $I(q)$",
                   r"Single scattering from tomogram $\tilde\chi_V(k)$"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    # Shows: Peak-normalised reflectance vs wavelength for the four scales: measured, FDTD of tomogram, single-scattering predictions from USAXS and from tomogram spectral density.
    # Methods:
    # 1. Measured: averaged 100x microspectrophotometry, 15-point running mean; FDTD: 126 %-scaled tomogram, measured complex index, NA 0.9 reflectance.
    # 2. Single scattering (first Born): R ~ k0^4 * structure function at q = 2 n_eff k0 cos(alpha/2), averaged over collection angles up to NA 0.9 (refracted), weight sin(alpha_ext)(1+cos^2 alpha)/2.
    # 3. n_eff(lambda): Bruggeman with the tomogram solid fraction and measured n(lambda); absorption and multiple scattering not included.
    # 4. Structure function: USAXS I(q) (held constant beyond 0.015-0.042 nm^-1) or tomogram chi_V(k) at the 126 % scale. All curves divided by their maximum in 400-880 nm.
    fig.savefig(os.path.join(fig_dir, "Fig3_single_scattering.png")); plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(tab_dir, "single_scattering_Born_vs_measured_FDTD.csv"), index=False)

    # ================================================================== Fig 4a: n and kappa
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.9))
    fig.subplots_adjust(wspace=0.55)
    chit = pd.read_csv(os.path.join(R, "data", "materials", "ri_chitin.txt"), sep=None, engine="python", header=None, comment="#")
    for c in COLS:
        ri = D[c]["ri"]; m = (ri.iloc[:, 0] >= 380) & (ri.iloc[:, 0] <= 900)
        a1.plot(ri.iloc[:, 0][m], ri.iloc[:, 1][m], color=CC[c], lw=1.3, label=c)
        a2.plot(ri.iloc[:, 0][m], ri.iloc[:, 2][m] * 1e3, color=CC[c], lw=1.3)
    try:
        cw = pd.to_numeric(chit.iloc[:, 0], errors="coerce"); cn = pd.to_numeric(chit.iloc[:, 1], errors="coerce")
        cw = cw * (1000 if cw.max() < 5 else 1); mm = (cw >= 380) & (cw <= 900)
        a1.plot(cw[mm], cn[mm], color="#1A1A1A", lw=1.0, ls=(0, (4, 2)), label="chitin")
    except Exception as e:  # noqa
        print("chitin curve skipped:", e)
    a1.set_xlabel("Wavelength (nm)"); a1.set_ylabel(r"$n$"); a2.set_xlabel("Wavelength (nm)"); a2.set_ylabel(r"$\kappa$ ($\times10^{-3}$)")
    a1.legend(fontsize=7, handlelength=1.2, loc="upper right")
    letter(a1, "a", dx=-0.42);
    # Shows: real (n) and imaginary (kappa) refractive index vs wavelength of the four scale materials and of chitin; Yellow and Orange absorb most below 500 nm.
    # Methods:
    # 1. Sample-specific complex index from the attenuation of single scales in index-matching oil and in air (Plot_attenuation_simulation_experiment_and_RI.py, RI_Calcs_improved.py); files s_var_rep data/materials/RI_<code>.txt.
    # 2. Chitin: ri_chitin.txt (literature dispersion) for comparison.
    fig.savefig(os.path.join(fig_dir, "Fig4a_refractive_index.png")); plt.close(fig)

    # ================================================================== Fig 4c / 5d: CIELAB
    AXL = dict(a=(-38, 16), b=(-20, 44))
    get = lambda fam, col: lab[(lab.family == fam) & (lab.colour == col)].iloc[0]
    # (a) beetle
    fig, ax = plt.subplots(figsize=(3.5, 4.3))
    lab_background(ax, AXL)
    off = {"Blue": (2.4, -0.4, "left"), "Green": (-2.6, 1.2, "right"), "Yellow": (2.4, -1.6, "left"), "Orange": (2.4, 0.0, "left")}
    for col in COLS:
        r0, r1, r2, r3 = get("Tomography, chitin n,k", col), get("Tomography", col), get("Skeleton", col), get("Measured (100×)", col)
        ax.annotate("", xy=(r1.a, r1.b), xytext=(r0.a, r0.b), zorder=3,
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#1A1A1A", mutation_scale=7, shrinkA=3, shrinkB=4))
        ax.plot([r1.a, r3.a], [r1.b, r3.b], color="#4D4D4D", lw=0.7, ls=(0, (3, 2)), zorder=3)
        ax.plot([r1.a, r2.a], [r1.b, r2.b], color="#4D4D4D", lw=0.6, zorder=3)
        mark(ax, r0.a, r0.b, "o", "none", 30, lw=1.0); mark(ax, r2.a, r2.b, "D", r2.sRGB_hex, 26)
        mark(ax, r1.a, r1.b, "o", r1.sRGB_hex, 42); mark(ax, r3.a, r3.b, "*", r3.sRGB_hex, 130, lw=0.8)
        dx, dy, ha = off[col]
        ax.text(r3.a + dx, r3.b + dy, col, fontsize=8, ha=ha, va="center", zorder=6, path_effects=HALO)
    hA = [Line2D([], [], ls="", marker="*", ms=10, mfc="#BBBBBB", mec="#1A1A1A", label="Measured (MSP, NA 0.9)"),
          Line2D([], [], ls="", marker="o", ms=6.5, mfc="#BBBBBB", mec="#1A1A1A", label=r"Tomogram FDTD, measured $\tilde n(\lambda)$"),
          Line2D([], [], ls="", marker="o", ms=6, mfc="none", mec="#1A1A1A", label="Tomogram FDTD, lossless chitin"),
          Line2D([], [], ls="", marker="D", ms=5, mfc="#BBBBBB", mec="#1A1A1A", label="Volume-matched skeleton FDTD")]
    ax.legend(handles=hA, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=1, handletextpad=0.4)
    ax.set_title("Pigment shifts Yellow and Orange towards yellow")
    # Shows: CIELAB a*b* over an L*=65 hue-chroma background; Blue, Green, Yellow, Orange: measured colour, tomogram FDTD with measured and lossless index (arrow = effect of absorption), skeleton.
    # Methods:
    # 1. CIELAB (CIE 1931 2-degree, D65) from results/reference_20261213/CIELAB_all_families.csv (structural_colour_analysis_20261213.py).
    # 2. Tomogram and skeleton: FDTD pipeline (i), NA 0.9, 126 % scale; marker fill = sRGB of each spectrum.
    # 3. Background: sRGB of each (a*, b*) at L*=65, lightened 18 % to white, grey outside sRGB; dotted circles = chroma C*.
    fig.savefig(os.path.join(fig_dir, "Fig4c_CIELAB_beetle.png")); plt.close(fig)
    # (b) models
    fig, ax = plt.subplots(figsize=(3.5, 4.3))
    lab_background(ax, AXL)
    offB = {"Blue": (2.2, -1.6, "left"), "Green": (-0.5, 3.0, "center"), "Yellow": (1.2, -2.8, "left"), "Orange": (2.4, -1.4, "left")}
    dE_rows = []
    for col in COLS:
        h_ = hem[hem.colour == col].iloc[0]
        for fam, m_, s_ in (("Inverse MRJ", "s", 30), ("Inverse UD-SHU", "^", 34), ("UD-SHU minimal surface", "v", 34), ("UD-SHU χ=0.35 complement", None, None)):
            r = get(fam, col)
            dE_rows.append(dict(colour=col, family=fam, dE00_vs_tomo_hemispherical=round(de2000(h_.L_hem, h_.a_hem, h_.b_hem, r.L, r.a, r.b), 1),
                                dE00_vs_tomo_NA=round(r.dE00_vs_tomography, 1)))
            if m_ is None: continue
            ax.plot([h_.a_hem, r.a], [h_.b_hem, r.b], color="#4D4D4D", lw=0.6, zorder=3)
            mark(ax, r.a, r.b, m_, r.sRGB_hex, s_)
        mark(ax, h_.a_hem, h_.b_hem, "o", hexof(h_.L_hem, h_.a_hem, h_.b_hem), 46, lw=1.4)
        dx, dy, ha = offB[col]
        ax.text(h_.a_hem + dx, h_.b_hem + dy, col, fontsize=8, ha=ha, va="center", zorder=6, path_effects=HALO)
    hB = [Line2D([], [], ls="", marker="o", ms=7, mfc="#BBBBBB", mec="#1A1A1A", mew=1.4, label="Tomogram FDTD, hemispherical"),
          Line2D([], [], ls="", marker="s", ms=5.5, mfc="#BBBBBB", mec="#1A1A1A", label="Inverse MRJ"),
          Line2D([], [], ls="", marker="^", ms=6, mfc="#BBBBBB", mec="#1A1A1A", label=r"Inverse UD-SHU ($\chi$=0.002)"),
          Line2D([], [], ls="", marker="v", ms=6, mfc="#BBBBBB", mec="#1A1A1A", label="UD-SHU minimal surface")]
    ax.legend(handles=hB, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=1, handletextpad=0.4)
    ax.set_title(r"Periodic models at matched $k^*$ vs tomogram")
    # Shows: CIELAB a*b* over an L*=65 background; per scale colour, tomogram hemispherical reflectance vs total reflectance of inverse MRJ, inverse UD-SHU and UD-SHU minimal surface.
    # Methods:
    # 1. Models: periodic unit cell, one period, total reflectance (pipeline ii); tomogram: hemispherical reflectance of pipeline (i), comparable observable.
    # 2. CIELAB from results/reference_20261213 tables; CIEDE2000 recomputed here and written to tables/dE00_models_vs_tomogram_hemispherical.csv.
    fig.savefig(os.path.join(fig_dir, "Fig5d_CIELAB_models.png")); plt.close(fig)
    pd.DataFrame(dE_rows).to_csv(os.path.join(tab_dir, "dE00_models_vs_tomogram_hemispherical.csv"), index=False)

    # ================================================================== Fig 5c: model spectra
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    pk = []
    for ax, c in zip(axs, COLS):
        d = D[c]
        x0, y0 = d["fd"].wavelength_nm.values, d["fd"].r_hemisphere_unpolarized.values
        ax.plot(x0, nrm(x0, y0), color="#1A1A1A", lw=1.5)
        row = dict(colour=c, lam_tomo_hemispherical=round(peak(x0, y0), 1), lam_tomo_NA=round(peak(x0, d["fd"].r_na_unpolarized.values), 1))
        for key, ls, nm in (("mrj", (0, (5, 2)), "MRJ"), ("shu", (0, (1, 1.3)), "UDSHU"), ("ms", "-", "MS")):
            t = d[key]; x, y = t.wavelength_nm.values, t.R_unpolarized.values
            ax.plot(x, nrm(x, y), color=CC[c], lw=1.2, ls=ls, alpha=0.95 if nm != "MS" else 0.6)
            row[f"lam_{nm}"] = round(peak(x, y), 1)
        pk.append(row)
        ax.set_title(c, color=CC[c]); ax.set_xlim(380, 900); ax.set_ylim(0, 1.08); ax.set_xlabel("Wavelength (nm)")
    axs[0].set_ylabel("Peak-normalised $R$")
    h = [Line2D([], [], color="#1A1A1A", lw=1.5), Line2D([], [], color="#6B6B6B", lw=1.2, ls=(0, (5, 2))),
         Line2D([], [], color="#6B6B6B", lw=1.2, ls=(0, (1, 1.3))), Line2D([], [], color="#6B6B6B", lw=1.2, alpha=0.6)]
    fig.legend(h, ["tomogram (hemispherical)", "inverse MRJ", r"inverse UD-SHU ($\chi$=0.002)", "UD-SHU minimal surface"],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.17))
    # Shows: Peak-normalised reflectance vs wavelength, four panels (Blue, Green, Yellow, Orange): tomogram hemispherical reflectance vs total reflectance of three k*-matched model families.
    # Methods:
    # 1. Tomogram: FDTD pipeline (i), 126 % scale, measured complex index, reflectance into the whole back hemisphere.
    # 2. Models: periodic cells scaled so that their chi_V peak equals the tomogram's, one period, total reflectance (pipeline ii), same complex index.
    # 3. Each curve divided by its maximum in 400-880 nm; peak wavelengths in tables/peak_wavelengths_models_vs_tomogram_hemispherical.csv.
    fig.savefig(os.path.join(fig_dir, "Fig5c_models_vs_tomogram_spectra.png")); plt.close(fig)
    pd.DataFrame(pk).to_csv(os.path.join(tab_dir, "peak_wavelengths_models_vs_tomogram_hemispherical.csv"), index=False)
    print(pd.DataFrame(rows).to_string()); print(pd.DataFrame(pk).to_string())
    print(pd.DataFrame(dE_rows).pivot(index="family", columns="colour", values="dE00_vs_tomo_hemispherical")[COLS])


if __name__ == "__main__":
    main()
