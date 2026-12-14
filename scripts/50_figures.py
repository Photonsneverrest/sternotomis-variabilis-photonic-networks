#!/usr/bin/env python
"""Draw the six figures added to the report on 13 Dec 2026 from results/tables
and results/cache. Plain matplotlib; 4.7 in wide (4:3 beamer slide width).

Outputs (results/figures/):
  CIELAB_ab_all_families.png, Minkowski_functionals_all_families.png,
  Skeleton_network_statistics.png, Spectral_density_all_families.png,
  UDSHU_period_convergence.png, Tomography_sampleRI_vs_chitin.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svar.paths import RESULTS, CACHE, COLOURS, HEX, spectra_index  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
T = RESULTS / "tables"; F = RESULTS / "figures"
SHORT = {"Tomography": "Tomo.", "Skeleton": "Skel.", "Inverse MRJ": "Inv. MRJ", "Inverse UD-SHU": "Inv. UD-SHU",
         "UD-SHU minimal surface": "UD-SHU MS", "UD-SHU chi=0.35 complement": "χ=0.35 compl."}
OFF = {"Blue": -0.21, "Green": -0.07, "Yellow": 0.07, "Orange": 0.21}


def letter(ax, s, dx=-0.18):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def cielab():
    lab = pd.read_csv(T / "CIELAB_all_families.csv")
    FAM = [("Tomography", "o", "Tomography FDTD"), ("Skeleton", "D", "Skeleton FDTD"), ("Inverse MRJ", "s", "Inverse MRJ"),
           ("Inverse UD-SHU", "^", "Inverse UD-SHU (χ=0.002)"), ("UD-SHU minimal surface", "v", "UD-SHU minimal surface"),
           ("UD-SHU chi=0.35 complement", "P", "UD-SHU χ=0.35 complement"), ("Measured (100x)", "*", "Measured, 100× (NA 0.9)")]
    fig, ax = plt.subplots(figsize=(4.7, 2.95))
    ax.axhline(0, color="#BBBBBB", lw=0.6, zorder=0); ax.axvline(0, color="#BBBBBB", lw=0.6, zorder=0)
    for c in COLOURS:
        sub = lab[lab.colour == c]; t = sub[sub.family == "Tomography"].iloc[0]
        for f, m, _ in FAM:
            r = sub[sub.family == f]
            if len(r) == 0:
                continue
            r = r.iloc[0]
            if f != "Tomography":
                ax.plot([t.a, r.a], [t.b, r.b], color=HEX[c], lw=0.5, alpha=0.45, zorder=1)
            ax.scatter(r.a, r.b, marker=m, s=70 if m == "*" else 34, facecolor=r.sRGB_hex, edgecolor=HEX[c], linewidth=1.1, zorder=3)
    for c, (x, y) in {"Blue": (-37, -13), "Green": (-39, 19), "Yellow": (-12, 42), "Orange": (12, 42)}.items():
        ax.text(x, y, c, color=HEX[c], fontsize=8, fontweight="bold")
    ax.set_xlabel("CIELAB $a^*$"); ax.set_ylabel("CIELAB $b^*$")
    ax.set_xlim(-40, 22); ax.set_ylim(-16, 47); ax.set_aspect("equal")
    h = [Line2D([], [], marker=m, ls="", mfc="white", mec="#333333", ms=8 if m == "*" else 5.5, label=l) for _, m, l in FAM]
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.02, 0.5), handletextpad=0.3, borderaxespad=0)
    ax.set_title("Calculated colours of all structure families")
    fig.savefig(F / "CIELAB_ab_all_families.png"); plt.close(fig)


def minkowski():
    fams = list(SHORT)
    mink = pd.read_csv(T / "minkowski_functionals_all_families.csv").merge(
        pd.read_csv(T / "connectivity_audit_all_families.csv")[["family", "colour", "chi_V_ell3_clean"]], on=["family", "colour"])
    fig, axs = plt.subplots(1, 3, figsize=(4.7, 2.35), sharex=True)
    for ax, (q, lab) in zip(axs, [("S_V_ell", "$s\\,\\ell^*$"), ("M_V_ell2", "$M_V\\,\\ell^{*2}$"), ("chi_V_ell3_clean", "$\\chi_E\\,\\ell^{*3}/V$")]):
        for i, f in enumerate(fams):
            for c in COLOURS:
                r = mink[(mink.family == f) & (mink.colour == c)]
                ax.plot(i + OFF[c], r[q].values[0], "o", ms=4, mfc=HEX[c], mec="k", mew=0.3)
        ax.set_xticks(range(len(fams))); ax.set_xticklabels([SHORT[f] for f in fams], rotation=60, ha="right"); ax.set_ylabel(lab)
        ax.axhline(0, color="#BBBBBB", lw=0.6, zorder=0); ax.margins(x=0.06, y=0.08)
    for ax, t, l in zip(axs, ["Surface", "Mean curvature", "Euler characteristic"], "abc"):
        ax.set_title(t); letter(ax, l, -0.3)
    fig.tight_layout(w_pad=0.6); fig.savefig(F / "Minkowski_functionals_all_families.png"); plt.close(fig)


def network():
    net = pd.read_csv(T / "skeleton_network_statistics_all_families.csv")
    A = np.load(CACHE / "network_angles.npz")
    F5 = list(SHORT)[:5]
    fig, axs = plt.subplots(1, 2, figsize=(4.7, 2.5), gridspec_kw=dict(width_ratios=[1, 1.4]))
    ax = axs[0]
    for i, f in enumerate(F5):
        for c in COLOURS:
            r = net[(net.family == f) & (net.colour == c)]
            ax.plot(i + OFF[c], r.Z_junction_mean.values[0], "o", ms=4, mfc=HEX[c], mec="k", mew=0.3)
    ax.set_xticks(range(len(F5))); ax.set_xticklabels([SHORT[f] for f in F5], rotation=60, ha="right")
    ax.set_ylabel("Mean junction coordination ⟨Z⟩"); ax.margins(x=0.08, y=0.1); ax.set_title("Coordination")
    ax = axs[1]; bins = np.linspace(0, 180, 37); bc = 0.5 * (bins[1:] + bins[:-1])
    for c in COLOURS:
        h, _ = np.histogram(A[f"Tomography|{c}"], bins=bins, density=True); ax.plot(bc, h, color=HEX[c], lw=1.2)
    sty = {"Inverse MRJ": ("k", "--"), "Inverse UD-SHU": ("#6B6B6B", ":"), "UD-SHU minimal surface": ("#6B6B6B", "-.")}
    for f, (cc, ls) in sty.items():
        a = np.concatenate([A[f"{f}|{c}"] for c in (["Blue"] if f == "Inverse MRJ" else COLOURS)])
        h, _ = np.histogram(a, bins=bins, density=True); ax.plot(bc, h, color=cc, ls=ls, lw=1.2)
    ax.axvline(109.47, color="#BBBBBB", lw=0.6, zorder=0)
    ax.set_xlabel("Bond angle θ (°)"); ax.set_ylabel("P(θ) (1/°)"); ax.set_xlim(0, 180); ax.set_ylim(0, 0.026)
    hh = [Line2D([], [], color="#3F9A68", lw=1.2, label="Tomography (colour = beetle)")] + \
         [Line2D([], [], color=cc, ls=ls, lw=1.2, label=SHORT[f]) for f, (cc, ls) in sty.items()]
    ax.legend(handles=hh, loc="upper left", handlelength=1.8, borderaxespad=0.1, labelspacing=0.2)
    ax.set_title("Bond angles (grey line: 109.5°)")
    letter(axs[0], "a", -0.45); letter(axs[1], "b", -0.25)
    fig.tight_layout(w_pad=1.0); fig.savefig(F / "Skeleton_network_statistics.png"); plt.close(fig)


def spectral_density():
    S = np.load(CACHE / "spectral_densities.npz")
    st = {"Tomography": ("k", "-", 1.4), "Skeleton": ("#6B6B6B", "-", 0.9), "Inverse MRJ": ("#1f77b4", "--", 1.0),
          "Inverse UD-SHU": ("#9467bd", ":", 1.2), "UD-SHU minimal surface": ("#d62728", "-.", 1.0)}
    fig, axs = plt.subplots(2, 2, figsize=(4.7, 3.2), sharex=True, sharey=True)
    for ax, c in zip(axs.ravel(), COLOURS):
        for f, (cc, ls, lw) in st.items():
            k = S[f"{f}|{c}|k"]; x = S[f"{f}|{c}|chi"]; sel = (k > 2) & (k < 80); band = (k > 8) & (k < 60)
            ax.plot(k[sel], x[sel] / x[band].max(), color=cc, ls=ls, lw=lw, label=SHORT[f])
        ax.set_title(c, color=HEX[c], fontweight="bold"); ax.set_xlim(5, 60); ax.set_ylim(0, 1.08)
    for ax in axs[1]:
        ax.set_xlabel("$k$ (rad µm$^{-1}$)")
    for ax in axs[:, 0]:
        ax.set_ylabel("$\\tilde\\chi_V(k)\\,/\\,\\max\\tilde\\chi_V$")
    axs[0, 1].legend(loc="upper right", handlelength=1.8, borderaxespad=0.1, labelspacing=0.2)
    fig.tight_layout(h_pad=0.4, w_pad=0.4); fig.savefig(F / "Spectral_density_all_families.png"); plt.close(fig)


def convergence():
    sp = pd.read_csv(CACHE / "convergence_spectra.csv"); conv = pd.read_csv(T / "UDSHU_DB_chi005_period_convergence.csv")
    fig, axs = plt.subplots(1, 3, figsize=(4.7, 2.35), gridspec_kw=dict(width_ratios=[1.7, 1, 1]))
    ns = [1, 2, 3, 4, 6, 8]; cols = plt.cm.viridis(np.linspace(0.05, 0.85, len(ns)))
    ax = axs[0]
    for n, g in zip(ns, cols):
        ax.plot(sp.wavelength_nm, sp[f"R_yp{n}"], color=g, lw=0.8 if n not in (6, 8) else 1.1, label=f"{n}")
    ax.set_xlabel("λ (nm)"); ax.set_ylabel("$R$ (unpolarised)"); ax.set_xlim(365, 950); ax.set_ylim(0, 0.95)
    ax.legend(title="periods", title_fontsize=7, loc="upper left", ncol=6, handlelength=0.8, columnspacing=0.5, handletextpad=0.3, borderaxespad=0.1)
    ax = axs[1]; ax.plot(conv.periods, conv.dE00_vs_yp8, "o-", color="k", ms=3.5, lw=1); ax.axhline(1, color="#BBBBBB", lw=0.6, ls="--")
    ax.set_xlabel("periods"); ax.set_ylabel("ΔE$_{00}$ to 8 periods"); ax.set_xticks(ns)
    ax = axs[2]
    ax.plot(conv.periods, conv.R_mean_400_700, "o-", color="k", ms=3.5, lw=1, label="400–700 nm")
    ax.plot(conv.periods, conv.R_mean_400_950, "s--", color="#6B6B6B", ms=3, lw=1, label="365–950 nm")
    ax.set_xlabel("periods"); ax.set_ylabel("band-mean $R$"); ax.set_xticks(ns); ax.set_ylim(0.06, 0.31)
    ax.legend(loc="lower right", handlelength=1.4, borderaxespad=0.1)
    letter(axs[0], "a", -0.22); letter(axs[1], "b", -0.42); letter(axs[2], "c", -0.55)
    fig.tight_layout(w_pad=0.5); fig.savefig(F / "UDSHU_period_convergence.png"); plt.close(fig)


def chitin():
    idx = spectra_index()
    fig, axs = plt.subplots(2, 2, figsize=(4.7, 3.0), sharex=True)
    for ax, c in zip(axs.ravel(), COLOURS):
        for fam, kw in [("Tomography", dict(color=HEX[c], lw=1.3, label="sample-specific $\\tilde n(\\lambda)$")),
                        ("Tomography, chitin n,k", dict(color="k", lw=0.9, ls="--", label="chitin $\\tilde n(\\lambda)$, $k=0$"))]:
            p, col = idx[(fam, c)]; d = pd.read_csv(p); ax.plot(d.wavelength_nm, d[col], **kw)
        ax.set_title(c, color=HEX[c], fontweight="bold"); ax.set_xlim(365, 950)
    for ax in axs[1]:
        ax.set_xlabel("λ (nm)")
    for ax in axs[:, 0]:
        ax.set_ylabel("$R_{\\mathrm{NA}=0.9}$")
    axs[0, 0].legend(fontsize=6.8, loc="upper right", borderaxespad=0.1, handlelength=1.6)
    fig.tight_layout(h_pad=0.4, w_pad=0.6); fig.savefig(F / "Tomography_sampleRI_vs_chitin.png"); plt.close(fig)


if __name__ == "__main__":
    F.mkdir(parents=True, exist_ok=True)
    for fn in (cielab, convergence, chitin):
        fn()
    if (T / "minkowski_functionals_all_families.csv").exists():
        minkowski(); spectral_density()
    if (CACHE / "network_angles.npz").exists():
        network()
    print("figures in", F)
