#!/usr/bin/env python3
r"""make_paper_figures.py -- composes the five main figures and SI Fig. S1 of the paper at final size
(7.0 in = 178 mm wide) from ONE style sheet (svar_paper.mplstyle), as vector PDF (Overleaf) and SVG with
editable text (Illustrator). Raster content (photographs, micrographs, k-space images, SEM, 2D USAXS, renders)
is embedded unresampled up to 450 ppi at print size; every curve, marker and label is vector.

Usage (repository root):
    python scripts/paper/make_all_paper_figures.py          # runs this script among others
    python scripts/paper/make_paper_figures.py --repo . --out results/paper

Inputs (repository unless stated; all paths printed into results/paper/figures/PROVENANCE_figures.csv):
  data/measured/microspectrophotometry_100x/*_100x_average_std.csv    MSP mean/SD, N = 10 scales per colour (V. Bauernfeind)
  data/measured/microspectrophotometry_100x/elytra_100x_average_std.csv (copied from ViolaB_Measurements/Lightmicroscope)
  data/saxs/Beetle_eiger2_*_c.dat, saxs-measured-q_q_normalized_plotted_data.csv   USAXS (ESRF ID02)
  data/scale_geometry/Svariabilis_scale_geometry_analysis.xlsx         SEM scale dimensions (V. Bauernfeind)
  data/images/*.jpg      raster panels cropped from V. Bauernfeind's 600-ppi figures (data/images/README.md)
  data/images/renders/*.png   Blender renders of the tomograms (scripts/paper/prepare_tomogram_render_meshes.py +
                              legacy/render_skeletons_blender.py)
  data/materials/RI_*.txt, ri_chitin.txt, data/fdtd/**/processed/spectra.csv, results/cache/spectral_densities.npz
  results/reference_20261213/{CIELAB_all_families, minkowski_functionals_all_families, connectivity_audit_all_families,
                              skeleton_network_statistics_all_families, tomography_NA_vs_hemispherical_colour}.csv
Outputs (--out):
  figures/main/Fig1.pdf/.svg ... Fig5.pdf/.svg, figures/si/FigS01_scale_geometry.pdf/.svg
  tables/figure_of_merit_all_families.csv, tables/rosch_macadam_max_chroma_D65_2deg.csv, tables/scale_geometry_summary.csv
  si/table_S_figure_of_merit.tex, previews/*.png (for checking only)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import NullFormatter
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_new_figures as M  # noqa: E402  (single-scattering model, colour helpers, META; its rcParams are overridden below)

plt.style.use(str(HERE / "svar_paper.mplstyle"))
Image.MAX_IMAGE_PIXELS = None

W = 7.0                                        # full page width (in)
COLS = M.COLS
CC = M.CC
GREY, DARK = "#6B6B6B", "#1A1A1A"
FAM_SHORT = {"Tomography": "Tomogram", "Skeleton": "Skeleton", "Inverse MRJ": "Inv. MRJ", "Inverse UD-SHU": "Inv. UD-SHU",
             "UD-SHU minimal surface": "Min. surface"}
PROV = []                                      # provenance rows: figure, panel, inputs, notes
CHECK = []                                     # layout check per figure (Canvas.check)


def prov(fig, panel, inputs, notes=""):
    PROV.append(dict(figure=fig, panel=panel, inputs=inputs, notes=notes))


# ------------------------------------------------------------------------------------------------ layout helpers
class Canvas:
    """Figure whose axes are placed in inches from the lower left corner."""

    def __init__(self, h, w=W):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w, h))

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, y / self.h, w / self.w, h / self.h], **kw)

    def letter(self, x, y, s):
        self.fig.text(x / self.w, y / self.h, s, fontsize=10, fontweight="bold", ha="left", va="top")

    def image(self, x, y, w, path, ppi=450, h=None):
        im = Image.open(path)
        if im.mode not in ("RGB", "RGBA"):
            im = im.convert("RGB")
        aspect = im.size[1] / im.size[0]
        h = w * aspect if h is None else h
        tw = int(round(w * ppi))
        if im.size[0] > tw:
            im = im.resize((tw, int(round(tw * aspect))), Image.LANCZOS)
        a = self.ax(x, y, w, h)
        a.imshow(np.asarray(im), interpolation="none", aspect="auto")
        a.set_axis_off()
        return a, h

    def check(self, name):
        """Text that collides with other text, or is smaller than 7 pt at final size (figures are made at final size)."""
        self.fig.canvas.draw(); r = self.fig.canvas.get_renderer()
        hidden = set()
        for a in self.fig.axes:
            for axis, lim in ((a.xaxis, a.get_xlim()), (a.yaxis, a.get_ylim())):
                lo, hi = min(lim), max(lim)
                for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                    if not (lo - 1e-9 * abs(hi - lo) <= tk.get_loc() <= hi + 1e-9 * abs(hi - lo)):
                        hidden.update({id(tk.label1), id(tk.label2)})
        T = [t for t in self.fig.findobj(Text) if t.get_visible() and t.get_text().strip() and t.get_alpha() != 0 and id(t) not in hidden]
        B = [t.get_window_extent(r) for t in T]
        hits = [(T[i].get_text()[:25], T[j].get_text()[:25]) for i in range(len(T)) for j in range(i + 1, len(T))
                if B[i].width > 0 and B[j].width > 0 and B[i].overlaps(B[j])
                and not (T[i].get_rotation() % 90 and T[j].get_rotation() % 90)]
        small = sorted({(t.get_text()[:25], t.get_fontsize()) for t in T if t.get_fontsize() < 6.95})
        CHECK.append(dict(figure=name, text_overlaps=hits, below_7pt=small))

    def save(self, out, name, sub="main"):
        self.check(name)
        d = Path(out) / "figures" / sub; d.mkdir(parents=True, exist_ok=True)
        p = Path(out) / "previews"; p.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(d / f"{name}.pdf")
        self.fig.savefig(d / f"{name}.svg")
        self.fig.savefig(p / f"{name}.png", dpi=200)
        plt.close(self.fig)


def col_title(ax, c, txt=None):
    ax.set_title(txt or c, color=CC[c], fontweight="bold", fontsize=7.5)


def smooth(y, n):
    return pd.Series(y).rolling(n, center=True, min_periods=1).mean().values


# ------------------------------------------------------------------------------------------------ data
def load(R, saxs_csv):
    fd_root = R / "data" / "fdtd"
    sd = np.load(R / "results" / "cache" / "spectral_densities.npz")
    ref = R / "results" / "reference_20261213"
    sx = pd.read_csv(saxs_csv)
    lam = np.arange(380.0, 900.1, 1.0)
    D = {}
    for c, p in M.META.items():
        ri = pd.read_csv(R / "data" / "materials" / f"RI_{p['code']}.txt", sep=None, engine="python")
        n = np.interp(lam, ri.iloc[:, 0].values, ri.iloc[:, 1].values)
        ne = np.sqrt(M.bruggeman(n ** 2, p["phi"]))
        s = sx[(sx.panel == c) & (sx.entity == "SAXS")].sort_values("x")
        me = pd.read_csv(R / "data" / "measured" / "microspectrophotometry_100x" / f"{p['meas']}_100x_average_std.csv")
        g = lambda pat: pd.read_csv(M.one(str(fd_root / pat)))
        D[c] = dict(
            n=n, ne=ne, ri=ri, s=s, kt=sd[f"Tomography|{c}|k"] / 1000.0, ct=sd[f"Tomography|{c}|chi"], me=me,
            fd=g(f"FDTD_Reciprocal_NA/SVariabilis_gscale_126/TabulatedSolid_air_126scaled/{p['fd']}_gscale126*/processed/spectra.csv"),
            ch=g(f"FDTD_Reciprocal_NA/SVariabilis_gscale_126/Chitin_AirVoid_126scaled/{p['ch']}_gscale126*/processed/spectra.csv"),
            mrj=g(f"{p['mrj']}/FDTD_results/MRJ_inverse_jammed_idx0000_*_yp1_d25_t20/processed/spectra.csv"),
            shu=g(f"FDTD_Periodic_UnitCells/SHU4000_Multicolour_Corrected/07_FDTD_RESULTS/*/{p['shu']}_sphere_air_yp1_d20_t20/processed/spectra.csv"),
            ms=g(f"MinimalSurfaceResults/P6_Multicolour_MinimalSurface/independent_relaxation_v2scale_20261210/03_FDTD/P6_G128_{p['ms']}_indep_v2scale_yp1_d20_t20/processed/spectra.csv"))
    tabs = dict(lab=pd.read_csv(ref / "CIELAB_all_families.csv"), mink=pd.read_csv(ref / "minkowski_functionals_all_families.csv"),
                conn=pd.read_csv(ref / "connectivity_audit_all_families.csv"), net=pd.read_csv(ref / "skeleton_network_statistics_all_families.csv"),
                hem=pd.read_csv(ref / "tomography_NA_vs_hemispherical_colour.csv"))
    return D, sd, tabs, lam


# ------------------------------------------------------------------------------------------------ colour figure of merit
def rosch_macadam_table():
    """Maximum CIELAB chroma per 1-degree hue of the Rosch-MacAdam optimal-colour solid (CIE 1931 2 deg, D65)
    and the lightness at which it occurs; circular 7-point running median ('smooth' columns)."""
    import colour
    shape = colour.SpectralShape(380, 780, 1)
    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy().align(shape)
    ill = colour.SDS_ILLUMINANTS["D65"].copy().align(shape)
    XYZ = np.asarray(colour.volume.solid_RoschMacAdam(cmfs, ill, point_order="Pulse Wave Width")).reshape(-1, 3)
    white = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"]
    Lab = colour.XYZ_to_Lab(XYZ / XYZ[:, 1].max(), white)
    C = np.hypot(Lab[:, 1], Lab[:, 2]); h = np.degrees(np.arctan2(Lab[:, 2], Lab[:, 1])) % 360
    rows = []
    for hd in range(360):
        m = np.abs((h - hd + 180) % 360 - 180) <= 0.5
        i = np.argmax(np.where(m, C, -1))
        rows.append((hd, C[i], Lab[i, 0], Lab[i, 1], Lab[i, 2]))
    t = pd.DataFrame(rows, columns=["hue_deg", "C_max", "L_at_Cmax", "a", "b"])
    for col in ("C_max", "L_at_Cmax"):
        v = t[col].values; pad = np.r_[v[-3:], v, v[:3]]
        t[col + "_smooth"] = [np.median(pad[i:i + 7]) for i in range(360)]
    return t


def figure_of_merit(lab, rm):
    """eta_C = C*/C*_max(h), eta_L = L*/L*(C*_max, h): saturation and lightness relative to the optimal colour of
    maximum chroma at the same hue (definition of Spectrum_ColorProps.colour_performance, R. Schwarz)."""
    out = lab.copy()
    r = rm.set_index("hue_deg")
    hh = np.round(out.hue_deg.values).astype(int) % 360
    out["C_max_at_hue"] = r.loc[hh, "C_max_smooth"].values
    out["L_at_Cmax_at_hue"] = r.loc[hh, "L_at_Cmax_smooth"].values
    out["eta_C"] = out.C / out.C_max_at_hue
    out["eta_L"] = out.L / out.L_at_Cmax_at_hue
    return out


# ================================================================================================= Fig. 1
def fig1(R, args, out):
    cv = Canvas(4.30)
    img = Path(args.images)
    top = 4.20
    a_ax, ha = cv.image(0.10, top - 3.56 * 1248 / 1821, 3.56, img / "Fig1a_photo.jpg")
    cv.letter(0.02, 4.27, "a")
    b_ax, hb = cv.image(3.80, top - 1.36 * 2470 / 926, 1.36, img / "Fig1b_micrographs.jpg")
    cv.letter(3.72, 4.27, "b")
    c_ax, hc = cv.image(5.30, top - 1.62 * 2482 / 1109, 1.62, img / "Fig1c_kspace.jpg")
    cv.letter(5.22, 4.27, "c")
    ax = cv.ax(0.55, 0.42, 3.02, 1.10)
    cv.letter(0.02, 1.68, "d")
    names = [("Blue", "darkgreen"), ("Green", "turquoise"), ("Yellow", "yellow"), ("Orange", "orange")]
    for c, f in names:
        d = pd.read_csv(R / "data" / "measured" / "microspectrophotometry_100x" / f"{f}_100x_average_std.csv")
        d = d[(d.wavelength_nm >= 400) & (d.wavelength_nm <= 800)]
        x = d.wavelength_nm.values; m = smooth(d.mean_reflectance.values / 100, 9); s = smooth(d.std_reflectance.values / 100, 9)
        ax.fill_between(x, m - s, m + s, color=CC[c], alpha=0.22, lw=0)
        ax.plot(x, m, color=CC[c], lw=1.2, label=c)
    e = pd.read_csv(args.elytra)
    e = e[(e.wavelength_nm >= 400) & (e.wavelength_nm <= 800)]
    x = e.wavelength_nm.values; m = smooth(e.mean_reflectance.values / 100, 9); s = smooth(e.std_reflectance.values / 100, 9)
    ax.fill_between(x, m - s, m + s, color="#4D4D4D", alpha=0.18, lw=0)
    ax.plot(x, m, color="#1A1A1A", lw=1.0, label="Elytron (black)")
    ax.set_xlim(400, 800); ax.set_ylim(0, 1.4)
    ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Reflectance\n(rel. to white standard)")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0.0, 1.04), columnspacing=0.9)
    # Shows: Fig. 1: beetle photograph, epi-illumination micrographs, k-space images and MSP reflectance (mean +- SD, N=10) of Blue, Green, Yellow, Orange scales and the black elytron.
    # Methods:
    # 1. a-c: raster crops of V. Bauernfeind's 600-ppi Fig1.png (data/images/README.md), unchanged.
    # 2. d: 100x MSP (NA 0.9), 10 scales per colour (10 spots on the elytron), relative to a white diffuse standard; mean and SD per wavelength (Lightmicroscope/plot_svariabilis_spectra.py --export-csv).
    # 3. d: 9-point (~7 nm) running mean of mean and SD; band = mean +- 1 SD.
    cv.save(out, "Fig1")
    prov("Fig1", "a-c", "data/images/Fig1a_photo.jpg, Fig1b_micrographs.jpg, Fig1c_kspace.jpg", "crops of FilesFromViola/600ppi/Fig1.png")
    prov("Fig1", "d", "data/measured/microspectrophotometry_100x/{darkgreen,turquoise,yellow,orange,elytra}_100x_average_std.csv", "mean +- SD, N = 10")


# ================================================================================================= Fig. 2
def fig2(R, args, out, D):
    cv = Canvas(6.35)
    img = Path(args.images)
    # a: SEM of the four scale types (pairs) + fractured yellow scale
    cv.image(0.10, 4.62, 4.80, img / "Fig2a_SEM_scales.jpg", h=4.80 * 1154 / 3407)
    cv.image(5.02, 4.62, 1.92, img / "Fig2a_fractured.jpg", h=4.80 * 1154 / 3407)
    cv.letter(0.02, 6.33, "a")
    # b: renders of the four tomograms
    cv.letter(0.02, 4.50, "b")
    rdir = img / "renders"
    man = {}
    for mf in ("render_manifest.json", "mesh_manifest.json"):
        if (rdir / mf).exists():
            man = json.loads((rdir / mf).read_text(encoding="utf-8")).get("samples", {}); break
    for i, (c, name) in enumerate(zip(COLS, ["DarkGreen", "Turquoise", "Yellow", "DB"])):
        x0 = 0.15 + i * 1.72
        p = rdir / f"{name}_tomogram_render.png"
        if p.exists():
            im = Image.open(p).convert("RGBA"); W0 = im.size[0]
            x_a, y_a, x_b, y_b = im.getchannel("A").point(lambda v: 255 if v > 60 else 0).getbbox()
            pad = int(0.02 * W0); box = (max(x_a - pad, 0), max(y_a - pad, 0), min(x_b + pad, W0), min(y_b + pad, im.size[1]))
            crop = im.crop(box); cw, ch = crop.size
            hbox, wbox = 1.50, 1.62                      # inches available per render
            sc = min(wbox / cw, hbox / ch)               # inches per pixel, same pixel scale in x and y
            wd, hd = cw * sc, ch * sc
            tmp = Path(out) / "previews" / f"_crop_{name}.png"; tmp.parent.mkdir(parents=True, exist_ok=True); crop.save(tmp)
            ra, _ = cv.image(x0 + (wbox - wd) / 2, 2.83 + (hbox - hd), wd, tmp, h=hd)   # top-aligned
            ext = man.get(name, {}).get("mesh_extent_um")
            if ext:   # orthographic camera of width 1.55 * mesh extent (render_skeletons_blender.add_camera), square render
                L = 1.0 / (1.55 * ext / W0)              # pixels of the original render per micrometre
                f = L / cw                               # bar length as a fraction of the displayed crop width
                ra.plot([0.02, 0.02 + f], [-0.04, -0.04], color=DARK, lw=1.6, solid_capstyle="butt", clip_on=False,
                        transform=ra.transAxes)
                ra.text(0.05 + f, -0.04, r"1 $\mu$m", ha="left", va="center", fontsize=7, clip_on=False, transform=ra.transAxes)
            prov("Fig2", f"b {c}", f"{p.name}", f"cropped to the object; scale bar from mesh_extent_um = {ext}")
        else:
            a = cv.ax(x0, 2.75, 1.62, 1.62); a.set_axis_off()
            a.text(0.5, 0.5, f"render missing:\n{p.name}", ha="center", va="center", color="red", fontsize=7, transform=a.transAxes)
        cv.fig.text((x0 + 0.81) / cv.w, 4.52 / cv.h, c, color=CC[c], fontweight="bold", fontsize=7.5, ha="center", va="top")
    # c: 2D USAXS + azimuthal averages
    cv.letter(0.02, 2.55, "c")
    cv.image(0.10, 0.40, 0.55, img / "Fig2c_USAXS_2D.jpg", h=2.12)
    ax = cv.ax(1.12, 0.40, 1.55, 2.08)
    off = dict(Blue=1.0, Green=1 / 4, Yellow=1 / 16, Orange=1 / 64)
    for c, f in zip(COLS, ["00394", "00404", "00406", "00400"]):
        a = np.loadtxt(M.one(str(Path(args.saxs_dir) / f"Beetle_eiger2_{f}_*_c.dat")), skiprows=1)
        q, I = a[:, 0], a[:, 1]
        w = (q >= 0.015) & (q <= 0.04); qs = q[w][np.argmax(I[w])]; Is = I[w].max()
        x = q / qs; m = (x >= 0.5) & (x <= 4.0)
        ax.plot(x[m], smooth(I[m] / Is, 3) * off[c], color=CC[c], lw=1.0)
        ax.text(3.9, 1.0 * 3.3 ** -COLS.index(c), c, color=CC[c], fontsize=7, ha="right", va="center", fontweight="bold")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.5, 4.0); ax.set_ylim(3e-6, 3)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.axvline(1.0, color=GREY, lw=0.5, ls=(0, (2, 2))); ax.axvline(1.6, color=GREY, lw=0.5, ls=(0, (2, 2)))
    ax.text(1.65, 6e-6, r"1.6$q^*$", fontsize=7, ha="left", va="bottom", color=GREY)
    ax.set_xticks([0.5, 1, 2, 4]); ax.set_xticklabels(["0.5", "1", "2", "4"])
    ax.set_xlabel(r"$q/q^*$"); ax.set_ylabel(r"$I(q)/I(q^*)$ (offset $\times4^{-n}$)")
    # d: USAXS vs tomogram spectral density (calibration)
    cv.letter(2.90, 2.55, "d")
    for i, c in enumerate(COLS):
        x0 = 3.35 + (i % 2) * 1.82; y0 = 1.36 - (i // 2) * 0.96
        a = cv.ax(x0, y0, 1.66, 0.80)
        dd = D[c]; k100 = dd["kt"] * M.SCALE_FDTD
        win = lambda k, y: y / np.nanmax(y[(k >= 0.012) & (k <= 0.045)])
        a.plot(dd["s"].x, dd["s"].y, color=DARK, lw=1.2)
        a.plot(k100, win(k100, dd["ct"]), color=CC[c], lw=1.0, ls=(0, (1, 1.3)))
        a.plot(k100 / M.SCALE_SAXS, win(k100 / M.SCALE_SAXS, dd["ct"]), color=CC[c], lw=1.2, ls=(0, (5, 2)))
        a.set_xlim(0.012, 0.045); a.set_ylim(0, 1.1); a.set_yticks([0, 0.5, 1])
        a.text(0.97, 0.95, c, color=CC[c], fontweight="bold", transform=a.transAxes, va="top", ha="right")
        if i % 2: a.set_yticklabels([])
        else: a.set_ylabel("Peak-norm.")
        if i < 2: a.set_xticklabels([])
        else: a.set_xlabel(r"$q$, $k$ (nm$^{-1}$)")
    h = [Line2D([], [], color=DARK, lw=1.2), Line2D([], [], color=GREY, lw=1.0, ls=(0, (1, 1.3))), Line2D([], [], color=GREY, lw=1.2, ls=(0, (5, 2)))]
    cv.fig.legend(h, ["USAXS $I(q)$", r"tomogram $\tilde\chi_V(k)$", r"tomogram, lengths $\times$1.18"],
                  loc="lower left", bbox_to_anchor=(3.15 / cv.w, 2.22 / cv.h), ncol=3, columnspacing=0.9, handlelength=1.8)
    # Shows: Fig. 2: SEM of the four scale types and a fractured yellow scale; renders of the four tomograms; 2D USAXS and azimuthal averages vs q/q*; USAXS vs tomogram spectral density before and after x1.18.
    # Methods:
    # 1. a, c (2D): raster crops of V. Bauernfeind's FigScaleDimensions.png and FigSAXS.png (data/images/README.md).
    # 2. b: segmented tomograms (data/structures/tomography, 12.6 nm voxels) meshed by prepare_tomogram_render_meshes.py (largest solid component, Gaussian sigma 0.8 voxel, level 0.5) and rendered with legacy/render_skeletons_blender.py.
    # 3. c (1D): ID02 azimuthal averages (data/saxs/*.dat), divided by the maximum in 0.015-0.04 nm^-1, 3-point running mean, offset by factors of 4.
    # 4. d: USAXS curves (saxs-measured-q_q_normalized_plotted_data.csv) and tomogram chi_V(k) (results/cache/spectral_densities.npz) at the reconstructed scale and with lengths x1.18.
    cv.save(out, "Fig2")
    prov("Fig2", "a", "data/images/Fig2a_SEM_scales.jpg, Fig2a_fractured.jpg", "crops of FilesFromViola/600ppi/FigScaleDimensions.png")
    prov("Fig2", "b", "data/images/renders/*_tomogram_render.png", "prepare_tomogram_render_meshes.py + legacy/render_skeletons_blender.py")
    prov("Fig2", "c", "data/images/Fig2c_USAXS_2D.jpg; data/saxs/Beetle_eiger2_*_c.dat", "")
    prov("Fig2", "d", "data/saxs/saxs-measured-q_q_normalized_plotted_data.csv; results/cache/spectral_densities.npz", "")


# ================================================================================================= Fig. 3
def fig3(out, D, lam):
    cv = Canvas(2.62)
    rows = []
    for i, c in enumerate(COLS):
        ax = cv.ax(0.48 + i * 1.65, 0.88, 1.50, 1.50)
        d = D[c]
        Ss = lambda q, s=d["s"]: np.interp(q, s.x.values, s.y.values)
        St = lambda q, kt=d["kt"], ct=d["ct"]: np.interp(q, kt, ct)
        Rs = M.single_scattering(Ss, d["ne"], lam); Rt = M.single_scattering(St, d["ne"], lam)
        mx = d["me"]; mx = mx[(mx.wavelength_nm >= 380) & (mx.wavelength_nm <= 900)]
        my = mx.mean_reflectance.rolling(15, center=True, min_periods=1).mean().values; mx = mx.wavelength_nm.values
        fx, fy = d["fd"].wavelength_nm.values, d["fd"].r_na_unpolarized.values
        ax.plot(mx, M.nrm(mx, my), color=DARK, lw=1.3)
        ax.plot(fx, M.nrm(fx, fy), color="#9A9A9A", lw=1.3)
        ax.plot(lam, M.nrm(lam, Rs), color=CC[c], lw=1.3, ls=(0, (5, 2)))
        ax.plot(lam, M.nrm(lam, Rt), color=CC[c], lw=1.2, ls=(0, (1, 1.2)))
        ax.set_xlim(380, 900); ax.set_ylim(0, 1.08); ax.set_xticks([400, 600, 800])
        col_title(ax, c); ax.set_xlabel("Wavelength (nm)")
        if i: ax.set_yticklabels([])
        else: ax.set_ylabel("Peak-normalised reflectance")
        cv.letter(0.30 + i * 1.65, 2.60, "abcd"[i])
        rows.append(dict(colour=c, lam_SAXS_single=M.peak(lam, Rs), lam_tomo_single=M.peak(lam, Rt)))
    h = [Line2D([], [], color=DARK, lw=1.3), Line2D([], [], color="#9A9A9A", lw=1.3),
         Line2D([], [], color=GREY, lw=1.3, ls=(0, (5, 2))), Line2D([], [], color=GREY, lw=1.2, ls=(0, (1, 1.2)))]
    cv.fig.legend(h, ["Measured (MSP, NA 0.9)", r"FDTD of tomogram, measured $\tilde n(\lambda)$, NA 0.9",
                      r"Single scattering from USAXS $I(q)$", r"Single scattering from tomogram $\tilde\chi_V(k)$"],
                  loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), columnspacing=2.0)
    # Shows: Fig. 3: peak-normalised reflectance vs wavelength, Blue/Green/Yellow/Orange: measured, FDTD of tomogram and single-scattering predictions from USAXS and from the tomogram spectral density.
    # Methods:
    # 1. Measured: 100x MSP mean, 15-point running mean; FDTD: 126 %-scaled tomogram, measured complex index, NA 0.9.
    # 2. Single scattering (first Born): k0^4 * structure function at q = 2 n_eff k0 cos(alpha/2), averaged over NA 0.9 (refracted), weight sin(alpha_ext)(1+cos^2 alpha)/2; n_eff from Bruggeman (tomogram phi_1, measured n).
    # 3. Structure function: USAXS I(q) or tomogram chi_V(k); every curve divided by its maximum in 400-880 nm (make_new_figures.single_scattering).
    cv.save(out, "Fig3")
    prov("Fig3", "a-d", "data/measured; data/fdtd/FDTD_Reciprocal_NA; data/saxs; results/cache/spectral_densities.npz; data/materials", "model: make_new_figures.single_scattering")
    return pd.DataFrame(rows)


# ================================================================================================= Fig. 4
def fig4(R, out, D, tabs, fom):
    cv = Canvas(4.55)
    lab = tabs["lab"]
    # a: n and kappa
    a1 = cv.ax(0.50, 2.92, 1.25, 1.35); a2 = cv.ax(2.30, 2.92, 1.25, 1.35)
    cv.letter(0.02, 4.53, "a")
    for c in COLS:
        ri = D[c]["ri"]; m = (ri.iloc[:, 0] >= 380) & (ri.iloc[:, 0] <= 900)
        a1.plot(ri.iloc[:, 0][m], ri.iloc[:, 1][m], color=CC[c], lw=1.1, label=c)
        a2.plot(ri.iloc[:, 0][m], ri.iloc[:, 2][m] * 1e3, color=CC[c], lw=1.1)
    ch = pd.read_csv(R / "data" / "materials" / "ri_chitin.txt", sep=None, engine="python", header=None, comment="#")
    cw = pd.to_numeric(ch.iloc[:, 0], errors="coerce"); cn = pd.to_numeric(ch.iloc[:, 1], errors="coerce")
    cw = cw * (1000 if cw.max() < 5 else 1); mm = (cw >= 380) & (cw <= 900)
    a1.plot(cw[mm], cn[mm], color=DARK, lw=0.9, ls=(0, (4, 2)), label="Chitin")
    a1.set_xlabel("Wavelength (nm)"); a1.set_ylabel(r"$n$"); a1.legend(loc="upper right", handlelength=1.2)
    a2.set_xlabel("Wavelength (nm)"); a2.set_ylabel(r"$\kappa$ ($\times10^{-3}$)")
    for a in (a1, a2): a.set_xticks([400, 600, 800])
    # b: FDTD of tomograms with measured index vs lossless chitin
    cv.letter(3.85, 4.53, "b")
    for i, c in enumerate(COLS):
        x0 = 4.25 + (i % 2) * 1.40; y0 = 3.55 - (i // 2) * 0.88
        a = cv.ax(x0, y0, 1.28, 0.68)
        f, h_ = D[c]["fd"], D[c]["ch"]
        a.plot(h_.wavelength_nm, h_.r_na_unpolarized, color=DARK, lw=0.9, ls=(0, (3, 1.5)))
        a.plot(f.wavelength_nm, f.r_na_unpolarized, color=CC[c], lw=1.2)
        a.set_xlim(380, 900); a.set_ylim(0, 0.5); a.set_yticks([0, 0.25, 0.5]); a.set_xticks([400, 600, 800])
        a.text(0.97, 0.93, c, color=CC[c], fontweight="bold", transform=a.transAxes, ha="right", va="top")
        if i % 2: a.set_yticklabels([])
        else: a.set_ylabel(r"$R_{\mathrm{NA}\,0.9}$")
        if i < 2: a.set_xticklabels([])
        else: a.set_xlabel("Wavelength (nm)")
    cv.fig.legend([Line2D([], [], color=GREY, lw=1.2), Line2D([], [], color=DARK, lw=0.9, ls=(0, (3, 1.5)))],
                  [r"measured $\tilde n(\lambda)$", "lossless chitin"], loc="lower left", bbox_to_anchor=(4.35 / cv.w, 4.22 / cv.h), ncol=2)
    # c: CIELAB of beetle and tomograms
    cv.letter(0.02, 2.40, "c")
    ax = cv.ax(0.55, 0.42, 2.05, 1.95)
    AXL = dict(a=(-38, 16), b=(-20, 44))
    M.lab_background(ax, AXL)
    for t in list(ax.texts): t.set_fontsize(7)
    get = lambda fam, col: lab[(lab.family == fam) & (lab.colour == col)].iloc[0]
    for col in COLS:
        r0, r1, r3 = get("Tomography, chitin n,k", col), get("Tomography", col), get("Measured (100×)", col)
        ax.annotate("", xy=(r1.a, r1.b), xytext=(r0.a, r0.b), zorder=3,
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=DARK, mutation_scale=6, shrinkA=2.5, shrinkB=3.5))
        ax.plot([r1.a, r3.a], [r1.b, r3.b], color="#4D4D4D", lw=0.6, ls=(0, (3, 2)), zorder=3)
        M.mark(ax, r0.a, r0.b, "o", "none", 18, lw=0.8); M.mark(ax, r1.a, r1.b, "o", r1.sRGB_hex, 26, lw=0.8)
        M.mark(ax, r3.a, r3.b, "*", r3.sRGB_hex, 80, lw=0.6)
        ax.text(r3.a + 2.2, r3.b, col, fontsize=7, va="center", zorder=6, path_effects=M.HALO)
    ax.set_xlabel(r"$a^*$"); ax.set_ylabel(r"$b^*$")
    hA = [Line2D([], [], ls="", marker="*", ms=8, mfc="#BBBBBB", mec=DARK, label="Measured"),
          Line2D([], [], ls="", marker="o", ms=5, mfc="#BBBBBB", mec=DARK, label=r"FDTD, measured $\tilde n$"),
          Line2D([], [], ls="", marker="o", ms=4.5, mfc="none", mec=DARK, label="FDTD, lossless")]
    ax.legend(handles=hA, loc="upper left", bbox_to_anchor=(1.10, 0.92), handletextpad=0.3)
    # d: figure of merit
    cv.letter(3.85, 2.40, "d")
    fams = [("Measured (100×)", "*", 7.5, "Measured"), ("Tomography", "o", 4.5, r"FDTD, measured $\tilde n$"), ("Tomography, chitin n,k", "o", 4.5, "FDTD, lossless")]
    for j, (key, lbl) in enumerate([("eta_C", r"$\eta_C = C^*/C^*_{\max}(h)$"), ("eta_L", r"$\eta_L = L^*/L^*(C^*_{\max},h)$")]):
        a = cv.ax(4.30 + j * 1.38, 0.42, 1.18, 1.62)
        for i, c in enumerate(COLS):
            for k, (fam, mk, ms, _) in enumerate(fams):
                v = fom[(fom.family == fam) & (fom.colour == c)][key].iloc[0]
                a.plot(i + (k - 1) * 0.22, v, ls="", marker=mk, ms=ms, mfc=CC[c] if k < 2 else "none", mec=DARK if k < 2 else CC[c], mew=0.7 if k < 2 else 1.0)
        a.set_xticks(range(4)); a.set_xticklabels(["B", "G", "Y", "O"]); a.set_xlim(-0.5, 3.5)
        a.set_title(lbl, fontsize=7)
        if key == "eta_C": a.set_ylim(0, 0.35)
        else: a.set_ylim(0.5, 1.45); a.axhline(1, color=GREY, lw=0.5, ls=(0, (2, 2)))
    cv.fig.legend([Line2D([], [], ls="", marker="*", ms=7.5, mfc="#BBBBBB", mec=DARK), Line2D([], [], ls="", marker="o", ms=4.5, mfc="#BBBBBB", mec=DARK),
                   Line2D([], [], ls="", marker="o", ms=4.5, mfc="none", mec=GREY, mew=1.0)],
                  ["Measured", r"FDTD, measured $\tilde n$", "FDTD, lossless"], loc="lower left", bbox_to_anchor=(4.20 / cv.w, 0.0), ncol=3, columnspacing=0.8)
    # Shows: Fig. 4: n and kappa of the four scale materials and chitin; FDTD reflectance with measured vs lossless index; CIELAB of measured and simulated colours; saturation (eta_C) and lightness (eta_L) relative to the optimal colour of the same hue.
    # Methods:
    # 1. a: data/materials/RI_<code>.txt (RI_Calcs.py: attenuation in index-matching oil, Lorentzian extrapolation, Kramers-Kronig on chitin) and ri_chitin.txt.
    # 2. b: FDTD pipeline (i), 126 % tomograms, NA 0.9; c: CIELAB (D65, CIE 1931 2 deg) from results/reference_20261213/CIELAB_all_families.csv; arrows: lossless -> measured index.
    # 3. d: eta_C = C*/C*max(h) and eta_L = L*/L*(C*max) at the colour's hue h, Rosch-MacAdam optimal-colour solid (D65, 2 deg) computed here; measured spectra are relative to a white standard.
    cv.save(out, "Fig4")
    prov("Fig4", "a", "data/materials/RI_{DG,T,Y,DB}.txt; data/materials/ri_chitin.txt", "files used by FDTD")
    prov("Fig4", "b", "data/fdtd/FDTD_Reciprocal_NA/SVariabilis_gscale_126/{TabulatedSolid,Chitin_AirVoid}*", "")
    prov("Fig4", "c-d", "results/reference_20261213/CIELAB_all_families.csv; tables/rosch_macadam_max_chroma_D65_2deg.csv", "")


# ================================================================================================= Fig. 5
def fig5(out, D, sd, tabs):
    cv = Canvas(5.95)
    lab, hem = tabs["lab"], tabs["hem"]
    # a: spectral densities
    cv.letter(0.02, 5.93, "a")
    sty = {"Tomography": dict(color=DARK, lw=1.4, ls="-"), "Skeleton": dict(color="#9A9A9A", lw=0.9, ls="-"),
           "Inverse MRJ": dict(lw=1.1, ls=(0, (5, 2))), "Inverse UD-SHU": dict(lw=1.1, ls=(0, (1, 1.2))),
           "UD-SHU minimal surface": dict(lw=1.1, ls=(0, (6, 1.5, 1, 1.5)))}
    for i, c in enumerate(COLS):
        ax = cv.ax(0.48 + i * 1.65, 4.55, 1.50, 1.12)
        for fam, s in sty.items():
            k, chi = sd[f"{fam}|{c}|k"], sd[f"{fam}|{c}|chi"]
            kw = dict(s); kw.setdefault("color", CC[c])
            win = (k >= 10) & (k <= 60)      # peak window: excludes the low-k upturn of the finite tomograms
            ax.plot(k, chi / chi[win].max(), **kw)
        ax.set_xlim(5, 60); ax.set_ylim(0, 1.08); col_title(ax, c)
        ax.set_xlabel(r"$k$ (rad $\mu$m$^{-1}$)")
        if i: ax.set_yticklabels([])
        else: ax.set_ylabel(r"$\tilde\chi_V(k)$ / peak")
    h = [Line2D([], [], **{**s, "color": s.get("color", GREY)}) for s in sty.values()]
    cv.fig.legend(h, ["Tomogram", "Skeleton", "Inverse MRJ", r"Inverse UD-SHU ($\chi$=0.002)", "UD-SHU minimal surface"],
                  loc="lower center", bbox_to_anchor=(0.5, 3.90 / cv.h), ncol=5, columnspacing=1.0)
    # b: reflectance spectra of models vs tomogram (hemispherical)
    cv.letter(0.02, 3.80, "b")
    pk = []
    for i, c in enumerate(COLS):
        ax = cv.ax(0.48 + i * 1.65, 2.62, 1.50, 0.98)
        d = D[c]
        x0, y0 = d["fd"].wavelength_nm.values, d["fd"].r_hemisphere_unpolarized.values
        ax.plot(x0, M.nrm(x0, y0), color=DARK, lw=1.4)
        for key, fam in (("mrj", "Inverse MRJ"), ("shu", "Inverse UD-SHU"), ("ms", "UD-SHU minimal surface")):
            t = d[key]; kw = dict(sty[fam]); kw["color"] = CC[c]
            ax.plot(t.wavelength_nm.values, M.nrm(t.wavelength_nm.values, t.R_unpolarized.values), **kw)
        ax.set_xlim(380, 900); ax.set_ylim(0, 1.08); ax.set_xticks([400, 600, 800]); col_title(ax, c)
        ax.set_xlabel("Wavelength (nm)")
        if i: ax.set_yticklabels([])
        else: ax.set_ylabel("Peak-norm. $R$")
    # c: morphology descriptors
    cv.letter(0.02, 1.92, "c")
    fams = ["Tomography", "Skeleton", "Inverse MRJ", "Inverse UD-SHU", "UD-SHU minimal surface"]
    mink, conn, net = tabs["mink"], tabs["conn"], tabs["net"]
    panels = [("Mean curvature", r"$M_V\ell^{*2}$", mink, "M_V_ell2", None),
              ("Euler characteristic", r"$X_V\ell^{*3}$", conn, "chi_V_ell3_clean", None),
              ("Junction coordination", r"$\langle Z\rangle\pm$SD", net, "Z_junction_mean", "Z_junction_sd")]
    for j, (title, ylab, t, key, err) in enumerate(panels):
        ax = cv.ax(0.48 + j * 1.55, 0.55, 1.12, 1.25)
        for i, c in enumerate(COLS):
            for f_i, fam in enumerate(fams):
                r = t[(t.family == fam) & (t.colour == c)]
                if r.empty: continue
                x = f_i + (i - 1.5) * 0.16
                if err:
                    ax.errorbar(x, r[key].iloc[0], yerr=r[err].iloc[0], fmt="o", ms=3.0, color=CC[c], mec=DARK, mew=0.4, elinewidth=0.8, capsize=0)
                else:
                    ax.plot(x, r[key].iloc[0], "o", ms=3.2, color=CC[c], mec=DARK, mew=0.4)
        ax.set_xticks(range(len(fams))); ax.set_xticklabels([FAM_SHORT[f] for f in fams], rotation=40, ha="right", rotation_mode="anchor")
        ax.set_title(title, fontsize=7); ax.set_ylabel(ylab)
        ax.set_xlim(-0.5, len(fams) - 0.5)
        if key == "M_V_ell2":
            ax.axhline(0, color=GREY, lw=0.5)
            ax.text(2.5, 4.45, "channel-type", fontsize=7, ha="center", va="top", color=GREY)
            ax.text(1.0, -0.45, "sphere-type", fontsize=7, ha="center", va="top", color=GREY)
            ax.set_ylim(-2.2, 4.6)
    # d: CIELAB of models
    cv.letter(4.88, 1.92, "d")
    ax = cv.ax(5.22, 0.42, 1.42, 1.42)
    AXL = dict(a=(-38, 16), b=(-20, 44)); M.lab_background(ax, AXL)
    for t in list(ax.texts): t.remove()
    get = lambda fam, col: lab[(lab.family == fam) & (lab.colour == col)].iloc[0]
    for col in COLS:
        h_ = hem[hem.colour == col].iloc[0]
        for fam, m_, s_ in (("Inverse MRJ", "s", 14), ("Inverse UD-SHU", "^", 16), ("UD-SHU minimal surface", "v", 16)):
            r = get(fam, col)
            ax.plot([h_.a_hem, r.a], [h_.b_hem, r.b], color="#4D4D4D", lw=0.5, zorder=3)
            M.mark(ax, r.a, r.b, m_, r.sRGB_hex, s_, lw=0.6)
        M.mark(ax, h_.a_hem, h_.b_hem, "o", M.hexof(h_.L_hem, h_.a_hem, h_.b_hem), 26, lw=1.0)
    ax.set_xlabel(r"$a^*$"); ax.set_ylabel(r"$b^*$"); ax.set_xticks([-30, -15, 0, 15]); ax.set_yticks([-15, 0, 15, 30])
    cv.fig.legend([Line2D([], [], ls="", marker="o", ms=4.5, mfc="#BBBBBB", mec=DARK, mew=1.0), Line2D([], [], ls="", marker="s", ms=3.5, mfc="#BBBBBB", mec=DARK),
                   Line2D([], [], ls="", marker="^", ms=4, mfc="#BBBBBB", mec=DARK), Line2D([], [], ls="", marker="v", ms=4, mfc="#BBBBBB", mec=DARK)],
                  ["Tomogram", "Inv. MRJ", "Inv. UD-SHU", "Min. surface"], loc="lower left", bbox_to_anchor=(5.05 / cv.w, 1.90 / cv.h), ncol=2, columnspacing=0.6)
    # Shows: Fig. 5: spectral densities (a), reflectance spectra (b), curvature, Euler characteristic and junction coordination (mean +- SD) (c) and colours (d) of tomograms and k*-matched model families.
    # Methods:
    # 1. a: chi_V(k) from results/cache/spectral_densities.npz (scripts/10_structure_analysis.py), each divided by its maximum for 10 <= k <= 60 rad/um.
    # 2. b: tomogram hemispherical reflectance (pipeline i) and model total reflectance (pipeline ii), divided by their maxima in 400-880 nm.
    # 3. c: results/reference_20261213 minkowski (M_V l*^2), connectivity audit (X_V l*^3 after removing islands), skeleton network statistics (<Z> +- SD of junction degree).
    # 4. d: CIELAB (D65, 2 deg) of the spectra in b.
    cv.save(out, "Fig5")
    prov("Fig5", "a", "results/cache/spectral_densities.npz", "scripts/10_structure_analysis.py")
    prov("Fig5", "c", "results/reference_20261213/{minkowski_functionals,connectivity_audit,skeleton_network_statistics}_all_families.csv", "")
    prov("Fig5", "b, d", "data/fdtd (tomogram pipeline i, models pipeline ii); results/reference_20261213/{CIELAB_all_families,tomography_NA_vs_hemispherical_colour}.csv", "")


# ================================================================================================= SI Fig. S1
def figS1(args, out):
    cv = Canvas(2.35)
    cv.image(0.08, 0.30, 0.95, Path(args.images) / "Fig2a_schematic.jpg", h=1.80)
    cv.letter(0.02, 2.33, "a")
    x = pd.ExcelFile(args.scale_xlsx).parse("Scale geometry", header=None)
    data = x.iloc[2:]; data = data[pd.to_numeric(data[0], errors="coerce").notna()]
    cols = {"Blue": (1, 2, 3), "Green": (4, 5, 6), "Yellow": (7, 8, 9), "Orange": (10, 11, 12)}
    rows = []
    rng = np.random.default_rng(1)
    for j, (name, unit) in enumerate([("length", r"Length ($\mu$m)"), ("width", r"Width ($\mu$m)"), ("thickness", r"Thickness ($\mu$m)")]):
        ax = cv.ax(1.55 + j * 1.85, 0.38, 1.45, 1.75)
        for i, c in enumerate(COLS):
            v = pd.to_numeric(data[cols[c][j]], errors="coerce").dropna().values
            ax.plot(i + rng.uniform(-0.17, 0.17, len(v)), v, "o", ms=2.6, color=CC[c], alpha=0.65, mec="none")
            ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=DARK, lw=1.4)
            rows.append(dict(colour=c, quantity=name, n=len(v), mean_um=v.mean(), sd_um=v.std(ddof=1), median_um=np.median(v)))
        ax.set_xticks(range(4)); ax.set_xticklabels(["B", "G", "Y", "O"]); ax.set_ylabel(unit); ax.set_xlim(-0.6, 3.6)
        cv.letter(1.10 + j * 1.85, 2.33, "bcd"[j])
    # Shows: SI Fig. S1: definition of scale length, width, thickness, and their values for the four scale types (points = scales, bar = median).
    # Methods:
    # 1. a: crop of V. Bauernfeind's FigScaleDimensions.png; b-d: SEM measurements (data/scale_geometry/Svariabilis_scale_geometry_analysis.xlsx), N = 23-29 lengths, 12-23 widths, 12-23 thicknesses per type.
    cv.save(out, "FigS01_scale_geometry", sub="si")
    prov("FigS1", "a-d", "data/images/Fig2a_schematic.jpg; data/scale_geometry/Svariabilis_scale_geometry_analysis.xlsx", "")
    return pd.DataFrame(rows)


# ================================================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", default="results/paper")
    ap.add_argument("--images", default=None, help="default <repo>/data/images")
    ap.add_argument("--saxs-dir", default=None, help="default <repo>/data/saxs")
    ap.add_argument("--saxs-csv", default=None, help="default <repo>/data/saxs/saxs-measured-q_q_normalized_plotted_data.csv")
    ap.add_argument("--elytra", default=None, help="default <repo>/data/measured/microspectrophotometry_100x/elytra_100x_average_std.csv")
    ap.add_argument("--scale-xlsx", default=None, help="default <repo>/data/scale_geometry/Svariabilis_scale_geometry_analysis.xlsx")
    ap.add_argument("--only", default="1,2,3,4,5,S1")
    A = ap.parse_args()
    R = Path(A.repo).resolve(); out = Path(A.out)
    A.images = A.images or str(R / "data" / "images")
    A.saxs_dir = A.saxs_dir or str(R / "data" / "saxs")
    A.saxs_csv = A.saxs_csv or str(R / "data" / "saxs" / "saxs-measured-q_q_normalized_plotted_data.csv")
    A.elytra = A.elytra or str(R / "data" / "measured" / "microspectrophotometry_100x" / "elytra_100x_average_std.csv")
    A.scale_xlsx = A.scale_xlsx or str(R / "data" / "scale_geometry" / "Svariabilis_scale_geometry_analysis.xlsx")
    (out / "tables").mkdir(parents=True, exist_ok=True); (out / "si").mkdir(parents=True, exist_ok=True)
    only = A.only.split(",")
    D, sd, tabs, lam = load(R, A.saxs_csv)
    rm = rosch_macadam_table(); rm.to_csv(out / "tables" / "rosch_macadam_max_chroma_D65_2deg.csv", index=False)
    fom = figure_of_merit(tabs["lab"], rm)
    fom[["family", "colour", "L", "a", "b", "C", "hue_deg", "C_max_at_hue", "L_at_Cmax_at_hue", "eta_C", "eta_L"]].round(4).to_csv(
        out / "tables" / "figure_of_merit_all_families.csv", index=False)
    write_fom_table(fom, out / "si" / "table_S_figure_of_merit.tex")
    if "1" in only: fig1(R, A, out)
    if "2" in only: fig2(R, A, out, D)
    if "3" in only: fig3(out, D, lam)
    if "4" in only: fig4(R, out, D, tabs, fom)
    if "5" in only: fig5(out, D, sd, tabs)
    if "S1" in only: figS1(A, out).round(3).to_csv(out / "tables" / "scale_geometry_summary.csv", index=False)
    pv = pd.DataFrame(PROV); pf = out / "figures" / "PROVENANCE_figures.csv"
    if pf.exists() and len(only) < 6:          # partial run: keep the rows of figures not made now
        old = pd.read_csv(pf); pv = pd.concat([old[~old.figure.isin(pv.figure.unique())], pv], ignore_index=True)
    pv.sort_values("figure", kind="stable").to_csv(pf, index=False)
    for c in CHECK:
        print(f"{c['figure']}: text overlaps {c['text_overlaps'] or 'none'}; below 7 pt {c['below_7pt'] or 'none'}")
    print("figures written to", out / "figures")


def write_fom_table(fom, path):
    order = ["Measured (100×)", "Tomography", "Tomography, chitin n,k", "Skeleton", "Inverse MRJ", "Inverse UD-SHU", "UD-SHU minimal surface"]
    label = {"Measured (100×)": "Measured (MSP)", "Tomography": r"Tomogram, measured $\tilde n$", "Tomography, chitin n,k": "Tomogram, lossless chitin",
             "Skeleton": "Skeleton", "Inverse MRJ": "Inverse MRJ", "Inverse UD-SHU": "Inverse UD-SHU", "UD-SHU minimal surface": "UD-SHU minimal surface"}
    L = [r"% AUTO-GENERATED by scripts/paper/make_paper_figures.py (write_fom_table); source tables/figure_of_merit_all_families.csv",
         r"\begin{table}[h]\centering\small",
         r"\caption{Colour figures of merit: saturation $\eta_C=C^*/C^*_{\max}(h)$ and lightness $\eta_L=L^*/L^*(C^*_{\max},h)$ relative to the optimal colour of maximum chroma at the same CIELAB hue $h$ (R\"osch--MacAdam solid, D65, CIE 1931 2$^\circ$). FDTD: pipeline (i), NA 0.9, for tomograms and skeletons; total reflectance of one period for the models. Measured spectra are relative to a white standard, so their $\eta_L$ is relative as well.}\label{tab:S:fom}",
         r"\begin{tabular}{@{}lcccccccc@{}}\toprule",
         r" & \multicolumn{4}{c}{$\eta_C$} & \multicolumn{4}{c}{$\eta_L$}\\\cmidrule(lr){2-5}\cmidrule(l){6-9}",
         r" & Blue & Green & Yellow & Orange & Blue & Green & Yellow & Orange\\\midrule"]
    for fam in order:
        r = fom[fom.family == fam].set_index("colour")
        L.append(label[fam] + " & " + " & ".join(f"{r.loc[c, 'eta_C']:.2f}" for c in COLS) + " & " + " & ".join(f"{r.loc[c, 'eta_L']:.2f}" for c in COLS) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
