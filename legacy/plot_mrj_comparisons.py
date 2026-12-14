#!/usr/bin/env python3
"""Create two slide-ready MRJ comparison figures.

Slide 1: MRJ reflectance versus measured 100x reflectance.
Slide 2: MRJ reflectance versus tomography FDTD reflectance.
Each slide includes calculated MRJ CIELAB a*b* markers coloured by calculated sRGB.
"""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
OUT = ROOT / "MRJ_inverse_four_beetles_comparative_summary"

CASES = {
    "Orange": {
        "mrj": ROOT / r"MRJ_inverse_DB_jammed_idx0000\FDTD_results\MRJ_inverse_jammed_idx0000_DB_yp1_d25_t20\processed",
        "measured": ROOT / r"SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\orange_100x_average_std.csv",
        "tomography": ROOT / r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\DB_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed",
    },
    "Blue": {
        "mrj": ROOT / r"MRJ_inverse_other_beetles_idx0000\DarkGreen\FDTD_results\MRJ_inverse_jammed_idx0000_DarkGreen_yp1_d25_t20\processed",
        "measured": ROOT / r"SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\darkgreen_100x_average_std.csv",
        "tomography": ROOT / r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\DG_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed",
    },
    "Green": {
        "mrj": ROOT / r"MRJ_inverse_other_beetles_idx0000\Turquoise\FDTD_results\MRJ_inverse_jammed_idx0000_Turquoise_yp1_d25_t20\processed",
        "measured": ROOT / r"SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\turquoise_100x_average_std.csv",
        "tomography": ROOT / r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\T_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed",
    },
    "Yellow": {
        "mrj": ROOT / r"MRJ_inverse_other_beetles_idx0000\Yellow\FDTD_results\MRJ_inverse_jammed_idx0000_Yellow_yp1_d25_t20\processed",
        "measured": ROOT / r"SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\yellow_100x_average_std.csv",
        "tomography": ROOT / r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\Y_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed",
    },
}
COLORS = {"Orange": "#D97819", "Blue": "#2F68B1", "Green": "#2C9A63", "Yellow": "#D9B600"}


def find_column(columns, include, exclude=()):
    for c in columns:
        low = c.lower()
        if all(token in low for token in include) and not any(token in low for token in exclude):
            return c
    return None


def numerical_csv(path):
    return pd.read_csv(path, comment="#")


def load_mrj(folder):
    df = numerical_csv(folder / "spectra.csv")
    rcol = next(c for c in ("R_unpolarized", "R") if c in df.columns)
    order = np.argsort(df["wavelength_nm"].to_numpy(float))
    return df["wavelength_nm"].to_numpy(float)[order], df[rcol].to_numpy(float)[order]


def load_tomography(folder):
    df = numerical_csv(folder / "spectra.csv")
    candidates = ["r_na_unpolarized", "R_unpolarized", "reflectance", "R"]
    rcol = next((c for c in candidates if c in df.columns), None)
    if rcol is None:
        rcol = find_column(df.columns, ("r", "unpolarized")) or find_column(df.columns, ("reflect",))
    wcol = next((c for c in ("wavelength_nm", "wavelength") if c in df.columns), None)
    if rcol is None or wcol is None:
        raise ValueError(f"Cannot identify tomography wavelength/reflectance columns in {folder / 'spectra.csv'}: {list(df.columns)}")
    order = np.argsort(df[wcol].to_numpy(float))
    return df[wcol].to_numpy(float)[order], df[rcol].to_numpy(float)[order]


def load_measured(path):
    df = numerical_csv(path)
    columns = list(df.columns)
    wcol = find_column(columns, ("wavelength",)) or find_column(columns, ("lambda",)) or columns[0]
    mean_col = (
        find_column(columns, ("mean",), ("std", "sd", "error"))
        or find_column(columns, ("average",), ("std", "sd", "error"))
        or find_column(columns, ("reflect",), ("std", "sd", "error"))
    )
    std_col = find_column(columns, ("std",)) or find_column(columns, ("sd",)) or find_column(columns, ("error",))
    numeric = [c for c in columns if c != wcol and pd.api.types.is_numeric_dtype(df[c])]
    if mean_col is None and numeric:
        mean_col = numeric[0]
    if mean_col is None:
        raise ValueError(f"Cannot identify measured mean-reflectance column in {path}: {columns}")
    w = df[wcol].to_numpy(float); y = df[mean_col].to_numpy(float)
    sd = df[std_col].to_numpy(float) if std_col else None
    # Convert percentage reflectance to fractional reflectance when required.
    finite = y[np.isfinite(y)]
    if finite.size and np.nanmedian(np.abs(finite)) > 1.5:
        y = y / 100.0
        if sd is not None: sd = sd / 100.0
    order = np.argsort(w)
    return w[order], y[order], None if sd is None else sd[order]


def load_colour(folder):
    data = json.loads((folder / "colour_R_unpolarized.json").read_text(encoding="utf-8"))["colour_properties"]
    lab, rgb = data["CIELAB"], data["sRGB"]
    return {
        "L": float(lab["L"]), "a": float(lab["a"]), "b": float(lab["b"]),
        "rgb": np.clip([float(rgb["r"]), float(rgb["g"]), float(rgb["b"])], 0, 1),
        "hex": data.get("Hex", {}).get("hex", ""),
    }


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, transparent=True, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", transparent=True, bbox_inches="tight")


def add_cielab(ax, colours):
    for name, c in colours.items():
        ax.scatter(c["a"], c["b"], s=220, color=[c["rgb"]], edgecolor="black", linewidth=1.2, zorder=3)
        ax.annotate(name, (c["a"], c["b"]), xytext=(5, 5), textcoords="offset points", fontsize=9)
    ax.axhline(0, color="0.45", lw=0.8)
    ax.axvline(0, color="0.45", lw=0.8)
    ax.set_xlabel(r"CIELAB $a^*$")
    ax.set_ylabel(r"CIELAB $b^*$")
    ax.set_title("Calculated MRJ colours")
    ax.grid(alpha=0.22)
    ax.set_aspect("equal", adjustable="box")


def normalize_to_peak(y):
    peak = float(np.nanmax(y))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Cannot normalize a spectrum with a non-positive or non-finite maximum")
    return y / peak, peak


def make_slide(kind, title, stem, normalized=False):
    mrj, reference, colours, rows = {}, {}, {}, []
    for name, paths in CASES.items():
        wm, rm = load_mrj(paths["mrj"])
        if kind == "measured":
            wr, rr, sd = load_measured(paths["measured"])
        else:
            wr, rr = load_tomography(paths["tomography"])
            sd = None

        # The inverse-MRJ FDTD support defines the only plotted x-range.
        lo, hi = float(np.nanmin(wm)), float(np.nanmax(wm))
        mm = np.isfinite(wm) & np.isfinite(rm) & (wm >= lo) & (wm <= hi)
        mr = np.isfinite(wr) & np.isfinite(rr) & (wr >= lo) & (wr <= hi)
        wm, rm = wm[mm], rm[mm]
        wr, rr = wr[mr], rr[mr]
        sd = None if sd is None else sd[mr]
        if len(wr) < 2:
            raise ValueError(f"{name}: reference spectrum has insufficient overlap with MRJ range {lo:g}-{hi:g} nm")

        mrj_peak = float(np.nanmax(rm))
        reference_peak = float(np.nanmax(rr))
        if normalized:
            rm, _ = normalize_to_peak(rm)
            rr, _ = normalize_to_peak(rr)
            if sd is not None:
                sd = sd / reference_peak

        mrj[name] = (wm, rm)
        reference[name] = (wr, rr, sd)
        colours[name] = load_colour(paths["mrj"])

    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=(1, 1, 0.9))
    axes = {
        "Orange": fig.add_subplot(gs[0, 0]),
        "Blue": fig.add_subplot(gs[0, 1]),
        "Green": fig.add_subplot(gs[1, 0]),
        "Yellow": fig.add_subplot(gs[1, 1]),
    }
    lab = fig.add_subplot(gs[:, 2])

    ylabel = "Reflectance / own maximum" if normalized else "Reflectance"
    for name, ax in axes.items():
        wm, rm = mrj[name]
        wr, rr, sd = reference[name]
        lo, hi = float(np.nanmin(wm)), float(np.nanmax(wm))
        if kind == "measured":
            if sd is not None:
                ax.fill_between(wr, rr - sd, rr + sd, color=COLORS[name], alpha=0.16, linewidth=0, label="Measured ±1 SD")
            ax.plot(wr, rr, color=COLORS[name], lw=2.6, label="Measured 100×")
            reference_label = "Measured 100×"
        else:
            ax.plot(wr, rr, color=COLORS[name], lw=2.7, label="Tomography FDTD")
            reference_label = "Tomography FDTD"
        ax.plot(wm, rm, color="black", lw=2.7, ls="--", label="Inverse MRJ FDTD")
        ax.set_title(name)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.03, 1.08 if normalized else 1.03)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.22)
        ax.legend(fontsize=8, loc="best")

        common_lo = max(lo, float(np.nanmin(wr)), 400.0)
        common_hi = min(hi, float(np.nanmax(wr)), 700.0)
        grid = np.arange(np.ceil(common_lo), np.floor(common_hi) + 1)
        mrj_i = np.interp(grid, wm, rm)
        ref_i = np.interp(grid, wr, rr)
        rows.append({
            "display_name": name,
            "comparison": reference_label,
            "normalization": "each curve divided by its own maximum within MRJ FDTD x-range" if normalized else "absolute reflectance",
            "MRJ_xmin_nm": lo,
            "MRJ_xmax_nm": hi,
            "MRJ_absolute_peak_before_normalization": mrj_peak,
            "reference_absolute_peak_before_normalization": reference_peak,
            "R_RMSE_400_700": float(np.sqrt(np.mean((mrj_i - ref_i) ** 2))),
            "MRJ_R_mean_400_700": float(np.trapz(mrj_i, grid) / (grid[-1] - grid[0])),
            "reference_R_mean_400_700": float(np.trapz(ref_i, grid) / (grid[-1] - grid[0])),
            "CIELAB_L": colours[name]["L"], "CIELAB_a": colours[name]["a"], "CIELAB_b": colours[name]["b"], "hex": colours[name]["hex"],
        })

    add_cielab(lab, colours)
    fig.suptitle(title, fontsize=16)
    fig.text(
        0.5, 0.005,
        "All reference curves are clipped to the wavelength support of the corresponding inverse-MRJ FDTD result. "
        + ("Normalized curves are divided independently by their own maximum over that clipped range." if normalized else "Absolute reflectance is shown."),
        ha="center", fontsize=9,
    )
    save(fig, stem)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / f"{stem}_metrics.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    make_slide("measured", "Inverse MRJ compared with measured 100× reflectance: absolute", "MRJ_vs_measured_100x_absolute", normalized=False)
    make_slide("measured", "Inverse MRJ compared with measured 100× reflectance: peak-normalized", "MRJ_vs_measured_100x_normalized", normalized=True)
    make_slide("tomography", "Inverse MRJ compared with tomography-based FDTD: absolute", "MRJ_vs_tomography_FDTD_absolute", normalized=False)
    make_slide("tomography", "Inverse MRJ compared with tomography-based FDTD: peak-normalized", "MRJ_vs_tomography_FDTD_normalized", normalized=True)
    print(f"Wrote four slide-ready comparisons to: {OUT}")


if __name__ == "__main__":
    main()
