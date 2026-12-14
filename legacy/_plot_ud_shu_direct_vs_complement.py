#!/usr/bin/env python3
"""PowerPoint-ready comparison of direct and exact-complement UD-SHU models.

Produces a transparent 16:9 PNG and PDF with reflectance, absorptance, and
CIELAB a*b* panels. Labels Orange/Blue/Green/Yellow denote target-matching
models, not measured beetle spectra.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
BASE = ROOT / "UD_SHU_exact_complement_four_beetles_chi035_yp6"
OUT = BASE / "comparative_summary"

CASES = {
    "Orange": {
        "direct": BASE / "DB_direct_spheres" / "FDTD_results",
        "inverse": BASE / "FDTD_results" / "DB_chi035_spherephi0.3866401920_complement_yp6_yp6_d20_t20",
        "source": "DB target parameters",
    },
    "Blue": {
        "direct": BASE / "DarkGreen_direct_spheres" / "FDTD_results",
        "inverse": BASE / "FDTD_results" / "DarkGreen_chi035_spherephi0.410843_complement_yp6_yp6_d20_t20",
        "source": "Dark Green target parameters",
    },
    "Green": {
        "direct": BASE / "Turquoise_direct_spheres" / "FDTD_results",
        "inverse": BASE / "FDTD_results" / "Turquoise_chi035_spherephi0.368470_complement_yp6_yp6_d20_t20",
        "source": "Turquoise target parameters",
    },
    "Yellow": {
        "direct": BASE / "Yellow_direct_spheres" / "FDTD_results",
        "inverse": BASE / "FDTD_results" / "Yellow_chi035_spherephi0.269608_complement_yp6_yp6_d20_t20",
        "source": "Yellow target parameters",
    },
}
COLORS = {"Orange": "#D97819", "Blue": "#2F68B1", "Green": "#2C9A63", "Yellow": "#D9B600"}


def spectrum_columns(df):
    return {q: next(c for c in (f"{q}_unpolarized", q) if c in df.columns) for q in "RTA"}


def load_spectrum(folder):
    df = pd.read_csv(folder / "spectra.csv")
    columns = spectrum_columns(df)
    order = np.argsort(df["wavelength_nm"].to_numpy(float))
    return {
        "w": df["wavelength_nm"].to_numpy(float)[order],
        **{q: df[columns[q]].to_numpy(float)[order] for q in "RTA"},
    }


def load_colour(folder):
    data = json.loads((folder / "colour_R_unpolarized.json").read_text(encoding="utf-8"))["colour_properties"]
    lab, rgb = data["CIELAB"], data["sRGB"]
    return {
        "L": float(lab["L"]), "a": float(lab["a"]), "b": float(lab["b"]),
        "C": float(lab.get("C", np.hypot(lab["a"], lab["b"]))),
        "rgb": np.clip([float(rgb["r"]), float(rgb["g"]), float(rgb["b"])], 0, 1),
        "hex": data.get("Hex", {}).get("hex", ""),
    }


def mean_visible(w, y):
    mask = (w >= 400) & (w <= 700)
    return float(np.trapz(y[mask], w[mask]) / (w[mask][-1] - w[mask][0]))


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, transparent=True, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", transparent=True, bbox_inches="tight")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, rows = {}, []
    for display, paths in CASES.items():
        data[display] = {}
        for phase in ("direct", "inverse"):
            processed = paths[phase] / "processed" if (paths[phase] / "processed").exists() else paths[phase]
            data[display][phase] = load_spectrum(processed)
            item = data[display][phase]
            rows.append({
                "display_name": display,
                "matched_target": paths["source"],
                "phase": "Direct solid spheres" if phase == "direct" else "Exact phase complement",
                "R_mean_400_700": mean_visible(item["w"], item["R"]),
                "R_max": float(np.nanmax(item["R"])),
                "R_max_wavelength_nm": float(item["w"][int(np.nanargmax(item["R"]))]),
            })

    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True, sharey=True, constrained_layout=True)
    for ax, name in zip(axes.flat, CASES):
        direct = data[name]["direct"]
        inverse = data[name]["inverse"]
        ax.plot(direct["w"], direct["R"], color=COLORS[name], lw=2.8, ls="-", label="Direct solid spheres")
        ax.plot(inverse["w"], inverse["R"], color=COLORS[name], lw=2.8, ls="--", label="Exact phase complement")
        lo = max(float(np.nanmin(direct["w"])), float(np.nanmin(inverse["w"])))
        hi = min(float(np.nanmax(direct["w"])), float(np.nanmax(inverse["w"])))
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"{name} target parameters")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Reflectance")
        ax.grid(alpha=0.22)
        ax.legend(fontsize=9, loc="best")

    fig.suptitle(
        r"UD-SHU, fixed $\chi=0.35$, six periods: direct solid spheres vs exact phase complement",
        fontsize=16,
    )
    save(fig, "UD_SHU_direct_vs_complement_reflectance_2x2")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / "UD_SHU_direct_vs_complement_reflectance_summary.csv", index=False)
    print(f"Wrote 2x2 reflectance comparison and summary to: {OUT}")


if __name__ == "__main__":
    main()
