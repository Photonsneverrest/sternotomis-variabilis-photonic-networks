#!/usr/bin/env python3
"""Plot unpolarized reflectance for the chi=0.05 DB thickness sweep."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\UD_SHU_thickness_sweep_DB_chi005")
OUT = ROOT / "thickness_comparison"

# Thickness parameter yp in simulation units.
CASES = {
    "yp = 1": ROOT / r"DB_chi005_disp_yp1_d20_t20_full_absorber_yp1_d20_t20\processed\spectra.csv",
    "yp = 2": ROOT / r"DB_chi005_disp_yp2_d20_t20_full_absorber_yp2_d20_t20\processed\spectra.csv",
    "yp = 3": ROOT / r"DB_chi005_disp_yp3_d20_t20_full_absorber_yp3_d20_t20\processed\spectra.csv",
    "yp = 4": ROOT / r"DB_chi005_disp_yp4_d20_t20_full_absorber_yp4_d20_t20\processed\spectra.csv",
    "yp = 6": ROOT / r"DB_chi005_disp_yp6_d20_t20_full_absorber_yp6_d20_t20\processed\spectra.csv",
    "yp = 8": ROOT / r"DB_chi005_disp_yp8_d20_t20_full_absorber_yp8_d20_t20\processed\spectra.csv",
}

LINEWIDTH = 3.2
LABEL_SIZE = 19
TICK_SIZE = 16
LEGEND_SIZE = 15


def normalise(name):
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def find_column(columns, candidates, forbidden=()):
    matches = []
    for column in columns:
        clean = normalise(column)
        if any(normalise(word) in clean for word in forbidden):
            continue
        for rank, candidate in enumerate(candidates):
            key = normalise(candidate)
            if clean == key:
                matches.append((100 - rank, column))
            elif key in clean:
                matches.append((50 - rank, column))
    if not matches:
        raise KeyError(
            f"Could not identify the required column. Available columns: {list(columns)}"
        )
    return max(matches)[1]


def load_reflectance(path):
    df = pd.read_csv(path)
    wavelength_column = find_column(
        df.columns, ["wavelength_nm", "wavelength", "lambda_nm", "lambda"]
    )
    reflectance_column = find_column(
        df.columns,
        ["R_unpolarized", "reflectance_unpolarized", "unpolarized_reflectance",
         "R_unpol", "reflectance", "R"],
        forbidden=["raw", "imag", "error"],
    )

    wavelength = pd.to_numeric(df[wavelength_column], errors="coerce").to_numpy(float)
    reflectance = pd.to_numeric(df[reflectance_column], errors="coerce").to_numpy(float)
    valid = np.isfinite(wavelength) & np.isfinite(reflectance)
    wavelength, reflectance = wavelength[valid], reflectance[valid]

    if wavelength.size == 0:
        raise ValueError(f"No finite spectral data found in: {path}")

    # Convert wavelength to nm if it appears to be stored in metres or micrometres.
    median_wavelength = float(np.median(np.abs(wavelength)))
    if median_wavelength < 1e-3:
        wavelength *= 1e9
    elif median_wavelength < 10:
        wavelength *= 1e3

    # Convert reflectance fractions to percent, but preserve data already in percent.
    if np.max(np.abs(reflectance)) <= 1.5:
        reflectance *= 100.0

    order = np.argsort(wavelength)
    return wavelength[order], reflectance[order]


def main():
    missing = [str(path) for path in CASES.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing input file(s):\n  " + "\n  ".join(missing))

    OUT.mkdir(parents=True, exist_ok=True)
    colours = plt.get_cmap("viridis")(np.linspace(0.05, 0.95, len(CASES)))

    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    for (label, path), colour in zip(CASES.items(), colours):
        wavelength, reflectance = load_reflectance(path)
        ax.plot(wavelength, reflectance, color=colour, linewidth=LINEWIDTH, label=label)

    ax.set_xlabel("Wavelength (nm)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Reflectance (%)", fontsize=LABEL_SIZE)
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="both", labelsize=TICK_SIZE, width=1.6, length=6)
    ax.grid(True, alpha=0.22, linewidth=0.9)
    for spine in ax.spines.values():
        spine.set_linewidth(1.6)

    ax.legend(
        fontsize=LEGEND_SIZE,
        frameon=False,
        ncol=2,
        handlelength=2.4,
        columnspacing=1.4,
    )

    for extension in ("png", "pdf"):
        fig.savefig(
            OUT / f"DB_chi005_thickness_reflectance_comparison.{extension}",
            dpi=400,
            transparent=True,
            bbox_inches="tight",
            pad_inches=0.05,
        )

    plt.close(fig)
    print(f"Saved PNG and PDF to: {OUT}")


if __name__ == "__main__":
    main()
