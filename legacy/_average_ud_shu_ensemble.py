#!/usr/bin/env python3
"""Average completed Dark Green UD-SHU ensemble spectra and create summaries.

This script performs local post-processing only. It does not submit FDTD jobs.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(
    r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton"
    r"\UD_SHU_DG_ensemble_chi035_phi045"
)
RESULTS = ROOT / "FDTD_results"
OUT = ROOT / "ensemble_summary"


def spectral_columns(df: pd.DataFrame) -> dict[str, str]:
    columns = {}
    for quantity in "RTA":
        columns[quantity] = next(
            (name for name in (f"{quantity}_unpolarized", quantity) if name in df.columns),
            None,
        )
        if columns[quantity] is None:
            raise ValueError(
                f"Missing {quantity} or {quantity}_unpolarized column. "
                f"Available columns: {list(df.columns)}"
            )
    return columns


def load_colour(path: Path) -> dict[str, float | str]:
    data = json.loads(path.read_text(encoding="utf-8"))["colour_properties"]
    lab = data["CIELAB"]
    rgb = data["sRGB"]
    return {
        "L": float(lab["L"]),
        "a": float(lab["a"]),
        "b": float(lab["b"]),
        "C": float(lab.get("C", np.hypot(lab["a"], lab["b"]))),
        "hue_deg": float(
            lab.get(
                "hue_deg",
                np.degrees(np.arctan2(lab["b"], lab["a"])) % 360,
            )
        ),
        "r": float(rgb["r"]),
        "g": float(rgb["g"]),
        "blue": float(rgb["b"]),
        "hex": data.get("Hex", {}).get("hex", ""),
    }


def save_transparent(fig, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=300, transparent=True, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", transparent=True, bbox_inches="tight")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(RESULTS.glob("*/processed/spectra.csv"))
    if len(paths) < 2:
        raise RuntimeError(f"Need at least two completed spectra; found {len(paths)} in {RESULTS}")

    spectra = []
    colour_rows = []
    wavelength = None

    for spectrum_path in paths:
        df = pd.read_csv(spectrum_path)
        columns = spectral_columns(df)
        order = np.argsort(df["wavelength_nm"].to_numpy(float))
        source_wavelength = df["wavelength_nm"].to_numpy(float)[order]

        if wavelength is None:
            wavelength = source_wavelength

        record = {"name": spectrum_path.parents[1].name}
        for quantity in "RTA":
            source_values = df[columns[quantity]].to_numpy(float)[order]
            record[quantity] = np.interp(wavelength, source_wavelength, source_values)
        spectra.append(record)

        colour_path = spectrum_path.parent / "colour_R_unpolarized.json"
        if colour_path.exists():
            colour_rows.append({"realization": record["name"], **load_colour(colour_path)})

    fig, axes = plt.subplots(3, 1, figsize=(16, 9), sharex=True, constrained_layout=True)
    output_rows = []
    scalar_rows = []

    for ax, quantity, title in zip(
        axes,
        "RAT",
        ("Reflectance", "Absorptance", "Transmittance"),
    ):
        array = np.vstack([record[quantity] for record in spectra]).astype(float)
        mean = np.nanmean(array, axis=0)
        std = np.nanstd(array, axis=0, ddof=1)
        minimum = np.nanmin(array, axis=0)
        maximum = np.nanmax(array, axis=0)

        for index, (record, values) in enumerate(zip(spectra, array), start=1):
            ax.plot(
                wavelength,
                values,
                linewidth=1.45,
                alpha=0.48,
                label=f"Realization {index}" if quantity == "R" else None,
            )

        ax.fill_between(
            wavelength,
            mean - std,
            mean + std,
            color="black",
            alpha=0.14,
            linewidth=0,
            label="±1 SD" if quantity == "R" else None,
        )
        ax.plot(
            wavelength,
            mean,
            color="black",
            linewidth=3.0,
            label="Ensemble mean" if quantity == "R" else None,
        )
        ax.set_ylabel(quantity)
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(title)
        ax.grid(alpha=0.22)

        for wl, avg, sd, lo, hi in zip(wavelength, mean, std, minimum, maximum):
            output_rows.append(
                {
                    "wavelength_nm": wl,
                    "quantity": quantity,
                    "mean": avg,
                    "std": sd,
                    "minimum": lo,
                    "maximum": hi,
                    "n_realizations": len(spectra),
                }
            )

        visible = (wavelength >= 400) & (wavelength <= 700)
        scalar_rows.append(
            {
                "quantity": quantity,
                "mean_400_700": float(
                    np.trapz(mean[visible], wavelength[visible])
                    / (wavelength[visible][-1] - wavelength[visible][0])
                ),
                "mean_pointwise_std_400_700": float(np.nanmean(std[visible])),
                "maximum_of_ensemble_mean": float(np.nanmax(mean)),
                "maximum_mean_wavelength_nm": float(wavelength[int(np.nanargmax(mean))]),
            }
        )

    axes[-1].set_xlabel("Wavelength (nm)")
    axes[0].legend(ncol=4, fontsize=8, loc="upper center")
    fig.suptitle(
        r"Dark Green UD-SHU realization ensemble: $\chi=0.35$, $\phi=0.45$, six periods",
        fontsize=16,
    )
    save_transparent(fig, "DG_ensemble_dashboard")
    plt.close(fig)

    pd.DataFrame(output_rows).to_csv(OUT / "DG_ensemble_mean_std.csv", index=False)
    pd.DataFrame(scalar_rows).to_csv(OUT / "DG_ensemble_scalar_summary.csv", index=False)
    if colour_rows:
        pd.DataFrame(colour_rows).to_csv(OUT / "DG_ensemble_colour_summary.csv", index=False)

        fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
        for index, colour in enumerate(colour_rows, start=1):
            face = np.clip([colour["r"], colour["g"], colour["blue"]], 0, 1)
            ax.scatter(
                colour["a"],
                colour["b"],
                s=190,
                color=[face],
                edgecolor="black",
                linewidth=1.2,
                zorder=3,
            )
            ax.annotate(
                str(index),
                (colour["a"], colour["b"]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=9,
            )
        ax.axhline(0, color="0.45", linewidth=0.8)
        ax.axvline(0, color="0.45", linewidth=0.8)
        ax.set_xlabel(r"CIELAB $a^*$")
        ax.set_ylabel(r"CIELAB $b^*$")
        ax.set_title("Realization-to-realization calculated colours")
        ax.grid(alpha=0.22)
        ax.set_aspect("equal", adjustable="datalim")
        save_transparent(fig, "DG_ensemble_CIELAB_ab")
        plt.close(fig)

    print(f"Post-processed {len(spectra)} completed realizations.")
    print(f"Outputs written to: {OUT}")


if __name__ == "__main__":
    main()
