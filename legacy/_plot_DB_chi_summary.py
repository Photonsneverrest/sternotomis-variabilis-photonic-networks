#!/usr/bin/env python3
"""Summary plots for six-period DB UD-SHU spectra and calculated colours."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
OUT = ROOT / "UD_SHU_DB_chi_screen" / "FDTD_results_yp6_absorber" / "chi_summary"

CASES = {
    0.05: ROOT / r"UD_SHU_thickness_sweep_DB_chi005\DB_chi005_disp_yp6_d20_t20_full_absorber_yp6_d20_t20\processed",
    0.15: ROOT / r"UD_SHU_DB_chi_screen\FDTD_results_yp6_absorber\periodic_chi0.15_phiFolder0.35_idx00557_DB_yp6_d20_t20_full_absorber_yp6_d20_t20\processed",
    0.25: ROOT / r"UD_SHU_DB_chi_screen\FDTD_results_yp6_absorber\periodic_chi0.25_phiFolder0.35_idx01259_DB_yp6_d20_t20_full_absorber_yp6_d20_t20\processed",
    0.35: ROOT / r"UD_SHU_DB_chi_screen\FDTD_results_yp6_absorber\periodic_chi0.35_phiFolder0.35_idx00511_DB_yp6_d20_t20_full_absorber_yp6_d20_t20\processed",
    0.45: ROOT / r"UD_SHU_DB_chi_screen\FDTD_results_yp6_absorber\periodic_chi0.45_phiFolder0.35_idx00604_DB_yp6_d20_t20_full_absorber_yp6_d20_t20\processed",
}


def spectrum_columns(df):
    out = {}
    for q in "RTA":
        out[q] = next((c for c in (f"{q}_unpolarized", q) if c in df.columns), None)
        if out[q] is None:
            raise ValueError(f"Missing {q} column; found {list(df.columns)}")
    return out


def load_colour(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    props = data["colour_properties"]
    lab = props["CIELAB"]
    rgb = props["sRGB"]
    return {
        "L": float(lab["L"]), "a": float(lab["a"]), "b": float(lab["b"]),
        "C": float(lab.get("C", np.hypot(lab["a"], lab["b"]))),
        "hue_deg": float(lab.get("hue_deg", np.degrees(np.arctan2(lab["b"], lab["a"])) % 360)),
        "r": float(rgb["r"]), "g": float(rgb["g"]), "blue": float(rgb["b"]),
        "hex": props.get("Hex", {}).get("hex", ""),
    }


def save_both(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, transparent=True, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", transparent=True, bbox_inches="tight")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spectra, colours = {}, {}
    for chi, folder in CASES.items():
        csv_path = folder / "spectra.csv"
        json_path = folder / "colour_R_unpolarized.json"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing spectra.csv for chi={chi}: {csv_path}\nDo not use spectra.png; the numerical CSV is required.")
        if not json_path.exists():
            raise FileNotFoundError(f"Missing colour JSON for chi={chi}: {json_path}")
        df = pd.read_csv(csv_path)
        cols = spectrum_columns(df)
        order = np.argsort(df["wavelength_nm"].to_numpy(float))
        spectra[chi] = {
            "wavelength_nm": df["wavelength_nm"].to_numpy(float)[order],
            **{q: df[c].to_numpy(float)[order] for q, c in cols.items()},
        }
        colours[chi] = load_colour(json_path)

    chis = sorted(CASES)
    cmap = plt.get_cmap("viridis")
    colors = {chi: cmap(i / (len(chis) - 1)) for i, chi in enumerate(chis)}

    fig, axes = plt.subplots(3, 1, figsize=(11, 12), sharex=True, constrained_layout=True)
    titles = {"R": "Reflectance", "A": "Absorptance", "T": "Transmittance"}
    for ax, q in zip(axes, ("R", "A", "T")):
        for chi in chis:
            ax.plot(spectra[chi]["wavelength_nm"], spectra[chi][q], lw=2.8,
                    color=colors[chi], label=fr"$\chi={chi:.2f}$")
        ax.set_ylabel(q, fontsize=12)
        ax.set_title(titles[q], fontsize=13)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25)
    axes[0].legend(ncol=5, fontsize=10, loc="upper center")
    axes[-1].set_xlabel("Wavelength (nm)", fontsize=12)
    fig.suptitle("UD-SHU DB, six periods: dependence on $\chi$", fontsize=16)
    save_both(fig, "DB_chi_RAT_summary")
    plt.close(fig)

    # CIELAB a*b* plane. Marker face colours use the calculated display sRGB values.
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    for chi in chis:
        c = colours[chi]
        face = np.clip([c["r"], c["g"], c["blue"]], 0, 1)
        ax.scatter(c["a"], c["b"], s=220, color=face, edgecolor="black", linewidth=1.4, zorder=3)
        ax.annotate(fr"$\chi={chi:.2f}$\n$L^*={c['L']:.1f}$", (c["a"], c["b"]),
                    xytext=(7, 7), textcoords="offset points", fontsize=10)
    ax.axhline(0, color="0.4", lw=0.9)
    ax.axvline(0, color="0.4", lw=0.9)
    ax.set_xlabel("CIELAB $a^*$", fontsize=12)
    ax.set_ylabel("CIELAB $b^*$", fontsize=12)
    ax.set_title("Calculated unpolarized-reflectance colours", fontsize=14)
    ax.grid(alpha=0.25)
    ax.set_aspect("equal", adjustable="datalim")
    save_both(fig, "DB_chi_CIELAB_ab")
    plt.close(fig)

    # Export compact colour and spectral summaries for later assessment.
    colour_rows = []
    metric_rows = []
    for chi in chis:
        c = colours[chi]
        colour_rows.append({"chi": chi, **c})
        w = spectra[chi]["wavelength_nm"]
        row = {"chi": chi}
        for q in "RAT":
            y = spectra[chi][q]
            imax = int(np.nanargmax(y))
            vis = (w >= 400) & (w <= 700)
            row[f"{q}_maximum"] = float(y[imax])
            row[f"{q}_maximum_wavelength_nm"] = float(w[imax])
            row[f"{q}_mean_400_700"] = float(np.trapz(y[vis], w[vis]) / (w[vis][-1] - w[vis][0]))
        metric_rows.append(row)
    pd.DataFrame(colour_rows).to_csv(OUT / "DB_chi_colour_summary.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(OUT / "DB_chi_spectral_summary.csv", index=False)
    print(f"Saved summary outputs to: {OUT}")


if __name__ == "__main__":
    main()
