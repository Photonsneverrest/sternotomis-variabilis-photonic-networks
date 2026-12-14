#!/usr/bin/env python3
"""Discover, plot, average, select, and export S. variabilis spectra."""
from __future__ import annotations
import argparse, csv, re, warnings
from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import sys
import importlib
from matplotlib.patches import Rectangle

COLOR_SCRIPT_DIR = Path(
    r"C:\Users\SchwarzN\OneDrive - Université de Fribourg"
    r"\Institution\Other\Scripts_and_HowTo"
)

if str(COLOR_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(COLOR_SCRIPT_DIR))

try:
    colorprops = importlib.import_module("Spectrum_ColorProps")
except ImportError as exc:
    colorprops = None
    warnings.warn(
        "Spectrum_ColorProps.py could not be imported. "
        "The spectral plots will still be created, but calculated colours "
        f"will be unavailable. Original error: {exc}"
    )

BASE_DIR = Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope")
SAMPLES = ("darkgreen", "orange", "turquoise", "yellow", "elytra")
COLORS = {"orange":"#C47429", "darkgreen":"#36808A", "turquoise":"#9BD4B0", "yellow":"#FADE8C", "elytra":"#6F6F78"}
MAGS = ("20x", "100x")
PATTERN = re.compile(r"_(?P<mag>20x|100x)_+Reflection_(?P<n>\d+)\.txt$", re.I)
DATA_MARKER = "Begin Spectral Data"

@dataclass(frozen=True)
class Spectrum:
    sample: str; mag: str; number: int; path: Path
    x: np.ndarray; y: np.ndarray

def read_spectrum(path: Path, xmin: float | None, xmax: float | None):
    """Read only the Ocean Optics spectral-data block, never numeric metadata."""
    rows, in_data = [], False
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not in_data:
                if DATA_MARKER.lower() in line.lower():
                    in_data = True
                continue
            if not line:
                continue
            # Ocean Optics exports are tab-delimited. A whitespace fallback is safe
            # here because processing starts only after the data marker.
            parts = line.replace(";", "\t").split()
            if len(parts) < 2:
                continue
            try:
                x = float(parts[0].replace(",", "."))
                y = float(parts[1].rstrip(",").replace(",", "."))
            except ValueError:
                continue
            if np.isfinite(x) and np.isfinite(y):
                rows.append((x, y))
    if not in_data:
        raise ValueError(f"missing '{DATA_MARKER}' marker")
    if len(rows) < 2:
        raise ValueError("fewer than two valid spectral rows after the marker")
    a = np.asarray(rows, float)
    order = np.argsort(a[:, 0]); x, y = a[order, 0], a[order, 1]
    keep = np.ones(x.size, bool)
    if xmin is not None: keep &= x >= xmin
    if xmax is not None: keep &= x <= xmax
    x, y = x[keep], y[keep]
    if x.size < 2:
        raise ValueError("fewer than two points remain in the wavelength window")
    ux, inv = np.unique(x, return_inverse=True)
    if ux.size != x.size:
        y = np.bincount(inv, weights=y) / np.bincount(inv); x = ux
    return x, y

def discover(sample, folder, xmin, xmax):
    out = []
    if not folder.is_dir():
        warnings.warn(f"Folder not found: {folder}"); return out
    for path in folder.iterdir():
        m = PATTERN.search(path.name) if path.is_file() else None
        if not m: continue
        try: x, y = read_spectrum(path, xmin, xmax)
        except Exception as e:
            warnings.warn(f"Skipping {path.name}: {e}"); continue
        out.append(Spectrum(sample, m.group("mag").lower(), int(m.group("n")), path, x, y))
    return sorted(out, key=lambda s: (s.mag, s.number, s.path.name.lower()))

def parse_selection(values):
    result = {}
    for value in values:
        try: sample, mag, spec = value.lower().split(":", 2)
        except ValueError: raise SystemExit(f"Bad --select {value!r}; use SAMPLE:MAG:1,3,5-8")
        if sample not in SAMPLES or mag not in MAGS: raise SystemExit(f"Bad --select group: {sample}:{mag}")
        nums = set()
        for token in spec.split(","):
            if "-" in token:
                a,b = map(int, token.split("-",1)); nums.update(range(min(a,b), max(a,b)+1))
            else: nums.add(int(token))
        result.setdefault((sample,mag), set()).update(nums)
    return result

def selected(items, sample, mag, choices):
    group = [s for s in items if s.mag == mag]
    wanted = choices.get((sample,mag))
    if wanted is None: return group
    have = {s.number for s in group}; missing = sorted(wanted-have)
    if missing: warnings.warn(f"{sample} {mag}: selected numbers not found: {missing}")
    return [s for s in group if s.number in wanted]

def matrix_on_common_grid(group):
    if len(group) == 1: return group[0].x.copy(), group[0].y[None,:].copy()
    lo, hi = max(s.x[0] for s in group), min(s.x[-1] for s in group)
    if hi <= lo: raise ValueError("spectra have no overlapping wavelength range")
    # Use the densest measured spectrum as grid, restricted to common support.
    ref = max(group, key=lambda s: np.count_nonzero((s.x >= lo) & (s.x <= hi)))
    grid = ref.x[(ref.x >= lo) & (ref.x <= hi)]
    return grid, np.vstack([np.interp(grid, s.x, s.y) for s in group])

def stats(group):
    x, a = matrix_on_common_grid(group)
    return x, a.mean(0), a.std(0, ddof=0)


def normalized_colour_average(
    group: list[Spectrum]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Create an average spectrum for colour calculation.

    Each individual spectrum is restricted to the requested wavelength range.
    If its maximum reflectance is greater than 1, it is divided by that maximum.

    Returns
    -------
    wavelength_nm
        Shared wavelength grid.
    normalized_mean
        Mean of the individually normalized spectra.
    normalized_files
        Names of files that were normalized.
    """
    if not group:
        raise ValueError("No spectra were supplied.")

    prepared_spectra = []
    normalized_files = []

    for spectrum in group:
        wavelength = np.asarray(spectrum.x, dtype=float)
        reflectance = np.asarray(spectrum.y, dtype=float)

        valid = (
            np.isfinite(wavelength)
            & np.isfinite(reflectance)
        )

        wavelength = wavelength[valid]
        reflectance = reflectance[valid]

        if wavelength.size < 2:
            warnings.warn(
                f"Skipping colour calculation for {spectrum.path.name}: "
                f"fewer than two valid points between "
                # f"{wavelength_min:g} and {wavelength_max:g} nm."
            )
            continue

        maximum = np.max(reflectance)

        normalization_region = (
            (wavelength >= 360.0)
            & (wavelength <= 830.0)
        )

        if not np.any(normalization_region):
            warnings.warn(
                f"Skipping {spectrum.path.name}: no data available "
                "between 360 and 830 nm for normalization."
            )
            continue

        maximum = float(
            np.max(reflectance[normalization_region])
        )

        if maximum <= 0:
            warnings.warn(
                f"Skipping {spectrum.path.name}: maximum value in the "
                f"normalization range is {maximum:.6g}."
            )
            continue

        if maximum > 1.0:
            reflectance = reflectance / maximum

            normalized_files.append(
                (spectrum.path.name, maximum)
            )

            prepared_spectra.append(
                Spectrum(
                    sample=spectrum.sample,
                    mag=spectrum.mag,
                    number=spectrum.number,
                    path=spectrum.path,
                    x=wavelength,
                    y=reflectance,
                )
            )

    if not prepared_spectra:
        raise ValueError(
            "No valid spectra remained for colour calculation."
        )

    wavelength_grid, normalized_matrix = matrix_on_common_grid(
        prepared_spectra
    )

    normalized_mean = np.mean(
        normalized_matrix,
        axis=0,
    )

    return wavelength_grid, normalized_mean, normalized_files

def resample_spectrum_for_colour(
    wavelength_nm: np.ndarray,
    reflectance: np.ndarray,
    interval_nm: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Interpolate a spectrum onto a regular wavelength grid suitable for
    ASTM E308 colour conversion.

    The default output grid is 300, 301, ..., 900 nm.
    """
    wavelength_nm = np.asarray(
        wavelength_nm,
        dtype=float,
    )

    reflectance = np.asarray(
        reflectance,
        dtype=float,
    )

    valid = (
        np.isfinite(wavelength_nm)
        & np.isfinite(reflectance)
    )

    wavelength_nm = wavelength_nm[valid]
    reflectance = reflectance[valid]

    if wavelength_nm.size < 2:
        raise ValueError(
            "At least two finite spectral points are required."
        )

    order = np.argsort(wavelength_nm)

    wavelength_nm = wavelength_nm[order]
    reflectance = reflectance[order]

    unique_wavelengths, unique_indices = np.unique(wavelength_nm, return_index=True)

    wavelength_nm = unique_wavelengths
    reflectance = reflectance[unique_indices]

    grid_start = (np.ceil(wavelength_nm[0] / interval_nm) * interval_nm)

    grid_end = (np.floor(wavelength_nm[-1] / interval_nm) * interval_nm)

    if grid_end <= grid_start:
        raise ValueError(
            "The measured wavelength range is too small for "
            f"a {interval_nm:g} nm interpolation interval."
        )

    target_wavelengths = np.arange(
        grid_start,
        grid_end + 0.5 * interval_nm,
        interval_nm,
        dtype=float,
    )

    target_reflectance = np.interp(
        target_wavelengths,
        wavelength_nm,
        reflectance,
    )

    return target_wavelengths, target_reflectance

def spectrum_to_hex(
    wavelength_nm: np.ndarray,
    reflectance: np.ndarray,
) -> tuple[str, dict]:
    """
    Convert a prepared reflectance spectrum to colour properties.

    Normalization is performed before calling this function. The spectrum
    is resampled onto a regular 1 nm grid from 300 to 900 nm before colour
    conversion.
    """
    if colorprops is None:
        raise RuntimeError(
            "Spectrum_ColorProps.py was not imported."
        )

    wavelength_nm, reflectance = resample_spectrum_for_colour(
        wavelength_nm=wavelength_nm,
        reflectance=reflectance,
        interval_nm=1.0,
    )

    properties = colorprops.compute_color_properties(
        wavelength_nm,
        reflectance,
        calculate_performance=False,
    )

    calculated_hex = properties["Hex"]["hex"]

    return calculated_hex, properties


def export_csv(outdir, sample, mag, group):
    # Creat output subfolder if it does not already exist
    csv_outdir = outdir / "average_csv"
    csv_outdir.mkdir(parents=True, exist_ok=True)

    x, mean, sd = stats(group)
    dest = csv_outdir / f"{sample}_{mag}_average_std.csv"

    with dest.open("w", newline="", encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["wavelength_nm","mean_reflectance","std_reflectance"])
        w.writerows(zip(x,mean,sd))

    metadata_dest = csv_outdir / f"{sample}_{mag}_average_std_metadata.txt"
    metadata_dest.write_text("Included files:\n"
                             + "\n".join(s.path.name for s in group)
                             + "\n",
                             encoding="utf-8",
    )
    return dest

def set_reasonable_ylim(
    ax,
    values,
    include_zero=True,
    margin_fraction=0.05,
):
    """
    Set robust y-axis limits from the values visible in a subplot.

    Parameters
    ----------
    ax
        Matplotlib axis whose y-limits will be changed.
    values
        Array of values that are visible in the subplot.
    include_zero
        If True, the lower limit will be set to zero if all values are positive.
    margin_fraction
        Fraction of the data range to add as a margin above and below the data.
    """
    values = np.asarray(values, dtype=float)

    finite_values = values[np.isfinite(values)]

    if finite_values.size == 0:
        warnings.warn(
            "No finite values were provided for y-axis limit calculation."
        )
        return

    data_min = np.min(finite_values)
    data_max = np.max(finite_values)

    if include_zero and data_min > 0:
        data_min = 0.0

    data_range = data_max - data_min

    if data_range == 0:
        margin = 0.05 * abs(data_min) if data_min != 0 else 0.05
    else:
        margin = margin_fraction * data_range

    ax.set_ylim(data_min - margin, data_max + margin)

def plot_sample(sample, items, choices, outdir, do_csv):
    groups = {
        mag: selected(items, sample, mag, choices)
        for mag in MAGS
    }

    if not any(groups.values()):
        return

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 8),
        constrained_layout=True,
    )

    fig.suptitle(
        f"S. variabilis {sample}: reflection spectra"
    )

    for col, mag in enumerate(MAGS):
        group = groups[mag]

        top = axes[0, col]
        bottom = axes[1, col]

        top.set_title(
            f"{mag}: individual spectra (n={len(group)})"
        )

        bottom.set_title(
            f"{mag}: mean ± 1 SD"
        )

        if not group:
            for current_ax in (top, bottom):
                current_ax.text(
                    0.5,
                    0.5,
                    "No spectra",
                    ha="center",
                    va="center",
                    transform=current_ax.transAxes,
                )

        else:
            # Store the visible individual-spectrum values for determining
            # a sensible y-axis range.
            individual_visible_values = []

            for spectrum in group:
                visible = (
                    np.isfinite(spectrum.x)
                    & np.isfinite(spectrum.y)
                    & (spectrum.x >= 400.0)
                    & (spectrum.x <= 800.0)
                )

                wavelength_plot = spectrum.x[visible]
                reflectance_plot = spectrum.y[visible]

                if wavelength_plot.size < 2:
                    warnings.warn(
                        f"{spectrum.path.name}: fewer than two valid "
                        "points between 400 and 800 nm."
                    )
                    continue

                top.plot(
                    wavelength_plot,
                    reflectance_plot,
                    linewidth=1,
                    alpha=0.75,
                    label=f"Reflection {spectrum.number}",
                )

                individual_visible_values.extend(
                    reflectance_plot.tolist()
                )

            if individual_visible_values:
                top.legend(
                    fontsize=8,
                    ncol=2,
                )

                set_reasonable_ylim(
                    top,
                    individual_visible_values,
                    include_zero=True,
                    margin_fraction=0.05,
                )

            # Calculate the quantitative average from the full spectra.
            wavelength, mean, std = stats(group)

            # Restrict only the plotted arrays to 400-800 nm.
            visible_average = (
                np.isfinite(wavelength)
                & np.isfinite(mean)
                & np.isfinite(std)
                & (wavelength >= 400.0)
                & (wavelength <= 800.0)
            )

            wavelength_plot = wavelength[visible_average]
            mean_plot = mean[visible_average]
            std_plot = std[visible_average]

            if wavelength_plot.size < 2:
                warnings.warn(
                    f"{sample} {mag}: fewer than two valid average "
                    "points between 400 and 800 nm."
                )

            else:
                color = COLORS[sample]

                bottom.plot(
                    wavelength_plot,
                    mean_plot,
                    color=color,
                    linewidth=2.2,
                    label=f"Mean (n={len(group)})",
                )

                bottom.fill_between(
                    wavelength_plot,
                    mean_plot - std_plot,
                    mean_plot + std_plot,
                    color=color,
                    alpha=0.28,
                    linewidth=0,
                    label="±1 SD",
                )

                bottom.legend()

                # Include both edges of the SD region when determining
                # the lower and upper y-axis limits.
                average_visible_values = np.concatenate([
                    mean_plot - std_plot,
                    mean_plot + std_plot,
                ])

                set_reasonable_ylim(
                    bottom,
                    average_visible_values,
                    include_zero=True,
                    margin_fraction=0.05,
                )

            top.set_xlim(400, 800)
            bottom.set_xlim(400, 800)

            if do_csv:
                print(
                    "Exported:",
                    export_csv(
                        outdir,
                        sample,
                        mag,
                        group,
                    ),
                )

        for current_ax in (top, bottom):
            current_ax.grid(alpha=0.25)
            current_ax.set_ylabel("Reflectance [-]")
            current_ax.set_xlim(400, 800)

        top.set_xlabel("Wavelength [nm]")
        bottom.set_xlabel("Wavelength [nm]")

    destination = (
        outdir
        / f"{sample}_spectra_20x_100x.png"
    )

    fig.savefig(
        destination,
        dpi=300,
        bbox_inches="tight",
    )

    print("Saved:", destination)

    plt.close(fig)


def plot_combined_averages(
    all_spectra: dict[str, list[Spectrum]],
    choices: dict,
    output_dir: Path,
) -> Path | None:
    """
    Create a combined figure containing all sample averages and ±1 SD.

    The full spectra remain available elsewhere in the program.
    Only wavelengths from 400 to 800 nm are passed to Matplotlib so that
    detector-edge artifacts do not distort the displayed y-axis.
    """
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5.5),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    plotted_anything = False

    for ax, mag in zip(axes, MAGS):
        for sample in SAMPLES:
            group = selected(
                all_spectra.get(sample, []),
                sample,
                mag,
                choices,
            )

            if not group:
                continue

            try:
                wavelength, mean, std = stats(group)
            except ValueError as exc:
                warnings.warn(
                    f"Could not calculate {sample} {mag} average: {exc}"
                )
                continue

            # Select data only for this visualization.
            visible = (
                np.isfinite(wavelength)
                & np.isfinite(mean)
                & np.isfinite(std)
                & (wavelength >= 400.0)
                & (wavelength <= 800.0)
            )

            wavelength_plot = wavelength[visible]
            mean_plot = mean[visible]
            std_plot = std[visible]

            if wavelength_plot.size < 2:
                warnings.warn(
                    f"{sample} {mag}: fewer than two valid points "
                    "between 400 and 800 nm."
                )
                continue

            color = COLORS[sample]

            ax.plot(
                wavelength_plot,
                mean_plot,
                color=color,
                linewidth=2.2,
                label=f"{sample} (n={len(group)})",
            )

            ax.fill_between(
                wavelength_plot,
                mean_plot - std_plot,
                mean_plot + std_plot,
                color=color,
                alpha=0.22,
                linewidth=0,
            )

            plotted_anything = True

        ax.set_xlim(400, 800)
        ax.set_xlabel("Wavelength [nm]")
        ax.set_ylabel("Reflectance [-]")
        ax.set_title(f"{mag} averages")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)

    if not plotted_anything:
        plt.close(fig)

        warnings.warn(
            "No data were available for the combined plot."
        )

        return None

    output_path = (
        output_dir
        / "combined_average_spectra_20x_100x.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    print("Saved:", output_path)

    return output_path

def plot_colour_comparison(
    all_spectra: dict[str, list[Spectrum]],
    choices: dict,
    output_dir: Path,
) -> Path | None:
    """
    Compare the manually selected plotting colours with colours calculated
    from the mean reflectance spectra.

    Separate rows are shown for 20x and 100x.
    """
    if colorprops is None:
        warnings.warn(
            "Colour comparison skipped because Spectrum_ColorProps.py "
            "could not be imported."
        )
        return None

    successful_calculations = 0

    number_of_samples = len(SAMPLES)

    fig, axes = plt.subplots(
        2,
        number_of_samples,
        figsize=(3.0 * number_of_samples, 6.0),
        constrained_layout=True,
    )

    for row, mag in enumerate(MAGS):
        for col, sample in enumerate(SAMPLES):
            ax = axes[row, col]
            group = selected(
                all_spectra.get(sample, []),
                sample,
                mag,
                choices,
            )

            ax.set_xlim(0, 2)
            ax.set_ylim(0, 1)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{sample}\n{mag}")

            if not group:
                ax.text(
                    1,
                    0.5,
                    "No data",
                    ha="center",
                    va="center",
                )
                continue

            try:
                wavelength, colour_mean, normalized_files = (
                    normalized_colour_average(
                        group
                    )
                )

                calculated_hex, properties = spectrum_to_hex(
                    wavelength,
                    colour_mean,
                )

                successful_calculations += 1

                if normalized_files:
                    print(
                        f"{sample} {mag}: normalized "
                        f"{len(normalized_files)} of {len(group)} spectra "
                        "for colour calculation:"
                    )

                    for filename in normalized_files:
                        print(f"    {filename}")
                else:
                    print(
                        f"{sample} {mag}: no normalization required "
                        "for colour calculation."
                    )
            except Exception as exc:
                warnings.warn(
                    f"Colour calculation failed for {sample} {mag}: {exc}"
                )
                ax.text(
                    1,
                    0.5,
                    "Calculation\nfailed",
                    ha="center",
                    va="center",
                )
                continue

            chosen_hex = COLORS[sample]

            ax.add_patch(
                Rectangle(
                    (0, 0),
                    1,
                    1,
                    facecolor=chosen_hex,
                    edgecolor="black",
                    linewidth=0.8,
                )
            )

            ax.add_patch(
                Rectangle(
                    (1, 0),
                    1,
                    1,
                    facecolor=calculated_hex,
                    edgecolor="black",
                    linewidth=0.8,
                )
            )

            ax.text(
                0.5,
                0.08,
                f"Chosen\n{chosen_hex}",
                ha="center",
                va="bottom",
                fontsize=9,
                color="black",
                bbox={
                    "facecolor": "white",
                    "alpha": 0.75,
                    "edgecolor": "none",
                },
            )

            ax.text(
                1.5,
                0.08,
                f"Calculated\n{calculated_hex}",
                ha="center",
                va="bottom",
                fontsize=9,
                color="black",
                bbox={
                    "facecolor": "white",
                    "alpha": 0.75,
                    "edgecolor": "none",
                },
            )

            lab = properties["CIELAB"]

            print(
                f"{sample} {mag}: "
                f"chosen={chosen_hex}, "
                f"calculated={calculated_hex}, "
                f"L*={lab['L']:.2f}, "
                f"a*={lab['a']:.2f}, "
                f"b*={lab['b']:.2f}"
            )

    fig.suptitle(
        "Chosen plotting colours versus colours calculated from mean spectra"
    )

    output_path = output_dir / "chosen_vs_calculated_spectrum_colours.png"

    if successful_calculations == 0:
        plt.close(fig)

        warnings.warn(
            "No spectral colours were calculated successfully. "
            "The colour-comparison figure was not saved."
        )

        return None
    
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    print("Saved:", output_path)

    return output_path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base-dir",type=Path,default=BASE_DIR)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--wavelength-min",type=float,default=300.0,help="default 350 nm; use 0 for no lower crop")
    p.add_argument("--wavelength-max",type=float,default=800.0,help="default 800 nm; use 0 for no upper crop")
    p.add_argument("--select",action="append",default=[],metavar="SAMPLE:MAG:NUMBERS")
    p.add_argument("--export-csv",action="store_true"); p.add_argument("--show",action="store_true")
    a=p.parse_args(); xmin=None if a.wavelength_min==0 else a.wavelength_min; xmax=None if a.wavelength_max==0 else a.wavelength_max
    choices=parse_selection(a.select); out=a.output_dir or a.base_dir/"processed_spectra"; out.mkdir(parents=True,exist_ok=True)
    all_spectra = {}
    for sample in SAMPLES:
        folder = a.base_dir / f"20230706_Svariabilis_{sample}"
        items = discover(sample, folder, xmin=None, xmax=None)

        all_spectra[sample] = items

        print(
            sample,
            {m: sum(s.mag == m for s in items) for m in MAGS},
        )

        plot_sample(
            sample,
            items,
            choices,
            out,
            a.export_csv,
        )
    plot_combined_averages(
        all_spectra=all_spectra,
        choices=choices,
        output_dir=out,
    )
    plot_colour_comparison(
        all_spectra=all_spectra,
        choices=choices,
        output_dir=out,
    )
    if a.show: plt.show()
    else: plt.close("all")
if __name__ == "__main__": main()
