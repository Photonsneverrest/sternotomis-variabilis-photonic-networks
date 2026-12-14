from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from scipy.signal import find_peaks, savgol_filter

# ============================================================
# USER SETTINGS
# ============================================================

sample_colors = {
    "DB": "#C47429",
    "DarkGreen": "#36808A",
    "Turquoise": "#9BD4B0",
    "Yellow": "#FADE8C",
}


# ------------------------------------------------------------
# Global corrections applied to ALL UpperHalf spectra
# ------------------------------------------------------------

# Example:
#   1.00 = no wavelength shift
#   1.03 = shift wavelengths by +3%
#   0.97 = shift wavelengths by -3%
GLOBAL_UPPER_WAVELENGTH_FACTOR = 1.00



# ------------------------------------------------------------
# Individual corrections for UpperHalf spectra
# ------------------------------------------------------------
#
# Final correction is:
#
# wavelength_corrected =
#     wavelength_original
#     * GLOBAL_UPPER_WAVELENGTH_FACTOR
#     * sample-specific wavelength factor
#
# reflectance_corrected =
#     reflectance_original
#     * GLOBAL_UPPER_REFLECTANCE_FACTOR
#     * sample-specific reflectance factor
#
# Therefore, setting everything to 1.0 means no correction.
# ------------------------------------------------------------

upper_wavelength_factors = {
    "DB": 1.00,
    "DarkGreen": 1.00,
    "Turquoise": 1.00,
    "Yellow": 1.00,
}

# ============================================================
# MAIN-PEAK NORMALIZATION SETTINGS
# ============================================================

NORMALIZE_BY_MAIN_PEAK = True

# Only peaks inside this wavelength range are considered.
# This prevents UV/IR features at the edges from being selected.
PEAK_SEARCH_MIN = 350
PEAK_SEARCH_MAX = 850

# Savitzky-Golay smoothing is used ONLY to identify the main peak.
# The spectrum that is ultimately plotted is NOT smoothed.
PEAK_SMOOTH_WINDOW = 11
PEAK_SMOOTH_POLYORDER = 3

# Minimum prominence required for a peak.
# np default? We define this relative to the spectral range below.
PEAK_MIN_PROMINENCE_FRACTION = 0.05


# ------------------------------------------------------------
# Plot settings
# ------------------------------------------------------------

WAVELENGTH_MIN = 300
WAVELENGTH_MAX = 900

cm_to_inch = 1 / 2.54
FIGSIZE = (33.5/2 * cm_to_inch, 13.5 * cm_to_inch)
LINEWIDTH = 3.0

LOWER_LINESTYLE = "-"
UPPER_LINESTYLE = "--"

SAVE_FIGURE = True
OUTPUT_FILENAME = "joint_upper_lower_reflectance.png"
DPI = 300


# ============================================================
# FILE PATHS
# ============================================================

files = {
    "DB": {
        "lower": Path(
            r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\DB_tabulated_DB_LowerHalf_solid-nk_fluid-n1.000_inc-my_RNA0.9_TNA0.8_dl20nm_rt2ps\processed\unpolarized_DB_tabulated_DB_LowerHalf_solid-nk_fluid-n1.csv"
        ),
        "upper": Path(
            r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\DB_tabulated_DB_UpperHalf_solid-nk_fluid-n1.000_inc-my_RNA0.9_TNA0.8_dl20nm_rt2ps\processed\unpolarized_DB_tabulated_DB_UpperHalf_solid-nk_fluid-n1.csv"
        ),
    },

    "DarkGreen": {
        "lower": Path(
            r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\DG_tabulated_DarkGreen_LowerHalf_solid-nk_fluid-n1.000_inc-my_RNA0.9_TNA0.8_dl20nm_rt2ps\processed\unpolarized_DG_tabulated_DarkGreen_LowerHalf_sol.csv"
        ),
        "upper": Path(
            r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\DG_tabulated_DarkGreen_UpperHalf_solid-nk_fluid-n1.000_inc-my_RNA0.9_TNA0.8_dl20nm_rt2ps\processed\unpolarized_DG_tabulated_DarkGreen_UpperHalf_sol.csv"
        ),
    },

    "Turquoise": {
        "lower": Path(
            r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\Turquoise_tabulated_Turquoise_LowerHalf_solid-nk_fluid-n1.000_inc-my_RNA0.9_TNA0.8_dl20nm_rt2ps\processed\unpolarized_Turquoise_tabulated_Lower.csv"
        ),
        "upper": Path(
            r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\Turquoise_tabulated_Turquoise_UpperHalf_solid-nk_fluid-n1.000_inc-my_RNA0.9_TNA0.8_dl20nm_rt2ps\processed\unpolarized_Turquoise_tabulated_Upper.csv"
        ),
    },

    "Yellow": {
        "lower": Path(
            r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\Yellow_tabulated_Yellow_LowerHalf_solid-nk_fluid-n1.000_inc-my_RNA0.9_TNA0.8_dl20nm_rt2ps\processed\unpolarized_Yellow_tabulated_Yellow_LowerHalf_s.csv"
        ),
        "upper": Path(
            r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\FDTD_Reciprocal_NA\Yellow_tabulated_Yellow_UpperHalf_solid-nk_fluid-n1.000_inc-my_RNA0.9_TNA0.8_dl20nm_rt2ps\processed\unpolarized_Yellow_tabulated_Yellow_UpperHalf_s.csv"
        ),
    },
}


# ============================================================
# FUNCTIONS
# ============================================================

def load_spectrum(path):
    """
    Load one reflectance spectrum and return wavelength and reflectance
    as NumPy arrays.
    """

    if not path.exists():
        raise FileNotFoundError(f"Could not find:\n{path}")

    df = pd.read_csv(path)

    required_columns = {"wavelength_nm", "r_na_unpolarized"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"\nMissing required columns in:\n{path}\n"
            f"Missing: {sorted(missing)}\n"
            f"Available columns: {list(df.columns)}"
        )

    wavelength = pd.to_numeric(
        df["wavelength_nm"], errors="coerce"
    ).to_numpy()

    reflectance = pd.to_numeric(
        df["r_na_unpolarized"], errors="coerce"
    ).to_numpy()

    # Remove NaN / infinite values
    valid = np.isfinite(wavelength) & np.isfinite(reflectance)

    wavelength = wavelength[valid]
    reflectance = reflectance[valid]

    # Ensure increasing wavelength
    order = np.argsort(wavelength)

    return wavelength[order], reflectance[order]

def normalize_by_main_peak(wavelength, reflectance, label="spectrum"):
    """
    Normalize a spectrum by the height of its main spectral peak.

    Procedure:
      1. Restrict peak detection to PEAK_SEARCH_MIN ... PEAK_SEARCH_MAX.
      2. Smooth the spectrum ONLY for peak identification.
      3. Find local peaks.
      4. Select the most prominent peak.
      5. Take the reflectance of the ORIGINAL, unsmoothed spectrum at
         that peak position.
      6. Divide the complete original spectrum by this value.

    Returns
    -------
    normalized_reflectance : np.ndarray
        Original reflectance divided by main-peak height.

    peak_wavelength : float
        Wavelength of detected main peak.

    peak_height : float
        Original reflectance at the detected main peak.
    """

    if not NORMALIZE_BY_MAIN_PEAK:
        return reflectance.copy(), np.nan, 1.0

    # --------------------------------------------------------
    # Restrict wavelength range used for finding the main peak
    # --------------------------------------------------------

    search_mask = (
        (wavelength >= PEAK_SEARCH_MIN)
        & (wavelength <= PEAK_SEARCH_MAX)
        & np.isfinite(reflectance)
    )

    wl_search = wavelength[search_mask]
    r_search = reflectance[search_mask]

    if len(wl_search) < 5:
        raise ValueError(
            f"{label}: Too few points inside peak-search range "
            f"{PEAK_SEARCH_MIN}-{PEAK_SEARCH_MAX} nm."
        )

    # --------------------------------------------------------
    # Smooth ONLY for detecting the peak
    # --------------------------------------------------------

    window = PEAK_SMOOTH_WINDOW

    # Savitzky-Golay window must be odd
    if window % 2 == 0:
        window += 1

    # Window cannot exceed available data
    if window > len(r_search):
        window = len(r_search)

        if window % 2 == 0:
            window -= 1

    # Need a window larger than the polynomial order
    if window > PEAK_SMOOTH_POLYORDER:

        r_smooth = savgol_filter(
            r_search,
            window_length=window,
            polyorder=PEAK_SMOOTH_POLYORDER,
        )

    else:
        r_smooth = r_search.copy()

    # --------------------------------------------------------
    # Define prominence threshold relative to spectral range
    # --------------------------------------------------------

    spectral_range = np.max(r_smooth) - np.min(r_smooth)

    min_prominence = (
        PEAK_MIN_PROMINENCE_FRACTION
        * spectral_range
    )

    # --------------------------------------------------------
    # Find local peaks
    # --------------------------------------------------------

    peaks, properties = find_peaks(
        r_smooth,
        prominence=min_prominence,
    )

    if len(peaks) == 0:
        raise RuntimeError(
            f"{label}: No valid spectral peak was found between "
            f"{PEAK_SEARCH_MIN} and {PEAK_SEARCH_MAX} nm."
        )

    # --------------------------------------------------------
    # Define MAIN peak as the most prominent peak
    # --------------------------------------------------------

    prominences = properties["prominences"]

    main_peak_number = np.argmax(prominences)
    main_peak_index = peaks[main_peak_number]

    peak_wavelength = wl_search[main_peak_index]

    # IMPORTANT:
    # normalization height comes from ORIGINAL unsmoothed data
    peak_height = r_search[main_peak_index]

    if not np.isfinite(peak_height) or peak_height <= 0:
        raise ValueError(
            f"{label}: Invalid main-peak height: {peak_height}"
        )

    # --------------------------------------------------------
    # Normalize ORIGINAL spectrum
    # --------------------------------------------------------

    normalized_reflectance = reflectance / peak_height

    print(
        f"{label:25s} | "
        f"main peak = {peak_wavelength:7.2f} nm | "
        f"R_peak = {peak_height:.6f}"
    )

    return (
        normalized_reflectance,
        peak_wavelength,
        peak_height,
    )


def correct_upper_spectrum(sample, wavelength, reflectance):
    """
    Apply global and sample-specific wavelength correction
    to an UpperHalf spectrum.
    """

    wavelength_factor = (
        GLOBAL_UPPER_WAVELENGTH_FACTOR
        * upper_wavelength_factors[sample]
    )

    corrected_wavelength = wavelength * wavelength_factor

    return corrected_wavelength, reflectance


# ============================================================
# LOAD AND PLOT
# ============================================================

fig, ax = plt.subplots(figsize=FIGSIZE)

print("\nDetected main peaks")
print("=" * 75)

for sample, paths in files.items():

    color = sample_colors[sample]

    # ========================================================
    # LOWER HALF
    # ========================================================

    wl_lower, r_lower = load_spectrum(paths["lower"])

    # Normalize LowerHalf independently by its own main peak
    r_lower, peak_wl_lower, peak_r_lower = normalize_by_main_peak(
        wl_lower,
        r_lower,
        label=f"{sample} Lower",
    )

    mask_lower = (
        (wl_lower >= WAVELENGTH_MIN)
        & (wl_lower <= WAVELENGTH_MAX)
    )

    ax.plot(
        wl_lower[mask_lower],
        r_lower[mask_lower],
        color=color,
        linestyle=LOWER_LINESTYLE,
        linewidth=LINEWIDTH,
    )


    # ========================================================
    # UPPER HALF
    # ========================================================

    wl_upper, r_upper = load_spectrum(paths["upper"])

    # Apply wavelength correction first
    wl_upper, r_upper = correct_upper_spectrum(
        sample,
        wl_upper,
        r_upper,
    )

    # Normalize UpperHalf independently by its own main peak
    r_upper, peak_wl_upper, peak_r_upper = normalize_by_main_peak(
        wl_upper,
        r_upper,
        label=f"{sample} Upper",
    )

    mask_upper = (
        (wl_upper >= WAVELENGTH_MIN)
        & (wl_upper <= WAVELENGTH_MAX)
    )

    ax.plot(
        wl_upper[mask_upper],
        r_upper[mask_upper],
        color=color,
        linestyle=UPPER_LINESTYLE,
        linewidth=LINEWIDTH,
    )

print("=" * 75)


# ============================================================
# AXIS FORMATTING
# ============================================================

ax.set_xlim(WAVELENGTH_MIN, WAVELENGTH_MAX)

ax.set_xlabel("Wavelength (nm)", fontsize=12)
ax.set_ylabel("Normalized reflectance", fontsize=12)

ax.tick_params(axis="both", labelsize=11)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)


# ============================================================
# LEGENDS
# ============================================================
#
# Use two separate legends:
#   1. color identifies the sample
#   2. linestyle identifies Lower/Upper
#
# This is considerably cleaner than an eight-entry legend.
# ============================================================

sample_handles = [
    Line2D(
        [0], [0],
        color=sample_colors[sample],
        lw=LINEWIDTH,
        linestyle="-",
        label=sample,
    )
    for sample in sample_colors
]

half_handles = [
    Line2D(
        [0], [0],
        color="black",
        linestyle=LOWER_LINESTYLE,
        lw=LINEWIDTH,
        label="Lower",
    ),
    Line2D(
        [0], [0],
        color="black",
        lw=LINEWIDTH,
        linestyle=UPPER_LINESTYLE,
        label="Upper",
    ),
]


# First legend: identifies the four samples by color
legend_samples = ax.legend(
    handles=sample_handles,
    title="Sample",
    loc="lower left",
    frameon=True,
)

# Keep the first legend when adding the second one
ax.add_artist(legend_samples)

# Second legend: identifies LowerHalf vs UpperHalf by linestyle
ax.legend(
    handles=half_handles,
    title="Spectrum",
    loc="upper right",
    frameon=True,
)

# ============================================================
# Add text box with global wavelength correction factor
# ============================================================

ax.text(
    0.5,
    0.98,
    f"Global Wavelength Correction: {GLOBAL_UPPER_WAVELENGTH_FACTOR:.3f}",
    transform=ax.transAxes,
    verticalalignment="top",
    horizontalalignment="center",
    fontsize=10,
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
)

# ============================================================
# REPORT APPLIED CORRECTIONS
# ============================================================

print("\nApplied UpperHalf corrections")
print("=" * 65)

for sample in files:

    effective_wavelength_factor = (
        GLOBAL_UPPER_WAVELENGTH_FACTOR
        * upper_wavelength_factors[sample]
    )

    print(
        f"{sample:12s} | "
        f"wavelength x {effective_wavelength_factor:.5f} | "
    )

print("=" * 65)


# ============================================================
# FINISH FIGURE
# ============================================================

fig.tight_layout()


# ============================================================
# SAVE FIGURE
# ============================================================

if SAVE_FIGURE:
    fig.savefig(
        OUTPUT_FILENAME,
        dpi=DPI,
        bbox_inches="tight",
    )

    print(
        f"\nSaved figure to:\n"
        f"{Path(OUTPUT_FILENAME).resolve()}"
    )


# ============================================================
# SHOW FIGURE
# ============================================================

plt.show()