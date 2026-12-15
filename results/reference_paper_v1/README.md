# Reference tables behind the submitted manuscript (v1)

Every number of the paper that is not already in `results/reference_20261213/` comes from one of these files.
`scripts/paper/make_all_paper_figures.py` recomputes them into `results/paper/tables/` and compares.

| File | Written by | Used in the paper |
|---|---|---|
| `single_scattering_Born_vs_measured_FDTD.csv` | `scripts/paper/make_new_figures.py` | Table 1 (peak wavelengths), Fig. 3, Section 2.3, abstract (2 %, two- to threefold) |
| `peak_wavelengths_models_vs_tomogram_hemispherical.csv` | `scripts/paper/make_new_figures.py` | Section 2.5 (peak deviations of the model families) |
| `dE00_models_vs_tomogram_hemispherical.csv` | `scripts/paper/make_new_figures.py` | Fig. 5d, Section 2.5 (ΔE00 = 6–16) |
| `segmentation_sensitivity.csv` | `scripts/paper/segmentation_sensitivity.py` | SI Table S2 (`tab:S:seg`), Section 2.3 (i), Limitations |
| `segmentation_halves.csv` | `scripts/paper/segmentation_sensitivity.py` | SI Table S2 (`tab:S:seg`) caption |

All other numbers: `results/reference_20261213/` (structure, colour, scale factors), see `docs/REPRODUCE_PAPER.md`.
