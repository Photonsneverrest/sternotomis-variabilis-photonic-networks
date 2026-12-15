# How every figure and table of the report is produced

Report: `report/Princeton_Report_Sal.tex` (compiled: `report/Princeton_Report_Sal.pdf`). Levels as in the README:

- **1**: recomputed from `data/` by `scripts/` (path-independent, verified against `results/reference_20261213/`).
- **2**: drawn by the original script in `legacy/` from archived FDTD outputs (`data/fdtd/`) or other inputs.
  The legacy scripts contain the original Windows paths; replace the root as described in `legacy/README.md`.
- **2\***: needs a third-party program (Blender) or inputs that are not in this repository (see `docs/DATA.md`).

## Figures

| Label in report | File | Level | Produced by |
|---|---|---|---|
| `fig:beetle` | `SternotomisVariabilis.jpg` | – | photograph (Colin Hutton) |
| `fig:att` | `attenuation_oil_air_model_comparison_and_RI.png` | 2\* | `legacy/Plot_attenuation_simulation_experiment_and_RI.py` (needs the transmission measurements and attenuation simulations, not included) |
| `fig:conv` | `UDSHU_period_convergence.png` | 1 | `scripts/30_colour_analysis.py` → `scripts/50_figures.py` |
| `fig:saxs` | `saxs-measured-q_q_normalized.png` | 2\* | `legacy/SternotominisVaribailis/SpectraPlots/plot_structural_colour_comparisons.py` (SAXS curves not included; peak positions in `data/plot_metadata/`) |
| `fig:sd` | `Spectral_density_all_families.png` | 1 | `scripts/10_structure_analysis.py` → `scripts/50_figures.py` |
| `fig:mink` | `Minkowski_functionals_all_families.png` | 1 | `scripts/10_structure_analysis.py` → `scripts/50_figures.py` |
| `fig:net` | `Skeleton_network_statistics.png` | 1 | `scripts/10_structure_analysis.py` → `scripts/50_figures.py` |
| `fig:skelrender` | `all_networks_overview.png` | 2\* | `legacy/prepare_skeleton_render_meshes.py`, then Blender 5.2 with `legacy/render_skeletons_blender.py` (`--engine cycles --samples 256 --resolution 1800 --transparent`) |
| `fig:skelR` | `skeleton-tomography_lambda_normalized.png` | 2 | `legacy/SternotominisVaribailis/SpectraPlots/plot_structural_colour_comparisons.py` |
| `fig:mrj` | `overview_2x4_q_normalized.png` | 2 | same script (spectral densities: level 1 equivalents in `results/cache/`) |
| `fig:percR`, `fig:percM` | `reflectance_radius_sweep_report.png`, `percolation_metrics_report.png` | 2 | `legacy/Structural_Analysis_Results/SHU4000_Radius_Percolation_Study/06_ADVISOR_REPORT/make_SHU4000_advisor_figures_v3.py` |
| `fig:shu` | `tomography-mrj-shu_lambda_normalized.png` | 2 | `legacy/SternotominisVaribailis/SpectraPlots/plot_structural_colour_comparisons.py` |
| `fig:chi` | `DB_chi_reflectance_summary.png` | 2 | `legacy/_plot_DB_chi_summary.py` |
| `fig:phi` | `UD_SHU_DB_phi_sweep_dashboard.png` | 2 | `legacy/_analyze_ud_shu_phi_sweep.py` |
| `fig:ens` | `DG_ensemble_dashboard.png` | 2 | `legacy/_average_ud_shu_ensemble.py` |
| `fig:compl` | `UD_SHU_direct_vs_complement_reflectance_2x2.png` | 2 | `legacy/_plot_ud_shu_direct_vs_complement.py` |
| `fig:msscale` | `spectral_density_scaling_audit.png` | 2 | `legacy/MinimalSurfaceResults/.../04_SCALING_AUDIT/reproduce_scaling_audit.py` |
| `fig:ms`, `fig:absMS` | `tomography-shu-minimal_independent_lambda_{normalized,absolute}.png` | 2 | `legacy/SternotominisVaribailis/SpectraPlots/plot_structural_colour_comparisons_portable_v4.py` (command in `legacy/MinimalSurfaceResults/.../README.md`) |
| `fig:lab` | `CIELAB_ab_all_families.png` | 1 | `scripts/30_colour_analysis.py` → `scripts/50_figures.py` |
| `fig:chitin` | `Tomography_sampleRI_vs_chitin.png` | 1 | `scripts/50_figures.py` |
| `fig:absR` | `tomography-mrj-shu_lambda_absolute.png` | 2 | `legacy/SternotominisVaribailis/SpectraPlots/plot_structural_colour_comparisons.py` |
| `fig:halves` | `comparison_half_volume_principal_axis_peak_lengths.png` | 2\* | `legacy/SternotominisVaribailis/analyze_spectral_density_principal_axes.py` on the half-volume TIFFs (not included; its result tables are in `data/spectral_density_half_volumes/Voxel126A/`) |
| `fig:mrjmeas` | `MRJ_vs_measured_100x_normalized.png` | 2 | `legacy/plot_mrj_comparisons.py` |

## Tables and numbers in the text

| Report item | Source table (in `results/tables/`, reference copy in `results/reference_20261213/`) | Script |
|---|---|---|
| Table 2 (samples), sample sizes | `sample_sizes_all_families.csv`, `spectral_density_peaks_all_families.csv` | `10` |
| Table 3 (n, κ) | `data/materials/RI_*.txt` | – |
| Table of scale factors (Study A) | `scale_factor_SAXS_vs_tomography.csv` | `30` (after `10`) |
| Per-axis lengths (backup) | `data/spectral_density_half_volumes/Voxel126A/*.csv` | legacy |
| k\* and FWHM, Minkowski, connectivity, networks (Study B) | `spectral_density_peaks_*`, `minkowski_functionals_*`, `connectivity_audit_*`, `skeleton_network_statistics_*` | `10` |
| Avizo cross-check | `avizo_skeleton_crosscheck.csv` | `40` |
| UD-SHU point pattern (S(k), Delaunay) | `SHU4000_chi0002_*.csv` | `20` |
| Convergence table (six periods) | `UDSHU_DB_chi005_period_convergence.csv` | `30` |
| ΔE00 table, colour statements (Study G), skeleton table (Study C) | `CIELAB_all_families.csv` | `30` |
| NA vs hemisphere | `tomography_NA_vs_hemispherical_colour.csv` | `30` |
| ΔE00 MRJ vs UD-SHU, absorption loss, minimal-surface plateaus | `colour_extra_checks.csv` | `30` |
| Percolation table (Study E1) | `data/fdtd/Structural_Analysis_Results/SHU4000_Radius_Percolation_Study/...` spectra | legacy `analyze_shu4000_fdtd_campaign.py` |
| Minimal-surface peak table (Study F) | legacy `Compare-P6FourFamilies-v1.py` (smoothed σ = 5 nm) | legacy |

## Compiling the report

```bash
cd report
latexmk -pdf Princeton_Report_Sal.tex      # pdfLaTeX + Biber; figures are read from report/figures/
```
