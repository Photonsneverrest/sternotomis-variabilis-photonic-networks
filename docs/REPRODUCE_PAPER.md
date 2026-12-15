# How every figure and table of the paper is produced

Manuscript (Overleaf; the `.tex` comments `% TRACE ...` above each figure give the same information).
Levels as in the README:

- **1**: recomputed from `data/` by `scripts/` (path-independent; `scripts/paper/make_all_paper_figures.py` and `scripts/run_all.py` verify against the reference tables).
- **2**: drawn by the original script in `legacy/` from inputs in `data/`. Legacy scripts contain the original Windows paths (see `legacy/README.md`).
- **2\***: needs a third-party program (Blender, Avizo) or raw inputs that are not in this repository (`docs/DATA.md`).

One command for all level-1 items:

```bash
python scripts/paper/make_all_paper_figures.py      # writes results/paper/{figures/main,tables,si}
```

## Main text

| Item | File in the Overleaf project | Level | Produced by | Inputs |
|---|---|---|---|---|
| Fig. 1a–c (beetle, scales, k-space) | `figures/main/Fig1_optics_INTERIM.jpg` | 2\* | photographs and micrographs (V. Bauernfeind) | raw micrographs, not included |
| Fig. 1d (MSP spectra) | same | 2 | `legacy/viola_bauernfeind/Read_and_pot_MSP_reflectance_Svariabilis.py` | `data/measured/microspectrophotometry_100x/` |
| Fig. 2a (SEM, scale geometry) | `figures/main/Fig2a_SEM_scale_geometry_INTERIM.jpg` | 2 | `legacy/viola_bauernfeind/ScaleGeometry_Statistics_Boxplot.py` | `data/scale_geometry/Svariabilis_scale_geometry_analysis.xlsx`; SEM images not included |
| Fig. 2b (network renders) | `figures/main/Fig2b_skeleton_renders.png` | 2\* | `legacy/prepare_skeleton_render_meshes.py`, then Blender 5.2: `legacy/render_skeletons_blender.py --engine cycles --samples 256 --resolution 1800 --transparent` | `data/skeletons_avizo/` |
| Fig. 2c (USAXS) | `figures/main/Fig2c_USAXS_INTERIM.jpg` | 2 (1D) / 2\* (2D) | `legacy/viola_bauernfeind/Analyze_SAXS_data_Svariabilis.py` | `data/saxs/*.dat`; 2D patterns need the raw ID02 h5 files |
| Fig. 2d (USAXS vs tomogram) | `figures/main/Fig2d_SAXS_vs_tomogram_calibration.png` | 1 | `scripts/paper/make_new_figures.py` | `data/saxs/saxs-measured-q_q_normalized_plotted_data.csv`, `results/cache/spectral_densities.npz` (from `scripts/10`) |
| Table 1 | in `sections/02_results.tex` | 1 | `scripts/10`–`30` (structure, colour) and `scripts/paper/make_new_figures.py` (peaks) | `results/reference_20261213/`, `results/reference_paper_v1/` |
| Fig. 3 (single scattering) | `figures/main/Fig3_single_scattering.png` | 1 | `scripts/paper/make_new_figures.py` | `data/saxs`, `data/measured`, `data/fdtd/FDTD_Reciprocal_NA`, `data/materials` |
| Fig. 4a (n, κ) | `figures/main/Fig4a_refractive_index.png` | 1 (plot) / 2\* (retrieval) | `scripts/paper/make_new_figures.py`; retrieval `legacy/Plot_attenuation_simulation_experiment_and_RI.py` | `data/materials/RI_*.txt`; transmission spectra not included |
| Fig. 4b (absorbing vs lossless) | `figures/main/Fig4b_tomogram_absorbing_vs_lossless.png` | 1 | `scripts/50_figures.py` | `data/fdtd/FDTD_Reciprocal_NA` |
| Fig. 4c (CIELAB, beetle) | `figures/main/Fig4c_CIELAB_beetle.png` | 1 | `scripts/paper/make_new_figures.py` | `results/reference_20261213/CIELAB_all_families.csv` |
| Fig. 5a, 5b (spectral densities, Minkowski, networks) | `figures/main/Fig5a_*.png`, `Fig5b1_*.png`, `Fig5b2_*.png` | 1 | `scripts/10_structure_analysis.py` → `scripts/50_figures.py` | `data/structures/` |
| Fig. 5c, 5d (models vs tomogram) | `figures/main/Fig5c_*.png`, `Fig5d_*.png` | 1 | `scripts/paper/make_new_figures.py` | `data/fdtd/`, `results/reference_20261213/` |

## Supporting Information

Numbers as compiled after the v2.1 edits; the LaTeX labels in parentheses do not change when items are renumbered.
File names in the Overleaf folder `figures/si/` keep the older numbering of the individual panels.

| Item (label) | Files | Level | Produced by |
|---|---|---|---|
| Fig. S1 (`fig:S:geometry`) | `FigS01_scale_geometry.png` | 2 | `legacy/viola_bauernfeind/ScaleGeometry_Statistics_Boxplot.py` |
| Fig. S2 (`fig:S:nk`) | `FigS02_attenuation_and_refractive_index.png` | 2\* | `legacy/Plot_attenuation_simulation_experiment_and_RI.py` (transmission spectra not included) |
| Fig. S3 (`fig:S:halves`) | `FigS03_half_volume_axis_lengths.png` | 2 | `legacy/SternotominisVaribailis/analyze_spectral_density_principal_axes.py` (half-volume TIFFs not included; results in `data/spectral_density_half_volumes/`) |
| Fig. S4 (`fig:S:skel`) | `FigS04_skeleton_vs_tomogram.png` | 2 | `legacy/SternotominisVaribailis/SpectraPlots/plot_structural_colour_comparisons.py` |
| Fig. S5 (`fig:S:conv`) | `FigS05_period_convergence.png` | 1 | `scripts/30_colour_analysis.py` → `scripts/50_figures.py` |
| Fig. S6 (`fig:S:kmap`) | `FigS06_reflectance_vs_spectral_density_k.png` | 2 | `legacy/SternotominisVaribailis/SpectraPlots/plot_structural_colour_comparisons.py` |
| Fig. S7 (`fig:S:abs`) | `FigS07_*.png`, `FigS08_*.png` | 2 | same script; `plot_structural_colour_comparisons_portable_v4.py` for the minimal surfaces |
| Fig. S8 (`fig:S:msscale`) | `FigS09_minimal_surface_scaling_audit.png` | 2 | `legacy/MinimalSurfaceResults/.../04_SCALING_AUDIT/reproduce_scaling_audit.py` |
| Fig. S9 (`fig:S:chi`) | `FigS10_UDSHU_chi_sweep.png`, `FigS11_UDSHU_phi_sweep.png` | 2 | `legacy/_plot_DB_chi_summary.py`, `legacy/_analyze_ud_shu_phi_sweep.py` |
| Fig. S10 (`fig:S:ens`) | `FigS12_UDSHU_realisations.png`, `FigS13_UDSHU_direct_vs_complement.png` | 2 | `legacy/_average_ud_shu_ensemble.py`, `legacy/_plot_ud_shu_direct_vs_complement.py` |
| Fig. S11 (`fig:S:contact`) | `FigS14a_*.png`, `FigS14b_*.png` | 2 | `legacy/Structural_Analysis_Results/SHU4000_Radius_Percolation_Study/06_ADVISOR_REPORT/make_SHU4000_advisor_figures_v3.py` |
| Fig. S12 (`fig:S:meas`) | `FigS15_MRJ_vs_measured.png`, `FigS16_USAXS_vs_measured_k_normal_incidence.png` | 2 | `legacy/plot_mrj_comparisons.py`, `legacy/SternotominisVaribailis/SpectraPlots/plot_structural_colour_comparisons.py` |
| Table S1 (`tab:S:samples`) | in `si/si_body.tex` | 1 | `scripts/10_structure_analysis.py` |
| Table S2 (`tab:S:seg`) | `si/table_S_segmentation.tex` | 1 | `scripts/paper/segmentation_sensitivity.py` |
| Table S3 (`tab:S:fdtd`) | in `si/si_body.tex` | – | `docs/FDTD_SETUP.md`, each run's `metadata.json` in `data/fdtd/` |
| Table S4 (`tab:S:hem`) | `si/table_S3_NA_vs_hemisphere.tex` | 1 | `scripts/paper/make_si_tables.py` |
| Table S5 (`tab:S:models`) | in `si/si_body.tex` | 1 | `data/structures/manifest.json` |
| Table S6 (`tab:S:cielab`) | `si/table_S4_cielab.tex` | 1 | `scripts/paper/make_si_tables.py` |
