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

## Main text (v3, 15 Dec 2026)

All five main figures and SI Fig. S1 are composed at final size (178 mm wide) by **one script with one style sheet**:
`scripts/paper/make_paper_figures.py` + `scripts/paper/svar_paper.mplstyle`. It writes `results/paper/figures/{main,si}/*.pdf`
(vector, for Overleaf) and `*.svg` (editable text, for Illustrator), `results/paper/figures/PROVENANCE_figures.csv`
(inputs per panel) and the tables `figure_of_merit_all_families.csv`, `rosch_macadam_max_chroma_D65_2deg.csv`,
`scale_geometry_summary.csv`. Each figure's drawing code carries `# Shows:` / `# Methods:` comments.

```bash
python scripts/paper/make_paper_figures.py --repo . --out results/paper          # all; --only 2 for one figure
python scripts/paper/absorbance_melanin_fits.py --transmission-dir <P6>/SternotominisVaribailis/OpticalComputations/Transmission
```

| Item | File in the Overleaf project | Level | Produced by | Inputs |
|---|---|---|---|---|
| Fig. 1a–c (beetle, scales, k-space) | `figures/main/Fig1.pdf` | 1 (layout) / 2\* (images) | `make_paper_figures.py` (`fig1`) | `data/images/Fig1{a,b,c}_*.jpg` = crops of V. Bauernfeind's 600-ppi Fig1.png (`data/images/README.md`) |
| Fig. 1d (MSP mean ± SD) | same | 1 | `make_paper_figures.py` (`fig1`) | `data/measured/microspectrophotometry_100x/{darkgreen,turquoise,yellow,orange,elytra}_100x_average_std.csv` |
| Fig. 2a (SEM) | `figures/main/Fig2.pdf` | 2\* | `make_paper_figures.py` (`fig2`) | `data/images/Fig2a_*.jpg` (crops of FigScaleDimensions.png) |
| Fig. 2b (tomogram renders) | same | 2\* (Blender) | `scripts/paper/prepare_tomogram_render_meshes.py` → `scripts/paper/render_skeletons_blender.py` (`scripts/paper/render_tomograms_all.bat`) | `data/structures/tomography/*.tif` → `data/images/renders/*_tomogram_render.png`, `render_manifest.json` (scale bars) |
| Fig. 2c (USAXS 2D + 1D) | same | 2\* (2D) / 1 (1D) | `make_paper_figures.py` (`fig2`) | `data/images/Fig2c_USAXS_2D.jpg`; `data/saxs/Beetle_eiger2_*_c.dat` |
| Fig. 2d (USAXS vs tomogram) | same | 1 | `make_paper_figures.py` (`fig2`) | `data/saxs/saxs-measured-q_q_normalized_plotted_data.csv`, `results/cache/spectral_densities.npz` |
| Table 1 | in `sections/02_results.tex` | 1 | `scripts/10`–`30`; `make_new_figures.py` (peaks); `make_paper_figures.py` (η_C, η_L, scale thickness) | `results/reference_20261213/`, `results/reference_paper_v1/`, `results/paper/tables/` |
| Fig. 3 (single scattering) | `figures/main/Fig3.pdf` | 1 | `make_paper_figures.py` (`fig3`; model `make_new_figures.single_scattering`) | `data/saxs`, `data/measured`, `data/fdtd/FDTD_Reciprocal_NA`, `data/materials` |
| Fig. 4 (n, κ; absorbing vs lossless; CIELAB; η_C, η_L) | `figures/main/Fig4.pdf` | 1 (plot) / 2\* (n, κ retrieval) | `make_paper_figures.py` (`fig4`); retrieval `OpticalComputations/RI_Calcs.py` | `data/materials/RI_*.txt`, `data/fdtd/FDTD_Reciprocal_NA`, `results/reference_20261213/CIELAB_all_families.csv` |
| Fig. 5 (χ̃V; spectra; M_V, X_V, ⟨Z⟩ ± SD; CIELAB) | `figures/main/Fig5.pdf` | 1 | `make_paper_figures.py` (`fig5`) | `results/cache/spectral_densities.npz`, `data/fdtd/`, `results/reference_20261213/` |

## Supporting Information

Numbers as compiled after the v2.1 edits; the LaTeX labels in parentheses do not change when items are renumbered.
File names in the Overleaf folder `figures/si/` keep the older numbering of the individual panels.

| Item (label) | Files | Level | Produced by |
|---|---|---|---|
| Fig. S1 (`fig:S:geometry`) | `FigS01_scale_geometry.pdf` | 1 | `scripts/paper/make_paper_figures.py` (`figS1`) from `data/scale_geometry/Svariabilis_scale_geometry_analysis.xlsx` |
| Fig. S2b (`fig:S:abs_mel`) | `FigS02b_absorbance_melanin_fits.pdf` | 2\* | `scripts/paper/absorbance_melanin_fits.py` (transmission spectra not in the repository yet; see REPO_COMMANDS v3) |
| Table S_fom (`tab:S:fom`) | `si/table_S_figure_of_merit.tex` | 1 | `scripts/paper/make_paper_figures.py` (`write_fom_table`) |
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
