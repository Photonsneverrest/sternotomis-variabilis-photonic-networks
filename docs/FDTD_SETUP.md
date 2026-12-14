# FDTD set-up (summary)

Full description: report Section 2 ("FDTD simulations", Table 5) and
`docs/FDTD_Reciprocal_NA_Pipeline_Technical_Description.docx`. Every run's exact
settings are in its `data/fdtd/.../metadata.json`.

Solver: Tidy3D 2.12 (Yee grid). Materials: sample-specific dispersive and absorbing
n(λ) + iκ(λ) fitted by a passive pole–residue model; voids are air unless stated.
Normal incidence along −y; Ex and Ez runs averaged (unpolarised).

| | (i) Finite sample, reciprocal NA | (ii) Periodic unit cell |
|---|---|---|
| Used for | tomography, skeleton | inverse MRJ, (inverse) UD-SHU, minimal surfaces |
| Script | `legacy/fdtd_reciprocal_na_pipeline.py` | `legacy/fdtd_periodic_unitcell_pipeline.py` (`..._v2resume.py` for the minimal surfaces) |
| Boundaries | PML (12 layers), TFSF source | periodic x, z; absorber (40 layers) + PML (12) along y |
| Observable | R in NA 0.9 cone (`r_na_*`) | total R per cell, T, A = 1 − R − T |
| Grid / run time | 20 nm / 6 ps (validated vs 15 ps) | 20 nm (MRJ 25 nm) / 20 ps |
| Band | source 319–1000 nm, monitors 365–950 nm, 150 λ | same band |
| Thickness | sample thickness (8–15 ℓ\*) | 1 cell (17–19 ℓ\*); 6 stacked cells for χ ≥ 0.05, N = 100 |

Six periods: colour converged to ΔE00 = 0.8 relative to eight periods
(`results/tables/UDSHU_DB_chi005_period_convergence.csv`).

Re-running needs a Tidy3D account (paid cloud credits) and the
`legacy/` environment `SurfaceEvolver_Studies/SE_MRJ/30_OPTICS_COMPARISON/02_MANIFESTS/p6_tidy3d_212_environment.yml`.
