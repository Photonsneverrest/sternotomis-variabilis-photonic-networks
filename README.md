# Optically equivalent model microstructures for the photonic networks of *Sternotomis variabilis*

Data, code and report for the structural analysis and equivalent-model search of the
four structurally coloured scale types of the longhorn beetle *Sternotomis variabilis*:
FIB-SEM tomography, skeletonised networks, inverse maximally random jammed (MRJ)
packings, ultradense stealthy hyperuniform (UD-SHU) packings and UD-SHU-based minimal
surfaces, compared through spectral densities, Minkowski functionals, network
topology and FDTD reflectance/colour.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25305241.svg)](https://doi.org/10.5281/zenodo.25305241)

Authors: Rocca Schwarz (Princeton University; Adolphe Merkle Institute, University of Fribourg),
Sam Dawley (Princeton University). Advisor report for S. Torquato, December 2026:
[`report/Princeton_Report_Sal.pdf`](report/Princeton_Report_Sal.pdf).

**Naming used everywhere:** Blue = Dark Green (DG), Green = Turquoise (T), Yellow (Y), Orange = Dark Brown (DB).
**Notation:** S. Torquato, *Phys. Rep.* 745, 1 (2018); phase 1 = solid, phase 2 = void.

## Paper

This repository also reproduces the paper "Full-visible range color patterns in *Sternotomis variabilis* longhorn beetles"
(V. Bauernfeind, R. Schwarz, S. Dawley, U. Steiner, S. Torquato, B. D. Wilts, submitted). All of its level-1 figures and tables
are regenerated and checked against `results/reference_paper_v1/` by

```bash
python scripts/paper/make_all_paper_figures.py      # writes results/paper/{figures/main,tables,si}
```

`docs/REPRODUCE_PAPER.md` maps every figure and table of the paper and its Supporting Information to script, inputs and level.

## Quick start

```bash
git clone https://github.com/Photonsneverrest/sternotomis-variabilis-photonic-networks.git
cd sternotomis-variabilis-photonic-networks
conda env create -f environment.yml        # or: python -m venv .venv && pip install -r requirements.txt
conda activate svar
python scripts/run_all.py --fast           # ~5 min: everything except skeleton networks
python scripts/run_all.py                  # full run, ~10 min on 2 cores
```

`run_all.py` ends by comparing every recomputed table with the tables behind the report
(`results/reference_20261213/`) and prints the largest relative deviation per table.

## What is reproduced how

| Level | What | How |
|---|---|---|
| **1. Fully reproducible from this repository** | all structural descriptors (Study B), the point-pattern analysis, all colour/CIELAB numbers (Study G), the NA check, the six-period convergence, SAXS scale factors, and the six figures added on 13 Dec 2026 | `scripts/10`–`50`, inputs in `data/` |
| **2. Reproducible from the archived FDTD outputs** | every reflectance figure of the report (Studies A–F) | `legacy/` scripts, inputs in `data/fdtd/` (processed spectra, metadata, QC of every run) |
| **3. Re-simulation** | the FDTD runs themselves | `legacy/fdtd_*_pipeline.py` with Tidy3D 2.12 (commercial cloud solver, paid credits); geometries in `data/structures/`, materials in `data/materials/`; settings in each run's `metadata.json` |

The multi-GB Tidy3D HDF5 field files are not part of this repository; their SHA-256
values are recorded by the original pipeline logs (see `docs/DATA.md`).

## Layout

```
data/            inputs (see docs/DATA.md and data/PROVENANCE.csv)
  structures/    24 binary volumes (uint8, 1 = solid, zlib TIFF) + manifest.json (pitch, phi, source, SHA-256)
  fdtd/          processed FDTD outputs of every run used in the report (spectra.csv, metadata.json, qc.json)
  materials/     sample-specific complex refractive indices and chitin
  measured/      averaged 100x microspectrophotometry
  saxs/          USAXS curves of the four scales (ESRF ID02) + sample IDs + mask
  segmentation/  solid fraction vs segmentation threshold; halves of the tomograms
  scale_geometry/ scale length, width, thickness (SEM)
  point_patterns/, skeletons_avizo/, plot_metadata/, spectral_density_half_volumes/, provenance/
src/svar/        estimators: spectral density, Minkowski functionals, skeleton networks, colour
scripts/         numbered pipeline (00 = maintainer collection step, 10-50 analysis, 90 verification)
  paper/         figures, tables and SI tables of the paper (make_all_paper_figures.py runs all)
results/         reference_20261213/ (tables behind the report), reference_paper_v1/ (additional tables behind the paper);
                 tables/, figures/, cache/, paper/ are regenerated
legacy/          original project scripts exactly as used (hard-coded Windows paths; see legacy/README.md),
                 incl. viola_bauernfeind/ (optics, USAXS and scale-geometry scripts)
report/          LaTeX source, bibliography, all figures, compiled PDF
docs/            REPRODUCE.md (report), REPRODUCE_PAPER.md (paper): figure -> script -> input; DATA.md, FDTD_SETUP.md
tests/           unit tests of the estimators
```

## Citation

If you use this repository, please cite the archived dataset:

https://doi.org/10.5281/zenodo.25305241

See `CITATION.cff` for the complete citation metadata.
Code: MIT licence (`LICENSE`). Data and report: CC BY 4.0 (`LICENSE-DATA`).
