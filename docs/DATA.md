# Data

Every file in `data/` was copied from the project folder `P6_Princeton` by
`scripts/00_collect_inputs.py`; `data/PROVENANCE.csv` lists, for each file, its
original path and the SHA-256 of the original.

## Contents

| Folder | Content | Units / conventions |
|---|---|---|
| `structures/<family>/<Colour>.tif` | 24 binary volumes, uint8, **1 = solid, 0 = void**, axes ZYX, zlib-compressed | pitch (nm), shape, φ and source in `structures/manifest.json`; y (axis 1) is the scale normal / FDTD incidence axis |
| `fdtd/<original run path>/` | `processed/spectra.csv`, `processed/qc.json`, `metadata.json` of every FDTD run used in the report | wavelength in nm; R, T, A for Ex, Ez and unpolarised; NA runs also `r_na_*`, `r_hemisphere_*`, `capture_fraction_*` |
| `spectra/index.json` | which spectrum and column represents each (family, colour) in the colour comparison | |
| `materials/` | `RI_<DG,T,Y,DB>.txt` sample-specific n, κ; `ri_chitin.txt`; `RefractiveIndices_Scales.csv` | wavelength in nm |
| `measured/microspectrophotometry_100x/` | mean ± sd of 10 spots per colour, 100× / NA 0.9, relative to a white diffuser | percent |
| `point_patterns/` | N = 4000, χ = 0.002 UD-SHU centres (header: 3 lattice vectors) | ρ = 1 units |
| `skeletons_avizo/<code>/` | Avizo skeleton graphs (nodes, segments) used for the skeleton family | nm at 10 nm voxels (×1.26 applied in the analysis) |
| `plot_metadata/` | metadata written by the legacy plotting script (peak positions of SAXS and spectra) | |
| `spectral_density_half_volumes/Voxel126A/` | per-axis and half-volume peak lengths (12.6 nm voxels) | nm, rad/µm |
| `saxs/` | USAXS I(q) of the four scales (ESRF ID02), sample IDs, detector mask, peak-normalised curves used by the paper | q in nm⁻¹; see `data/saxs/README.md` |
| `segmentation/` | solid fraction vs local segmentation threshold (orange) and of the tomogram halves | percent; see `data/segmentation/README.md` |
| `scale_geometry/` | scale length, width and thickness from SEM (V. Bauernfeind) | µm |
| `provenance/` | minimal-surface scaling manifest (authoritative pitches) and archive checksums | |

## Tomography scale

The FIB-SEM stacks were reconstructed at 10 nm voxels. A shrinkage, attributed to the
electron exposure during Pt backfilling and presumably anisotropic, required rescaling;
all analyses use an **isotropic factor 1.26** (voxel 12.6 nm, "Voxel126A"). SAXS alone
would give 1.16–1.19 (`results/tables/scale_factor_SAXS_vs_tomography.csv`).

## Not included (with where they are)

| Item | Size | Location in the original project |
|---|---|---|
| Tidy3D HDF5 field/monitor files of all runs | multi-GB | external drive; SHA-256 in the run logs and `HDF5_Migration_Manifest_*.csv` |
| Raw FIB-SEM image stacks and segmentation | large | Avizo project of the FIB-SEM session |
| Half-volume TIFFs (`*_UpperHalf.tif`, `*_LowerHalf.tif`) | ~150 MB | `SternotominisVaribailis/3D_Binary/` |
| Raw single-spot microscope spectra, integrating-sphere and transmission spectra (the SAXS curves are now in `data/saxs/`) | small | `SternotominisVaribailis/ViolaB_Measurements/` (measurements by V. Bauernfeind) |
| Surface Evolver meshes and intermediate geometries of the minimal surfaces | multi-GB | `E:\Rocca\MinimalSurface\P6_IndependentEvolver_FourColour` |
| MRJ and UD-SHU source configurations other than the N = 4000 pattern | medium | `SternotominisVaribailis/SamDawley_ReferenceStructures/` |

Archiving these (e.g. on Zenodo) and adding their DOI here would make levels 2\* and 3 complete.
