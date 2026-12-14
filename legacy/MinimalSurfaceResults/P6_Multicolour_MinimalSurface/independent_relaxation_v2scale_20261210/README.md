# Independently relaxed, volume-fraction-matched minimal surfaces: v2scale archive (10 Dec 2026)

This archive holds the four beetle colours (DB/Orange, DarkGreen/Blue, Turquoise/Green, Yellow). Each structure was relaxed for 500 Surface Evolver steps at the beetle's solid fraction and scaled from its own fitted spectral-density peak. The FDTD runs used Tidy3D 2.12.0 with Ex and Ez polarizations; all four passed QC.

| Folder | Content |
|---|---|
| `01_GEOMETRIES/<case>/` | 522³ TIFF (0 = solid, 255 = void), Surface Evolver final report, plan |
| `01_GEOMETRIES/P6_FDTD_scaling_manifest_v2.json` | **authoritative pitches** with TIFF and n,k SHA-256 |
| `02_LOGS/FDTD_LOGS_v2scale/` | all runner logs, the estimate/run ledger with Tidy3D task IDs, HDF5 SHA-256 inventories |
| `03_FDTD/P6_G128_<case>_indep_v2scale_yp1_d20_t20/` | `processed/spectra.csv` (R/T/A for Ex, Ez and unpolarized), `qc.json`, `metadata.json`, material fit |
| `04_SCALING_AUDIT/` | scaling audit report, tables, spectral densities, runbook |
| `05_COMPARISON/` | four-family metrics and plots (tomography, UD-SHU, offset, independent) |
| `06_SCRIPTS/` | pipeline v2resume, runner, comparison script, exactly as used |
| `07_PLOTS/` | 2×2 reflectance plots from `plot_structural_colour_comparisons_portable_v4.py` (made by the commands below) |
| `99_SUPERSEDED_WRONG_SCALE/` | the first DB/DarkGreen attempt with the wrong pitch, the v1 geometry manifests (wrong pitch) and the defective builder script, kept as forensic evidence |
| `archive_manifest_sha256.csv` | SHA-256 of every file in folders 01 to 06 and 99, each checked against its source on E: |

The multi-GB HDF5 files are not in this archive. They remain on E: in
`E:\Rocca\MinimalSurface\P6_IndependentEvolver_FourColour\FDTD_v2scale\<case>\hdf5\`, and their SHA-256 values are in `02_LOGS`.

Corrected pitches (nm): DB 11.4077, DarkGreen 7.7219, Turquoise 8.3571, Yellow 10.8164.

## Recreating the 2×2 plots

Run in Windows PowerShell with `p6_tidy3d_212` active:

```powershell
$P6   = 'E:\Rocca\OneDrive - Université de Fribourg\Institution\P6_Princeton'
$Arch = Join-Path $P6 'MinimalSurfaceResults\P6_Multicolour_MinimalSurface\independent_relaxation_v2scale_20261210'
$Plot = Join-Path $P6 'SternotominisVaribailis\SpectraPlots\plot_structural_colour_comparisons_portable_v4.py'
foreach ($n in '--no-normalize', '--normalize') {
    python $Plot tomography-shu-minimal --root $P6 --minimal-root (Join-Path $Arch '03_FDTD') `
        --minimal-family independent --strict-missing $n --output-dir (Join-Path $Arch '07_PLOTS')
    if ($LASTEXITCODE -ne 0) { throw "plot failed ($LASTEXITCODE)" }
}
```
