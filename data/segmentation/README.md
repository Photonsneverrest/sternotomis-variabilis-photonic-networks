# Segmentation sensitivity of the solid fraction

Notes of January 2024 (R. Schwarz), copied unchanged from the project folder `2023_P3_S-Variabilis/`.
Used by `scripts/paper/segmentation_sensitivity.py` (paper: SI Table S2 (`tab:S:seg`), Results 2.3 point (i), Limitations).

| File | Content |
|---|---|
| `VolumeFraction_ThresholdingSensitivity.txt` | solid volume fraction (%) of the orange ("Darkbrown") tomogram for local-threshold windows of 7–20 voxels and threshold factors 0.7–1.3 (1.0 = value used); one yellow segmentation of the complete volume and its halves |
| `VolumeFractions.txt` | solid volume fraction (%) of the four final tomograms (full volume, upper and lower half). Codes: DB = Orange, DG = Blue, Turquoise = Green, Yellow |

The full-volume values in `VolumeFractions.txt` equal `phi_solid` in `data/structures/manifest.json`.
The yellow entry of the sensitivity file (32.8 %) comes from a different segmentation than the final yellow
tomogram (27.0 %). TODO (R.S.): state which crop/preprocessing it used.
