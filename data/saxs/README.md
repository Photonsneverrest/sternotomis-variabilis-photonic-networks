# USAXS of single scales (ESRF ID02)

Measurements by V. Bauernfeind (Adolphe Merkle Institute). Copied unchanged from
`P6_Princeton/SternotominisVaribailis/ViolaB_Measurements/SAXS/` (paper: Fig. 2c, 2d, 3; Table 1; Sections 2.2–2.3).

| File | Content |
|---|---|
| `Beetle_eiger2_<scan>_norm_cavehv_azim_<frame>_c.dat` | azimuthally integrated, normalised intensity I(q) of one scale (ID02 reduction) |
| `SampleIDs.txt` | which scan is which colour (see below) |
| `mask-31m_eiger2.edf` | detector mask (31 m sample–detector distance) |
| `saxs-measured-q_q_normalized_plotted_data.csv` | the peak-normalised curves used by `scripts/paper/make_new_figures.py`, written by `legacy/SternotominisVaribailis/SpectraPlots/plot_structural_colour_comparisons.py` from the `.dat` files (columns `panel`, `entity`, `x` = q in nm⁻¹, `y`) |
| `saxs-measured-q_q_normalized_metadata.json` | peak positions q\* written by the same script (also in `data/plot_metadata/`) |

| Colour (paper) | Code | Scan | Frame |
|---|---|---|---|
| Blue | DarkGreen (DG) | 00394 | 00010 |
| Green | Turquoise (T) | 00404 | 00009 |
| Yellow | Yellow (Y) | 00406 | 00001 |
| Orange | Dark brown (DB) | 00400 | 00021 |

Instrument (to be confirmed against the beamtime log; the 31 m mask suggests the same set-up as
Djeghdi et al., Soft Matter 20, 2509 (2024), doi:10.1039/d4sm00068d): ID02, λ = 0.1 nm, sample–detector
distance 31 m (q ≈ 0.004–0.2 nm⁻¹), EIGER2 4M; single scales between two Kapton tapes.
