# Raster panels of the paper figures

Composed into the figures by `scripts/paper/make_paper_figures.py`; embedded unresampled up to 450 ppi at print size.

| File | Paper | Source (cropped, not otherwise changed) |
|---|---|---|
| `Fig1a_photo.jpg` | Fig. 1a | V. Bauernfeind, `FilesFromViola/BAUERNFEIND_Svariabilis_variousIWP/600ppi/Fig1.png`, panel A (photograph: C. Hutton; licence to be confirmed before publication) |
| `Fig1b_micrographs.jpg` | Fig. 1b | same file, panel B (epi-illumination micrographs, scale bars 125 µm) |
| `Fig1c_kspace.jpg` | Fig. 1c | same file, panel C (k-space images, wide- and narrow-angle illumination) |
| `Fig2a_SEM_scales.jpg` | Fig. 2a | `600ppi/FigScaleDimensions.png`, panel A (SEM, top and side view of each scale type) |
| `Fig2a_fractured.jpg` | Fig. 2a | same file, panel D (fractured yellow scale) |
| `Fig2a_schematic.jpg` | SI Fig. S1a | same file, panel B (definition of length, width, thickness) |
| `Fig2c_USAXS_2D.jpg` | Fig. 2c | `600ppi/FigSAXS.png`, panel A (2D USAXS patterns, ID02) |
| `renders/<name>_tomogram_render.png` | Fig. 2b | `scripts/paper/prepare_tomogram_render_meshes.py` + `legacy/render_skeletons_blender.py` (see `renders/render_settings.json`) |

Crop boxes (pixels of the 600-ppi files, x0, y0, x1, y1): Fig1a (227, 113, 2048, 1361), Fig1b (2215, 107, 3141, 2577),
Fig1c (3346, 13, 4361, 2577), Fig2a_SEM_scales (219, 114, 3626, 1268), Fig2a_schematic (3790, 114, 4399, 1268),
Fig2a_fractured (2919, 1369, 4329, 2567), Fig2c_USAXS_2D (205, 113, 832, 2574).
