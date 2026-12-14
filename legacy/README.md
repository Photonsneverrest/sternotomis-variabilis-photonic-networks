# Legacy project scripts (exactly as used)

These are the original scripts behind the report's FDTD simulations, geometry
generation and level-2 figures (see `docs/REPRODUCE.md`), copied unchanged from the
project folder `P6_Princeton` with the same relative paths. Leading underscores in
some names were added in the original project when scripts were archived.

They contain absolute Windows paths of the original machine, for example

    C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton
    E:\Rocca\MinimalSurface\P6_IndependentEvolver_FourColour

To run one, either recreate that layout (the relative paths under `P6_Princeton` are
the same as under `data/fdtd/` and `data/`), or replace the root constant at the top of
the script with the path of your checkout. Some scripts (e.g. `plot_structural_colour_comparisons_portable_v4.py`) already accept `--root`.

Environments: `SternotominisVaribailis/environment.yml` (plotting),
`SurfaceEvolver_Studies/environment.yml` (minimal surfaces) and
`SurfaceEvolver_Studies/SE_MRJ/30_OPTICS_COMPARISON/02_MANIFESTS/p6_tidy3d_212_environment.yml`
(Tidy3D 2.12 FDTD).

The superseded minimal-surface builder with the wrong pitch is deliberately not
included; the corrected pitches are in `data/provenance/P6_FDTD_scaling_manifest_v2.json`.
