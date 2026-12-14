
#!/usr/bin/env python3
"""
Safe adapter for fdtd_periodic_unitcell_pipeline.py.

Cloud execution is permitted only with:
    --mode run --yes-run

Preview and estimate never submit cloud simulations.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main():

    p = argparse.ArgumentParser(
        description="Safe adapter for periodic MSL Tidy3D simulations."
    )

    p.add_argument("--pipeline", type=Path, required=True)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--metadata", type=Path)
    p.add_argument("--ri-db", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)

    p.add_argument(
        "--mode",
        choices=["preview", "estimate", "run"],
        default="preview"
    )

    p.add_argument("--yes-run", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--what-if", action="store_true")

    p.add_argument("--sample-name", default="periodic_msl")
    p.add_argument("--voxel-nm", type=float, required=True)
    p.add_argument("--y-periods", type=int, default=1)

    # Optical spectrum: user-facing units are micrometres.
    p.add_argument("--wl-min-um", type=float, default=0.365)
    p.add_argument("--wl-max-um", type=float, default=0.950)
    p.add_argument("--n-wavelengths", type=int, default=251)

    # Simulation parameters.
    p.add_argument("--grid-dl-nm", type=float, default=20.0)
    p.add_argument("--run-time-ps", type=float, default=20.0)
    p.add_argument("--shutoff", type=float, default=0.0)
    p.add_argument("--absorber-layers", type=int, default=40)

    a = p.parse_args()

    # ---------------------------------------------------------
    # Validate inputs
    # ---------------------------------------------------------

    for f in [
        a.pipeline,
        a.geometry,
        a.ri_db,
        *([a.metadata] if a.metadata else [])
    ]:
        if not f.is_file():
            p.error(f"Missing input file: {f}")

    if a.mode == "run" and not a.yes_run:
        p.error("Cloud execution blocked without --yes-run")

    if a.mode != "run" and a.yes_run:
        p.error("--yes-run is only valid with --mode run")

    if a.voxel_nm <= 0 or a.grid_dl_nm <= 0:
        p.error("Voxel size and grid spacing must be positive.")

    if a.y_periods < 1:
        p.error("y-periods must be at least 1.")

    if not (0 < a.wl_min_um < a.wl_max_um):
        p.error("Invalid wavelength range.")

    if a.n_wavelengths < 2:
        p.error("At least two wavelength points are required.")

    if a.run_time_ps <= 0 or a.absorber_layers < 1:
        p.error("Invalid simulation runtime or absorber layer count.")

    # ---------------------------------------------------------
    # Convert micrometres to nanometres
    # ---------------------------------------------------------

    wavelength_min_nm = a.wl_min_um * 1000.0
    wavelength_max_nm = a.wl_max_um * 1000.0

    # ---------------------------------------------------------
    # Construct pipeline command
    # ---------------------------------------------------------

    cmd = [
        sys.executable,
        str(a.pipeline),
        a.mode,

        "--input-tif", str(a.geometry),
        "--sample-name", a.sample_name,
        "--solid-value", "255",

        "--voxel-x-nm", str(a.voxel_nm),
        "--voxel-y-nm", str(a.voxel_nm),
        "--voxel-z-nm", str(a.voxel_nm),

        "--y-periods", str(a.y_periods),
        "--polarizations", "both",

        "--solid-material", "tabulated",
        "--solid-nk-file", str(a.ri_db),
        "--nk-wavelength-unit", "nm",
        "--nk-skiprows", "1",

        "--grid-dl-nm", str(a.grid_dl_nm),
        "--run-time-ps", str(a.run_time_ps),
        "--shutoff", str(a.shutoff),
        "--absorber-layers", str(a.absorber_layers),

        "--wavelength-min-nm", str(wavelength_min_nm),
        "--wavelength-max-nm", str(wavelength_max_nm),
        "--n-wavelengths", str(a.n_wavelengths),

        "--fail-on-qc",
        "--output-root", str(a.output_root),
    ]

    if a.metadata:
        cmd += ["--metadata-json", str(a.metadata)]

    if a.mode == "run":
        cmd += ["--yes-run"]

    # ---------------------------------------------------------
    # Display configuration
    # ---------------------------------------------------------

    print("\n========== PERIODIC MSL SIMULATION ==========")
    print(f"Mode:             {a.mode}")
    print(f"Sample:           {a.sample_name}")
    print(f"Voxel size:       {a.voxel_nm} nm")
    print(f"Y periods:        {a.y_periods}")
    print(f"Wavelength range: {wavelength_min_nm:g}–{wavelength_max_nm:g} nm")
    print(f"Wavelength points:{a.n_wavelengths}")
    print(f"Grid spacing:     {a.grid_dl_nm} nm")
    print(f"Runtime:          {a.run_time_ps} ps")
    print(f"Absorber layers:  {a.absorber_layers}")
    print("==============================================\n")

    print(subprocess.list2cmdline(cmd))

    if a.validate_only or a.what_if:
        print("Validation only: pipeline not executed.")
        return 0

    # ---------------------------------------------------------
    # Execute
    # ---------------------------------------------------------

    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        print(
            f"Pipeline failed with exit code {result.returncode}",
            file=sys.stderr
        )

    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
