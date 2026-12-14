#!/usr/bin/env python3
"""Invert an already prepared periodic binary UD-SHU cell without resizing.

The input TIFF must first have been generated with the sphere phase at the
requested beetle solid fraction. The output swaps phases exactly:
    output material = input void
    output air      = input spheres
Therefore phi_material,out = 1 - phi_spheres,in (up to voxelization).
"""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import tifffile


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--input-tif", type=Path, required=True)
    p.add_argument("--input-metadata", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sample-name", required=True)
    a = p.parse_args()

    source = tifffile.imread(a.input_tif)
    sphere = source > 0
    inverse_solid = ~sphere

    source_meta = json.loads(a.input_metadata.read_text(encoding="utf-8"))
    voxel = (
        source_meta.get("periodic_cell", {}).get("voxel_nm_xyz")
        or source_meta.get("input", {}).get("voxel_nm_xyz")
        or source_meta.get("source_metadata", {}).get("periodic_cell", {}).get("voxel_nm_xyz")
    )
    if voxel is None:
        raise ValueError("Could not locate voxel_nm_xyz in input metadata")

    a.output_dir.mkdir(parents=True, exist_ok=True)
    output_tif = a.output_dir / "unit_cell.tif"
    tifffile.imwrite(
        output_tif,
        (inverse_solid.astype(np.uint8) * 255),
        photometric="minisblack",
        compression="zlib",
    )

    sphere_fraction = float(sphere.mean())
    inverse_fraction = float(inverse_solid.mean())
    meta = {
        "input": {
            "path": str(output_tif.resolve()),
            "sha256": sha256(output_tif),
            "shape_zyx": list(map(int, inverse_solid.shape)),
            "solid_fraction": inverse_fraction,
            "voxel_nm_xyz": list(map(float, voxel)),
            "solid_value": 255,
        },
        "phase_inversion": {
            "operation": "exact binary complement; no dilation, erosion, or rescaling",
            "source_tif": str(a.input_tif.resolve()),
            "source_metadata": str(a.input_metadata.resolve()),
            "input_sphere_fraction": sphere_fraction,
            "output_material_fraction": inverse_fraction,
            "identity": "output_material_fraction = 1 - input_sphere_fraction",
            "physical_interpretation": "former UD-SHU spheres are air pores; former void is dispersive beetle material",
        },
        "periodic_cell": {
            "shape_zyx": list(map(int, inverse_solid.shape)),
            "voxel_nm_xyz": list(map(float, voxel)),
            "solid_fraction": inverse_fraction,
            "fdtd_periodic_axes": ["x", "z"],
            "finite_slab_axis": "y",
        },
        "source_metadata": source_meta,
        "sample_name": a.sample_name,
    }
    (a.output_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({
        "sample_name": a.sample_name,
        "input_sphere_fraction": sphere_fraction,
        "output_material_fraction": inverse_fraction,
        "sum": sphere_fraction + inverse_fraction,
        "output_tif": str(output_tif),
    }, indent=2))


if __name__ == "__main__":
    main()
