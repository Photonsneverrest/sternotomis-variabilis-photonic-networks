#!/usr/bin/env python
"""Convert four binary skeleton TIFF volumes to surface meshes for Blender.

The input TIFFs are interpreted as arrays in (z, y, x) order with solid voxels
stored as nonzero values. Marching cubes is performed with physical spacing in
micrometres. The resulting binary PLY files use Cartesian (x, y, z) coordinates.

This does not alter the source TIFF files.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage import measure
import tifffile

ROOT = Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
INPUTS = {
    "DB": ROOT / r"Skeleton_DB_autoFF\network.tif",
    "DarkGreen": ROOT / r"Skeleton_DG_autoFF\network.tif",
    "Turquoise": ROOT / r"Skeleton_T_autoFF\network.tif",
    "Yellow": ROOT / r"Skeleton_Y_autoFF\network.tif",
}
COLORS = {
    "DB": "#C47429",
    "DarkGreen": "#36808A",
    "Turquoise": "#9BD4B0",
    "Yellow": "#E5B700",
}


def parser():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--output-dir", type=Path, default=ROOT / "Skeleton_Render_Meshes")
    p.add_argument(
        "--physical-voxel-nm", type=float, default=12.6,
        help=(
            "Final physical voxel pitch used for mesh coordinates. Your TIFFs were "
            "generated at 10 nm and simulated with geometry-scale 1.26, so 12.6 nm "
            "reproduces the final FDTD dimensions."
        ),
    )
    p.add_argument(
        "--surface-step", type=int, default=1,
        help="Marching-cubes step size. 1 preserves maximum mesh detail; 2 is faster/lighter.",
    )
    p.add_argument(
        "--largest-component-only", action="store_true",
        help="Keep only the largest 26-connected solid component before meshing.",
    )
    p.add_argument(
        "--close-iterations", type=int, default=0,
        help="Optional binary closing iterations. Default 0 preserves the source exactly.",
    )
    return p


def hex_to_rgb01(value: str):
    value = value.lstrip("#")
    return [int(value[i:i+2], 16) / 255.0 for i in (0, 2, 4)]


def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=np.uint8))
    if count <= 1:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def write_binary_ply(path: Path, vertices_xyz: np.ndarray, faces: np.ndarray):
    vertices_xyz = np.asarray(vertices_xyz, dtype="<f4")
    faces = np.asarray(faces, dtype="<i4")
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(vertices_xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    with path.open("wb") as f:
        f.write(header)
        f.write(vertices_xyz.tobytes(order="C"))
        for face in faces:
            f.write(struct.pack("<Biii", 3, int(face[0]), int(face[1]), int(face[2])))


def main():
    args = parser().parse_args()
    if args.physical_voxel_nm <= 0:
        raise ValueError("--physical-voxel-nm must be positive")
    if args.surface_step < 1:
        raise ValueError("--surface-step must be at least 1")
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    voxel_um = args.physical_voxel_nm / 1000.0
    manifest = {
        "coordinate_units": "um",
        "physical_voxel_nm": args.physical_voxel_nm,
        "source_array_order": "zyx",
        "mesh_coordinate_order": "xyz",
        "surface_step": args.surface_step,
        "samples": {},
    }

    for sample, source in INPUTS.items():
        source = source.expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        volume = tifffile.imread(source)
        if volume.ndim != 3:
            raise ValueError(f"Expected 3D TIFF for {sample}, got shape {volume.shape}")
        solid = np.asarray(volume) > 0
        original_fill = float(solid.mean())
        if args.close_iterations:
            solid = ndimage.binary_closing(solid, iterations=args.close_iterations)
        if args.largest_component_only:
            solid = largest_component(solid)
        if not solid.any() or solid.all():
            raise ValueError(f"{sample}: volume must contain both solid and void")

        # Pad by one void voxel so surfaces touching the crop boundary are closed.
        padded = np.pad(solid.astype(np.uint8), 1, mode="constant", constant_values=0)
        verts_zyx, faces, _normals, _values = measure.marching_cubes(
            padded,
            level=0.5,
            spacing=(voxel_um, voxel_um, voxel_um),
            step_size=args.surface_step,
            allow_degenerate=False,
            method="lewiner",
        )
        # Remove padding offset and convert z,y,x to x,y,z.
        verts_zyx -= voxel_um
        vertices_xyz = verts_zyx[:, [2, 1, 0]]
        # Center the object around the origin for stable Blender setup.
        lower = vertices_xyz.min(axis=0)
        upper = vertices_xyz.max(axis=0)
        center = 0.5 * (lower + upper)
        vertices_xyz -= center

        mesh_path = output / f"{sample}.ply"
        write_binary_ply(mesh_path, vertices_xyz, faces)
        manifest["samples"][sample] = {
            "source_tif": str(source),
            "mesh_ply": str(mesh_path),
            "color_hex": COLORS[sample],
            "color_rgb_0_1": hex_to_rgb01(COLORS[sample]),
            "input_shape_zyx": list(map(int, volume.shape)),
            "original_solid_fraction": original_fill,
            "meshed_solid_fraction": float(solid.mean()),
            "vertex_count": int(len(vertices_xyz)),
            "triangle_count": int(len(faces)),
            "physical_size_um_xyz": (np.array(volume.shape[::-1]) * voxel_um).tolist(),
            "mesh_bounds_um_xyz_before_centering": [lower.tolist(), upper.tolist()],
            "mesh_center_removed_um_xyz": center.tolist(),
        }
        print(
            f"{sample:10s}: {len(vertices_xyz):,} vertices, {len(faces):,} triangles "
            f"-> {mesh_path}"
        )

    manifest_path = output / "mesh_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
