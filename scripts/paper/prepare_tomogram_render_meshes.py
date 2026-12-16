#!/usr/bin/env python
"""Convert the four segmented FIB-SEM tomograms to surface meshes for Blender (paper Fig. 2b).

Companion of legacy/prepare_skeleton_render_meshes.py (skeleton renders, SI): same output format
(binary PLY in micrometres, x,y,z order, centred) and the same file names (DarkGreen, Turquoise,
Yellow, DB), so that legacy/render_skeletons_blender.py renders the tomograms with exactly the
camera, lights and materials of the skeleton renders.

Inputs (repository):  data/structures/tomography/{Blue,Green,Yellow,Orange}.tif
                      uint8, 1 = solid, (z, y, x) order, 12.6 nm voxels (126 % scale), see data/structures/manifest.json
Outputs (--output-dir): DarkGreen.ply, Turquoise.ply, Yellow.ply, DB.ply, mesh_manifest.json

Rendering-only choices (they do not change any analysed structure):
  --largest-component-only   drops the small disconnected solid islands of the segmentation (<2 % of the solid)
  --smooth-sigma             Gaussian smoothing of the binary volume (in voxels) before marching cubes at level 0.5,
                             which removes the voxel staircase; 0 reproduces the voxel surface exactly
  --surface-step             marching-cubes step (1 = full detail; 2 = about 4x fewer triangles)

Usage (repository root):
  python scripts/paper/prepare_tomogram_render_meshes.py --output-dir results/renders/tomogram_meshes
  blender --background --python legacy/render_skeletons_blender.py -- --mesh-dir results/renders/tomogram_meshes \
          --output-dir results/renders/tomogram_renders --engine cycles --samples 256 --resolution 1800 --transparent
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage
from skimage import measure

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = {"DarkGreen": "Blue", "Turquoise": "Green", "Yellow": "Yellow", "DB": "Orange"}   # render-script name -> paper name
COLORS = {"DB": "#C47429", "DarkGreen": "#36808A", "Turquoise": "#9BD4B0", "Yellow": "#E5B700"}  # as render_skeletons_blender.py


def parser():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--structures-dir", type=Path, default=ROOT / "data" / "structures" / "tomography")
    p.add_argument("--output-dir", type=Path, default=ROOT / "results" / "renders" / "tomogram_meshes")
    p.add_argument("--physical-voxel-nm", type=float, default=12.6)
    p.add_argument("--surface-step", type=int, default=1)
    p.add_argument("--smooth-sigma", type=float, default=0.8)
    p.add_argument("--largest-component-only", action=argparse.BooleanOptionalAction, default=True)
    return p


def largest_component(mask):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3), np.uint8))
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    return lab == int(np.argmax(sizes))


def write_binary_ply(path, v, f):
    v = np.asarray(v, "<f4"); f = np.asarray(f, "<i4")
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
              f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n").encode("ascii")
    rec = np.empty(len(f), dtype=[("n", "u1"), ("i", "<i4", 3)]); rec["n"] = 3; rec["i"] = f
    with open(path, "wb") as fh:
        fh.write(header); fh.write(v.tobytes()); fh.write(rec.tobytes())


def main():
    a = parser().parse_args()
    out = a.output_dir.expanduser().resolve(); out.mkdir(parents=True, exist_ok=True)
    vox = a.physical_voxel_nm / 1000.0
    man = dict(coordinate_units="um", physical_voxel_nm=a.physical_voxel_nm, surface_step=a.surface_step,
               smooth_sigma_voxels=a.smooth_sigma, largest_component_only=a.largest_component_only,
               script="scripts/paper/prepare_tomogram_render_meshes.py", samples={})
    for name, colour in SAMPLES.items():
        src = a.structures_dir / f"{colour}.tif"
        vol = tifffile.imread(src); solid = vol > 0
        phi0 = float(solid.mean())
        if a.largest_component_only:
            solid = largest_component(solid)
        field = np.pad(solid.astype(np.float32), 2, constant_values=0.0)
        if a.smooth_sigma > 0:
            field = ndimage.gaussian_filter(field, a.smooth_sigma)
        v, f, _, _ = measure.marching_cubes(field, level=0.5, spacing=(vox, vox, vox), step_size=a.surface_step,
                                            allow_degenerate=False, method="lewiner")
        v -= 2 * vox; v = v[:, [2, 1, 0]]
        lo, hi = v.min(0), v.max(0); c = 0.5 * (lo + hi); v -= c
        write_binary_ply(out / f"{name}.ply", v, f)
        man["samples"][name] = dict(paper_colour=colour, source_tif=str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
                                    color_hex=COLORS[name], input_shape_zyx=list(map(int, vol.shape)), solid_fraction=phi0,
                                    solid_fraction_rendered=float(solid.mean()), vertex_count=int(len(v)), triangle_count=int(len(f)),
                                    physical_size_um_xyz=(np.array(vol.shape[::-1]) * vox).round(4).tolist(),
                                    # largest mesh bounding-box side; render_skeletons_blender.py frames each individual render
                                    # with an orthographic camera of width 1.55 * this value (make_paper_figures.py scale bars)
                                    mesh_extent_um=round(float((hi - lo).max()), 4))
        print(f"{colour:6s} ({name}): phi {phi0:.3f} -> {float(solid.mean()):.3f}, {len(f):,} triangles")
    (out / "mesh_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
