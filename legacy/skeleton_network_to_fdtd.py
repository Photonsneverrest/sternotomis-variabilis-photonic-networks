#!/usr/bin/env python
"""Convert an Excel node/segment skeleton into a binary 3D strut network.

The network is represented as the union of constant-radius capsules around all
segment polylines. Junctions are naturally merged because all capsules share the
same binary volume. A bisection search determines the strut radius producing a
requested voxelized fill fraction in the chosen simulation box.

Expected workbook sheets
------------------------
Nodes:    Node ID, X Coord, Y Coord, Z Coord, Coordination Number
Points:   Point ID, X Coord, Y Coord, Z Coord
Segments: Segment ID, Node ID #1, Node ID #2, Point IDs

The exported TIFF/NPZ array order is (z, y, x), matching standard TIFF stack
conventions. Coordinates, origins, voxel sizes, axis order, and provenance are
written to metadata.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import load_workbook
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import tifffile


@dataclass(frozen=True)
class Node:
    node_id: int
    xyz_nm: np.ndarray
    coordination_reported: int | None


@dataclass(frozen=True)
class Segment:
    segment_id: int
    node1: int
    node2: int
    point_ids: tuple[int, ...]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "Voxelize a node-and-strut skeleton and solve for a uniform strut "
            "radius giving a requested solid fill fraction."
        ),
    )
    p.add_argument("input_xlsx", type=Path)
    p.add_argument(
        "--target-fill", type=float, default=None,
        help=(
            "Manual target solid volume fraction. When supplied, this takes "
            "precedence over metadata-based values."
        ),
    )
    p.add_argument(
        "--fill-metadata", type=Path, default=None,
        help=(
            "Path to analysis_metadata.json containing solid_volume_fraction. "
            "Used only when --target-fill is omitted."
        ),
    )
    p.add_argument(
        "--sample", choices=("DB", "DarkGreen", "Turquoise", "Yellow"),
        default=None,
        help=(
            "Sample name used to locate analysis_metadata.json below "
            "--fill-metadata-root when --target-fill and --fill-metadata are omitted."
        ),
    )
    p.add_argument(
        "--fill-metadata-root", type=Path,
        default=Path(
            r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution"
            r"\P6_Princeton\SternotominisVaribailis\SpectralDensity_Results\Voxel126A"
        ),
        help="Root containing DB/DarkGreen/Turquoise/Yellow/analysis_metadata.json.",
    )
    p.add_argument(
        "--fill-mode", choices=("exact", "uniform-radius"), default="exact",
        help=(
            "'exact' uses a uniform-radius core plus a deterministic, evenly "
            "distributed subset of the tied outer voxel shell to obtain the "
            "requested discrete fill exactly. 'uniform-radius' permits only a "
            "strict distance threshold and can miss targets on coarse grids."
        ),
    )
    p.add_argument(
        "--shell-seed", type=int, default=0,
        help="Deterministic seed used only to select tied boundary-shell voxels in exact mode.",
    )
    p.add_argument("--voxel-nm", type=float, default=10.0,
                   help="Isotropic output voxel size in nm.")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--padding-nm", type=float, default=0.0,
                   help="Padding added outside automatic skeleton bounds.")
    p.add_argument(
        "--bounds-nm", type=float, nargs=6, metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        default=None,
        help="Explicit simulation bounds. Overrides automatic bounds/padding.",
    )
    p.add_argument("--radius-min-nm", type=float, default=0.0)
    p.add_argument("--radius-max-nm", type=float, default=None,
                   help="Upper search radius. Automatic if omitted.")
    p.add_argument("--fill-tolerance", type=float, default=5e-4,
                   help="Acceptable absolute error in voxelized fill fraction.")
    p.add_argument("--radius-tolerance-nm", type=float, default=0.05)
    p.add_argument("--max-iterations", type=int, default=60)
    p.add_argument("--centerline-step-fraction", type=float, default=0.35,
                   help="Maximum curve sampling step as a fraction of voxel size.")
    p.add_argument("--max-voxels", type=int, default=250_000_000,
                   help="Safety limit for output voxel count.")
    p.add_argument("--no-tiff", action="store_true")
    p.add_argument("--no-npz", action="store_true")
    p.add_argument("--invert", action="store_true",
                   help="Export void as 1 and strut solid as 0. Fill metadata remains solid fill.")
    p.add_argument("--preview-dpi", type=int, default=250)
    return p


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_header(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def sheet_rows(ws) -> Iterable[dict[str, object]]:
    rows = ws.iter_rows(values_only=True)
    try:
        header = next(rows)
    except StopIteration:
        return
    names = [norm_header(v) for v in header]
    for values in rows:
        if values is None or all(v is None for v in values):
            continue
        yield {name: value for name, value in zip(names, values)}


def required(row: dict[str, object], aliases: tuple[str, ...], context: str):
    for name in aliases:
        key = norm_header(name)
        if key in row and row[key] is not None:
            return row[key]
    raise KeyError(f"Missing required field {aliases} in {context}. Available: {sorted(row)}")


def parse_point_ids(value: object) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, (int, np.integer)):
        return (int(value),)
    if isinstance(value, float) and value.is_integer():
        return (int(value),)
    return tuple(int(x) for x in re.findall(r"-?\d+", str(value)))


def load_workbook_skeleton(path: Path):
    wb = load_workbook(path, read_only=True, data_only=True)
    wanted = {norm_header(s): s for s in wb.sheetnames}
    for needed in ("nodes", "points", "segments"):
        if needed not in wanted:
            raise KeyError(f"Workbook must contain sheet '{needed.title()}'. Found {wb.sheetnames}")

    nodes: dict[int, Node] = {}
    for i, row in enumerate(sheet_rows(wb[wanted["nodes"]]), start=2):
        nid = int(required(row, ("Node ID",), f"Nodes row {i}"))
        xyz = np.array([
            float(required(row, ("X Coord", "X"), f"Nodes row {i}")),
            float(required(row, ("Y Coord", "Y"), f"Nodes row {i}")),
            float(required(row, ("Z Coord", "Z"), f"Nodes row {i}")),
        ])
        coord = row.get(norm_header("Coordination Number"))
        nodes[nid] = Node(nid, xyz, None if coord is None else int(coord))

    points: dict[int, np.ndarray] = {}
    for i, row in enumerate(sheet_rows(wb[wanted["points"]]), start=2):
        pid = int(required(row, ("Point ID",), f"Points row {i}"))
        points[pid] = np.array([
            float(required(row, ("X Coord", "X"), f"Points row {i}")),
            float(required(row, ("Y Coord", "Y"), f"Points row {i}")),
            float(required(row, ("Z Coord", "Z"), f"Points row {i}")),
        ])

    segments: list[Segment] = []
    for i, row in enumerate(sheet_rows(wb[wanted["segments"]]), start=2):
        sid = int(required(row, ("Segment ID",), f"Segments row {i}"))
        n1 = int(required(row, ("Node ID #1", "Node ID 1"), f"Segments row {i}"))
        n2 = int(required(row, ("Node ID #2", "Node ID 2"), f"Segments row {i}"))
        pids = parse_point_ids(required(row, ("Point IDs",), f"Segments row {i}"))
        segments.append(Segment(sid, n1, n2, pids))
    return nodes, points, segments


def validate_skeleton(nodes, points, segments) -> dict[str, object]:
    if not nodes or not points or not segments:
        raise ValueError("Nodes, Points, and Segments must all be nonempty.")
    bad = []
    loops = []
    duplicate_pairs = {}
    degree = {nid: 0 for nid in nodes}
    endpoint_errors = []
    lengths = []
    pair_rows = []
    pair_cols = []

    for seg in segments:
        reasons = []
        if seg.node1 not in nodes or seg.node2 not in nodes:
            reasons.append("unknown endpoint node")
        if len(seg.point_ids) < 2:
            reasons.append("fewer than two polyline points")
        missing = [pid for pid in seg.point_ids if pid not in points]
        if missing:
            reasons.append(f"missing point IDs {missing[:5]}")
        if reasons:
            bad.append((seg.segment_id, "; ".join(reasons)))
            continue
        if seg.node1 == seg.node2:
            loops.append(seg.segment_id)
        key = tuple(sorted((seg.node1, seg.node2)))
        duplicate_pairs.setdefault(key, []).append(seg.segment_id)
        degree[seg.node1] += 1
        degree[seg.node2] += 1
        poly = np.vstack([points[p] for p in seg.point_ids])
        lengths.append(float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum()))
        e_direct = np.linalg.norm(poly[0] - nodes[seg.node1].xyz_nm) + np.linalg.norm(poly[-1] - nodes[seg.node2].xyz_nm)
        e_reverse = np.linalg.norm(poly[-1] - nodes[seg.node1].xyz_nm) + np.linalg.norm(poly[0] - nodes[seg.node2].xyz_nm)
        endpoint_errors.append(float(min(e_direct, e_reverse)))
        pair_rows.extend((seg.node1, seg.node2))
        pair_cols.extend((seg.node2, seg.node1))

    if bad:
        preview = ", ".join(f"{sid}: {reason}" for sid, reason in bad[:10])
        raise ValueError(f"Invalid segments ({len(bad)}): {preview}")

    node_ids = sorted(nodes)
    index = {nid: i for i, nid in enumerate(node_ids)}
    rr = [index[n] for n in pair_rows]
    cc = [index[n] for n in pair_cols]
    graph = coo_matrix((np.ones(len(rr), dtype=np.uint8), (rr, cc)), shape=(len(nodes), len(nodes))).tocsr()
    n_components, labels = connected_components(graph, directed=False)
    component_sizes = np.bincount(labels).tolist()
    mismatch = []
    for nid, node in nodes.items():
        if node.coordination_reported is not None and node.coordination_reported != degree[nid]:
            mismatch.append((nid, node.coordination_reported, degree[nid]))

    duplicates = {str(k): v for k, v in duplicate_pairs.items() if len(v) > 1}
    a = np.asarray(lengths)
    e = np.asarray(endpoint_errors)
    return {
        "node_count": len(nodes),
        "point_count": len(points),
        "segment_count": len(segments),
        "self_loop_count": len(loops),
        "duplicate_node_pair_count": len(duplicates),
        "graph_component_count": int(n_components),
        "graph_component_sizes_descending": sorted(component_sizes, reverse=True),
        "isolated_node_count": int(sum(v == 0 for v in degree.values())),
        "reported_coordination_mismatch_count": len(mismatch),
        "reported_coordination_mismatch_examples": mismatch[:20],
        "endpoint_error_sum_nm_max": float(e.max()) if e.size else None,
        "segment_length_nm": {
            "min": float(a.min()), "median": float(np.median(a)),
            "mean": float(a.mean()), "max": float(a.max()), "total": float(a.sum()),
        },
        "degree_computed": {
            "min": int(min(degree.values())),
            "median": float(np.median(list(degree.values()))),
            "mean": float(np.mean(list(degree.values()))),
            "max": int(max(degree.values())),
        },
    }


def infer_sample_name(input_path: Path) -> str | None:
    """Infer one of the four sample directory names from a skeleton filename."""
    name = input_path.stem.lower()
    if "darkgreen" in name or re.search(r"(^|[_-])dg([_-]|$)", name):
        return "DarkGreen"
    if "turquoise" in name or re.search(r"(^|[_-])t([_-]|$)", name):
        return "Turquoise"
    if "yellow" in name or re.search(r"(^|[_-])y([_-]|$)", name):
        return "Yellow"
    if re.search(r"(^|[_-])db([_-]|$)", name):
        return "DB"
    return None


def resolve_target_fill(args, input_path: Path):
    """Resolve fill fraction with explicit manual values taking precedence."""
    if args.target_fill is not None:
        value = float(args.target_fill)
        source = {"mode": "manual_cli", "argument": "--target-fill"}
    else:
        metadata_path = args.fill_metadata
        sample = args.sample
        if metadata_path is None:
            if sample is None:
                sample = infer_sample_name(input_path)
            if sample is None:
                raise ValueError(
                    "No --target-fill was supplied and the sample could not be inferred. "
                    "Use --sample, --fill-metadata, or --target-fill."
                )
            metadata_path = args.fill_metadata_root / sample / "analysis_metadata.json"
        metadata_path = metadata_path.expanduser().resolve()
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Fill-fraction metadata not found: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if "solid_volume_fraction" not in metadata:
            raise KeyError(f"solid_volume_fraction is absent from {metadata_path}")
        value = float(metadata["solid_volume_fraction"])
        source = {
            "mode": "analysis_metadata",
            "path": str(metadata_path),
            "sha256": sha256(metadata_path),
            "sample": sample,
            "json_key": "solid_volume_fraction",
        }
    if not np.isfinite(value) or not (0.0 < value < 1.0):
        raise ValueError(f"Resolved solid volume fraction must lie in (0, 1), got {value}")
    return value, source


def deterministic_shell_indices(flat_indices, shape_zyx, seed):
    """Return tied shell indices in reproducible, spatially mixed order."""
    flat_indices = np.asarray(flat_indices, dtype=np.int64)
    z, y, x = np.unravel_index(flat_indices, shape_zyx)
    # Integer spatial hash. Sorting by the hash distributes chosen voxels across
    # the shell rather than selecting one contiguous block from flattened order.
    h = (
        np.asarray(x, dtype=np.uint64) * np.uint64(73856093)
        ^ np.asarray(y, dtype=np.uint64) * np.uint64(19349663)
        ^ np.asarray(z, dtype=np.uint64) * np.uint64(83492791)
        ^ np.uint64(seed & 0xFFFFFFFF)
    )
    return flat_indices[np.argsort(h, kind="stable")]


def exact_fill_mask(distance_nm, target_fill, seed=0):
    """Create a binary mask with the nearest possible exact discrete fill.

    The core consists of all voxel centers strictly closer than the threshold.
    If many voxels share the threshold distance, only the number required to
    reach round(target_fill * N) is selected, using a deterministic spatial hash.
    """
    flat = np.asarray(distance_nm).ravel()
    total = flat.size
    target_count = int(np.clip(np.rint(target_fill * total), 1, total - 1))
    kth = target_count - 1
    threshold = float(np.partition(flat, kth)[kth])
    below = flat < threshold
    below_count = int(np.count_nonzero(below))
    needed = target_count - below_count
    tied = np.flatnonzero(flat == threshold)
    if needed < 0 or needed > tied.size:
        raise RuntimeError(
            f"Internal exact-fill selection error: needed={needed}, tied={tied.size}."
        )
    selected_tied = deterministic_shell_indices(tied, distance_nm.shape, seed)[:needed]
    mask_flat = below.copy()
    mask_flat[selected_tied] = True
    mask = mask_flat.reshape(distance_nm.shape)
    achieved = float(mask.mean())
    diagnostics = {
        "target_voxel_count_rounded": target_count,
        "selected_voxel_count": int(mask.sum()),
        "threshold_radius_nm": threshold,
        "strictly_inside_voxel_count": below_count,
        "tied_boundary_shell_voxel_count": int(tied.size),
        "selected_boundary_shell_voxel_count": int(needed),
        "selected_boundary_shell_fraction": float(needed / tied.size) if tied.size else 0.0,
        "discrete_fill_quantum": float(1.0 / total),
    }
    return mask, threshold, achieved, abs(achieved - target_fill), diagnostics


def choose_grid(points, bounds_arg, padding_nm, voxel_nm, max_voxels):
    xyz = np.vstack(list(points.values()))
    if bounds_arg is None:
        lower = xyz.min(axis=0) - padding_nm
        upper = xyz.max(axis=0) + padding_nm
        mode = "automatic_skeleton_bounds_plus_padding"
    else:
        xmin, xmax, ymin, ymax, zmin, zmax = bounds_arg
        lower = np.array([xmin, ymin, zmin], float)
        upper = np.array([xmax, ymax, zmax], float)
        mode = "explicit"
    if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)) or np.any(upper <= lower):
        raise ValueError(f"Invalid bounds: lower={lower}, upper={upper}")
    shape_xyz = np.maximum(1, np.ceil((upper - lower) / voxel_nm).astype(int))
    upper_actual = lower + shape_xyz * voxel_nm
    voxels = int(np.prod(shape_xyz, dtype=np.int64))
    if voxels > max_voxels:
        gib = voxels * 9 / 1024**3
        raise MemoryError(
            f"Requested grid {tuple(shape_xyz)} has {voxels:,} voxels. Distance transform plus mask "
            f"may require roughly {gib:.1f} GiB. Increase --voxel-nm or --max-voxels intentionally."
        )
    return lower, upper_actual, shape_xyz, mode


def mark_centerline(points, segments, origin_xyz, shape_xyz, voxel_nm, step_fraction):
    # Internal array order z,y,x. Sampling denser than one voxel prevents gaps.
    center = np.zeros(tuple(shape_xyz[::-1]), dtype=bool)
    max_step = voxel_nm * step_fraction
    if max_step <= 0:
        raise ValueError("centerline-step-fraction must be positive")
    sampled_count = 0
    clipped_count = 0

    def mark(xyz):
        nonlocal sampled_count, clipped_count
        idx_xyz = np.floor((xyz - origin_xyz) / voxel_nm).astype(np.int64)
        valid = np.all((idx_xyz >= 0) & (idx_xyz < shape_xyz), axis=1)
        sampled_count += len(idx_xyz)
        clipped_count += int((~valid).sum())
        idx = idx_xyz[valid]
        if len(idx):
            center[idx[:, 2], idx[:, 1], idx[:, 0]] = True

    for seg in segments:
        poly = np.vstack([points[p] for p in seg.point_ids])
        for p0, p1 in zip(poly[:-1], poly[1:]):
            length = float(np.linalg.norm(p1 - p0))
            n = max(1, int(math.ceil(length / max_step)))
            t = np.linspace(0.0, 1.0, n + 1)
            mark(p0[None, :] + t[:, None] * (p1 - p0)[None, :])
    if not center.any():
        raise ValueError("No centerline voxels fell inside the selected simulation bounds.")
    return center, sampled_count, clipped_count


def solve_radius(distance_nm, target_fill, rmin, rmax, fill_tol, radius_tol, max_iter):
    finite_max = float(distance_nm.max())
    if rmax is None:
        # The largest distance in the field always brackets every attainable
        # fill fraction up to 1. Using index counts here would be dimensionally
        # wrong because radius is measured in nm.
        rmax = finite_max
    lo = max(0.0, float(rmin))
    hi = min(float(rmax), finite_max)
    f_lo = float(np.mean(distance_nm <= lo))
    f_hi = float(np.mean(distance_nm <= hi))
    while f_hi < target_fill and hi < finite_max:
        hi = min(finite_max, max(hi * 1.5, hi + 1.0))
        f_hi = float(np.mean(distance_nm <= hi))
    if target_fill < f_lo - fill_tol:
        raise ValueError(f"Target fill {target_fill} is below centerline/min-radius fill {f_lo}.")
    if target_fill > f_hi + fill_tol:
        raise ValueError(f"Target fill {target_fill} cannot be reached by radius <= {hi:.3f} nm; maximum is {f_hi:.6f}.")

    history = []
    endpoint_candidates = [
        (lo, f_lo, abs(f_lo - target_fill)),
        (hi, f_hi, abs(f_hi - target_fill)),
    ]
    best = min(endpoint_candidates, key=lambda item: item[2])
    for iteration in range(max_iter):
        mid = 0.5 * (lo + hi)
        fill = float(np.mean(distance_nm <= mid))
        err = abs(fill - target_fill)
        history.append({"iteration": iteration + 1, "radius_nm": mid, "fill_fraction": fill, "absolute_error": err})
        if err < best[2]:
            best = (mid, fill, err)
        if err <= fill_tol or (hi - lo) <= radius_tol:
            break
        if fill < target_fill:
            lo = mid
        else:
            hi = mid
    radius, fill, err = best
    if err > fill_tol:
        raise ValueError(
            f"No uniform-radius binary voxelization reached target fill {target_fill:.6f} "
            f"within tolerance {fill_tol:.6g}. Best was {fill:.6f} at radius "
            f"{radius:.4f} nm (error {err:.6g}). Use a finer --voxel-nm, relax "
            f"--fill-tolerance, or use the reported nearest attainable fill."
        )
    return radius, fill, err, history


def surface_area_voxel_faces(mask, voxel_nm):
    # Counts solid/void face transitions plus solid faces at box boundaries.
    faces = 0
    for axis in range(3):
        faces += int(np.count_nonzero(np.diff(mask.astype(np.int8), axis=axis)))
        faces += int(np.count_nonzero(np.take(mask, 0, axis=axis)))
        faces += int(np.count_nonzero(np.take(mask, -1, axis=axis)))
    return faces * voxel_nm**2


def save_preview(mask, output, dpi):
    projections = [mask.max(axis=0), mask.max(axis=1), mask.max(axis=2)]
    slices = [mask[mask.shape[0] // 2], mask[:, mask.shape[1] // 2, :], mask[:, :, mask.shape[2] // 2]]
    titles = ["XY max projection", "XZ max projection", "YZ max projection",
              "XY center slice", "XZ center slice", "YZ center slice"]
    images = projections + slices
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    for ax, image, title in zip(axes.flat, images, titles):
        ax.imshow(image, cmap="gray", origin="lower", interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Voxelized skeleton-derived strut network")
    fig.savefig(output, dpi=dpi, facecolor="white")
    plt.close(fig)


def main() -> int:
    args = parser().parse_args()
    input_path = args.input_xlsx.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    target_fill, fill_source = resolve_target_fill(args, input_path)
    if args.voxel_nm <= 0 or args.padding_nm < 0:
        raise ValueError("--voxel-nm must be positive and --padding-nm nonnegative.")
    output = args.output_dir.expanduser().resolve() if args.output_dir else input_path.parent / f"{input_path.stem}_ff{target_fill:.4f}_v{args.voxel_nm:g}nm"
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    print(f"Loading {input_path}")
    nodes, points, segments = load_workbook_skeleton(input_path)
    validation = validate_skeleton(nodes, points, segments)
    print(f"Loaded {len(nodes):,} nodes, {len(points):,} points, {len(segments):,} segments")

    origin, upper, shape_xyz, bounds_mode = choose_grid(
        points, args.bounds_nm, args.padding_nm, args.voxel_nm, args.max_voxels
    )
    print(f"Grid xyz: {tuple(int(x) for x in shape_xyz)} = {int(np.prod(shape_xyz)):,} voxels")
    centerline, sample_count, clipped_count = mark_centerline(
        points, segments, origin, shape_xyz, args.voxel_nm, args.centerline_step_fraction
    )
    # EDT input is True away from centerline, so result is distance to centerline.
    print("Computing Euclidean distance field...")
    distance_nm = ndimage.distance_transform_edt(~centerline, sampling=(args.voxel_nm,) * 3)
    if args.fill_mode == "exact":
        solid, radius, achieved, error, shell_diagnostics = exact_fill_mask(
            distance_nm, target_fill, seed=args.shell_seed
        )
        # Retain a strict-radius search history for diagnostics only. It is not
        # required to reach the target because exact mode resolves tied shells.
        try:
            _, _, _, history = solve_radius(
                distance_nm, target_fill, args.radius_min_nm, args.radius_max_nm,
                max(args.fill_tolerance, 0.02), args.radius_tolerance_nm, args.max_iterations,
            )
        except ValueError:
            history = []
        construction = "uniform-radius core plus deterministic partial tied boundary shell"
    else:
        radius, achieved, error, history = solve_radius(
            distance_nm, target_fill, args.radius_min_nm, args.radius_max_nm,
            args.fill_tolerance, args.radius_tolerance_nm, args.max_iterations,
        )
        solid = distance_nm <= radius
        shell_diagnostics = None
        construction = "strict uniform-radius threshold"
    export_mask = ~solid if args.invert else solid
    print(
        f"Resolved target fill: {target_fill:.8f} ({fill_source['mode']})\n"
        f"Boundary radius: {radius:.4f} nm; achieved solid fill: {achieved:.8f}; "
        f"absolute error: {error:.3g}; mode: {args.fill_mode}"
    )

    if not args.no_tiff:
        tifffile.imwrite(
            output / "network.tif", (export_mask.astype(np.uint8) * 255),
            photometric="minisblack", compression="zlib",
            metadata={"axes": "ZYX", "unit": "nm", "spacing": args.voxel_nm},
        )
    if not args.no_npz:
        np.savez_compressed(
            output / "network.npz",
            mask=export_mask.astype(np.uint8),
            solid_mask=solid.astype(np.uint8),
            voxel_size_nm_xyz=np.array([args.voxel_nm] * 3),
            origin_nm_xyz=origin,
            bounds_nm_xyz=np.vstack([origin, upper]),
            axis_order=np.array("zyx"),
            solid_value=np.array(0 if args.invert else 1),
        )

    # Compact node/edge exports are useful for independent checking and later meshing.
    with (output / "nodes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["node_id", "x_nm", "y_nm", "z_nm", "coordination_reported"])
        for nid in sorted(nodes):
            n = nodes[nid]; w.writerow([nid, *n.xyz_nm.tolist(), n.coordination_reported])
    with (output / "segments.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["segment_id", "node1", "node2", "point_ids"])
        for s in segments: w.writerow([s.segment_id, s.node1, s.node2, ",".join(map(str, s.point_ids))])

    with (output / "radius_search.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["iteration", "radius_nm", "fill_fraction", "absolute_error"])
        w.writeheader(); w.writerows(history)

    save_preview(solid, output / "preview.png", args.preview_dpi)
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    if history:
        ax.plot([h["radius_nm"] for h in history], [h["fill_fraction"] for h in history], "o-", label="Strict radius samples")
    ax.scatter([radius], [achieved], color="tab:red", zorder=5, label=f"Exported ({args.fill_mode})")
    ax.axhline(target_fill, color="black", ls="--", label="Target")
    ax.set(xlabel="Uniform strut radius (nm)", ylabel="Voxelized solid fill fraction", title="Radius search")
    ax.grid(alpha=0.25); ax.legend(frameon=False)
    fig.savefig(output / "radius_search.png", dpi=args.preview_dpi, facecolor="white"); plt.close(fig)

    metadata = {
        "input": {"path": str(input_path), "sha256": sha256(input_path), "workbook_sheets": ["Nodes", "Points", "Segments"]},
        "representation": {
            "description": "Capsule-like strut network from Euclidean distance to a densely sampled centerline.",
            "node_junction_model": "Overlapping strut capsules merge automatically; no separate oversized node spheres.",
            "fill_construction": construction,
            "fill_mode": args.fill_mode,
            "boundary_radius_nm": radius,
            "nominal_diameter_nm": 2 * radius,
            "target_solid_fill_fraction": target_fill,
            "target_fill_source": fill_source,
            "achieved_solid_fill_fraction": achieved,
            "absolute_fill_error": error,
            "fill_fraction_denominator": "all voxels in the selected simulation bounds",
        },
        "grid": {
            "array_axis_order": "zyx",
            "shape_zyx": list(map(int, solid.shape)),
            "shape_xyz": list(map(int, shape_xyz)),
            "voxel_size_nm_xyz": [args.voxel_nm] * 3,
            "origin_nm_xyz": origin.tolist(),
            "upper_bound_nm_xyz": upper.tolist(),
            "physical_size_nm_xyz": (upper - origin).tolist(),
            "bounds_mode": bounds_mode,
            "padding_nm": args.padding_nm if args.bounds_nm is None else None,
            "solid_voxel_count": int(solid.sum()),
            "total_voxel_count": int(solid.size),
            "export_inverted": bool(args.invert),
            "export_solid_value": 0 if args.invert else 1,
        },
        "skeleton_validation": validation,
        "voxelization_diagnostics": {
            "centerline_voxel_count": int(centerline.sum()),
            "sampled_centerline_point_count_before_deduplication": sample_count,
            "sampled_points_outside_bounds": clipped_count,
            "centerline_step_fraction_of_voxel": args.centerline_step_fraction,
            "binary_connected_component_count_26_neighbor": int(ndimage.label(solid, structure=np.ones((3, 3, 3), dtype=np.uint8))[1]),
            "voxel_face_surface_area_nm2": float(surface_area_voxel_faces(solid, args.voxel_nm)),
        },
        "search": {
            "radius_min_nm": args.radius_min_nm,
            "radius_max_nm_requested": args.radius_max_nm,
            "fill_tolerance": args.fill_tolerance,
            "radius_tolerance_nm": args.radius_tolerance_nm,
            "iterations": len(history),
            "exact_shell_diagnostics": shell_diagnostics,
            "shell_seed": args.shell_seed if args.fill_mode == "exact" else None,
        },
        "runtime_seconds": time.time() - started,
        "software": {"python": sys.version.split()[0], "numpy": np.__version__},
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Outputs written to: {output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
