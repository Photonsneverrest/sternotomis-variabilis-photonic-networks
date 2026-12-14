#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Periodic point-pattern structural analysis of SHU4000 configurations.

Modes
  probe-env  : report package versions and what freud exposes (no data read, nothing written)
  self-test  : synthetic regression tests (nothing written)
  dry-run    : resolve inputs, estimate memory, print plan (nothing written)
  validate   : parse + hash + geometry checks; writes metadata.json, validation_report.json, SHA256 inventory
  analyze    : validate, then full analysis; writes CSV / PNG / PDF / JSON / SHA256 inventory

Conventions (also written to metadata.json)
  * Orthogonal box, origin 0, basis rows = box vectors; centres wrapped to [0, L) per axis.
  * Distances / vectors: minimum image for the actual orthogonal basis.
  * Bond vectors point FROM the central particle TO the neighbour.
  * Bond angles: unordered neighbour pairs {j,k} of one central particle, degrees in [0, 180].
  * Neighbour definitions are never renamed or mixed:
      knn<K>        : K nearest periodic neighbours (directed, not symmetrised)
      cutoff_<c>a   : all periodic neighbours with d < c*a, a=(V/N)^(1/3) (symmetric)
      delaunay      : edges of the periodic 3D Delaunay triangulation (scipy.spatial.Delaunay on a
                      ghost-padded tiling, verified by a circumsphere-containment test, symmetric)
      voronoi_freud : face-sharing neighbours from freud.locality.Voronoi (only if freud works)
Periodic boundary conditions: each configuration is one supercell repeated in x, y and z. All quantities
use this. --pbc-check on (default) also proves it per configuration: the supercell origin is moved by a
random vector and everything is recomputed; neighbours, distances and cell volumes must not change.
For comparison only, pbc_open_* gives the WRONG values obtained if the box were an isolated cluster.
The primary data never get modified; output goes only to a new timestamped directory.
"""
import argparse, csv, hashlib, json, math, os, platform, sys, tempfile, time, traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

SCRIPT_VERSION = "1.1.0"
OUTPUT_GUARD = "08_STRUCTURAL_POINT_ANALYSIS"


# ----------------------------------------------------------------------------- utilities
def sha256_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pkg_versions():
    out = {"python": sys.version.replace("\n", " "), "platform": platform.platform()}
    for m in ("numpy", "scipy", "matplotlib", "freud", "pandas"):
        try:
            mod = __import__(m)
            out[m] = getattr(mod, "__version__", "unknown")
        except Exception:
            out[m] = None
    return out


def min_image(dv, L):
    return dv - L * np.round(dv / L)


def parse_config_list(s):
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


# ----------------------------------------------------------------------------- parsing / validation
def parse_coordinates(path, expected_n=4000):
    """Same semantics as read_centres() in prepare_shu_multicolour_campaign.py, with N configurable
    and extra reporting. Format: line0 = dimension (3); lines 1-3 = basis rows; lines 4.. = centres
    (first three columns used; a 4th column is reported)."""
    raw_lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    lines = [l.strip() for l in raw_lines if l.strip()]
    if not lines:
        raise ValueError(f"{path}: empty coordinate file")
    if int(lines[0].split()[0]) != 3:
        raise ValueError(f"{path}: expected dimension 3")
    rows = [l.split() for l in lines]
    if any(len(r) < 3 for r in rows[1:]):
        raise ValueError(f"{path}: line with fewer than 3 columns")
    basis = np.array([[float(v) for v in rows[i][:3]] for i in range(1, 4)])
    pts = np.array([[float(v) for v in r[:3]] for r in rows[4:]])
    col4 = np.array([float(r[3]) if len(r) > 3 else 0.0 for r in rows[4:]])
    if pts.shape != (expected_n, 3):
        raise ValueError(f"{path}: expected {expected_n}x3 centres, found {pts.shape}")
    if not np.all(np.isfinite(pts)) or not np.all(np.isfinite(basis)):
        raise ValueError(f"{path}: non-finite values")
    if not np.allclose(basis, np.diag(np.diag(basis)), rtol=1e-9, atol=1e-10):
        raise ValueError(f"{path}: non-orthogonal box rejected")
    L = np.diag(basis).astype(float)
    if np.any(L <= 0):
        raise ValueError(f"{path}: basis lengths must be positive")
    return {"basis": basis, "L": L, "raw": pts, "col4_max_abs": float(np.max(np.abs(col4))) if len(col4) else 0.0}


def wrap_points(raw, L):
    frac = (raw / L) % 1.0
    frac[frac >= 1.0] = 0.0
    w = frac * L
    w[w >= L] = 0.0  # guards rounding to exactly L (scipy periodic trees need [0, L))
    return w


def resolve_coordinate_file(cfg, rows, coord_dir):
    row = rows.get(cfg)
    if row is None:
        raise KeyError(f"config {cfg} not in coordinate CSV")
    p = Path(row["Path"])
    if coord_dir is not None:
        hits = sorted(Path(coord_dir).glob(f"*Success__{cfg:04d}.txt"))
        if len(hits) != 1:
            raise FileNotFoundError(f"{coord_dir}: expected exactly one *Success__{cfg:04d}.txt, found {len(hits)}")
        p = hits[0]
    return p, row["SHA256"].strip().lower()


def load_coordinate_rows(csv_path):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        return {int(r["Config"]): r for r in csv.DictReader(f)}


def estimate_tiling_memory(n, L, pad):
    """Heuristic (NOT measured): ~2 KiB per tiled point (Qhull working memory dominates)."""
    n_tiled = n * float(np.prod(1.0 + 2.0 * pad / L))
    return {"n_tiled_points_est": int(n_tiled), "est_gib": n_tiled * 2048 / 2 ** 30,
            "rule": "n_tiled = N*prod(1+2*pad/L); 2048 B per tiled point, heuristic upper-ish bound"}


def validate_config(cfg, path, expected_hash, args):
    t0 = time.perf_counter()
    rep = {"config": cfg, "path": str(path)}
    digest = sha256_file(path)
    rep["sha256_computed"] = digest
    rep["sha256_expected"] = expected_hash
    rep["sha256_match"] = digest.lower() == expected_hash.lower()
    if not rep["sha256_match"]:
        raise ValueError(f"cfg {cfg}: SHA256 mismatch for {path}")
    d = parse_coordinates(path, args.n)
    L, raw = d["L"], d["raw"]
    pts = wrap_points(raw, L)
    V = float(np.prod(L))
    a = (V / args.n) ** (1 / 3)
    R0 = (3 * args.phi * V / (4 * math.pi * args.n)) ** (1 / 3)
    from scipy.spatial import cKDTree
    tree = cKDTree(pts, boxsize=L)
    dd, ii = tree.query(pts, k=2)
    if not np.array_equal(ii[:, 0], np.arange(args.n)):
        raise ValueError(f"cfg {cfg}: coincident centres (self not first neighbour)")
    dmin = float(dd[:, 1].min())
    if dmin <= 0:
        raise ValueError(f"cfg {cfg}: zero-distance duplicate centres")
    vec = min_image(pts[ii[:, 1]] - pts, L)
    if not np.allclose(np.linalg.norm(vec, axis=1), dd[:, 1], rtol=0, atol=1e-10):
        raise ValueError(f"cfg {cfg}: periodic KD-tree distance != minimum-image distance")
    rep.update({
        "n_centres": int(args.n), "basis": d["basis"].tolist(), "L_source_units": L.tolist(),
        "orthogonal": True, "volume": V, "mean_spacing_a": a, "number_density": args.n / V,
        "nominal_phi": args.phi, "R0_source_units": R0, "R0_formula": "[3 phi det(B)/(4 pi N)]^(1/3)",
        "fourth_column_max_abs": d["col4_max_abs"],
        "raw_min": raw.min(0).tolist(), "raw_max": raw.max(0).tolist(),
        "n_points_outside_0_L_before_wrap": int(np.sum(np.any((raw < 0) | (raw >= L), axis=1))),
        "wrapped_min": pts.min(0).tolist(), "wrapped_max": pts.max(0).tolist(),
        "min_nn_distance": dmin, "min_nn_over_2R0": dmin / (2 * R0),
        "tiling_memory": estimate_tiling_memory(args.n, L, args.pad_a * a),
        "units_note": "source units; physical = source * scale_um_per_source_unit of the colour case",
        "seconds": time.perf_counter() - t0})
    return rep, pts, L, tree, a, R0


# ----------------------------------------------------------------------------- neighbour definitions
def csr_from_directed(i, j, n):
    order = np.lexsort((j, i))
    i, j = i[order], j[order]
    indptr = np.zeros(n + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.bincount(i, minlength=n))
    return indptr, j.astype(np.int64)


def check_adjacency(indptr, idx, n, symmetric):
    i = np.repeat(np.arange(n), np.diff(indptr))
    out = {"self_bonds": int(np.sum(i == idx))}
    key = i.astype(np.int64) * n + idx
    out["duplicate_bonds"] = int(len(key) - len(np.unique(key)))
    if symmetric:
        rev = idx.astype(np.int64) * n + i
        out["asymmetric_bonds"] = int(len(key) - np.isin(rev, key).sum())
    return out


def knn_adjacency(tree, pts, k):
    d, idx = tree.query(pts, k=k + 1)
    n = len(pts)
    if not np.array_equal(idx[:, 0], np.arange(n)):
        raise ValueError("kNN: self is not first column (coincident points?)")
    idx = idx[:, 1:]
    i = np.repeat(np.arange(n), k)
    return csr_from_directed(i, idx.ravel(), n), d[:, 1:]


def cutoff_adjacency(tree, n, r):
    pairs = tree.query_pairs(r, output_type="ndarray")
    i = np.concatenate([pairs[:, 0], pairs[:, 1]])
    j = np.concatenate([pairs[:, 1], pairs[:, 0]])
    return csr_from_directed(i, j, n)


def periodic_delaunay(pts, L, pad_a, a, max_mem_gib, max_iter=6):
    """Periodic 3D Delaunay edges via ghost-padded scipy.spatial.Delaunay.
    Rigour: only simplices touching a primary vertex are kept; each must have its circumsphere
    entirely inside the padded block [-pad, L+pad]. Then each is empty of all periodic images
    (images outside the block lie outside the sphere), and every primary star is closed, so the
    star equals the true periodic Delaunay star (generic position). Otherwise pad grows x1.5."""
    from scipy.spatial import Delaunay, ConvexHull
    n = len(pts)
    pad = pad_a * a
    log = []
    for it in range(max_iter):
        if pad >= L.min():
            raise RuntimeError(f"padding {pad:.3g} >= smallest box length {L.min():.3g}; refusing")
        mem = estimate_tiling_memory(n, L, pad)
        if mem["est_gib"] > max_mem_gib:
            raise MemoryError(f"estimated tiling memory {mem['est_gib']:.2f} GiB > limit {max_mem_gib} GiB")
        P, src = [pts], [np.arange(n)]
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                for sz in (-1, 0, 1):
                    if sx == sy == sz == 0:
                        continue
                    img = pts + np.array([sx, sy, sz]) * L
                    m = np.all((img >= -pad) & (img < L + pad), axis=1)
                    P.append(img[m]); src.append(np.nonzero(m)[0])
        P = np.vstack(P); src = np.concatenate(src)
        t0 = time.perf_counter()
        tri = Delaunay(P)
        t_tri = time.perf_counter() - t0
        simp = tri.simplices
        S = simp[(simp < n).any(axis=1)]
        A = P[S[:, 0]]
        M = P[S[:, 1:]] - A[:, None, :]
        rhs = 0.5 * np.einsum("tij,tij->ti", M, M)
        try:
            c_rel = np.linalg.solve(M, rhs[..., None])[..., 0]
        except np.linalg.LinAlgError:
            log.append({"pad": pad, "result": "singular simplex"}); pad *= 1.5; continue
        centre = A + c_rel
        R = np.linalg.norm(c_rel, axis=1)
        ok = np.all((centre - R[:, None] >= -pad) & (centre + R[:, None] <= L + pad), axis=1)
        log.append({"pad": pad, "n_tiled": int(len(P)), "n_simplices_touching": int(len(S)),
                    "n_violating": int((~ok).sum()), "max_circumradius_over_a": float(R[ok].max() / a) if ok.any() else None,
                    "qhull_seconds": t_tri})
        if ok.all():
            break
        pad *= 1.5
    else:
        raise RuntimeError(f"Delaunay containment test failed after {max_iter} paddings: {log}")

    # directed edges from every primary vertex (each primary star is complete)
    da, db = [], []
    for p in range(4):
        for q in range(4):
            if p != q:
                m = S[:, p] < n
                da.append(S[m, p]); db.append(S[m, q])
    da = np.concatenate(da); db = np.concatenate(db)
    key = np.unique(da.astype(np.int64) * len(P) + db)
    ea, eb = key // len(P), key % len(P)
    ej = src[eb]
    vec_tiled = P[eb] - P[ea]
    vec_mi = min_image(pts[ej] - pts[ea], L)
    img_mismatch = int(np.sum(np.max(np.abs(vec_tiled - vec_mi), axis=1) > 1e-9))
    self_edges = int(np.sum(ej == ea))
    k2 = ea * n + ej
    multi_image = int(len(k2) - len(np.unique(k2)))
    indptr, idx = csr_from_directed(ea, ej, n)
    # unique star incidence for Euler check and Voronoi cells
    inc_v, inc_s = [], []
    for p in range(4):
        m = S[:, p] < n
        inc_v.append(S[m, p]); inc_s.append(np.nonzero(m)[0])
    inc_v = np.concatenate(inc_v); inc_s = np.concatenate(inc_s)
    tets_per_vertex = np.bincount(inc_v, minlength=n)
    T = tets_per_vertex.sum() / 4.0
    E = len(idx) / 2.0
    order = np.argsort(inc_v, kind="stable")
    inc_v, inc_s = inc_v[order], inc_s[order]
    bounds = np.searchsorted(inc_v, np.arange(n + 1))
    vols = np.empty(n)
    for v in range(n):
        vols[v] = ConvexHull(centre[inc_s[bounds[v]:bounds[v + 1]]]).volume
    info = {"method": "scipy.spatial.Delaunay on ghost-padded tiling + circumsphere containment test",
            "pad_final_source_units": pad, "pad_final_over_a": pad / a, "padding_iterations": log,
            "image_vector_mismatch_edges": img_mismatch, "self_edges": self_edges,
            "multi_image_pairs": multi_image, "n_tetrahedra_periodic": float(T),
            "n_edges_periodic": float(E), "n_vertices": n,
            "euler_E_minus_V_minus_T": float(E - n - T), "euler_expected": 0.0,
            "voronoi_volume_sum_over_box": float(vols.sum() / np.prod(L)),
            "voronoi_volume_method": "convex hull of circumcentres of the Delaunay star of each vertex",
            "mean_tets_per_vertex": float(tets_per_vertex.mean())}
    return (indptr, idx), vols, info


def pbc_check(pts, L, a, adj, vols, kd, pad_a, max_mem_gib, seed):
    """Origin-shift invariance of the periodic results, plus an open-boundary comparison."""
    from scipy.spatial import Delaunay, cKDTree
    n, k = len(pts), kd.shape[1]
    ip, ix = adj
    shift = np.random.default_rng(seed).random(3) * L
    q = wrap_points(pts + shift, L)
    (ip2, ix2), vols2, _info = periodic_delaunay(q, L, pad_a, a, max_mem_gib)
    i1 = np.repeat(np.arange(n), np.diff(ip)); i2 = np.repeat(np.arange(n), np.diff(ip2))
    n_changed = len(np.setxor1d(i1 * n + ix, i2 * n + ix2))
    _adj, kd2 = knn_adjacency(cKDTree(q, boxsize=L), q, k)
    # bonds whose minimum-image vector differs from the plain coordinate difference cross a box face
    raw = pts[ix] - pts[i1]
    crossing = np.any(np.abs(raw - min_image(raw, L)) > 1e-9, axis=1)
    # centres near a face must look like interior centres if periodicity is handled correctly
    near = np.min(np.minimum(pts, L - pts), axis=1) < 1.5 * a
    cn = np.diff(ip)
    # open boundaries: no images at all (comparison only, not used anywhere else)
    oip, _oix = Delaunay(pts).vertex_neighbor_vertices
    ocn = np.diff(oip)
    okd = cKDTree(pts).query(pts, k=k + 1)[0][:, 1:]
    info = {"origin_shift_source_units": shift.tolist(), "seed": int(seed),
            "directed_delaunay_bonds_changed_by_shift": int(n_changed),
            "max_abs_knn_distance_change_over_a": float(np.abs(kd2 - kd).max() / a),
            "max_abs_cell_volume_change_over_mean": float(np.abs(vols2 - vols).max() * n / np.prod(L))}
    info["passed"] = bool(n_changed == 0 and info["max_abs_knn_distance_change_over_a"] < 1e-9
                          and info["max_abs_cell_volume_change_over_mean"] < 1e-7)
    S = {"pbc_frac_delaunay_bonds_crossing_box": float(crossing.mean()),
         "pbc_frac_centres_near_face": float(near.mean()),
         "pbc_cn_delaunay_near_face_mean": float(cn[near].mean()),
         "pbc_cn_delaunay_interior_mean": float(cn[~near].mean()) if (~near).any() else float("nan"),
         "pbc_open_cn_delaunay_mean": float(ocn.mean()),
         f"pbc_open_nn{k}_mean_a": float(okd[:, -1].mean() / a)}
    return info, S


def bond_geometry(indptr, idx, pts, L):
    n = len(indptr) - 1
    i = np.repeat(np.arange(n), np.diff(indptr))
    vec = min_image(pts[idx] - pts[i], L)  # central -> neighbour
    return vec, np.linalg.norm(vec, axis=1)


def bond_angles_deg(indptr, vec):
    counts = np.diff(indptr)
    unit = vec / np.linalg.norm(vec, axis=1)[:, None]
    out = []
    for c in np.unique(counts):
        if c < 2:
            continue
        ids = np.nonzero(counts == c)[0]
        ix = indptr[ids][:, None] + np.arange(c)[None, :]
        u = unit[ix]
        G = np.einsum("mik,mjk->mij", u, u)
        iu, ju = np.triu_indices(c, 1)
        out.append(np.degrees(np.arccos(np.clip(G[:, iu, ju], -1.0, 1.0))).ravel())
    return np.concatenate(out) if out else np.empty(0)


# ----------------------------------------------------------------------------- freud (advisory, untested in author sandbox)
def freud_probe():
    try:
        import freud
        names = [x for x in dir(freud.locality) if not x.startswith("_")]
        return {"available": True, "version": freud.__version__, "locality_names": names,
                "has_Voronoi": "Voronoi" in names, "has_AABBQuery": "AABBQuery" in names,
                "delaunay_like_names": [x for x in names if "elaunay" in x],
                "note": "freud computes in float32 internally"}
    except Exception as e:
        return {"available": False, "error": repr(e)}


def freud_neighbours(pts, L, k):
    """Returns dict with knn distances (N,k) and Voronoi pairs/volumes, or {'error': ...}."""
    out = {}
    try:
        import freud
        box = freud.box.Box(Lx=float(L[0]), Ly=float(L[1]), Lz=float(L[2]))
        p = np.asarray(box.wrap(pts - 0.5 * L), dtype=np.float32)
        q = freud.locality.AABBQuery(box, p)
        nl = q.query(p, {"num_neighbors": k, "exclude_ii": True}).toNeighborList()
        o = np.lexsort((nl.distances, nl.query_point_indices))
        out["knn_distances"] = np.asarray(nl.distances)[o].reshape(len(pts), k)
        v = freud.locality.Voronoi()
        v.compute((box, p))
        nl2 = v.nlist
        qi, pi, w = np.asarray(nl2.query_point_indices), np.asarray(nl2.point_indices), np.asarray(nl2.weights)
        out["vor_i"], out["vor_j"], out["vor_w"] = qi, pi, w
        out["vor_volumes"] = np.asarray(v.volumes)
    except Exception as e:
        out["error"] = repr(e) + " | " + traceback.format_exc(limit=2)
    return out


def freud_crosscheck(fr, knn_d, dela_adj, dela_vols, n, a):
    if "error" in fr:
        return {"status": "freud call failed", "error": fr["error"]}
    rep = {"status": "ok", "knn_max_abs_diff": float(np.max(np.abs(fr["knn_distances"] - knn_d[:, :fr["knn_distances"].shape[1]])))}
    m = (fr["vor_i"] != fr["vor_j"])
    pairs = {(int(min(i, j)), int(max(i, j))): float(w) for i, j, w in zip(fr["vor_i"][m], fr["vor_j"][m], fr["vor_w"][m])}
    indptr, idx = dela_adj
    ii = np.repeat(np.arange(n), np.diff(indptr))
    dpairs = set(zip(np.minimum(ii, idx).tolist(), np.maximum(ii, idx).tolist()))
    only_f = set(pairs) - dpairs
    only_d = dpairs - set(pairs)
    rep.update({"n_pairs_freud_voronoi": len(pairs), "n_pairs_delaunay": len(dpairs),
                "n_only_freud": len(only_f), "n_only_delaunay": len(only_d),
                "max_face_weight_of_only_freud": max([pairs[p] for p in only_f], default=None),
                "volume_max_abs_diff": float(np.max(np.abs(fr["vor_volumes"] - dela_vols))),
                "volume_sum_over_box_freud": None})
    return rep


# ----------------------------------------------------------------------------- histograms
def hist_record(x, edges):
    x = np.asarray(x, dtype=float)
    counts, _ = np.histogram(x, bins=edges)
    return {"edges": edges, "counts": counts, "total": int(len(x)),
            "under": int(np.sum(x < edges[0])), "over": int(np.sum(x > edges[-1])),
            "pdf": counts / (len(x) * np.diff(edges))}


def jsd_bits(c1, c2):
    p = c1 / c1.sum(); q = c2 / c2.sum(); m = 0.5 * (p + q)
    def kl(x, y):
        z = x > 0
        return float(np.sum(x[z] * np.log2(x[z] / y[z])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def analyse_config(cfg, pts, L, tree, a, R0, args, want_angles, fr_mode):
    n = len(pts)
    t = {}
    H, S, info = {}, {}, {}
    de = np.arange(0, args.dist_max_a + 1e-12, args.dist_bin_a)
    # --- k nearest (periodic KD-tree, boxsize=L; never a dense N^2 matrix)
    t0 = time.perf_counter()
    kmax = args.k_max
    (kip, kidx), kd = knn_adjacency(tree, pts, kmax)
    t["knn"] = time.perf_counter() - t0
    for k in range(1, kmax + 1):
        H[("kth_distance_over_a", f"k={k}")] = hist_record(kd[:, k - 1] / a, de)
    S["nn1_mean_a"] = float(kd[:, 0].mean() / a); S["nn1_median_a"] = float(np.median(kd[:, 0]) / a)
    S["nn1_std_a"] = float(kd[:, 0].std(ddof=1) / a); S["nn1_min_a"] = float(kd[:, 0].min() / a)
    S["nn1_over_2R0_min"] = float(kd[:, 0].min() / (2 * R0))
    S["frac_nn1_below_2R0"] = float(np.mean(kd[:, 0] < 2 * R0))
    S["R0_over_a"] = R0 / a
    for k in (2, 6, 12):
        if k <= kmax:
            S[f"nn{k}_mean_a"] = float(kd[:, k - 1].mean() / a)
    # --- neighbour definitions
    defs = {}
    defs[f"knn{kmax}"] = {"adj": (kip, kidx), "symmetric": False,
                           "desc": f"{kmax} nearest periodic neighbours of each centre (directed)"}
    cip, cidx = cutoff_adjacency(tree, n, args.cutoff_a * a)
    cname = f"cutoff_{args.cutoff_a:.2f}a"
    defs[cname] = {"adj": (cip, cidx), "symmetric": True,
                   "desc": f"all periodic neighbours with d < {args.cutoff_a} a (a=(V/N)^(1/3)); arbitrary default, not a physical shell"}
    t0 = time.perf_counter()
    dadj, vols, dinfo = periodic_delaunay(pts, L, args.pad_a, a, args.max_memory_gib)
    t["delaunay"] = time.perf_counter() - t0
    info["delaunay"] = dinfo
    if dinfo["image_vector_mismatch_edges"] or dinfo["self_edges"] or dinfo["multi_image_pairs"]:
        raise RuntimeError(f"cfg {cfg}: Delaunay image/self/duplicate violation {dinfo}")
    if abs(dinfo["euler_E_minus_V_minus_T"]) > 1e-9:
        raise RuntimeError(f"cfg {cfg}: Euler relation failed {dinfo}")
    if abs(dinfo["voronoi_volume_sum_over_box"] - 1) > 1e-9:
        raise RuntimeError(f"cfg {cfg}: cell volumes do not tile box {dinfo}")
    defs["delaunay"] = {"adj": dadj, "symmetric": True,
                        "desc": "edges of the periodic 3D Delaunay triangulation (scipy tiled; = Voronoi face-sharing neighbours for generic points but not labelled so)"}
    # --- proof that the supercell periodicity is respected for this configuration
    if args.pbc_check == "on":
        t0 = time.perf_counter()
        info["pbc_check"], pbc_S = pbc_check(pts, L, a, dadj, vols, kd, args.pad_a, args.max_memory_gib, seed=1000 + cfg)
        t["pbc_check"] = time.perf_counter() - t0
        if not info["pbc_check"]["passed"]:
            raise RuntimeError(f"cfg {cfg}: results depend on the supercell origin {info['pbc_check']}")
        S.update(pbc_S)
    # --- freud cross-check / voronoi_freud
    info["freud"] = {"mode": fr_mode}
    if fr_mode != "off":
        fr = freud_neighbours(pts, L, kmax)
        info["freud"].update(freud_crosscheck(fr, kd, dadj, vols, n, a))
        if fr_mode == "require" and "error" in fr:
            raise RuntimeError("freud required but failed: " + fr["error"])
        if "error" not in fr:
            m = (fr["vor_i"] != fr["vor_j"]) & (fr["vor_w"] > 0)
            _a = fr["vor_i"][m].astype(np.int64); _b = fr["vor_j"][m].astype(np.int64)
            _k0 = np.unique(_a * n + _b)
            _k = np.unique(np.concatenate([_a * n + _b, _b * n + _a]))
            info["freud"]["voronoi_asymmetric_directed_bonds_repaired"] = int(len(_k) - len(_k0))
            vip, vidx = csr_from_directed(_k // n, _k % n, n)
            defs["voronoi_freud"] = {"adj": (vip, vidx), "symmetric": True,
                                     "desc": "face-sharing neighbours from freud.locality.Voronoi (positive face weight)"}
    # --- per-definition statistics
    angle_edges = np.arange(0, 180 + 1e-9, args.angle_bin_deg)
    for name, d in defs.items():
        ip, ix = d["adj"]
        chk = check_adjacency(ip, ix, n, d["symmetric"])
        info[f"adjacency_check_{name}"] = chk
        if chk["self_bonds"] or chk["duplicate_bonds"] or chk.get("asymmetric_bonds", 0):
            raise RuntimeError(f"cfg {cfg}: {name} adjacency invalid {chk}")
        vec, dist = bond_geometry(ip, ix, pts, L)
        if dist.max() >= 0.5 * L.min():
            raise RuntimeError(f"cfg {cfg}: {name} has bond >= L/2; minimum image ambiguous")
        cn = np.diff(ip)
        H[("coordination", name)] = hist_record(cn, np.arange(-0.5, max(cn.max(), 30) + 1.5, 1.0))
        H[("bond_length_over_a", name)] = hist_record(dist / a, de)
        S[f"cn_{name}_mean"] = float(cn.mean()); S[f"cn_{name}_std"] = float(cn.std(ddof=1))
        S[f"cn_{name}_min"] = float(cn.min()); S[f"cn_{name}_max"] = float(cn.max())
        S[f"bondlen_{name}_mean_a"] = float(dist.mean() / a)
        if name in want_angles or (name.startswith("knn") and "knn" in want_angles) or (name.startswith("cutoff") and "cutoff" in want_angles):
            ang = bond_angles_deg(ip, vec)
            if ang.min() < 0 or ang.max() > 180:
                raise RuntimeError("angle out of [0,180]")
            if len(ang) != int(np.sum(cn * (cn - 1) // 2)):
                raise RuntimeError("angle count != sum c(c-1)/2")
            H[("bond_angle_deg", name)] = hist_record(ang, angle_edges)
            S[f"angle_{name}_mean_deg"] = float(ang.mean()); S[f"angle_{name}_std_deg"] = float(ang.std(ddof=1))
    ve = np.arange(0, args.vol_max + 1e-12, args.vol_bin)
    vn = vols / (np.prod(L) / n)
    H[("cell_volume_over_mean", "delaunay_dual")] = hist_record(vn, ve)
    S["cellvol_mean"] = float(vn.mean()); S["cellvol_std"] = float(vn.std(ddof=1)); S["cellvol_cv"] = S["cellvol_std"] / S["cellvol_mean"]
    S["cellvol_min"] = float(vn.min()); S["cellvol_max"] = float(vn.max())
    S["delaunay_tets_per_vertex"] = dinfo["mean_tets_per_vertex"]
    S["delaunay_pad_over_a"] = dinfo["pad_final_over_a"]
    info["definitions"] = {k: v["desc"] for k, v in defs.items()}
    info["timing_seconds"] = t
    return H, S, info


# ----------------------------------------------------------------------------- output
def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def write_outputs(out, results, args, order):
    files = []
    quantities = sorted({k[0] for r in results.values() for k in r["H"]})
    ens_scalars = {}
    for q in quantities:
        quals = sorted({k[1] for r in results.values() for k in r["H"] if k[0] == q},
                       key=lambda s: (len(s), s))
        rows, erows, jrows = [], [], []
        for ql in quals:
            have = [c for c in order if (q, ql) in results[c]["H"]]
            if not have:
                continue
            ed = results[have[0]]["H"][(q, ql)]["edges"]
            lo, hi = ed[:-1], ed[1:]
            for c in have:
                h = results[c]["H"][(q, ql)]
                for b in range(len(lo)):
                    extra = ""
                    if q == "bond_angle_deg":
                        iso = 0.5 * (math.cos(math.radians(lo[b])) - math.cos(math.radians(hi[b])))
                        extra = (h["counts"][b] / h["total"]) / iso if iso > 0 else ""
                    rows.append([c, ql, lo[b], hi[b], int(h["counts"][b]), h["pdf"][b], extra, h["total"], h["under"], h["over"]])
            P = np.array([results[c]["H"][(q, ql)]["pdf"] for c in have])
            nn = len(have)
            sd = P.std(0, ddof=1) if nn > 1 else np.full(P.shape[1], np.nan)
            for b in range(len(lo)):
                erows.append([ql, lo[b], hi[b], P[:, b].mean(), sd[b], sd[b] / math.sqrt(nn) if nn > 1 else np.nan, P[:, b].min(), P[:, b].max(), nn])
            js = []
            for i1 in range(nn):
                for i2 in range(i1 + 1, nn):
                    v = jsd_bits(results[have[i1]]["H"][(q, ql)]["counts"].astype(float), results[have[i2]]["H"][(q, ql)]["counts"].astype(float))
                    js.append(v); jrows.append([q, ql, have[i1], have[i2], v])
            if js:
                ens_scalars[f"JSD_bits_{q}|{ql}"] = {"mean": float(np.mean(js)), "max": float(np.max(js)), "n_pairs": len(js)}
        pdf_name = {"coordination": "pdf = count / (N_centres * bin width), bin width 1 (== fraction)"}.get(q, "pdf = count / (N_samples * bin width); integral over range = 1 - overflow fraction")
        write_csv(out / f"hist_{q}.csv", ["qualifier", "config", "bin_left", "bin_right", "count", "pdf", "ratio_to_isotropic(angle only)", "n_samples", "n_below_range", "n_above_range"],
                  [[r[1], r[0]] + r[2:] for r in rows])
        write_csv(out / f"hist_{q}_ensemble.csv", ["qualifier", "bin_left", "bin_right", "pdf_mean", "pdf_std_ddof1", "pdf_sem", "pdf_min", "pdf_max", "n_configs"], erows)
        if jrows:
            write_csv(out / f"jsd_pairwise_{q}.csv", ["quantity", "qualifier", "config_a", "config_b", "jensen_shannon_divergence_bits"], jrows)
        files += [f"hist_{q}.csv", f"hist_{q}_ensemble.csv"]
    # scalars
    keys = sorted({k for r in results.values() for k in r["S"]})
    write_csv(out / "per_config_summary.csv", ["config"] + keys, [[c] + [results[c]["S"].get(k, "") for k in keys] for c in order])
    erows = []
    for k in keys:
        v = np.array([results[c]["S"][k] for c in order if k in results[c]["S"]], dtype=float)
        n = len(v)
        sd = v.std(ddof=1) if n > 1 else float("nan")
        erows.append([k, n, v.mean(), sd, sd / math.sqrt(n) if n > 1 else float("nan"), v.min(), v.max(), sd / v.mean() if n > 1 and v.mean() != 0 else float("nan")])
    write_csv(out / "ensemble_summary.csv", ["quantity", "n_configs", "mean", "std_ddof1_across_configs", "sem", "min", "max", "cv"], erows)
    (out / "ensemble_jsd_summary.json").write_text(json.dumps(ens_scalars, indent=2), encoding="utf-8")
    return files


def make_figures(out, results, order, a_label="a"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "axes.linewidth": 1.0, "savefig.dpi": 300, "pdf.fonttype": 42})
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    def band(ax, q, ql, color, label, step=False):
        have = [c for c in order if (q, ql) in results[c]["H"]]
        if not have:
            return
        ed = results[have[0]]["H"][(q, ql)]["edges"]; x = 0.5 * (ed[1:] + ed[:-1])
        P = np.array([results[c]["H"][(q, ql)]["pdf"] for c in have])
        for r in P:
            ax.plot(x, r, color=color, alpha=0.2, lw=0.8)
        m = P.mean(0)
        ax.plot(x, m, color=color, lw=2, label=f"{label} (mean of {len(have)})")
        if len(have) > 1:
            s = P.std(0, ddof=1); ax.fill_between(x, m - s, m + s, color=color, alpha=0.25, lw=0)

    def save(fig, name):
        fig.savefig(out / f"{name}.png"); fig.savefig(out / f"{name}.pdf"); plt.close(fig)

    R0a = np.mean([results[c]["S"]["R0_over_a"] for c in order])
    fig, ax = plt.subplots(figsize=(7, 4.6), constrained_layout=True)
    band(ax, "kth_distance_over_a", "k=1", cols[0], "1st neighbour")
    ax.axvline(2 * R0a, color="k", ls="--", lw=1, label=r"$2R_0/a$ (nominal sphere diameter)")
    ax.set(xlim=(0, 1.6), xlabel=r"nearest-neighbour distance $d_1/a$", ylabel=r"pdf ($a^{-1}$)"); ax.legend(frameon=False)
    save(fig, "fig_nn1_distance")
    ks = sorted({int(k[1][2:]) for r in results.values() for k in r["H"] if k[0] == "kth_distance_over_a"})
    fig, ax = plt.subplots(figsize=(7, 4.6), constrained_layout=True)
    for k in ks:
        band(ax, "kth_distance_over_a", f"k={k}", cols[(k - 1) % len(cols)], f"k={k}")
    ax.set(xlim=(0, 2.4), xlabel=r"$k$-th neighbour distance $d_k/a$", ylabel=r"pdf ($a^{-1}$)"); ax.legend(frameon=False, ncol=2, fontsize=7)
    save(fig, "fig_knn_distances")
    names = sorted({k[1] for r in results.values() for k in r["H"] if k[0] == "coordination"})
    fig, axs = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4), constrained_layout=True, squeeze=False)
    for ax, nm in zip(axs[0], names):
        have = [c for c in order if ("coordination", nm) in results[c]["H"]]
        ed = results[have[0]]["H"][("coordination", nm)]["edges"]; x = 0.5 * (ed[1:] + ed[:-1])
        P = np.array([results[c]["H"][("coordination", nm)]["pdf"] for c in have])
        sd = P.std(0, ddof=1) if len(have) > 1 else 0 * P[0]
        ax.bar(x, P.mean(0), width=0.9, yerr=sd, color=cols[0], alpha=0.8, capsize=2)
        nz = np.nonzero(P.sum(0) > 0)[0]; ax.set_xlim(x[nz[0]] - 1, x[nz[-1]] + 1)
        ax.set(xlabel="coordination number", ylabel="fraction of centres", title=nm)
    save(fig, "fig_coordination")
    names = sorted({k[1] for r in results.values() for k in r["H"] if k[0] == "bond_angle_deg"})
    if names:
        fig, axs = plt.subplots(1, len(names), figsize=(5 * len(names), 4), constrained_layout=True, squeeze=False)
        th = np.linspace(0.1, 179.9, 400)
        for ax, nm in zip(axs[0], names):
            band(ax, "bond_angle_deg", nm, cols[1], nm)
            ax.plot(th, 0.5 * np.sin(np.radians(th)) * np.pi / 180, "k--", lw=1, label="isotropic (random) reference")
            ax.set(xlim=(0, 180), xlabel=r"bond angle $\theta$ (deg)", ylabel="pdf (deg$^{-1}$)", title=nm); ax.legend(frameon=False, fontsize=8)
        save(fig, "fig_bond_angle")
    names = sorted({k[1] for r in results.values() for k in r["H"] if k[0] == "bond_length_over_a"})
    fig, ax = plt.subplots(figsize=(7, 4.6), constrained_layout=True)
    for i, nm in enumerate(names):
        band(ax, "bond_length_over_a", nm, cols[i % len(cols)], nm)
    ax.set(xlim=(0, 2.6), xlabel=r"bond length $d/a$ (directed bonds)", ylabel=r"pdf ($a^{-1}$)"); ax.legend(frameon=False, fontsize=8)
    save(fig, "fig_bond_length")
    fig, ax = plt.subplots(figsize=(7, 4.6), constrained_layout=True)
    band(ax, "cell_volume_over_mean", "delaunay_dual", cols[2], "Voronoi cell volume")
    ax.set(xlim=(0, 3), xlabel=r"$v/\langle v\rangle$", ylabel="pdf"); ax.legend(frameon=False)
    save(fig, "fig_cell_volume")
    return [f"fig_{n}.{e}" for n in ("nn1_distance", "knn_distances", "coordination", "bond_angle", "bond_length", "cell_volume") for e in ("png", "pdf")]


def write_inventory(out):
    rows = []
    for p in sorted(Path(out).rglob("*")):
        if p.is_file() and p.name != "sha256_inventory.csv":
            rows.append([str(p.relative_to(out)), p.stat().st_size, sha256_file(p)])
    write_csv(Path(out) / "sha256_inventory.csv", ["relative_path", "bytes", "sha256"], rows)


# ----------------------------------------------------------------------------- self tests
def _synthetic_random(n=600, seed=12345, L=(7.0, 8.0, 9.0)):
    rng = np.random.default_rng(seed)
    L = np.array(L); return rng.random((n, 3)) * L, L


class _A:  # minimal args holder for tests
    n = 0; phi = 0.63; pad_a = 3.0; max_memory_gib = 4.0


def run_self_tests():
    from scipy.spatial import cKDTree
    res = []

    def test(name):
        def deco(f):
            try:
                f(); res.append((name, True, ""))
            except Exception as e:
                res.append((name, False, repr(e)))
            return f
        return deco

    @test("minimum image across boundary")
    def _():
        L = np.array([10.0, 10, 10]); p = np.array([[0.1, 5, 5], [9.9, 5, 5]]); t = cKDTree(p, boxsize=L)
        d, _i = t.query(p, k=2); assert abs(d[0, 1] - 0.2) < 1e-12
        assert abs(np.linalg.norm(min_image(p[1] - p[0], L)) - 0.2) < 1e-12

    n = 8; g = np.arange(n); lat = np.array([[x, y, z] for x in g for y in g for z in g], float); Lc = np.array([8.0] * 3)

    @test("simple cubic: kNN distances (6 x 1, 12 x sqrt2)")
    def _():
        t = cKDTree(wrap_points(lat, Lc), boxsize=Lc); (ip, ix), d = knn_adjacency(t, wrap_points(lat, Lc), 18)
        assert np.allclose(d[:, :6], 1.0, atol=1e-12) and np.allclose(d[:, 6:], math.sqrt(2), atol=1e-12)

    @test("simple cubic: cutoff CN=6 and bond angles 12x90deg + 3x180deg per centre")
    def _():
        p = wrap_points(lat, Lc); t = cKDTree(p, boxsize=Lc); ip, ix = cutoff_adjacency(t, len(p), 1.1)
        assert np.all(np.diff(ip) == 6); assert check_adjacency(ip, ix, len(p), True) == {"self_bonds": 0, "duplicate_bonds": 0, "asymmetric_bonds": 0}
        vec, dist = bond_geometry(ip, ix, p, Lc); assert np.allclose(dist, 1.0)
        ang = bond_angles_deg(ip, vec); assert len(ang) == 15 * len(p)
        assert np.isclose(np.mean(np.isclose(ang, 90.0, atol=1e-6)), 12 / 15) and np.isclose(np.mean(np.isclose(ang, 180.0, atol=1e-6)), 3 / 15)
        assert ang.min() >= 0 and ang.max() <= 180

    @test("wrap invariance: shifted + image-translated lattice gives identical statistics")
    def _():
        rng = np.random.default_rng(1); raw = lat + rng.normal(0, 0.03, lat.shape)
        raw2 = raw + np.array([0.37, -1.21, 5.55]); raw2 += Lc * rng.integers(-2, 3, raw.shape)
        out = []
        for r in (raw, raw2):
            p = wrap_points(r, Lc); t = cKDTree(p, boxsize=Lc); _a, d = knn_adjacency(t, p, 12); out.append(np.sort(d.ravel()))
        assert np.allclose(out[0], out[1], atol=1e-9)

    p0, L0 = _synthetic_random(); a0 = (np.prod(L0) / len(p0)) ** (1 / 3)

    @test("synthetic periodic set (orthorhombic): Delaunay passes containment, Euler E=V+T, cells tile box")
    def _():
        adj, vols, info = periodic_delaunay(wrap_points(p0, L0), L0, 3.0, a0, 4.0)
        assert abs(info["euler_E_minus_V_minus_T"]) < 1e-9, info
        assert abs(vols.sum() / np.prod(L0) - 1) < 1e-9
        assert info["image_vector_mismatch_edges"] == 0 and info["self_edges"] == 0 and info["multi_image_pairs"] == 0
        assert check_adjacency(adj[0], adj[1], len(p0), True) == {"self_bonds": 0, "duplicate_bonds": 0, "asymmetric_bonds": 0}
        deg = np.diff(adj[0]).mean(); assert 14.9 < deg < 16.2, deg  # Poisson-Delaunay mean degree = 2+48*pi^2/35 = 15.54

    @test("synthetic periodic set: translation + image shift leaves Delaunay edge set and cell volumes unchanged")
    def _():
        pa = wrap_points(p0, L0); rng = np.random.default_rng(5)
        pb = wrap_points(p0 + np.array([1.7, -3.3, 8.1]) + L0 * rng.integers(-2, 3, p0.shape), L0)
        # translation moves points relative to the box origin, so compare relative to a rigid translation only
        pb = wrap_points(pa + np.array([1.7, -3.3, 8.1]), L0)
        A1, v1, _i1 = periodic_delaunay(pa, L0, 3.0, a0, 4.0); A2, v2, _i2 = periodic_delaunay(pb, L0, 3.0, a0, 4.0)
        assert np.array_equal(A1[0], A2[0]) and np.array_equal(A1[1], A2[1]); assert np.allclose(v1, v2, atol=1e-9)

    @test("synthetic periodic set: kNN equals brute-force minimum-image search (60 centres)")
    def _():
        p = wrap_points(p0, L0); t = cKDTree(p, boxsize=L0); _a, d = knn_adjacency(t, p, 8)
        for i in range(0, 600, 10):
            dd = np.linalg.norm(min_image(p - p[i], L0), axis=1); dd[i] = np.inf
            assert np.allclose(np.sort(dd)[:8], d[i], atol=1e-12)

    @test("pbc_check: origin shift changes nothing; a non-periodic neighbour list is rejected")
    def _():
        from scipy.spatial import Delaunay
        p = wrap_points(p0, L0); _a, kd = knn_adjacency(cKDTree(p, boxsize=L0), p, 12)
        adj, vols, _i = periodic_delaunay(p, L0, 3.0, a0, 4.0)
        info, _s = pbc_check(p, L0, a0, adj, vols, kd, 3.0, 4.0, 7); assert info["passed"], info
        bad, _s = pbc_check(p, L0, a0, Delaunay(p).vertex_neighbor_vertices, vols, kd, 3.0, 4.0, 7); assert not bad["passed"]
        kd_open = cKDTree(p).query(p, k=13)[0][:, 1:]
        bad, _s = pbc_check(p, L0, a0, adj, vols, kd_open, 3.0, 4.0, 7); assert not bad["passed"]

    @test("jittered cubic lattice (near-degenerate): Euler relation and tiling hold")
    def _():
        rng = np.random.default_rng(3); p = wrap_points(lat + rng.normal(0, 0.05, lat.shape), Lc)
        adj, vols, info = periodic_delaunay(p, Lc, 3.0, 1.0, 4.0)
        assert abs(info["euler_E_minus_V_minus_T"]) < 1e-9 and abs(vols.sum() / np.prod(Lc) - 1) < 1e-9, info

    @test("parser: authoritative file format, wrapping, rejection of N mismatch / non-orthogonal box")
    def _():
        with tempfile.TemporaryDirectory() as td:
            def w(name, basis, pts):
                f = Path(td) / name
                txt = "3\n" + "".join("\t".join(map(str, r)) + "\t0\t\n" for r in basis) + "".join("\t".join(map(str, r)) + "\t0\t\n" for r in pts)
                f.write_text("\ufeff" + txt, encoding="utf-8"); return f
            B = np.diag([4.0, 5.0, 6.0]); pts = np.array([[-0.5, 5.5, 6.5], [1, 1, 1]])
            d = parse_coordinates(w("ok.txt", B, pts), 2); wp = wrap_points(d["raw"], d["L"])
            assert np.allclose(wp, [[3.5, 0.5, 0.5], [1, 1, 1]])
            for bad, kw in (("n.txt", dict(basis=B, pts=pts[:1])), ("o.txt", dict(basis=np.array([[4, 0.5, 0], [0, 5, 0], [0, 0, 6.0]]), pts=pts))):
                try:
                    parse_coordinates(w(bad, **kw), 2); raise AssertionError("not rejected")
                except ValueError:
                    pass

    fp = freud_probe()
    if fp["available"] and fp["has_Voronoi"]:
        @test("freud cross-check on synthetic set (kNN float32 tolerance; Voronoi pairs vs Delaunay)")
        def _():
            p = wrap_points(p0, L0); t = cKDTree(p, boxsize=L0); (kip, kidx), kd = knn_adjacency(t, p, 8)
            adj, vols, _i = periodic_delaunay(p, L0, 3.0, a0, 4.0)
            r = freud_crosscheck(freud_neighbours(p, L0, 8), kd, adj, vols, len(p), a0)
            assert r["status"] == "ok" and r["knn_max_abs_diff"] < 1e-4 and r["n_only_freud"] == 0 and r["n_only_delaunay"] <= 0.01 * r["n_pairs_delaunay"], r
    else:
        res.append(("freud cross-check", None, "SKIPPED: freud not importable or no Voronoi class"))
    return res


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["probe-env", "self-test", "dry-run", "validate", "analyze"])
    ap.add_argument("--coordinate-csv", type=Path)
    ap.add_argument("--coord-dir", type=Path, help="override: resolve *Success__NNNN.txt in this folder instead of CSV paths (hash still taken from CSV)")
    ap.add_argument("--configs", default="0-9")
    ap.add_argument("--output-root", type=Path)
    ap.add_argument("--allow-other-output-root", action="store_true", help="testing only: disable the 08_STRUCTURAL_POINT_ANALYSIS guard")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--phi", type=float, default=0.63)
    ap.add_argument("--k-max", type=int, default=12)
    ap.add_argument("--cutoff-a", type=float, default=1.4, help="cutoff radius in units of a=(V/N)^(1/3); arbitrary default")
    ap.add_argument("--angle-defs", default="delaunay,knn", help="comma list from: delaunay, knn, cutoff, voronoi_freud")
    ap.add_argument("--pad-a", type=float, default=3.0, help="initial ghost padding in units of a")
    ap.add_argument("--max-memory-gib", type=float, default=8.0)
    ap.add_argument("--freud", default="auto", choices=["auto", "off", "require"])
    ap.add_argument("--pbc-check", default="on", choices=["on", "off"], help="per-config supercell-origin invariance test (roughly doubles run time)")
    ap.add_argument("--dist-max-a", type=float, default=4.0); ap.add_argument("--dist-bin-a", type=float, default=0.01)
    ap.add_argument("--vol-max", type=float, default=4.0); ap.add_argument("--vol-bin", type=float, default=0.02)
    ap.add_argument("--angle-bin-deg", type=float, default=1.0)
    args = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try: s.reconfigure(encoding="utf-8")
        except Exception: pass

    if args.mode == "probe-env":
        print(json.dumps({"versions": pkg_versions(), "freud": freud_probe(), "executable": sys.executable}, indent=2, ensure_ascii=False)); return 0
    if args.mode == "self-test":
        res = run_self_tests(); bad = 0
        for name, ok, msg in res:
            tag = "SKIP" if ok is None else ("PASS" if ok else "FAIL"); bad += (ok is False)
            print(f"[{tag}] {name} {msg}")
        print(f"self-test: {sum(1 for r in res if r[1])} passed, {bad} failed, {sum(1 for r in res if r[1] is None)} skipped"); return 1 if bad else 0

    if args.coordinate_csv is None or args.output_root is None and args.mode != "dry-run":
        ap.error("--coordinate-csv and (except dry-run) --output-root are required")
    cfgs = parse_config_list(args.configs); rows = load_coordinate_rows(args.coordinate_csv)
    plan = []
    for c in cfgs:
        p, h = resolve_coordinate_file(c, rows, args.coord_dir)
        if not p.is_file():
            raise FileNotFoundError(p)
        plan.append((c, p, h))
    if args.mode == "dry-run":
        print(json.dumps({"mode": "dry-run", "configs": [{"config": c, "path": str(p), "bytes": p.stat().st_size, "expected_sha256": h} for c, p, h in plan],
                          "tiling_memory_estimate_at_a=1.0,L=15.874": estimate_tiling_memory(args.n, np.array([args.n ** (1 / 3)] * 3), args.pad_a),
                          "output_guard": OUTPUT_GUARD, "writes": "nothing"}, indent=2, ensure_ascii=False)); return 0
    root = args.output_root
    if OUTPUT_GUARD not in str(root.resolve()) and not args.allow_other_output_root:
        raise ValueError(f"output root must be inside a folder named {OUTPUT_GUARD}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = root / f"{args.mode}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    fr_mode = args.freud
    fp = freud_probe()
    if fr_mode == "auto" and not fp["available"]:
        fr_mode = "off"
    if fr_mode == "require" and not fp["available"]:
        raise RuntimeError("freud required but not importable: " + str(fp.get("error")))
    want_angles = [s.strip() for s in args.angle_defs.split(",") if s.strip()]
    meta = {"created_utc": datetime.now(timezone.utc).isoformat(), "script": str(Path(__file__).resolve()), "script_version": SCRIPT_VERSION,
            "script_sha256": sha256_file(__file__), "command_line": " ".join([sys.executable] + sys.argv), "mode": args.mode,
            "packages": pkg_versions(), "freud_probe": fp, "freud_mode_effective": fr_mode,
            "parameters": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "conventions": {"periodicity": "supercell periodic in x, y, z for every quantity; pbc_open_* are non-periodic comparison values only",
                            "box": "orthogonal, origin 0, centres wrapped to [0,L) per axis; basis rows = box vectors (source units)",
                            "distance": "minimum image on the actual orthogonal basis; periodic cKDTree(boxsize=L), no dense N^2 matrix",
                            "bond_vector": "central particle -> neighbour", "bond_angle": "unordered neighbour pairs of one centre, degrees in [0,180]",
                            "length_normalisation": "a=(V/N)^(1/3); distances reported as d/a; nominal sphere diameter 2R0 with R0=[3 phi det(B)/(4 pi N)]^(1/3)",
                            "pdf_normalisation": "pdf = count/(N_samples*bin_width), overflow samples counted in N_samples; angle also reported as ratio to isotropic expectation 0.5*(cos t1 - cos t2)",
                            "neighbour_definitions_available": ["knn<K> (directed)", "cutoff_<c>a (symmetric)", "delaunay (symmetric)", "voronoi_freud (symmetric, only if freud works)"],
                            "units": "source units; physical = source * scale_um_per_source_unit (differs per colour case)"},
            "binning": {"distance_a": [0, args.dist_max_a, args.dist_bin_a], "cell_volume_over_mean": [0, args.vol_max, args.vol_bin], "angle_deg": [0, 180, args.angle_bin_deg], "coordination": "integer bins"},
            "inputs": [], "configs": cfgs}
    results, vreports, order = {}, [], []
    try:
        for c, p, h in plan:
            rep, pts, L, tree, a, R0 = validate_config(c, p, h, args)
            vreports.append(rep); meta["inputs"].append({"config": c, "path": str(p), "sha256": rep["sha256_computed"], "sha256_expected": h})
            print(f"[validate] cfg {c:04d}: OK  L={L.round(6).tolist()} a={a:.6f} R0={R0:.6f} min_nn/2R0={rep['min_nn_over_2R0']:.4f} hash match", flush=True)
            if args.mode == "analyze":
                t0 = time.perf_counter()
                H, S, info = analyse_config(c, pts, L, tree, a, R0, args, want_angles, fr_mode)
                results[c] = {"H": H, "S": S, "info": info}; order.append(c)
                print(f"[analyze] cfg {c:04d}: done in {time.perf_counter() - t0:.1f}s  CN_delaunay={S['cn_delaunay_mean']:.3f}  nn1={S['nn1_mean_a']:.4f}a  pad={S['delaunay_pad_over_a']:.2f}a  pbc_check={'PASS' if args.pbc_check == 'on' else 'off'}", flush=True)
        (out / "validation_report.json").write_text(json.dumps(vreports, indent=2, ensure_ascii=False), encoding="utf-8")
        outputs = ["validation_report.json"]
        if args.mode == "analyze":
            outputs += write_outputs(out, results, args, order)
            outputs += make_figures(out, results, order)
            (out / "analysis_provenance_per_config.json").write_text(json.dumps({str(c): results[c]["info"] for c in order}, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o), ensure_ascii=False), encoding="utf-8")
        meta["status"] = "success"
    except Exception as e:
        meta["status"] = "failed"; meta["error"] = repr(e); meta["traceback"] = traceback.format_exc()
        print("ERROR:", e, file=sys.stderr)
        (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"); write_inventory(out)
        return 1
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    write_inventory(out)
    print(json.dumps({"status": "success", "output": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
