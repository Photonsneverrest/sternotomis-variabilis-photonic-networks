"""Skeleton networks: junction coordination, strut lengths and bond angles.

3D thinning (Lee et al. 1994, scikit-image) and graph extraction with skan.
Terminal branches shorter than ``prune_frac * ell*`` are pruned iteratively,
junction clusters joined by branches shorter than 2.5 voxels are merged.
Statistics use junctions (Z >= 3) at least ``margin_frac * ell*`` away from a
non-periodic box face; bond angles are angles between the chords from a
junction to its neighbouring nodes.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
import skan


def _degree_image(sk):
    return np.where(sk, ndi.convolve(sk.astype(np.uint8), np.ones((3, 3, 3), np.uint8), mode="constant") - 1, 0)


def graph_from_binary(b: np.ndarray, pitch_nm: float, ell_nm: float, prune_frac: float = 0.38):
    """Return (centroids {node: xyz_nm (zyx order)}, edges [(a, b, length_nm)])."""
    sk = skeletonize(b) > 0
    for _ in range(4):
        S = skan.Skeleton(sk, spacing=pitch_nm)
        br = skan.summarize(S, separator="_")
        short = br[(br.branch_type == 1) & (br.branch_distance < prune_frac * ell_nm)]
        if len(short) == 0:
            break
        deg = _degree_image(sk)
        for i in short.index:
            path = np.round(S.path_coordinates(i)).astype(int)
            d = deg[tuple(path.T)]
            sk[tuple(path[d <= 2].T)] = False
        sk = skeletonize(sk) > 0
    S = skan.Skeleton(sk, spacing=pitch_nm)
    br = skan.summarize(S, separator="_")
    src = br.node_id_src.values
    dst = br.node_id_dst.values
    parent: dict = {}

    def find(x):
        r = x
        while parent.get(r, r) != r:
            r = parent[r]
        while parent.get(x, x) != r:
            nxt = parent[x]; parent[x] = r; x = nxt
        return r

    tiny = ((br.branch_type == 2) & (br.branch_distance < 2.5 * pitch_nm)).values
    for s, d in zip(src[tiny], dst[tiny]):
        a, c = find(s), find(d)
        if a != c:
            parent[a] = c
    coords = np.asarray(S.coordinates) * pitch_nm
    groups: dict = {}
    for n in np.unique(np.r_[src, dst]):
        groups.setdefault(find(n), []).append(n)
    cent = {g: coords[m].mean(0) for g, m in groups.items()}
    edges = [(find(s), find(d), L) for s, d, L, t in zip(src, dst, br.branch_distance.values, tiny)
             if (not t) and find(s) != find(d)]
    return cent, edges


def network_stats(cent, edges, shape_nm, ell_nm, periodic: bool, margin_frac: float = 0.5):
    """Coordination of all interior nodes, of junctions (Z>=3), and bond angles."""
    nb = defaultdict(list)
    for a, b_, _L in edges:
        nb[a].append(b_); nb[b_].append(a)
    m = margin_frac * ell_nm
    shape = np.asarray(shape_nm)
    Zall, Zj, ang = [], [], []
    for n, lst in nb.items():
        c = cent[n]
        if (not periodic) and (np.any(c < m) or np.any(c > shape - m)):
            continue
        if periodic and (np.any(c < 1) or np.any(c > shape - 1)):
            continue
        Zall.append(len(lst))
        if len(lst) < 3:
            continue
        Zj.append(len(lst))
        V = np.array([cent[o] - c for o in lst])
        if periodic:
            V -= shape * np.round(V / shape)
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
        G = V @ V.T
        iu = np.triu_indices(len(lst), 1)
        ang += list(np.degrees(np.arccos(np.clip(G[iu], -1, 1))))
    return np.array(Zall), np.array(Zj), np.array(ang)


def summary_row(Zall, Zj, ang, edges, shape_nm, ell_nm) -> dict:
    lens = np.array([L for *_, L in edges]) / ell_nm
    h, e = np.histogram(ang, bins=36, range=(0, 180))
    return dict(n_nodes=len(Zall), n_junctions=len(Zj), frac_dangling=float((Zall == 1).mean()),
                Z_junction_mean=float(Zj.mean()), Z_junction_sd=float(Zj.std()),
                frac_Z3=float((Zj == 3).mean()), frac_Z4=float((Zj == 4).mean()), frac_Z5plus=float((Zj >= 5).mean()),
                strut_len_over_ell_mean=float(lens.mean()), strut_len_cv=float(lens.std() / lens.mean()),
                bond_angle_mean=float(ang.mean()), bond_angle_sd=float(ang.std()), bond_angle_mode=float(e[np.argmax(h)] + 2.5),
                junction_density_ell3=len(Zj) / float(np.prod(np.asarray(shape_nm) / ell_nm)))
