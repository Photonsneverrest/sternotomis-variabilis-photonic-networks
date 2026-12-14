#!/usr/bin/env python
"""Cross-check of junction coordination and bond angles on the original Avizo
skeleton graphs (nodes.csv / segments.csv, 10 nm voxels, rescaled by 1.26).
Shows the method dependence of <Z> discussed in Study B.

Inputs : data/skeletons_avizo/<code>/{nodes,segments}.csv,
         results/tables/spectral_density_peaks_all_families.csv (ell* of the tomography)
Output : results/tables/avizo_skeleton_crosscheck.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svar.paths import DATA, RESULTS, COLOURS, CODE  # noqa: E402


def main():
    T = RESULTS / "tables"
    pk = pd.read_csv(T / "spectral_density_peaks_all_families.csv")
    ell = pk[pk.family == "Tomography"].set_index("colour").ell_star_nm
    rows = []
    for c in COLOURS:
        k = CODE[c]
        nd = pd.read_csv(DATA / "skeletons_avizo" / k / "nodes.csv"); sg = pd.read_csv(DATA / "skeletons_avizo" / k / "segments.csv")
        X = nd[["x_nm", "y_nm", "z_nm"]].values * 1.26
        e = ell[c]; lo = X.min(0) + 0.5 * e; hi = X.max(0) - 0.5 * e
        nb = {i: [] for i in nd.node_id}
        for a, b in zip(sg.node1, sg.node2):
            if a != b:
                nb[a].append(b); nb[b].append(a)
        pos = dict(zip(nd.node_id, X)); Zj, ang = [], []
        for n, l in nb.items():
            x = pos[n]
            if np.any(x < lo) or np.any(x > hi) or len(l) < 3:
                continue
            Zj.append(len(l)); V = np.array([pos[o] - x for o in l]); V /= np.linalg.norm(V, axis=1, keepdims=True)
            G = V @ V.T; iu = np.triu_indices(len(l), 1); ang += list(np.degrees(np.arccos(np.clip(G[iu], -1, 1))))
        Zj = np.array(Zj); ang = np.array(ang)
        L = np.linalg.norm(X[sg.node1.values] - X[sg.node2.values], axis=1)
        rows.append(dict(colour=c, n_nodes=len(nd), n_junctions_interior=len(Zj), Z_junction_mean=Zj.mean(), Z_sd=Zj.std(),
                         frac_Z3=(Zj == 3).mean(), frac_Z4=(Zj == 4).mean(), frac_Z5plus=(Zj >= 5).mean(),
                         chord_len_over_ell=L.mean() / e, bond_angle_mean=ang.mean(), bond_angle_sd=ang.std(),
                         reported_coordination_mean=nd.coordination_reported.mean()))
    pd.DataFrame(rows).to_csv(T / "avizo_skeleton_crosscheck.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()
