#!/usr/bin/env python
"""Study E2: structure factor, stealthiness check and periodic Delaunay
coordination of the N=4000, chi=0.002 UD-SHU point pattern (parent of the
inverse UD-SHU and of the minimal surfaces).

Inputs : data/point_patterns/3D_SHU_0.002_0.63_4000_Success__0000.txt
Outputs: results/tables/SHU4000_chi0002_structure_factor.csv
         results/tables/SHU4000_chi0002_Delaunay_coordination_counts.csv
         results/tables/SHU4000_chi0002_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svar.paths import DATA, RESULTS  # noqa: E402

CHI = 0.002


def main():
    f = DATA / "point_patterns" / "3D_SHU_0.002_0.63_4000_Success__0000.txt"
    L = np.loadtxt(f, skiprows=1, max_rows=3)[:, :3]
    X = np.loadtxt(f, skiprows=4)[:, :3]
    N = len(X); Lb = L[0, 0]; rho = N / Lb ** 3
    nmax = 40; n = np.arange(-nmax, nmax + 1)
    ks, Sk = [], []
    for nx in n:  # S(k) on the reciprocal lattice (Torquato 2018 Eq. 24)
        ny, nz = np.meshgrid(n, n, indexing="ij")
        K = 2 * np.pi / Lb * np.stack([np.full(ny.shape, nx), ny, nz], -1).reshape(-1, 3)
        nk = np.linalg.norm(K, axis=1)
        K = K[(nk > 0) & (nk <= 2 * np.pi * nmax / Lb)]
        ph = X @ K.T
        ks.append(np.linalg.norm(K, axis=1)); Sk.append((np.cos(ph).sum(0) ** 2 + np.sin(ph).sum(0) ** 2) / N)
    ks = np.concatenate(ks); Sk = np.concatenate(Sk)
    dk = 2 * np.pi / Lb; bins = np.arange(0, ks.max() + dk, dk); idx = np.digitize(ks, bins)
    u = np.unique(idx)
    kc = np.array([ks[idx == i].mean() for i in u]); Sc = np.array([Sk[idx == i].mean() for i in u])
    K_st = (48 * np.pi ** 2 * rho * CHI) ** (1 / 3)  # Torquato 2018 Eq. 200, d = 3
    ipk = int(np.argmax(Sc))
    sh = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    Y = np.concatenate([X + s * Lb for s in sh])
    tri = Delaunay(Y); ind, nbr = tri.vertex_neighbor_vertices
    Z = np.array([len(nbr[ind[i]:ind[i + 1]]) for i in range(13 * N, 14 * N)])
    d, _ = cKDTree(X, boxsize=Lb).query(X, k=2); dnn = d[:, 1]
    T = RESULTS / "tables"; T.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"k_rho13": kc / rho ** (1 / 3), "S": Sc}).to_csv(T / "SHU4000_chi0002_structure_factor.csv", index=False)
    pd.Series(Z).value_counts().sort_index().rename("count").rename_axis("Z_Delaunay").to_csv(T / "SHU4000_chi0002_Delaunay_coordination_counts.csv")
    pd.DataFrame([dict(N=N, L=Lb, rho=rho, chi=CHI, K_rho13=K_st / rho ** (1 / 3), max_S_below_K=Sk[ks <= K_st].max(),
                       S_peak_k_rho13=kc[ipk] / rho ** (1 / 3), S_peak=Sc[ipk], Z_Delaunay_mean=Z.mean(), Z_Delaunay_sd=Z.std(),
                       Z_min=Z.min(), Z_max=Z.max(), d_nn_min=dnn.min(), d_nn_mean=dnn.mean())]).to_csv(T / "SHU4000_chi0002_summary.csv", index=False)
    print(f"K={K_st:.3f}, max S(k<=K)={Sk[ks <= K_st].max():.4f}, peak {kc[ipk] / rho ** (1 / 3):.2f} S={Sc[ipk]:.2f}, <Z>={Z.mean():.2f}")


if __name__ == "__main__":
    main()
