#!/usr/bin/env python
"""Study B: spectral densities, Minkowski functionals, connectivity and skeleton
network statistics for all 24 binary volumes (6 families x 4 colours).

Inputs : data/structures/manifest.json and the volumes it lists
Outputs: results/tables/spectral_density_peaks_all_families.csv
         results/tables/minkowski_functionals_all_families.csv
         results/tables/connectivity_audit_all_families.csv
         results/tables/skeleton_network_statistics_all_families.csv
         results/tables/sample_sizes_all_families.csv
         results/cache/spectral_densities.npz, results/cache/network_angles.npz
Runtime: ~6 min on 2 cores.
Use --skip-network for the fast part only.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from skimage.measure import block_reduce

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svar.paths import DATA, RESULTS, CACHE, structures_manifest  # noqa: E402
from svar import structure as st  # noqa: E402


def load_all():
    vols = {}
    for m in structures_manifest():
        b = tifffile.imread(DATA / "structures" / m["file"]) == m["solid_value"]
        vols[(m["family"], m["colour"])] = dict(b=b, pitch=m["pitch_nm"], periodic=m["periodic"])
    return vols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-network", action="store_true")
    a = ap.parse_args()
    T = RESULTS / "tables"; T.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    vols = load_all()

    # sample sizes
    rows = []
    for (fam, c), v in vols.items():
        sh = np.array(v["b"].shape); L = sh * v["pitch"] / 1000
        rows.append(dict(family=fam, colour=c, shape_zyx="x".join(map(str, sh)), pitch_nm=v["pitch"],
                         size_xyz_um="x".join(f"{x:.2f}" for x in L[::-1]), volume_um3=float(np.prod(L)),
                         n_vox=int(np.prod(sh)), phi_s=float(v["b"].mean()), periodic=v["periodic"]))
    samples = pd.DataFrame(rows)

    # spectral densities
    rows, sd = [], {}
    for (fam, c), v in vols.items():
        k, x = st.spectral_density(v["b"], v["pitch"])
        sd[f"{fam}|{c}|k"] = k; sd[f"{fam}|{c}|chi"] = x
        kp, cp, fw = st.peak_metrics(k, x)
        phi = v["b"].mean()
        rows.append(dict(family=fam, colour=c, k_peak_rad_um=kp, ell_star_nm=2 * np.pi / kp * 1000, chiV_peak_um3=cp,
                         FWHM_rad_um=fw, FWHM_over_k=fw / kp, phi1phi2=phi * (1 - phi)))
        print("chi_V", fam, c, round(kp, 2), flush=True)
    sdpk = pd.DataFrame(rows)
    sdpk.to_csv(T / "spectral_density_peaks_all_families.csv", index=False)
    np.savez_compressed(CACHE / "spectral_densities.npz", **sd)
    ell = {(r.family, r.colour): r.ell_star_nm for r in sdpk.itertuples()}
    samples["ell_star_nm"] = [ell[(f, c)] for f, c in zip(samples.family, samples.colour)]
    samples["volume_over_ell3"] = samples.volume_um3 / (samples.ell_star_nm / 1000) ** 3
    samples.to_csv(T / "sample_sizes_all_families.csv", index=False)

    # Minkowski functionals and connectivity
    rows, crow = [], []
    for (fam, c), v in vols.items():
        t = time.time()
        m = st.minkowski(v["b"], v["pitch"])
        e = ell[(fam, c)] / 1000
        rows.append(dict(family=fam, colour=c, phi_s=m["phi"], S_V_per_um=m["S_V"], M_V_per_um2=m["M_V"],
                         chi_V_per_um3=m["chi_V"], ell_star_um=e, S_V_ell=m["S_V"] * e, M_V_ell2=m["M_V"] * e ** 2,
                         chi_V_ell3=m["chi_V"] * e ** 3,
                         chiA_anisotropy=np.std(m["chiA_xyz"]) / abs(np.mean(m["chiA_xyz"]))))
        crow.append(dict(family=fam, colour=c, **st.connectivity_audit(v["b"], v["pitch"], e)))
        print("Minkowski", fam, c, f"{time.time() - t:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(T / "minkowski_functionals_all_families.csv", index=False)
    pd.DataFrame(crow).to_csv(T / "connectivity_audit_all_families.csv", index=False)

    if a.skip_network:
        return
    from svar import network as nw
    rows, angles, cache = [], {}, {}
    for (fam, c), v in vols.items():
        if fam == "UD-SHU chi=0.35 complement":
            continue  # closed pores, no network
        t = time.time(); p = v["pitch"]; e = ell[(fam, c)]
        if fam == "Inverse MRJ" and "MRJ" in cache:
            # one MRJ geometry for all colours: reuse its graph, rescaled to this pitch
            cent, edges, b, p0 = cache["MRJ"]; s = p / p0
            cent = {k: x * s for k, x in cent.items()}; edges = [(i, j, L * s) for i, j, L in edges]
        else:
            b = st.clean_islands(v["b"])
            if fam == "UD-SHU minimal surface":
                b = block_reduce(b, (2, 2, 2), np.mean) >= 0.5; p = 2 * p
            cent, edges = nw.graph_from_binary(b, p, e)
            if fam == "Inverse MRJ":
                cache["MRJ"] = (cent, edges, b, p)
        shape_nm = np.array(b.shape) * p
        Zall, Zj, ang = nw.network_stats(cent, edges, shape_nm, e, v["periodic"])
        angles[f"{fam}|{c}"] = ang; angles[f"{fam}|{c}|Z"] = Zj
        rows.append(dict(family=fam, colour=c, **nw.summary_row(Zall, Zj, ang, edges, shape_nm, e)))
        print("network", fam, c, len(Zj), f"{Zj.mean():.2f}", f"{time.time() - t:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(T / "skeleton_network_statistics_all_families.csv", index=False)
    np.savez_compressed(CACHE / "network_angles.npz", **angles)


if __name__ == "__main__":
    main()
