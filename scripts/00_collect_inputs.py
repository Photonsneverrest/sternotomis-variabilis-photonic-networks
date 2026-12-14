#!/usr/bin/env python
"""Maintainer step: gather every input of the analysis from the P6_Princeton
project folder into ``data/`` with stable names, and write SHA-256 manifests.

Users of the repository do not run this; they get ``data/`` from Git (small
files) or from the archived bundle (``scripts/fetch_data.py``).

    python scripts/00_collect_inputs.py --p6-root "C:/.../P6_Princeton"

Binary volumes are rewritten as uint8 (1 = solid, 0 = void) with zlib
compression; the SHA-256 of the original file is kept for provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svar.paths import DATA, COLOURS, CODE, LONG  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


SHU = "FDTD_Periodic_UnitCells/SHU4000_Multicolour_Corrected/"
UDSHU_GEOM = {"Blue": SHU + "03_CANDIDATE_GEOMETRIES/selected_multicolour_20261202_111636/Blue_cfg0000/sphere_air/",
              "Green": SHU + "03_CANDIDATE_GEOMETRIES/selected_multicolour_20261202_111636/Green_cfg0000/sphere_air/",
              "Yellow": SHU + "03_CANDIDATE_GEOMETRIES/selected_multicolour_20261202_111636/Yellow_cfg0000/sphere_air/",
              "Orange": SHU + "02_SCALE_OPTIMIZATION/Orange_cfg0000_peakfit_20261201_153558/sphere_air/"}
# authoritative minimal-surface pitches (P6_FDTD_scaling_manifest_v2.json)
MS_PITCH = {"Orange": 11.407693978066414, "Blue": 7.7219299172636795,
            "Green": 8.357115873020703, "Yellow": 10.816433684153116}
MS_DIR = "MinimalSurfaceResults/P6_Multicolour_MinimalSurface/independent_relaxation_v2scale_20261210/"


def structure_sources(root: Path):
    """Yield (family, colour, source_path, pitch_nm, solid_value, periodic, note)."""
    for c in COLOURS:
        tomo = {"Blue": "DarkGreen.tif", "Green": "Turquoise.tif", "Yellow": "Yellow.tif", "Orange": "DB.tif"}[c]
        yield ("Tomography", c, f"SternotominisVaribailis/3D_Binary/{tomo}", 12.6, 255, False,
               "FIB-SEM reconstruction, 10 nm voxels rescaled by 1.26 (isotropic)")
    for c in COLOURS:
        yield ("Skeleton", c, f"SternotominisVaribailis/Skeletons/Skeleton_{CODE[c]}_autoFF/network.tif", 12.6, 255, False,
               "Avizo skeleton dressed with uniform capsule struts, phi matched")
    for c in COLOURS:
        d = "MRJ_inverse_DB_jammed_idx0000/" if c == "Orange" else f"MRJ_inverse_other_beetles_idx0000/{LONG[c]}/"
        m = json.loads((root / d / "metadata.json").read_text())
        yield ("Inverse MRJ", c, d + "unit_cell.tif", m["periodic_cell"]["voxel_nm_xyz"][0], None, True,
               "complement of jammed MRJ (N=5000), 2x majority-downsampled")
    for c in COLOURS:
        m = json.loads((root / UDSHU_GEOM[c] / "metadata.json").read_text())
        yield ("Inverse UD-SHU", c, UDSHU_GEOM[c] + "unit_cell.tif", m["voxel_nm_xyz"][0], None, True,
               "UD-SHU N=4000 chi=0.002, air spheres at contact radius")
    for c in COLOURS:
        yield ("UD-SHU minimal surface", c,
               MS_DIR + f"01_GEOMETRIES/{LONG[c]}/P6_G2_{LONG[c]}_independent_relaxed_g522.tif",
               MS_PITCH[c], 0, True, "Surface-Evolver-relaxed UD-SHU interface (v2scale)")
    for c in COLOURS:
        d = f"UD_SHU_exact_complement_four_beetles_chi035_yp6/{LONG[c]}_exact_complement/"
        m = json.loads((root / d / "metadata.json").read_text())
        yield ("UD-SHU chi=0.35 complement", c, d + "unit_cell.tif", m["input"]["voxel_nm_xyz"][0],
               m["input"]["solid_value"], True, "exact phase complement of chi=0.35, N=100 UD-SHU spheres")


SPECTRA = {}


def spectra_sources():
    S = SHU + "07_FDTD_RESULTS/"
    rows = []
    for c in COLOURS:
        k = CODE[c]
        rows += [
            ("Tomography", c, f"FDTD_Reciprocal_NA/SVariabilis_gscale_126/TabulatedSolid_air_126scaled/{k}_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6/processed/spectra.csv", "r_na_unpolarized"),
            ("Tomography, chitin n,k", c, f"FDTD_Reciprocal_NA/SVariabilis_gscale_126/Chitin_AirVoid_126scaled/{k}{'_' if c == 'Orange' else '__'}Chitin_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6/processed/spectra.csv", "r_na_unpolarized"),
            ("Skeleton", c, f"FDTD_Reciprocal_NA/SVariabilis_Skeletons_gscale_126/{k}_skeleton_air_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6/processed/spectra.csv", "r_na_unpolarized"),
            ("Inverse MRJ", c, ("MRJ_inverse_DB_jammed_idx0000/FDTD_results/MRJ_inverse_jammed_idx0000_DB_yp1_d25_t20/processed/spectra.csv" if c == "Orange"
                                else f"MRJ_inverse_other_beetles_idx0000/{LONG[c]}/FDTD_results/MRJ_inverse_jammed_idx0000_{LONG[c]}_yp1_d25_t20/processed/spectra.csv"), "R_unpolarized"),
            ("Inverse UD-SHU", c, S + ("Orange_cfg0000_two_phase_modes_d20_t20_20261201_154152/Orange_cfg0000_sphere_air_yp1_d20_t20/processed/spectra.csv" if c == "Orange"
                                       else f"selected_multicolour_20261202_111636/{c}_cfg0000_sphere_air_yp1_d20_t20/processed/spectra.csv"), "R_unpolarized"),
            ("UD-SHU minimal surface", c, MS_DIR + f"03_FDTD/P6_G128_{LONG[c]}_indep_v2scale_yp1_d20_t20/processed/spectra.csv", "R_unpolarized"),
            ("UD-SHU chi=0.35 complement", c, "UD_SHU_exact_complement_four_beetles_chi035_yp6/FDTD_results/" + {
                "Orange": "DB_chi035_spherephi0.3866401920", "Blue": "DarkGreen_chi035_spherephi0.410843",
                "Green": "Turquoise_chi035_spherephi0.368470", "Yellow": "Yellow_chi035_spherephi0.269608"}[c]
             + "_complement_yp6_yp6_d20_t20/processed/spectra.csv", "R_unpolarized"),
            ("Measured (100x)", c, "SternotominisVaribailis/ViolaB_Measurements/Lightmicroscope/processed_spectra/average_csv/"
             + {"Blue": "darkgreen", "Green": "turquoise", "Yellow": "yellow", "Orange": "orange"}[c] + "_100x_average_std.csv", "mean_reflectance"),
        ]
    return rows


# whole FDTD run folders (processed spectra + metadata + QC) for every campaign in the report
FDTD_CAMPAIGNS = [
    "FDTD_Reciprocal_NA/SVariabilis_gscale_126",
    "FDTD_Reciprocal_NA/SVariabilis_Skeletons_gscale_126",
    "MRJ_inverse_DB_jammed_idx0000/FDTD_results",
    "MRJ_inverse_other_beetles_idx0000",
    SHU + "07_FDTD_RESULTS",
    MS_DIR + "03_FDTD",
    "UD_SHU_exact_complement_four_beetles_chi035_yp6/FDTD_results",
    "UD_SHU_DB_chi_screen/FDTD_results",
    "UD_SHU_DB_chi_screen/FDTD_results_yp6_absorber",
    "UD_SHU_DB_phi_screen_chi035/FDTD_results",
    "UD_SHU_DG_ensemble_chi035_phi045/FDTD_results",
    "UD_SHU_thickness_sweep_DB_chi005",
    "Structural_Analysis_Results/SHU4000_Radius_Percolation_Study/04_FDTD_CAMPAIGNS/campaign_d20_t20/fdtd_outputs",
]
SMALL_FILES = {
    # materials
    **{f"materials/RI_{k}.txt": f"SternotominisVaribailis/OpticalComputations/RI_{k}.txt" for k in ["DG", "T", "Y", "DB"]},
    "materials/ri_chitin.txt": "SternotominisVaribailis/OpticalComputations/ri_chitin.txt",
    "materials/RefractiveIndices_Scales.csv": "SternotominisVaribailis/OpticalComputations/RefractiveIndices_Scales.csv",
    # point pattern of the UD-SHU parent
    "point_patterns/3D_SHU_0.002_0.63_4000_Success__0000.txt": "SternotominisVaribailis/SamDawley_ReferenceStructures/N_4000/3D_SHU_0.002_0.63_4000_Success__0000.txt",
    # minimal-surface scaling provenance
    "provenance/P6_FDTD_scaling_manifest_v2.json": MS_DIR + "01_GEOMETRIES/P6_FDTD_scaling_manifest_v2.json",
    "provenance/minimal_surface_archive_manifest_sha256.csv": MS_DIR + "archive_manifest_sha256.csv",
}
for c in COLOURS:
    k = CODE[c]
    for f in ["nodes.csv", "segments.csv", "metadata.json", "radius_search.csv"]:  # radius_search only for DB
        SMALL_FILES[f"skeletons_avizo/{k}/{f}"] = f"SternotominisVaribailis/Skeletons/Skeleton_{k}_autoFF/{f}"
    m = {"Blue": "darkgreen", "Green": "turquoise", "Yellow": "yellow", "Orange": "orange"}[c]
    for f in [f"{m}_100x_average_std.csv", f"{m}_100x_average_std_metadata.txt"]:
        SMALL_FILES[f"measured/microspectrophotometry_100x/{f}"] = f"SternotominisVaribailis/ViolaB_Measurements/Lightmicroscope/processed_spectra/average_csv/{f}"
for f in ["saxs-measured-q_q_normalized", "overview_2x4_q_normalized", "skeleton-tomography_lambda_normalized",
          "spectral-density_q_absolute", "spectral-density_q_normalized", "tomography-mrj-shu_lambda_absolute",
          "tomography-mrj-shu_lambda_normalized", "tomography-mrj_lambda_absolute", "tomography-mrj_lambda_normalized"]:
    SMALL_FILES[f"plot_metadata/{f}_metadata.json"] = f"SternotominisVaribailis/SpectraPlots/{f}_metadata.json"
for lc in ["DB", "DarkGreen", "Turquoise", "Yellow"]:  # direct solid spheres of the chi=0.35 direct-vs-complement study
    for f in ["spectra.csv", "qc.json"]:
        rel = f"UD_SHU_exact_complement_four_beetles_chi035_yp6/{lc}_direct_spheres/FDTD_results/{f}"
        SMALL_FILES["fdtd/" + rel] = rel
for f in ["comparison_half_volume_principal_axis_peak_lengths.csv", "comparison_metrics.csv", "run_summary.json"]:
    SMALL_FILES[f"spectral_density_half_volumes/Voxel126A/{f}"] = f"SternotominisVaribailis/SpectralDensity_Results/Voxel126A/{f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p6-root", required=True, type=Path)
    ap.add_argument("--skip-structures", action="store_true")
    a = ap.parse_args()
    root = a.p6_root
    prov = []
    missing = []

    # 1) structures
    out = DATA / "structures"
    out.mkdir(parents=True, exist_ok=True)
    man = []
    if a.skip_structures:
        man = json.loads((out / "manifest.json").read_text())
    else:
        for fam, c, src, pitch, solid, periodic, note in structure_sources(root):
            p = root / src
            arr = tifffile.imread(p)
            if solid is None:
                solid = int(np.unique(arr[::4, ::4, ::4]).max())
            b = (arr == solid).astype(np.uint8)
            slug = fam.lower().replace(" ", "_").replace("=", "").replace(".", "").replace("-", "")
            dst = out / slug / f"{c}.tif"
            dst.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(dst, b, compression="zlib", metadata={"axes": "ZYX"})
            man.append(dict(family=fam, colour=c, file=str(dst.relative_to(DATA / "structures")).replace("\\", "/"),
                            shape_zyx=list(b.shape), pitch_nm=float(pitch), solid_value=1, periodic=periodic,
                            phi_solid=float(b.mean()), source=src, source_solid_value=int(solid),
                            source_sha256=sha256(p), note=note))
            print("structure", fam, c, b.shape, round(float(b.mean()), 4))
        (out / "manifest.json").write_text(json.dumps(man, indent=1))

    # 2) FDTD processed outputs (whole run folders, small files only)
    fd = DATA / "fdtd"
    n = 0
    for camp in FDTD_CAMPAIGNS:
        for sp in (root / camp).rglob("processed/spectra.csv"):
            if "deprecat" in str(sp).lower():
                continue
            run = sp.parent.parent
            rel = run.relative_to(root)
            for f in [run / "metadata.json", run / "processed" / "spectra.csv", run / "processed" / "qc.json"]:
                if f.exists():
                    dst = fd / rel / f.relative_to(run)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst)
                    prov.append((str(dst.relative_to(DATA)), str(f.relative_to(root)), sha256(f)))
                    n += 1
    print("fdtd files", n)

    # 4) small files
    for dst, src in SMALL_FILES.items():
        p = root / src
        if not p.exists():
            if not src.endswith("radius_search.csv"):
                missing.append(src)
            continue
        d = DATA / dst
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, d)
        prov.append((dst, src, sha256(p)))

    # 3) spectra index for the colour comparison
    idx = []
    for fam, c, src, col in spectra_sources():
        if src.startswith("SternotominisVaribailis/ViolaB"):
            rel = "measured/microspectrophotometry_100x/" + Path(src).name
        else:
            rel = "fdtd/" + src
        if not (DATA / rel).exists():
            missing.append(rel)
        idx.append(dict(family=fam, colour=c, file="../" + rel, column=col))
    (DATA / "spectra").mkdir(exist_ok=True)
    (DATA / "spectra" / "index.json").write_text(json.dumps(idx, indent=1))

    with open(DATA / "PROVENANCE.csv", "w", encoding="utf-8") as f:
        f.write("repo_file,source_path_under_P6_Princeton,source_sha256\n")
        for r in prov + [("structures/" + m["file"], m["source"], m["source_sha256"]) for m in man]:
            f.write(",".join(r) + "\n")
    if missing:
        print("MISSING:", *missing, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
