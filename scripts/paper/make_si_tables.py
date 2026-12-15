#!/usr/bin/env python3
"""make_si_tables.py -- writes si/table_S3_NA_vs_hemisphere.tex and si/table_S4_cielab.tex from the reference tables.
Usage (repository root): python scripts/paper/make_si_tables.py --repo . --out results/paper
Inputs: <repo>/results/reference_20261213/{CIELAB_all_families.csv, tomography_NA_vs_hemispherical_colour.csv}
"""
import argparse, os
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--repo", default="."); ap.add_argument("--out", default="results/paper"); A = ap.parse_args()
R = os.path.join(A.repo, "results", "reference_20261213")
lab = pd.read_csv(os.path.join(R, "CIELAB_all_families.csv")); hem = pd.read_csv(os.path.join(R, "tomography_NA_vs_hemispherical_colour.csv"))
fam_tex = {"Measured (100×)": "Measured (MSP)", "Tomography": r"Tomogram, $\tilde n$", "Tomography, chitin n,k": "Tomogram, chitin",
           "Skeleton": "Skeleton", "Inverse MRJ": "Inverse MRJ", "Inverse UD-SHU": "Inverse UD-SHU", "UD-SHU minimal surface": "UD-SHU min.\\ surface",
           "UD-SHU χ=0.35 complement": r"UD-SHU $\chi{=}0.35$ compl."}
L = [r"% AUTO-GENERATED from REPO\results\reference_20261213\CIELAB_all_families.csv by figure_scripts/make_si_tables.py (do not edit by hand)",
     r"\begin{tabular}{@{}l l r r r r r r r@{}}\toprule",
     r"Color & Family & $\lambda_{\mathrm{pk}}$ (nm) & $\bar R_{400\text{--}700}$ & $L^\ast$ & $a^\ast$ & $b^\ast$ & $C^\ast$ & $\Delta E_{00}$\\\midrule"]
for col in ["Blue", "Green", "Yellow", "Orange"]:
    for i, (_, r) in enumerate(lab[lab.colour == col].iterrows()):
        L.append(f"{col if i == 0 else ''} & {fam_tex.get(r.family, r.family)} & {r.peak_nm:.0f} & {r.R_mean_400_700:.3f} & {r.L:.1f} & {r.a:.1f} & {r.b:.1f} & {r.C:.1f} & {r.dE00_vs_tomography:.1f}\\\\")
    L.append(r"\midrule" if col != "Orange" else r"\bottomrule")
L.append(r"\end{tabular}")
H = [r"% AUTO-GENERATED from REPO\results\reference_20261213\tomography_NA_vs_hemispherical_colour.csv by figure_scripts/make_si_tables.py",
     r"\begin{tabular}{@{}l r r r r r r r r r@{}}\toprule",
     r"Color & \multicolumn{3}{c}{NA\,0.9: $L^\ast, a^\ast, b^\ast$} & \multicolumn{3}{c}{hemisphere: $L^\ast, a^\ast, b^\ast$} & $\Delta E_{00}$ & $\bar R_{\mathrm{NA}}$ / $\bar R_{\mathrm{hem}}$ & capture\\\midrule"]
for _, r in hem.iterrows():
    H.append(f"{r.colour} & {r.L_NA:.1f} & {r.a_NA:.1f} & {r.b_NA:.1f} & {r.L_hem:.1f} & {r.a_hem:.1f} & {r.b_hem:.1f} & {r.dE00:.1f} & {r.Rvis_NA:.2f} / {r.Rvis_hem:.2f} & {r.capture_vis:.2f}\\\\")
H += [r"\bottomrule", r"\end{tabular}"]
os.makedirs(os.path.join(A.out, "si"), exist_ok=True)
open(os.path.join(A.out, "si", "table_S4_cielab.tex"), "w", encoding="utf-8").write("\n".join(L))
open(os.path.join(A.out, "si", "table_S3_NA_vs_hemisphere.tex"), "w", encoding="utf-8").write("\n".join(H))
