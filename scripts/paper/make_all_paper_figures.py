#!/usr/bin/env python3
"""make_all_paper_figures.py -- regenerate every level-1 figure, table and SI table of the paper and compare the
recomputed tables with the reference tables behind the submitted manuscript (results/reference_paper_v1/).

Usage (repository root, environment.yml active):
    python scripts/paper/make_all_paper_figures.py            # ~1 min if results/cache exists, else ~5 min more
    python scripts/paper/make_all_paper_figures.py --rtol 1e-6

Steps
  1. results/cache/spectral_densities.npz          <- scripts/10_structure_analysis.py --skip-network (only if missing)
  2. results/paper/figures/main/*.png, tables/*.csv <- scripts/paper/make_new_figures.py (panels, reference tables)
     results/paper/figures/{main,si}/*.pdf|svg        <- scripts/paper/make_paper_figures.py (composed figures, v3)
  3. results/paper/si/table_S3_*.tex, table_S4_*.tex <- scripts/paper/make_si_tables.py
  4. results/paper/si/table_S_segmentation.tex, tables/segmentation_*.csv <- scripts/paper/segmentation_sensitivity.py
  5. compare results/paper/tables/*.csv with results/reference_paper_v1/*.csv (numeric columns, relative tolerance)
Figures that need the legacy scripts or Blender are listed with their level in docs/REPRODUCE_PAPER.md.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def run(args):
    print("\n===", " ".join(str(a) for a in args), flush=True)
    r = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(r.returncode)


def compare(new_dir, ref_dir, rtol):
    bad = 0
    for ref in sorted(ref_dir.glob("*.csv")):
        new = new_dir / ref.name
        if not new.exists():
            print(f"MISSING  {ref.name}")
            bad += 1
            continue
        a, b = pd.read_csv(new), pd.read_csv(ref)
        if a.shape != b.shape:
            print(f"ROWS     {ref.name}: {a.shape} vs reference {b.shape}")
            bad += 1
            continue
        num = [c for c in b.columns if pd.api.types.is_numeric_dtype(b[c]) and c in a.columns]
        dev = 0.0
        for c in num:
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            m = np.isfinite(y)
            if m.any():
                dev = max(dev, float(np.nanmax(np.abs(x[m] - y[m]) / np.maximum(np.abs(y[m]), 1e-12))))
        tag = "OK      " if dev <= rtol else "DIFF    "
        bad += dev > rtol
        print(f"{tag}{ref.name}: max relative deviation {dev:.2e} over {len(num)} numeric columns")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/paper")
    ap.add_argument("--rtol", type=float, default=1e-4)
    A = ap.parse_args()
    out = ROOT / A.out
    if not (ROOT / "results" / "cache" / "spectral_densities.npz").exists():
        run([ROOT / "scripts" / "10_structure_analysis.py", "--skip-network"])
    run([HERE / "make_new_figures.py", "--repo", ROOT, "--out", out])
    run([HERE / "make_paper_figures.py", "--repo", ROOT, "--out", out])     # final composed figures (v3)
    run([HERE / "make_si_tables.py", "--repo", ROOT, "--out", out])
    run([HERE / "segmentation_sensitivity.py", "--repo", ROOT, "--out", out])
    print("\n=== comparison with results/reference_paper_v1/")
    bad = compare(out / "tables", ROOT / "results" / "reference_paper_v1", A.rtol)
    print(f"\n{'all tables reproduced' if bad == 0 else str(bad) + ' table(s) differ'}; figures in {out / 'figures'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
