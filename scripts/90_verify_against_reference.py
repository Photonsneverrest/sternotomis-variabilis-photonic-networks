#!/usr/bin/env python
"""Compare freshly computed tables in results/tables with the reference tables
behind the report (results/reference_20261213/). Prints the largest relative
deviation per table and exits non-zero if any exceeds the tolerance.

    python scripts/90_verify_against_reference.py [--rtol 1e-4]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svar.paths import RESULTS  # noqa: E402

RENAME = {"UD-SHU χ=0.35 complement": "UD-SHU chi=0.35 complement", "Measured (100×)": "Measured (100x)"}
KEYS = ["family", "colour", "periods"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rtol", type=float, default=1e-4)  # 1e-5 differences arise in avizo_skeleton_crosscheck because ell* was rounded to 0.01 nm in the original run
    a = ap.parse_args()
    ref_dir = RESULTS / "reference_20261213"; new_dir = RESULTS / "tables"
    worst_all = 0.0; ok = True
    for rf in sorted(ref_dir.glob("*.csv")):
        nf = new_dir / rf.name
        if not nf.exists():
            print(f"MISSING  {rf.name}"); ok = False; continue
        r = pd.read_csv(rf).replace(RENAME); n = pd.read_csv(nf).replace(RENAME)
        keys = [k for k in KEYS if k in r.columns and k in n.columns]
        if keys:
            m = r.merge(n, on=keys, suffixes=("_ref", "_new"))
            if len(m) != len(r):
                print(f"ROWS     {rf.name}: {len(r)} reference rows, {len(m)} matched"); ok = False
        else:
            m = pd.concat([r.add_suffix("_ref"), n.add_suffix("_new")], axis=1)
        worst, where = 0.0, ""
        for col in r.columns:
            if col in keys or f"{col}_new" not in m:
                continue
            x, y = m[f"{col}_ref"], m[f"{col}_new"]
            if not (pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y)):
                continue
            d = np.abs(y - x) / np.maximum(np.abs(x), 1e-12)
            d = d[np.isfinite(d)]
            if len(d) and d.max() > worst:
                worst, where = float(d.max()), col
        flag = "OK " if worst <= a.rtol else "DIFF"
        ok &= worst <= a.rtol
        worst_all = max(worst_all, worst)
        print(f"{flag}     {rf.name:58s} max rel. deviation {worst:.2e} {where}")
    print("all within tolerance" if ok else "deviations above tolerance (see above)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
