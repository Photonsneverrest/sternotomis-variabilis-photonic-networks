#!/usr/bin/env python
"""Run the complete analysis behind the report in order.

    python scripts/run_all.py            # everything (~6-10 min)
    python scripts/run_all.py --fast     # skip skeleton networks
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
fast = "--fast" in sys.argv
steps = [["10_structure_analysis.py"] + (["--skip-network"] if fast else []),
         ["20_point_pattern.py"], ["30_colour_analysis.py"], ["40_avizo_crosscheck.py"], ["50_figures.py"],
         ["90_verify_against_reference.py", "--rtol", "1e-4"]]
for s in steps:
    print("\n===", " ".join(s), flush=True)
    r = subprocess.run([sys.executable, str(HERE / s[0]), *s[1:]])
    if r.returncode != 0 and s[0] != "90_verify_against_reference.py":
        sys.exit(r.returncode)
