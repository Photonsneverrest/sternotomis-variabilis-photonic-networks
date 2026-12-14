"""Single source of truth for where every input lives inside this repository.

Nothing here points outside the repository. ``data/`` is filled either from the
Git checkout itself (small files) or by ``scripts/fetch_data.py`` (the archived
data bundle), see docs/DATA.md.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
RESULTS = REPO / "results"
CACHE = RESULTS / "cache"

COLOURS = ["Blue", "Green", "Yellow", "Orange"]
# report name -> (sample code, long file name)
CODE = {"Blue": "DG", "Green": "T", "Yellow": "Y", "Orange": "DB"}
LONG = {"Blue": "DarkGreen", "Green": "Turquoise", "Yellow": "Yellow", "Orange": "DB"}
HEX = {"Blue": "#36808A", "Green": "#3F9A68", "Yellow": "#C79A00", "Orange": "#C47429"}

FAMILIES = ["Tomography", "Skeleton", "Inverse MRJ", "Inverse UD-SHU",
            "UD-SHU minimal surface", "UD-SHU chi=0.35 complement"]


def structures_manifest():
    """Rows of data/structures/manifest.json: family, colour, file, pitch_nm, solid_value, periodic."""
    return json.loads((DATA / "structures" / "manifest.json").read_text())


def spectra_index():
    """Mapping (family, colour) -> (csv path, column) for the colour comparison."""
    rows = json.loads((DATA / "spectra" / "index.json").read_text())
    return {(r["family"], r["colour"]): (DATA / "spectra" / r["file"], r["column"]) for r in rows}
