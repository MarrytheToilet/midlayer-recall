"""Shared question-level lead counts for the worked example and depth profiles."""

import json
from pathlib import Path

import numpy as np


def _flip_rows(result):
    rows = []
    for split in result["split"].split(","):
        with (Path(result["run"]) / f"trace_{split}.jsonl").open() as src:
            rows.extend(r for r in map(json.loads, src) if r["group"] == "flip")
    if len(rows) != result["n_flip"]:
        raise ValueError(f"Flip count differs from report for {result['run']}")
    return rows


def _lead_map(result):
    """One row per flip. Sort by mid-band outcome, then by the fraction of exclusive leads."""
    rows = _flip_rows(result)
    c = np.array([r["lens_cw"] for r in rows])
    f = -np.array([r["lens_wf"] for r in rows])
    mid = result["mid_layers"]
    # Bits encode neither, only correct, only foil, or both.
    grid = (c > 0).astype(int) + 2 * (f > 0)
    code = (c[:, mid].mean(1) > 0).astype(int) + 2 * (f[:, mid].mean(1) > 0)
    shares = np.bincount(code, minlength=4) / len(rows)
    np.testing.assert_allclose(shares[1] - shares[2], result["H6"]["excess"], atol=1e-12)
    rank = np.array([2, 0, 3, 1])[code]
    order = np.lexsort(((grid == 2).sum(1), -(grid == 1).sum(1), rank))
    return grid[order], shares * 100


def lead_bands(result):
    """Rows grouped as only correct, both, only foil, neither by the mid-band mean lead."""
    mid = result["mid_layers"]
    rows = _flip_rows(result)
    c = np.array([r["lens_cw"] for r in rows])
    f = -np.array([r["lens_wf"] for r in rows])
    grid = (c > 0).astype(int) + 2 * (f > 0)
    code = (c[:, mid].mean(1) > 0).astype(int) + 2 * (f[:, mid].mean(1) > 0)
    # Within a band, questions with more blocks favouring the correct token come first.
    balance = (grid == 1).sum(1) - (grid == 2).sum(1)
    bands = []
    for value in (1, 3, 2, 0):
        members = np.flatnonzero(code == value)
        bands.append((value, grid[members[np.argsort(-balance[members], kind="stable")]]))
    return bands
