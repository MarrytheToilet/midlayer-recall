"""Descriptive overlap of mid-layer leads, foil margins and final deficits.

Run from the repository root with
python scripts/summarize_flip_overlap.py > outputs/flip_camera_revision/paired_overlap.csv
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def overlap_summary(rows, result, *, samples, seed):
    """Resample whole eligible questions, preserving the pairing of all three tokens."""
    n = len(rows)
    if n != result["n_flip"] or len({r["question_id"] for r in rows}) != n or not n:
        raise ValueError("Expected one row per eligible flip")
    mid = result["mid_layers"]

    def band(key):
        return np.asarray([row[key] for row in rows], dtype=float)[:, mid].mean(axis=1)

    correct, foil = band("lens_cw") > 0, band("lens_wf") < 0
    margin = band("lens_cf")
    np.testing.assert_allclose(margin.mean(), result["H3"]["mean"])
    deficit = -np.array([row["final_cw"] for row in rows])
    if not np.isfinite(deficit).all() or (deficit < -1e-5).any():
        raise ValueError("Expected nonnegative greedy-winner deficits")
    threshold = result["H3"]["margin"]
    # Using the group reference as a per-question cutoff is exploratory.
    above = margin > threshold
    overlap = above & correct
    difference = correct.astype(float) - foil.astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(n, size=(samples, n))
    limits = np.percentile(difference[draws].mean(axis=1), [5, 95])
    np.testing.assert_allclose(limits, result["H6"]["ci90"])
    np.testing.assert_allclose(difference.mean(), result["H6"]["excess"], atol=1e-12)
    lo, hi = np.percentile(overlap[draws].mean(axis=1), [5, 95])
    output = dict(
        flips=n,
        delta=threshold,
        correct_leads=correct.sum(),
        foil_leads=foil.sum(),
        both_lead=(correct & foil).sum(),
        excess_pp=100 * difference.mean(),
        excess_low_pp=100 * limits[0],
        excess_high_pp=100 * limits[1],
        margin_above_delta=above.sum(),
        overlap=overlap.sum(),
        overlap_pct=100 * overlap.mean(),
        overlap_low_pct=100 * lo,
        overlap_high_pct=100 * hi,
    )
    for label, mask in [("overlap", overlap), ("other", ~overlap)]:
        for quantile in (25, 50, 75):
            output[f"{label}_deficit_p{quantile}"] = (
                np.percentile(deficit[mask], quantile) if mask.any() else ""
            )
    return output


def main():
    report = json.loads(Path("reports/flip_confirm.json").read_text())
    protocol = json.loads(Path("configs/flip_protocol_20261203.json").read_text())
    writer = None
    for key, dataset in (("results", "TriviaQA"), ("popqa", "PopQA")):
        for result in report[key]:
            if result["holm"]["H2"] >= 0.05:
                continue
            rows = []
            for split in result["split"].split(","):
                with (Path(result["run"]) / f"trace_{split}.jsonl").open() as source:
                    rows.extend(
                        row for row in map(json.loads, source) if row["group"] == "flip"
                    )
            row = dict(dataset=dataset, model=result["model"])
            row.update(
                overlap_summary(
                    rows,
                    result,
                    samples=protocol["hypotheses"]["bootstrap"]["samples"],
                    seed=protocol["seed"],
                )
            )
            if writer is None:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
