"""Pack or recompute the main eight-rival PopQA results from paired counts."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from analyze_popqa_decoys import cases, summarize_contrasts, write_csv
from trace_qa.popqa_decoys import contrast, sha, uniform_pass

CONFIG = Path(__file__).resolve().parents[1] / "configs/popqa_decoys_20261227.json"
RULES = ("uniform", "top_final", "seeded")
SOURCES = ("relation", "same")


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def build(root, archive, cfg):
    """Save the two pools' sufficient counts and small independent cross-checks."""
    counts, strength = [], []
    scores = read_csv(root / "final_scores.csv")
    for model in cfg["models"]:
        folder = root / model
        d0 = json.loads((folder / "d0.json").read_text())
        metadata = json.loads((folder / "reference_metadata.json").read_text())
        if d0["model"] != model or d0["n"] != 24 or not d0["passed"]:
            raise ValueError(f"Missing successful D0 check for {model}")
        if metadata["protocol_sha256"] != sha(CONFIG):
            raise ValueError(f"Protocol mismatch for {model}")
        items = json.loads((folder / "reference_items.json").read_text())
        with np.load(folder / "reference.npz") as arrays:
            cases(items, dict(arrays), cfg, dict(model=model, arm="reference"), counts)
        rows = [r for r in scores if r["model"] == model]
        strength.append(
            dict(
                model=model,
                n=len(rows),
                **{
                    source: 100
                    * np.mean([float(r[key + "_at_least_target"]) for r in rows])
                    for source, key in zip(SOURCES, ("other", "same"))
                },
            )
        )
    comparisons = [
        r
        for r in read_csv(root / "comparisons.csv")
        if r["arm"] == "reference"
        and r["score"] == "raw_peak"
        and r["rule"] in RULES
        and int(r["k"]) == max(cfg["decoy_counts"])
    ]
    with ZipFile(archive, "x") as bundle:
        for name, rows in (
            ("counts", counts),
            ("comparisons", comparisons),
            ("strength", strength),
        ):
            text = io.StringIO()
            writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            bundle.writestr(
                ZipInfo(f"{name}.csv"), text.getvalue(), compress_type=ZIP_DEFLATED
            )
    print(sha(archive), archive)


def summarize(root, cfg):
    counts = read_csv(root / "counts.csv")
    k = max(cfg["decoy_counts"])
    summary, strength = [], []
    for model in cfg["models"]:
        rows = [r for r in counts if r["model"] == model]
        if not rows or len({r["question_id"] for r in rows}) != len(rows):
            raise ValueError(f"Missing or duplicated questions for {model}")
        results, strong = [], []
        for r in rows:
            passes, risk = [], []
            for source in SOURCES:
                n, peak, final, top, draw = (
                    int(r[f"{source}_{key}"])
                    for key in ("n", "peak_wins", "final_wins", "top_wins", "draw_wins")
                )
                passes.append(
                    [uniform_pass(peak, n, k), float(top == k), float(draw == k)]
                )
                risk.append(1 - uniform_pass(final, n, k))
            results.append(contrast(*passes))
            strong.append(risk)
        # The full analysis indexes question, readout, rule, rival count and statistic.
        tensor = np.array(results)[:, None, :, None, :]
        summary.extend(
            summarize_contrasts(
                tensor,
                dict(model=model, arm="reference"),
                cfg,
                ["raw_peak"],
                RULES,
                [k],
            )
        )
        strength.append(
            dict(
                model=model,
                n=len(rows),
                **dict(zip(SOURCES, 100 * np.mean(strong, axis=0))),
            )
        )
    write_csv(root / "comparisons.csv", summary)
    write_csv(root / "strength.csv", strength)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--pack", type=Path, help="Build a compact archive from a complete run"
    )
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    if args.pack:
        build(args.root, args.pack, cfg)
    else:
        summarize(args.root, cfg)
