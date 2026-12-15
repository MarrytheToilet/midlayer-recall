"""Run in the unpacked numerical supplement with Python, NumPy and SciPy."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp

from scripts.audit_flip_choices import holm
from scripts.audit_flip_switch import outcomes, propose, tune

DATA = Path("numeric")
CHECKS = Path("checks")


def read(name):
    with (CHECKS / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def check_margins():
    eligible = 0
    for item in json.loads((DATA / "index.json").read_text()):
        ds, name = item["dataset"], item["model"]
        with np.load(DATA / f"{ds}_{name}_margins.npz") as data:
            rows = data["rows"]
        flip = rows[:, 2].astype(bool)
        cf, cw, wf = rows[flip, 4:7].T
        raw = rows[flip, 7:]
        d = (cw > 0).astype(float) - (wf < 0)
        raw_d = (raw[:, 1] > 0).astype(float) - (raw[:, 2] < 0)
        np.testing.assert_allclose(
            [rows[~flip, 4].mean(), cf.mean(), d.mean(), raw_d.mean()],
            [item[k] for k in ("control", "flip", "excess", "raw_excess")],
            atol=1e-10,
        )
        assert (holm(item["raw_p"])["H2"] < 0.05) == item["eligible"]
        if not item["eligible"]:
            continue
        eligible += 1

        def match(table):
            return [r for r in read(table) if r["dataset"] == ds and r["model"] == name]

        (overlap,) = match("paired_overlap")
        joint = (cw > 0) & (cf > item["delta"])
        assert joint.sum() == int(overlap["overlap"])
        draws = np.random.default_rng(20261203).integers(len(d), size=(10000, len(d)))
        for value, field, units in [(d, "excess", "pp"), (joint, "overlap", "pct")]:
            lo, hi = 100 * np.percentile(value[draws].mean(1), [5, 95])
            np.testing.assert_allclose(
                [lo, hi],
                [float(overlap[f"{field}_{k}_{units}"]) for k in ("low", "high")],
            )
        for r in match("thresholds"):
            p = dict(item["raw_p"])
            p["H3"] = ttest_1samp(cf, float(r["delta"]), alternative="less").pvalue
            p["H6"] = ttest_1samp(
                d, float(r["cutoff"]) / 100, alternative="less"
            ).pvalue
            adj = holm(p)
            np.testing.assert_allclose(
                [adj["H2"], adj["H3"], adj["H6"]],
                [float(r[k + "_p"]) for k in ("control", "margin", "excess")],
                atol=1e-10,
            )
        print(
            ds, name, round(100 * d.mean(), 2), "pp,", int(joint.sum()), "joint events"
        )
    assert eligible == 6


def check_foils():
    records = read("full_items")
    for row in read("full_foils"):
        chosen = [
            r
            for r in records
            if all(r[k] == row[k] for k in ("dataset", "readout", "foil"))
        ]
        errors = [r for r in chosen if r["group"] == "flip"]
        control = [float(r["cf"]) for r in chosen if r["group"] == "control"]
        assert len(errors) == int(row["flips"]) and len(control) == int(
            row["control_n"]
        )
        diff = np.array([float(r["c_lead"]) - float(r["f_lead"]) for r in errors])
        np.testing.assert_allclose(
            [
                100 * diff.mean(),
                np.mean(control),
                np.mean([float(r["cf"]) for r in errors]),
            ],
            [float(row[k]) for k in ("excess_pp", "control_margin", "flip_margin")],
            atol=1e-10,
        )
        assert all(int(r["raw_disagree"]) == 0 for r in chosen if r["readout"] == "raw")
    print("Foil checks passed on 512 flips and 777 controls.")


def check_selectors():
    settings = json.loads((CHECKS / "switch_settings.json").read_text())
    totals = np.zeros((2, 3), dtype=int)
    for model in dict.fromkeys(c["model"] for c in settings):

        def load(split):
            with np.load(DATA / f"TriviaQA_{model}_{split}.npz") as z:
                return dict(z)

        val = load("validation")
        selected = [s for s in settings if s["model"] == model]
        for cfg in selected:
            n = cfg["pool"]
            fitted = tune(*(val[k][:, :n] for k in ("ll", "probe", "em")))
            assert all(cfg[k] == v for k, v in fitted.items())
        test = load("confirmation")
        for cfg in selected:
            n = cfg["pool"]
            score, probe = (test[k][:, :n] for k in ("ll", "probe"))
            best, gap = propose(score, probe, cfg["weight"])
            choices = {
                "sum": score.argmax(1),
                "probe": probe.argmax(1),
                "mix": best,
                "switch": np.where(gap > cfg["threshold"], best, 0),
            }
            for r in read("switch"):
                if r["model"] == model and int(r["pool"]) == n:
                    assert outcomes(test["em"], choices[r["rule"]]) == (
                        int(r["gains"]),
                        int(r["losses"]),
                    )
        a = {k: np.concatenate((val[k], test[k])) for k in val}
        idx = np.arange(len(a["ll"]))
        choices = {
            "prefix": a["ll"].argmax(1),
            "with_stop": (a["ll"] + a["stop"]).argmax(1),
            "shortest": np.lexsort(
                (
                    a["original"],
                    -a["first"],
                    np.where(a["length"] > 0, a["length"], 999),
                )
            )[:, 0],
        }
        for r in read("selectors"):
            if r["model"] == model:
                choice = choices[r["rule"]]
                assert outcomes(a["em"], choice) == (int(r["gains"]), int(r["losses"]))
                np.testing.assert_allclose(
                    100 * (a["f1"][idx, choice] - a["f1"][:, 0]).mean(),
                    float(r["f1_change_points"]),
                )
        good = np.where(a["em"], a["probe"], -np.inf).max(1)
        bad = np.where(a["em"], -np.inf, a["probe"]).max(1)
        single = a["probe"][idx, a["rival"]]
        for g in (0, 1):
            mask = (a["rival"] >= 0) & (a["em"][:, 0] == g)
            totals[g] += [
                ((good > single) & mask).sum(),
                ((good > bad) & mask).sum(),
                mask.sum(),
            ]
    assert totals.tolist() == [[1024, 541, 1546], [3286, 2582, 3384]]
    print(
        "Reproduced one-rival and full-pool wins, boundary checks and 20 switch settings."
    )


if __name__ == "__main__":
    check_margins()
    check_foils()
    check_selectors()
    print("All numerical checks passed.")
