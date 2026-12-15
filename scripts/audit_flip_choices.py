"""Recompute two descriptive sensitivity checks from the archived predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp


def holm(values):
    order = sorted(values, key=values.get)
    adj, running = {}, 0.0
    for k, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - k) * values[name]))
        adj[name] = running
    return adj


def reader(summary, prefix):
    for split in summary["split"].split(","):
        with (Path(summary["run"]) / f"{prefix}_{split}.jsonl").open() as file:
            yield from map(json.loads, file)


def thresholds(result, dataset):
    rows = [q for q in reader(result, "trace") if q["group"] == "flip"]
    assert len(rows) == result["n_flip"]
    mid = result["mid_layers"]
    cf = np.asarray([q["lens_cf"] for q in rows])[:, mid].mean(axis=1)
    cw = np.asarray([q["lens_cw"] for q in rows])[:, mid].mean(axis=1)
    wf = np.asarray([q["lens_wf"] for q in rows])[:, mid].mean(axis=1)
    leads = (cw > 0).astype(float) - (wf < 0).astype(float)
    np.testing.assert_allclose(
        [cf.mean(), leads.mean()], [result["H3"]["mean"], result["H6"]["excess"]]
    )
    raw = {name: result[name]["p"] for name in result["holm"]}
    for scale in (0.25, 0.50, 0.75):
        delta = result["H3"]["margin"] * (scale / 0.5)
        for cutoff in (5, 10, 15):
            raw["H3"] = ttest_1samp(cf, delta, alternative="less").pvalue
            raw["H6"] = ttest_1samp(leads, cutoff / 100, alternative="less").pvalue
            adj = holm(raw)
            if scale == 0.5 and cutoff == 10:
                for h in adj:
                    np.testing.assert_allclose(adj[h], result["holm"][h], atol=1e-11)
            yield dict(
                dataset=dataset,
                model=result["model"],
                scale=scale,
                cutoff=cutoff,
                delta=delta,
                margin=cf.mean(),
                excess=100 * leads.mean(),
                control_p=adj["H2"],
                margin_p=adj["H3"],
                excess_p=adj["H6"],
                below_both=bool(
                    adj["H2"] < 0.05 and adj["H3"] < 0.05 and adj["H6"] < 0.05
                ),
                above_both=bool(cf.mean() > delta and leads.mean() > cutoff / 100),
            )


def select(candidates):
    usable = [x for x in candidates if x["scorable"] and x["answer_token_ids"]]
    ended = [x for x in usable if x["eos_logprob"] is not None]
    if not usable:
        raise ValueError("Empty pool")
    return {
        "prefix": max(usable, key=lambda c: c["ll_sum"]),
        "with_stop": max(ended, key=lambda c: c["ll_sum"] + c["eos_logprob"])
        if ended
        else candidates[0],
        "shortest": min(
            usable, key=lambda c: (len(c["answer_token_ids"]), -c["token_logprobs"][0])
        ),
    }


def selection(result):
    records = []
    for row in reader(result, "pools"):
        pool = row["candidates"]
        preds = select(pool)
        assert (
            preds["prefix"] == pool[row["evaluation"]["selection"]["ll_sum"]["index"]]
        )
        records.append(
            (
                pool[0],
                preds,
                not any(c["scorable"] and c["eos_logprob"] is not None for c in pool),
            )
        )
    assert len(records) == 1500
    for rule in records[0][1]:
        gains = sum(p[rule]["em"] > g["em"] for g, p, _ in records)
        losses = sum(p[rule]["em"] < g["em"] for g, p, _ in records)
        yield dict(
            model=result["model"],
            rule=rule,
            n=len(records),
            gains=gains,
            losses=losses,
            net=gains - losses,
            f1_change_points=100
            * np.mean([p[rule]["f1"] - g["f1"] for g, p, _ in records]),
            no_stop_pool=sum(missing for _, _, missing in records),
            changed_from_prefix=sum(p[rule] != p["prefix"] for _, p, _ in records),
        )


def write(path, rows):
    with path.open("w") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/flip_camera_revision/robustness")
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    results = json.loads(Path("reports/flip_confirm.json").read_text())
    sweep = [
        row
        for key, name in [("results", "TriviaQA"), ("popqa", "PopQA")]
        for r in results[key]
        if r["holm"]["H2"] < 0.05
        for row in thresholds(r, name)
    ]
    write(args.output / "thresholds.csv", sweep)
    write(
        args.output / "selectors.csv",
        [row for r in results["results"] for row in selection(r)],
    )
