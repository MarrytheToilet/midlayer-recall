"""Tune a descriptive switch rule on validation, then evaluate it on confirmation."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .audit_flip_choices import write
else:
    from audit_flip_choices import write

COEFFICIENTS = (0.0, 0.01, 0.1, 1.0)
SIZES = (2, 5, 10, 37)


def data(name, split):
    offset = 0 if split == "validation" else 500
    count = 500 if offset == 0 else 1000
    with np.load(Path("outputs/flip_supp") / name / "probe_test_scores.npz") as z:
        meta, score = z["s1_meta"], z["s1"]
    assert np.all(np.diff(meta[:, 0]) >= 0)
    pools = Path("outputs/flip") / name / f"pools_{split}.jsonl"
    ll = np.full((count, 37), -np.inf)
    probe = np.full_like(ll, -np.inf)
    em = np.zeros_like(ll, dtype=int)
    with pools.open() as f:
        for i, row in enumerate(map(json.loads, f)):
            start, end = np.searchsorted(meta[:, 0], [i + offset, i + offset + 1])
            cs = row["candidates"]
            idx = [
                j for j, c in enumerate(cs) if c["scorable"] and c["answer_token_ids"]
            ]
            assert idx[0] == 0 and idx == meta[start:end, 1].tolist()
            assert [cs[j]["em"] for j in idx] == meta[start:end, 2].tolist()
            order = [0] + sorted(
                range(1, len(idx)), key=lambda j: -cs[idx[j]]["ll_mean"]
            )
            probe[i, : len(idx)] = score[start:end][order]
            ll[i, : len(idx)] = [cs[idx[j]]["ll_sum"] for j in order]
            em[i, : len(idx)] = [cs[idx[j]]["em"] for j in order]
    assert np.isfinite(ll[:, 0]).all()
    return ll, probe, em


def propose(ll, probe, weight):
    values = probe + weight * ll if weight else probe
    best = values.argmax(axis=1)
    return best, values[np.arange(len(best)), best] - values[:, 0]


def outcomes(labels, choice):
    d = labels[np.arange(len(labels)), choice] - labels[:, 0]
    return int((d > 0).sum()), int((d < 0).sum())


def tune(ll, probe, labels):
    _, budget = outcomes(labels, ll.argmax(axis=1))
    best = None
    for weight in COEFFICIENTS:
        pick, diff = propose(ll, probe, weight)
        for threshold in np.unique(np.r_[0.0, diff]):
            gains, losses = outcomes(labels, np.where(diff > threshold, pick, 0))
            if losses <= budget:
                key = (gains, -losses, -weight, float(threshold))
                if best is None or key > best:
                    best = key
    return dict(
        weight=-best[2],
        threshold=best[3],
        budget=budget,
        val_gains=best[0],
        val_losses=-best[1],
    )


def tune_all(models):
    configs = []
    for name in models:
        ll, probe, em = data(name, "validation")
        for n in SIZES:
            cfg = tune(ll[:, :n], probe[:, :n], em[:, :n])
            configs.append(dict(model=name, pool=n, **cfg))
    return configs


def score_all(models, configs):
    for name in models:
        ll, probe, em = data(name, "confirmation")
        for s in configs:
            if s["model"] != name:
                continue
            n = s["pool"]
            pick, diff = propose(ll[:, :n], probe[:, :n], s["weight"])
            for rule, selection in (
                ("sum", ll[:, :n].argmax(axis=1)),
                ("probe", probe[:, :n].argmax(axis=1)),
                ("mix", pick),
                ("switch", np.where(diff > s["threshold"], pick, 0)),
            ):
                gains, losses = outcomes(em, selection)
                yield dict(
                    model=name,
                    pool=n,
                    rule=rule,
                    gains=gains,
                    losses=losses,
                    net=gains - losses,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["tune", "evaluate"])
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/flip_camera_revision/robustness")
    )
    args = parser.parse_args()
    models = [
        r["model"]
        for r in json.loads(Path("reports/flip_confirm.json").read_text())["results"]
    ]
    settings = args.output / "switch_settings.json"
    if args.action == "tune":
        settings.write_text(json.dumps(tune_all(models), indent=2) + "\n")
    else:
        write(
            args.output / "switch.csv",
            list(score_all(models, json.loads(settings.read_text()))),
        )
