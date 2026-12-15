"""Question/pair-weighted summaries for ordered hidden-state diagnostics."""

from collections import defaultdict
import numpy as np


def curve_stats(values, groups, samples=2000, seed=20261030):
    if not len(values):
        return {"count": 0, "mean": None, "median": None, "ci95_low": None, "ci95_high": None}
    values = np.asarray(values, dtype=np.float64)
    grouped = defaultdict(list)
    for row, group in zip(values, groups):
        grouped[group].append(row)
    sums = np.array([np.sum(rows, axis=0) for rows in grouped.values()])
    sizes = np.array([len(rows) for rows in grouped.values()])
    weights = np.random.default_rng(seed).multinomial(len(grouped), np.ones(len(grouped))/len(grouped), size=samples)
    estimates = (weights@sums)/(weights@sizes)[:, None]
    return {"count": len(values), "groups": len(grouped), "mean": values.mean(0).tolist(),
            "median": np.median(values, axis=0).tolist(), "ci95_low": np.quantile(estimates,.025,axis=0).tolist(),
            "ci95_high": np.quantile(estimates,.975,axis=0).tolist()}


def cosine(a, b):
    return np.sum(a*b, axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)).clip(1e-12)


def normalized_state(vector, gamma, epsilon):
    return vector*gamma/np.sqrt(np.mean(vector*vector,axis=-1,keepdims=True)+epsilon)
