"""Small, source-backed summaries for scoring and intervention discovery checks."""

from collections import defaultdict
import numpy as np


def question_auc(scores, labels, tolerance=1e-6):
    """Correct-versus-wrong concordance within a question; ties receive half credit."""
    positive = [score for score, label in zip(scores, labels) if label]
    negative = [score for score, label in zip(scores, labels) if not label]
    if not positive or not negative:
        return None
    return sum(1 if a-b > tolerance else .5 if abs(a-b) <= tolerance else 0
               for a in positive for b in negative) / (len(positive)*len(negative))


def cluster_stats(values, groups, seed=20261030, samples=2000):
    if not values:
        return {"count": 0, "mean": None, "median": None, "positive_fraction": None, "ci95": None}
    grouped = defaultdict(list)
    for value, group in zip(values, groups):
        grouped[group].append(value)
    sums = np.array([sum(v) for v in grouped.values()])
    sizes = np.array([len(v) for v in grouped.values()])
    weights = np.random.default_rng(seed).multinomial(len(grouped), np.ones(len(grouped)) / len(grouped), size=samples)
    means = (weights @ sums) / (weights @ sizes)
    return {"count": len(values), "groups": len(grouped), "mean": float(np.mean(values)),
            "median": float(np.median(values)), "positive_fraction": float(np.mean(np.array(values) > 1e-6)),
            "ci95": np.quantile(means, [0.025, 0.975]).tolist()}


def summarize_methods(records):
    if not records:
        return {}
    methods = {}
    names = records[0]["selectors"].keys()
    groups = [r["group_id"] for r in records]
    for name in names:
        values = [r["selectors"][name]["em"] for r in records]
        delta = [value - r["selectors"]["greedy"]["em"] for value, r in zip(values, records)]
        methods[name] = {"correct": sum(values), "denominator": len(values), "accuracy": sum(values) / len(values),
                         "ci95": cluster_stats(values, groups)["ci95"],
                         "gains": sum(d > 0 for d in delta), "losses": sum(d < 0 for d in delta),
                         "net_gain": sum(delta), "paired_difference": cluster_stats(delta, groups)}
    return methods


def summarize_local(records):
    keys = sorted({r["component"] for r in records})
    result = {}
    for key in keys:
        result[key] = {}
        for stratum, strict in (("H_clean", False), ("H_clean", True), ("native_correct_control", False)):
            chosen = [r for r in records if r["component"] == key and r["pair"]["stratum"] == stratum
                      and (not strict or r["pair"]["positive_is_canonical"])]
            group = [r["group_id"] for r in chosen]
            label = stratum + ("_canonical" if strict else "")
            result[key][label] = {field: cluster_stats([r[field] for r in chosen if r.get(field) is not None],
                                                       [r["group_id"] for r in chosen if r.get(field) is not None])
                                        for field in ("margin_E", "margin_random_E", "margin_specific_E", "margin_tail_E",
                                                      "margin_first_E", "margin_full_PMI", "margin_suffix_PMI")}
        for label, predicate in (
            ("H_clean_short_pair", lambda r: max(r["pair"]["positive_suffix_length"], r["pair"]["negative_suffix_length"]) <= 7),
            ("H_clean_matched_length", lambda r: abs(r["pair"]["positive_suffix_length"] - r["pair"]["negative_suffix_length"]) <= 1),
            ("H_clean_exact_foil_length", lambda r: r["foil_prompt_length_difference"] == 0),
        ):
            chosen = [r for r in records if r["component"] == key and r["pair"]["stratum"] == "H_clean" and predicate(r)]
            result[key][label] = {field: cluster_stats([r[field] for r in chosen], [r["group_id"] for r in chosen])
                                  for field in ("margin_E", "margin_random_E", "margin_specific_E")}
    return result
