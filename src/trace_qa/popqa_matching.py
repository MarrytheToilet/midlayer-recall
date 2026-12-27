"""Score matching for the exploratory follow-up. Inputs are column indices."""

import math


def strongest_expected(scores, k):
    """Mean maximum across unordered k-subsets, including tied scores."""
    if not 1 <= k <= len(scores):
        raise ValueError(k)
    return sum(s * math.comb(j, k - 1) for j, s in enumerate(sorted(scores))
               if j >= k - 1) / math.comb(len(scores), k)


def disjoint_matched(a, b, scores, caliper):
    """Monotone one-to-one matching within a caliper on pre-sorted, disjoint banks."""
    if set(a) & set(b) or caliper < 0:
        raise ValueError("Require distinct rivals and a nonnegative caliper")
    i = j = 0
    x, y = [], []
    while i < len(a) and j < len(b):
        diff = scores[a[i]] - scores[b[j]]
        if abs(diff) <= caliper:
            x.append(a[i])
            y.append(b[j])
            i += 1
            j += 1
        elif diff > 0:
            i += 1
        else:
            j += 1
    return x, y


def nearest_disjoint(a, b, scores, caliper):
    """Maximize the number paired first, then minimize total absolute score distance."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    if set(a) & set(b) or caliper < 0:
        raise ValueError("Require distinct rivals and a nonnegative caliper")
    values = np.asarray(scores, dtype=float)
    costs = np.abs(values[a, None] - values[None, b])
    penalty = (1 + caliper) * (1 + min(len(a), len(b)))
    i, j = linear_sum_assignment(np.where(costs <= caliper, costs, penalty))
    take = costs[i, j] <= caliper
    return [a[t] for t in i[take]], [b[t] for t in j[take]]
