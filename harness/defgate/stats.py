"""Statistics fixed by the preregistration: item-cluster bootstrap, Holm correction, exact McNemar.

The unit is the item. Callers pass one value per item (already the mean of its runs); for a pooled rate an
item passes (numerator, denominator) so that it is weighted by the number of cells it contributes.
"""
import math
import random

B = 10_000
SEED = 20261126


def bootstrap(values, stat, b=B, seed=SEED):
    """Resample items with replacement; return the point estimate, 95% percentile CI and the resampled stats."""
    rng = random.Random(seed)
    n = len(values)
    boots = sorted(stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(b))
    return stat(values), (boots[int(0.025 * b)], boots[int(0.975 * b) - 1]), boots


def mean(xs):
    return sum(xs) / len(xs)


def pooled(pairs):
    """Pooled rate over (numerator, denominator) pairs: each item weighted by its denominator."""
    return sum(p[0] for p in pairs) / sum(p[1] for p in pairs)


def p_less(boots, threshold):
    """One-sided bootstrap p for 'statistic < threshold'."""
    return (1 + sum(x >= threshold for x in boots)) / (len(boots) + 1)


def p_greater(boots, threshold):
    return (1 + sum(x <= threshold for x in boots)) / (len(boots) + 1)


def p_two_sided(boots, threshold):
    return min(1.0, 2 * min(p_less(boots, threshold), p_greater(boots, threshold)))


def holm(pvals):
    """Holm step-down adjusted p-values, same keys as the input dict."""
    order = sorted(pvals, key=pvals.get)
    adj, running = {}, 0.0
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvals[key]))
        adj[key] = running
    return adj


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p on discordant counts b (only first positive) and c (only second positive)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)
