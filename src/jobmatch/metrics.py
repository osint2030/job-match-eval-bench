"""Ranking and agreement metrics, implemented from scratch (numpy only).

Relevance grades are integers 0-3. All ranking metrics take the relevance grades of the
*retrieved* list in rank order. NDCG additionally takes the grades of the whole judged pool
for the query, so the ideal ranking is the best possible one, not the best of what was returned.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


# ---------------------------------------------------------------- ranking metrics
def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Discounted cumulative gain at k with exponential gain (2^rel - 1)."""
    rel = np.asarray(relevances, dtype=float)[:k]
    if rel.size == 0:
        return 0.0
    gains = np.power(2.0, rel) - 1.0
    discounts = np.log2(np.arange(2, rel.size + 2))
    return float(np.sum(gains / discounts))


def ndcg_at_k(ranked_rels: Sequence[float], pool_rels: Sequence[float], k: int) -> float:
    """NDCG@k normalised against the ideal ranking of the whole judged pool.

    `pool_rels` holds the grades of every judged document for the query (including those in
    `ranked_rels`). Returns 0.0 when the pool has no relevant document.
    """
    ideal = dcg_at_k(sorted(pool_rels, reverse=True), k)
    if ideal == 0.0:
        return 0.0
    return dcg_at_k(ranked_rels, k) / ideal


def precision_at_k(relevances: Sequence[float], k: int, threshold: int = 2) -> float:
    """Fraction of the top k that is relevant (grade >= threshold). Missing ranks count as misses."""
    if k <= 0:
        return 0.0
    rel = np.asarray(relevances, dtype=float)[:k]
    return float(np.sum(rel >= threshold) / k)


def reciprocal_rank(relevances: Sequence[float], threshold: int = 2) -> float:
    """1 / rank of the first relevant (grade >= threshold) result, 0.0 if there is none."""
    for i, r in enumerate(relevances, start=1):
        if r >= threshold:
            return 1.0 / i
    return 0.0


def recall_at_k(ranked_ids: Sequence[str], target_ids: Sequence[str], k: int) -> float:
    """Fraction of the intended target documents found in the top k (judge-independent check)."""
    targets = set(target_ids)
    if not targets:
        return 0.0
    return len(targets.intersection(ranked_ids[:k])) / len(targets)


# ---------------------------------------------------------------- agreement metrics
def weighted_kappa(
    a: Sequence[int], b: Sequence[int], n_categories: int = 4, weights: str = "quadratic"
) -> float:
    """Cohen's kappa for ordinal labels 0..n_categories-1.

    weights: "quadratic" (default), "linear" or "none" (plain kappa).
    Returns 1.0 for two identical constant raters, where kappa is otherwise undefined.
    """
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("a and b must be non-empty and the same length")
    if a.min() < 0 or b.min() < 0 or a.max() >= n_categories or b.max() >= n_categories:
        raise ValueError(f"labels must be in 0..{n_categories - 1}")

    observed = np.zeros((n_categories, n_categories))
    np.add.at(observed, (a, b), 1.0)
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / a.size

    idx = np.arange(n_categories)
    dist = np.abs(idx[:, None] - idx[None, :]).astype(float)
    if weights == "quadratic":
        w = dist**2
    elif weights == "linear":
        w = dist
    elif weights == "none":
        w = (dist > 0).astype(float)
    else:
        raise ValueError(f"unknown weights: {weights}")

    num = float(np.sum(w * observed))
    den = float(np.sum(w * expected))
    if den == 0.0:
        return 1.0 if num == 0.0 else 0.0
    return 1.0 - num / den


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks with ties given their average rank."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation (Pearson on average ranks). NaN if either input is constant."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.size < 2:
        raise ValueError("a and b must have the same length of at least 2")
    ra, rb = _average_ranks(a), _average_ranks(b)
    if np.all(ra == ra[0]) or np.all(rb == rb[0]):
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------- uncertainty
def bootstrap_ci(
    stat: Callable[..., float],
    *arrays: Sequence[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for stat(*arrays), resampling rows jointly (paired).

    Resamples where the statistic is NaN are dropped.
    """
    arrs = [np.asarray(x) for x in arrays]
    n = len(arrs[0])
    if n == 0 or any(len(x) != n for x in arrs):
        raise ValueError("arrays must be non-empty and the same length")
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        s = stat(*[x[idx] for x in arrs])
        if not np.isnan(s):
            stats.append(s)
    if not stats:
        return (float("nan"), float("nan"))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_bootstrap_diff_ci(
    a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of (a - b) over paired per-query scores with its bootstrap interval.

    Returns (mean_diff, lo, hi). An interval that excludes 0 supports a real difference.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    lo, hi = bootstrap_ci(
        lambda x, y: float(np.mean(x - y)), a, b, n_boot=n_boot, alpha=alpha, seed=seed
    )
    return float(np.mean(a - b)), lo, hi
