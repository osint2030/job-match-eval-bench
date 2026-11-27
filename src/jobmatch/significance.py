"""Paired bootstrap comparisons between pipelines, on per-query NDCG@10."""

from __future__ import annotations

import numpy as np

from jobmatch.metrics import paired_bootstrap_diff_ci
from jobmatch.schemas import Query

METRIC = "ndcg@10"
SUBSETS = ("all", "explicit", "implicit")


def _ids(queries: list[Query], subset: str) -> list[str]:
    return [q.id for q in queries if subset == "all" or q.type == subset]


def compare_two(
    per_query_a: dict[str, dict], per_query_b: dict[str, dict], ids: list[str], seed: int = 0
) -> dict:
    """A minus B on the given queries: mean difference, 95% interval, and A relative to B."""
    a = np.array([per_query_a[i][METRIC] for i in ids])
    b = np.array([per_query_b[i][METRIC] for i in ids])
    diff, lo, hi = paired_bootstrap_diff_ci(a, b, n_boot=10_000, seed=seed)
    base = float(np.mean(b))
    return {
        "n": len(ids), "mean_a": float(np.mean(a)), "mean_b": base, "diff": diff,
        "ci": [lo, hi], "relative": (diff / base) if base > 0 else None,
        "significant": bool(lo > 0 or hi < 0),
    }


def add_comparisons(result: dict, queries: list[Query], baseline: str = "bm25", seed: int = 0) -> dict:
    """Add result["comparisons"]: every pipeline vs the baseline and vs the previous pipeline."""
    names = list(result["pipelines"])
    per_query = {n: result["pipelines"][n]["per_query"] for n in names}
    out: dict = {"metric": METRIC, "baseline": baseline, "vs_baseline": {}, "vs_previous": {}}
    for i, name in enumerate(names):
        if name != baseline and baseline in per_query:
            out["vs_baseline"][name] = {
                s: compare_two(per_query[name], per_query[baseline], _ids(queries, s), seed)
                for s in SUBSETS
            }
        if i > 0:
            prev = names[i - 1]
            out["vs_previous"][name] = {
                "previous": prev,
                **{s: compare_two(per_query[name], per_query[prev], _ids(queries, s), seed)
                   for s in SUBSETS},
            }
    result["comparisons"] = out
    return result
