import json

import numpy as np
import pytest

from jobmatch.hypotheses import (
    CONFIRMED,
    PENDING,
    REJECTED,
    evaluate_all,
    format_markdown,
    h1,
    h2,
    h3,
)
from jobmatch.schemas import Query
from jobmatch.significance import add_comparisons, compare_two

QUERIES = [
    Query(id=f"q-{i:02d}", type="explicit" if i < 20 else "implicit", family="f", seniority="mid",
          text="t", intended_job_ids=["a"])
    for i in range(40)
]


def result_with(scores: dict[str, tuple[float, float]], rng=None):
    """scores: pipeline -> (explicit mean, implicit mean); per-query values get small noise."""
    rng = rng or np.random.default_rng(0)
    pipelines = {}
    for name, (ex, im) in scores.items():
        per_query = {q.id: {"ndcg@10": float(np.clip((ex if q.type == "explicit" else im)
                                                      + rng.normal(0, 0.02), 0, 1))}
                     for q in QUERIES}
        pipelines[name] = {"per_query": per_query}
    return add_comparisons({"pipelines": pipelines}, QUERIES)


def by_id(verdicts):
    return {v["id"]: v for v in verdicts}


def test_compare_two_reports_difference_interval_and_relative_gain():
    a = {q.id: {"ndcg@10": 0.6} for q in QUERIES}
    b = {q.id: {"ndcg@10": 0.4} for q in QUERIES}
    c = compare_two(a, b, [q.id for q in QUERIES])
    assert c["diff"] == pytest.approx(0.2) and c["relative"] == pytest.approx(0.5)
    assert c["ci"][0] > 0 and c["significant"] is True and c["n"] == 40


def test_add_comparisons_covers_baseline_and_previous_for_every_subset():
    r = result_with({"bm25": (0.6, 0.3), "hybrid": (0.65, 0.5), "full": (0.7, 0.7)})
    comps = r["comparisons"]
    assert set(comps["vs_baseline"]) == {"hybrid", "full"}
    assert set(comps["vs_previous"]) == {"hybrid", "full"} and comps["vs_previous"]["full"]["previous"] == "hybrid"
    assert comps["vs_baseline"]["full"]["implicit"]["n"] == 20
    assert comps["vs_baseline"]["full"]["implicit"]["diff"] == pytest.approx(0.4, abs=0.03)
    json.dumps(r)  # serialisable


def test_h1_confirmed_when_expansion_wins_big_on_implicit_without_hurting_explicit():
    r = result_with({"bm25": (0.60, 0.30), "hybrid": (0.60, 0.45), "hybrid_rerank": (0.62, 0.50),
                     "full": (0.61, 0.62)})
    v = by_id(h1(r))
    assert v["H1a"]["status"] == CONFIRMED and v["H1b"]["status"] == CONFIRMED
    assert v["H1c"]["status"] == CONFIRMED and "expansion adds value" in v["H1c"]["evidence"]


def test_h1a_rejected_when_the_relative_gain_is_below_15_percent():
    r = result_with({"bm25": (0.60, 0.50), "hybrid": (0.60, 0.52), "hybrid_rerank": (0.6, 0.53),
                     "full": (0.60, 0.54)})  # +8% relative
    a = by_id(h1(r))["H1a"]
    assert a["status"] == REJECTED and "relative +" in a["evidence"]
    assert float(a["evidence"].split("relative +")[1].split("%")[0]) < 15


def test_h1b_rejected_when_exact_queries_get_clearly_worse():
    r = result_with({"bm25": (0.80, 0.30), "hybrid": (0.7, 0.4), "hybrid_rerank": (0.7, 0.5),
                     "full": (0.60, 0.60)})
    assert by_id(h1(r))["H1b"]["status"] == REJECTED


def test_h1c_says_reranking_is_enough_when_expansion_adds_nothing():
    r = result_with({"bm25": (0.60, 0.30), "hybrid": (0.62, 0.50), "hybrid_rerank": (0.65, 0.65),
                     "full": (0.65, 0.65)})
    c = by_id(h1(r))["H1c"]
    assert c["status"] == REJECTED and "re-ranking is enough" in c["evidence"]


def test_everything_is_pending_when_results_are_missing():
    for fn_result in (h1(None), h1({"pipelines": {}}), h2(None), h3(None, None)):
        assert all(v["status"] == PENDING for v in fn_result)
    only_bm25 = result_with({"bm25": (0.6, 0.3), "hybrid": (0.6, 0.4)})
    v = by_id(h1(only_bm25))
    assert v["H1a"]["status"] == PENDING and v["H1c"]["status"] == CONFIRMED


def calibration(b1, b2, k1, k2):
    def version(b, k):
        ci = None if b is None else [b - 0.3, b + 0.3]
        return {"kappa": k, "kappa_ci": [k - 0.1, k + 0.1],
                "vocab_mismatch": {"n": 10, "mean_signed_error": b, "ci": ci}}
    return {"versions": {"v1": version(b1, k1), "v2": version(b2, k2)}, "comparison": {}}


def test_h2_confirmed_when_v1_is_conservative_and_v2_fixes_it():
    v = by_id(h2(calibration(-1.2, -0.2, 0.5, 0.8)))
    assert all(x["status"] == CONFIRMED for x in v.values())


def test_h2a_is_not_confirmed_when_v1_shows_no_negative_bias():
    v = by_id(h2(calibration(+0.1, 0.0, 0.8, 0.8)))
    assert v["H2a"]["status"] == REJECTED
    assert v["H2c"]["status"] == CONFIRMED  # equal kappa still satisfies ">="


def test_h2_handles_a_golden_set_without_vocabulary_mismatch_pairs():
    cal = calibration(None, None, 0.5, 0.8)
    v = by_id(h2(cal))
    assert v["H2a"]["status"] == PENDING and v["H2c"]["status"] == CONFIRMED


def bench_for_h3(g_rr, g_full, p95=120.0, cost=0.0):
    def entry(ndcg, latency=True):
        e = {"all": {"ndcg@10": ndcg}}
        if latency:
            e["latency"] = {"total_ms": {"p95": p95}, "cost_per_1k_queries_usd": cost}
        return e
    return {"pipelines": {"bm25": entry(0.5), "hybrid_rerank": entry(0.5 + g_rr),
                          "full": entry(0.5 + g_full)}}


def test_h3a_needs_80_percent_of_the_gain_fast_and_free():
    assert by_id(h3(bench_for_h3(0.16, 0.20), None))["H3a"]["status"] == CONFIRMED  # 80%
    assert by_id(h3(bench_for_h3(0.10, 0.20), None))["H3a"]["status"] == REJECTED  # 50%
    assert by_id(h3(bench_for_h3(0.19, 0.20, p95=1500), None))["H3a"]["status"] == REJECTED
    assert by_id(h3(bench_for_h3(0.19, 0.20, cost=0.05), None))["H3a"]["status"] == REJECTED
    assert by_id(h3(bench_for_h3(0.1, -0.05), None))["H3a"]["status"] == PENDING  # no gain to retain


def frontier(r20, r100, d256):
    def row(dim, depth, ndcg):
        return {"dim": dim, "rerank_depth": depth, "expansion": False, "ndcg@10": ndcg}
    return {"rows": [row(768, 20, r20), row(768, 100, r100), row(256, 20, d256)]}


def test_h3b_and_h3c_use_the_frontier_rows():
    v = by_id(h3(None, frontier(0.700, 0.710, 0.690)))
    assert v["H3b"]["status"] == CONFIRMED and v["H3c"]["status"] == CONFIRMED
    v = by_id(h3(None, frontier(0.700, 0.760, 0.640)))
    assert v["H3b"]["status"] == REJECTED and v["H3c"]["status"] == REJECTED
    assert by_id(h3(None, {"rows": []}))["H3b"]["status"] == PENDING


def test_evaluate_all_returns_every_hypothesis_and_markdown_is_generated():
    verdicts = evaluate_all(None, None, None)
    assert [v["id"] for v in verdicts] == ["H1a", "H1b", "H1c", "H2a", "H2b", "H2c", "H3a", "H3b", "H3c"]
    md = format_markdown(verdicts)
    assert md.startswith("# Hypothesis outcomes") and md.count("_pending_") == 9
    full = format_markdown(evaluate_all(
        result_with({"bm25": (0.6, 0.3), "hybrid": (0.6, 0.45), "hybrid_rerank": (0.6, 0.5), "full": (0.6, 0.6)}),
        calibration(-1.0, -0.1, 0.4, 0.8), frontier(0.7, 0.71, 0.69)))
    assert "_pending_" not in full.split("H3a")[0]  # H1 and H2 all have verdicts
