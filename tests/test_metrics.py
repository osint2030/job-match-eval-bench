import math

import numpy as np
import pytest

from jobmatch.metrics import (
    bootstrap_ci,
    dcg_at_k,
    ndcg_at_k,
    paired_bootstrap_diff_ci,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    spearman,
    weighted_kappa,
)


def test_dcg_hand_computed():
    # Worked by hand: gains (2^r - 1) = [7, 0, 3]; discounts log2(2,3,4) = [1, 1.58496, 2]
    # DCG = 7 + 0 + 3/2 = 8.5
    assert dcg_at_k([3, 0, 2], 3) == pytest.approx(7 + 0 + 1.5)


def test_ndcg_perfect_and_worse_order():
    pool = [3, 2, 0, 0]
    assert ndcg_at_k([3, 2, 0], pool, 3) == pytest.approx(1.0)
    assert ndcg_at_k([2, 3, 0], pool, 3) < 1.0


def test_ndcg_penalises_missing_better_document():
    # A pipeline that returns only mediocre docs must not score 1.0 when a grade-3 doc exists.
    pool = [3, 1, 1]
    assert ndcg_at_k([1, 1], pool, 10) < 1.0
    # Normalising against the returned list only would give 1.0; against the pool it does not.
    assert ndcg_at_k([1, 1], [1, 1], 10) == pytest.approx(1.0)


def test_ndcg_edge_cases():
    assert ndcg_at_k([], [3, 2], 10) == 0.0
    assert ndcg_at_k([0, 0], [0, 0], 10) == 0.0
    assert ndcg_at_k([3], [3], 10) == pytest.approx(1.0)  # fewer than k results
    assert dcg_at_k([], 5) == 0.0


def test_ndcg_ties_do_not_matter():
    pool = [2, 2, 1]
    assert ndcg_at_k([2, 2, 1], pool, 3) == ndcg_at_k([2, 2, 1], pool, 3) == pytest.approx(1.0)


def test_precision_at_k_counts_missing_ranks_as_misses():
    assert precision_at_k([3, 2, 1, 0], 4) == 0.5
    assert precision_at_k([3], 5) == pytest.approx(0.2)
    assert precision_at_k([], 5) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank([0, 1, 2, 3]) == pytest.approx(1 / 3)
    assert reciprocal_rank([0, 1]) == 0.0
    assert reciprocal_rank([3]) == 1.0


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], ["b", "z"], 3) == 0.5
    assert recall_at_k(["a", "b", "c"], ["b"], 1) == 0.0
    assert recall_at_k(["a"], [], 5) == 0.0


KAPPA_A = [0, 1, 2, 3, 3, 2, 1, 0, 2, 2, 3, 1, 0, 1, 2, 3, 0, 0, 1, 2]
KAPPA_B = [0, 1, 3, 3, 2, 2, 0, 1, 2, 1, 3, 1, 0, 2, 2, 3, 1, 0, 1, 3]


@pytest.mark.parametrize("weights", ["quadratic", "linear", "none"])
def test_kappa_matches_sklearn(weights):
    sk = pytest.importorskip("sklearn.metrics")
    expected = sk.cohen_kappa_score(
        KAPPA_A, KAPPA_B, weights=None if weights == "none" else weights, labels=[0, 1, 2, 3]
    )
    assert weighted_kappa(KAPPA_A, KAPPA_B, weights=weights) == pytest.approx(expected, abs=1e-9)


def test_kappa_perfect_and_degenerate():
    assert weighted_kappa(KAPPA_A, KAPPA_A) == pytest.approx(1.0)
    assert weighted_kappa([2, 2, 2], [2, 2, 2]) == 1.0
    with pytest.raises(ValueError):
        weighted_kappa([0, 4], [0, 1])
    with pytest.raises(ValueError):
        weighted_kappa([], [])


def test_spearman_matches_scipy_with_ties():
    stats = pytest.importorskip("scipy.stats")
    expected = stats.spearmanr(KAPPA_A, KAPPA_B).statistic
    assert spearman(KAPPA_A, KAPPA_B) == pytest.approx(expected, abs=1e-9)


def test_spearman_edge_cases():
    assert spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(spearman([1, 1, 1], [1, 2, 3]))


def test_bootstrap_ci_is_deterministic_and_brackets_mean():
    x = np.array([0.1, 0.4, 0.5, 0.6, 0.9, 0.3, 0.7, 0.2])
    lo, hi = bootstrap_ci(lambda v: float(np.mean(v)), x, n_boot=2000, seed=1)
    assert (lo, hi) == bootstrap_ci(lambda v: float(np.mean(v)), x, n_boot=2000, seed=1)
    assert lo < x.mean() < hi


def test_paired_bootstrap_diff_detects_consistent_gain():
    a = np.linspace(0.5, 0.9, 30)
    b = a - 0.1
    mean, lo, hi = paired_bootstrap_diff_ci(a, b, n_boot=2000)
    assert mean == pytest.approx(0.1)
    assert lo > 0 and hi > 0


def test_paired_bootstrap_diff_interval_spans_zero_for_noise():
    rng = np.random.default_rng(0)
    a = rng.random(40)
    b = rng.random(40)
    _, lo, hi = paired_bootstrap_diff_ci(a, b, n_boot=2000)
    assert lo < 0 < hi
