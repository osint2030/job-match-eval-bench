"""Judge calibration: how well do the LLM judges agree with human scores?

Compares judge versions on hand-scored pairs. Agreement is quadratic-weighted Cohen's kappa and
Spearman correlation with bootstrap intervals. The "conservative judge" bias is the mean signed
error (judge minus human) on vocabulary-mismatch pairs: negative means the judge under-scores
matches whose wording differs from the query.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable

import numpy as np

from jobmatch.judge import JUDGE_PROMPTS, RelevanceJudgment
from jobmatch.metrics import bootstrap_ci, spearman, weighted_kappa
from jobmatch.parallel import pmap
from jobmatch.schemas import GoldenLabel, Job, Query

JudgeFn = Callable[[str, Job], RelevanceJudgment]


def prompt_fingerprint(version: str) -> str:
    """Short hash of a judge prompt, recorded with results so a changed prompt is detectable."""
    return hashlib.sha256(JUDGE_PROMPTS[version].encode()).hexdigest()[:12]


def judge_pairs(
    judge_fn: JudgeFn, labels: list[GoldenLabel], queries: list[Query], jobs: list[Job],
    workers: int = 1,
) -> list[int]:
    q_by_id, j_by_id = {q.id: q for q in queries}, {j.id: j for j in jobs}
    return pmap(
        lambda g: judge_fn(q_by_id[g.query_id].text, j_by_id[g.job_id]).score, labels, workers
    )


def confusion(human: list[int], judge: list[int]) -> list[list[int]]:
    """4x4 counts: rows are the human score, columns the judge score."""
    m = [[0] * 4 for _ in range(4)]
    for h, j in zip(human, judge, strict=True):
        m[h][j] += 1
    return m


def _signed(human: np.ndarray, judge: np.ndarray) -> dict:
    if len(human) == 0:
        return {"n": 0, "mean_signed_error": None, "ci": None}
    lo, hi = bootstrap_ci(lambda h, j: float(np.mean(j - h)), human, judge, n_boot=5000)
    return {"n": len(human), "mean_signed_error": float(np.mean(judge - human)), "ci": [lo, hi]}


def agreement(human: list[int], judge: list[int], strata: list[str], seed: int = 0) -> dict:
    h, j = np.asarray(human), np.asarray(judge)
    k_lo, k_hi = bootstrap_ci(weighted_kappa, h, j, n_boot=5000, seed=seed)
    s_lo, s_hi = bootstrap_ci(spearman, h, j, n_boot=5000, seed=seed)
    vocab = np.array([s == "vocab_mismatch" for s in strata])
    return {
        "n": len(h),
        "kappa": weighted_kappa(h, j),
        "kappa_ci": [k_lo, k_hi],
        "spearman": spearman(h, j),
        "spearman_ci": [s_lo, s_hi],
        "mean_signed_error": float(np.mean(j - h)),
        "mean_abs_error": float(np.mean(np.abs(j - h))),
        "exact_match": float(np.mean(j == h)),
        "vocab_mismatch": _signed(h[vocab], j[vocab]),
        "other": _signed(h[~vocab], j[~vocab]),
        "confusion": confusion(human, judge),
        "scores": list(map(int, judge)),
    }


def top_disagreements(
    labels: list[GoldenLabel], judge: list[int], n: int = 5
) -> list[dict]:
    rows = [
        {"query_id": g.query_id, "job_id": g.job_id, "stratum": g.stratum, "human": g.score,
         "judge": int(s), "error": int(s) - g.score, "note": g.note}
        for g, s in zip(labels, judge, strict=True)
    ]
    return sorted(rows, key=lambda r: (-abs(r["error"]), r["query_id"], r["job_id"]))[:n]


def calibrate(
    labels: list[GoldenLabel],
    queries: list[Query],
    jobs: list[Job],
    judges: dict[str, JudgeFn],
    workers: int = 1,
    seed: int = 0,
) -> dict:
    """Run every judge on the labelled pairs and compare each with the human scores."""
    human = [g.score for g in labels]
    strata = [g.stratum for g in labels]
    scores = {v: judge_pairs(fn, labels, queries, jobs, workers) for v, fn in judges.items()}

    result: dict = {
        "n": len(labels),
        "fingerprints": {v: prompt_fingerprint(v) for v in judges if v in JUDGE_PROMPTS},
        "versions": {v: agreement(human, s, strata, seed) for v, s in scores.items()},
        "disagreements": {v: top_disagreements(labels, s) for v, s in scores.items()},
    }
    if "v1" in scores and "v2" in scores:
        h, a, b = np.asarray(human), np.asarray(scores["v1"]), np.asarray(scores["v2"])
        lo, hi = bootstrap_ci(
            lambda hh, aa, bb: weighted_kappa(hh, bb) - weighted_kappa(hh, aa),
            h, a, b, n_boot=5000, seed=seed,
        )
        v1_bias = result["versions"]["v1"]["vocab_mismatch"]["mean_signed_error"]
        v2_bias = result["versions"]["v2"]["vocab_mismatch"]["mean_signed_error"]
        result["comparison"] = {
            "kappa_v2_minus_v1": weighted_kappa(h, b) - weighted_kappa(h, a),
            "kappa_diff_ci": [lo, hi],
            "vocab_bias_v1": v1_bias,
            "vocab_bias_v2": v2_bias,
            "v2_less_biased_on_vocab_mismatch": (
                None if v1_bias is None or v2_bias is None else abs(v2_bias) < abs(v1_bias)
            ),
        }
    return result


def _fmt_ci(ci: list[float] | None) -> str:
    return "n/a" if not ci else f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def format_markdown(result: dict, title: str = "Judge calibration") -> str:
    intro = (
        f"{result['n']} human-scored pairs. Signed error = judge - human; "
        "negative means the judge under-scores."
    )
    header = (
        "| Judge | kappa (95% CI) | Spearman (95% CI) | mean signed error | "
        "signed error, vocab-mismatch pairs (95% CI) | exact match |"
    )
    lines = [f"# {title}", "", intro, "", header, "|---|---|---|---|---|---|"]
    for v, r in result["versions"].items():
        vm = r["vocab_mismatch"]
        vocab = "n/a"
        if vm["mean_signed_error"] is not None:
            vocab = f"{vm['mean_signed_error']:+.2f} {_fmt_ci(vm['ci'])} (n={vm['n']})"
        kappa = f"{r['kappa']:.2f} {_fmt_ci(r['kappa_ci'])}"
        rho = f"{r['spearman']:.2f} {_fmt_ci(r['spearman_ci'])}"
        lines.append(
            f"| {v} | {kappa} | {rho} | {r['mean_signed_error']:+.2f} | {vocab} | "
            f"{r['exact_match']:.0%} |"
        )
    if "comparison" in result:
        c = result["comparison"]
        diff = f"{c['kappa_v2_minus_v1']:+.2f} {_fmt_ci(c['kappa_diff_ci'])}"
        lines += ["", f"kappa(v2) - kappa(v1) = {diff}"]
    prints = ", ".join(f"{v}={h}" for v, h in result["fingerprints"].items())
    lines += ["", f"Prompt fingerprints: {prints}", "", "## Largest disagreements"]
    for v, rows in result["disagreements"].items():
        lines += ["", f"**{v}**", "", "| query | job | stratum | human | judge |", "|---|---|---|---|---|"]
        lines += [
            f"| {r['query_id']} | {r['job_id']} | {r['stratum']} | {r['human']} | {r['judge']} |"
            for r in rows
        ]
    return "\n".join(lines) + "\n"
