# Pre-registered hypotheses

Written on 2026-11-20, **before** any benchmark number was computed or read. Each hypothesis states
the comparison, the metric, and the rule for calling it confirmed. Outcomes are filled in at the
bottom after the final run (Task 16) and never edited above the line.

Data: 200 synthetic job postings, 50 queries (25 explicit keyword queries, 25 implicit resume-style
queries). Metric: NDCG@10 on labels from the frozen Judge v2, unless stated. Intervals are paired
bootstrap 95% over queries.

## H1 — Scenario 1: vocabulary mismatch

Pipelines: `bm25` (baseline), `hybrid`, `hybrid_rerank`, `full` (LLM query expansion + `hybrid_rerank`).

- **H1a (primary).** On the 25 implicit queries, `full` improves NDCG@10 over `bm25` by at least 15%
  relative: `(full - bm25) / bm25 >= 0.15`, and the 95% interval of the paired difference excludes 0.
- **H1b (no harm to exact queries).** On the 25 explicit queries, `full` is not worse than `bm25`:
  the mean paired difference is `>= -0.02` and the 95% interval does not lie entirely below 0.
- **H1c (where the gain comes from).** On implicit queries, `hybrid` beats `bm25` (interval excludes 0).
  Query expansion adds value beyond re-ranking only if `full > hybrid_rerank` with an interval
  excluding 0; otherwise the conclusion is "re-ranking is enough", and it is reported as such.

Known limitation stated in advance: the descriptive postings and the implicit queries were generated
from the same capability phrases, so BM25 can match them lexically. The vocabulary gap exists mainly
between implicit queries and the 7 literal postings per family, and between explicit queries and the
7 descriptive ones. This is expected to shrink BM25's measured weakness; if H1a fails, this is the
first suspect and is checked in the error analysis before anything else.

## H2 — Scenario 2: the conservative judge

Golden set: 30 hand-scored pairs (8+ of them vocabulary-mismatch pairs). Judge v1 = plain prompt,
Judge v2 = rubric prompt. Agreement is quadratic-weighted Cohen's kappa with a bootstrap interval.

- **H2a.** On the vocabulary-mismatch pairs, Judge v1 has a negative mean signed error against the
  human scores (it under-scores matches whose wording differs): `mean(v1 - human) < 0`.
- **H2b.** Judge v2 has a smaller absolute mean signed error on those pairs than v1.
- **H2c.** Overall weighted kappa of v2 is at least that of v1.

If v1 shows no such bias (the 3-pair spot check in Task 6 hinted it might not on easy cases), H2a is
reported as not confirmed and the judge is not described as biased. The v2 prompt is tuned only on
the 10 dev pairs; the 30 golden pairs are touched once, for the final measurement.

## H3 — Scenario 3: quality versus cost and latency

Latency is measured locally after warm-up; LLM latency is reported separately from local compute.

- **H3a.** `hybrid_rerank` with rerank depth 20 retains at least 80% of the NDCG@10 gain that `full`
  has over `bm25`, with p95 latency below 1 s and no LLM cost.
- **H3b.** Re-ranking only the top 20 instead of the top 100 changes NDCG@10 by less than 0.02.
- **H3c.** Truncating a Matryoshka-trained embedding (nomic-embed-text-v1.5) from 768 to 256
  dimensions costs less than 0.02 NDCG@10.

---

## Outcomes

Computed from the result files by `scripts/evaluate_hypotheses.py` and written to
`results/hypotheses_outcomes.md`. The rules above are applied as written; nothing is edited by hand.
