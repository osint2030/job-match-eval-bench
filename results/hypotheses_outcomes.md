# Hypothesis outcomes

Verdicts are computed by `scripts/evaluate_hypotheses.py` from the decision rules in `results/hypotheses.md`. Nothing here is edited by hand.

| | Claim | Verdict | Evidence |
|---|---|---|---|
| H1a | On implicit queries, full beats bm25 by >= 15% relative NDCG@10 (interval excludes 0) | **not confirmed** | relative +2.2%, diff +0.021 [+0.011, +0.032], n=25 |
| H1b | On explicit queries, full is not worse than bm25 (diff >= -0.02, interval not below 0) | confirmed | diff +0.024 [+0.013, +0.036], n=25 |
| H1c | hybrid beats bm25 on implicit queries; expansion adds value beyond re-ranking | **not confirmed** | hybrid vs bm25 on implicit: +0.021 [+0.007, +0.033]. full vs hybrid_rerank: +0.002 [+0.000, +0.005] -> re-ranking is enough; expansion adds nothing significant. |
| H2a | Judge v1 has a negative mean signed error on vocabulary-mismatch pairs | **not confirmed** | mean(v1 - human) = +0.33 [+0.083, +0.583], n=12 |
| H2b | Judge v2 has a smaller absolute signed error than v1 on those pairs | **not confirmed** | |v1| = 0.33, |v2| = 0.33 |
| H2c | Overall weighted kappa of v2 >= that of v1 | confirmed | kappa v1 0.65 [+0.351, +0.841], v2 0.76 [+0.551, +0.863] |
| H3a | hybrid_rerank keeps >= 80% of full's NDCG@10 gain over bm25, with p95 < 1 s and no LLM cost | **not confirmed** | retains 87% of the gain, p95 1249 ms, cost 0.0 |
| H3b | Re-ranking the top 20 instead of the top 100 changes NDCG@10 by < 0.02 | confirmed | depth 20 vs 100: NDCG@10 0.978 vs 0.975 (diff +0.002) |
| H3c | Truncating embeddings from 768 to 256 dimensions costs < 0.02 NDCG@10 | confirmed | 768 vs 256 dims: NDCG@10 0.978 vs 0.978 (diff -0.001) |
