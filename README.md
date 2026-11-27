# job-match-eval-bench

A small, reproducible benchmark for **semantic job-resume matching**. It compares five retrieval
pipelines (lexical, dense, hybrid, hybrid + cross-encoder, and LLM query expansion on top), scores
them with an LLM judge that is first **calibrated against human scores**, and reports quality
(NDCG@10) next to **latency and cost per 1,000 queries**.

The point is not a leaderboard. It is the method: write the hypotheses down first, measure with
confidence intervals, check the judge for bias before trusting it, and find the cheapest pipeline
that keeps most of the quality.

> Every number below is generated from `results/*.json` by `scripts/render_results.py`. If a block
> says "Not generated yet", the corresponding experiment has not been run.

> **Re-run pending.** All LLM query-expansion numbers below (pipeline `full`, the `exp` rows of
> the sweep, hypotheses H1a, H1b, H1c and H3a, and the findings about expansion) come from a run
> with a bug: the expansion model never received its instructions (the client sent two system
> messages and the provider kept only the second). The bug is fixed; those experiments are being
> re-run and these numbers will be replaced. Everything that does not involve expansion is valid.

## Key findings

Read these with the [limitations](#limitations): the data is synthetic and close to saturated.

- **Cheap hybrid retrieval was enough here.** BM25 + dense fusion beats BM25 on implicit queries
  (+0.021 NDCG@10, 95% CI [+0.007, +0.033]) at a p95 of a few milliseconds. The gain is small in
  absolute terms, far below the 15% relative lift that was predicted.
- **The cross-encoder did not pay for itself.** It moved overall NDCG@10 from 0.979 to 0.978 and
  raised p95 from about 4 ms to about 1.2 s on CPU. Re-ranking 100 candidates instead of 20 was no
  better and roughly five times slower.
- **LLM query expansion added almost nothing.** Over re-ranking it gained +0.002 on implicit
  queries (interval touching zero), changed only 3 of 50 queries, and has a p95 of about 8 s.
- **Embeddings could be truncated.** nomic-embed at 256 dimensions scored the same as at 768
  (with re-ranking on). In the sweep, the best point was 768-dimension hybrid with no re-ranking;
  the gaps between sweep points are 0.01 or less and were not significance-tested.
- **The judge was lenient, not conservative.** The prediction was that a naive judge would
  under-score matches with different wording. It over-scored them (+0.33 on 12 pairs). The rubric
  prompt agreed better with the human overall (kappa 0.76 vs 0.65), but the interval on that
  difference includes zero, and it did not reduce the error on those pairs.
- **4 of the 9 pre-registered hypotheses were confirmed** (H1b, H2c, H3b, H3c). The table below
  lists the other five as they came out.

## Pipelines

```
query / resume
      |
      v
 [5 only] LLM query expansion: role titles, explicit skills, implied skills
      |
      +--> BM25 (lexical) ------------+
      |                               +--> Reciprocal Rank Fusion (top 50)
      +--> dense vectors (Qdrant) ----+                |
                                                       v
                                  cross-encoder re-ranking (top 20, against the ORIGINAL query)
```

| # | Pipeline | What it adds |
|---|---|---|
| 1 | `bm25` | lexical baseline |
| 2 | `dense` | embeddings on an in-memory Qdrant index (`bge-small-en-v1.5`) |
| 3 | `hybrid` | BM25 and dense rankings fused with RRF (k = 60) |
| 4 | `hybrid_rerank` | `ms-marco-MiniLM-L-6-v2` re-ranks the top 20 fused candidates |
| 5 | `full` | an LLM expands the query for retrieval; re-ranking still uses the original query |

## Results

### Quality, latency and cost

<!-- BEGIN:benchmark -->
| Pipeline | NDCG@10 | explicit | implicit | P@5 | MRR | Recall@10 | implicit vs BM25 (95% CI) | p50 ms | p95 ms | LLM tokens/query | Cost / 1k queries |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1. BM25 (lexical) | 0.958 | 0.947 | 0.970 | 1.000 | 1.000 | 0.560 | - | 1 | 3 | 0 | $0.0000 |
| 2. Dense vectors | 0.963 | 0.981 | 0.945 | 0.976 | 1.000 | 0.627 | -0.024 [-0.084, +0.022] | 1 | 1 | 0 | $0.0000 |
| 3. Hybrid (BM25 + dense, RRF) | 0.979 | 0.969 | 0.990 | 1.000 | 1.000 | 0.620 | +0.021 [+0.007, +0.033] | 3 | 4 | 0 | $0.0000 |
| 4. Hybrid + cross-encoder | 0.978 | 0.966 | 0.989 | 1.000 | 1.000 | 0.623 | +0.020 [+0.009, +0.030] | 894 | 1,249 | 0 | $0.0000 |
| 5. LLM expansion + 4 | 0.981 | 0.970 | 0.991 | 1.000 | 1.000 | 0.627 | +0.021 [+0.011, +0.032] | 2,364 | 8,020 | 260 | unknown |

50 queries, 1348 judged query-job pairs (judge v2, labels pooled from the top 20 of every pipeline). LLM: gemini-3.5-flash-lite. Latency measured on 8 CPUs, Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43.
<!-- END:benchmark -->

### Hypotheses (written before the run) and what happened

The hypotheses and their decision rules are in [results/hypotheses.md](results/hypotheses.md).
They were written before any benchmark number existed (before the repository had a commit history,
so git cannot prove the order). Outcomes are computed from the results by the rules stated there.

<!-- BEGIN:hypotheses -->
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
<!-- END:hypotheses -->

### Is the LLM judge trustworthy?

Quality numbers come from an LLM judge, so the judge is checked against 30 hand-scored pairs
first. Judge v1 is a plain "rate the match" prompt; v2 adds a rubric that grades competency, role
intent and seniority instead of keyword overlap. A conservative judge would under-score a correct
match whose wording differs from the query.

<!-- BEGIN:calibration -->
30 human-scored pairs. Signed error = judge - human; negative means the judge under-scores.

| Judge | kappa (95% CI) | Spearman (95% CI) | mean signed error | signed error, vocab-mismatch pairs (95% CI) | exact match |
|---|---|---|---|---|---|
| v1 | 0.65 [0.35, 0.84] | 0.68 [0.45, 0.86] | +0.30 | +0.33 [0.08, 0.58] (n=12) | 67% |
| v2 | 0.76 [0.55, 0.86] | 0.76 [0.56, 0.88] | +0.17 | +0.33 [0.08, 0.58] (n=12) | 63% |

kappa(v2) - kappa(v1) = +0.10 [-0.08, 0.37]

Prompt fingerprints: v1=2f06c5b959bf, v2=1016cd4b74c5

#### Largest disagreements

**v1**

| query | job | stratum | human | judge |
|---|---|---|---|---|
| q-014 | job-060 | buzzword_trap | 1 | 3 |
| q-003 | job-043 | clear_nonmatch | 1 | 2 |
| q-005 | job-186 | clear_nonmatch | 2 | 3 |
| q-006 | job-037 | seniority_mismatch | 2 | 3 |
| q-009 | job-027 | vocab_mismatch | 2 | 3 |

**v2**

| query | job | stratum | human | judge |
|---|---|---|---|---|
| q-005 | job-186 | clear_nonmatch | 2 | 3 |
| q-006 | job-037 | seniority_mismatch | 2 | 3 |
| q-009 | job-027 | vocab_mismatch | 2 | 3 |
| q-012 | job-058 | buzzword_trap | 1 | 0 |
| q-018 | job-112 | clear_nonmatch | 2 | 1 |
<!-- END:calibration -->

### Quality versus latency and cost

<!-- BEGIN:frontier -->
| Configuration | dim | rerank depth | expansion | NDCG@10 | implicit | p50 ms | p95 ms | cost / 1k | Pareto |
|---|---|---|---|---|---|---|---|---|---|
| d768_r0_noexp | 768 | 0 | no | 0.985 | 0.997 | 4 | 6 | $0.0000 | ★ |
| d128_r0_noexp | 128 | 0 | no | 0.977 | 0.987 | 3 | 6 | $0.0000 |  |
| d512_r20_noexp | 512 | 20 | no | 0.977 | 0.987 | 880 | 1044 | $0.0000 |  |
| d768_r20_noexp | 768 | 20 | no | 0.978 | 0.988 | 878 | 1054 | $0.0000 |  |
| d128_r20_noexp | 128 | 20 | no | 0.981 | 0.991 | 888 | 1098 | $0.0000 |  |
| d256_r20_noexp | 256 | 20 | no | 0.978 | 0.989 | 907 | 1105 | $0.0000 |  |
| d768_r50_noexp | 768 | 50 | no | 0.975 | 0.983 | 2193 | 2653 | $0.0000 |  |
| d768_r100_noexp | 768 | 100 | no | 0.975 | 0.983 | 4459 | 5244 | $0.0000 |  |
| d768_r0_exp | 768 | 0 | yes | 0.980 | 0.992 | 1337 | 7035 | unknown |  |
| d768_r20_exp | 768 | 20 | yes | 0.979 | 0.989 | 2232 | 7852 | unknown |  |
| d128_r20_exp | 128 | 20 | yes | 0.979 | 0.990 | 2823 | 8089 | unknown |  |
| d768_r100_exp | 768 | 100 | yes | 0.975 | 0.983 | 7059 | 12337 | unknown |  |

![Quality vs latency](results/frontier.png)
<!-- END:frontier -->

The sweep uses a different embedding model (`nomic-embed-text-v1.5`) and a shallower pool (top 10)
than the main table, so compare numbers within a table, not across the two.

## How the evaluation works

- **Data.** 200 synthetic job postings across 10 role families, and 50 queries (25 explicit keyword
  queries, 25 implicit resume-style queries). Each family has literal postings (tool names),
  descriptive postings (the same competency, no tool names), wrong-seniority postings and
  buzzword decoys (a different job that shares a buzzword). Every query records which postings it
  was written to match, which gives a judge-independent recall number.
- **Pooling.** For each query the judged pool is the union of the top results of every pipeline.
  Unjudged documents count as not relevant, and the ideal ranking for NDCG is computed over the
  whole judged pool, so a pipeline cannot score 1.0 by returning ten mediocre results in order.
  Adding a pipeline can lower another one's NDCG if it surfaces better documents, so compare
  numbers from the same run.
- **Uncertainty.** With 50 queries, differences are reported with paired bootstrap 95% intervals.
- **Latency.** Measured locally after a warm-up pass. LLM latency is reported separately from local
  compute, and a cached LLM response replays the latency of its original call.

## Limitations

- The corpus and queries are synthetic and were written by an LLM. The judge is also an LLM. The
  hand-scored set and the judge-independent recall are there to limit, not remove, that circularity.
- The descriptive postings and the implicit queries share capability phrases, so BM25 can match
  them lexically. The vocabulary gap is mainly between queries and the postings of the other style.
- **The benchmark is close to saturated.** Every pipeline reaches NDCG@10 of roughly 0.96-0.98,
  and BM25 alone scores about 0.97 on the implicit queries, so this data cannot separate the
  methods much. Treat the quality differences as small and the latency and cost differences as the
  more informative part. A harder query set (real vocabulary mismatch, e.g. built from ESCO
  synonyms) or a public resume-job dataset would be the next step; neither is included here.
- The judge (nemotron-3.5-lightning) over-scores on average (+0.17 for the v2 prompt on the
  hand-scored set) and, on vocabulary-mismatch pairs, by +0.33. Absolute NDCG values are therefore
  somewhat inflated; compare pipelines to each other rather than reading the numbers as absolute.
  The error analysis (`results/error_analysis.md`) shows where: about a third of same-family
  seniority mismatches still get a 3, and some neighbouring-family pairs (Python vs Java backend)
  get a 3 as well. Buzzword decoys, by contrast, are scored low (mean 1.1).
- Three query texts appear twice (q-011/q-013, q-024/q-025, q-041/q-043), so there are 47
  distinct queries, not 50, and the intervals are slightly optimistic.
- 50 queries and 30 hand-scored pairs give wide intervals; small differences are not significant.
- One person scored the golden set, so inter-rater agreement is unknown.
- Latency depends on the machine and network; the hardware is recorded with the results.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only torch
make install
cp .env.example .env        # set LLM_API_KEY and LLM_MODEL (any OpenAI-compatible endpoint)
make test                   # fake models and a fake LLM: no downloads, no API calls
```

### Reproduce the results

```bash
python scripts/generate_data.py                 # 200 jobs, 50 queries (cached LLM calls)
python scripts/run_benchmark.py --pipelines bm25,dense,hybrid,hybrid_rerank,full
python scripts/sample_golden.py                 # 40 pairs to score by hand
python scripts/label_ui.py                      # score them in the browser
python scripts/finalize_golden.py               # validate and write the golden / dev sets
python scripts/calibrate_judge.py               # judge v1 vs v2 against the human scores
python scripts/run_frontier.py                  # embedding size / re-rank depth / expansion sweep
python scripts/evaluate_hypotheses.py           # apply the pre-registered decision rules
python scripts/error_analysis.py                # results/error_analysis.md
python scripts/render_results.py                # refresh the tables in this README
```

All LLM responses are cached on disk under `cache/llm`, so re-running a command costs nothing. A
free-tier daily request limit stops a run with a clear message; re-run the same command later.
`python scripts/dashboard.py` opens a live status page.

### Try it interactively

```bash
streamlit run app.py
```

## Repository layout

```
src/jobmatch/   retrieval, reranker, query_expander, judge, metrics, evaluation, calibration,
                profiling, frontier, golden, datagen, llm (client with disk cache)
scripts/        one command per experiment
tests/          fast unit tests, no network
data/           corpus, queries, golden labels
results/        benchmark.json, qrels_*.json, judge_calibration.*, frontier.*, hypotheses.md
```
