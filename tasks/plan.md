# Implementation Plan: job-match-eval-bench

## Overview

A small, reproducible benchmark repo for semantic job–resume matching. It compares five retrieval pipelines (BM25, dense, hybrid RRF, hybrid + cross-encoder, and LLM query expansion on top) on a corpus of 200 job postings and 50 queries, scores them with an LLM judge that is first calibrated against 30 hand-labelled pairs, and reports quality (NDCG@10, P@5, MRR) next to latency (p50/p95) and cost per 1,000 queries. A Streamlit app lets a non-engineer try the pipelines side by side. The README reports only numbers produced by the scripts in this repo.

Detailed tasks with acceptance criteria are in [todo.md](todo.md).

## Architecture Decisions

- **Package layout `src/jobmatch/` instead of flat `src/*.py`.** Same modules as the spec (`retrieval`, `reranker`, `query_expander`, `judge`, `metrics`) but importable and testable. Extra modules the spec implies but does not list: `schemas`, `llm`, `pipeline`, `profiling`. `metrics` and `judge` stay separate files (the spec names both a combined `metrics_and_judge.py` and separate files; separate wins).
- **One LLM client, OpenAI-compatible, with a disk cache.** A single `base_url` + `model` + key in `.env` covers Groq, OpenAI and a local `llama.cpp` server. Every call is cached by a hash of (model, prompt, schema) so reruns are free, deterministic and usable offline. Temperature 0.
- **Relevance labels come from pooling, not from judging only what one pipeline returned.** For each query, the judged pool is the union of the top 20 of every pipeline. Unjudged documents count as 0. Ideal DCG is computed over the whole judged pool for the query. The `ndcg_at_k` in the spec normalises against the retrieved list only, which scores a pipeline that returns ten mediocre jobs in the right order as 1.0; the plan fixes this.
- **Judge is calibrated before any headline number is produced.** Final labels use Judge v2 only after its agreement with the human labels is measured. Agreement is reported as quadratic-weighted Cohen's kappa (the scale is ordinal 0–3) plus Spearman, each with a bootstrap confidence interval.
- **Every comparison carries uncertainty.** 50 queries is a small sample, so pipeline deltas are reported with a paired bootstrap 95% interval, and the "≥15% NDCG@10 on implicit queries, no harm to exact queries" hypothesis is written down before the run and reported as confirmed or not.
- **Synthetic data with a judge-independent check.** Each generated query records the job IDs it was built to match. Recall of those intended targets is reported alongside judge-based metrics, so the benchmark is not purely "LLM grades LLM".
- **Matryoshka experiment uses a model trained for it.** `bge-small-en-v1.5` is 384-d and not Matryoshka-trained, so truncating it is not a fair test. The frontier experiment uses `nomic-ai/nomic-embed-text-v1.5` (768-d, truncated to 512/256/128); `bge-small` remains the default dense model for pipelines 2–5.
- **Qdrant in-memory mode** (`QdrantClient(":memory:")`), no Docker needed.
- **Latency is measured locally, after warm-up, with hardware stated.** Local models cost $0; cost per 1k queries is computed from recorded LLM token counts times a price table in config.
- **README results table is rendered by a script from `results/*.json`.** The numbers in the spec's sample table are placeholders and are never copied in.

## Dependency Graph

```
scaffold (1)
   ├── metrics (2)
   ├── LLM client + cache (3) ──┬── dataset generation (4)
   │                            ├── judge v1/v2 (6)
   │                            └── query expansion (11)
   └── schemas (4)
          └── BM25 + pipeline interface (5)
                 └── eval harness with pooling (7)   ← needs 2, 5, 6
                        ├── dense (8) → RRF (9) → cross-encoder (10) → expansion (11)
                        ├── golden set (12, human) → calibration (13)
                        ├── profiling (14) → frontier (15)
                        └── final run (16) → notebook (17), app (18), README (19) → CI/publish (20)
```

## Task List

### Phase 1: Foundation
- [x] Task 1: Project scaffold
- [x] Task 2: Ranking and agreement metrics
- [x] Task 3: LLM client with structured output and disk cache (live provider ping still pending, needs API key)

### Checkpoint: Foundation
- [x] Unit tests pass (28), lint clean
- [ ] One cached LLM round trip works against a real provider (`python scripts/llm_ping.py`)

### Phase 2: Thin end-to-end baseline
- [ ] Task 4: Data schemas and synthetic dataset (human spot-check: 21 of 25 sampled items reviewed and OK; job-017, q-026, q-013, q-002 wait for a Persian translation. Known issue: 3 duplicate query texts)
- [x] Task 5: BM25 retriever behind the pipeline interface (checked on the toy corpus; rerun `scripts/search.py` on `data/jobs_sample.json` once Task 4 data exists)
- [x] Task 6: Judge v1 (literal) and v2 (rubric)
- [x] Task 7: Evaluation harness with pooled labels (unit-tested with a fake judge; live run on real data pending Task 4 dataset)

### Checkpoint: Baseline end to end
- [ ] `run_benchmark` produces a BM25 row from raw data; human reviews dataset quality

### Phase 3: Retrieval pipelines (scenario 1)
- [x] Task 8: Dense retrieval on Qdrant
- [x] Task 9: Hybrid retrieval with RRF
- [x] Task 10: Cross-encoder re-ranking
- [x] Task 11: LLM query expansion

### Checkpoint: All five pipelines run
- [ ] Five rows in the results file; scenario 1 hypothesis evaluated on provisional labels

### Phase 4: Judge calibration (scenario 2)
- [x] Task 12: Golden set of 30 hand-labelled pairs (human labelling) (40 pairs scored; one post-hoc golden/dev swap disclosed in results/golden_split_note.md)
- [x] Task 13: Judge calibration experiment (run once on the golden set with nemotron-3.5-lightning; results/judge_calibration.md)

### Checkpoint: Judge trusted
- [ ] Human reviews v1 vs v2 agreement and approves v2 for final labels

### Phase 5: Cost and latency (scenario 3)
- [x] Task 14: Latency and cost profiling (p50/p95 in results/benchmark.json; USD cost still needs a prices.json)
- [x] Task 15: Quality vs latency/cost frontier (12 configurations; results/frontier.*)

### Phase 6: Report and prototype
- [x] Task 16: Final benchmark run with significance (all five pipelines; hypotheses H3b/H3c wait for Task 15)
- [x] Task 17: Error analysis notebook (notebooks/error_analysis.ipynb + results/error_analysis.md)
- [x] Task 18: Streamlit prototype (verified on the real corpus; trying the three scenario queries in a browser is yours to do)
- [x] Task 19: README generated from results (tables generated; key findings written)
- [ ] Task 20: CI and GitHub publication (CI workflow written; LICENSE, secrets/history check and the push wait for your confirmation of account, repo name and visibility)

### Checkpoint: Complete
- [ ] Fresh clone reproduces the README table from cache; ready to share

## Parallelization

- Tasks 2 and 3 are independent after Task 1.
- Tasks 8–11 share only the pipeline interface from Task 5 and can be built in parallel; 9 needs 8.
- Task 12 (human labelling) can start as soon as Task 7 exists and run alongside Phase 3.
- Tasks 17 and 18 are independent after Task 16.

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Synthetic data and LLM judge share the same blind spots, inflating scores | High | Intended-target recall as a judge-free check; human golden set; state the limitation in the README |
| Results do not support the hypotheses (e.g. gain below 15%, v2 kappa not better) | Medium | Report as found; a negative result with analysis is still the point of the repo |
| 50 queries and 30 golden pairs give wide intervals | Medium | Paired bootstrap intervals on every delta; avoid claims the interval does not support |
| Judge v2 prompt overfits the 30 golden pairs | Medium | Tune the prompt on a separate 10-pair dev set; touch the 30 only for the final measurement |
| Free-tier rate limits or API changes break reruns | Medium | Disk cache committed for the final run; retry with backoff; provider swappable through `.env` |
| Free-tier DAILY quota (hit on 2026-11-20: 500 requests/day/model for gemini-3.5-flash-lite) stops the judge runs | High | Quota errors stop cleanly and resume from cache; separate `LLM_JUDGE_MODEL`; needs billing or another provider to finish in days rather than weeks |
| Latency numbers depend on machine and network | Medium | Warm-up, fixed repeat count, hardware noted; report LLM latency separately from local stages |
| Model downloads (~1 GB total) are slow on first run | Low | `make models` pre-download step; small models by default |
| Dataset too easy, all pipelines score alike | Medium | Trap categories designed in Task 4; dataset reviewed at the baseline checkpoint before building further |

## Open Questions

- **LLM provider and model** for generation, expansion and judging. Default assumed: Groq free tier through the OpenAI-compatible client. Using a different model for the judge than for data generation would reduce self-preference bias.
- **Corpus source.** Default assumed: synthetic, 200 jobs. A public real-postings dataset would be more convincing but adds licensing and cleaning work.
- **Corpus size.** The spec says 200 in the data section and 500 in the sample README. Plan uses 200.
- **Who labels the golden set.** The 30 pairs (plus 10 dev pairs) must be scored by a person; this plan assumes you do it, roughly one hour.
- **Repo owner and visibility** for Task 20 (account name, public from the start or after the final run).
- Section 7 of the spec (the outreach message) is out of scope here.
