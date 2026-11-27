# Task List: job-match-eval-bench

Plan and rationale: [plan.md](plan.md). Commands assume the repo root and an activated virtualenv.

---

## Phase 1: Foundation

## Task 1: Project scaffold

**Description:** Create the repo skeleton so every later task has a place to put code, a way to run tests, and a way to configure secrets.

**Acceptance criteria:**
- [ ] `pip install -e ".[dev]"` installs the `jobmatch` package from `src/jobmatch/`
- [ ] `make test` and `make lint` run (pytest, ruff) and pass on an empty test
- [ ] `.env.example` documents `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`; `.env`, caches and model files are git-ignored

**Verification:**
- [ ] Tests pass: `pytest -q`
- [ ] Lint passes: `ruff check .`
- [ ] Manual check: `python -c "import jobmatch"` works in a fresh venv

**Dependencies:** None

**Files likely touched:**
- `pyproject.toml`
- `Makefile`
- `.gitignore`, `.env.example`
- `src/jobmatch/__init__.py`
- `tests/test_smoke.py`

**Estimated scope:** Small

---

## Task 2: Ranking and agreement metrics

**Description:** Implement the metrics from scratch with tests: DCG/NDCG@k (exponential gain, ideal computed from the full judged pool passed in by the caller), Precision@k, MRR, quadratic-weighted Cohen's kappa, Spearman, and a paired bootstrap confidence interval helper.

**Acceptance criteria:**
- [ ] `ndcg_at_k(ranked_rels, pool_rels, k)` matches hand-computed values, and returns less than 1.0 when a better document exists in the pool but was not retrieved
- [ ] Kappa and Spearman match `scikit-learn` / `scipy` on fixed fixtures to 1e-9
- [ ] Edge cases covered: empty list, all zeros, fewer than k results, ties

**Verification:**
- [ ] Tests pass: `pytest tests/test_metrics.py -q`
- [ ] Manual check: one NDCG example worked by hand in a test docstring

**Dependencies:** Task 1

**Files likely touched:**
- `src/jobmatch/metrics.py`
- `tests/test_metrics.py`

**Estimated scope:** Small

---

## Task 3: LLM client with structured output and disk cache

**Description:** One thin client over an OpenAI-compatible endpoint that returns a validated Pydantic object, records token usage and wall time, retries on rate limits, and caches each response on disk keyed by a hash of model, messages and schema.

**Acceptance criteria:**
- [ ] `complete(messages, schema)` returns a validated instance; invalid JSON triggers one repair retry, then a clear error
- [ ] A second identical call makes no network request and returns the same object with the original token counts
- [ ] Unit tests run with a fake transport and need no API key

**Verification:**
- [ ] Tests pass: `pytest tests/test_llm.py -q`
- [ ] Manual check: `python scripts/llm_ping.py` succeeds against the configured provider, and again with the network off

**Dependencies:** Task 1

**Files likely touched:**
- `src/jobmatch/llm.py`
- `src/jobmatch/config.py`
- `tests/test_llm.py`
- `scripts/llm_ping.py`

**Estimated scope:** Medium

---

## Checkpoint: Foundation (after Tasks 1–3)
- [ ] `pytest -q` and `ruff check .` pass
- [ ] One cached LLM round trip works with the chosen provider
- [ ] Provider and model choice confirmed with human (open question in plan.md)

---

## Phase 2: Thin end-to-end baseline

## Task 4: Data schemas and synthetic dataset

**Description:** Define `Job`, `Query` and `Label` schemas and a generation script that produces 200 job postings and 50 queries (25 explicit keyword, 25 implicit-skill). Each query records its type and the job IDs it was written to match. The corpus includes deliberate traps: same skills under different vocabulary, shared buzzwords across different roles, and seniority mismatches.

**Acceptance criteria:**
- [ ] `data/jobs_sample.json` (200 items) and `data/queries_resumes.json` (50 items) validate against the schemas, with unique IDs
- [ ] Every query has `type` in {explicit, implicit} and at least one `intended_job_ids` entry that exists in the corpus
- [ ] Generation is reproducible from cache with a fixed seed; each trap category has at least 10 jobs, tagged

**Verification:**
- [ ] Tests pass: `pytest tests/test_data.py -q`
- [ ] Manual check: human reads 15 random jobs and 10 queries and confirms they look realistic and the traps are real

**Dependencies:** Tasks 1, 3

**Files likely touched:**
- `src/jobmatch/schemas.py`
- `scripts/generate_data.py`
- `data/jobs_sample.json`, `data/queries_resumes.json`
- `tests/test_data.py`

**Estimated scope:** Medium

---

## Task 5: BM25 retriever behind the pipeline interface

**Description:** Define the interface every pipeline implements (`search(query, k) -> list[ScoredJob]` plus per-stage timings) and implement the BM25 baseline with `rank_bm25`.

**Acceptance criteria:**
- [ ] `Pipeline` protocol and a registry that builds a pipeline by name from config
- [ ] BM25 returns the exact-keyword job at rank 1 on a toy corpus, and results are deterministic
- [ ] Each result carries job ID, score, and the stage that produced it

**Verification:**
- [ ] Tests pass: `pytest tests/test_retrieval.py -q`
- [ ] Manual check: `python scripts/search.py --pipeline bm25 "django rest celery"` prints sensible top 5

**Dependencies:** Task 4

**Files likely touched:**
- `src/jobmatch/pipeline.py`
- `src/jobmatch/retrieval.py`
- `scripts/search.py`
- `tests/test_retrieval.py`

**Estimated scope:** Medium

---

## Task 6: Judge v1 (literal) and v2 (rubric)

**Description:** Implement the two judge prompts over the LLM client. v1 is a short naive prompt; v2 uses the 0–3 rubric with the explicit instruction not to penalise vocabulary differences. Both return `RelevanceJudgment` (reasoning, `literal_match_trap`, score).

**Acceptance criteria:**
- [ ] `judge(query, job, version)` returns a validated judgment with score in 0–3
- [ ] Prompts live in versioned constants; the version is part of the cache key and stored with each label
- [ ] Tests with a fake LLM cover parsing, bounds and the version switch

**Verification:**
- [ ] Tests pass: `pytest tests/test_judge.py -q`
- [ ] Manual check: run both versions on 3 hand-picked pairs (one obvious match, one vocabulary-mismatch match, one buzzword trap) and read the reasoning

**Dependencies:** Tasks 3, 4

**Files likely touched:**
- `src/jobmatch/judge.py`
- `tests/test_judge.py`

**Estimated scope:** Small

---

## Task 7: Evaluation harness with pooled labels

**Description:** A script that runs the configured pipelines over all queries, pools the top 20 per query across pipelines, judges unlabelled pairs, stores labels in `results/qrels_<judge>.json`, and writes per-pipeline and per-query metrics, split by query type, plus intended-target recall.

**Acceptance criteria:**
- [ ] `python scripts/run_benchmark.py --pipelines bm25` writes `results/benchmark.json` with NDCG@10, P@5, MRR and recall@10 of intended targets, for all / explicit / implicit queries
- [ ] Labels are reused across runs; adding a pipeline judges only the new pairs
- [ ] Per-query scores are saved, not just means

**Verification:**
- [ ] Tests pass: `pytest tests/test_harness.py -q` (toy corpus, fake judge)
- [ ] Manual check: a second run makes zero LLM calls and gives identical numbers

**Dependencies:** Tasks 2, 5, 6

**Files likely touched:**
- `src/jobmatch/evaluation.py`
- `scripts/run_benchmark.py`
- `tests/test_harness.py`

**Estimated scope:** Medium

---

## Checkpoint: Baseline end to end (after Tasks 4–7)
- [ ] All tests pass
- [ ] BM25 row produced from raw data with one command
- [ ] BM25 is clearly weaker on implicit than explicit queries; if not, fix the dataset before going on
- [ ] Review dataset and first numbers with human before proceeding

---

## Phase 3: Retrieval pipelines (scenario 1)

## Task 8: Dense retrieval on Qdrant

**Description:** Embed jobs with `BAAI/bge-small-en-v1.5`, index them in Qdrant in-memory mode, and expose a `dense` pipeline. Embeddings are cached on disk by model name and text hash.

**Acceptance criteria:**
- [ ] `dense` pipeline registered and returns top-k by cosine similarity
- [ ] On a toy corpus, a paraphrase query ranks its target above an unrelated keyword-overlap job
- [ ] Embedding model and dimension are config values

**Verification:**
- [ ] Tests pass: `pytest tests/test_retrieval.py -q`
- [ ] Manual check: `run_benchmark.py --pipelines bm25,dense` shows dense ahead on implicit queries

**Dependencies:** Task 7

**Files likely touched:**
- `src/jobmatch/retrieval.py`
- `src/jobmatch/embeddings.py`
- `tests/test_retrieval.py`

**Estimated scope:** Medium

---

## Task 9: Hybrid retrieval with RRF

**Description:** Fuse BM25 and dense rankings with Reciprocal Rank Fusion (k=60 by default) into a top-50 candidate list.

**Acceptance criteria:**
- [ ] `rrf(rankings, k)` matches a hand-computed example, including documents present in only one list
- [ ] `hybrid` pipeline registered; candidate depth and RRF k are config values

**Verification:**
- [ ] Tests pass: `pytest tests/test_retrieval.py -q`
- [ ] Manual check: benchmark shows a `hybrid` row

**Dependencies:** Task 8

**Files likely touched:**
- `src/jobmatch/retrieval.py`
- `tests/test_retrieval.py`

**Estimated scope:** Small

---

## Task 10: Cross-encoder re-ranking

**Description:** Re-rank the top-N hybrid candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` and return the top 10. N is configurable (20 by default) for the frontier experiment.

**Acceptance criteria:**
- [ ] `hybrid_rerank` pipeline registered; rerank depth is a parameter
- [ ] Re-ranker only reorders its input set and is batched
- [ ] Rerank time is reported as its own stage timing

**Verification:**
- [ ] Tests pass: `pytest tests/test_reranker.py -q`
- [ ] Manual check: benchmark shows a `hybrid_rerank` row

**Dependencies:** Task 9

**Files likely touched:**
- `src/jobmatch/reranker.py`
- `tests/test_reranker.py`

**Estimated scope:** Small

---

## Task 11: LLM query expansion

**Description:** Expand a query or resume into structured fields (role titles, explicit skills, implied skills) with the LLM, and build the `full` pipeline: expanded text into hybrid retrieval, then re-ranking against the original query.

**Acceptance criteria:**
- [ ] `expand(query)` returns a validated `ExpandedQuery`; the original query text is always preserved
- [ ] `full` pipeline registered; expansion latency and tokens are recorded per query
- [ ] Tests with a fake LLM cover the expansion-to-search wiring

**Verification:**
- [ ] Tests pass: `pytest tests/test_query_expander.py -q`
- [ ] Manual check: expansion of the spec's "async Python backend, message queues, relational DB" resume mentions Celery/Redis/PostgreSQL-class terms

**Dependencies:** Tasks 3, 10

**Files likely touched:**
- `src/jobmatch/query_expander.py`
- `src/jobmatch/pipeline.py`
- `tests/test_query_expander.py`

**Estimated scope:** Medium

---

## Checkpoint: All five pipelines run (after Tasks 8–11)
- [ ] All tests pass
- [ ] `results/benchmark.json` has five rows on provisional v2 labels
- [ ] Scenario 1 hypothesis written into `results/hypotheses.md` before reading the final numbers: hybrid + expansion improves implicit-query NDCG@10 by ≥15% over BM25 without lowering explicit-query NDCG@10
- [ ] Review with human before proceeding

---

## Phase 4: Judge calibration (scenario 2)

## Task 12: Golden set of 30 hand-labelled pairs

**Description:** A script samples 40 query–job pairs from the pooled results, stratified so that vocabulary-mismatch matches, buzzword traps and clear matches/non-matches are all present, and writes a blank labelling sheet. A person scores each 0–3 without seeing judge output. 10 pairs are the dev set for prompt tuning, 30 are the held-out golden set.

**Acceptance criteria:**
- [ ] `scripts/sample_golden.py` writes a labelling CSV with query text, job text and an empty score column, with judge scores hidden
- [ ] `data/golden_human_labels.json` holds 30 human-scored pairs and `data/golden_dev_labels.json` holds 10, all scores 0–3 with an optional note
- [ ] All four score levels appear in the golden set, and at least 8 pairs are vocabulary-mismatch cases

**Verification:**
- [ ] Tests pass: `pytest tests/test_data.py -q` (schema and split checks)
- [ ] Manual check: **human labelling step, about one hour; cannot be done by an agent**

**Dependencies:** Task 7 (better after Task 11, so expanded-query results are in the pool)

**Files likely touched:**
- `scripts/sample_golden.py`
- `data/golden_human_labels.json`, `data/golden_dev_labels.json`
- `tests/test_data.py`

**Estimated scope:** Small (plus human time)

---

## Task 13: Judge calibration experiment

**Description:** Run Judge v1 and v2 on the 30 golden pairs and compare each with the human scores: quadratic-weighted kappa and Spearman with bootstrap intervals, confusion matrices, and mean signed error on the vocabulary-mismatch subset (the "conservative judge" bias). Prompt changes to v2 are made against the dev set only.

**Acceptance criteria:**
- [ ] `python scripts/calibrate_judge.py` writes `results/judge_calibration.json` and a markdown summary with both judges' agreement and intervals
- [ ] The summary reports signed bias on vocabulary-mismatch pairs separately from the rest
- [ ] The v2 prompt used for final labels is frozen and its version recorded

**Verification:**
- [ ] Tests pass: `pytest tests/test_calibration.py -q` (fixture labels, fake judge)
- [ ] Manual check: read the 5 largest judge–human disagreements for each version

**Dependencies:** Tasks 2, 6, 12

**Files likely touched:**
- `scripts/calibrate_judge.py`
- `src/jobmatch/judge.py`
- `tests/test_calibration.py`

**Estimated scope:** Medium

---

## Checkpoint: Judge trusted (after Tasks 12–13)
- [ ] Calibration summary reviewed with human
- [ ] Decision recorded: v2 is good enough for final labels, or what changes first
- [ ] If v2 is not better than v1, that result is kept and reported, not tuned away on the golden set

---

## Phase 5: Cost and latency (scenario 3)

## Task 14: Latency and cost profiling

**Description:** Add timing and cost accounting to the harness: per-stage and total latency per query after a warm-up pass, p50/p95 per pipeline, and cost per 1,000 queries from recorded tokens and a price table. Cached LLM responses replay their originally measured latency so reruns report real numbers.

**Acceptance criteria:**
- [ ] `results/benchmark.json` rows include p50, p95 and cost per 1k queries
- [ ] Percentile and cost functions are unit-tested; hardware and repeat count are written into the results file
- [ ] LLM latency is reported separately from local compute

**Verification:**
- [ ] Tests pass: `pytest tests/test_profiling.py -q`
- [ ] Manual check: two consecutive runs give p50 within about 20% for local pipelines

**Dependencies:** Task 11

**Files likely touched:**
- `src/jobmatch/profiling.py`
- `src/jobmatch/evaluation.py`
- `tests/test_profiling.py`

**Estimated scope:** Medium

---

## Task 15: Quality vs latency/cost frontier

**Description:** Sweep embedding dimension (`nomic-embed-text-v1.5` at 768/512/256/128) and re-rank depth (0/20/50/100), with and without expansion, and produce a table and a quality-vs-p95 plot marking the Pareto-optimal configurations.

**Acceptance criteria:**
- [ ] `python scripts/run_frontier.py` writes `results/frontier.json` and `results/frontier.png`
- [ ] Each configuration reports NDCG@10, p50, p95 and cost per 1k queries
- [ ] New pairs surfaced by the sweep are judged and added to the label pool before metrics are computed

**Verification:**
- [ ] Tests pass: `pytest tests/test_frontier.py -q` (grid construction and Pareto selection)
- [ ] Manual check: plot is readable and the frontier points are labelled

**Dependencies:** Tasks 13, 14

**Files likely touched:**
- `scripts/run_frontier.py`
- `src/jobmatch/embeddings.py`
- `tests/test_frontier.py`

**Estimated scope:** Medium

---

## Phase 6: Report and prototype

## Task 16: Final benchmark run with significance

**Description:** Re-run all five pipelines on labels from the frozen Judge v2, add paired bootstrap 95% intervals for each pipeline's NDCG@10 delta against BM25 and against the previous row, and evaluate the pre-written hypotheses.

**Acceptance criteria:**
- [ ] `results/benchmark.json` has final rows with intervals for all / explicit / implicit queries
- [ ] `results/hypotheses.md` states for each hypothesis whether it held, with the numbers
- [ ] The LLM cache needed to reproduce the run is committed

**Verification:**
- [ ] Tests pass: `pytest -q`
- [ ] Manual check: a fresh clone with no API key reproduces identical numbers from cache

**Dependencies:** Tasks 13, 14

**Files likely touched:**
- `scripts/run_benchmark.py`
- `src/jobmatch/evaluation.py`
- `results/benchmark.json`, `results/hypotheses.md`

**Estimated scope:** Small

---

## Task 17: Error analysis notebook

**Description:** A notebook that reads only from `results/`: per-query NDCG distribution per pipeline, the worst queries for the best pipeline, queries where expansion helped or hurt most, short-query (fewer than 3 words) behaviour, and a handful of annotated failure cases.

**Acceptance criteria:**
- [ ] `notebooks/error_analysis.ipynb` runs top to bottom without API access
- [ ] At least three named failure modes, each with concrete query–job examples
- [ ] A short conclusion on when the expensive expansion step is worth triggering

**Verification:**
- [ ] Notebook executes: `jupyter nbconvert --to notebook --execute notebooks/error_analysis.ipynb`
- [ ] Manual check: human reads the conclusions against the examples

**Dependencies:** Task 16

**Files likely touched:**
- `notebooks/error_analysis.ipynb`

**Estimated scope:** Small

---

## Task 18: Streamlit prototype

**Description:** An app where a product manager types a query or pastes a resume, picks two pipelines, and sees their top 10 side by side with per-stage scores, the expanded query, latency, and an optional judge score with reasoning.

**Acceptance criteria:**
- [ ] `streamlit run app.py` starts and returns results for any pipeline without an API key (expansion and judging are disabled with a visible notice when no key is set)
- [ ] Side-by-side comparison highlights jobs that appear in only one list
- [ ] Models and index are loaded once and cached across interactions

**Verification:**
- [ ] Tests pass: `pytest tests/test_app.py -q` (Streamlit `AppTest` smoke test)
- [ ] Manual check: try the three scenario queries from the spec in a browser

**Dependencies:** Task 11 (better after Task 16)

**Files likely touched:**
- `app.py`
- `tests/test_app.py`

**Estimated scope:** Small

---

## Task 19: README generated from results

**Description:** Write the README as a short report: what the benchmark is, how to reproduce it, the results table, the calibration finding, the frontier, key takeaways, and limitations. The tables are rendered by a script from `results/*.json` so they cannot drift from the data.

**Acceptance criteria:**
- [ ] `python scripts/render_results.py` rewrites the table blocks in `README.md` between markers; no number in the README is typed by hand
- [ ] Takeaways cite only effects whose interval supports them
- [ ] Limitations section covers synthetic data, sample sizes, single labeller and hardware-specific latency

**Verification:**
- [ ] Tests pass: `pytest tests/test_render.py -q`
- [ ] Manual check: quick-start commands work when copied from the README into a fresh clone

**Dependencies:** Tasks 15, 16, 17

**Files likely touched:**
- `README.md`
- `scripts/render_results.py`
- `tests/test_render.py`

**Estimated scope:** Medium

---

## Task 20: CI and GitHub publication

**Description:** Add a GitHub Actions workflow for lint and unit tests (no model downloads, no API calls), add a licence, and publish the repo.

**Acceptance criteria:**
- [ ] Workflow runs `ruff check` and `pytest -q` on push and passes
- [ ] No secrets, `.env` or personal data in the history
- [ ] Repo is pushed with description and topics set

**Verification:**
- [ ] CI is green on the default branch
- [ ] Manual check: **human confirms account, repo name and visibility before the push**

**Dependencies:** Task 19

**Files likely touched:**
- `.github/workflows/ci.yml`
- `LICENSE`

**Estimated scope:** Small

---

## Checkpoint: Complete
- [ ] All tests pass and CI is green
- [ ] Fresh clone reproduces the README table from the committed cache
- [ ] All three scenarios have a reported result, whether or not the hypothesis held
- [ ] Final review with human
