import pytest

from jobmatch.app_logic import compare, example_choices, result_rows, timing_summary, usage_summary
from jobmatch.pipeline import ScoredJob, SearchResult
from jobmatch.schemas import Query
from jobmatch.toy import TOY_JOBS

JOBS = {j.id: j for j in TOY_JOBS}


def res(ids, timings=None, usage=None):
    return SearchResult([ScoredJob(i, 1.0 / (n + 1), "s") for n, i in enumerate(ids)],
                        timings or {}, usage or {})


def test_compare_splits_into_exclusive_and_shared():
    d = compare(res(["toy-1", "toy-2", "toy-3"]), res(["toy-2", "toy-4"]))
    assert d == {"only_a": {"toy-1", "toy-3"}, "only_b": {"toy-4"}, "shared": {"toy-2"}}
    assert compare(res([]), res([]))["shared"] == set()


def test_result_rows_are_in_rank_order_and_flag_exclusive_jobs():
    rows = result_rows(res(["toy-3", "toy-1"]), JOBS, exclusive={"toy-1"})
    assert [r["rank"] for r in rows] == [1, 2]
    assert [r["only_here"] for r in rows] == [False, True]
    assert rows[0]["title"] == "Data Analyst" and rows[0]["company"] == "Acme"
    assert rows[0]["score"] == 1.0 and rows[1]["score"] == 0.5
    assert "Required skills" in rows[0]["text"]


def test_timing_summary_separates_llm_from_local_time():
    t = timing_summary(res([], {"bm25": 0.004, "rerank": 0.020, "expand": 2.5}))
    assert t == {"local_ms": pytest.approx(24.0), "llm_expand_ms": pytest.approx(2500.0)}
    assert timing_summary(res([], {"bm25": 0.001})) == {"local_ms": pytest.approx(1.0)}


def test_usage_summary():
    assert usage_summary(res([], usage={"llm_prompt_tokens": 120, "llm_completion_tokens": 40})) == (
        "120 prompt + 40 completion tokens"
    )
    assert usage_summary(res([])) is None
    assert usage_summary(res([], usage={"expansion_failed": 1})) is None


def test_example_choices_lists_explicit_queries_first_and_truncates_labels():
    qs = [
        Query(id="q-2", type="implicit", family="f", seniority="mid", text="x" * 100,
              intended_job_ids=["a"]),
        Query(id="q-1", type="explicit", family="f", seniority="mid", text="django celery",
              intended_job_ids=["a"]),
    ]
    choices = example_choices(qs)
    assert choices[0] == ("[explicit] django celery", "django celery")
    assert choices[1][0].startswith("[implicit] xxx") and choices[1][0].endswith("…")
    assert choices[1][1] == "x" * 100  # the full text is what gets searched
