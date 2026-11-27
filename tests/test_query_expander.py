import pytest

from fakes import FUSED_IDS, ConceptEmbedder, StubHybrid, TableCrossEncoder
from jobmatch.llm import Completion, LLMError
from jobmatch.pipeline import available_pipelines, build_pipeline
from jobmatch.query_expander import (
    EXPANSION_SYSTEM_PROMPT,
    ExpandedQuery,
    FullPipeline,
    build_search_text,
    expand,
)
from jobmatch.toy import TOY_JOBS


class FakeExpanderLLM:
    """Returns a canned ExpandedQuery with fixed usage numbers and records each request."""

    def __init__(self, fields: ExpandedQuery | None = None, fail: bool = False):
        self.fields = fields or ExpandedQuery(
            role_titles=["Backend Engineer"],
            explicit_skills=["python"],
            implied_skills=["Celery", "Redis", "PostgreSQL"],
        )
        self.fail, self.calls = fail, []

    def complete_with_usage(self, messages, schema, temperature=0.0):
        self.calls.append((messages, schema, temperature))
        if self.fail:
            raise LLMError("gave up after 8 retries (HTTP 429)")
        assert schema is ExpandedQuery
        return Completion(self.fields, prompt_tokens=120, completion_tokens=40, latency_s=2.5,
                          cached=False)


def test_expand_returns_structured_fields_and_usage():
    llm = FakeExpanderLLM()
    exp = expand(llm, "python backend")
    assert exp.fields.implied_skills == ["Celery", "Redis", "PostgreSQL"]
    assert (exp.prompt_tokens, exp.completion_tokens, exp.latency_s) == (120, 40, 2.5)
    assert exp.original == "python backend" and exp.cached is False


def test_expand_sends_system_prompt_query_and_zero_temperature():
    llm = FakeExpanderLLM()
    expand(llm, "ml engineer")
    messages, _, temperature = llm.calls[0]
    assert messages[0] == {"role": "system", "content": EXPANSION_SYSTEM_PROMPT}
    assert messages[1] == {"role": "user", "content": "ml engineer"}
    assert temperature == 0.0


def test_original_query_is_always_preserved_first():
    exp = expand(FakeExpanderLLM(), "python backend")
    assert exp.search_text.splitlines()[0] == "python backend"
    for term in ("Backend Engineer", "Celery", "Redis", "PostgreSQL"):
        assert term in exp.search_text


def test_expansion_adds_terms_without_duplicates_or_original_words_repeated():
    fields = ExpandedQuery(
        role_titles=["Backend Engineer", "backend engineer"],
        explicit_skills=["Python", "python"],
        implied_skills=["Redis", "REDIS", "  ", "python backend"],  # last equals the original
    )
    text = build_search_text("python backend", fields)
    assert text.splitlines() == ["python backend", "Backend Engineer", "Python", "Redis"]


def test_empty_expansion_leaves_the_query_unchanged():
    assert build_search_text("  react developer ", ExpandedQuery()) == "react developer"


def test_each_field_is_capped():
    fields = ExpandedQuery(implied_skills=[f"skill{i}" for i in range(30)])
    assert len(build_search_text("q", fields).splitlines()) == 1 + 8


def test_expanded_query_defaults_missing_lists_to_empty():
    assert ExpandedQuery.model_validate_json('{"implied_skills": ["Go"]}').role_titles == []


# ------------------------------------------------------------------ full pipeline
def make(llm=None, depth=4, fallback=False, table=None):
    stub = StubHybrid(FUSED_IDS)
    ce = TableCrossEncoder(table or {})
    llm = llm or FakeExpanderLLM()
    pipe = FullPipeline(
        TOY_JOBS, cross_encoder=ce, rerank_depth=depth, llm=llm, hybrid=stub,
        fallback_on_error=fallback,
    )
    return pipe, llm, stub, ce


def test_registered_and_buildable():
    assert "full" in available_pipelines()
    pipe = build_pipeline(
        "full", TOY_JOBS, embedder=ConceptEmbedder(), cross_encoder=TableCrossEncoder({}),
        llm=FakeExpanderLLM(),
    )
    assert isinstance(pipe, FullPipeline)


def test_retrieval_uses_expanded_text_but_reranking_uses_the_original_query():
    pipe, _, stub, ce = make(table={"toy-4": 9.0})
    result = pipe.search("python backend", k=4)

    retrieval_query = stub.queries[0]
    assert retrieval_query.startswith("python backend") and "Celery" in retrieval_query
    assert {q for q, _ in ce.calls[0]} == {"python backend"}  # not the expanded text
    assert result.job_ids[0] == "toy-4"


def test_records_expansion_latency_and_token_usage_per_query():
    pipe, _, _, _ = make()
    result = pipe.search("python backend", k=3)
    assert result.timings["expand"] == 2.5 and "rerank" in result.timings
    assert result.usage == {"llm_prompt_tokens": 120, "llm_completion_tokens": 40, "llm_cached": 0}


def test_one_llm_call_per_query():
    pipe, llm, _, _ = make()
    pipe.search("a")
    pipe.search("b")
    assert [c[0][1]["content"] for c in llm.calls] == ["a", "b"]


def test_llm_failure_propagates_by_default():
    pipe, _, _, _ = make(llm=FakeExpanderLLM(fail=True))
    with pytest.raises(LLMError):
        pipe.search("python backend")


def test_fallback_runs_plain_hybrid_rerank_and_flags_the_query():
    pipe, _, stub, _ = make(llm=FakeExpanderLLM(fail=True), fallback=True)
    result = pipe.search("python backend", k=3)
    assert stub.queries == ["python backend"]  # unexpanded
    assert result.usage == {"expansion_failed": 1}
    assert "expand" not in result.timings and len(result.results) == 3


def test_depth_zero_still_expands_but_never_calls_the_cross_encoder():
    pipe, llm, stub, ce = make(depth=0)
    result = pipe.search("python backend", k=3)
    assert len(llm.calls) == 1 and ce.calls == []
    assert stub.queries[0].startswith("python backend") and "Celery" in stub.queries[0]
    assert result.timings["expand"] == 2.5


def test_expansion_moves_a_job_the_original_wording_barely_matches_up_the_ranking():
    # Real hybrid retrieval over the toy corpus. "Celery" appears in toy-1 only. The query
    # "reports" shares no word with toy-1, but the LLM-implied skills do.
    from jobmatch.retrieval import HybridPipeline

    hybrid = HybridPipeline(TOY_JOBS, embedder=ConceptEmbedder())
    llm = FakeExpanderLLM(ExpandedQuery(implied_skills=["Celery", "Redis"]))
    full = FullPipeline(TOY_JOBS, cross_encoder=TableCrossEncoder({}), rerank_depth=0, llm=llm,
                        hybrid=hybrid)
    plain = hybrid.search("reports", k=8).job_ids
    expanded = full.search("reports", k=8).job_ids
    assert expanded.index("toy-1") < plain.index("toy-1")
    assert expanded[0] == "toy-1"
