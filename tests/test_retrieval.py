import pytest

from jobmatch.pipeline import available_pipelines, build_pipeline
from jobmatch.retrieval import BM25Pipeline, tokenize
from jobmatch.toy import TOY_JOBS


@pytest.fixture(scope="module")
def bm25():
    return build_pipeline("bm25", TOY_JOBS)


def test_tokenize_lowercases_and_splits():
    assert tokenize("Django REST, Celery/Redis!") == ["django", "rest", "celery", "redis"]


def test_registry_builds_bm25_and_rejects_unknown_names():
    assert "bm25" in available_pipelines()
    assert isinstance(build_pipeline("bm25", TOY_JOBS), BM25Pipeline)
    with pytest.raises(KeyError, match="unknown pipeline"):
        build_pipeline("nope", TOY_JOBS)


def test_exact_keyword_job_ranks_first(bm25):
    result = bm25.search("django rest celery")
    assert result.job_ids[0] == "toy-1"


def test_results_carry_id_score_and_stage(bm25):
    hit = bm25.search("kubernetes terraform").results[0]
    assert hit.job_id == "toy-5" and hit.score > 0 and hit.stage == "bm25"


def test_results_are_sorted_and_limited_by_k(bm25):
    result = bm25.search("python sql backend engineer", k=2)
    assert len(result.results) <= 2
    scores = [r.score for r in result.results]
    assert scores == sorted(scores, reverse=True)


def test_deterministic_across_runs_and_instances(bm25):
    again = build_pipeline("bm25", TOY_JOBS)
    q = "backend engineer python"
    assert bm25.search(q).results == bm25.search(q).results == again.search(q).results


def test_no_lexical_overlap_returns_nothing(bm25):
    assert bm25.search("quantum gardening").results == []
    assert bm25.search("").results == []


def test_vocabulary_mismatch_is_a_known_weakness(bm25):
    # The descriptive posting (toy-2) is a strong semantic match for "celery redis postgresql"
    # but shares none of the tool names, so BM25 cannot return it. This is scenario 1.
    assert "toy-2" not in bm25.search("celery redis postgresql", k=8).job_ids


def test_timing_is_recorded(bm25):
    assert bm25.search("react").timings["bm25"] >= 0.0


def test_empty_corpus_is_rejected():
    with pytest.raises(ValueError):
        BM25Pipeline([])


def test_index_excludes_family_and_tag(bm25):
    # "buzzword_decoy" and the family key are metadata and must not be searchable.
    assert bm25.search("buzzword_decoy").results == []
    assert bm25.search("python_backend").results == []
