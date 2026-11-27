import pytest

from fakes import ConceptEmbedder, TableCrossEncoder
from jobmatch.factory import PIPELINE_NAMES, build_pipelines
from jobmatch.toy import TOY_JOBS
from test_query_expander import FakeExpanderLLM


def build(names, **kw):
    emb = ConceptEmbedder()
    kw.setdefault("cross_encoder", TableCrossEncoder({}))
    kw.setdefault("llm", FakeExpanderLLM())
    return build_pipelines(names, TOY_JOBS, embedder=emb, **kw), emb


def test_builds_all_five_pipelines_that_answer_queries():
    pipes, _ = build(list(PIPELINE_NAMES), rerank_depth=3)
    assert list(pipes) == ["bm25", "dense", "hybrid", "hybrid_rerank", "full"]
    for name, pipe in pipes.items():
        assert pipe.search("python backend", 3).results, name


def test_the_corpus_is_embedded_only_once_for_all_pipelines():
    _, emb = build(list(PIPELINE_NAMES))
    assert len(emb.doc_calls) == 1


def test_indexes_are_shared_between_pipelines():
    pipes, _ = build(["dense", "hybrid", "hybrid_rerank", "full"])
    assert pipes["hybrid"].dense is pipes["dense"]
    assert pipes["hybrid_rerank"].hybrid is pipes["hybrid"]
    assert pipes["full"].reranker.hybrid is pipes["hybrid"]
    assert pipes["full"].reranker.cross_encoder is pipes["hybrid_rerank"].cross_encoder


def test_only_what_is_needed_is_built():
    _, emb = build(["bm25"])
    assert emb.doc_calls == []  # no dense index for a BM25-only run


def test_rerank_and_candidate_depth_are_passed_through():
    pipes, _ = build(["hybrid_rerank"], rerank_depth=7, candidate_depth=30)
    assert pipes["hybrid_rerank"].rerank_depth == 7 and pipes["hybrid_rerank"].hybrid.depth == 30


def test_unknown_names_and_missing_llm_are_rejected():
    with pytest.raises(KeyError, match="unknown pipeline"):
        build_pipelines(["bm25", "nope"], TOY_JOBS)
    with pytest.raises(ValueError, match="needs an LLM"):
        build_pipelines(["full"], TOY_JOBS, embedder=ConceptEmbedder(),
                        cross_encoder=TableCrossEncoder({}))
