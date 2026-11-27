import os

import pytest

from fakes import TEXT_TO_ID, ConceptEmbedder, StubHybrid, TableCrossEncoder
from jobmatch.pipeline import available_pipelines, build_pipeline
from jobmatch.reranker import RerankPipeline
from jobmatch.toy import TOY_JOBS

FUSED = ["toy-1", "toy-2", "toy-3", "toy-4", "toy-5", "toy-6"]


def make(table, depth=4, ids=FUSED):
    ce = TableCrossEncoder(table)
    stub = StubHybrid(ids)
    return RerankPipeline(TOY_JOBS, cross_encoder=ce, rerank_depth=depth, hybrid=stub), ce, stub


def test_registered_and_buildable():
    assert "hybrid_rerank" in available_pipelines()
    pipe = build_pipeline(
        "hybrid_rerank", TOY_JOBS, embedder=ConceptEmbedder(), cross_encoder=TableCrossEncoder({})
    )
    assert isinstance(pipe, RerankPipeline)


def test_cross_encoder_scores_decide_the_order():
    pipe, _, _ = make({"toy-4": 9.0, "toy-2": 5.0, "toy-1": 1.0, "toy-3": 0.5}, depth=4)
    result = pipe.search("q", k=4)
    assert result.job_ids == ["toy-4", "toy-2", "toy-1", "toy-3"]
    assert all(r.stage == "cross_encoder" for r in result.results)
    assert [r.score for r in result.results] == [9.0, 5.0, 1.0, 0.5]


def test_only_reorders_the_candidates_it_was_given():
    # toy-6 is the reranker's favourite but sits outside the top-4 fused candidates.
    pipe, ce, _ = make({"toy-6": 100.0, "toy-3": 1.0}, depth=4)
    result = pipe.search("q", k=4)
    assert set(result.job_ids) == {"toy-1", "toy-2", "toy-3", "toy-4"}
    assert "toy-6" not in result.job_ids
    assert len(ce.calls) == 1 and len(ce.calls[0]) == 4  # scored as one batch of 4 pairs


def test_scored_in_a_single_batch_with_query_and_job_text():
    pipe, ce, _ = make({}, depth=3)
    pipe.search("my query", k=3)
    assert len(ce.calls) == 1
    assert [q for q, _ in ce.calls[0]] == ["my query"] * 3
    assert [TEXT_TO_ID[d] for _, d in ce.calls[0]] == ["toy-1", "toy-2", "toy-3"]


def test_k_larger_than_depth_appends_the_rest_in_fused_order():
    pipe, _, _ = make({"toy-3": 9.0}, depth=3)
    result = pipe.search("q", k=6)
    assert result.job_ids == ["toy-3", "toy-1", "toy-2", "toy-4", "toy-5", "toy-6"]
    assert [r.stage for r in result.results] == ["cross_encoder"] * 3 + ["rrf"] * 3


def test_k_smaller_than_depth_still_reranks_the_full_depth_then_cuts():
    pipe, ce, stub = make({"toy-4": 9.0}, depth=4)
    result = pipe.search("q", k=2)
    assert result.job_ids[0] == "toy-4" and len(result.results) == 2
    assert stub.asked == [4] and len(ce.calls[0]) == 4


def test_depth_zero_is_plain_hybrid_and_never_calls_the_model():
    ce = TableCrossEncoder({"toy-6": 99.0})
    stub = StubHybrid(FUSED)
    pipe = RerankPipeline(TOY_JOBS, cross_encoder=ce, rerank_depth=0, hybrid=stub)
    result = pipe.search("q", k=3)
    assert result.job_ids == ["toy-1", "toy-2", "toy-3"]
    assert ce.calls == [] and "rerank" not in result.timings


def test_depth_zero_does_not_load_a_model_when_none_is_given():
    # No cross_encoder passed and nothing to rerank: must not try to load a model.
    pipe = RerankPipeline(TOY_JOBS, rerank_depth=0, hybrid=StubHybrid(FUSED))
    assert pipe.search("q", k=2).job_ids == ["toy-1", "toy-2"]


def test_ties_keep_fused_order():
    pipe, _, _ = make({}, depth=4)  # every score is 0
    assert pipe.search("q", k=4).job_ids == ["toy-1", "toy-2", "toy-3", "toy-4"]


def test_rerank_time_is_its_own_stage_next_to_upstream_stages():
    pipe, _, _ = make({}, depth=3)
    t = pipe.search("q", k=3).timings
    assert set(t) == {"rrf", "rerank"} and t["rerank"] >= 0


def test_fewer_candidates_than_depth_and_empty_results():
    pipe, _, _ = make({"toy-2": 3.0}, depth=20, ids=["toy-1", "toy-2"])
    assert pipe.search("q", k=10).job_ids == ["toy-2", "toy-1"]
    empty, ce2, _ = make({}, depth=5, ids=[])
    assert empty.search("q", k=5).results == [] and ce2.calls == []


def test_negative_depth_rejected():
    with pytest.raises(ValueError):
        RerankPipeline(TOY_JOBS, cross_encoder=TableCrossEncoder({}), rerank_depth=-1,
                       hybrid=StubHybrid([]))


def test_works_on_top_of_the_real_hybrid_pipeline():
    pipe = build_pipeline(
        "hybrid_rerank", TOY_JOBS, embedder=ConceptEmbedder(),
        cross_encoder=TableCrossEncoder({"toy-5": 7.0}), rerank_depth=5,
    )
    result = pipe.search("kubernetes terraform clusters", k=3)
    assert result.job_ids[0] == "toy-5"
    assert {"bm25", "embed", "vector_search", "rrf", "rerank"} <= set(result.timings)


@pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1 to download the model"
)
def test_real_cross_encoder_prefers_the_matching_job():
    from jobmatch.reranker import SentenceTransformerCrossEncoder

    ce = SentenceTransformerCrossEncoder()
    query = "Kubernetes, Terraform and Prometheus site reliability engineer"
    docs = {j.id: j.text for j in TOY_JOBS}
    scores = ce.score([(query, docs[i]) for i in ("toy-5", "toy-4", "toy-3")])
    assert scores[0] == max(scores)
