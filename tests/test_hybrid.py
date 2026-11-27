import pytest

from fakes import ConceptEmbedder
from jobmatch.pipeline import ScoredJob, SearchResult, available_pipelines, build_pipeline
from jobmatch.retrieval import BM25Pipeline, DensePipeline, HybridPipeline, rrf
from jobmatch.toy import TOY_JOBS


def test_rrf_hand_computed_example():
    # k=60. A: ranks 1 and 2 -> 1/61 + 1/62. B: rank 2 and 1 -> 1/62 + 1/61 (tie with A).
    # C: only in the first list at rank 3 -> 1/63. D: only in the second list at rank 3 -> 1/63.
    out = dict(rrf([["A", "B", "C"], ["B", "A", "D"]], k=60))
    assert out["A"] == pytest.approx(1 / 61 + 1 / 62)
    assert out["B"] == pytest.approx(1 / 62 + 1 / 61)
    assert out["C"] == pytest.approx(1 / 63) and out["D"] == pytest.approx(1 / 63)


def test_rrf_documents_in_both_lists_beat_documents_in_one():
    fused = [d for d, _ in rrf([["only_a", "both"], ["both", "only_b"]])]
    assert fused[0] == "both"
    assert set(fused) == {"only_a", "both", "only_b"}  # single-list documents are kept


def test_rrf_ties_keep_first_seen_order_and_repeats_count_once():
    assert [d for d, _ in rrf([["x"], ["y"]])] == ["x", "y"]
    assert rrf([["x", "x", "x"]]) == [("x", pytest.approx(1 / 61))]
    assert rrf([]) == [] and rrf([[], []]) == []


def test_rrf_k_changes_how_much_rank_matters():
    low_k = dict(rrf([["a", "b"]], k=1))
    high_k = dict(rrf([["a", "b"]], k=1000))
    assert low_k["a"] / low_k["b"] > high_k["a"] / high_k["b"]


@pytest.fixture
def emb():
    return ConceptEmbedder()


@pytest.fixture
def hybrid(emb):
    return HybridPipeline(TOY_JOBS, embedder=emb)


def test_registered_and_buildable(emb):
    assert "hybrid" in available_pipelines()
    assert isinstance(build_pipeline("hybrid", TOY_JOBS, embedder=emb), HybridPipeline)


def test_exact_keyword_query_still_finds_the_exact_job_first(hybrid):
    result = hybrid.search("django rest celery", k=3)
    assert result.job_ids[0] == "toy-1"
    assert all(r.stage == "rrf" for r in result.results)


def test_finds_what_either_retriever_finds(hybrid):
    # "queues" is a BM25 hit for toy-2 only; the concept embedder lifts toy-1 and toy-2 together.
    ids = hybrid.search("asynchronous queues relational", k=5).job_ids
    assert "toy-1" in ids and "toy-2" in ids


def test_scores_descend_and_k_limits_results(hybrid):
    result = hybrid.search("python backend", k=3)
    scores = [r.score for r in result.results]
    assert len(scores) <= 3 and scores == sorted(scores, reverse=True)


class RecordingPipeline:
    """Returns a fixed ranking and remembers the k it was asked for."""

    def __init__(self, ids):
        self.ids, self.asked = ids, []

    def search(self, query, k=10):
        self.asked.append(k)
        return SearchResult([ScoredJob(i, 1.0, "stub") for i in self.ids[:k]], {})


def _stubbed(depth):
    bm25, dense = RecordingPipeline(["a", "b", "c", "d"]), RecordingPipeline(["d", "c", "b", "a"])
    return HybridPipeline([], bm25=bm25, dense=dense, depth=depth), bm25, dense


def test_each_retriever_is_asked_for_depth_candidates():
    h, bm25, dense = _stubbed(depth=3)
    h.search("q", k=2)
    assert bm25.asked == [3] and dense.asked == [3]


def test_asking_for_more_than_depth_widens_the_pool_instead_of_truncating():
    h, bm25, dense = _stubbed(depth=2)
    result = h.search("q", k=4)
    assert bm25.asked == [4] and dense.asked == [4]
    assert len(result.results) == 4


def test_depth_changes_the_fused_ranking():
    # Fused over depth 2: a and d each appear once at rank 1 in one list -> tie.
    # Fused over depth 4: every document appears in both lists, scores differ by rank sums.
    shallow, _, _ = _stubbed(depth=2)
    deep, _, _ = _stubbed(depth=4)
    assert len(shallow.search("q", k=1).results) == 1
    assert [r.job_id for r in shallow.search("q", k=2).results] == ["a", "d"]
    assert {r.job_id for r in deep.search("q", k=4).results} == {"a", "b", "c", "d"}


def test_can_share_prebuilt_indexes_without_re_embedding(emb):
    dense = DensePipeline(TOY_JOBS, embedder=emb)
    bm25 = BM25Pipeline(TOY_JOBS)
    h = HybridPipeline(TOY_JOBS, bm25=bm25, dense=dense)
    h.search("react")
    assert len(emb.doc_calls) == 1  # the corpus was embedded once, by DensePipeline


def test_timings_include_every_stage(hybrid):
    assert set(hybrid.search("react").timings) == {"bm25", "embed", "vector_search", "rrf"}


def test_deterministic(emb):
    a = HybridPipeline(TOY_JOBS, embedder=emb).search("enterprise spring messaging").results
    b = HybridPipeline(TOY_JOBS, embedder=ConceptEmbedder()).search("enterprise spring messaging").results
    assert a == b
