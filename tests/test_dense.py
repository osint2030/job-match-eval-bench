import os

import numpy as np
import pytest

from fakes import ConceptEmbedder
from jobmatch.pipeline import available_pipelines, build_pipeline
from jobmatch.retrieval import DensePipeline
from jobmatch.toy import TOY_JOBS


@pytest.fixture
def emb():
    return ConceptEmbedder()


@pytest.fixture
def dense(emb):
    return DensePipeline(TOY_JOBS, embedder=emb)


def test_registered_and_buildable_with_injected_embedder(emb):
    assert "dense" in available_pipelines()
    assert isinstance(build_pipeline("dense", TOY_JOBS, embedder=emb), DensePipeline)


def test_same_concept_with_no_shared_words_is_retrieved(dense):
    # The query shares no word with the Django/Celery posting (toy-1), but both sit on the backend
    # concept axis, so a vector search finds it. (BM25's miss on this case is in test_retrieval.)
    query = "asynchronous queues relational"
    assert "toy-1" in dense.search(query, k=3).job_ids
    assert dense.search(query, k=2).job_ids[0] in {"toy-1", "toy-2"}


def test_results_are_ordered_by_cosine_with_stage_and_score(dense):
    result = dense.search("kubernetes terraform clusters", k=5)
    assert result.results[0].job_id == "toy-5"
    assert all(r.stage == "dense" for r in result.results)
    scores = [r.score for r in result.results]
    assert scores == sorted(scores, reverse=True)
    assert -1.0 <= scores[-1] <= scores[0] <= 1.0 + 1e-6


def test_k_limits_results_and_may_exceed_corpus_size(dense):
    assert len(dense.search("python", k=3).results) == 3
    assert len(dense.search("python", k=500).results) == len(TOY_JOBS)


def test_deterministic(dense, emb):
    again = DensePipeline(TOY_JOBS, embedder=ConceptEmbedder())
    q = "enterprise spring messaging"
    assert dense.search(q).results == dense.search(q).results == again.search(q).results


def test_indexes_job_text_only_and_embeds_documents_once(dense, emb):
    assert len(emb.doc_calls) == 1 and len(emb.doc_calls[0]) == len(TOY_JOBS)
    joined = "\n".join(emb.doc_calls[0])
    assert "buzzword_decoy" not in joined and "python_backend" not in joined
    dense.search("a")
    dense.search("b")
    assert len(emb.doc_calls) == 1 and emb.query_calls == ["a", "b"]


def test_timings_split_embedding_from_vector_search(dense):
    t = dense.search("react").timings
    assert set(t) == {"embed", "vector_search"} and all(v >= 0 for v in t.values())


def test_empty_corpus_rejected(emb):
    with pytest.raises(ValueError):
        DensePipeline([], embedder=emb)


@pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1 to download/run bge-small"
)
def test_real_model_finds_paraphrase_that_bm25_misses(tmp_path):
    from jobmatch.embeddings import SentenceTransformerEmbedder

    emb = SentenceTransformerEmbedder(cache_dir=tmp_path)
    assert emb.dim == 384
    pipe = DensePipeline(TOY_JOBS, embedder=emb)
    # Resume-style wording with none of the posting's tool names.
    query = "I build asynchronous backend services, manage message queues and relational databases."
    top = pipe.search(query, k=3).job_ids
    assert "toy-1" in top or "toy-2" in top
    # Second embedding of the same text comes from the disk cache and is identical.
    np.testing.assert_allclose(emb.embed_query(query), emb.embed_query(query))
    assert any(tmp_path.rglob("*.npy"))
