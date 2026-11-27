"""Retrievers: BM25, dense vector search on Qdrant, and their Reciprocal Rank Fusion (hybrid)."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from jobmatch.embeddings import Embedder, SentenceTransformerEmbedder
from jobmatch.pipeline import ScoredJob, SearchResult, register
from jobmatch.schemas import Job

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@register("bm25")
class BM25Pipeline:
    """Lexical baseline: BM25 (Okapi) over each job's title, description and skills.

    Documents with a score of zero or less (no query term in common) are not returned, so a query
    with no lexical overlap yields an empty list instead of arbitrary jobs.
    """

    name = "bm25"

    def __init__(self, jobs: list[Job]):
        if not jobs:
            raise ValueError("cannot index an empty corpus")
        self._ids = [j.id for j in jobs]
        self._index = BM25Okapi([tokenize(j.text) for j in jobs])

    def search(self, query: str, k: int = 10) -> SearchResult:
        start = time.perf_counter()
        tokens = tokenize(query)
        scores = self._index.get_scores(tokens) if tokens else [0.0] * len(self._ids)
        # Stable order: higher score first, ties broken by corpus position.
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        hits = [
            ScoredJob(self._ids[i], float(scores[i]), self.name)
            for i in order[:k]
            if scores[i] > 0
        ]
        return SearchResult(hits, {self.name: time.perf_counter() - start})


@register("dense")
class DensePipeline:
    """Dense retrieval: cosine similarity between query and job embeddings, stored in Qdrant.

    Uses Qdrant's in-memory mode, so no server or Docker is needed. The embedder defaults to
    BAAI/bge-small-en-v1.5 (384-d) and is injectable for tests and for the dimension sweep.
    """

    name = "dense"
    _COLLECTION = "jobs"

    def __init__(self, jobs: list[Job], embedder: Embedder | None = None):
        if not jobs:
            raise ValueError("cannot index an empty corpus")
        self.embedder = embedder or SentenceTransformerEmbedder()
        self._ids = [j.id for j in jobs]
        vectors = self.embedder.embed_documents([j.text for j in jobs])

        self._client = QdrantClient(":memory:")
        self._client.create_collection(
            self._COLLECTION,
            vectors_config=models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE),
        )
        self._client.upsert(
            self._COLLECTION,
            points=[
                models.PointStruct(id=i, vector=v.tolist()) for i, v in enumerate(vectors)
            ],
        )

    def search(self, query: str, k: int = 10) -> SearchResult:
        start = time.perf_counter()
        qvec = self.embedder.embed_query(query)
        embedded = time.perf_counter()
        points = self._client.query_points(
            self._COLLECTION, query=qvec.tolist(), limit=min(k, len(self._ids))
        ).points
        # Ties broken by corpus position, matching the BM25 pipeline.
        points = sorted(points, key=lambda p: (-p.score, p.id))
        hits = [ScoredJob(self._ids[p.id], float(p.score), self.name) for p in points]
        done = time.perf_counter()
        return SearchResult(hits, {"embed": embedded - start, "vector_search": done - embedded})


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(doc) = sum over rankings of 1 / (k + rank), rank starting at 1.

    A document missing from a ranking simply gets no contribution from it. Returns (doc, score)
    sorted best first; ties keep first-seen order (earlier ranking, then earlier rank).
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(dict.fromkeys(ranking), start=1):  # a repeat counts once
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


@register("hybrid")
class HybridPipeline:
    """BM25 + dense retrieval fused with RRF.

    Each retriever contributes its top `depth` results (default 50, the candidate list handed to
    the re-ranker later); the fused list is cut to `k`. Pass prebuilt `bm25` / `dense` pipelines
    to share one index between several pipelines instead of re-embedding the corpus.
    """

    name = "hybrid"

    def __init__(
        self,
        jobs: list[Job],
        embedder: Embedder | None = None,
        depth: int = 50,
        rrf_k: int = 60,
        *,
        bm25: BM25Pipeline | None = None,
        dense: DensePipeline | None = None,
    ):
        self.bm25 = bm25 or BM25Pipeline(jobs)
        self.dense = dense or DensePipeline(jobs, embedder=embedder)
        self.depth, self.rrf_k = depth, rrf_k

    def search(self, query: str, k: int = 10) -> SearchResult:
        depth = max(self.depth, k)
        lexical = self.bm25.search(query, depth)
        semantic = self.dense.search(query, depth)
        start = time.perf_counter()
        fused = rrf([lexical.job_ids, semantic.job_ids], self.rrf_k)[:k]
        hits = [ScoredJob(job_id, score, "rrf") for job_id, score in fused]
        timings = {**lexical.timings, **semantic.timings, "rrf": time.perf_counter() - start}
        return SearchResult(hits, timings)
