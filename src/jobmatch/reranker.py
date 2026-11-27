"""Cross-encoder re-ranking of the hybrid candidate list (pipeline `hybrid_rerank`).

A cross-encoder reads the query and one job together and outputs a relevance score. It is far
more accurate than comparing two independent embeddings but costs one model pass per pair, so it
is only applied to the top `rerank_depth` fused candidates.
"""

from __future__ import annotations

import time
from typing import Protocol

from jobmatch.embeddings import Embedder
from jobmatch.pipeline import Pipeline, ScoredJob, SearchResult, register
from jobmatch.retrieval import HybridPipeline
from jobmatch.schemas import Job


class CrossEncoder(Protocol):
    name: str

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Relevance score for each (query, document) pair; higher is more relevant."""
        ...


class SentenceTransformerCrossEncoder:
    """sentence-transformers cross-encoder, scored in batches."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 32,
        max_length: int = 512,
    ):
        from sentence_transformers import CrossEncoder as _CrossEncoder  # heavy import, keep lazy

        self.name = model_name
        self._model = _CrossEncoder(model_name, max_length=max_length)
        self._batch_size = batch_size

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        scores = self._model.predict(
            pairs, batch_size=self._batch_size, show_progress_bar=False
        )
        return [float(s) for s in scores]


@register("hybrid_rerank")
class RerankPipeline:
    """Hybrid retrieval, then a cross-encoder re-orders the top `rerank_depth` candidates.

    The re-ranker only reorders the candidates it is given; it never adds documents. When more
    than `rerank_depth` results are requested, the remaining fused candidates follow the
    re-ranked ones in their original order. `rerank_depth=0` disables re-ranking (plain hybrid),
    which the quality/latency sweep uses as its baseline.
    """

    name = "hybrid_rerank"

    def __init__(
        self,
        jobs: list[Job],
        embedder: Embedder | None = None,
        cross_encoder: CrossEncoder | None = None,
        rerank_depth: int = 20,
        *,
        hybrid: Pipeline | None = None,
    ):
        if rerank_depth < 0:
            raise ValueError("rerank_depth must be >= 0")
        self.hybrid = hybrid or HybridPipeline(jobs, embedder=embedder)
        self.rerank_depth = rerank_depth
        self._text = {j.id: j.text for j in jobs}
        self.cross_encoder = cross_encoder
        if cross_encoder is None and rerank_depth > 0:
            self.cross_encoder = SentenceTransformerCrossEncoder()

    def search(self, query: str, k: int = 10) -> SearchResult:
        return self.search_with(query, k)

    def search_with(
        self, query: str, k: int = 10, retrieval_query: str | None = None
    ) -> SearchResult:
        """Retrieve with `retrieval_query` (default: `query`), but re-rank against `query`.

        Used by the query-expansion pipeline: expanded text widens retrieval, while the
        cross-encoder still judges relevance to what the user actually asked.
        """
        fused = self.hybrid.search(retrieval_query or query, max(k, self.rerank_depth))
        head = fused.results[: self.rerank_depth]
        tail = fused.results[self.rerank_depth : k]
        if not head:
            return SearchResult(fused.results[:k], dict(fused.timings))

        start = time.perf_counter()
        scores = self.cross_encoder.score([(query, self._text[h.job_id]) for h in head])
        # Stable sort: equal scores keep the fused order.
        order = sorted(range(len(head)), key=lambda i: -scores[i])
        reranked = [ScoredJob(head[i].job_id, scores[i], "cross_encoder") for i in order]
        timings = {**fused.timings, "rerank": time.perf_counter() - start}
        return SearchResult((reranked + list(tail))[:k], timings)
