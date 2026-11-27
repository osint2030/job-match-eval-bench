"""Build the benchmark pipelines so that they share indexes, models and the LLM client.

Building each pipeline independently would embed the corpus and load the cross-encoder several
times. Here BM25, the dense index and the hybrid fusion are built once and reused.
"""

from __future__ import annotations

from jobmatch.embeddings import Embedder
from jobmatch.pipeline import Pipeline
from jobmatch.query_expander import ExpanderLLM, FullPipeline
from jobmatch.reranker import CrossEncoder, RerankPipeline
from jobmatch.retrieval import BM25Pipeline, DensePipeline, HybridPipeline
from jobmatch.schemas import Job

PIPELINE_NAMES = ("bm25", "dense", "hybrid", "hybrid_rerank", "full")


def build_pipelines(
    names: list[str],
    jobs: list[Job],
    *,
    llm: ExpanderLLM | None = None,
    embedder: Embedder | None = None,
    cross_encoder: CrossEncoder | None = None,
    rerank_depth: int = 20,
    candidate_depth: int = 50,
    fallback_on_error: bool = False,
) -> dict[str, Pipeline]:
    unknown = [n for n in names if n not in PIPELINE_NAMES]
    if unknown:
        raise KeyError(f"unknown pipeline(s) {unknown}; available: {list(PIPELINE_NAMES)}")
    if "full" in names and llm is None:
        raise ValueError("pipeline 'full' needs an LLM client (llm=...)")

    needs = set(names)
    bm25 = BM25Pipeline(jobs) if needs & {"bm25", "hybrid", "hybrid_rerank", "full"} else None
    dense = (
        DensePipeline(jobs, embedder=embedder)
        if needs & {"dense", "hybrid", "hybrid_rerank", "full"} else None
    )
    hybrid = (
        HybridPipeline(jobs, depth=candidate_depth, bm25=bm25, dense=dense)
        if needs & {"hybrid", "hybrid_rerank", "full"} else None
    )
    rerank = None
    if needs & {"hybrid_rerank", "full"}:
        rerank = RerankPipeline(
            jobs, cross_encoder=cross_encoder, rerank_depth=rerank_depth, hybrid=hybrid
        )
        cross_encoder = rerank.cross_encoder  # reuse the loaded model for `full`

    built: dict[str, Pipeline] = {}
    for name in names:
        if name == "bm25":
            built[name] = bm25
        elif name == "dense":
            built[name] = dense
        elif name == "hybrid":
            built[name] = hybrid
        elif name == "hybrid_rerank":
            built[name] = rerank
        else:
            built[name] = FullPipeline(
                jobs, cross_encoder=cross_encoder, rerank_depth=rerank_depth, llm=llm,
                hybrid=hybrid, fallback_on_error=fallback_on_error,
            )
    return built
