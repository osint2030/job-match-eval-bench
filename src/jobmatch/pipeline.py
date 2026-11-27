"""The interface every retrieval pipeline implements, and a registry to build one by name."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from jobmatch.schemas import Job


@dataclass(frozen=True)
class ScoredJob:
    job_id: str
    score: float
    stage: str
    """Name of the stage that produced this score, e.g. "bm25", "rrf", "cross_encoder"."""


@dataclass
class SearchResult:
    results: list[ScoredJob]
    timings: dict[str, float] = field(default_factory=dict)
    """Seconds spent per stage, e.g. {"bm25": ..., "embed": ..., "rerank": ..., "expand": ...}."""
    usage: dict[str, float] = field(default_factory=dict)
    """Paid-resource usage for this query, e.g. LLM prompt/completion tokens (for cost reports)."""
    info: dict[str, object] = field(default_factory=dict)
    """Human-readable details for the UI, e.g. the expanded query text."""

    @property
    def job_ids(self) -> list[str]:
        return [r.job_id for r in self.results]


class Pipeline(Protocol):
    name: str

    def search(self, query: str, k: int = 10) -> SearchResult:
        """Return up to k jobs, best first."""
        ...


PipelineFactory = Callable[..., Pipeline]
_REGISTRY: dict[str, PipelineFactory] = {}


def register(name: str) -> Callable[[PipelineFactory], PipelineFactory]:
    """Class/function decorator: `build_pipeline(name, jobs, **config)` will call it."""

    def deco(factory: PipelineFactory) -> PipelineFactory:
        if name in _REGISTRY:
            raise ValueError(f"pipeline {name!r} is already registered")
        _REGISTRY[name] = factory
        return factory

    return deco


def available_pipelines() -> list[str]:
    _load_builtin()
    return sorted(_REGISTRY)


def build_pipeline(name: str, jobs: list[Job], **config) -> Pipeline:
    _load_builtin()
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown pipeline {name!r}; available: {sorted(_REGISTRY)}") from None
    return factory(jobs, **config)


def _load_builtin() -> None:
    # Importing registers the built-in pipelines. Lazy to avoid an import cycle.
    import jobmatch.reranker
    import jobmatch.retrieval  # noqa: F401
