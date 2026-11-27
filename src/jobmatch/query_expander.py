"""LLM query expansion and the `full` pipeline (expanded retrieval + re-ranking).

The expander turns a short keyword query or a resume summary into structured fields: likely role
titles, skills the text names explicitly, and skills it implies. The search text built from them
always starts with the user's original wording, so expansion can only add terms, never replace.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, Field

from jobmatch.embeddings import Embedder
from jobmatch.llm import Completion, LLMError
from jobmatch.pipeline import Pipeline, SearchResult, register
from jobmatch.reranker import CrossEncoder, RerankPipeline
from jobmatch.retrieval import HybridPipeline
from jobmatch.schemas import Job

MAX_TERMS_PER_FIELD = 8

EXPANSION_SYSTEM_PROMPT = """\
You expand job-search queries for a job matching engine.
The input is either a short keyword query or a candidate's resume summary. Extract:
- role_titles: job titles this person would plausibly apply for or be hired as.
- explicit_skills: technologies, tools and methods the text names directly.
- implied_skills: concrete technologies, tools and methods that someone with this experience
  would normally use, or that a job posting for this kind of work would name, even though the
  text does not mention them.

Rules:
- Use short concrete terms (a tool, technique or job title), never sentences.
- At most 8 items per list. Leave a list empty rather than guessing.
- Do not add seniority words, company names or skills unrelated to the text.

Example input: "I write firmware for battery-powered medical sensors."
Example output: role_titles ["Embedded Software Engineer", "Firmware Engineer"],
explicit_skills ["firmware", "medical devices"], implied_skills ["C", "C++", "RTOS", "I2C", "SPI"]
"""


class ExpandedQuery(BaseModel):
    role_titles: list[str] = Field(default_factory=list)
    explicit_skills: list[str] = Field(default_factory=list)
    implied_skills: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class Expansion:
    original: str
    fields: ExpandedQuery
    search_text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    """Wall time of the original LLM call (replayed unchanged when served from cache)."""
    cached: bool


class ExpanderLLM(Protocol):
    def complete_with_usage(
        self, messages: list[dict], schema: type, temperature: float = 0.0
    ) -> Completion: ...


def build_search_text(original: str, fields: ExpandedQuery) -> str:
    """The original query first, then each new term once (case-insensitive), capped per field."""
    parts = [original.strip()]
    seen = {original.strip().lower()}
    for terms in (fields.role_titles, fields.explicit_skills, fields.implied_skills):
        for term in terms[:MAX_TERMS_PER_FIELD]:
            term = term.strip()
            if term and term.lower() not in seen:
                seen.add(term.lower())
                parts.append(term)
    return "\n".join(parts) if len(parts) > 1 else parts[0]


def expand(llm: ExpanderLLM, query: str) -> Expansion:
    """Expand one query. Deterministic (temperature 0) and cached by the LLM client."""
    messages = [
        {"role": "system", "content": EXPANSION_SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    done = llm.complete_with_usage(messages, ExpandedQuery, temperature=0.0)
    return Expansion(
        original=query,
        fields=done.parsed,
        search_text=build_search_text(query, done.parsed),
        prompt_tokens=done.prompt_tokens,
        completion_tokens=done.completion_tokens,
        latency_s=done.latency_s,
        cached=done.cached,
    )


@register("full")
class FullPipeline:
    """LLM query expansion, then hybrid retrieval on the expanded text, then cross-encoder
    re-ranking against the *original* query.

    Per-query expansion latency is reported as the "expand" timing and the LLM token counts in
    `usage`, so cost and latency reports can attribute them to this stage.

    With `fallback_on_error=True` an LLM failure degrades to the plain `hybrid_rerank` behaviour
    for that query (flagged in `usage["expansion_failed"]`); by default the error propagates so
    a benchmark run cannot silently report numbers for a pipeline that did not run.
    """

    name = "full"

    def __init__(
        self,
        jobs: list[Job],
        embedder: Embedder | None = None,
        cross_encoder: CrossEncoder | None = None,
        rerank_depth: int = 20,
        *,
        llm: ExpanderLLM,
        hybrid: Pipeline | None = None,
        fallback_on_error: bool = False,
    ):
        self._llm = llm
        self._fallback = fallback_on_error
        self.reranker = RerankPipeline(
            jobs,
            embedder=embedder,
            cross_encoder=cross_encoder,
            rerank_depth=rerank_depth,
            hybrid=hybrid or HybridPipeline(jobs, embedder=embedder),
        )

    def search(self, query: str, k: int = 10) -> SearchResult:
        try:
            exp = expand(self._llm, query)
        except LLMError:
            if not self._fallback:
                raise
            result = self.reranker.search(query, k)
            result.usage["expansion_failed"] = 1
            return result

        result = self.reranker.search_with(query, k, retrieval_query=exp.search_text)
        result.timings["expand"] = exp.latency_s
        result.usage.update(
            llm_prompt_tokens=exp.prompt_tokens,
            llm_completion_tokens=exp.completion_tokens,
            llm_cached=int(exp.cached),
        )
        result.info["expanded_query"] = exp.search_text
        result.info["expansion"] = exp.fields.model_dump()
        return result
