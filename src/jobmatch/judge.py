"""LLM-as-judge relevance grading on a 0-3 scale, in two prompt versions.

v1  naive: a plain "rate the match" instruction. Expected to under-score matches whose wording
    differs from the query (the "conservative literal judge" failure).
v2  calibrated: an explicit rubric that grades underlying competency, role intent and seniority
    rather than keyword overlap, and caps pure buzzword overlap at 1.

Both versions share one output schema so that only the prompt differs between them.
The judge sees only the query text and the job's text, never the job's family or tag.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field

from jobmatch.llm import LLMError
from jobmatch.schemas import Job, Label


class RelevanceJudgment(BaseModel):
    reasoning: str = Field(
        description="Step-by-step analysis of skill overlap, seniority match and implicit "
        "domain transferability."
    )
    literal_match_trap: bool = Field(
        description="True if the job uses different terminology than the query/resume but "
        "requires the same underlying competency."
    )
    score: int = Field(
        description="Relevance from 0 (irrelevant) to 3 (perfect match).", ge=0, le=3
    )


JUDGE_V1_PROMPT = """\
You are a relevance judge for a job search engine.
Given a search query (or candidate profile) and a job posting, rate how relevant the job is
to the query on a scale from 0 to 3:
0 = not relevant, 1 = slightly relevant, 2 = relevant, 3 = highly relevant.
"""

JUDGE_V2_PROMPT = """\
You are an expert Search Relevance Evaluator for a job matching engine.
Evaluate how well a retrieved Job Posting matches a Candidate Profile / Search Query.

CALIBRATION RULE (avoid conservative literal bias):
Do NOT penalize a match simply because exact keywords are missing. If a candidate searches for
"Applied AI / RAG pipelines" and the job asks for "Semantic Search & Vector Databases",
recognize this as a strong semantic match. Judge the underlying competencies, the seniority
level and the role intent, not the wording. Set literal_match_trap to true when the job and the
query use different terminology for the same competency.

The opposite error matters too: shared buzzwords are not a match. Two roles that both mention
"Python" or "AI" but do different work are not relevant.

Scoring rubric:
- 3 (Highly Relevant): Core skills, role intent and seniority align, either explicitly or via a
  valid semantic equivalence.
- 2 (Moderately Relevant): Correct domain and role, but missing one or two secondary
  requirements, or a clear seniority gap.
- 1 (Marginally Relevant): Overlapping buzzwords or a loosely adjacent role only (for example
  both mention Python, but one is data analytics and the other is backend engineering).
- 0 (Irrelevant): A completely different role or domain.

Reason step by step before giving the score.
"""

JUDGE_PROMPTS: dict[str, str] = {"v1": JUDGE_V1_PROMPT, "v2": JUDGE_V2_PROMPT}


class LLM(Protocol):
    def complete(self, messages: list[dict], schema: type, temperature: float = 0.0): ...


def build_messages(query: str, job: Job, version: str) -> list[dict]:
    try:
        system = JUDGE_PROMPTS[version]
    except KeyError:
        raise ValueError(f"unknown judge version {version!r}; known: {sorted(JUDGE_PROMPTS)}") from None
    user = f"SEARCH QUERY / CANDIDATE PROFILE:\n{query}\n\nJOB POSTING:\n{job.text}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def judge(llm: LLM, query: str, job: Job, version: str = "v2") -> RelevanceJudgment:
    """Grade one query-job pair. Temperature 0 and cached by the LLM client.

    If a model keeps returning malformed output (e.g. echoing the schema), retry the pair at a
    slightly higher temperature instead of losing the whole run; each retry is cached too.
    """
    messages = build_messages(query, job, version)
    for temperature in (0.0, 0.4, 0.8):
        try:
            return llm.complete(messages, RelevanceJudgment, temperature=temperature)
        except LLMError as e:
            if "failed validation" not in str(e) or temperature == 0.8:
                raise
    raise AssertionError("unreachable")


def to_label(query_id: str, job_id: str, judgment: RelevanceJudgment, version: str) -> Label:
    return Label(
        query_id=query_id, job_id=job_id, score=judgment.score, judge=version,
        reasoning=judgment.reasoning,
    )
