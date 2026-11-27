"""Data schemas for the corpus, queries and relevance labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter

Seniority = Literal["junior", "mid", "senior", "lead"]
JobTag = Literal["literal", "descriptive", "seniority_mismatch", "buzzword_decoy"]
QueryType = Literal["explicit", "implicit"]


class Job(BaseModel):
    id: str
    family: str  # role family the posting was generated from (metadata, never indexed)
    title: str
    company: str
    seniority: Seniority
    description: str
    required_skills: list[str]
    tag: JobTag

    @property
    def text(self) -> str:
        """The text retrievers index and judges see. Excludes family and tag."""
        skills = ", ".join(self.required_skills)
        return f"{self.title} ({self.seniority})\n{self.description}\nRequired skills: {skills}"


class Query(BaseModel):
    id: str
    type: QueryType
    family: str
    seniority: Seniority
    text: str
    intended_job_ids: list[str] = Field(min_length=1)


class Label(BaseModel):
    query_id: str
    job_id: str
    score: int = Field(ge=0, le=3)
    judge: str  # e.g. "v2" or "human"
    reasoning: str = ""


class GoldenLabel(BaseModel):
    """A human relevance score for one query-job pair, with the stratum it was sampled from."""

    query_id: str
    job_id: str
    score: int = Field(ge=0, le=3)
    stratum: str
    note: str = ""


_JOBS = TypeAdapter(list[Job])
_QUERIES = TypeAdapter(list[Query])
_GOLDEN = TypeAdapter(list[GoldenLabel])


def save_jobs(jobs: list[Job], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_JOBS.dump_json(jobs, indent=2))


def load_jobs(path: Path) -> list[Job]:
    return _JOBS.validate_json(Path(path).read_bytes())


def save_queries(queries: list[Query], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_QUERIES.dump_json(queries, indent=2))


def load_queries(path: Path) -> list[Query]:
    return _QUERIES.validate_json(Path(path).read_bytes())


def save_golden(labels: list[GoldenLabel], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_GOLDEN.dump_json(labels, indent=2))


def load_golden(path: Path) -> list[GoldenLabel]:
    return _GOLDEN.validate_json(Path(path).read_bytes())


def load_json(path: Path):
    return json.loads(Path(path).read_text())
