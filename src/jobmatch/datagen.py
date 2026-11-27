"""Synthetic corpus and query generation with built-in trap categories.

Layout: 10 role families x 20 postings = 200 jobs, and 5 queries per family = 50 queries.
Per family the postings are:
    7 literal             tool-name vocabulary (matches explicit queries lexically)
    7 descriptive         same competency, capability vocabulary, none of the tool names
                          (vocabulary-mismatch traps for implicit queries)
    3 seniority_mismatch  right domain, wrong level
    3 buzzword_decoy      different role that shares a buzzword with the family

A query's intended targets are the family's 14 literal and descriptive postings (the family's
primary seniority). Explicit queries use tool names; implicit queries are resume-style and must
not contain any of them.

Generation is reproducible: the LLM client caches every call and prompts are deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, Field

from jobmatch.parallel import pmap
from jobmatch.schemas import Job, JobTag, Query, Seniority


@dataclass(frozen=True)
class Family:
    key: str
    role: str
    seniority: Seniority  # primary level of the family's matching postings
    tools: tuple[str, ...]  # literal vocabulary
    capabilities: tuple[str, ...]  # descriptive vocabulary
    decoy_role: str
    decoy_terms: tuple[str, ...]  # buzzwords the decoy role shares with this family


FAMILIES: tuple[Family, ...] = (
    Family("python_backend", "Backend Engineer (Python)", "mid",
           ("Django REST", "Celery", "Redis", "PostgreSQL"),
           ("asynchronous backend services", "message queue management", "relational databases",
            "REST API design"),
           "Data Analyst", ("Python", "SQL")),
    Family("ml_engineer", "Machine Learning Engineer", "senior",
           ("PyTorch", "scikit-learn", "MLflow", "Airflow"),
           ("training and deploying models", "experiment tracking", "feature pipelines",
            "model monitoring"),
           "Sales Operations Analyst", ("machine learning", "predictive analytics")),
    Family("applied_ai", "Applied AI Engineer", "mid",
           ("LangChain", "RAG", "Pinecone", "FAISS"),
           ("semantic search over documents", "grounding language model answers",
            "vector databases", "retrieval quality evaluation"),
           "Technical Recruiter (AI)", ("LLM", "RAG", "AI")),
    Family("devops_sre", "DevOps / Site Reliability Engineer", "senior",
           ("Kubernetes", "Terraform", "Prometheus", "ArgoCD"),
           ("container orchestration", "infrastructure as code", "service observability",
            "deployment automation"),
           "IT Helpdesk Technician", ("Linux", "cloud")),
    Family("frontend", "Frontend Engineer", "mid",
           ("React", "TypeScript", "Redux", "Webpack"),
           ("component-based user interfaces", "type-safe client applications",
            "client state management", "accessible interfaces"),
           "Brand Designer", ("UI", "design systems")),
    Family("data_engineer", "Data Engineer", "senior",
           ("Spark", "Kafka", "dbt", "Snowflake"),
           ("batch and streaming pipelines", "data warehouse modelling", "event ingestion",
            "data quality checks"),
           "Business Analyst", ("data pipelines", "SQL")),
    Family("appsec", "Application Security Engineer", "mid",
           ("Burp Suite", "OWASP ZAP", "Semgrep", "CodeQL"),
           ("finding vulnerabilities in web applications", "secure code review",
            "penetration testing", "security design reviews"),
           "Physical Security Supervisor", ("security", "risk assessment")),
    Family("android", "Android Engineer", "senior",
           ("Kotlin", "Jetpack Compose", "Retrofit", "Room"),
           ("native Android apps", "declarative mobile interfaces", "offline-first local storage",
            "network layers for mobile clients"),
           "Mobile Marketing Manager", ("mobile app", "Android")),
    Family("data_scientist", "Data Scientist (Experimentation)", "mid",
           ("Optimizely", "CUPED", "PyMC", "statsmodels"),
           ("designing online experiments", "measuring product impact",
            "statistical modelling", "interpreting noisy results"),
           "Market Research Coordinator", ("statistics", "surveys")),
    Family("java_backend", "Backend Engineer (Java)", "senior",
           ("Spring Boot", "Hibernate", "RabbitMQ", "MySQL"),
           ("enterprise service development", "object-relational mapping", "messaging between services",
            "transactional systems"),
           "Java Instructor", ("Java", "Spring")),
)

PER_FAMILY: dict[JobTag, int] = {
    "literal": 7, "descriptive": 7, "seniority_mismatch": 3, "buzzword_decoy": 3,
}
QUERIES_PER_FAMILY = 5
MAX_ATTEMPTS = 3


class JobDraft(BaseModel):
    title: str
    company: str
    description: str = Field(description="Job posting body, 100-180 words")
    required_skills: list[str] = Field(min_length=3, max_length=10)


class QueryDraft(BaseModel):
    text: str


class LLM(Protocol):
    def complete(self, messages: list[dict], schema: type, temperature: float = 0.0): ...


class DataGenError(RuntimeError):
    pass


# ------------------------------------------------------------------ term checks
def _mentions(text: str, term: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE) is not None


def count_terms(text: str, terms: tuple[str, ...]) -> int:
    return sum(_mentions(text, t) for t in terms)


# ------------------------------------------------------------------ prompts
def _job_prompt(fam: Family, tag: JobTag, level: Seniority, n: int, attempt: int) -> list[dict]:
    lines = [
        "You write realistic, varied tech job postings for a job-matching benchmark.",
        f"MODE: {tag}",
        f"SENIORITY: {level}",
        (f"POSTING: #{n} of this kind (attempt {attempt}). Use a different company, product domain "
        "and set of responsibilities from other postings."),
    ]
    if tag == "literal":
        lines += [f"ROLE: {fam.role}", f"TOOLS: {', '.join(fam.tools)}",
                  "Name at least three of the TOOLS explicitly in the description."]
    elif tag == "descriptive":
        lines += [f"ROLE: {fam.role}", f"CAPABILITIES: {', '.join(fam.capabilities)}",
                  f"TOOLS: {', '.join(fam.tools)}",
                  ("Describe the work in terms of the CAPABILITIES. Do NOT mention any of the TOOLS "
                  "by name, nor any specific product or framework names.")]
    elif tag == "seniority_mismatch":
        lines += [f"ROLE: {fam.role}",
                  f"CAPABILITIES: {', '.join(fam.capabilities)}",
                  (f"Write the posting at {level} level (scope, autonomy and years of experience "
                  "must clearly fit that level).")]
    else:  # buzzword_decoy
        lines += [f"ROLE: {fam.decoy_role}", f"BUZZWORDS: {', '.join(fam.decoy_terms)}",
                  (f"The job is NOT an engineering role in '{fam.role}'. It is a {fam.decoy_role} "
                  "position that mentions the BUZZWORDS naturally in passing.")]
    lines.append("Fill the JSON fields: title, company, description (100-180 words), "
                 "required_skills (3-10 items).")
    return [{"role": "user", "content": "\n".join(lines)}]


def _query_prompt(fam: Family, kind: str, level: Seniority, n: int, attempt: int) -> list[dict]:
    lines = [
        "You write job-search queries for a job-matching benchmark.",
        f"MODE: {kind}",
        f"ROLE: {fam.role}",
        f"SENIORITY: {level}",
        f"QUERY: #{n} (attempt {attempt}). Make it different from other queries for this role.",
    ]
    if kind == "explicit":
        lines += [f"TOOLS: {', '.join(fam.tools)}",
                  "Write a short keyword search (4-10 words) that names at least two of the TOOLS."]
    else:
        lines += [f"CAPABILITIES: {', '.join(fam.capabilities)}",
                  f"TOOLS: {', '.join(fam.tools)}",
                  ("Write a 2-3 sentence first-person resume summary of this candidate's experience "
                  "in terms of the CAPABILITIES. Do NOT mention any of the TOOLS or any specific "
                  "framework or product names.")]
    lines.append("Fill the JSON field: text.")
    return [{"role": "user", "content": "\n".join(lines)}]


# ------------------------------------------------------------------ generation
def _levels_for(fam: Family, tag: JobTag, n: int) -> Seniority:
    if tag != "seniority_mismatch":
        return fam.seniority
    # Always different from the family's primary level: junior twice, lead once.
    return ("junior", "junior", "lead")[n % 3]


def _job_slots() -> list[tuple[Family, JobTag, int]]:
    return [
        (fam, tag, n)
        for fam in FAMILIES
        for tag, count in PER_FAMILY.items()
        for n in range(count)
    ]


def _query_slots() -> list[tuple[Family, str, int]]:
    slots = []
    for f_idx, fam in enumerate(FAMILIES):
        n_explicit = 3 if f_idx % 2 == 0 else 2  # 5 families x 3 + 5 x 2 = 25 explicit
        kinds = ["explicit"] * n_explicit + ["implicit"] * (QUERIES_PER_FAMILY - n_explicit)
        slots += [(fam, kind, n) for n, kind in enumerate(kinds)]
    return slots


def generation_progress(llm) -> dict[str, tuple[int, int]]:
    """How many job and query slots already have an accepted answer in the LLM cache.

    Needs an object with `peek(messages, schema)` (see LLMClient.peek). Makes no API calls.
    """
    jobs_done = 0
    for fam, tag, n in _job_slots():
        level = _levels_for(fam, tag, n)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            draft = llm.peek(_job_prompt(fam, tag, level, n + 1, attempt), JobDraft)
            if draft is None:
                break
            if _job_ok(fam, tag, draft):
                jobs_done += 1
                break
    queries_done = 0
    for fam, kind, n in _query_slots():
        for attempt in range(1, MAX_ATTEMPTS + 1):
            draft = llm.peek(_query_prompt(fam, kind, fam.seniority, n + 1, attempt), QueryDraft)
            if draft is None:
                break
            if _query_ok(fam, kind, draft.text):
                queries_done += 1
                break
    return {
        "jobs": (jobs_done, len(_job_slots())),
        "queries": (queries_done, len(_query_slots())),
    }


def generate_jobs(llm: LLM, workers: int = 1) -> list[Job]:
    """Generate the corpus. Output (including ids) is identical for any number of workers."""
    slots = _job_slots()

    def make(slot: tuple[Family, JobTag, int]) -> tuple[Family, JobTag, Seniority, JobDraft]:
        fam, tag, n = slot
        level = _levels_for(fam, tag, n)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            draft = llm.complete(_job_prompt(fam, tag, level, n + 1, attempt), JobDraft)
            if _job_ok(fam, tag, draft):
                return fam, tag, level, draft
        raise DataGenError(f"{fam.key}/{tag}/{n}: no valid posting in {MAX_ATTEMPTS} tries")

    return [
        Job(
            id=f"job-{i:03d}", family=fam.key, title=draft.title, company=draft.company,
            seniority=level, description=draft.description,
            required_skills=draft.required_skills, tag=tag,
        )
        for i, (fam, tag, level, draft) in enumerate(pmap(make, slots, workers), start=1)
    ]


def _job_ok(fam: Family, tag: JobTag, d: JobDraft) -> bool:
    body = f"{d.title}\n{d.description}\n{' '.join(d.required_skills)}"
    if tag == "literal":
        return count_terms(body, fam.tools) >= 3
    if tag == "descriptive":
        return count_terms(body, fam.tools) == 0
    if tag == "buzzword_decoy":
        return count_terms(body, fam.decoy_terms) >= 1
    return True


def generate_queries(llm: LLM, jobs: list[Job], workers: int = 1) -> list[Query]:
    slots = _query_slots()

    def make(slot: tuple[Family, str, int]) -> str:
        fam, kind, n = slot
        for attempt in range(1, MAX_ATTEMPTS + 1):
            draft = llm.complete(_query_prompt(fam, kind, fam.seniority, n + 1, attempt), QueryDraft)
            if _query_ok(fam, kind, draft.text):
                return draft.text
        raise DataGenError(f"{fam.key}/{kind}/{n}: no valid query in {MAX_ATTEMPTS} tries")

    texts = pmap(make, slots, workers)
    return [
        Query(
            id=f"q-{i:03d}", type=kind, family=fam.key, seniority=fam.seniority, text=text,
            intended_job_ids=[
                j.id for j in jobs if j.family == fam.key and j.tag in ("literal", "descriptive")
            ],
        )
        for i, ((fam, kind, _), text) in enumerate(zip(slots, texts, strict=True), start=1)
    ]


def _query_ok(fam: Family, kind: str, text: str) -> bool:
    n = count_terms(text, fam.tools)
    return n >= 2 if kind == "explicit" else n == 0


# ------------------------------------------------------------------ validation
def check_dataset(jobs: list[Job], queries: list[Query]) -> list[str]:
    """Return a list of problems (empty means the dataset meets the Task 4 requirements)."""
    problems: list[str] = []
    fams = {f.key: f for f in FAMILIES}

    job_ids = [j.id for j in jobs]
    if len(job_ids) != len(set(job_ids)):
        problems.append("duplicate job ids")
    q_ids = [q.id for q in queries]
    if len(q_ids) != len(set(q_ids)):
        problems.append("duplicate query ids")
    if len(jobs) != 200:
        problems.append(f"expected 200 jobs, got {len(jobs)}")
    if len(queries) != 50:
        problems.append(f"expected 50 queries, got {len(queries)}")

    for tag in PER_FAMILY:
        n = sum(j.tag == tag for j in jobs)
        if n < 10:
            problems.append(f"only {n} jobs tagged {tag} (need >= 10)")
    for kind in ("explicit", "implicit"):
        n = sum(q.type == kind for q in queries)
        if n != 25:
            problems.append(f"expected 25 {kind} queries, got {n}")

    known = set(job_ids)
    for q in queries:
        missing = [i for i in q.intended_job_ids if i not in known]
        if missing:
            problems.append(f"{q.id}: intended ids not in corpus: {missing}")
        fam = fams.get(q.family)
        if fam is None:
            problems.append(f"{q.id}: unknown family {q.family}")
        elif not _query_ok(fam, q.type, q.text):
            problems.append(f"{q.id}: {q.type} query violates its vocabulary rule")
    for j in jobs:
        fam = fams.get(j.family)
        if fam is None:
            problems.append(f"{j.id}: unknown family {j.family}")
            continue
        body = f"{j.title}\n{j.description}\n{' '.join(j.required_skills)}"
        if j.tag == "descriptive" and count_terms(body, fam.tools):
            problems.append(f"{j.id}: descriptive posting names a tool")
        if j.tag == "literal" and count_terms(body, fam.tools) < 3:
            problems.append(f"{j.id}: literal posting names fewer than 3 tools")
        if j.tag == "seniority_mismatch" and j.seniority == fam.seniority:
            problems.append(f"{j.id}: seniority_mismatch posting has the family's own level")
    return problems
