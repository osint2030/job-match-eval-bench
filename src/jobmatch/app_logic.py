"""Pure helpers behind the Streamlit app (kept out of app.py so they can be unit-tested)."""

from __future__ import annotations

from jobmatch.pipeline import SearchResult
from jobmatch.schemas import Job, Query


def compare(a: SearchResult, b: SearchResult) -> dict[str, set[str]]:
    """Which job ids appear only in A, only in B, or in both result lists."""
    ids_a, ids_b = set(a.job_ids), set(b.job_ids)
    return {"only_a": ids_a - ids_b, "only_b": ids_b - ids_a, "shared": ids_a & ids_b}


def result_rows(result: SearchResult, jobs_by_id: dict[str, Job], exclusive: set[str]) -> list[dict]:
    """One display row per result, in rank order. `exclusive` marks jobs the other list lacks."""
    rows = []
    for rank, hit in enumerate(result.results, start=1):
        job = jobs_by_id[hit.job_id]
        rows.append({
            "rank": rank, "job_id": job.id, "title": job.title, "company": job.company,
            "seniority": job.seniority, "score": hit.score, "stage": hit.stage,
            "only_here": hit.job_id in exclusive, "text": job.text,
            "family": job.family, "tag": job.tag,
        })
    return rows


def timing_summary(result: SearchResult) -> dict[str, float]:
    """Milliseconds per stage, with the LLM expansion listed apart from local compute."""
    ms = {stage: secs * 1000 for stage, secs in result.timings.items()}
    local = sum(v for s, v in ms.items() if s != "expand")
    out = {"local_ms": local}
    if "expand" in ms:
        out["llm_expand_ms"] = ms["expand"]
    return out


def example_choices(queries: list[Query]) -> list[tuple[str, str]]:
    """(label, text) pairs for the example picker, explicit queries first."""
    ordered = sorted(queries, key=lambda q: (q.type != "explicit", q.id))
    return [(f"[{q.type}] {q.text[:70]}{'…' if len(q.text) > 70 else ''}", q.text) for q in ordered]


def usage_summary(result: SearchResult) -> str | None:
    u = result.usage
    if "expansion_failed" in u:
        return None
    if "llm_prompt_tokens" not in u:
        return None
    return f"{int(u['llm_prompt_tokens'])} prompt + {int(u.get('llm_completion_tokens', 0))} completion tokens"
