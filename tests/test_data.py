import re

import pytest

from jobmatch.datagen import (
    FAMILIES,
    DataGenError,
    JobDraft,
    QueryDraft,
    check_dataset,
    generate_jobs,
    generate_queries,
)
from jobmatch.schemas import load_jobs, load_queries, save_jobs, save_queries


def _line(prompt: str, key: str) -> str:
    m = re.search(rf"^{key}: (.*)$", prompt, re.MULTILINE)
    return m.group(1) if m else ""


class FakeLLM:
    """Deterministic stand-in that follows the prompt's MODE/TOOLS/BUZZWORDS lines."""

    def __init__(self, misbehave_first: bool = False):
        self.calls = 0
        self.misbehave_first = misbehave_first

    def complete(self, messages, schema, temperature=0.0):
        self.calls += 1
        p = messages[0]["content"]
        mode, tools = _line(p, "MODE"), _line(p, "TOOLS")
        role, level = _line(p, "ROLE"), _line(p, "SENIORITY")
        n = _line(p, "POSTING") or _line(p, "QUERY")
        if schema is QueryDraft:
            if mode == "explicit":
                return QueryDraft(text=f"{tools.split(', ')[0]} {tools.split(', ')[1]} developer {n}")
            text = f"I build and run systems for {role} work, {n}"
            if self.misbehave_first and "attempt 1" in p:
                text += f" using {tools.split(', ')[0]}"
            return QueryDraft(text=text)
        assert schema is JobDraft
        if mode == "literal":
            body = f"{role} using {', '.join(tools.split(', ')[:3])}. {n}"
        elif mode == "buzzword_decoy":
            body = f"{role} role mentioning {_line(p, 'BUZZWORDS').split(', ')[0]}. {n}"
        else:
            body = f"{role} work at {level} level. {n}"
        return JobDraft(title=role, company="Acme", description=body,
                        required_skills=["a", "b", "c"])


@pytest.fixture(scope="module")
def dataset():
    llm = FakeLLM()
    jobs = generate_jobs(llm)
    return jobs, generate_queries(llm, jobs)


def test_dataset_sizes_and_split(dataset):
    jobs, queries = dataset
    assert len(jobs) == 200 and len(queries) == 50
    assert sum(q.type == "explicit" for q in queries) == 25
    assert sum(q.type == "implicit" for q in queries) == 25
    assert len({j.id for j in jobs}) == 200 and len({q.id for q in queries}) == 50


def test_trap_categories_each_have_at_least_ten_jobs(dataset):
    jobs, _ = dataset
    for tag in ("literal", "descriptive", "seniority_mismatch", "buzzword_decoy"):
        assert sum(j.tag == tag for j in jobs) >= 10


def test_every_query_has_existing_intended_targets(dataset):
    jobs, queries = dataset
    ids = {j.id for j in jobs}
    for q in queries:
        assert q.intended_job_ids and set(q.intended_job_ids) <= ids
        for jid in q.intended_job_ids:
            job = next(j for j in jobs if j.id == jid)
            assert job.family == q.family and job.tag in ("literal", "descriptive")


def test_generated_dataset_passes_check(dataset):
    assert check_dataset(*dataset) == []


def test_generation_is_deterministic():
    a, b = FakeLLM(), FakeLLM()
    assert generate_jobs(a) == generate_jobs(b)


def test_job_text_hides_family_and_tag(dataset):
    jobs, _ = dataset
    j = next(j for j in jobs if j.tag == "buzzword_decoy")
    assert j.family not in j.text and "buzzword_decoy" not in j.text


def test_violating_output_is_retried(dataset):
    jobs, _ = dataset
    llm = FakeLLM(misbehave_first=True)
    queries = generate_queries(llm, jobs)
    assert check_dataset(jobs, queries) == []
    assert llm.calls > 50  # implicit queries needed a second attempt


def test_gives_up_after_max_attempts():
    class Stubborn(FakeLLM):
        def complete(self, messages, schema, temperature=0.0):
            if schema is JobDraft and "MODE: descriptive" in messages[0]["content"]:
                return JobDraft(title="t", company="c", description="Uses Kubernetes",
                                required_skills=["a", "b", "c"])
            return super().complete(messages, schema, temperature)

    with pytest.raises(DataGenError):
        generate_jobs(Stubborn())


def test_check_dataset_flags_problems(dataset):
    jobs, queries = dataset
    assert check_dataset(jobs[:-1], queries)  # wrong count
    bad_q = queries[0].model_copy(update={"intended_job_ids": ["job-999"]})
    assert any("not in corpus" in p for p in check_dataset(jobs, [bad_q, *queries[1:]]))
    fam = next(f for f in FAMILIES if f.key == jobs[7].family)  # a descriptive posting
    leaky = jobs[7].model_copy(update={"description": f"We use {fam.tools[0]}"})
    assert any("names a tool" in p for p in check_dataset([*jobs[:7], leaky, *jobs[8:]], queries))


def test_json_round_trip(dataset, tmp_path):
    jobs, queries = dataset
    save_jobs(jobs, tmp_path / "j.json")
    save_queries(queries, tmp_path / "q.json")
    assert load_jobs(tmp_path / "j.json") == jobs
    assert load_queries(tmp_path / "q.json") == queries
