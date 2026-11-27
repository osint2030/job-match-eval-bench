import json

import pytest
from pydantic import ValidationError

from jobmatch.config import Settings
from jobmatch.judge import (
    JUDGE_PROMPTS,
    RelevanceJudgment,
    build_messages,
    judge,
    to_label,
)
from jobmatch.llm import LLMClient
from jobmatch.toy import TOY_JOBS

JOB = TOY_JOBS[2]  # buzzword decoy: family and tag must never reach the judge


class FakeLLM:
    def __init__(self, score: int = 2):
        self.score = score
        self.seen: list[list[dict]] = []

    def complete(self, messages, schema, temperature=0.0):
        self.seen.append(messages)
        assert schema is RelevanceJudgment and temperature == 0.0
        return RelevanceJudgment(reasoning="r", literal_match_trap=False, score=self.score)


def test_returns_validated_judgment_for_both_versions():
    for version in ("v1", "v2"):
        out = judge(FakeLLM(3), "backend engineer", JOB, version)
        assert isinstance(out, RelevanceJudgment) and 0 <= out.score <= 3


def test_default_version_is_v2():
    llm = FakeLLM()
    judge(llm, "q", JOB)
    assert llm.seen[0][0]["content"] == JUDGE_PROMPTS["v2"]


def test_versions_use_different_system_prompts_but_same_user_message():
    v1 = build_messages("q", JOB, "v1")
    v2 = build_messages("q", JOB, "v2")
    assert v1[0]["content"] != v2[0]["content"]
    assert v1[1] == v2[1]


def test_unknown_version_raises():
    with pytest.raises(ValueError, match="unknown judge version"):
        judge(FakeLLM(), "q", JOB, "v9")


def test_judge_sees_query_and_job_text_but_not_metadata():
    user = build_messages("my resume text", JOB, "v2")[1]["content"]
    assert "my resume text" in user and JOB.title in user and JOB.description in user
    assert JOB.family not in user and JOB.tag not in user


def test_score_is_bounded():
    for bad in (-1, 4):
        with pytest.raises(ValidationError):
            RelevanceJudgment(reasoning="r", literal_match_trap=False, score=bad)


def test_v2_prompt_encodes_both_calibration_directions():
    p = JUDGE_PROMPTS["v2"]
    assert "Do NOT penalize" in p and "buzzwords" in p
    assert "semantic" in p.lower()
    assert "semantic" not in JUDGE_PROMPTS["v1"].lower()  # v1 stays naive


def test_to_label_records_judge_version():
    j = RelevanceJudgment(reasoning="because", literal_match_trap=True, score=3)
    label = to_label("q-001", "job-001", j, "v1")
    assert (label.query_id, label.job_id, label.score, label.judge) == ("q-001", "job-001", 3, "v1")
    assert label.reasoning == "because"


def test_version_is_part_of_the_cache_key(tmp_path):
    calls = []

    def transport(payload):
        calls.append(payload)
        body = {"reasoning": "r", "literal_match_trap": False, "score": 1}
        return {"choices": [{"message": {"content": json.dumps(body)}}], "usage": {}}

    client = LLMClient(
        Settings(base_url="x", api_key="k", model="m", cache_dir=tmp_path), transport=transport
    )
    judge(client, "q", JOB, "v1")
    judge(client, "q", JOB, "v2")
    assert len(calls) == 2  # same pair, different version: no cache collision
    judge(client, "q", JOB, "v1")
    judge(client, "q", JOB, "v2")
    assert len(calls) == 2  # repeats are served from cache


def test_judge_retries_malformed_output_at_higher_temperature():
    from jobmatch.judge import RelevanceJudgment, judge
    from jobmatch.llm import LLMError
    from jobmatch.schemas import Job

    ok = RelevanceJudgment(reasoning="r", literal_match_trap=False, score=2)
    temps = []

    class Flaky:
        def complete(self, messages, schema, temperature=0.0):
            temps.append(temperature)
            if temperature == 0.0:
                raise LLMError("model output failed validation twice: x")
            return ok

    job = Job(id="j", family="f", title="t", company="c", seniority="senior",
              description="d", required_skills=["x"], tag="literal")
    assert judge(Flaky(), "q", job).score == 2
    assert temps == [0.0, 0.4]
