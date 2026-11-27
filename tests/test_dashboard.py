import json
import os
import time
from pathlib import Path

from jobmatch.config import Settings
from jobmatch.dashboard import CacheStats, Dashboard, parse_plan, read_logs
from jobmatch.datagen import (
    FAMILIES,
    JobDraft,
    QueryDraft,
    _job_prompt,
    _levels_for,
    _query_prompt,
    generation_progress,
)

PLAN = """\
# Plan

## Overview
- [ ] Task 99: must be ignored (outside the Task List section)

## Task List

### Phase 1: Foundation
- [x] Task 1: Scaffold
- [ ] Task 2: Metrics (with parentheses)

### Checkpoint: Foundation
- [x] Tests pass
- [ ] Live ping

### Phase 2: Core
- [ ] Task 3: Retrieval

## Risks and Mitigations
- [ ] Task 98: also ignored
"""


def test_parse_plan_reads_phases_tasks_and_checkpoints():
    phases = parse_plan(PLAN)
    assert [p["name"] for p in phases] == ["Phase 1: Foundation", "Phase 2: Core"]
    assert phases[0]["tasks"] == [
        {"n": 1, "title": "Scaffold", "done": True},
        {"n": 2, "title": "Metrics (with parentheses)", "done": False},
    ]
    assert phases[0]["checkpoint"]["items"] == [
        {"text": "Tests pass", "done": True}, {"text": "Live ping", "done": False},
    ]
    assert phases[1]["checkpoint"] is None
    assert sum(len(p["tasks"]) for p in phases) == 3  # tasks outside the section are ignored


def test_parse_plan_of_the_real_plan_file():
    text = (Path(__file__).parent.parent / "tasks/plan.md").read_text()
    tasks = [t for p in parse_plan(text) for t in p["tasks"]]
    assert [t["n"] for t in tasks] == list(range(1, 21))


def _write_cache(root: Path, name: str, latency: float, mtime: float, pt=10, ct=5) -> None:
    d = root / name[:2]
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{name}.json"
    f.write_text(json.dumps({"latency_s": latency, "prompt_tokens": pt, "completion_tokens": ct,
                             "content": "{}"}))
    os.utime(f, (mtime, mtime))


def test_cache_stats_counts_rates_and_tokens(tmp_path):
    now = time.time()
    _write_cache(tmp_path, "aa1", 2.0, now - 10)
    _write_cache(tmp_path, "bb2", 4.0, now - 70)
    _write_cache(tmp_path, "cc3", 6.0, now - 3600)  # older than the 30-minute window
    stats = CacheStats(tmp_path).collect(now)
    assert stats["total_calls"] == 3
    assert stats["calls_last_5min"] == 2
    assert stats["per_min"][-1] == 1 and stats["per_min"][-2] == 1 and sum(stats["per_min"]) == 2
    assert stats["avg_latency_s"] == 4.0
    assert (stats["tokens_in"], stats["tokens_out"]) == (30, 15)
    assert 9 <= stats["last_call_age_s"] <= 11


def test_cache_stats_picks_up_new_files_only_once(tmp_path):
    s = CacheStats(tmp_path)
    assert s.collect(time.time())["total_calls"] == 0
    _write_cache(tmp_path, "dd4", 1.0, time.time())
    assert s.collect(time.time())["total_calls"] == 1
    assert s.collect(time.time())["total_calls"] == 1


def test_read_logs_states(tmp_path):
    now = time.time()
    (tmp_path / "gen.log").write_text("working\nexit=0\n")
    (tmp_path / "bad.log").write_text("boom\nexit=1\n")
    old = tmp_path / "quiet.log"
    old.write_text("still going\n")
    os.utime(old, (now - 900, now - 900))
    fresh = tmp_path / "other.log"
    fresh.write_text("downloading\n")

    states = {l["name"]: l for l in read_logs([tmp_path], [], now)}
    assert states["gen.log"]["state"] == "done" and states["gen.log"]["exit"] == 0
    assert states["bad.log"]["state"] == "failed" and states["bad.log"]["exit"] == 1
    assert states["quiet.log"]["state"] == "stalled"
    assert states["other.log"]["state"] == "running"  # recently written


def test_log_with_no_recent_output_is_running_if_its_process_is_alive(tmp_path):
    now = time.time()
    f = tmp_path / "install5.log"
    f.write_text("Downloading torch (209 MB)\n")
    os.utime(f, (now - 900, now - 900))
    procs = [{"pid": 1, "elapsed_s": 5, "cmd": "python -m pip install torch"}]
    assert read_logs([tmp_path], procs, now)[0]["state"] == "running"
    assert read_logs([tmp_path], [], now)[0]["state"] == "stalled"


def test_read_logs_ignores_missing_directories(tmp_path):
    assert read_logs([tmp_path / "nope"], [], time.time()) == []


class PeekCache:
    """Pretends the first n job prompts and first m query prompts are cached and valid."""

    def __init__(self, jobs: int, queries: int):
        self.jobs, self.queries = jobs, queries

    def peek(self, messages, schema, temperature=0.0):
        prompt = messages[0]["content"]
        if schema is JobDraft:
            return None if self._index(prompt, "job") >= self.jobs else _valid_job(prompt)
        return None if self._index(prompt, "query") >= self.queries else _valid_query(prompt)

    @staticmethod
    def _index(prompt: str, kind: str) -> int:
        from jobmatch.datagen import _job_slots, _query_slots

        for i, (fam, a, n) in enumerate(_job_slots() if kind == "job" else _query_slots()):
            if kind == "job":
                p = _job_prompt(fam, a, _levels_for(fam, a, n), n + 1, 1)[0]["content"]
            else:
                p = _query_prompt(fam, a, fam.seniority, n + 1, 1)[0]["content"]
            if p == prompt:
                return i
        return 10**9  # attempt 2/3 prompts: treated as not cached


def _valid_job(prompt: str) -> JobDraft:
    fam = next(f for f in FAMILIES if f"ROLE: {f.role}" in prompt or f.decoy_role in prompt)
    if "MODE: literal" in prompt:
        body = " ".join(fam.tools[:3])
    elif "MODE: buzzword_decoy" in prompt:
        body = fam.decoy_terms[0]
    else:
        body = "plain words"
    return JobDraft(title="t", company="c", description=body, required_skills=["a", "b", "c"])


def _valid_query(prompt: str) -> QueryDraft:
    fam = next(f for f in FAMILIES if f"ROLE: {f.role}" in prompt)
    text = " ".join(fam.tools[:2]) if "MODE: explicit" in prompt else "no tool names here"
    return QueryDraft(text=text)


def test_generation_progress_counts_accepted_slots():
    assert generation_progress(PeekCache(0, 0)) == {"jobs": (0, 200), "queries": (0, 50)}
    assert generation_progress(PeekCache(37, 12)) == {"jobs": (37, 200), "queries": (12, 50)}
    assert generation_progress(PeekCache(200, 50)) == {"jobs": (200, 200), "queries": (50, 50)}


def test_dashboard_status_end_to_end(tmp_path):
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks/plan.md").write_text(PLAN)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/jobs_sample.json").write_text(json.dumps([{}, {}, {}]))
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/gen.log").write_text("hello\nexit=0\n")
    _write_cache(tmp_path / "cache/llm", "ee5", 3.0, time.time())

    dash = Dashboard(tmp_path, [], Settings(cache_dir=Path("cache/llm")))
    s = dash.status()
    assert s["tasks"]["done"] == 1 and s["tasks"]["total"] == 3
    assert s["data"]["jobs"] == 3 and s["data"]["queries"] is None
    assert s["logs"][0]["state"] == "done"
    assert s["llm"]["total_calls"] == 1
    assert s["generation"]["jobs"] == [0, 200]
    assert s["tests"] == {"state": "idle"}
    json.dumps(s)  # must be serialisable for /api/status


def test_logs_that_stopped_on_a_quota_error_are_flagged(tmp_path):
    now = time.time()
    (tmp_path / "bench.log").write_text(
        "labels so far\njobmatch.llm.QuotaExceededError: daily request quota exhausted\nexit=2\n"
    )
    (tmp_path / "other.log").write_text("all fine\nexit=1\n")
    flags = {l["name"]: l["quota"] for l in read_logs([tmp_path], [], now)}
    assert flags == {"bench.log": True, "other.log": False}


def test_cache_stats_counts_the_last_24_hours(tmp_path):
    now = time.time()
    _write_cache(tmp_path, "aa1", 1.0, now - 100)
    _write_cache(tmp_path, "bb2", 1.0, now - 86400 + 60)
    _write_cache(tmp_path, "cc3", 1.0, now - 90000)
    assert CacheStats(tmp_path).collect(now)["calls_last_24h"] == 2


def test_journey_reports_running_benchmark_with_eta(tmp_path):
    from jobmatch.journey import build_journey
    from jobmatch.progress import ProgressTracker

    (tmp_path / "data").mkdir()
    (tmp_path / "data/golden_human_labels.json").write_text("[]")
    clock = iter(range(1000, 2000, 10))
    t = ProgressTracker("benchmark", tmp_path / "logs/progress.json", clock=lambda: next(clock))
    t.stage("judging", total=100)
    for _ in range(10):
        t.tick()
    now = json.loads((tmp_path / "logs/progress.json").read_text())["updated"] + 1
    j = build_journey(tmp_path, [{"pid": 1, "elapsed_s": 5, "cmd": "python scripts/run_benchmark.py"}], now)
    assert j["current"] == "benchmark" and j["next"] == "calibration"
    p = next(s for s in j["steps"] if s["id"] == "benchmark")["progress"]
    assert p["done"] == 10 and p["total"] == 100 and p["eta_s"] > 0
    assert next(s for s in j["steps"] if s["id"] == "golden")["status"] == "done"


def test_journey_marks_dead_benchmark_as_stalled(tmp_path):
    from jobmatch.journey import build_journey
    from jobmatch.progress import ProgressTracker

    t = ProgressTracker("benchmark", tmp_path / "logs/progress.json", clock=lambda: 100.0)
    t.stage("judging", total=5)
    j = build_journey(tmp_path, [], 100.0 + 1000)
    assert next(s for s in j["steps"] if s["id"] == "benchmark")["status"] == "stalled"


def test_journey_shows_progress_of_the_full_run_after_the_local_benchmark(tmp_path):
    from jobmatch.journey import build_journey
    from jobmatch.progress import ProgressTracker

    (tmp_path / "results").mkdir()
    (tmp_path / "results/benchmark.json").write_text(json.dumps({"pipelines": {"bm25": {}}}))
    t = ProgressTracker("benchmark", tmp_path / "logs/progress.json", clock=lambda: 100.0)
    t.stage("retrieval", total=250)
    j = build_journey(tmp_path, [{"pid": 1, "elapsed_s": 5, "cmd": "python scripts/run_benchmark.py"}], 101.0)
    assert j["current"] == "full" and j["running"] == "full"
    assert next(s for s in j["steps"] if s["id"] == "full")["progress"]["total"] == 250
