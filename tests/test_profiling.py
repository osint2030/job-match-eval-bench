import json

import pytest

from jobmatch.pipeline import ScoredJob, SearchResult
from jobmatch.profiling import (
    Price,
    hardware_info,
    load_price,
    percentile,
    profile_all,
    profile_pipeline,
)
from jobmatch.schemas import Query


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TimedPipeline:
    """Advances a fake clock by `wall` seconds per search and reports canned timings and usage."""

    def __init__(self, clock, wall, timings=None, usage=None):
        self.clock, self.wall, self.timings, self.usage = clock, wall, timings or {}, usage or {}
        self.calls = 0

    def search(self, query, k=10):
        self.calls += 1
        self.clock.now += self.wall(self.calls) if callable(self.wall) else self.wall
        return SearchResult([ScoredJob("a", 1.0, "x")], dict(self.timings), dict(self.usage))


QUERIES = [Query(id=f"q-{i}", type="explicit", family="f", seniority="mid", text=f"t{i}",
                 intended_job_ids=["a"]) for i in range(4)]


def test_percentile_matches_linear_interpolation():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([0, 100], 95) == pytest.approx(95.0)
    assert percentile([], 50) is None


def test_local_pipeline_latency_and_free_cost():
    clock = FakeClock()
    p = TimedPipeline(clock, wall=0.020, timings={"bm25": 0.004})
    out = profile_pipeline(p, QUERIES, repeats=3, warmup=1, clock=clock)
    assert out["n_samples"] == 12 and p.calls == 4 + 12  # warm-up pass is untimed
    assert out["total_ms"]["p50"] == pytest.approx(20.0)
    assert out["local_ms"]["p95"] == pytest.approx(20.0) and out["llm_ms"] is None
    assert out["stage_p50_ms"] == {"bm25": pytest.approx(4.0)}
    assert out["cost_per_1k_queries_usd"] == 0.0
    assert (out["repeats"], out["warmup_passes"]) == (3, 1)


def test_p95_reflects_the_slow_tail():
    clock = FakeClock()
    p = TimedPipeline(clock, wall=lambda n: 1.0 if n % 20 == 0 else 0.010)
    out = profile_pipeline(p, QUERIES * 5, repeats=1, warmup=0, clock=clock)  # 20 samples, 1 slow
    assert out["total_ms"]["p50"] == pytest.approx(10.0)
    assert out["total_ms"]["p95"] > 10.0 and out["total_ms"]["mean"] > out["total_ms"]["p50"]


def test_cached_llm_latency_is_replayed_on_top_of_local_time():
    clock = FakeClock()
    usage = {"llm_prompt_tokens": 100, "llm_completion_tokens": 50, "llm_cached": 1}
    p = TimedPipeline(clock, wall=0.030, timings={"expand": 2.0}, usage=usage)
    out = profile_pipeline(p, QUERIES, repeats=1, warmup=0, clock=clock)
    assert out["local_ms"]["p50"] == pytest.approx(30.0)  # cache read cost nothing extra
    assert out["llm_ms"]["p50"] == pytest.approx(2000.0)
    assert out["total_ms"]["p50"] == pytest.approx(2030.0)


def test_live_llm_latency_is_not_double_counted():
    clock = FakeClock()
    usage = {"llm_prompt_tokens": 100, "llm_completion_tokens": 50, "llm_cached": 0}
    p = TimedPipeline(clock, wall=2.030, timings={"expand": 2.0}, usage=usage)  # wall includes it
    out = profile_pipeline(p, QUERIES, repeats=1, warmup=0, clock=clock)
    assert out["local_ms"]["p50"] == pytest.approx(30.0)
    assert out["total_ms"]["p50"] == pytest.approx(2030.0)


def test_cost_per_1k_queries_from_tokens_and_price():
    clock = FakeClock()
    usage = {"llm_prompt_tokens": 200, "llm_completion_tokens": 100, "llm_cached": 1}
    p = TimedPipeline(clock, wall=0.01, timings={"expand": 1.0}, usage=usage)
    out = profile_pipeline(p, QUERIES, repeats=1, warmup=0, clock=clock,
                           price=Price(input_per_mtok=0.10, output_per_mtok=0.40))
    # per query: 200*0.10/1e6 + 100*0.40/1e6 = 0.00006 USD; x1000 queries = 0.06
    assert out["tokens_per_query"] == {"prompt": 200.0, "completion": 100.0}
    assert out["cost_per_1k_queries_usd"] == pytest.approx(0.06)


def test_without_a_price_cost_is_unknown_not_zero():
    clock = FakeClock()
    usage = {"llm_prompt_tokens": 200, "llm_completion_tokens": 100, "llm_cached": 1}
    p = TimedPipeline(clock, wall=0.01, timings={"expand": 1.0}, usage=usage)
    out = profile_pipeline(p, QUERIES, repeats=1, warmup=0, clock=clock)
    assert out["cost_per_1k_queries_usd"] is None and "no price" in out["cost_note"]
    assert out["tokens_per_query"]["prompt"] == 200.0


def test_load_price(tmp_path):
    f = tmp_path / "prices.json"
    f.write_text(json.dumps({"m1": {"input_per_mtok": 0.1, "output_per_mtok": 0.4}}))
    assert load_price(f, "m1") == Price(0.1, 0.4)
    assert load_price(f, "other") is None
    assert load_price(tmp_path / "missing.json", "m1") is None and load_price(None, "m1") is None


def test_profile_all_and_hardware_info():
    clock = FakeClock()
    out = profile_all({"a": TimedPipeline(clock, 0.01), "b": TimedPipeline(clock, 0.02)},
                      QUERIES, repeats=1, warmup=0, clock=clock)
    assert set(out) == {"a", "b"} and out["b"]["total_ms"]["p50"] == pytest.approx(20.0)
    hw = hardware_info()
    assert hw["cpu_count"] and hw["python"]
