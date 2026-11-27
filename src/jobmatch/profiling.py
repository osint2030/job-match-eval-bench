"""Latency and cost profiling of search pipelines.

Per query we separate *local compute* (BM25, embedding, vector search, re-ranking) from *LLM
latency* (query expansion), because they have different causes and different fixes. A cached LLM
response replays the latency measured when it was first fetched, so a rerun reports realistic
numbers instead of a near-zero cache read.

    llm_s   = the expansion call's original latency (`timings["expand"]`)
    local_s = wall time of search(), minus the LLM time if that call was live (it is then inside
              the wall time) and unchanged if it was replayed from cache (it is not)
    total_s = local_s + llm_s
"""

from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jobmatch.pipeline import Pipeline
from jobmatch.schemas import Query


@dataclass(frozen=True)
class Price:
    """USD per one million tokens."""

    input_per_mtok: float
    output_per_mtok: float


def load_price(path: Path | str | None, model: str) -> Price | None:
    """Price for `model` from a JSON file {model: {"input_per_mtok": x, "output_per_mtok": y}}."""
    if not path or not Path(path).exists():
        return None
    entry = json.loads(Path(path).read_text()).get(model)
    return Price(float(entry["input_per_mtok"]), float(entry["output_per_mtok"])) if entry else None


def percentile(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if len(values) else None


def _summary(seconds: Sequence[float]) -> dict[str, float | None]:
    ms = [s * 1000 for s in seconds]
    return {"p50": percentile(ms, 50), "p95": percentile(ms, 95),
            "mean": float(np.mean(ms)) if ms else None}


def hardware_info() -> dict:
    mem_gb = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_gb = round(int(line.split()[1]) / 1024 / 1024, 1)
                break
    except OSError:
        pass
    return {
        "platform": platform.platform(), "machine": platform.machine(),
        "cpu_count": os.cpu_count(), "memory_gb": mem_gb, "python": platform.python_version(),
    }


def profile_pipeline(
    pipeline: Pipeline,
    queries: list[Query],
    *,
    repeats: int = 3,
    warmup: int = 1,
    k: int = 10,
    price: Price | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """Time `pipeline.search` over every query `repeats` times, after `warmup` untimed passes."""
    for _ in range(warmup):
        for q in queries:
            pipeline.search(q.text, k)

    totals, locals_, llms = [], [], []
    stage_samples: dict[str, list[float]] = {}
    prompt_tokens, completion_tokens, with_llm = [], [], 0
    for _ in range(repeats):
        for q in queries:
            start = clock()
            result = pipeline.search(q.text, k)
            wall = clock() - start

            llm_s = result.timings.get("expand", 0.0)
            live = result.usage.get("llm_cached", 1) == 0
            local_s = max(0.0, wall - (llm_s if live else 0.0))
            totals.append(local_s + llm_s)
            locals_.append(local_s)
            llms.append(llm_s)
            for stage, secs in result.timings.items():
                stage_samples.setdefault(stage, []).append(secs)
            if "llm_prompt_tokens" in result.usage:
                with_llm += 1
                prompt_tokens.append(result.usage["llm_prompt_tokens"])
                completion_tokens.append(result.usage.get("llm_completion_tokens", 0))

    uses_llm = with_llm > 0
    mean_in = float(np.mean(prompt_tokens)) if uses_llm else 0.0
    mean_out = float(np.mean(completion_tokens)) if uses_llm else 0.0
    cost = None
    if not uses_llm:
        cost = 0.0
    elif price is not None:
        cost = (mean_in * price.input_per_mtok + mean_out * price.output_per_mtok) / 1e6 * 1000
    return {
        "n_samples": len(totals), "repeats": repeats, "warmup_passes": warmup,
        "total_ms": _summary(totals),
        "local_ms": _summary(locals_),
        "llm_ms": _summary(llms) if uses_llm else None,
        "stage_p50_ms": {s: percentile([v * 1000 for v in vals], 50) for s, vals in stage_samples.items()},
        "tokens_per_query": {"prompt": mean_in, "completion": mean_out},
        "cost_per_1k_queries_usd": cost,
        "cost_note": ("LLM tokens only; local models cost nothing here" if cost is not None
                      else "no price configured for this model; see tokens_per_query"),
    }


def profile_all(
    pipelines: dict[str, Pipeline], queries: list[Query], **kwargs
) -> dict[str, dict]:
    return {name: profile_pipeline(p, queries, **kwargs) for name, p in pipelines.items()}
