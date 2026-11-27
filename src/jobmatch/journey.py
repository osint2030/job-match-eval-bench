"""Plain-language project journey: which step we are on, how far it is, ETA and what comes next.

Step status comes from files on disk (results/, data/) plus the progress file that long scripts
write (see progress.py). Rough durations of the steps not started yet are fixed guesses and are
labelled as estimates in the UI.
"""

from __future__ import annotations

import json
from pathlib import Path

from jobmatch.progress import estimate

# (id, needs_judge_or_llm, rough_minutes, who). Order is the order the work happens in.
STEPS = [
    ("golden", False, 0, "you"),
    ("benchmark", True, 0, "auto"),
    ("calibration", True, 6, "auto"),
    ("full", True, 20, "auto"),
    ("frontier", False, 35, "auto"),
    ("hypotheses", False, 1, "auto"),
    ("readme", False, 1, "auto"),
    ("spotcheck", False, 0, "you"),
    ("publish", False, 0, "you"),
]
STALE_S = 180


def _exists(root: Path, rel: str) -> bool:
    return (root / rel).exists()


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _done(root: Path, step_id: str) -> bool:
    bench = _load(root / "results/benchmark.json") or {}
    if step_id == "golden":
        return _exists(root, "data/golden_human_labels.json")
    if step_id == "benchmark":
        return bool(bench)
    if step_id == "calibration":
        return _exists(root, "results/judge_calibration.json")
    if step_id == "full":
        return "full" in bench.get("pipelines", {})
    if step_id == "frontier":
        return _exists(root, "results/frontier.json")
    if step_id == "hypotheses":
        return _exists(root, "results/hypotheses_outcomes.json")
    if step_id == "readme":
        out, readme = root / "results/hypotheses_outcomes.json", root / "README.md"
        return out.exists() and readme.exists() and readme.stat().st_mtime > out.stat().st_mtime
    return False  # spotcheck and publish are manual: never auto-complete


def build_journey(root: Path, processes: list[dict], now: float) -> dict:
    progress = _load(root / "logs/progress.json")
    alive = any("run_benchmark" in p["cmd"] or "run_frontier" in p["cmd"] for p in processes)
    steps, running_id = [], None
    for sid, _, minutes, who in STEPS:
        done = _done(root, sid)
        steps.append({"id": sid, "who": who, "minutes": minutes, "status": "done" if done else "todo"})

    # The benchmark script serves two steps: the four local pipelines, then the same run with "full".
    served = ("frontier",) if (progress or {}).get("job") == "frontier" else ("benchmark", "full")
    target = next((s for s in steps if s["id"] in served and s["status"] != "done"), None)
    if progress and not progress.get("finished") and target:
        fresh = now - progress.get("updated", 0) < STALE_S
        if alive or fresh:
            target["status"] = "running"
            running_id = target["id"]
            est = estimate(progress, now)
            target["progress"] = {
                "stage": progress.get("stage"), "done": progress.get("done"),
                "total": progress.get("total"), "elapsed_s": now - progress.get("started", now),
                "stage_elapsed_s": now - progress.get("stage_started", now), **est,
                "stages_done": progress.get("stages_done", []),
            }
        else:
            target["status"] = "stalled"

    pending = [s for s in steps if s["status"] in ("todo", "stalled", "running")]
    current = next((s for s in pending if s["status"] == "running"), pending[0] if pending else None)
    after = [s for s in pending if s is not current]
    nxt = next((s for s in after if s["status"] != "done"), None)

    # Remaining automatic time: the running step's ETA (unknown until a rate exists) plus fixed
    # guesses for steps not started yet.
    remaining: float | None = 0
    if current and current["who"] == "auto":
        if current["status"] == "running":
            eta = current.get("progress", {}).get("eta_s")
            remaining = eta
        else:
            remaining = current["minutes"] * 60
    later = sum(s["minutes"] for s in after if s["who"] == "auto") * 60
    return {
        "steps": steps, "current": current["id"] if current else None,
        "next": nxt["id"] if nxt else None, "running": running_id,
        "remaining_auto_s": None if remaining is None else remaining + later,
        "later_auto_s": later, "benchmark_alive": alive,
    }
