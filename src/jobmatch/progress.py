"""Tiny progress file that long-running scripts write and the dashboard reads.

A script calls ``tracker.stage("judging", total=n)`` and ``tracker.tick()`` per finished item.
The file (logs/progress.json by default) holds the current stage, done/total and recent
(timestamp, done) samples so the dashboard can compute a rate and an ETA.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

DEFAULT_PATH = Path("logs/progress.json")
MAX_SAMPLES = 120


class ProgressTracker:
    def __init__(self, job: str, path: Path | str = DEFAULT_PATH, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self._lock = threading.Lock()
        self.state: dict = {"job": job, "started": clock(), "stage": None, "done": 0,
                            "total": None, "samples": [], "stages_done": [], "finished": False}
        self._write()

    def stage(self, name: str, total: int | None = None, done: int = 0) -> None:
        with self._lock:
            if self.state["stage"] is not None:
                self.state["stages_done"].append(self.state["stage"])
            now = self.clock()
            self.state.update(stage=name, total=total, done=done, stage_started=now,
                              samples=[[now, done]])
            self._write()

    def tick(self, n: int = 1) -> None:
        with self._lock:
            self.state["done"] += n
            samples = self.state["samples"]
            samples.append([self.clock(), self.state["done"]])
            del samples[:-MAX_SAMPLES]
            self._write()

    def finish(self) -> None:
        with self._lock:
            if self.state["stage"] is not None:
                self.state["stages_done"].append(self.state["stage"])
            self.state.update(stage=None, finished=True, finished_at=self.clock())
            self._write()

    def _write(self) -> None:
        self.state["updated"] = self.clock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        os.replace(tmp, self.path)  # atomic: readers never see a half-written file


def estimate(state: dict, now: float, window_s: float = 180, min_span_s: float = 45) -> dict:
    """Rate (items/min over the last window) and ETA seconds for the current stage.

    Items answered from the cache finish instantly and would inflate the rate, so a rate is only
    reported once the window spans at least min_span_s, and bursts fade out as the window slides.
    """
    done, total = state.get("done", 0), state.get("total")
    recent = [s for s in state.get("samples", []) if now - s[0] <= window_s]
    rate = None
    if len(recent) >= 2 and recent[-1][0] - recent[0][0] >= min_span_s and recent[-1][1] > recent[0][1]:
        rate = (recent[-1][1] - recent[0][1]) / (recent[-1][0] - recent[0][0]) * 60
    eta = (total - done) / rate * 60 if rate and total is not None and total >= done else None
    return {"rate_per_min": rate, "eta_s": eta}
