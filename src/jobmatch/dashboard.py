"""Local live dashboard: task progress, background jobs, downloads, LLM calls, data and tests.

    python scripts/dashboard.py                      # then open http://127.0.0.1:8765
    python scripts/dashboard.py --log-dir /some/dir  # also watch *.log files in that directory

The server binds to 127.0.0.1 only. It reads project files and the process list; the one action
it can trigger is running the test suite and linter (the "Run tests" button).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from jobmatch.config import Settings, load_settings

PROCESS_PATTERN = re.compile(
    r"generate_data|run_benchmark|curl .*nomic|label_ui|run_frontier|calibrate_judge|llm_ping|pip(?:3)? install|pytest|streamlit"
)
# Which process proves a log without an "exit=" line is still being written.
LOG_PROCESS_HINTS = {"install": "pip", "gen": "generate_data", "bench": "run_benchmark"}
HTML = Path(__file__).with_name("dashboard.html")
JOURNEY_HTML = Path(__file__).with_name("journey.html")


# ------------------------------------------------------------------ tasks
def parse_plan(text: str) -> list[dict]:
    """Phases with their tasks and checkpoint items, from the 'Task List' section of plan.md."""
    phases: list[dict] = []
    in_list = False
    mode = None
    for line in text.splitlines():
        if line.startswith("## "):
            in_list = line.strip() == "## Task List"
            continue
        if not in_list:
            continue
        if line.startswith("### Phase"):
            phases.append({"name": line[4:].strip(), "tasks": [], "checkpoint": None})
            mode = "tasks"
        elif line.startswith("### Checkpoint") and phases:
            phases[-1]["checkpoint"] = {"name": line[4:].strip(), "items": []}
            mode = "checkpoint"
        elif m := re.match(r"- \[( |x)\] (.*)", line):
            done, body = m.group(1) == "x", m.group(2)
            if not phases:
                continue
            if mode == "tasks" and (t := re.match(r"Task (\d+): (.*)", body)):
                phases[-1]["tasks"].append({"n": int(t.group(1)), "title": t.group(2), "done": done})
            elif mode == "checkpoint" and phases[-1]["checkpoint"]:
                phases[-1]["checkpoint"]["items"].append({"text": body, "done": done})
    return phases


# ------------------------------------------------------------------ processes and logs
def list_processes() -> list[dict]:
    try:
        out = subprocess.run(
            ["ps", "-eo", "pid=,etimes=,args="], capture_output=True, text=True, timeout=5, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    procs = []
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        pid, elapsed, cmd = parts
        if "shell-snapshots" in cmd or cmd.startswith(("/bin/bash -c", "ps ")):
            continue  # the harness's shell wrappers, not the real work
        if PROCESS_PATTERN.search(cmd) and "dashboard" not in cmd:
            procs.append({"pid": int(pid), "elapsed_s": int(elapsed), "cmd": cmd[:140]})
    return procs


def read_logs(dirs: list[Path], procs: list[dict], now: float) -> list[dict]:
    logs = []
    for d in dirs:
        for path in sorted(Path(d).glob("*.log")) if Path(d).is_dir() else []:
            try:
                lines = path.read_text(errors="replace").splitlines()
                age = now - path.stat().st_mtime
            except OSError:
                continue
            exit_code = None
            if lines and (m := re.fullmatch(r"exit=(\d+)", lines[-1].strip())):
                exit_code = int(m.group(1))
            if exit_code is not None:
                state = "done" if exit_code == 0 else "failed"
            else:
                hint = next((v for k, v in LOG_PROCESS_HINTS.items() if k in path.stem), None)
                alive = hint is not None and any(hint in p["cmd"] for p in procs)
                state = "running" if (alive or age < 120) else "stalled"
            tail = [ln[:200] for ln in lines[-6:] if ln.strip()]
            quota = state in ("failed", "stalled") and any(
                re.search(r"quota|per day", ln, re.IGNORECASE) for ln in lines[-40:]
            )
            logs.append({"quota": quota, "name": path.name, "dir": path.parent.name, "age_s": int(age), "state": state, "exit": exit_code,
                         "tail": tail})
    return logs


# ------------------------------------------------------------------ LLM cache
class CacheStats:
    """Reads cache/llm/*/*.json, re-parsing only files that are new."""

    def __init__(self, cache_dir: Path):
        self.dir = Path(cache_dir)
        self._seen: dict[Path, tuple[float, float, int, int]] = {}  # path -> (mtime, lat, in, out)

    def collect(self, now: float, minutes: int = 30) -> dict:
        for p in self.dir.glob("*/*.json"):
            if p in self._seen:
                continue
            try:
                mtime = p.stat().st_mtime
                d = json.loads(p.read_text())
                self._seen[p] = (mtime, float(d.get("latency_s", 0)), int(d.get("prompt_tokens", 0)),
                                 int(d.get("completion_tokens", 0)))
            except (OSError, ValueError):
                continue
        rows = sorted(self._seen.values())
        per_min = [0] * minutes
        for mtime, *_ in rows:
            ago = int((now - mtime) // 60)
            if 0 <= ago < minutes:
                per_min[minutes - 1 - ago] += 1
        recent = [r for r in rows if now - r[0] < 300]
        day = [r for r in rows if now - r[0] < 86400]
        last20 = rows[-20:]
        return {
            "total_calls": len(rows),
            "calls_last_5min": len(recent),
            "calls_last_24h": len(day),
            "per_min": per_min,
            "avg_latency_s": sum(r[1] for r in last20) / len(last20) if last20 else None,
            "tokens_in": sum(r[2] for r in rows),
            "tokens_out": sum(r[3] for r in rows),
            "last_call_age_s": int(now - rows[-1][0]) if rows else None,
        }


# ------------------------------------------------------------------ network
class NetworkSampler(threading.Thread):
    """Samples received bytes from /proc/net/dev every 2 s (a proxy for download activity)."""

    def __init__(self, history: int = 90):
        super().__init__(daemon=True)
        self.rates: deque[float] = deque(maxlen=history)
        self.started_rx = self._rx()
        self.total_since_start = 0

    @staticmethod
    def _rx() -> int | None:
        try:
            total = 0
            for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
                name, data = line.split(":", 1)
                if name.strip() != "lo":
                    total += int(data.split()[0])
            return total
        except (OSError, ValueError):
            return None

    def run(self) -> None:
        last, last_t = self._rx(), time.time()
        while True:
            time.sleep(2)
            cur, t = self._rx(), time.time()
            if cur is None or last is None:
                return
            self.rates.append(max(0, cur - last) / max(t - last_t, 1e-6))
            self.total_since_start = cur - (self.started_rx or cur)
            last, last_t = cur, t

    def snapshot(self) -> dict:
        r = list(self.rates)
        return {"rx_bps": r[-1] if r else None, "history": r, "since_start": self.total_since_start}


# ------------------------------------------------------------------ tests button
class TestRunner:
    def __init__(self, root: Path):
        self.root = root
        self.state = {"state": "idle"}
        self._lock = threading.Lock()

    def start(self) -> bool:
        with self._lock:
            if self.state["state"] == "running":
                return False
            self.state = {"state": "running", "started": time.time()}
        threading.Thread(target=self._run, daemon=True).start()
        return True

    def _run(self) -> None:
        def run(cmd: list[str]) -> str:
            r = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True, timeout=600, check=False)
            return (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else ""

        try:
            tests = run([sys.executable, "-m", "pytest", "-q"])
            lint = run([sys.executable, "-m", "ruff", "check", "."])
            self.state = {"state": "done", "tests": tests, "lint": lint, "finished": time.time(),
                          "ok": "passed" in tests and "failed" not in tests and "error" not in tests.lower()}
        except Exception as e:  # noqa: BLE001 - report anything to the UI
            self.state = {"state": "done", "tests": f"could not run: {e}", "lint": "", "ok": False,
                          "finished": time.time()}


# ------------------------------------------------------------------ assembling the status
class Dashboard:
    def __init__(self, root: Path, log_dirs: list[Path], settings: Settings | None = None):
        self.root = root
        self.log_dirs = [root / "logs", *log_dirs]
        self.settings = settings or load_settings()
        self.cache = CacheStats(root / self.settings.cache_dir)
        self.net = NetworkSampler()
        self.tests = TestRunner(root)
        self.net.start()
        self._gen_cache: tuple[float, dict] | None = None
        self._dl: list[tuple[float, int]] = []

    def _generation(self, now: float, rate_per_min: float) -> dict | None:
        from jobmatch.datagen import generation_progress
        from jobmatch.llm import LLMClient

        if self._gen_cache and now - self._gen_cache[0] < 5:
            prog = self._gen_cache[1]
        else:
            client = LLMClient(Settings(**{**self.settings.__dict__, "cache_dir": self.root / self.settings.cache_dir}))
            prog = generation_progress(client)
            self._gen_cache = (now, prog)
        remaining = sum(t - d for d, t in prog.values())
        eta = remaining / rate_per_min * 60 if rate_per_min > 0 and remaining else None
        return {**{k: list(v) for k, v in prog.items()}, "eta_s": eta}

    def extras(self, procs: list[dict]) -> dict:
        """Download progress, local services and running processes for the journey page."""
        import socket

        now = time.time()
        blobs = Path.home() / ".cache/huggingface/hub/models--nomic-ai--nomic-embed-text-v1.5/blobs"
        part = next(iter(sorted(blobs.glob("*.part")) + sorted(blobs.glob("*.incomplete"))), None)
        weights = [p for p in blobs.glob("*") if p.suffix == "" and p.stat().st_size > 400_000_000]
        download = None
        if weights:
            download = {"state": "done", "bytes": weights[0].stat().st_size}
        elif part is not None and part.stat().st_size > 0:
            size = part.stat().st_size
            self._dl.append((now, size))
            self._dl = [x for x in self._dl if now - x[0] < 120]
            rate = None
            if len(self._dl) >= 2 and self._dl[-1][0] - self._dl[0][0] >= 10:
                rate = (self._dl[-1][1] - self._dl[0][1]) / (self._dl[-1][0] - self._dl[0][0])
            total = 547_000_000  # approximate size of nomic-embed-text-v1.5 model.safetensors
            download = {"state": "running", "bytes": size, "total": total, "rate_bps": rate,
                        "eta_s": (total - size) / rate if rate and rate > 0 else None}

        def up(port: int) -> bool:
            with socket.socket() as s:
                s.settimeout(0.3)
                return s.connect_ex(("127.0.0.1", port)) == 0

        procs_out = [{"pid": p["pid"], "elapsed_s": p["elapsed_s"], "cmd": p["cmd"][:90]} for p in procs]
        return {"download": download, "processes": procs_out,
                "services": {"dashboard": up(8765), "labeling": up(8766)}}

    def _data(self) -> dict:
        def count(path: Path) -> int | None:
            try:
                return len(json.loads(path.read_text()))
            except (OSError, ValueError):
                return None

        res = self.root / "results"
        return {
            "jobs": count(self.root / "data/jobs_sample.json"),
            "queries": count(self.root / "data/queries_resumes.json"),
            "golden": count(self.root / "data/golden_human_labels.json"),
            "qrels": {p.stem.removeprefix("qrels_"): count(p) for p in sorted(res.glob("qrels_*.json"))},
            "benchmark": (res / "benchmark.json").exists(),
        }

    def status(self) -> dict:
        now = time.time()
        try:
            plan = parse_plan((self.root / "tasks/plan.md").read_text())
        except OSError:
            plan = []
        tasks = [t for ph in plan for t in ph["tasks"]]
        procs = list_processes()
        llm = self.cache.collect(now)
        return {
            "now": now,
            "tasks": {"done": sum(t["done"] for t in tasks), "total": len(tasks), "phases": plan},
            "processes": procs,
            "logs": read_logs(self.log_dirs, procs, now),
            "llm": llm,
            "generation": self._generation(now, llm["calls_last_5min"] / 5),
            "data": self._data(),
            "network": self.net.snapshot(),
            "tests": self.tests.state,
        }


def make_handler(dash: Dashboard):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/api/journey":
                from jobmatch.journey import build_journey

                procs = list_processes()
                body = build_journey(dash.root, procs, time.time())
                body.update(dash.extras(procs))
                self._send(200, json.dumps(body).encode(), "application/json")
            elif self.path == "/api/status":
                self._send(200, json.dumps(dash.status()).encode(), "application/json")
            elif self.path in ("/", "/index.html"):
                self._send(200, JOURNEY_HTML.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/spotcheck":
                page = dash.root / "reports/data_spotcheck.html"
                if page.exists():
                    self._send(200, page.read_bytes(), "text/html; charset=utf-8")
                else:
                    self._send(404, b"reports/data_spotcheck.html not built yet", "text/plain")
            elif self.path == "/details":
                self._send(200, HTML.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path == "/api/run-tests":
                started = dash.tests.start()
                self._send(202 if started else 409, b"{}", "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, *args) -> None:
            pass

    return Handler


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--root", default=".", help="project root (contains tasks/, data/, cache/)")
    p.add_argument("--log-dir", action="append", default=[], help="extra directory of *.log files")
    args = p.parse_args()

    dash = Dashboard(Path(args.root).resolve(), [Path(d) for d in args.log_dir])
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(dash))
    print(f"dashboard: http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
