"""Local page for scoring the 40 sampled pairs, one at a time, with keyboard shortcuts.

    python scripts/label_ui.py        # then open http://127.0.0.1:8766

Reads the blind sheet (data/labeling_sheet.csv) and saves every answer immediately to
data/labeling_progress.json, so you can stop and resume at any time. Binds to 127.0.0.1 only.
It shows only the query and the job posting: no stratum, no split, no judge score.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from jobmatch.golden import HUMAN_RUBRIC
from jobmatch.translate import load_translations, text_key

HTML = Path(__file__).with_name("labeler.html")
STRINGS = json.loads(Path(__file__).with_name("labeler_strings.json").read_text(encoding="utf-8"))


def page_strings(lang: str) -> dict[str, str]:
    """User-facing strings for the page. English reuses the canonical rubric from golden.py."""
    if lang not in STRINGS:
        raise ValueError(f"unknown language {lang!r}; choose from {sorted(STRINGS)}")
    t = dict(STRINGS[lang])
    if lang == "en":
        t["rubric"] = HUMAN_RUBRIC
    return t


class LabelStore:
    """Thread-safe progress file: pair_id -> {"score": int | None, "note": str}."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data: dict[str, dict] = (
            json.loads(self.path.read_text()) if self.path.exists() else {}
        )

    def all(self) -> dict[str, dict]:
        with self._lock:
            return {k: dict(v) for k, v in self._data.items()}

    def set(self, pair_id: str, score: int | None, note: str = "") -> None:
        if score is not None and (isinstance(score, bool) or score not in (0, 1, 2, 3)):
            raise ValueError("score must be 0, 1, 2, 3 or null")
        with self._lock:
            self._data[pair_id] = {"score": score, "note": note[:2000]}
            tmp = self.path.with_suffix(".tmp")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(self._data, indent=2))
            os.replace(tmp, self.path)  # atomic: a crash never leaves a half-written file


def read_pairs(sheet: Path) -> list[dict]:
    with Path(sheet).open(newline="", encoding="utf-8") as f:
        return [
            {"pair_id": r["pair_id"], "query": r["query_or_resume"], "job": r["job_posting"]}
            for r in csv.DictReader(f)
        ]


def with_translations(pairs: list[dict], translations: dict[str, str]) -> list[dict]:
    """Attach helper translations (or None) to each pair. The original texts are untouched."""
    return [
        {**p, "query_fa": translations.get(text_key(p["query"])),
         "job_fa": translations.get(text_key(p["job"]))}
        for p in pairs
    ]


def make_handler(
    pairs: list[dict], store: LabelStore, lang: str = "fa", translations_path: Path | None = None
):
    strings = page_strings(lang)
    valid_ids = {p["pair_id"] for p in pairs}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/api/pairs":
                saved = store.all()
                shown = with_translations(pairs, load_translations(translations_path))
                rows = [{**p, **saved.get(p["pair_id"], {"score": None, "note": ""})} for p in shown]
                body = json.dumps(
                    {"pairs": rows, "rubric": strings["rubric"], "lang": lang, "t": strings},
                    ensure_ascii=False,
                ).encode("utf-8")
                self._send(200, body, "application/json")
            elif self.path in ("/", "/index.html"):
                self._send(200, HTML.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/label":
                return self._send(404, b"not found", "text/plain")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length))
                if data["pair_id"] not in valid_ids:
                    raise ValueError("unknown pair_id")
                store.set(data["pair_id"], data.get("score"), str(data.get("note", "")))
            except (ValueError, KeyError, TypeError) as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            self._send(200, b"{}", "application/json")

        def log_message(self, *args) -> None:
            pass

    return Handler


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sheet", default="data/labeling_sheet.csv")
    p.add_argument("--progress", default="data/labeling_progress.json")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--lang", choices=sorted(STRINGS), default="fa", help="interface language")
    p.add_argument("--translations", default="data/labeling_translations.json",
                   help="helper Persian translations (optional; see scripts/translate_sheet.py)")
    args = p.parse_args()

    pairs = read_pairs(Path(args.sheet))
    store = LabelStore(Path(args.progress))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(pairs, store, args.lang, Path(args.translations)))
    done = sum(1 for v in store.all().values() if v.get("score") is not None)
    print(f"labelling page: http://127.0.0.1:{args.port}   ({done}/{len(pairs)} already scored)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
