"""Render result files into the README. Tables are generated, never typed by hand."""

from __future__ import annotations

import json
import re
from pathlib import Path

NAMES = {
    "bm25": "1. BM25 (lexical)",
    "dense": "2. Dense vectors",
    "hybrid": "3. Hybrid (BM25 + dense, RRF)",
    "hybrid_rerank": "4. Hybrid + cross-encoder",
    "full": "5. LLM expansion + 4",
}
PLACEHOLDER = "_Not generated yet. Run the benchmark scripts described below._"


def replace_block(text: str, name: str, body: str) -> str:
    """Replace what is between `<!-- BEGIN:name -->` and `<!-- END:name -->` (markers are kept)."""
    pattern = re.compile(
        rf"(<!-- BEGIN:{re.escape(name)} -->\n).*?(\n<!-- END:{re.escape(name)} -->)", re.DOTALL
    )
    if not pattern.search(text):
        raise ValueError(f"markers for block {name!r} not found")
    return pattern.sub(lambda m: m.group(1) + body.strip("\n") + m.group(2), text, count=1)


def _fmt(v: float | None, digits: int = 3) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def _ms(v: float | None) -> str:
    return "-" if v is None else f"{v:,.0f}"


def render_benchmark(result: dict) -> str:
    lat_present = any("latency" in e for e in result["pipelines"].values())
    cols = ["Pipeline", "NDCG@10", "explicit", "implicit", "P@5", "MRR", "Recall@10"]
    vs_base = ((result.get("comparisons") or {}).get("vs_baseline")) or {}
    if vs_base:
        cols.append("implicit vs BM25 (95% CI)")
    if lat_present:
        cols += ["p50 ms", "p95 ms", "LLM tokens/query", "Cost / 1k queries"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, e in result["pipelines"].items():
        a = e["all"]
        row = [
            NAMES.get(name, name), _fmt(a["ndcg@10"]), _fmt(e["explicit"]["ndcg@10"]),
            _fmt(e["implicit"]["ndcg@10"]), _fmt(a["p@5"]), _fmt(a["mrr"]), _fmt(a["recall@10"]),
        ]
        if vs_base:
            c = (vs_base.get(name) or {}).get("implicit")
            row.append("-" if not c else f"{c['diff']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]")
        if lat_present:
            lat = e.get("latency") or {}
            tok = lat.get("tokens_per_query") or {}
            tokens = tok.get("prompt", 0) + tok.get("completion", 0)
            cost = lat.get("cost_per_1k_queries_usd")
            row += [
                _ms((lat.get("total_ms") or {}).get("p50")), _ms((lat.get("total_ms") or {}).get("p95")),
                f"{tokens:,.0f}" if tokens else "0",
                "unknown" if cost is None and lat else (f"${cost:.4f}" if cost is not None else "-"),
            ]
        lines.append("| " + " | ".join(row) + " |")

    hw = result.get("hardware") or {}
    summary = (
        f"{result['n_queries']} queries, {result['labels']['total']} judged query-job pairs "
        f"(judge {result['judge']}, labels pooled from the top {result['pool_depth']} "
        "of every pipeline)."
    )
    caption = [summary]
    if result.get("llm_model"):
        caption.append(f"LLM: {result['llm_model']}.")
    if hw:
        caption.append(f"Latency measured on {hw.get('cpu_count')} CPUs, {hw.get('platform')}.")
    return "\n".join(lines) + "\n\n" + " ".join(caption)


def _body(md: str) -> str:
    """Markdown from a results file, without its H1 and with the other headings pushed down."""
    lines = md.strip().splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(
        ("##" + ln) if ln.startswith("#") else ln for ln in lines
    ).strip()


def _file_block(path: Path) -> str:
    return _body(path.read_text()) if path.exists() else PLACEHOLDER


def render_readme(readme: Path, results: Path) -> str:
    text = readme.read_text()
    bench = results / "benchmark.json"
    text = replace_block(
        text, "benchmark",
        render_benchmark(json.loads(bench.read_text())) if bench.exists() else PLACEHOLDER,
    )
    text = replace_block(text, "hypotheses", _file_block(results / "hypotheses_outcomes.md"))
    text = replace_block(text, "calibration", _file_block(results / "judge_calibration.md"))
    frontier = _file_block(results / "frontier.md")
    if (results / "frontier.png").exists():
        frontier += "\n\n![Quality vs latency](results/frontier.png)"
    return replace_block(text, "frontier", frontier)
