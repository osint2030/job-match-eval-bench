import json
from pathlib import Path

import pytest

from jobmatch.report import PLACEHOLDER, render_benchmark, render_readme, replace_block

README = Path(__file__).parent.parent / "README.md"


def fake_result(with_latency=True):
    def entry(n, llm=False):
        e = {
            "all": {"ndcg@10": n, "p@5": 0.5, "mrr": 0.7, "recall@10": 0.6},
            "explicit": {"ndcg@10": n + 0.1}, "implicit": {"ndcg@10": n - 0.1},
        }
        if with_latency:
            e["latency"] = {
                "total_ms": {"p50": 12.4, "p95": 2345.6},
                "tokens_per_query": {"prompt": 300, "completion": 150} if llm else {},
                "cost_per_1k_queries_usd": None if llm else 0.0,
            }
        return e

    return {
        "judge": "v2", "pool_depth": 20, "n_queries": 50, "labels": {"total": 321, "new": 0},
        "llm_model": "m", "hardware": {"cpu_count": 8, "platform": "Linux"},
        "pipelines": {"bm25": entry(0.5), "full": entry(0.8, llm=True), "custom": entry(0.6)},
    }


def test_replace_block_keeps_markers_and_is_idempotent():
    text = "a\n<!-- BEGIN:x -->\nold\nlines\n<!-- END:x -->\nb\n"
    once = replace_block(text, "x", "new")
    assert once == "a\n<!-- BEGIN:x -->\nnew\n<!-- END:x -->\nb\n"
    assert replace_block(once, "x", "new") == once


def test_replace_block_rejects_missing_markers_and_leaves_other_blocks_alone():
    with pytest.raises(ValueError, match="not found"):
        replace_block("no markers here", "x", "y")
    text = "<!-- BEGIN:a -->\n1\n<!-- END:a -->\n<!-- BEGIN:b -->\n2\n<!-- END:b -->"
    assert "2" in replace_block(text, "a", "changed") and "changed" in replace_block(text, "a", "changed")


def test_benchmark_table_has_a_row_per_pipeline_with_formatted_numbers():
    md = render_benchmark(fake_result())
    lines = md.splitlines()
    assert lines[0].startswith("| Pipeline | NDCG@10") and "p95 ms" in lines[0]
    assert "| 1. BM25 (lexical) | 0.500 | 0.600 | 0.400 |" in md
    assert "| 5. LLM expansion + 4 |" in md and "| custom |" in md  # unknown names pass through
    assert "12 " in md and "2,346" in md  # milliseconds rounded with a thousands separator
    assert "unknown" in md  # LLM pipeline without a price: unknown, never a made-up $0
    assert "$0.0000" in md  # local pipeline costs nothing
    assert "50 queries, 321 judged" in md and "8 CPUs" in md


def test_benchmark_table_without_latency_has_no_latency_columns():
    md = render_benchmark(fake_result(with_latency=False))
    assert "p50" not in md.splitlines()[0]


def test_every_number_in_the_rendered_table_comes_from_the_result():
    a, b = fake_result(), fake_result()
    b["pipelines"]["bm25"]["all"]["ndcg@10"] = 0.123
    assert render_benchmark(a) != render_benchmark(b) and "0.123" in render_benchmark(b)


def test_render_readme_with_no_results_shows_placeholders(tmp_path):
    out = render_readme(README, tmp_path)
    assert out.count(PLACEHOLDER) == 4


def test_render_readme_fills_every_block_from_result_files(tmp_path):
    (tmp_path / "benchmark.json").write_text(json.dumps(fake_result()))
    (tmp_path / "hypotheses_outcomes.md").write_text("# Outcomes\n\n## H1\n\nH1a confirmed\n")
    (tmp_path / "judge_calibration.md").write_text("# Judge calibration\n\n| Judge |\n|---|\n")
    (tmp_path / "frontier.md").write_text("| Configuration |\n|---|\n")
    (tmp_path / "frontier.png").write_bytes(b"png")
    out = render_readme(README, tmp_path)
    assert PLACEHOLDER not in out
    assert "| 1. BM25 (lexical) |" in out and "H1a confirmed" in out and "| Judge |" in out
    assert "![Quality vs latency](results/frontier.png)" in out
    assert "# Outcomes" not in out and "#### H1" in out  # H1 dropped, other headings pushed down
    assert render_readme(README, tmp_path) == out  # deterministic


def test_the_readme_has_all_four_marker_pairs():
    text = README.read_text()
    for name in ("benchmark", "hypotheses", "calibration", "frontier"):
        assert f"<!-- BEGIN:{name} -->" in text and f"<!-- END:{name} -->" in text


def test_benchmark_table_shows_the_interval_against_the_baseline_when_available():
    r = fake_result(with_latency=False)
    r["comparisons"] = {"vs_baseline": {"full": {"implicit": {"diff": 0.2, "ci": [0.1, 0.31]}}}}
    md = render_benchmark(r)
    assert "implicit vs BM25 (95% CI)" in md.splitlines()[0]
    assert "+0.200 [+0.100, +0.310]" in md
    bm25_row = next(line for line in md.splitlines() if line.startswith("| 1. BM25"))
    assert bm25_row.rstrip(" |").endswith("-")  # the baseline has no comparison against itself
