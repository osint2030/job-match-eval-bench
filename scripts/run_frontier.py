"""Quality vs latency/cost frontier over embedding dimension, re-rank depth and expansion.

    python scripts/run_frontier.py                 # one-factor-at-a-time grid (12 configurations)
    python scripts/run_frontier.py --grid full     # complete cross product (32 configurations)

Uses nomic-embed-text-v1.5, which is trained for dimension truncation (bge-small is not).
Pairs surfaced by the sweep that have no label yet are judged and added to results/qrels_<judge>_<model>.json
before any metric is computed. Writes results/frontier.json, frontier.md and frontier.png.
"""

import argparse
import json
from pathlib import Path

from jobmatch.cli import run_cli
from jobmatch.config import load_settings
from jobmatch.embeddings import SentenceTransformerEmbedder
from jobmatch.evaluation import evaluate, qrels_filename
from jobmatch.frontier import (
    build_config_pipelines,
    default_grid,
    format_markdown,
    full_grid,
    plot,
    to_rows,
)
from jobmatch.judge import JUDGE_PROMPTS, judge
from jobmatch.llm import LLMClient
from jobmatch.profiling import hardware_info, load_price, profile_all
from jobmatch.progress import ProgressTracker
from jobmatch.reranker import SentenceTransformerCrossEncoder
from jobmatch.schemas import load_jobs, load_queries


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--grid", choices=["ofat", "full"], default="ofat")
    p.add_argument("--judge", default="v2", choices=sorted(JUDGE_PROMPTS))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--pool-depth", type=int, default=10)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--model", default="nomic-ai/nomic-embed-text-v1.5")
    p.add_argument("--prices", default="prices.json")
    p.add_argument("--jobs", default="data/jobs_sample.json")
    p.add_argument("--queries", default="data/queries_resumes.json")
    p.add_argument("--results", default="results")
    args = p.parse_args()

    jobs, queries = load_jobs(Path(args.jobs)), load_queries(Path(args.queries))
    configs = default_grid() if args.grid == "ofat" else full_grid()
    settings = load_settings()
    client = LLMClient(settings)
    judge_client = LLMClient(settings.for_judge())

    tracker = ProgressTracker("frontier")
    tracker.stage("loading")  # embedding model load (first run downloads ~550 MB)
    pipelines = build_config_pipelines(
        configs, jobs,
        base_embedder=SentenceTransformerEmbedder(
            args.model, query_prefix="search_query: ", doc_prefix="search_document: ",
            trust_remote_code=True,
        ),
        cross_encoder=SentenceTransformerCrossEncoder(), llm=client,
    )
    out = Path(args.results)
    result = evaluate(
        pipelines, queries, jobs, lambda q, j: judge(judge_client, q, j, args.judge), args.judge,
        out / qrels_filename(args.judge, settings.for_judge().model), pool_depth=args.pool_depth, workers=args.workers,
        tracker=tracker,
    )
    tracker.stage("profiling")
    profiles = profile_all(
        pipelines, queries, repeats=args.repeats, price=load_price(args.prices, settings.model)
    )
    for name, prof in profiles.items():
        result["pipelines"][name]["latency"] = prof

    tracker.stage("writing")
    rows = to_rows(configs, result)
    out.mkdir(parents=True, exist_ok=True)
    (out / "frontier.json").write_text(json.dumps(
        {"embedding_model": args.model, "judge": args.judge, "llm_model": settings.model,
         "hardware": hardware_info(), "labels": result["labels"], "rows": rows}, indent=2))
    md = format_markdown(rows)
    tracker.finish()
    (out / "frontier.md").write_text(md)
    print(md)
    try:
        plot(rows, out / "frontier.png")
        print(f"plot: {out / 'frontier.png'}")
    except ImportError:
        print("matplotlib is not installed; skipped the plot (pip install matplotlib)")


if __name__ == "__main__":
    run_cli(main)
