"""Run pipelines over all queries, judge the pooled results and write results/benchmark.json.

    python scripts/run_benchmark.py --pipelines bm25
    python scripts/run_benchmark.py --pipelines bm25,dense,hybrid,hybrid_rerank,full --workers 4

After scoring, each pipeline is also timed (p50/p95, local compute vs LLM latency) and its LLM
cost per 1,000 queries is computed from token counts and --prices (a JSON file keyed by model:
{"model": {"input_per_mtok": 0.1, "output_per_mtok": 0.4}}). Use --no-profile to skip timing.

Judge labels are cached in results/qrels_<judge>_<model>.json (and the LLM cache), so a second run makes
no LLM calls.
"""

import argparse
import json
from pathlib import Path

from jobmatch.cli import run_cli
from jobmatch.config import load_settings
from jobmatch.evaluation import evaluate, format_table, qrels_filename
from jobmatch.factory import PIPELINE_NAMES, build_pipelines
from jobmatch.judge import JUDGE_PROMPTS, judge
from jobmatch.llm import LLMClient
from jobmatch.profiling import hardware_info, load_price, profile_all
from jobmatch.progress import ProgressTracker
from jobmatch.schemas import load_jobs, load_queries
from jobmatch.significance import add_comparisons


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pipelines", default="bm25", help="comma-separated pipeline names")
    p.add_argument("--judge", default="v2", choices=sorted(JUDGE_PROMPTS))
    p.add_argument("--workers", type=int, default=4, help="parallel judge calls")
    p.add_argument("--pool-depth", type=int, default=20)
    p.add_argument("--jobs", default="data/jobs_sample.json")
    p.add_argument("--queries", default="data/queries_resumes.json")
    p.add_argument("--results", default="results")
    p.add_argument("--rerank-depth", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3, help="timed passes per pipeline")
    p.add_argument("--prices", default="prices.json")
    p.add_argument("--no-profile", action="store_true")
    args = p.parse_args()

    jobs = load_jobs(Path(args.jobs))
    queries = load_queries(Path(args.queries))
    names = [n.strip() for n in args.pipelines.split(",") if n.strip()]
    unknown = [n for n in names if n not in PIPELINE_NAMES]
    if unknown:
        p.error(f"unknown pipeline(s) {unknown}; choose from {list(PIPELINE_NAMES)}")

    settings = load_settings()
    client = LLMClient(settings)
    judge_client = LLMClient(settings.for_judge())
    pipelines = build_pipelines(names, jobs, llm=client, rerank_depth=args.rerank_depth)
    results_dir = Path(args.results)
    tracker = ProgressTracker("benchmark")
    result = evaluate(
        pipelines, queries, jobs,
        judge_fn=lambda q, j: judge(judge_client, q, j, args.judge),
        judge_version=args.judge,
        qrels_path=results_dir / qrels_filename(args.judge, settings.for_judge().model),
        pool_depth=args.pool_depth,
        workers=args.workers,
        tracker=tracker,
    )

    add_comparisons(result, queries)  # paired bootstrap intervals vs bm25 and vs the previous pipeline

    if not args.no_profile:
        tracker.stage("profiling")
        profiles = profile_all(
            pipelines, queries, repeats=args.repeats, price=load_price(args.prices, settings.model)
        )
        for name, prof in profiles.items():
            result["pipelines"][name]["latency"] = prof
        result["hardware"] = hardware_info()
        result["llm_model"] = settings.model
        result["judge_model"] = settings.for_judge().model

    tracker.stage("writing")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "benchmark.json").write_text(json.dumps(result, indent=2))
    print(format_table(result))
    tracker.finish()
    print(f"\nlabels: {result['labels']['total']} total, {result['labels']['new']} new this run")


if __name__ == "__main__":
    run_cli(main)
