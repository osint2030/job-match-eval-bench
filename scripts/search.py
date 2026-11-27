"""Run one query through a pipeline and print the top results.

    python scripts/search.py --pipeline bm25 "django rest celery"
    python scripts/search.py --toy --pipeline bm25 "kubernetes terraform"
"""

import argparse
from pathlib import Path

from jobmatch.pipeline import available_pipelines, build_pipeline
from jobmatch.schemas import load_jobs
from jobmatch.toy import TOY_JOBS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("--pipeline", default="bm25", choices=available_pipelines())
    p.add_argument("--data", default="data/jobs_sample.json")
    p.add_argument("--toy", action="store_true", help="use the built-in 8-job corpus")
    p.add_argument("-k", type=int, default=5)
    args = p.parse_args()

    jobs = TOY_JOBS if args.toy else load_jobs(Path(args.data))
    by_id = {j.id: j for j in jobs}
    result = build_pipeline(args.pipeline, jobs).search(args.query, args.k)

    if not result.results:
        print("(no results)")
    for rank, hit in enumerate(result.results, start=1):
        job = by_id[hit.job_id]
        print(f"{rank:>2}. {hit.score:7.3f}  {job.id}  {job.title} ({job.seniority}) [{job.tag}]")
    print("timings (ms): " + ", ".join(f"{k}={v * 1000:.2f}" for k, v in result.timings.items()))


if __name__ == "__main__":
    main()
