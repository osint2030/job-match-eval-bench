"""Generate data/jobs_sample.json and data/queries_resumes.json (reproducible from the LLM cache)."""

import argparse
import sys
import time
from pathlib import Path

from jobmatch.cli import run_cli
from jobmatch.config import load_settings
from jobmatch.datagen import check_dataset, generate_jobs, generate_queries
from jobmatch.llm import LLMClient, LLMError, QuotaExceededError
from jobmatch.schemas import save_jobs, save_queries

DATA = Path("data")
MAX_RESUMES = 20
RESUME_WAIT_S = 60


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4, help="parallel LLM calls")
    args = parser.parse_args()

    client = LLMClient(load_settings())
    # Finished calls are cached, so after a long network outage we can simply wait and resume.
    for attempt in range(1, MAX_RESUMES + 1):
        try:
            jobs = generate_jobs(client, args.workers)
            queries = generate_queries(client, jobs, args.workers)
            break
        except QuotaExceededError:
            raise  # waiting a minute cannot fix a daily quota
        except LLMError as e:
            if attempt == MAX_RESUMES:
                raise
            print(f"[{time.strftime('%H:%M:%S')}] {e}\n  waiting {RESUME_WAIT_S}s, then resuming "
                  f"({attempt}/{MAX_RESUMES})", flush=True)
            time.sleep(RESUME_WAIT_S)

    problems = check_dataset(jobs, queries)
    if problems:
        print("dataset problems:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1

    save_jobs(jobs, DATA / "jobs_sample.json")
    save_queries(queries, DATA / "queries_resumes.json")
    print(f"wrote {len(jobs)} jobs and {len(queries)} queries to {DATA}/")
    return 0


if __name__ == "__main__":
    run_cli(main)
