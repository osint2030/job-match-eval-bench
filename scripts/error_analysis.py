"""Write results/error_analysis.md from saved benchmark, judge labels and calibration results.

    python scripts/error_analysis.py

Makes no model or LLM calls.
"""

import argparse
import json
from pathlib import Path

from jobmatch.config import load_settings
from jobmatch.error_analysis import render_markdown
from jobmatch.evaluation import qrels_filename
from jobmatch.schemas import load_jobs, load_queries


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--judge", default="v2")
    p.add_argument("--jobs", default="data/jobs_sample.json")
    p.add_argument("--queries", default="data/queries_resumes.json")
    args = p.parse_args()

    res = Path(args.results)
    benchmark = json.loads((res / "benchmark.json").read_text())
    calib_path = res / "judge_calibration.json"
    calibration = json.loads(calib_path.read_text()) if calib_path.exists() else None
    model = benchmark.get("judge_model") or load_settings().for_judge().model
    qrels = json.loads((res / qrels_filename(args.judge, model)).read_text())
    md = render_markdown(benchmark, calibration, qrels, load_queries(Path(args.queries)),
                         load_jobs(Path(args.jobs)))
    (res / "error_analysis.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
