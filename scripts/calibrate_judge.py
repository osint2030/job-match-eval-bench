"""Measure how well Judge v1 and v2 agree with the human scores.

    python scripts/calibrate_judge.py                # held-out golden set (the final measurement)
    python scripts/calibrate_judge.py --set dev      # the 10 dev pairs, for tuning the v2 prompt

Prompt changes to v2 must be made against `--set dev` only. Run the golden set once, at the end.
Writes results/judge_calibration[_dev].json and .md.
"""

import argparse
import json
from pathlib import Path

from jobmatch.calibration import calibrate, format_markdown
from jobmatch.cli import run_cli
from jobmatch.config import load_settings
from jobmatch.judge import JUDGE_PROMPTS, judge
from jobmatch.llm import LLMClient
from jobmatch.schemas import load_golden, load_jobs, load_queries


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--set", choices=["golden", "dev"], default="golden")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--jobs", default="data/jobs_sample.json")
    p.add_argument("--queries", default="data/queries_resumes.json")
    p.add_argument("--results", default="results")
    args = p.parse_args()

    labels_path = Path("data") / (
        "golden_human_labels.json" if args.set == "golden" else "golden_dev_labels.json"
    )
    labels = load_golden(labels_path)
    settings = load_settings()
    client = LLMClient(settings.for_judge())
    result = calibrate(
        labels, load_queries(Path(args.queries)), load_jobs(Path(args.jobs)),
        {v: (lambda q, j, v=v: judge(client, q, j, v)) for v in sorted(JUDGE_PROMPTS)},
        workers=args.workers,
    )
    result["set"], result["judge_model"] = args.set, settings.for_judge().model

    suffix = "" if args.set == "golden" else "_dev"
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"judge_calibration{suffix}.json").write_text(json.dumps(result, indent=2))
    md = format_markdown(result, f"Judge calibration ({args.set} set, model {settings.for_judge().model})")
    (out / f"judge_calibration{suffix}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    run_cli(main)
