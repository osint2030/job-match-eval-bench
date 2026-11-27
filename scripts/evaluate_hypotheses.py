"""Apply the pre-registered hypothesis rules to results/*.json.

    python scripts/evaluate_hypotheses.py     # writes results/hypotheses_outcomes.md/.json
"""

import json
from pathlib import Path

from jobmatch.hypotheses import evaluate_all, format_markdown


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    res = Path("results")
    verdicts = evaluate_all(
        _load(res / "benchmark.json"), _load(res / "judge_calibration.json"),
        _load(res / "frontier.json"),
    )
    (res / "hypotheses_outcomes.json").write_text(json.dumps(verdicts, indent=2))
    md = format_markdown(verdicts)
    (res / "hypotheses_outcomes.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
