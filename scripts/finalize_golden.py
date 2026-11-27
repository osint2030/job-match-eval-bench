"""Validate the hand-entered scores and write the golden and dev label files.

    python scripts/finalize_golden.py

Reads scores from data/labeling_progress.json (written by scripts/label_ui.py) and/or the
'score' column of data/labeling_sheet.csv. Writes:
    data/golden_human_labels.json   30 held-out pairs for the final judge measurement
    data/golden_dev_labels.json     10 pairs for tuning the judge prompt
"""

import argparse
import json
import sys
from pathlib import Path

from jobmatch.golden import build_labels, read_key, read_sheet_scores
from jobmatch.schemas import save_golden


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--key", default="data/golden_key.json")
    p.add_argument("--sheet", default="data/labeling_sheet.csv")
    p.add_argument("--progress", default="data/labeling_progress.json")
    p.add_argument("--out-golden", default="data/golden_human_labels.json")
    p.add_argument("--out-dev", default="data/golden_dev_labels.json")
    args = p.parse_args()

    key = read_key(Path(args.key))
    scores: dict[str, tuple[str, str]] = {}
    if Path(args.sheet).exists():
        scores.update({k: v for k, v in read_sheet_scores(Path(args.sheet)).items() if v[0]})
    conflicts = []
    if Path(args.progress).exists():
        for pid, d in json.loads(Path(args.progress).read_text()).items():
            if d.get("score") is None:
                continue
            new = (str(d["score"]), d.get("note", ""))
            if pid in scores and scores[pid][0] != new[0]:
                conflicts.append(f"{pid}: sheet says {scores[pid][0]}, labeller page says {new[0]}")
            scores[pid] = new

    golden, dev, problems = build_labels(key, scores)
    problems = conflicts + problems
    if problems:
        print("cannot finalize:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1

    save_golden(golden, Path(args.out_golden))
    save_golden(dev, Path(args.out_dev))
    print(f"wrote {len(golden)} golden pairs to {args.out_golden} and {len(dev)} dev pairs "
          f"to {args.out_dev}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
