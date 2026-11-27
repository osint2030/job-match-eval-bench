"""Rewrite the generated blocks of README.md from results/*.json and results/*.md.

    python scripts/render_results.py            # update README.md in place
    python scripts/render_results.py --check    # exit 1 if README.md is out of date
"""

import argparse
import sys
from pathlib import Path

from jobmatch.report import render_readme


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--readme", default="README.md")
    p.add_argument("--results", default="results")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()

    readme = Path(args.readme)
    new = render_readme(readme, Path(args.results))
    if args.check:
        if new != readme.read_text():
            print("README.md is out of date; run scripts/render_results.py", file=sys.stderr)
            return 1
        return 0
    readme.write_text(new)
    print(f"updated {readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
