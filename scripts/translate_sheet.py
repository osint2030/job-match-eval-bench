"""Add helper Persian translations for the texts on the labelling sheet.

    python scripts/translate_sheet.py                 # uses the judge-side LLM client
    python scripts/translate_sheet.py --client main   # use the main (generation) client instead

Writes data/labeling_translations.json. Safe to re-run: texts that already have a translation are
skipped, and a partial result is saved even if the provider stops you with a quota error.
The translations are shown (collapsed) on the labelling page. They are for reading only and never
affect the sheet, your scores, or the judge.
"""

import argparse
import csv
import sys
from pathlib import Path

from jobmatch.cli import run_cli
from jobmatch.config import load_settings
from jobmatch.llm import LLMClient, QuotaExceededError
from jobmatch.translate import load_translations, save_translations, translate_missing


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--sheet", default="data/labeling_sheet.csv")
    p.add_argument("--out", default="data/labeling_translations.json")
    p.add_argument("--client", choices=["judge", "main"], default="judge")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    with Path(args.sheet).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    texts = [t for r in rows for t in (r["query_or_resume"], r["job_posting"])]

    settings = load_settings()
    llm = LLMClient(settings.for_judge() if args.client == "judge" else settings)
    existing = load_translations(args.out)
    merged, errors = translate_missing(llm, texts, existing, workers=args.workers)
    save_translations(args.out, merged)

    unique = len(set(texts))
    print(f"{len(merged)} translations saved to {args.out} ({unique} unique texts on the sheet)")
    if errors:
        print(f"{len(errors)} texts failed; first error: {errors[0]}", file=sys.stderr)
        if any(isinstance(e, QuotaExceededError) for e in errors):
            raise next(e for e in errors if isinstance(e, QuotaExceededError))
        return 1
    return 0


if __name__ == "__main__":
    run_cli(main)
