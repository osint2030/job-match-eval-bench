"""Sample 40 query-job pairs for human labelling (30 golden + 10 dev) and write the blind sheet.

    python scripts/sample_golden.py --pool-from bm25,dense,hybrid,hybrid_rerank   # no LLM needed
    python scripts/sample_golden.py                 # uses the results/qrels_v2_<model>.json file as the pool
    python scripts/sample_golden.py --seed 1

The pool is the set of query-job pairs the pipelines actually retrieve (top 20 each). With
--pool-from the pairs come from running those local pipelines, so no LLM quota is needed; without
judge scores the sample is spread over strata and queries but not over judge levels.

Outputs:
    data/labeling_sheet.csv   what the labeller sees: ids, query, job posting, empty score column
    data/golden_key.json      stratum, dev/golden split and judge score per pair. Do NOT open
                              this while labelling: it would bias your scores.

Refuses to overwrite existing outputs (they may hold hand-entered labels) unless --force.
"""

import argparse
import sys
from pathlib import Path

from jobmatch.evaluation import Qrels
from jobmatch.golden import HUMAN_RUBRIC, QUOTAS, sample_pairs, write_key, write_sheet
from jobmatch.schemas import load_jobs, load_queries


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", default="data/jobs_sample.json")
    p.add_argument("--queries", default="data/queries_resumes.json")
    p.add_argument("--qrels", default=None, help="pooled judged pairs (default: the only results/qrels_v2_*.json)")
    p.add_argument("--pool-from", default="", help="comma-separated local pipelines to pool from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sheet", default="data/labeling_sheet.csv")
    p.add_argument("--key", default="data/golden_key.json")
    p.add_argument("--force", action="store_true", help="overwrite existing sheet and key")
    args = p.parse_args()

    sheet, key = Path(args.sheet), Path(args.key)
    progress = Path("data/labeling_progress.json")
    existing = [x for x in (sheet, key, progress) if x.exists()]
    if existing and not args.force:
        print("refusing to overwrite (may contain your labels): " + ", ".join(map(str, existing)),
              "\nuse --force to start over", file=sys.stderr)
        return 1

    jobs, queries = load_jobs(Path(args.jobs)), load_queries(Path(args.queries))
    if args.qrels:
        qrels_path = Path(args.qrels)
    else:
        found = sorted(Path("results").glob("qrels_v2_*.json"))
        if len(found) > 1:
            print(f"several label files found, pick one with --qrels: {[str(f) for f in found]}",
                  file=sys.stderr)
            return 1
        qrels_path = found[0] if found else Path("results/qrels_v2_missing.json")
    pooled: list[tuple[str, str]] = []
    scores: dict[tuple[str, str], int] = {}
    if args.pool_from:
        from jobmatch.factory import build_pipelines

        names = [n.strip() for n in args.pool_from.split(",") if n.strip()]
        pipes = build_pipelines(names, jobs)
        pooled = sorted({(q.id, jid) for pipe in pipes.values() for q in queries
                         for jid in pipe.search(q.text, 20).job_ids})
        print(f"pooled {len(pooled)} pairs from {names}")
    elif qrels_path.exists():
        qrels = Qrels.load(qrels_path)
        pooled, scores = qrels.pairs(), qrels.scores()
    else:
        print(f"warning: {qrels_path} not found; sampling from all pairs without a pool",
              file=sys.stderr)

    pairs, shortage = sample_pairs(queries, jobs, pooled, scores, seed=args.seed)
    write_sheet(sheet, pairs, queries, jobs)
    write_key(key, pairs)
    if progress.exists():
        progress.unlink()

    print(f"wrote {len(pairs)} pairs to {sheet} (key: {key})")
    print("per stratum: " + ", ".join(f"{s}={n}" for s, n in QUOTAS.items()))
    for stratum, n in shortage.items():
        print(f"note: {n} {stratum} pairs came from outside the pooled results", file=sys.stderr)
    print("\nRubric to follow while labelling:\n" + HUMAN_RUBRIC)
    print("\nLabel with:  python scripts/label_ui.py   (or fill the 'score' column of the CSV)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
