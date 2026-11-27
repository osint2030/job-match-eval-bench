"""Golden calibration set: sample pairs for human labelling, build the blind sheet, finalize.

40 query-job pairs are sampled from the pooled benchmark results, stratified by *why* the pair is
interesting, so the judge calibration (Task 13) sees the cases that matter:

    vocab_mismatch      same competency, different wording (explicit query vs capability posting,
                        or resume-style query vs tool-name posting)   <- the "conservative judge" case
    buzzword_trap       shares a buzzword with the query's role but is a different job
    seniority_mismatch right domain, wrong level
    clear_match         same competency and same wording style
    clear_nonmatch      a different role family entirely

10 pairs form the dev set (used to tune the judge prompt), 30 the held-out golden set.
The labeller never sees the stratum, the split, or any judge score.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from jobmatch.schemas import GoldenLabel, Job, Query

QUOTAS = {
    "vocab_mismatch": 16, "buzzword_trap": 6, "seniority_mismatch": 6,
    "clear_match": 6, "clear_nonmatch": 6,
}
DEV_QUOTAS = {
    "vocab_mismatch": 4, "buzzword_trap": 2, "seniority_mismatch": 1,
    "clear_match": 2, "clear_nonmatch": 1,
}
MIN_VOCAB_MISMATCH_IN_GOLDEN = 8
SHEET_COLUMNS = ["pair_id", "query_or_resume", "job_posting", "score", "note"]

HUMAN_RUBRIC = """\
Score how well the job posting fits the search query / candidate profile (0-3):
  3  Highly relevant: core skills, role intent and seniority all fit, even if the wording differs.
  2  Moderately relevant: right domain and role, but missing a requirement or a clear level gap.
  1  Marginally relevant: only shared buzzwords or a loosely adjacent role.
  0  Irrelevant: a completely different role or domain.
Judge the underlying competency, not the wording. Do not look at anything except the two texts."""


@dataclass(frozen=True)
class GoldenPair:
    pair_id: str
    query_id: str
    job_id: str
    stratum: str
    split: str  # "dev" or "golden"
    judge_score: int | None  # hidden from the labeller; kept in the key file for analysis
    from_pool: bool  # False when topped up from outside the pooled results


def assign_stratum(query: Query, job: Job) -> str:
    if job.family != query.family:
        return "clear_nonmatch"
    if job.tag == "buzzword_decoy":
        return "buzzword_trap"
    if job.tag == "seniority_mismatch":
        return "seniority_mismatch"
    same_style = (job.tag == "literal") == (query.type == "explicit")
    return "clear_match" if same_style else "vocab_mismatch"


def _pick(
    candidates: list[tuple[str, str]], scores: dict[tuple[str, str], int], n: int, rng: random.Random
) -> list[tuple[str, str]]:
    """Pick n pairs, spreading over judge-score levels and over queries."""
    pool = candidates[:]
    rng.shuffle(pool)
    buckets: dict[int, list[tuple[str, str]]] = {}
    for pair in pool:
        buckets.setdefault(scores.get(pair, -1), []).append(pair)

    chosen: list[tuple[str, str]] = []
    per_query: Counter[str] = Counter()
    levels = sorted(buckets)
    while len(chosen) < n and any(buckets.values()):
        for level in levels:
            if len(chosen) == n:
                break
            if not buckets[level]:
                continue
            # Within a level take the candidate whose query has been used least so far.
            best = min(range(len(buckets[level])), key=lambda i: per_query[buckets[level][i][0]])
            pair = buckets[level].pop(best)
            per_query[pair[0]] += 1
            chosen.append(pair)
    return chosen


def sample_pairs(
    queries: list[Query],
    jobs: list[Job],
    pooled: list[tuple[str, str]],
    judge_scores: dict[tuple[str, str], int] | None = None,
    seed: int = 0,
) -> tuple[list[GoldenPair], dict[str, int]]:
    """Return the 40 sampled pairs (shuffled, ids p01..p40) and per-stratum shortages.

    `pooled` are the (query id, job id) pairs the pipelines actually retrieved. A stratum that
    has too few pooled pairs is topped up from all possible pairs of that stratum.
    """
    rng = random.Random(seed)
    judge_scores = judge_scores or {}
    q_by_id, j_by_id = {q.id: q for q in queries}, {j.id: j for j in jobs}

    by_stratum_pool: dict[str, list[tuple[str, str]]] = {s: [] for s in QUOTAS}
    for qid, jid in sorted(set(pooled)):
        if qid in q_by_id and jid in j_by_id:
            by_stratum_pool[assign_stratum(q_by_id[qid], j_by_id[jid])].append((qid, jid))

    selected: list[tuple[str, tuple[str, str], bool]] = []
    shortage: dict[str, int] = {}
    for stratum, quota in QUOTAS.items():
        picked = _pick(by_stratum_pool[stratum], judge_scores, quota, rng)
        selected += [(stratum, p, True) for p in picked]
        if len(picked) < quota:
            have = set(picked)
            extra = [
                (q.id, j.id) for q in queries for j in jobs
                if assign_stratum(q, j) == stratum and (q.id, j.id) not in have
            ]
            topup = _pick(extra, {}, quota - len(picked), rng)
            selected += [(stratum, p, False) for p in topup]
            shortage[stratum] = quota - len(picked)

    # Dev split: the first DEV_QUOTAS[stratum] picks of each stratum (already spread over levels).
    seen: Counter[str] = Counter()
    rows = []
    for stratum, pair, from_pool in selected:
        split = "dev" if seen[stratum] < DEV_QUOTAS[stratum] else "golden"
        seen[stratum] += 1
        rows.append((stratum, pair, from_pool, split))
    rng.shuffle(rows)  # so the sheet does not cluster by stratum
    pairs = [
        GoldenPair(f"p{i:02d}", qid, jid, stratum, split, judge_scores.get((qid, jid)), from_pool)
        for i, (stratum, (qid, jid), from_pool, split) in enumerate(rows, start=1)
    ]
    return pairs, shortage


# ------------------------------------------------------------------ files
def write_sheet(path: Path, pairs: list[GoldenPair], queries: list[Query], jobs: list[Job]) -> None:
    """Blind labelling sheet: ids, the two texts, and empty score/note columns. Nothing else."""
    q_by_id, j_by_id = {q.id: q for q in queries}, {j.id: j for j in jobs}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(SHEET_COLUMNS)
        for p in pairs:
            w.writerow([p.pair_id, q_by_id[p.query_id].text, j_by_id[p.job_id].text, "", ""])


def write_key(path: Path, pairs: list[GoldenPair]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(p) for p in pairs], indent=2))


def read_key(path: Path) -> list[GoldenPair]:
    return [GoldenPair(**d) for d in json.loads(Path(path).read_text())]


def read_sheet_scores(path: Path) -> dict[str, tuple[str, str]]:
    """pair_id -> (raw score text, note) for every row of a filled-in sheet."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        return {
            row["pair_id"].strip(): (row["score"].strip(), row.get("note", "").strip())
            for row in csv.DictReader(f)
        }


# ------------------------------------------------------------------ finalizing
def build_labels(
    key: list[GoldenPair], scores: dict[str, tuple[str, str]]
) -> tuple[list[GoldenLabel], list[GoldenLabel], list[str]]:
    """Turn raw (score text, note) answers into (golden, dev, problems)."""
    golden: list[GoldenLabel] = []
    dev: list[GoldenLabel] = []
    problems: list[str] = []
    for p in key:
        raw, note = scores.get(p.pair_id, ("", ""))
        if raw == "":
            problems.append(f"{p.pair_id}: no score")
            continue
        try:
            score = int(raw)
        except ValueError:
            problems.append(f"{p.pair_id}: score {raw!r} is not an integer")
            continue
        if not 0 <= score <= 3:
            problems.append(f"{p.pair_id}: score {score} is outside 0-3")
            continue
        (dev if p.split == "dev" else golden).append(
            GoldenLabel(query_id=p.query_id, job_id=p.job_id, score=score, stratum=p.stratum, note=note)
        )
    if problems:
        return golden, dev, problems

    expected_golden = sum(q for s, q in QUOTAS.items()) - sum(DEV_QUOTAS.values())
    if len(golden) != expected_golden:
        problems.append(f"golden set has {len(golden)} pairs, expected {expected_golden}")
    missing = sorted(set(range(4)) - {g.score for g in golden})
    if missing:
        problems.append(f"golden set has no pair scored {missing} (all four levels are required)")
    n_vocab = sum(g.stratum == "vocab_mismatch" for g in golden)
    if n_vocab < MIN_VOCAB_MISMATCH_IN_GOLDEN:
        problems.append(
            f"golden set has {n_vocab} vocabulary-mismatch pairs, need >= {MIN_VOCAB_MISMATCH_IN_GOLDEN}"
        )
    return golden, dev, problems
