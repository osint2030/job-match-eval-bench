"""Evaluation harness: run pipelines, pool results, judge unlabelled pairs, compute metrics.

Pooling: for each query the judged pool is the union of the top `pool_depth` results of every
pipeline in the run. Labels are stored per judge version and reused across runs, so adding a
pipeline only judges the pairs that are new. Documents that were never judged count as grade 0,
and the ideal ranking for NDCG is taken over *all* judged documents of the query, including those
pooled by earlier runs. Consequence: adding a pipeline can lower an existing pipeline's NDCG if
the new one surfaces better documents. That is the intended behaviour, and why results should
always be compared within one run.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import numpy as np

from jobmatch.judge import RelevanceJudgment, to_label
from jobmatch.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from jobmatch.parallel import pmap
from jobmatch.pipeline import Pipeline, SearchResult
from jobmatch.schemas import Job, Label, Query

JudgeFn = Callable[[str, Job], RelevanceJudgment]
METRICS = ("ndcg@10", "p@5", "mrr", "recall@10")


_UNSAFE_FILENAME_CHARS = re.compile(r"[^\w.-]+")


def qrels_filename(judge_version: str, judge_model: str) -> str:
    """Label file name. The judge MODEL is part of it so labels from different models never mix."""
    safe_model = _UNSAFE_FILENAME_CHARS.sub("_", judge_model or "unknown")
    return f"qrels_{judge_version}_{safe_model}.json"


class Qrels:
    """Relevance labels keyed by (query id, job id)."""

    def __init__(self, labels: Iterable[Label] = ()):
        self._labels: dict[tuple[str, str], Label] = {(l.query_id, l.job_id): l for l in labels}

    @classmethod
    def load(cls, path: Path) -> Qrels:
        path = Path(path)
        if not path.exists():
            return cls()
        return cls(Label.model_validate(d) for d in json.loads(path.read_text()))

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [self._labels[k].model_dump() for k in sorted(self._labels)]
        path.write_text(json.dumps(rows, indent=2, ensure_ascii=False))

    def __len__(self) -> int:
        return len(self._labels)

    def get(self, query_id: str, job_id: str) -> int | None:
        label = self._labels.get((query_id, job_id))
        return None if label is None else label.score

    def add(self, label: Label) -> None:
        self._labels[(label.query_id, label.job_id)] = label

    def pairs(self) -> list[tuple[str, str]]:
        """All judged (query id, job id) pairs."""
        return sorted(self._labels)

    def scores(self) -> dict[tuple[str, str], int]:
        return {pair: label.score for pair, label in self._labels.items()}

    def pool(self, query_id: str) -> list[int]:
        """Grades of every judged document for the query."""
        return [l.score for (q, _), l in self._labels.items() if q == query_id]


def pooled_pairs(
    runs: Mapping[str, Mapping[str, SearchResult]], pool_depth: int
) -> list[tuple[str, str]]:
    """Sorted union of the top `pool_depth` (query id, job id) pairs over all pipelines."""
    pairs: set[tuple[str, str]] = set()
    for per_query in runs.values():
        for qid, result in per_query.items():
            pairs.update((qid, jid) for jid in result.job_ids[:pool_depth])
    return sorted(pairs)


def query_metrics(
    ranked_ids: list[str], query: Query, qrels: Qrels, k: int = 10
) -> dict[str, float]:
    rels = [qrels.get(query.id, jid) or 0 for jid in ranked_ids[:k]]
    return {
        "ndcg@10": ndcg_at_k(rels, qrels.pool(query.id), k),
        "p@5": precision_at_k(rels, 5),
        "mrr": reciprocal_rank(rels),
        "recall@10": recall_at_k(ranked_ids, query.intended_job_ids, k),
    }


def summarize(per_query: Mapping[str, dict[str, float]], queries: list[Query]) -> dict:
    """Mean of each metric over all / explicit / implicit queries, with query counts."""
    subsets = {
        "all": [q.id for q in queries],
        "explicit": [q.id for q in queries if q.type == "explicit"],
        "implicit": [q.id for q in queries if q.type == "implicit"],
    }
    out: dict = {}
    for name, ids in subsets.items():
        out[name] = {"n": len(ids)}
        for m in METRICS:
            vals = [per_query[i][m] for i in ids if i in per_query]
            out[name][m] = float(np.mean(vals)) if vals else float("nan")
    return out


def evaluate(
    pipelines: Mapping[str, Pipeline],
    queries: list[Query],
    jobs: list[Job],
    judge_fn: JudgeFn,
    judge_version: str,
    qrels_path: Path,
    *,
    pool_depth: int = 20,
    k: int = 10,
    workers: int = 1,
    tracker=None,
) -> dict:
    """Run every pipeline, label the pooled pairs that have no label yet, and score each pipeline."""
    depth = max(pool_depth, k)
    if tracker:
        tracker.stage("retrieval", total=len(pipelines) * len(queries))
    runs = {}
    for name, pipe in pipelines.items():
        runs[name] = {}
        for q in queries:
            runs[name][q.id] = pipe.search(q.text, depth)
            if tracker:
                tracker.tick()

    qrels = Qrels.load(qrels_path)
    by_job = {j.id: j for j in jobs}
    by_query = {q.id: q for q in queries}
    todo = [(q, j) for q, j in pooled_pairs(runs, pool_depth) if qrels.get(q, j) is None]

    def label(pair: tuple[str, str]) -> Label:
        qid, jid = pair
        lab = to_label(qid, jid, judge_fn(by_query[qid].text, by_job[jid]), judge_version)
        if tracker:
            tracker.tick()
        return lab

    if tracker:
        tracker.stage("judging", total=len(todo))
    for lab in pmap(label, todo, workers):
        qrels.add(lab)
    if todo:
        qrels.save(qrels_path)

    result: dict = {
        "judge": judge_version,
        "k": k,
        "pool_depth": pool_depth,
        "n_queries": len(queries),
        "labels": {"total": len(qrels), "new": len(todo)},
        "pipelines": {},
    }
    for name, per_query_runs in runs.items():
        per_query = {
            q.id: query_metrics(per_query_runs[q.id].job_ids, q, qrels, k) for q in queries
        }
        entry = summarize(per_query, queries)
        entry["per_query"] = per_query
        result["pipelines"][name] = entry
    return result


def format_table(result: dict) -> str:
    """Plain-text summary: NDCG@10 (all/explicit/implicit), P@5, MRR, recall, and latency if present."""
    header = (
        f"{'pipeline':<14}{'NDCG@10 all':>13}{'explicit':>10}{'implicit':>10}"
        f"{'P@5':>8}{'MRR':>8}{'R@10':>8}{'p50 ms':>9}{'p95 ms':>9}"
    )
    lines = [header]
    for name, e in result["pipelines"].items():
        a = e["all"]
        lat = e.get("latency", {}).get("total_ms") or {}
        p50 = f"{lat['p50']:.0f}" if lat.get("p50") is not None else "-"
        p95 = f"{lat['p95']:.0f}" if lat.get("p95") is not None else "-"
        lines.append(
            f"{name:<14}{a['ndcg@10']:>13.3f}{e['explicit']['ndcg@10']:>10.3f}"
            f"{e['implicit']['ndcg@10']:>10.3f}{a['p@5']:>8.3f}{a['mrr']:>8.3f}"
            f"{a['recall@10']:>8.3f}{p50:>9}{p95:>9}"
        )
    return "\n".join(lines)
