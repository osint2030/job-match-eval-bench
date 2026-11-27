from jobmatch.error_analysis import (
    ceiling_share,
    judge_scores_by_job_tag,
    per_query_deltas,
    render_markdown,
)
from jobmatch.schemas import Job, Query


def _q(i, family="f1", type_="implicit"):
    return Query(id=f"q{i}", type=type_, family=family, seniority="senior", text=f"query {i}",
                 intended_job_ids=["j1"])


def _j(i, family="f1", tag="literal"):
    return Job(id=f"j{i}", family=family, title="t", company="c", seniority="senior",
               description="d", required_skills=["x"], tag=tag)


BENCH = {"pipelines": {
    "bm25": {"per_query": {"q1": {"ndcg@10": 1.0}, "q2": {"ndcg@10": 0.5}}},
    "hybrid": {"per_query": {"q1": {"ndcg@10": 1.0}, "q2": {"ndcg@10": 0.9}}},
}}


def test_ceiling_share_and_deltas():
    assert ceiling_share(BENCH) == {"bm25": 0.5, "hybrid": 0.5}
    rows = per_query_deltas(BENCH, [_q(1), _q(2)], "bm25", "hybrid")
    assert rows[0]["query_id"] == "q2" and abs(rows[0]["delta"] - 0.4) < 1e-9
    assert rows[1]["delta"] == 0


def test_judge_scores_by_tag_ignore_other_families():
    jobs = [_j(1), _j(2, tag="buzzword_decoy"), _j(3, family="f2")]
    qrels = [{"query_id": "q1", "job_id": "j1", "score": 3},
             {"query_id": "q1", "job_id": "j2", "score": 1},
             {"query_id": "q1", "job_id": "j3", "score": 0}]
    out = judge_scores_by_job_tag(qrels, [_q(1)], jobs)
    assert out == {"buzzword_decoy": {"n": 1, "mean": 1, "dist": [0, 1, 0, 0]},
                   "literal": {"n": 1, "mean": 3, "dist": [0, 0, 0, 1]}}


def test_render_markdown_without_calibration():
    md = render_markdown(BENCH, None, [], [_q(1), _q(2)], [_j(1)])
    assert "## hybrid vs bm25" in md and "1 of 2 queries change" in md
