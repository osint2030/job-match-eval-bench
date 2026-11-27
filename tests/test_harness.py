import json
import math

import pytest

from jobmatch.evaluation import Qrels, evaluate, pooled_pairs, summarize
from jobmatch.judge import RelevanceJudgment
from jobmatch.pipeline import ScoredJob, SearchResult
from jobmatch.schemas import Label, Query
from jobmatch.toy import TOY_JOBS

IDS = [j.id for j in TOY_JOBS]  # toy-1 .. toy-8


class FixedPipeline:
    """Returns a hard-coded ranking, whatever the query."""

    def __init__(self, name: str, ranking: list[str]):
        self.name, self.ranking = name, ranking

    def search(self, query: str, k: int = 10) -> SearchResult:
        return SearchResult([ScoredJob(j, 1.0, self.name) for j in self.ranking[:k]])


class CountingJudge:
    """Grades from a fixed table (default 0) and counts calls."""

    def __init__(self, grades: dict[tuple[str, str], int]):
        self.grades, self.calls = grades, []

    def __call__(self, query_text: str, job) -> RelevanceJudgment:
        self.calls.append((query_text, job.id))
        return RelevanceJudgment(
            reasoning="r", literal_match_trap=False, score=self.grades.get((query_text, job.id), 0)
        )


Q1 = Query(id="q-1", type="explicit", family="f", seniority="mid", text="query one",
           intended_job_ids=["toy-1", "toy-2"])
Q2 = Query(id="q-2", type="implicit", family="f", seniority="mid", text="query two",
           intended_job_ids=["toy-4"])
GRADES = {("query one", "toy-1"): 3, ("query one", "toy-2"): 2, ("query two", "toy-4"): 3}


def run(tmp_path, pipelines, judge=None, queries=(Q1, Q2), **kw):
    judge = judge or CountingJudge(GRADES)
    out = evaluate(pipelines, list(queries), TOY_JOBS, judge, "v2", tmp_path / "qrels_v2.json", **kw)
    return out, judge


def test_hand_computed_ndcg_and_other_metrics(tmp_path):
    # q-1 pool: toy-1=3, toy-2=2, others 0. Pipeline returns toy-2 first, toy-1 second.
    pipe = FixedPipeline("p", ["toy-2", "toy-1", "toy-3"])
    out, _ = run(tmp_path, {"p": pipe}, queries=[Q1])
    got = out["pipelines"]["p"]["per_query"]["q-1"]

    dcg = 3 / math.log2(2) + 7 / math.log2(3)
    ideal = 7 / math.log2(2) + 3 / math.log2(3)
    assert got["ndcg@10"] == pytest.approx(dcg / ideal)
    assert got["p@5"] == pytest.approx(2 / 5)  # both relevant (>=2) docs in the top 5
    assert got["mrr"] == 1.0
    assert got["recall@10"] == 1.0  # both intended jobs retrieved


def test_unjudged_documents_count_as_zero(tmp_path):
    # pool_depth=2 judges only ranks 1-2; the grade-3 doc at rank 3 is never judged.
    pipe = FixedPipeline("p", ["toy-3", "toy-5", "toy-1"])
    out, judge = run(tmp_path, {"p": pipe}, queries=[Q1], pool_depth=2, k=10)
    assert sorted(j for _, j in judge.calls) == ["toy-3", "toy-5"]
    assert out["pipelines"]["p"]["per_query"]["q-1"]["ndcg@10"] == 0.0


def test_ideal_is_taken_over_the_whole_pool_not_just_the_retrieved_list(tmp_path):
    good = FixedPipeline("good", ["toy-1", "toy-2"])
    weak = FixedPipeline("weak", ["toy-2", "toy-3"])  # misses the grade-3 job that "good" found
    out, _ = run(tmp_path, {"good": good, "weak": weak}, queries=[Q1])
    assert out["pipelines"]["good"]["per_query"]["q-1"]["ndcg@10"] == pytest.approx(1.0)
    assert out["pipelines"]["weak"]["per_query"]["q-1"]["ndcg@10"] < 1.0


def test_second_run_makes_no_judge_calls_and_gives_identical_numbers(tmp_path):
    pipes = {"p": FixedPipeline("p", ["toy-1", "toy-2", "toy-4"])}
    first, j1 = run(tmp_path, pipes)
    assert j1.calls and first["labels"]["new"] == len(j1.calls)

    second, j2 = run(tmp_path, pipes)
    assert j2.calls == [] and second["labels"]["new"] == 0
    assert second["pipelines"] == first["pipelines"]


def test_adding_a_pipeline_judges_only_new_pairs(tmp_path):
    a = FixedPipeline("a", ["toy-1", "toy-2"])
    _, j1 = run(tmp_path, {"a": a}, queries=[Q1])
    assert len(j1.calls) == 2

    b = FixedPipeline("b", ["toy-1", "toy-3"])  # only toy-3 is new
    _, j2 = run(tmp_path, {"a": a, "b": b}, queries=[Q1])
    assert j2.calls == [("query one", "toy-3")]


def test_per_query_scores_and_subset_split_are_saved(tmp_path):
    out, _ = run(tmp_path, {"p": FixedPipeline("p", ["toy-1", "toy-4"])})
    entry = out["pipelines"]["p"]
    assert set(entry["per_query"]) == {"q-1", "q-2"}
    assert (entry["all"]["n"], entry["explicit"]["n"], entry["implicit"]["n"]) == (2, 1, 1)
    # Subsets are plain means of the per-query values.
    q1, q2 = entry["per_query"]["q-1"]["ndcg@10"], entry["per_query"]["q-2"]["ndcg@10"]
    assert entry["explicit"]["ndcg@10"] == pytest.approx(q1)
    assert entry["implicit"]["ndcg@10"] == pytest.approx(q2)
    assert entry["all"]["ndcg@10"] == pytest.approx((q1 + q2) / 2)


def test_empty_result_list_scores_zero(tmp_path):
    out, _ = run(tmp_path, {"p": FixedPipeline("p", [])}, queries=[Q1])
    got = out["pipelines"]["p"]["per_query"]["q-1"]
    assert got == {"ndcg@10": 0.0, "p@5": 0.0, "mrr": 0.0, "recall@10": 0.0}


def test_qrels_file_records_judge_version_and_round_trips(tmp_path):
    run(tmp_path, {"p": FixedPipeline("p", ["toy-1"])}, queries=[Q1])
    rows = json.loads((tmp_path / "qrels_v2.json").read_text())
    assert rows == [
        {"query_id": "q-1", "job_id": "toy-1", "score": 3, "judge": "v2", "reasoning": "r"}
    ]
    qrels = Qrels.load(tmp_path / "qrels_v2.json")
    assert qrels.get("q-1", "toy-1") == 3 and qrels.get("q-1", "toy-9") is None
    assert qrels.pool("q-1") == [3]


def test_parallel_judging_gives_the_same_result(tmp_path):
    pipes = {"p": FixedPipeline("p", ["toy-1", "toy-2", "toy-3", "toy-4", "toy-5"])}
    seq, _ = run(tmp_path / "a", pipes)
    par, _ = run(tmp_path / "b", pipes, workers=4)
    assert seq["pipelines"] == par["pipelines"]


def test_pooled_pairs_is_the_union_of_top_depth(tmp_path):
    runs = {
        "a": {"q-1": SearchResult([ScoredJob(j, 1, "a") for j in ["toy-1", "toy-2", "toy-3"]])},
        "b": {"q-1": SearchResult([ScoredJob(j, 1, "b") for j in ["toy-2", "toy-4"]])},
    }
    # toy-3 is only at rank 3 of "a", so it falls outside depth 2; toy-2 appears in both lists once.
    assert pooled_pairs(runs, pool_depth=2) == [("q-1", "toy-1"), ("q-1", "toy-2"), ("q-1", "toy-4")]


def test_summarize_handles_missing_queries():
    out = summarize({}, [Q1])
    assert math.isnan(out["all"]["ndcg@10"]) and out["all"]["n"] == 1


def test_label_model_is_what_gets_stored():
    q = Qrels([Label(query_id="q", job_id="j", score=2, judge="human")])
    assert q.get("q", "j") == 2 and len(q) == 1


def test_qrels_filename_includes_the_judge_model_so_labels_never_mix():
    from jobmatch.evaluation import qrels_filename

    assert qrels_filename("v2", "gemini-3.5-flash-lite") == "qrels_v2_gemini-3.5-flash-lite.json"
    assert qrels_filename("v2", "org/model name:1") == "qrels_v2_org_model_name_1.json"
    assert qrels_filename("v2", "") == "qrels_v2_unknown.json"
    assert qrels_filename("v1", "a") != qrels_filename("v1", "b") != qrels_filename("v2", "b")
