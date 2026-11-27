import math

import pytest

from fakes import TEXT_TO_ID
from jobmatch.calibration import (
    agreement,
    calibrate,
    confusion,
    format_markdown,
    judge_pairs,
    prompt_fingerprint,
    top_disagreements,
)
from jobmatch.judge import JUDGE_PROMPTS, RelevanceJudgment
from jobmatch.metrics import weighted_kappa
from jobmatch.schemas import GoldenLabel, Query
from jobmatch.toy import TOY_JOBS

Q = Query(id="q-1", type="implicit", family="f", seniority="mid", text="my resume",
          intended_job_ids=["toy-1"])
IDS = [j.id for j in TOY_JOBS]


def golden(scores, strata=None):
    strata = strata or ["vocab_mismatch"] * len(scores)
    return [GoldenLabel(query_id="q-1", job_id=IDS[i], score=s, stratum=st, note=f"n{i}")
            for i, (s, st) in enumerate(zip(scores, strata, strict=True))]


def table_judge(by_job: dict[str, int]):
    def fn(query_text: str, job) -> RelevanceJudgment:
        return RelevanceJudgment(reasoning="r", literal_match_trap=False, score=by_job[job.id])
    return fn


def test_confusion_counts_rows_by_human_and_columns_by_judge():
    m = confusion([0, 1, 3, 3], [0, 2, 3, 1])
    assert m[0][0] == 1 and m[1][2] == 1 and m[3][3] == 1 and m[3][1] == 1
    assert sum(map(sum, m)) == 4


def test_perfect_agreement():
    scores = [0, 1, 2, 3, 3, 2, 1, 0]
    a = agreement(scores, scores, ["other"] * 8)
    assert a["kappa"] == pytest.approx(1.0) and a["spearman"] == pytest.approx(1.0)
    assert a["mean_signed_error"] == 0 and a["exact_match"] == 1.0 and a["mean_abs_error"] == 0


def test_signed_error_is_judge_minus_human_split_by_vocab_mismatch():
    human = [3, 3, 3, 2, 2, 2]
    judge = [1, 2, 2, 2, 2, 2]  # under-scores only the first three (the vocab-mismatch pairs)
    strata = ["vocab_mismatch"] * 3 + ["clear_match"] * 3
    a = agreement(human, judge, strata)
    assert a["vocab_mismatch"]["n"] == 3
    assert a["vocab_mismatch"]["mean_signed_error"] == pytest.approx((-2 - 1 - 1) / 3)
    assert a["other"]["mean_signed_error"] == 0
    assert a["mean_signed_error"] == pytest.approx(-4 / 6)
    assert a["mean_abs_error"] == pytest.approx(4 / 6)
    assert a["exact_match"] == pytest.approx(3 / 6)


def test_kappa_in_agreement_matches_the_metric_and_has_an_interval():
    human = [0, 1, 2, 3, 3, 2, 1, 0, 2, 3]
    judge = [0, 1, 3, 3, 2, 2, 0, 1, 2, 3]
    a = agreement(human, judge, ["other"] * 10)
    assert a["kappa"] == pytest.approx(weighted_kappa(human, judge))
    lo, hi = a["kappa_ci"]
    assert lo <= a["kappa"] <= hi or math.isclose(a["kappa"], lo) or math.isclose(a["kappa"], hi)


def test_no_vocab_mismatch_pairs_gives_none_not_a_crash():
    a = agreement([1, 2, 3], [1, 2, 3], ["clear_match"] * 3)
    assert a["vocab_mismatch"] == {"n": 0, "mean_signed_error": None, "ci": None}


def test_top_disagreements_orders_by_absolute_error():
    labels = golden([3, 3, 0, 2])
    rows = top_disagreements(labels, [0, 3, 3, 1], n=2)
    assert [(r["job_id"], r["error"]) for r in rows] == [("toy-1", -3), ("toy-3", 3)]
    assert rows[0]["human"] == 3 and rows[0]["judge"] == 0 and rows[0]["note"] == "n0"


def test_judge_pairs_returns_scores_in_label_order_even_in_parallel():
    labels = golden([3, 2, 1, 0])
    fn = table_judge({"toy-1": 3, "toy-2": 2, "toy-3": 1, "toy-4": 0})
    assert judge_pairs(fn, labels, [Q], TOY_JOBS, workers=1) == [3, 2, 1, 0]
    assert judge_pairs(fn, labels, [Q], TOY_JOBS, workers=4) == [3, 2, 1, 0]


def test_calibrate_shows_the_conservative_judge_and_the_fix():
    # Human: vocabulary-mismatch pairs are strong matches (3). v1 under-scores them, v2 does not.
    human = [3, 3, 3, 3, 0, 1, 2, 3]
    strata = ["vocab_mismatch"] * 4 + ["clear_nonmatch", "buzzword_trap", "seniority_mismatch",
                                       "clear_match"]
    labels = golden(human, strata)
    v1 = dict(zip(IDS, [1, 1, 2, 1, 0, 1, 2, 3], strict=True))
    v2 = dict(zip(IDS, [3, 3, 3, 2, 0, 1, 2, 3], strict=True))
    out = calibrate(labels, [Q], TOY_JOBS, {"v1": table_judge(v1), "v2": table_judge(v2)}, workers=2)

    assert out["n"] == 8
    assert out["versions"]["v1"]["vocab_mismatch"]["mean_signed_error"] == pytest.approx(-1.75)
    assert out["versions"]["v2"]["vocab_mismatch"]["mean_signed_error"] == pytest.approx(-0.25)
    assert out["versions"]["v2"]["kappa"] > out["versions"]["v1"]["kappa"]
    c = out["comparison"]
    assert c["kappa_v2_minus_v1"] > 0 and c["v2_less_biased_on_vocab_mismatch"] is True
    assert set(out["fingerprints"]) == {"v1", "v2"}
    assert out["disagreements"]["v1"][0]["error"] == -2


def test_calibrate_with_a_single_judge_has_no_comparison():
    out = calibrate(golden([3, 2]), [Q], TOY_JOBS, {"v2": table_judge({"toy-1": 3, "toy-2": 2})})
    assert "comparison" not in out and "v2" in out["versions"]


def test_prompt_fingerprint_is_stable_and_changes_with_the_prompt(monkeypatch):
    before = prompt_fingerprint("v2")
    assert before == prompt_fingerprint("v2") and before != prompt_fingerprint("v1")
    monkeypatch.setitem(JUDGE_PROMPTS, "v2", JUDGE_PROMPTS["v2"] + " extra sentence")
    assert prompt_fingerprint("v2") != before


def test_markdown_report_contains_the_key_numbers():
    labels = golden([3, 3, 1, 0], ["vocab_mismatch", "vocab_mismatch", "buzzword_trap", "clear_nonmatch"])
    out = calibrate(labels, [Q], TOY_JOBS, {
        "v1": table_judge({"toy-1": 1, "toy-2": 2, "toy-3": 1, "toy-4": 0}),
        "v2": table_judge({"toy-1": 3, "toy-2": 3, "toy-3": 1, "toy-4": 0}),
    })
    md = format_markdown(out, "Judge calibration (test)")
    assert md.startswith("# Judge calibration (test)")
    assert "| v1 |" in md and "| v2 |" in md and "kappa(v2) - kappa(v1)" in md
    assert "Largest disagreements" in md and "fingerprints" in md
    assert TEXT_TO_ID  # shared fixture import is exercised
