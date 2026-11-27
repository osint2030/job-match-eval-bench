import csv
import itertools
import json
import threading
import urllib.error
import urllib.request
from collections import Counter
from http.server import ThreadingHTTPServer

import pytest

from jobmatch.datagen import generate_jobs, generate_queries
from jobmatch.golden import (
    DEV_QUOTAS,
    QUOTAS,
    SHEET_COLUMNS,
    assign_stratum,
    build_labels,
    read_key,
    read_sheet_scores,
    sample_pairs,
    write_key,
    write_sheet,
)
from jobmatch.labeler import LabelStore, make_handler, read_pairs
from jobmatch.schemas import load_golden, save_golden
from test_data import FakeLLM


@pytest.fixture(scope="module")
def data():
    llm = FakeLLM()
    jobs = generate_jobs(llm)
    return jobs, generate_queries(llm, jobs)


@pytest.fixture(scope="module")
def pool(data):
    """A pooled set and fake judge scores: every 7th query-job combination, scored 0-3."""
    jobs, queries = data
    pairs = [(q.id, j.id) for q in queries for j in jobs]
    pooled = pairs[::7]
    return pooled, {p: i % 4 for i, p in enumerate(pooled)}


@pytest.fixture(scope="module")
def sampled(data, pool):
    jobs, queries = data
    pooled, scores = pool
    return sample_pairs(queries, jobs, pooled, scores, seed=0)


def test_strata_are_assigned_from_family_tag_and_query_style(data):
    jobs, queries = data
    q_exp = next(q for q in queries if q.type == "explicit")
    q_imp = next(q for q in queries if q.type == "implicit")

    def job(family, tag):
        return next(j for j in jobs if j.family == family and j.tag == tag)

    f = q_exp.family
    assert assign_stratum(q_exp, job(f, "literal")) == "clear_match"
    assert assign_stratum(q_exp, job(f, "descriptive")) == "vocab_mismatch"
    assert assign_stratum(q_exp, job(f, "buzzword_decoy")) == "buzzword_trap"
    assert assign_stratum(q_exp, job(f, "seniority_mismatch")) == "seniority_mismatch"
    other = next(j for j in jobs if j.family != f)
    assert assign_stratum(q_exp, other) == "clear_nonmatch"
    g = q_imp.family
    assert assign_stratum(q_imp, job(g, "descriptive")) == "clear_match"
    assert assign_stratum(q_imp, job(g, "literal")) == "vocab_mismatch"


def test_sample_has_the_quota_per_stratum_and_unique_pairs(sampled):
    pairs, shortage = sampled
    assert len(pairs) == 40 and sum(QUOTAS.values()) == 40
    assert Counter(p.stratum for p in pairs) == QUOTAS
    assert len({(p.query_id, p.job_id) for p in pairs}) == 40
    assert [p.pair_id for p in pairs] == [f"p{i:02d}" for i in range(1, 41)]
    assert shortage == {}


def test_split_is_10_dev_and_30_golden_with_enough_vocab_mismatch(sampled):
    pairs, _ = sampled
    assert Counter(p.split for p in pairs) == {"dev": 10, "golden": 30}
    assert Counter(p.stratum for p in pairs if p.split == "dev") == DEV_QUOTAS
    assert sum(p.stratum == "vocab_mismatch" and p.split == "golden" for p in pairs) >= 8


def test_pairs_come_from_the_pool_and_spread_over_judge_levels(sampled, pool):
    pairs, _ = sampled
    pooled, _ = pool
    assert all(p.from_pool and (p.query_id, p.job_id) in set(pooled) for p in pairs)
    vocab = [p.judge_score for p in pairs if p.stratum == "vocab_mismatch"]
    assert len(set(vocab)) >= 3  # not all the same judge level


def test_pairs_are_spread_over_queries(sampled):
    pairs, _ = sampled
    assert len({p.query_id for p in pairs}) >= 25


def test_sampling_is_reproducible_and_seed_dependent(data, pool, sampled):
    jobs, queries = data
    pooled, scores = pool
    again, _ = sample_pairs(queries, jobs, pooled, scores, seed=0)
    other, _ = sample_pairs(queries, jobs, pooled, scores, seed=1)
    assert again == sampled[0]
    assert [(p.query_id, p.job_id) for p in other] != [(p.query_id, p.job_id) for p in again]


def test_stratum_with_too_few_pooled_pairs_is_topped_up_and_reported(data):
    jobs, queries = data
    only_matches = [(q.id, j.id) for q in queries for j in jobs
                    if assign_stratum(q, j) == "clear_match"][:50]
    pairs, shortage = sample_pairs(queries, jobs, only_matches, seed=0)
    assert len(pairs) == 40
    assert shortage["vocab_mismatch"] == 16 and "clear_match" not in shortage
    assert not all(p.from_pool for p in pairs)
    assert all(p.from_pool for p in pairs if p.stratum == "clear_match")


def test_sheet_is_blind_and_has_an_empty_score_column(tmp_path, data, sampled):
    jobs, queries = data
    pairs, _ = sampled
    sheet = tmp_path / "sheet.csv"
    write_sheet(sheet, pairs, queries, jobs)
    with sheet.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == SHEET_COLUMNS and len(rows) == 40
    assert all(r["score"] == "" and r["note"] == "" for r in rows)
    text = sheet.read_text()
    # Strata and split names must not leak. (Not "dev"/"judge": those occur in ordinary job text.)
    for secret in (*QUOTAS, "seniority_mismatch", "split", "stratum"):
        assert secret not in text
    first = rows[0]
    assert first["query_or_resume"] == next(q.text for q in queries if q.id == pairs[0].query_id)
    assert next(j.title for j in jobs if j.id == pairs[0].job_id) in first["job_posting"]


def test_sheet_order_does_not_cluster_by_stratum(sampled):
    pairs, _ = sampled
    runs = sum(1 for a, b in itertools.pairwise(pairs) if a.stratum != b.stratum)
    assert runs > 25


def test_key_round_trips(tmp_path, sampled):
    write_key(tmp_path / "key.json", sampled[0])
    assert read_key(tmp_path / "key.json") == sampled[0]


# ------------------------------------------------------------------ finalizing
def answers(key, fn):
    return {p.pair_id: (str(fn(p)), "") for p in key}


def realistic_score(p):
    """A plausible human: vocab mismatch 3/2, buzzword 1, seniority 2/1, match 3, nonmatch 0."""
    return {"vocab_mismatch": 3 if int(p.pair_id[1:]) % 2 else 2, "buzzword_trap": 1,
            "seniority_mismatch": 2 if int(p.pair_id[1:]) % 2 else 1, "clear_match": 3,
            "clear_nonmatch": 0}[p.stratum]


def test_finalize_accepts_a_complete_valid_labelling(sampled):
    key = sampled[0]
    golden, dev, problems = build_labels(key, answers(key, realistic_score))
    assert problems == [] and len(golden) == 30 and len(dev) == 10
    assert {g.score for g in golden} == {0, 1, 2, 3}
    assert sum(g.stratum == "vocab_mismatch" for g in golden) >= 8


def test_finalize_keeps_notes_and_writes_loadable_files(tmp_path, sampled):
    key = sampled[0]
    scores = answers(key, realistic_score)
    scores[key[0].pair_id] = (scores[key[0].pair_id][0], "needs Kafka, has none")
    golden, dev, _ = build_labels(key, scores)
    save_golden(golden + dev, tmp_path / "g.json")
    loaded = load_golden(tmp_path / "g.json")
    assert any(g.note == "needs Kafka, has none" for g in loaded)


@pytest.mark.parametrize(
    ("bad", "expected"),
    [("", "no score"), ("4", "outside 0-3"), ("-1", "outside 0-3"), ("two", "not an integer")],
)
def test_finalize_rejects_missing_or_invalid_scores(sampled, bad, expected):
    key = sampled[0]
    scores = answers(key, realistic_score)
    scores[key[3].pair_id] = (bad, "")
    _, _, problems = build_labels(key, scores)
    assert any(expected in p for p in problems)


def test_finalize_requires_all_four_levels_in_the_golden_set(sampled):
    key = sampled[0]
    _, _, problems = build_labels(key, answers(key, lambda p: 2 if p.stratum != "clear_match" else 3))
    assert any("all four levels" in p for p in problems)


def test_finalize_reads_scores_from_a_filled_sheet(tmp_path, data, sampled):
    jobs, queries = data
    key = sampled[0]
    sheet = tmp_path / "sheet.csv"
    write_sheet(sheet, key, queries, jobs)
    with sheet.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    for r in rows[1:]:
        r[3] = str(realistic_score(next(p for p in key if p.pair_id == r[0])))
    with sheet.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    golden, dev, problems = build_labels(key, read_sheet_scores(sheet))
    assert problems == [] and len(golden) + len(dev) == 40


# ------------------------------------------------------------------ labelling page
def test_label_store_validates_persists_and_overwrites(tmp_path):
    path = tmp_path / "progress.json"
    store = LabelStore(path)
    store.set("p01", 2, "ok")
    store.set("p02", None)
    store.set("p01", 3)
    assert json.loads(path.read_text()) == {"p01": {"score": 3, "note": ""},
                                            "p02": {"score": None, "note": ""}}
    assert LabelStore(path).all()["p01"]["score"] == 3  # survives a restart
    for bad in (4, -1, True, "2"):
        with pytest.raises(ValueError):
            store.set("p03", bad)


def test_labelling_page_serves_blind_pairs_and_saves_answers(tmp_path, data, sampled):
    jobs, queries = data
    sheet = tmp_path / "sheet.csv"
    write_sheet(sheet, sampled[0], queries, jobs)
    store = LabelStore(tmp_path / "progress.json")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(read_pairs(sheet), store))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        served = json.loads(urllib.request.urlopen(f"{base}/api/pairs").read())
        assert len(served["pairs"]) == 40 and served["lang"] == "fa"
        assert "کاملاً مرتبط" in served["rubric"]  # the interface defaults to Persian
        for row in served["pairs"]:
            # Only the two texts, optional helper translations, and the human's own answer:
            assert set(row) == {"pair_id", "query", "job", "query_fa", "job_fa", "score", "note"}
            assert not {"stratum", "split", "judge_score", "family", "tag"} & set(row)

        def post(body):
            req = urllib.request.Request(f"{base}/api/label", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            return urllib.request.urlopen(req)

        assert post({"pair_id": "p05", "score": 3, "note": "yes"}).status == 200
        assert store.all()["p05"] == {"score": 3, "note": "yes"}
        for bad in ({"pair_id": "p05", "score": 9}, {"pair_id": "nope", "score": 1}, {"score": 1}):
            with pytest.raises(urllib.error.HTTPError) as err:
                post(bad)
            assert err.value.code == 400
        again = json.loads(urllib.request.urlopen(f"{base}/api/pairs").read())
        assert next(p for p in again["pairs"] if p["pair_id"] == "p05")["score"] == 3
        assert urllib.request.urlopen(base).status == 200
    finally:
        server.shutdown()


def test_every_language_has_the_same_string_keys_and_unknown_languages_are_rejected():
    from jobmatch.labeler import STRINGS, page_strings

    assert set(STRINGS["fa"]) == set(STRINGS["en"])
    assert "Highly relevant" in page_strings("en")["rubric"]  # English reuses the canonical rubric
    assert all(page_strings("fa")[k] for k in ("rubric", "guide", "prev", "next", "saved"))
    with pytest.raises(ValueError, match="unknown language"):
        page_strings("de")


def test_persian_rubric_has_the_same_four_levels_as_the_english_one():
    from jobmatch.golden import HUMAN_RUBRIC
    from jobmatch.labeler import page_strings

    fa = page_strings("fa")["rubric"]
    for level in ("3", "2", "1", "0"):
        assert f"\n  {level}  " in fa and f"\n  {level}  " in HUMAN_RUBRIC


def test_the_texts_being_scored_are_not_translated(tmp_path, data, sampled):
    jobs, queries = data
    sheet = tmp_path / "sheet.csv"
    write_sheet(sheet, sampled[0], queries, jobs)
    pairs = read_pairs(sheet)
    first = pairs[0]
    assert first["query"] == next(q.text for q in queries if q.id == sampled[0][0].query_id)
    assert next(j.title for j in jobs if j.id == sampled[0][0].job_id) in first["job"]
