import csv
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from jobmatch.labeler import LabelStore, make_handler, read_pairs, with_translations
from jobmatch.llm import LLMError, QuotaExceededError
from jobmatch.translate import (
    TRANSLATE_SYSTEM_PROMPT,
    Translation,
    load_translations,
    save_translations,
    text_key,
    translate_missing,
    translate_text,
)


class FakeTranslator:
    def __init__(self, fail_on: dict[str, Exception] | None = None):
        self.calls, self.fail_on = [], fail_on or {}

    def complete(self, messages, schema, temperature=0.0):
        assert schema is Translation
        text = messages[1]["content"]
        self.calls.append(text)
        if text in self.fail_on:
            raise self.fail_on[text]
        return Translation(text=f"این متن به فارسی ترجمه شده است و این جمله‌ی بلند فارسی است [{text}]")


def test_translate_text_sends_the_rules_and_the_text_unchanged():
    llm = FakeTranslator()
    assert translate_text(llm, "Backend engineer: Celery, Redis") == "این متن به فارسی ترجمه شده است و این جمله‌ی بلند فارسی است [Backend engineer: Celery, Redis]"
    assert llm.calls == ["Backend engineer: Celery, Redis"]
    assert "Latin script" in TRANSLATE_SYSTEM_PROMPT and "Do not add, remove" in TRANSLATE_SYSTEM_PROMPT


def test_text_key_is_stable_and_ignores_surrounding_whitespace():
    assert text_key("abc") == text_key("  abc\n") and text_key("abc") != text_key("abd")


def test_only_missing_texts_are_translated_and_duplicates_once():
    llm = FakeTranslator()
    existing = {text_key("a"): "FA[a]"}
    merged, errors = translate_missing(llm, ["a", "b", "b", "c"], existing)
    assert errors == [] and sorted(llm.calls) == ["b", "c"]
    assert set(merged) == {text_key(t) for t in "abc"}
    again, _ = translate_missing(FakeTranslator(), ["a", "b", "c"], merged)
    assert again == merged  # a second run does nothing


def test_one_failure_does_not_discard_the_others_and_quota_errors_are_reported():
    llm = FakeTranslator(fail_on={"b": QuotaExceededError("daily request quota exhausted")})
    merged, errors = translate_missing(llm, ["a", "b", "c"], workers=2)
    assert set(merged) == {text_key("a"), text_key("c")}
    assert len(errors) == 1 and isinstance(errors[0], QuotaExceededError)
    llm2 = FakeTranslator(fail_on={"a": LLMError("boom")})
    _, errs = translate_missing(llm2, ["a"], workers=1)
    assert errs and not isinstance(errs[0], QuotaExceededError)


def test_save_and_load_round_trip_persian_text(tmp_path):
    path = tmp_path / "t.json"
    save_translations(path, {"k": "مهندس بک‌اند"})
    assert "مهندس بک‌اند" in path.read_text(encoding="utf-8")  # stored readable, not \u-escaped
    assert load_translations(path) == {"k": "مهندس بک‌اند"}
    assert load_translations(tmp_path / "missing.json") == {} and load_translations(None) == {}


PAIRS = [{"pair_id": "p01", "query": "my resume", "job": "Backend Engineer"},
         {"pair_id": "p02", "query": "other", "job": "Data Analyst"}]


def test_translations_are_attached_without_changing_the_english_texts():
    tr = {text_key("my resume"): "رزومه‌ی من", text_key("Backend Engineer"): "مهندس بک‌اند"}
    out = with_translations(PAIRS, tr)
    assert out[0]["query"] == "my resume" and out[0]["job"] == "Backend Engineer"
    assert (out[0]["query_fa"], out[0]["job_fa"]) == ("رزومه‌ی من", "مهندس بک‌اند")
    assert (out[1]["query_fa"], out[1]["job_fa"]) == (None, None)  # missing -> no block shown
    assert PAIRS[0] == {"pair_id": "p01", "query": "my resume", "job": "Backend Engineer"}


def test_the_labelling_sheet_and_scores_never_contain_translations(tmp_path):
    sheet = tmp_path / "sheet.csv"
    sheet.write_text("pair_id,query_or_resume,job_posting,score,note\np01,my resume,Backend Engineer,,\n")
    tr_path = tmp_path / "tr.json"
    save_translations(tr_path, {text_key("my resume"): "رزومه‌ی من"})
    store = LabelStore(tmp_path / "progress.json")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(read_pairs(sheet), store, "fa", tr_path))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        served = json.loads(urllib.request.urlopen(f"{base}/api/pairs").read())
        row = served["pairs"][0]
        assert row["query_fa"] == "رزومه‌ی من" and row["job_fa"] is None
        # Translations added while the page is running show up on the next request.
        save_translations(tr_path, {text_key("Backend Engineer"): "مهندس بک‌اند"})
        row = json.loads(urllib.request.urlopen(f"{base}/api/pairs").read())["pairs"][0]
        assert row["job_fa"] == "مهندس بک‌اند" and row["query_fa"] is None
        req = urllib.request.Request(f"{base}/api/label", json.dumps({"pair_id": "p01", "score": 2}).encode(),
                                     {"Content-Type": "application/json"})
        assert urllib.request.urlopen(req).status == 200
    finally:
        server.shutdown()
    assert store.all()["p01"] == {"score": 2, "note": ""}  # a score, nothing else
    with sheet.open(newline="", encoding="utf-8") as f:
        assert "رزومه" not in f.read()  # the blind sheet is unchanged
    assert "فارسی" not in json.dumps(store.all(), ensure_ascii=False)


def test_script_helper_skips_nothing_it_should_translate(tmp_path):
    rows = [["pair_id", "query_or_resume", "job_posting", "score", "note"],
            ["p01", "q1", "j1", "", ""], ["p02", "q1", "j2", "", ""]]
    with (tmp_path / "s.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    texts = [t for r in rows[1:] for t in (r[1], r[2])]
    llm = FakeTranslator()
    merged, errors = translate_missing(llm, texts)
    assert errors == [] and sorted(llm.calls) == ["j1", "j2", "q1"]  # the shared query once
    assert len(merged) == 3


def test_untranslated_reply_is_rejected_not_saved():
    from jobmatch.translate import Translation, translate_missing

    class Echo:
        def complete(self, messages, schema, temperature=0.0):
            return Translation(text=messages[-1]["content"])

    long = "I have built and run backend services for several years and enjoy it a lot"
    merged, errors = translate_missing(Echo(), [long], {})
    assert merged == {} and len(errors) == 1


def test_short_keyword_queries_may_stay_in_latin_script():
    from jobmatch.translate import Translation, translate_text

    class Echo:
        def complete(self, messages, schema, temperature=0.0):
            return Translation(text=messages[-1]["content"])

    assert translate_text(Echo(), "Senior Data Engineer Spark Kafka dbt") == "Senior Data Engineer Spark Kafka dbt"
