from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("JOBMATCH_APP_CORPUS", "toy")  # 8 postings, BM25 only: no models, no network
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def markdown_text(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_app_starts_without_errors_and_search_is_disabled_until_there_is_a_query(app):
    assert not app.exception
    assert app.title[0].value == "Job match explorer"
    search = next(b for b in app.button if b.label == "Search")
    assert search.disabled


def test_searching_shows_ranked_postings_for_both_columns(app):
    app.text_area(key="query_text").input("django rest celery").run()
    next(b for b in app.button if b.label == "Search").click().run()
    assert not app.exception
    text = markdown_text(app)
    assert "1. Backend Engineer (Python)" in text  # the exact-keyword posting ranks first
    assert [s.value for s in app.subheader] == ["A: bm25", "B: bm25"]


def test_dataset_labels_are_hidden_unless_asked_for(app):
    app.text_area(key="query_text").input("python sql").run()
    next(b for b in app.button if b.label == "Search").click().run()
    captions = "\n".join(c.value for c in app.caption)
    assert "buzzword_decoy" not in captions and "python_backend" not in captions
    app.checkbox[0].check().run()
    captions = "\n".join(c.value for c in app.caption)
    assert "python_backend" in captions or "buzzword_decoy" in captions


def test_a_query_with_no_lexical_match_shows_no_postings_but_does_not_crash(app):
    app.text_area(key="query_text").input("quantum gardening").run()
    next(b for b in app.button if b.label == "Search").click().run()
    assert not app.exception
    assert "only in this list" not in markdown_text(app)
