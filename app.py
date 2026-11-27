"""Interactive explorer: type a query or resume, compare two pipelines side by side.

    streamlit run app.py
    JOBMATCH_APP_CORPUS=toy streamlit run app.py     # tiny built-in corpus, BM25 only, instant

Pipelines that need an LLM (query expansion, judging) are enabled only when LLM_API_KEY and
LLM_MODEL are set; everything else works offline once the models are downloaded.
"""

import os
from pathlib import Path

import streamlit as st

from jobmatch.app_logic import compare, example_choices, result_rows, timing_summary, usage_summary
from jobmatch.config import load_settings
from jobmatch.factory import build_pipelines
from jobmatch.judge import judge
from jobmatch.llm import LLMClient, LLMError, QuotaExceededError
from jobmatch.schemas import load_jobs, load_queries
from jobmatch.toy import TOY_JOBS

CORPUS = os.environ.get("JOBMATCH_APP_CORPUS", "data")
MAX_JUDGE_CALLS = 20

st.set_page_config(page_title="Job match explorer", layout="wide")


@st.cache_resource(show_spinner="Loading data and models (first run only)...")
def resources(corpus: str) -> dict:
    if corpus == "toy":
        jobs, queries = TOY_JOBS, []
        pipelines = build_pipelines(["bm25"], jobs)
        return {"jobs": jobs, "queries": queries, "pipelines": pipelines, "judge": None}

    jobs = load_jobs(Path("data/jobs_sample.json"))
    queries = load_queries(Path("data/queries_resumes.json"))
    settings = load_settings()
    has_llm = bool(settings.api_key and settings.model)
    names = ["bm25", "dense", "hybrid", "hybrid_rerank"] + (["full"] if has_llm else [])
    client = LLMClient(settings) if has_llm else None
    pipelines = build_pipelines(names, jobs, llm=client, fallback_on_error=True)
    judge_client = LLMClient(settings.for_judge()) if has_llm else None
    return {"jobs": jobs, "queries": queries, "pipelines": pipelines, "judge": judge_client}


res = resources(CORPUS)
jobs_by_id = {j.id: j for j in res["jobs"]}
names = list(res["pipelines"])

st.title("Job match explorer")
st.caption(
    "Type a search query or paste a resume summary and compare how two retrieval pipelines rank the "
    "same job postings."
)

with st.sidebar:
    st.header("Settings")
    a_name = st.selectbox("Pipeline A", names, index=names.index("hybrid_rerank") if "hybrid_rerank" in names else 0)
    b_name = st.selectbox("Pipeline B (to compare)", names, index=0)
    k = st.slider("Results per pipeline", 3, 10, 10)
    show_debug = st.checkbox("Show dataset labels (family, posting type)", value=False)
    if "full" not in names and CORPUS != "toy":
        st.info("Set LLM_API_KEY and LLM_MODEL in .env to enable LLM query expansion and judging.")
    if CORPUS == "toy":
        st.info("Toy corpus: 8 postings, BM25 only.")

examples = example_choices(res["queries"])
if examples:
    labels = ["(write your own)"] + [label for label, _ in examples]

    def _fill() -> None:
        pick = st.session_state["example"]
        if pick != labels[0]:
            st.session_state["query_text"] = dict(examples)[pick]

    st.selectbox("Start from an example", labels, key="example", on_change=_fill)

query = st.text_area("Search query or resume summary", key="query_text", height=110)

if st.button("Search", type="primary", disabled=not query.strip()):
    wanted = list(dict.fromkeys([a_name, b_name]))
    out = {n: res["pipelines"][n].search(query, k) for n in wanted}
    st.session_state["last"] = {"query": query, "a": a_name, "b": b_name, "results": out}
    st.session_state["judged"] = {}

last = st.session_state.get("last")
if last:
    ra, rb = last["results"][last["a"]], last["results"][last["b"]]
    diff = compare(ra, rb)
    judged = st.session_state.get("judged", {})

    def show(col, label, name, result, exclusive) -> None:
        with col:
            st.subheader(f"{label}: {name}")
            t = timing_summary(result)
            line = f"local compute {t['local_ms']:.0f} ms"
            if "llm_expand_ms" in t:
                line += f" + LLM expansion {t['llm_expand_ms'] / 1000:.1f} s"
            st.caption(line + (f" · {usage_summary(result)}" if usage_summary(result) else ""))
            if result.usage.get("expansion_failed"):
                st.warning("LLM expansion failed for this query; showing hybrid + re-rank without it.")
            if "expanded_query" in result.info:
                with st.expander("What the LLM added to the query"):
                    for key, terms in result.info["expansion"].items():
                        st.markdown(f"**{key.replace('_', ' ')}:** " + (", ".join(terms) or "-"))
            for r in result_rows(result, jobs_by_id, exclusive):
                badge = " :orange[only in this list]" if r["only_here"] else ""
                st.markdown(f"**{r['rank']}. {r['title']}** ({r['seniority']}) · {r['company']}{badge}")
                meta = f"score {r['score']:.3f} · stage {r['stage']}"
                if show_debug:
                    meta += f" · {r['family']} / {r['tag']}"
                st.caption(meta)
                j = judged.get((last["query"], r["job_id"]))
                if j:
                    st.markdown(f":blue[LLM judge: {j[0]}/3] — {j[1]}")
                with st.expander("Posting"):
                    st.text(r["text"])

    cols = st.columns(2)
    show(cols[0], "A", last["a"], ra, diff["only_a"])
    show(cols[1], "B", last["b"], rb, diff["only_b"])
    st.caption(
        f"{len(diff['shared'])} jobs appear in both lists, {len(diff['only_a'])} only in A, "
        f"{len(diff['only_b'])} only in B."
    )

    if res["judge"] is not None and st.button(f"Judge the shown results with the LLM (up to {MAX_JUDGE_CALLS} calls)"):
        shown = list(dict.fromkeys(ra.job_ids + rb.job_ids))[:MAX_JUDGE_CALLS]
        try:
            with st.spinner("Judging..."):
                for jid in shown:
                    if (last["query"], jid) not in judged:
                        verdict = judge(res["judge"], last["query"], jobs_by_id[jid], "v2")
                        judged[(last["query"], jid)] = (verdict.score, verdict.reasoning)
        except QuotaExceededError as e:
            st.error(f"LLM quota reached: {e}")
        except LLMError as e:
            st.error(f"LLM error: {e}")
        st.session_state["judged"] = judged
        st.rerun()
