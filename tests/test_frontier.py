import numpy as np
import pytest

from fakes import ConceptEmbedder, TableCrossEncoder
from jobmatch.embeddings import TruncatedEmbedder
from jobmatch.frontier import (
    FrontierConfig,
    build_config_pipelines,
    default_grid,
    format_markdown,
    full_grid,
    pareto_front,
    plot,
    to_rows,
)
from jobmatch.toy import TOY_JOBS
from test_query_expander import FakeExpanderLLM


def test_default_grid_is_one_factor_at_a_time_without_duplicates():
    grid = default_grid()
    assert len(grid) == len(set(grid))
    assert [c.dim for c in grid if c.rerank_depth == 20 and not c.expansion] == [768, 512, 256, 128]
    assert {c.rerank_depth for c in grid if c.dim == 768 and not c.expansion} == {0, 20, 50, 100}
    assert {c.rerank_depth for c in grid if c.expansion} >= {0, 20, 100}
    assert len(grid) == 12


def test_full_grid_is_the_cross_product():
    grid = full_grid()
    assert len(grid) == 4 * 4 * 2 and len(set(grid)) == 32


def test_config_names_are_unique_and_readable():
    assert FrontierConfig(256, 20, True).name == "d256_r20_exp"
    assert FrontierConfig(768, 0, False).name == "d768_r0_noexp"
    assert len({c.name for c in full_grid()}) == 32


def test_pareto_front():
    #            (latency, quality)
    pts = [(10, 0.50), (20, 0.70), (30, 0.65), (50, 0.80), (50, 0.80), (100, 0.79)]
    #   dominated: (30,.65) by (20,.70); (100,.79) by (50,.80). Equal duplicates both stay.
    assert pareto_front(pts) == [True, True, False, True, True, False]
    assert pareto_front([]) == [] and pareto_front([(5, 0.1)]) == [True]


def test_truncated_embedder_slices_and_renormalises():
    base = ConceptEmbedder()
    t = TruncatedEmbedder(base, 3)
    docs = t.embed_documents(["react typescript", "celery redis"])
    assert docs.shape == (2, 3) and t.dim == 3 and t.name == "fake-concepts@3"
    np.testing.assert_allclose(np.linalg.norm(docs, axis=1), 1.0)
    q = t.embed_query("react")
    assert q.shape == (3,) and np.linalg.norm(q) == pytest.approx(1.0)
    assert TruncatedEmbedder(base, base.dim).name == "fake-concepts"
    for bad in (0, base.dim + 1):
        with pytest.raises(ValueError):
            TruncatedEmbedder(base, bad)


def test_one_model_pass_serves_every_dimension():
    base = ConceptEmbedder()
    cfgs = [FrontierConfig(8, 0, False), FrontierConfig(4, 0, False), FrontierConfig(2, 0, False)]
    pipes = build_config_pipelines(cfgs, TOY_JOBS, base_embedder=base, cross_encoder=None, llm=None)
    assert len(base.doc_calls) == 3  # one call per dimension view, each on the same cached model
    assert set(pipes) == {c.name for c in cfgs}
    for p in pipes.values():
        assert p.search("react typescript", 3).results


def test_pipelines_are_built_per_configuration_and_share_indexes():
    cfgs = [FrontierConfig(8, 0, False), FrontierConfig(8, 3, False), FrontierConfig(8, 3, True)]
    pipes = build_config_pipelines(
        cfgs, TOY_JOBS, base_embedder=ConceptEmbedder(),
        cross_encoder=TableCrossEncoder({}), llm=FakeExpanderLLM(),
    )
    a, b, c = (pipes[x.name] for x in cfgs)
    assert a.rerank_depth == 0 and b.rerank_depth == 3 and c.reranker.rerank_depth == 3
    assert a.hybrid is b.hybrid is c.reranker.hybrid  # same dimension -> same hybrid index
    assert "expand" in c.search("python backend", 3).timings
    assert "expand" not in b.search("python backend", 3).timings


def test_expansion_configs_require_an_llm():
    with pytest.raises(ValueError, match="need an LLM"):
        build_config_pipelines([FrontierConfig(8, 0, True)], TOY_JOBS,
                               base_embedder=ConceptEmbedder(), cross_encoder=None, llm=None)


def fake_result(configs, ndcg, p95):
    def entry(c):
        return {
            "all": {"ndcg@10": ndcg[c.name]}, "explicit": {"ndcg@10": ndcg[c.name] + 0.01},
            "implicit": {"ndcg@10": ndcg[c.name] - 0.01},
            "latency": {"total_ms": {"p50": p95[c.name] / 2, "p95": p95[c.name]}, "llm_ms": None,
                        "cost_per_1k_queries_usd": 0.0, "tokens_per_query": {"prompt": 0, "completion": 0}},
        }
    return {"pipelines": {c.name: entry(c) for c in configs}}


def test_rows_carry_metrics_latency_and_pareto_flags(tmp_path):
    cfgs = [FrontierConfig(768, 0, False), FrontierConfig(768, 20, False), FrontierConfig(256, 20, False)]
    ndcg = {cfgs[0].name: 0.50, cfgs[1].name: 0.70, cfgs[2].name: 0.60}
    p95 = {cfgs[0].name: 10.0, cfgs[1].name: 100.0, cfgs[2].name: 120.0}
    rows = to_rows(cfgs, fake_result(cfgs, ndcg, p95))
    assert [r["pareto"] for r in rows] == [True, True, False]
    assert rows[1]["ndcg@10_implicit"] == pytest.approx(0.69) and rows[1]["p50_ms"] == 50.0

    md = format_markdown(rows)
    assert md.splitlines()[2].startswith("| d768_r0_noexp")  # sorted by p95
    assert "★" in md and "$0.0000" in md

    pytest.importorskip("matplotlib")
    plot(rows, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 1000
