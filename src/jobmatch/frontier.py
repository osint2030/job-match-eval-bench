"""Quality vs latency/cost frontier: sweep embedding dimension, re-rank depth and query expansion.

Default grid is one-factor-at-a-time around a base configuration, which keeps the number of
configurations (and so the LLM judging and timing work) small. `full_grid` gives the complete
cross product. A configuration is Pareto-optimal if no other one has both higher-or-equal NDCG@10
and lower-or-equal p95 latency, with at least one strict.
"""

from __future__ import annotations

from dataclasses import dataclass

from jobmatch.embeddings import Embedder, TruncatedEmbedder
from jobmatch.pipeline import Pipeline
from jobmatch.query_expander import ExpanderLLM, FullPipeline
from jobmatch.reranker import CrossEncoder, RerankPipeline
from jobmatch.retrieval import BM25Pipeline, DensePipeline, HybridPipeline
from jobmatch.schemas import Job

DIMS = (768, 512, 256, 128)
DEPTHS = (0, 20, 50, 100)


@dataclass(frozen=True)
class FrontierConfig:
    dim: int
    rerank_depth: int
    expansion: bool

    @property
    def name(self) -> str:
        return f"d{self.dim}_r{self.rerank_depth}_{'exp' if self.expansion else 'noexp'}"


def default_grid(
    dims=DIMS, depths=DEPTHS, base_dim: int = 768, base_depth: int = 20
) -> list[FrontierConfig]:
    """One factor at a time around (base_dim, base_depth), plus expansion at a few depths."""
    grid: list[FrontierConfig] = []

    def add(c: FrontierConfig) -> None:
        if c not in grid:
            grid.append(c)

    for d in dims:
        add(FrontierConfig(d, base_depth, False))
    for r in depths:
        add(FrontierConfig(base_dim, r, False))
    for r in (min(depths), base_depth, max(depths)):
        add(FrontierConfig(base_dim, r, True))
    small = min(dims)
    add(FrontierConfig(small, min(depths), False))
    add(FrontierConfig(small, base_depth, True))
    return grid


def full_grid(dims=DIMS, depths=DEPTHS) -> list[FrontierConfig]:
    return [FrontierConfig(d, r, e) for d in dims for r in depths for e in (False, True)]


def pareto_front(points: list[tuple[float, float]]) -> list[bool]:
    """points are (latency, quality). True where no other point is at least as good on both
    axes (lower latency, higher quality) and strictly better on one."""
    flags = []
    for i, (lat, q) in enumerate(points):
        dominated = any(
            j != i and l2 <= lat and q2 >= q and (l2 < lat or q2 > q)
            for j, (l2, q2) in enumerate(points)
        )
        flags.append(not dominated)
    return flags


def build_config_pipelines(
    configs: list[FrontierConfig],
    jobs: list[Job],
    *,
    base_embedder: Embedder,
    cross_encoder: CrossEncoder | None,
    llm: ExpanderLLM | None,
    candidate_depth: int = 50,
) -> dict[str, Pipeline]:
    """One pipeline per configuration, sharing BM25, the model pass and per-dimension indexes."""
    if any(c.expansion for c in configs) and llm is None:
        raise ValueError("configurations with expansion need an LLM client")
    bm25 = BM25Pipeline(jobs)
    dense: dict[int, DensePipeline] = {}
    hybrid: dict[int, HybridPipeline] = {}
    pipelines: dict[str, Pipeline] = {}
    for c in configs:
        if c.dim not in dense:
            dense[c.dim] = DensePipeline(jobs, embedder=TruncatedEmbedder(base_embedder, c.dim))
            hybrid[c.dim] = HybridPipeline(
                jobs, depth=candidate_depth, bm25=bm25, dense=dense[c.dim]
            )
        ce = cross_encoder if c.rerank_depth > 0 else None
        if c.expansion:
            pipelines[c.name] = FullPipeline(
                jobs, cross_encoder=ce, rerank_depth=c.rerank_depth, llm=llm, hybrid=hybrid[c.dim]
            )
        else:
            pipelines[c.name] = RerankPipeline(
                jobs, cross_encoder=ce, rerank_depth=c.rerank_depth, hybrid=hybrid[c.dim]
            )
    return pipelines


def to_rows(configs: list[FrontierConfig], result: dict) -> list[dict]:
    """Flatten benchmark output into one row per configuration, with the Pareto flag."""
    rows = []
    for c in configs:
        e = result["pipelines"][c.name]
        lat = e["latency"]
        rows.append({
            "name": c.name, "dim": c.dim, "rerank_depth": c.rerank_depth, "expansion": c.expansion,
            "ndcg@10": e["all"]["ndcg@10"],
            "ndcg@10_explicit": e["explicit"]["ndcg@10"],
            "ndcg@10_implicit": e["implicit"]["ndcg@10"],
            "p50_ms": lat["total_ms"]["p50"], "p95_ms": lat["total_ms"]["p95"],
            "llm_p50_ms": (lat["llm_ms"] or {}).get("p50"),
            "cost_per_1k_usd": lat["cost_per_1k_queries_usd"],
            "tokens_per_query": lat["tokens_per_query"],
        })
    flags = pareto_front([(r["p95_ms"], r["ndcg@10"]) for r in rows])
    for r, f in zip(rows, flags, strict=True):
        r["pareto"] = f
    return rows


def format_markdown(rows: list[dict]) -> str:
    def cost(v):
        return "unknown" if v is None else f"${v:.4f}"

    header = (
        "| Configuration | dim | rerank depth | expansion | NDCG@10 | implicit | p50 ms | p95 ms "
        "| cost / 1k | Pareto |"
    )
    lines = [header, "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["p95_ms"]):
        lines.append(
            f"| {r['name']} | {r['dim']} | {r['rerank_depth']} | {'yes' if r['expansion'] else 'no'} "
            f"| {r['ndcg@10']:.3f} | {r['ndcg@10_implicit']:.3f} | {r['p50_ms']:.0f} "
            f"| {r['p95_ms']:.0f} | {cost(r['cost_per_1k_usd'])} | {'★' if r['pareto'] else ''} |"
        )
    return "\n".join(lines) + "\n"


def plot(rows: list[dict], path) -> None:
    """Scatter of NDCG@10 against p95 latency with the Pareto frontier drawn through its points."""
    import matplotlib  # optional dependency, imported lazily

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for r in rows:
        ax.scatter(r["p95_ms"], r["ndcg@10"], s=70 if r["pareto"] else 35,
                   c="#3b6df0" if r["pareto"] else "#9aa4b8", zorder=3)
        ax.annotate(r["name"], (r["p95_ms"], r["ndcg@10"]), fontsize=7, xytext=(4, 4),
                    textcoords="offset points")
    front = sorted((r["p95_ms"], r["ndcg@10"]) for r in rows if r["pareto"])
    if len(front) > 1:
        ax.step(*zip(*front, strict=True), where="post", c="#3b6df0", lw=1.2, zorder=2)
    ax.set_xscale("log")
    ax.set_xlabel("p95 latency per query (ms, log scale)")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Quality vs latency (blue = Pareto-optimal)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
