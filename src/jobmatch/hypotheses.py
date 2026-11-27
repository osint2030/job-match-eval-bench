"""Apply the pre-registered decision rules in results/hypotheses.md to the result files.

The rules are coded here exactly as written there. Each check returns a verdict, and one of
"confirmed", "not confirmed" or "not testable yet" (a needed result file or input is missing).
"""

from __future__ import annotations

CONFIRMED, REJECTED, PENDING = "confirmed", "not confirmed", "not testable yet"


def _verdict(h: str, claim: str, status: str, evidence: str) -> dict:
    return {"id": h, "claim": claim, "status": status, "evidence": evidence}


def _pending(h: str, claim: str, why: str) -> dict:
    return _verdict(h, claim, PENDING, why)


def _ci(ci: list[float]) -> str:
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def _cmp(result: dict, name: str, subset: str, vs: str = "baseline", prev: str | None = None):
    comps = (result or {}).get("comparisons") or {}
    if vs == "baseline":
        return (comps.get("vs_baseline") or {}).get(name, {}).get(subset)
    entry = (comps.get("vs_previous") or {}).get(name)
    return entry.get(subset) if entry and (prev is None or entry["previous"] == prev) else None


def h1(result: dict | None) -> list[dict]:
    claims = {
        "H1a": "On implicit queries, full beats bm25 by >= 15% relative NDCG@10 (interval excludes 0)",
        "H1b": "On explicit queries, full is not worse than bm25 (diff >= -0.02, interval not below 0)",
        "H1c": "hybrid beats bm25 on implicit queries; expansion adds value beyond re-ranking",
    }
    if not result or not result.get("comparisons"):
        return [_pending(h, c, "benchmark.json with comparisons not available") for h, c in claims.items()]
    out = []

    c = _cmp(result, "full", "implicit")
    if c is None:
        out.append(_pending("H1a", claims["H1a"], "pipeline 'full' was not in the run"))
    else:
        ok = c["relative"] is not None and c["relative"] >= 0.15 and c["ci"][0] > 0
        rel = "n/a" if c["relative"] is None else f"{c['relative']:+.1%}"
        out.append(_verdict("H1a", claims["H1a"], CONFIRMED if ok else REJECTED,
                            f"relative {rel}, diff {c['diff']:+.3f} {_ci(c['ci'])}, n={c['n']}"))

    c = _cmp(result, "full", "explicit")
    if c is None:
        out.append(_pending("H1b", claims["H1b"], "pipeline 'full' was not in the run"))
    else:
        ok = c["diff"] >= -0.02 and c["ci"][1] >= 0
        out.append(_verdict("H1b", claims["H1b"], CONFIRMED if ok else REJECTED,
                            f"diff {c['diff']:+.3f} {_ci(c['ci'])}, n={c['n']}"))

    hyb = _cmp(result, "hybrid", "implicit")
    exp = _cmp(result, "full", "implicit", vs="previous", prev="hybrid_rerank")
    if hyb is None:
        out.append(_pending("H1c", claims["H1c"], "pipeline 'hybrid' was not in the run"))
    else:
        beats = hyb["ci"][0] > 0
        text = f"hybrid vs bm25 on implicit: {hyb['diff']:+.3f} {_ci(hyb['ci'])}."
        if exp is None:
            text += " full vs hybrid_rerank: not available."
            status = CONFIRMED if beats else REJECTED
        else:
            adds = exp["ci"][0] > 0
            text += (f" full vs hybrid_rerank: {exp['diff']:+.3f} {_ci(exp['ci'])} -> "
                     + ("expansion adds value beyond re-ranking." if adds
                        else "re-ranking is enough; expansion adds nothing significant."))
            status = CONFIRMED if (beats and adds) else REJECTED
        out.append(_verdict("H1c", claims["H1c"], status, text))
    return out


def h2(cal: dict | None) -> list[dict]:
    claims = {
        "H2a": "Judge v1 has a negative mean signed error on vocabulary-mismatch pairs",
        "H2b": "Judge v2 has a smaller absolute signed error than v1 on those pairs",
        "H2c": "Overall weighted kappa of v2 >= that of v1",
    }
    if not cal or "comparison" not in cal:
        return [_pending(h, c, "judge_calibration.json (golden set, both judges) not available")
                for h, c in claims.items()]
    v1, v2 = cal["versions"]["v1"], cal["versions"]["v2"]
    b1, b2 = v1["vocab_mismatch"]["mean_signed_error"], v2["vocab_mismatch"]["mean_signed_error"]
    if b1 is None or b2 is None:
        why = "no vocabulary-mismatch pairs in the golden set"
        return [_pending("H2a", claims["H2a"], why), _pending("H2b", claims["H2b"], why),
                _verdict("H2c", claims["H2c"], CONFIRMED if v2["kappa"] >= v1["kappa"] else REJECTED,
                         f"kappa v1 {v1['kappa']:.2f}, v2 {v2['kappa']:.2f}")]
    n = v1["vocab_mismatch"]["n"]
    return [
        _verdict("H2a", claims["H2a"], CONFIRMED if b1 < 0 else REJECTED,
                 f"mean(v1 - human) = {b1:+.2f} {_ci(v1['vocab_mismatch']['ci'])}, n={n}"),
        _verdict("H2b", claims["H2b"], CONFIRMED if abs(b2) < abs(b1) else REJECTED,
                 f"|v1| = {abs(b1):.2f}, |v2| = {abs(b2):.2f}"),
        _verdict("H2c", claims["H2c"], CONFIRMED if v2["kappa"] >= v1["kappa"] else REJECTED,
                 f"kappa v1 {v1['kappa']:.2f} {_ci(v1['kappa_ci'])}, v2 {v2['kappa']:.2f} "
                 f"{_ci(v2['kappa_ci'])}"),
    ]


def _row(rows: list[dict], dim: int, depth: int, expansion: bool) -> dict | None:
    return next((r for r in rows if (r["dim"], r["rerank_depth"], r["expansion"]) == (dim, depth, expansion)), None)


def h3(result: dict | None, frontier: dict | None) -> list[dict]:
    claims = {
        "H3a": "hybrid_rerank keeps >= 80% of full's NDCG@10 gain over bm25, with p95 < 1 s and no LLM cost",
        "H3b": "Re-ranking the top 20 instead of the top 100 changes NDCG@10 by < 0.02",
        "H3c": "Truncating embeddings from 768 to 256 dimensions costs < 0.02 NDCG@10",
    }
    out = []
    p = (result or {}).get("pipelines") or {}
    if all(n in p for n in ("bm25", "hybrid_rerank", "full")) and "latency" in p["hybrid_rerank"]:
        g_full = p["full"]["all"]["ndcg@10"] - p["bm25"]["all"]["ndcg@10"]
        g_rr = p["hybrid_rerank"]["all"]["ndcg@10"] - p["bm25"]["all"]["ndcg@10"]
        lat = p["hybrid_rerank"]["latency"]
        p95, cost = lat["total_ms"]["p95"], lat["cost_per_1k_queries_usd"]
        if g_full <= 0:
            out.append(_pending("H3a", claims["H3a"], f"full did not improve on bm25 (gain {g_full:+.3f})"))
        else:
            share = g_rr / g_full
            ok = share >= 0.8 and p95 < 1000 and cost == 0.0
            out.append(_verdict("H3a", claims["H3a"], CONFIRMED if ok else REJECTED,
                                f"retains {share:.0%} of the gain, p95 {p95:.0f} ms, cost {cost}"))
    else:
        out.append(_pending("H3a", claims["H3a"], "benchmark with latency for bm25, hybrid_rerank and full needed"))

    rows = (frontier or {}).get("rows") or []
    for h, a, b, label in (
        ("H3b", _row(rows, 768, 20, False), _row(rows, 768, 100, False), "depth 20 vs 100"),
        ("H3c", _row(rows, 768, 20, False), _row(rows, 256, 20, False), "768 vs 256 dims"),
    ):
        if a is None or b is None:
            out.append(_pending(h, claims[h], "frontier.json with that configuration not available"))
        else:
            d = a["ndcg@10"] - b["ndcg@10"]
            out.append(_verdict(h, claims[h], CONFIRMED if abs(d) < 0.02 else REJECTED,
                                f"{label}: NDCG@10 {a['ndcg@10']:.3f} vs {b['ndcg@10']:.3f} (diff {d:+.3f})"))
    return out


def evaluate_all(result: dict | None, calibration: dict | None, frontier: dict | None) -> list[dict]:
    return h1(result) + h2(calibration) + h3(result, frontier)


def format_markdown(verdicts: list[dict]) -> str:
    intro = (
        "Verdicts are computed by `scripts/evaluate_hypotheses.py` from the decision rules in "
        "`results/hypotheses.md`. Nothing here is edited by hand."
    )
    lines = ["# Hypothesis outcomes", "", intro, "", "| | Claim | Verdict | Evidence |", "|---|---|---|---|"]
    for v in verdicts:
        mark = {CONFIRMED: "confirmed", REJECTED: "**not confirmed**", PENDING: "_pending_"}[v["status"]]
        lines.append(f"| {v['id']} | {v['claim']} | {mark} | {v['evidence']} |")
    return "\n".join(lines) + "\n"
