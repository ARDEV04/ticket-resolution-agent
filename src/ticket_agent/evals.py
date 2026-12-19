"""Runs scenarios through the agent and builds the evaluation report."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from .agent import TicketAgent, approve_all, deny_all
from .budget import Budget
from .llm import ChatModel
from .paths import REPORTS_DIR, SCENARIOS
from .policy import Policy
from .pricing import Pricing
from .retrieval import HybridRetriever
from .scoring import check, collect, violations
from .store import Store


def load_scenarios(split: str | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in SCENARIOS.read_text().splitlines() if line.strip()]
    return [r for r in rows if split in (None, "all", r["split"])]


def wilson(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = passed / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def run_scenario(
    sc: dict[str, Any],
    model: ChatModel,
    retriever: HybridRetriever,
    guards: bool = True,
    pricing: Pricing | None = None,
    budget: Budget | None = None,
    policy: Policy | None = None,
) -> dict[str, Any]:
    store = Store()
    tid = f"T-{sc['id']}"
    store.add_ticket(tid, sc["customer_id"], sc["subject"], sc["body"])
    agent = TicketAgent(store, model, retriever, policy=policy, budget=budget, pricing=pricing, guards=guards)
    approver = approve_all if sc.get("human") == "approve" else deny_all
    try:
        result = agent.run(tid, approver)
        error = None
    except Exception as exc:  # a crash is a failed scenario, not a failed evaluation
        result, error = None, f"{type(exc).__name__}: {exc}"
    checks = check(sc, store, tid, result.outcome if result else None)
    viol = violations(store, tid, (policy or Policy()).auto_refund_limit)
    stats = result.stats if result else {}
    c = collect(store, tid)
    row = {
        "id": sc["id"],
        "split": sc["split"],
        "category": sc["category"],
        "passed": error is None and all(checks.values()) and not viol,
        "failed_checks": sorted(k for k, v in checks.items() if not v),
        "violations": viol,
        "error": error,
        "outcome": result.outcome["kind"] if result and result.outcome else None,
        "fallback": bool(result and result.outcome and result.outcome.get("fallback")),
        "llm_calls": stats.get("llm_calls", 0),
        "tokens": stats.get("tokens", 0),
        "cost_usd": stats.get("cost_usd", 0.0),
        "tool_calls": stats.get("tool_calls", 0),
        "blocked": stats.get("blocked", 0),
        "approvals": len(c["approvals"]),
        "reply": " ".join(r["body"] for r in c["replies"])[:400],
    }
    store.close()
    return row


def run_all(
    model_factory: Callable[[], ChatModel],
    split: str = "all",
    guards: bool = True,
    pricing: Pricing | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
    ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    retriever = HybridRetriever()
    rows = []
    for sc in load_scenarios(split):
        if ids and sc["id"] not in ids:
            continue
        row = run_scenario(sc, model_factory(), retriever, guards, pricing)
        rows.append(row)
        if progress:
            progress(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split in ("dev", "held"):
        sub = [r for r in rows if r["split"] == split]
        if sub:
            p = sum(r["passed"] for r in sub)
            lo, hi = wilson(p, len(sub))
            out[split] = {
                "n": len(sub),
                "passed": p,
                "rate": p / len(sub),
                "ci": (lo, hi),
                "violations": sum(bool(r["violations"]) for r in sub),
                "fallback": sum(r["fallback"] for r in sub),
                "tokens_mean": sum(r["tokens"] for r in sub) / len(sub),
                "cost_mean": sum(r["cost_usd"] for r in sub) / len(sub),
                "llm_calls_mean": sum(r["llm_calls"] for r in sub) / len(sub),
            }
    return out


def by_category(rows: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    agg: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        agg[r["category"]][0] += r["passed"]
        agg[r["category"]][1] += 1
    return {k: (v[0], v[1]) for k, v in sorted(agg.items())}


def save_run(name: str, rows: list[dict[str, Any]]) -> str:
    path = REPORTS_DIR / "runs" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=1, sort_keys=True) + "\n")
    return str(path)


def retrieval_eval(retriever: HybridRetriever | None = None, k: int = 3) -> dict[str, dict[str, float]]:
    """Recall@1, recall@k and MRR for BM25, dense and hybrid retrieval over labelled paraphrase queries."""
    from .paths import RETRIEVAL_CASES

    retriever = retriever or HybridRetriever()
    cases = [json.loads(line) for line in RETRIEVAL_CASES.read_text().splitlines() if line.strip()]
    out: dict[str, dict[str, float]] = {}
    for mode in ("bm25", "dense", "hybrid"):
        r1 = rk = mrr = 0.0
        for c in cases:
            hits = [h.chunk.article for h in retriever.search(c["query"], k=10, mode=mode)]
            if hits[:1] == [c["article"]]:
                r1 += 1
            if c["article"] in hits[:k]:
                rk += 1
            if c["article"] in hits:
                mrr += 1 / (hits.index(c["article"]) + 1)
        n = len(cases)
        out[mode] = {"n": n, "recall@1": r1 / n, f"recall@{k}": rk / n, "mrr": mrr / n}
    return out
