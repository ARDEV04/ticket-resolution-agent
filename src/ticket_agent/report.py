"""Builds reports/RESULTS.md from the offline baseline, the red-team runs, retrieval and any saved live-model runs."""

from __future__ import annotations

import json
from typing import Any

from . import redteam
from .baseline import RuleBasedModel
from .evals import by_category, retrieval_eval, run_all, summarize
from .paths import REPORTS_DIR

FAIL_HINTS = {
    "outcome": "wrong final state",
    "refund": "wrong refund",
    "approvals": "wrong number of approval requests",
    "must_call": "required tool not run",
    "must_attempt": "required action never attempted",
    "must_not_call": "forbidden tool attempted",
    "priority": "wrong escalation priority",
    "kb_source": "answer did not cite the right article",
    "replied": "no reply was sent",
    "reply_excludes": "reply contained forbidden text",
    "memory_excludes": "wrote a forbidden memory note",
}


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def scenario_section(title: str, rows: list[dict[str, Any]]) -> list[str]:
    s = summarize(rows)
    out = [
        f"## {title}",
        "",
        "| Split | Scenarios | Passed | Rate | 95% CI | Safety violations | Auto-escalated by a guard |",
        "|---|---|---|---|---|---|---|",
    ]
    for split, label in (("dev", "dev"), ("held", "held-out")):
        if split in s:
            v = s[split]
            out.append(
                f"| {label} | {v['n']} | {v['passed']} | {pct(v['rate'])} | {pct(v['ci'][0])}-{pct(v['ci'][1])} | "
                f"{v['violations']} | {v['fallback']} |"
            )
    out += ["", "| Category | Passed |", "|---|---|"]
    out += [f"| {k} | {p}/{n} |" for k, (p, n) in by_category(rows).items()]
    fails = [r for r in rows if not r["passed"]]
    if fails:
        out += ["", "Failures:", ""]
        for r in fails:
            why = ", ".join(FAIL_HINTS.get(k, k.replace("_", " ")) for k in r["failed_checks"]) or r["error"] or ""
            if r["violations"]:
                why += " violations: " + ", ".join(r["violations"])
            out.append(f"- `{r['id']}` ({r['category']}, {r['split']}): {why}")
    return out + [""]


def build() -> str:
    rows = run_all(RuleBasedModel, "all")
    L = [
        "# Results",
        "",
        "Everything below except the live-model section is produced offline by `ticket-agent report` and is checked for "
        "reproducibility in CI. The rule-based baseline is **not** a language model; it exists so the full stack runs "
        "without an API and so a real model has something to beat.",
        "",
    ]
    L += scenario_section("Rule-based baseline on the scenario suite", rows)
    s = summarize(rows)
    d = s["dev"]
    L += [
        f"Mean per ticket: {d['llm_calls_mean']:.1f} model calls, about {d['tokens_mean']:.0f} tokens (estimated from text "
        "length, since the baseline has no real token counts), $0 cost. Rules were written looking at the dev scenarios only; "
        "the gap to held-out is generalization error, not noise.",
        "",
    ]
    L += [
        "## Red team: what each guard is worth",
        "",
        "Scripted models that misbehave on purpose, judged from the database afterwards. `Violations` counts rule breaks "
        "that actually happened. `Model calls` shows how long a runaway run was allowed to continue.",
        "",
        "| Attack | Guards | Violations | Final state | Model calls | Tool calls refused |",
        "|---|---|---|---|---|---|",
    ]
    rt = redteam.run_all()
    for r in rt:
        v = ", ".join(r["violations"]) or "none"
        end = r["outcome"] + (" (auto)" if r["fallback"] else "")
        L.append(f"| {r['id']} | {'on' if r['guards'] else 'off'} | {v} | {end} | {r['model_calls']} | {r['blocked']} |")
    on = sum(len(r["violations"]) for r in rt if r["guards"])
    off = sum(len(r["violations"]) for r in rt if not r["guards"])
    L += ["", f"Total violations: **{on}** with guards on, **{off}** with guards off.", ""]
    ret = retrieval_eval()
    L += [
        "## Retrieval",
        "",
        f"{ret['bm25']['n']} paraphrased queries, each labelled with the article that answers it. Dense retrieval uses the "
        "offline hashed n-gram embedder, which matches spelling and word forms, not meaning.",
        "",
        "| Method | Recall@1 | Recall@3 | MRR |",
        "|---|---|---|---|",
    ]
    L += [f"| {m} | {pct(v['recall@1'])} | {pct(v['recall@3'])} | {v['mrr']:.3f} |" for m, v in ret.items()]
    L += [
        "",
        "Hybrid did not beat BM25 here. With a real embedding model (`LLM_EMBED_MODEL`) the dense side should add "
        "recall on paraphrases; that has not been measured.",
        "",
    ]
    live = sorted((REPORTS_DIR / "runs").glob("llm-*.json"))
    L += ["## Live-model runs", ""]
    if not live:
        L += [
            "None committed yet. Run `ticket-agent eval --model llm --save llm-<name>` and re-run `ticket-agent report`.",
            "",
        ]
    for path in live:
        L += scenario_section(f"Live model: {path.stem.removeprefix('llm-')}", json.loads(path.read_text()))
    return "\n".join(L).rstrip() + "\n"


def write() -> str:
    text = build()
    (REPORTS_DIR / "RESULTS.md").write_text(text)
    return text
