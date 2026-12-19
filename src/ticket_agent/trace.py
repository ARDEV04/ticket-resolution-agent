"""Run traces: every model call, guard decision, approval and tool call is a span stored with the ticket.

Spans render to a self-contained HTML timeline and can be exported to Langfuse when its keys are configured.
"""

from __future__ import annotations

import html
import json
import os
import time
from typing import Any

from .store import Store

KIND_COLORS = {
    "llm": "#3b6fd4",
    "tool": "#2f9e6a",
    "guard": "#d98a1c",
    "approval": "#8a5bd1",
    "budget": "#c0392b",
    "run": "#555555",
}


class Tracer:
    def __init__(self, store: Store, ticket_id: str):
        self.store, self.ticket_id = store, ticket_id

    def record(self, kind: str, name: str, started: float, input: Any = None, output: Any = None, **meta: Any) -> None:
        span = {
            "kind": kind,
            "name": name,
            "start": started,
            "end": time.time(),
            "input": input,
            "output": output,
            **meta,
        }
        self.store.add_span(self.ticket_id, span)


def summarize(spans: list[dict[str, Any]]) -> dict[str, Any]:
    llm = [s for s in spans if s["kind"] == "llm"]
    return {
        "llm_calls": len(llm),
        "tokens": sum(s.get("tokens", 0) for s in llm),
        "cost_usd": round(sum(s.get("cost", 0.0) for s in llm), 6),
        "tool_calls": sum(1 for s in spans if s["kind"] == "tool"),
        "blocked": sum(1 for s in spans if s["kind"] in {"guard", "approval"} and s.get("blocked"))
        + sum(1 for s in spans if s["kind"] == "tool" and s.get("error")),
        "approvals": sum(1 for s in spans if s["kind"] == "approval"),
        "seconds": round(spans[-1]["end"] - spans[0]["start"], 3) if spans else 0.0,
    }


def _fmt(value: Any) -> str:
    return html.escape(json.dumps(value, indent=1, default=str) if not isinstance(value, str) else value)


def render_html(ticket_id: str, spans: list[dict[str, Any]], title: str = "") -> str:
    total = summarize(spans)
    t0 = spans[0]["start"] if spans else 0.0
    span_total = max((spans[-1]["end"] - t0) if spans else 0.0, 1e-6)
    rows = []
    for i, s in enumerate(spans, 1):
        left = (s["start"] - t0) / span_total * 100
        width = max((s["end"] - s["start"]) / span_total * 100, 0.6)
        color = KIND_COLORS.get(s["kind"], "#777")
        flag = " blocked" if s.get("blocked") or s.get("error") else ""
        detail = {k: v for k, v in s.items() if k not in {"kind", "name", "start", "end"} and v not in (None, "")}
        rows.append(
            f'<details class="row{flag}"><summary><span class="n">{i}</span>'
            f'<span class="kind" style="background:{color}">{html.escape(s["kind"])}</span>'
            f'<span class="name">{html.escape(s["name"])}</span>'
            f'<span class="bar"><i style="left:{left:.2f}%;width:{width:.2f}%;background:{color}"></i></span>'
            f'<span class="ms">{(s["end"] - s["start"]) * 1000:.0f} ms</span></summary>'
            f"<pre>{_fmt(detail)}</pre></details>"
        )
    stats = " &middot; ".join(f"{k.replace('_', ' ')} <b>{v}</b>" for k, v in total.items())
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Trace {html.escape(ticket_id)}</title>
<style>
body{{font:14px/1.45 system-ui,sans-serif;margin:24px;color:#1b1b1b;max-width:1100px}}
h1{{font-size:20px;margin:0 0 4px}} .stats{{color:#444;margin-bottom:16px}}
.row{{border-bottom:1px solid #e5e5e5}} .row.blocked{{background:#fff5f2}}
summary{{display:grid;grid-template-columns:28px 78px 220px 1fr 70px;gap:8px;align-items:center;padding:6px 0;cursor:pointer}}
.kind{{color:#fff;border-radius:4px;padding:1px 6px;font-size:12px;text-align:center}}
.bar{{position:relative;height:10px;background:#f0f0f0;border-radius:3px}} .bar i{{position:absolute;top:0;bottom:0;border-radius:3px}}
.ms{{text-align:right;color:#555}} .n{{color:#888}} pre{{background:#f7f7f7;padding:10px;overflow:auto;margin:0 0 8px}}
</style><h1>Ticket {html.escape(ticket_id)} {html.escape(title)}</h1><div class="stats">{stats}</div>
{"".join(rows)}</html>"""


def export_to_langfuse(ticket_id: str, spans: list[dict[str, Any]], client: Any = None) -> int:
    """Sends the spans to Langfuse. Returns how many were sent, or 0 when Langfuse is not configured.

    Uses LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST from the environment unless a client is passed.
    """
    if client is None:
        if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
            return 0
        from langfuse import Langfuse

        client = Langfuse()
    as_type = {
        "llm": "generation",
        "tool": "tool",
        "guard": "guardrail",
        "approval": "span",
        "budget": "guardrail",
        "run": "agent",
    }
    root = client.start_observation(name=f"ticket {ticket_id}", as_type="agent", metadata={"ticket_id": ticket_id})
    sent = 0
    for s in spans:
        kwargs: dict[str, Any] = {
            "name": s["name"],
            "as_type": as_type.get(s["kind"], "span"),
            "input": s.get("input"),
            "output": s.get("output"),
            "metadata": {"kind": s["kind"], "blocked": bool(s.get("blocked"))},
        }
        if s["kind"] == "llm":
            kwargs["model"] = s.get("model")
            kwargs["usage_details"] = {"input": s.get("prompt_tokens", 0), "output": s.get("completion_tokens", 0)}
            kwargs["cost_details"] = {"total": float(s.get("cost", 0.0))}
        child = root.start_observation(**kwargs)
        child.end()
        sent += 1
    root.end()
    client.flush()
    return sent
