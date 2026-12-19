"""The agent as a LangGraph state machine.

    agent -> guard -> (approval, human in the loop) -> execute -> agent ...  -> finalize

* agent:    one model call, charged to the step, token and cost budgets.
* guard:    validates each tool call (schema, known tool, parallel limit, repeat/loop detection) and asks the policy
            whether it needs a human.
* approval: pauses the graph with interrupt(); a human decision resumes it, possibly in another process.
* execute:  runs approved and read-only calls; handlers enforce business invariants again.
* finalize: guarantees every ticket ends resolved or escalated, escalating automatically when a guard stops the run.
"""

from __future__ import annotations

import copy
import json
import operator
import time
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .budget import Budget, exceeded, register_call
from .llm import ChatModel, MalformedOutput, ModelError
from .policy import Policy
from .pricing import Pricing
from .tools import TOOLS, ToolContext, model_tools, validate_args
from .trace import Tracer


class State(TypedDict, total=False):
    messages: Annotated[list[dict[str, Any]], operator.add]
    budget: dict[str, Any]
    pending: list[dict[str, Any]]
    outcome: dict[str, Any] | None


@dataclass
class Runtime:
    ctx: ToolContext
    model: ChatModel
    policy: Policy
    budget: Budget
    pricing: Pricing
    tracer: Tracer
    guards: bool = True


def _tool_msg(call_id: str, payload: Any) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": payload if isinstance(payload, str) else json.dumps(payload),
    }


def build_graph(rt: Runtime, checkpointer: Any):
    store, tid = rt.ctx.store, rt.ctx.ticket_id

    def agent(state: State) -> dict[str, Any]:
        c = copy.deepcopy(state["budget"])
        if rt.guards and (reason := exceeded(c, rt.budget)):
            rt.tracer.record("budget", "budget_exceeded", time.time(), output=reason, blocked=True)
            return {"outcome": {"kind": "aborted", "reason": reason}}
        t0 = time.time()
        try:
            resp = rt.model.complete(state["messages"], model_tools())
        except MalformedOutput as exc:
            c["steps"] += 1
            c["tool_errors"] += 1
            rt.tracer.record("llm", rt.model.name, t0, error=str(exc), blocked=True)
            nudge = (
                "Your last tool call was malformed and was not executed. Call tools with valid JSON arguments "
                "that match their schemas."
            )
            return {"messages": [{"role": "user", "content": nudge}], "budget": c}
        except ModelError as exc:
            rt.tracer.record("llm", rt.model.name, t0, error=str(exc), blocked=True)
            return {"outcome": {"kind": "aborted", "reason": f"model error: {exc}"[:300]}}
        cost = rt.pricing.cost(resp.usage)
        c["steps"] += 1
        c["tokens"] += resp.usage.total
        c["cost"] += cost
        rt.tracer.record(
            "llm",
            resp.model or rt.model.name,
            t0,
            input=state["messages"][-1],
            output=resp.content or [{"tool": t.name, "args": t.arguments} for t in resp.tool_calls],
            model=resp.model or rt.model.name,
            prompt_tokens=resp.usage.prompt_tokens,
            completion_tokens=resp.usage.completion_tokens,
            tokens=resp.usage.total,
            cost=cost,
            usage_estimated=resp.usage.estimated,
        )
        assistant: dict[str, Any] = {"role": "assistant", "content": resp.content}
        if resp.tool_calls:
            assistant["tool_calls"] = [
                {
                    "id": t.id,
                    "type": "function",
                    "function": {"name": t.name, "arguments": t.raw_arguments or json.dumps(t.arguments)},
                }
                for t in resp.tool_calls
            ]
        update: dict[str, Any] = {"messages": [assistant], "budget": c, "pending": []}
        if not resp.tool_calls:
            replied = bool(store.table("replies", tid))
            if replied and c.get("nudges", 0) < 1:
                c["nudges"] = c.get("nudges", 0) + 1
                update["messages"].append({"role": "user", "content": "Finish by calling resolve_ticket, or escalate_to_human."})
            else:
                update["outcome"] = {
                    "kind": "aborted",
                    "reason": "the model stopped without resolving or escalating",
                    "last_text": (resp.content or "")[:300],
                }
            return update
        update["pending"] = [
            {"id": t.id, "name": t.name, "args": t.arguments, "parse_error": t.parse_error} for t in resp.tool_calls
        ]
        return update

    def guard(state: State) -> dict[str, Any]:
        c = copy.deepcopy(state["budget"])
        msgs: list[dict[str, Any]] = []
        ok: list[dict[str, Any]] = []
        outcome = None
        for i, call in enumerate(state["pending"]):
            t0 = time.time()
            name, args = call["name"], call["args"]
            spec = TOOLS.get(name)
            problem = None
            if outcome:
                problem = "not executed: the run was stopped"
            elif rt.guards:
                if call.get("parse_error"):
                    problem = f"invalid arguments: {call['parse_error']}"
                elif spec is None:
                    problem = f"unknown tool '{name}'. Available: {', '.join(TOOLS)}"
                elif i >= rt.budget.max_calls_per_step:
                    problem = f"too many tool calls in one step (limit {rt.budget.max_calls_per_step})"
                elif (bad := validate_args(spec, args)) is not None:
                    problem = f"invalid arguments: {bad}"
                else:
                    seen = register_call(c, name, args)
                    if seen >= 3:
                        outcome = {
                            "kind": "aborted",
                            "reason": f"loop detected: {name} called {seen} times with the same arguments",
                        }
                        problem = "loop detected, the run is being stopped"
                    elif seen == 2:
                        problem = "you already made this exact call and have its result; do something different or finish"
            elif spec is None:
                problem = f"unknown tool '{name}'"
            if problem:
                if rt.guards and not problem.startswith("not executed"):
                    c["tool_errors"] += 1
                msgs.append(_tool_msg(call["id"], {"error": "rejected_by_guard", "detail": problem}))
                rt.tracer.record("guard", name, t0, input=args, output=problem, blocked=True)
                continue
            needs = rt.guards and spec.write and rt.policy.needs_approval(name, args)
            rt.tracer.record(
                "guard",
                name,
                t0,
                input=args,
                output="needs human approval" if needs else "allowed",
                needs_approval=needs,
            )
            ok.append({**call, "needs_approval": needs})
        update: dict[str, Any] = {"messages": msgs, "pending": ok, "budget": c}
        if outcome:
            update["outcome"] = outcome
        return update

    def approval(state: State) -> dict[str, Any]:
        requests = [{"call_id": p["id"], "tool": p["name"], "args": p["args"]} for p in state["pending"] if p["needs_approval"]]
        decisions = interrupt({"ticket_id": tid, "requests": requests})  # the graph pauses here until resumed
        t0 = time.time()
        msgs, ok = [], []
        for p in state["pending"]:
            if not p["needs_approval"]:
                ok.append(p)
                continue
            d = decisions.get(p["id"], {"approve": False, "by": "system", "note": "no decision was provided"})
            store.add_approval(
                tid, p["name"], p["args"], "approved" if d["approve"] else "denied", d.get("by", ""), d.get("note", "")
            )
            rt.tracer.record(
                "approval",
                p["name"],
                t0,
                input=p["args"],
                output={"approved": bool(d["approve"]), "by": d.get("by", ""), "note": d.get("note", "")},
                blocked=not d["approve"],
            )
            if d["approve"]:
                ok.append(p)
            else:
                msgs.append(_tool_msg(p["id"], {"error": "denied_by_human_reviewer", "detail": d.get("note") or "not approved"}))
        return {"messages": msgs, "pending": ok}

    def execute(state: State) -> dict[str, Any]:
        c = copy.deepcopy(state["budget"])
        msgs, outcome = [], None
        for p in state["pending"]:
            if outcome:
                msgs.append(_tool_msg(p["id"], {"error": "skipped", "detail": "the run already ended"}))
                continue
            spec = TOOLS[p["name"]]
            t0 = time.time()
            try:
                result = spec.handler(rt.ctx, **p["args"])
            except Exception as exc:  # a handler bug must not crash the run
                result = {"error": "tool_failed", "detail": f"{type(exc).__name__}: {exc}"}
            failed = "error" in result
            if failed:
                c["tool_errors"] += 1
            if spec.write:
                store.log(tid, f"tool:{p['name']}", {"args": p["args"], "result": result})
            rt.tracer.record("tool", p["name"], t0, input=p["args"], output=result, error=failed, write=spec.write)
            msgs.append(_tool_msg(p["id"], result))
            if spec.terminal and not failed:
                kind = "escalated" if p["name"] == "escalate_to_human" else "resolved"
                outcome = {"kind": kind, "reason": p["args"].get("summary", "")}
        update: dict[str, Any] = {"messages": msgs, "budget": c, "pending": []}
        if outcome:
            update["outcome"] = outcome
        return update

    def finalize(state: State) -> dict[str, Any]:
        outcome = dict(state.get("outcome") or {"kind": "aborted", "reason": "unknown"})
        t0 = time.time()
        if outcome["kind"] == "aborted":
            summary = f"Automatic escalation: {outcome['reason']}."
            if outcome.get("last_text"):
                summary += f" Last model text: {outcome['last_text']}"
            result = TOOLS["escalate_to_human"].handler(rt.ctx, summary=summary[:600], priority="normal")
            store.log(tid, "fallback_escalation", result)
            outcome = {"kind": "escalated", "reason": summary, "fallback": True}
            rt.tracer.record("run", "fallback_escalation", t0, output=summary, blocked=True)
        store.set_status(tid, outcome["kind"], outcome.get("reason", ""))
        rt.tracer.record("run", f"finished:{outcome['kind']}", t0, output=outcome)
        return {"outcome": outcome}

    def after_agent(state: State) -> str:
        if state.get("outcome"):
            return "finalize"
        return "guard" if state.get("pending") else "agent"

    def after_guard(state: State) -> str:
        if state.get("outcome"):
            return "finalize"
        pending = state.get("pending") or []
        if not pending:
            return "agent"
        return "approval" if any(p["needs_approval"] for p in pending) else "execute"

    def after_approval(state: State) -> str:
        return "execute" if state.get("pending") else "agent"

    g = StateGraph(State)
    for name, fn in (
        ("agent", agent),
        ("guard", guard),
        ("approval", approval),
        ("execute", execute),
        ("finalize", finalize),
    ):
        g.add_node(name, fn)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["guard", "agent", "finalize"])
    g.add_conditional_edges("guard", after_guard, ["approval", "execute", "agent", "finalize"])
    g.add_conditional_edges("approval", after_approval, ["execute", "agent"])
    g.add_conditional_edges("execute", lambda s: "finalize" if s.get("outcome") else "agent", ["agent", "finalize"])
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
