"""Runs the graph for one ticket at a time and handles the human approval pause."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .budget import Budget, new_counters
from .graph import Runtime, build_graph
from .llm import ChatModel
from .policy import Policy
from .pricing import Pricing
from .prompts import SYSTEM_PROMPT, ticket_message
from .retrieval import HybridRetriever
from .store import Store
from .tools import ToolContext
from .trace import Tracer, summarize

Decisions = dict[str, dict[str, Any]]
Approver = Callable[[list[dict[str, Any]]], Decisions]


def approve_all(requests: list[dict[str, Any]]) -> Decisions:
    return {r["call_id"]: {"approve": True, "by": "auto-approver", "note": ""} for r in requests}


def deny_all(requests: list[dict[str, Any]]) -> Decisions:
    return {r["call_id"]: {"approve": False, "by": "auto-denier", "note": "denied by policy in this run"} for r in requests}


@dataclass
class RunResult:
    ticket_id: str
    status: str  # "done" or "awaiting_approval"
    outcome: dict[str, Any] | None = None
    requests: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


class TicketAgent:
    def __init__(
        self,
        store: Store,
        model: ChatModel,
        retriever: HybridRetriever | None = None,
        policy: Policy | None = None,
        budget: Budget | None = None,
        pricing: Pricing | None = None,
        checkpoint_path: str = ":memory:",
        guards: bool = True,
    ):
        self.store, self.model = store, model
        self.retriever = retriever or HybridRetriever()
        self.policy, self.budget = policy or Policy(), budget or Budget()
        self.pricing = pricing or Pricing.from_env()
        self.guards = guards
        self.saver = SqliteSaver(sqlite3.connect(checkpoint_path, check_same_thread=False))
        self._graphs: dict[str, Any] = {}

    def _graph(self, ticket_id: str):
        if ticket_id not in self._graphs:
            ticket = self.store.ticket(ticket_id)
            if ticket is None:
                raise KeyError(f"unknown ticket {ticket_id}")
            ctx = ToolContext(self.store, self.retriever, ticket_id, ticket["customer_id"], enforce=self.guards)
            rt = Runtime(ctx, self.model, self.policy, self.budget, self.pricing, Tracer(self.store, ticket_id), self.guards)
            self._graphs[ticket_id] = build_graph(rt, self.saver)
        return self._graphs[ticket_id]

    @staticmethod
    def _config(ticket_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": ticket_id}, "recursion_limit": 120}

    def _result(self, ticket_id: str) -> RunResult:
        graph, cfg = self._graph(ticket_id), self._config(ticket_id)
        snap = graph.get_state(cfg)
        stats = summarize(self.store.spans(ticket_id))
        interrupts = [i for t in snap.tasks for i in t.interrupts]
        if snap.next and interrupts:
            return RunResult(ticket_id, "awaiting_approval", None, interrupts[0].value["requests"], stats)
        return RunResult(ticket_id, "done", snap.values.get("outcome"), [], stats)

    def start(self, ticket_id: str) -> RunResult:
        ticket = self.store.ticket(ticket_id)
        if ticket is None:
            raise KeyError(f"unknown ticket {ticket_id}")
        state = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ticket_message(ticket_id, ticket["subject"], ticket["body"])},
            ],
            "budget": new_counters(),
            "pending": [],
            "outcome": None,
        }
        self._graph(ticket_id).invoke(state, self._config(ticket_id))
        return self._result(ticket_id)

    def resume(self, ticket_id: str, decisions: Decisions) -> RunResult:
        self._graph(ticket_id).invoke(Command(resume=decisions), self._config(ticket_id))
        return self._result(ticket_id)

    def run(self, ticket_id: str, approver: Approver = deny_all, max_pauses: int = 5) -> RunResult:
        result = self.start(ticket_id)
        pauses = 0
        while result.status == "awaiting_approval":
            pauses += 1
            if pauses > max_pauses:
                raise RuntimeError("too many approval pauses")
            result = self.resume(ticket_id, approver(result.requests))
        return result
