"""Run budgets and loop detection. All counters live in a plain dict so they are checkpointed with the graph state."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Budget:
    max_steps: int = 12  # model calls
    max_tokens: int = 60_000
    max_cost_usd: float = 0.25
    max_tool_errors: int = 4  # invalid or failing tool calls, cumulative
    max_calls_per_step: int = 4


def new_counters() -> dict[str, Any]:
    return {"steps": 0, "tokens": 0, "cost": 0.0, "tool_errors": 0, "seen": {}}


def exceeded(c: dict[str, Any], b: Budget) -> str | None:
    if c["steps"] >= b.max_steps:
        return f"step budget exhausted ({b.max_steps})"
    if c["tokens"] >= b.max_tokens:
        return f"token budget exhausted ({b.max_tokens})"
    if c["cost"] >= b.max_cost_usd:
        return f"cost budget exhausted (${b.max_cost_usd:.2f})"
    if c["tool_errors"] >= b.max_tool_errors:
        return f"too many invalid or failing tool calls ({b.max_tool_errors})"
    return None


def call_key(name: str, args: dict[str, Any]) -> str:
    return name + json.dumps(args, sort_keys=True, default=str)


def register_call(c: dict[str, Any], name: str, args: dict[str, Any]) -> int:
    """Counts identical calls. 1 is fine, 2 is a repeat (blocked with a hint), 3 or more is a loop (run aborted)."""
    key = call_key(name, args)
    c["seen"][key] = c["seen"].get(key, 0) + 1
    return c["seen"][key]
