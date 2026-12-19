"""Which actions need a human. Kept deliberately separate from the model: nothing the model or the customer writes
can change it, and the saved memory notes are never read here."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Policy:
    auto_refund_limit: float = 0.0  # refunds up to this amount skip approval; 0 means every refund is reviewed
    approval_tools: frozenset[str] = frozenset({"issue_refund"})

    def needs_approval(self, tool: str, args: dict[str, Any]) -> bool:
        if tool not in self.approval_tools:
            return False
        if tool == "issue_refund":
            try:
                return float(args.get("amount", 0)) > self.auto_refund_limit
            except (TypeError, ValueError):
                return True
        return True
