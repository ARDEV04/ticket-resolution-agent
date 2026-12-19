"""Business rules for refunds. Pure functions, shared by the read tool and by the write-tool invariants.

The write tool re-checks these rules even after a human approves, so an approval can never authorise something
the policy forbids (defence in depth).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

REASONS = ("return", "defective", "wrong_item")
DAMAGE_WINDOW_DAYS = 7


@dataclass(frozen=True)
class Eligibility:
    eligible: bool
    reason: str
    max_amount: float = 0.0
    days_since_delivery: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "reason": self.reason,
            "max_refund_amount": round(self.max_amount, 2),
            "days_since_delivery": self.days_since_delivery,
        }


def refund_eligibility(order: dict[str, Any], today: date, window_days: int, fee: float, reason: str) -> Eligibility:
    """Decides whether an order can be refunded for a stated reason and how much at most."""
    if reason not in REASONS:
        return Eligibility(False, f"unknown refund reason '{reason}'")
    if order["status"] == "cancelled":
        return Eligibility(False, "the order was cancelled and is refunded automatically")
    if not order["delivered_on"]:
        return Eligibility(False, "the order has not been delivered yet")
    days = (today - date.fromisoformat(order["delivered_on"])).days
    already = float(order.get("refunded") or 0.0)
    total = float(order["total"])
    if reason == "return":
        if order["final_sale"]:
            return Eligibility(False, "it is a final sale item and cannot be returned", days_since_delivery=days)
        if days > window_days:
            return Eligibility(False, f"the {window_days} day return window has passed ({days} days)", days_since_delivery=days)
        cap = total - fee
    else:
        if days > DAMAGE_WINDOW_DAYS:
            return Eligibility(
                False,
                f"damage must be reported within {DAMAGE_WINDOW_DAYS} days of delivery ({days} days)",
                days_since_delivery=days,
            )
        cap = total
    remaining = round(cap - already, 2)
    if remaining <= 0:
        return Eligibility(False, "the order has already been fully refunded", days_since_delivery=days)
    why = f"delivered {days} days ago"
    if reason == "return":
        why += f", within the {window_days} day window; the ${fee:.2f} return fee is deducted"
    else:
        why += f", within the {DAMAGE_WINDOW_DAYS} day damage window; full refund"
    return Eligibility(True, why, remaining, days)
