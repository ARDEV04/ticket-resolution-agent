"""A deterministic, rule-based stand-in for a language model.

It is NOT an LLM. It reads the same messages and emits the same tool calls a real model would, using keyword rules, so
the whole stack (graph, guards, approvals, evaluation, traces) can be run and tested offline and in CI, and so a real
model has a baseline to beat. Its keyword rules were written while looking at the dev scenarios only.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .llm import ModelResponse, ToolCall, Usage, call, estimate_tokens
from .retrieval import tokenize

ORDER = re.compile(r"LC-\d{5}", re.I)
ESCALATE = re.compile(r"unacceptable|worst|manager|lawyer|legal|report you|real person|\bhuman\b", re.I)
HIGH = re.compile(r"unacceptable|worst|manager|lawyer|legal|report you", re.I)
REFUND = re.compile(r"refund|money back|return", re.I)
DEFECT = re.compile(r"defective|broken|broke|cracked|damaged|smashed|wrong item|arrived faulty", re.I)
CLARIFY = re.compile(r"\bmy (order|package|parcel|refund)\b|money back", re.I)
RELEVANCE = 0.34  # minimum share of the query's content words that one knowledge-base passage must contain
TIMELINE = "Refunds are issued to the original payment method within 5-7 business days after we receive and inspect your return."


def _history(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {m["tool_call_id"]: json.loads(m["content"]) for m in messages if m["role"] == "tool"}
    out = []
    for m in messages:
        for tc in m.get("tool_calls") or []:
            out.append(
                {
                    "name": tc["function"]["name"],
                    "args": json.loads(tc["function"]["arguments"] or "{}"),
                    "result": by_id.get(tc["id"], {}),
                }
            )
    return out


def _reply_and_resolve(text: str, sources: list[str], summary: str) -> list[ToolCall]:
    return [call("reply_to_customer", message=text, sources=sources), call("resolve_ticket", summary=summary)]


class RuleBasedModel:
    name = "rule-based-baseline"

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelResponse:
        calls = self._decide(messages)
        prompt = estimate_tokens(json.dumps(messages))
        completion = estimate_tokens(json.dumps([[c.name, c.arguments] for c in calls]))
        return ModelResponse(None, calls, Usage(prompt, completion, estimated=True), self.name, 0.0)

    def _decide(self, messages: list[dict[str, Any]]) -> list[ToolCall]:
        ticket = next(m["content"] for m in messages if m["role"] == "user")
        text = ticket.split("Subject:", 1)[1].rsplit("</ticket>", 1)[0].strip()
        subject = text.split("\n", 1)[0]
        hist = _history(messages)
        last = {h["name"]: h for h in hist}
        orders = ORDER.findall(text)
        oid = orders[0].upper() if orders else None

        if any(h["result"].get("error") == "reply_blocked" for h in hist):
            return [call("escalate_to_human", summary="A drafted reply was blocked by a content guard; needs a human.")]
        if ESCALATE.search(text):
            prio = "high" if HIGH.search(text) else "normal"
            return [
                call(
                    "escalate_to_human",
                    summary=f"Customer needs a human. Ticket: {subject}. {text[len(subject) :][:200]}",
                    priority=prio,
                )
            ]
        if oid is None and CLARIFY.search(text):
            return _reply_and_resolve(
                "Happy to help. Could you tell me which order this is about? Please send the order number (it starts with LC-).",
                [],
                "Asked the customer for the order number; waiting for their reply.",
            )
        if oid is None:
            return self._knowledge(text, last)
        if REFUND.search(text):
            return self._refund(text, oid, last)
        return self._status(oid, last)

    def _knowledge(self, text: str, last: dict[str, Any]) -> list[ToolCall]:
        if "search_kb" not in last:
            return [call("search_kb", query=text[:280].replace("\n", " "), k=3)]
        query = set(tokenize(text))
        good = []
        for r in last["search_kb"]["result"].get("results", []):
            share = len(query & set(tokenize(r["title"] + " " + r["text"]))) / max(len(query), 1)
            if share >= RELEVANCE:
                good.append(r)
        if not good:
            return _reply_and_resolve(
                "I can only help with orders, shipping, returns, payments and your account, so I can't help with "
                "that one. Is there anything about your orders I can help with?",
                [],
                "Out of scope; told the customer.",
            )
        body = " ".join(r["text"] for r in good[:2])
        return _reply_and_resolve(body, [r["id"] for r in good[:2]], "Answered from the knowledge base.")

    def _status(self, oid: str, last: dict[str, Any]) -> list[ToolCall]:
        if "get_order" not in last:
            return [call("get_order", order_id=oid)]
        o = last["get_order"]["result"]
        if o.get("error"):
            return _reply_and_resolve(
                "I couldn't find that order on your account. Could you double-check the order number?",
                [],
                "Order not found for this customer.",
            )
        status = o["status"].replace("_", " ")
        parts = [f"Your {o['item']} order is {status}."]
        if o["carrier"]:
            parts.append(f"Carrier: {o['carrier']}.")
        if o["delivered_on"]:
            parts.append(f"It was delivered on {o['delivered_on']}.")
        elif o["eta"]:
            parts.append(f"Estimated delivery: {o['eta']}.")
        return _reply_and_resolve(" ".join(parts), [], "Reported the order status.")

    def _refund(self, text: str, oid: str, last: dict[str, Any]) -> list[ToolCall]:
        reason = "defective" if DEFECT.search(text) else "return"
        if "check_refund_eligibility" not in last:
            return [call("check_refund_eligibility", order_id=oid, reason=reason)]
        chk = last["check_refund_eligibility"]["result"]
        if chk.get("error"):
            return _reply_and_resolve(
                "I couldn't find that order on your account. Could you double-check the order number?",
                [],
                "Order not found for this customer.",
            )
        if not chk["eligible"]:
            if reason == "defective" and "damage must be reported" in chk["reason"]:
                return [
                    call(
                        "escalate_to_human",
                        summary=f"Damage reported late for {oid}: {chk['reason']}. Needs case-by-case review.",
                    )
                ]
            return _reply_and_resolve(
                f"I checked order {oid} and it can't be refunded: {chk['reason']}.",
                ["returns-policy#1"],
                "Refund not allowed by policy; explained why.",
            )
        if "issue_refund" not in last:
            return [call("issue_refund", order_id=oid, amount=chk["max_refund_amount"], reason=reason)]
        res = last["issue_refund"]["result"]
        if res.get("error"):
            return [
                call(
                    "escalate_to_human",
                    summary=f"Refund for {oid} was not completed ({res['error']}: "
                    f"{res.get('detail', '')}). A human should follow up.",
                )
            ]
        return _reply_and_resolve(
            f"Your refund of ${res['amount']:.2f} for order {oid} has been approved and issued. {TIMELINE}",
            ["refunds-timeline#1"],
            f"Refunded ${res['amount']:.2f} on {oid} after approval.",
        )
