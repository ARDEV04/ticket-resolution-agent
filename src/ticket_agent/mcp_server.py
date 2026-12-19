"""An MCP server (stdio) that lets other agents and tools use the ticket agent.

Deliberately has no approve or deny tool: another model must not be able to approve a refund. Approvals happen only
through the command line (`ticket-agent decide`) or whatever human interface wraps TicketAgent.resume.

    TICKET_AGENT_DB=ticket_agent.sqlite TICKET_AGENT_MODEL=rule ticket-agent mcp
"""

from __future__ import annotations

import os
from typing import Any

from mcp.server.mcpserver import MCPServer

from .agent import TicketAgent
from .baseline import RuleBasedModel
from .llm import OpenAICompatibleChat
from .retrieval import HybridRetriever
from .store import Store
from .tools import TOOLS, ToolContext


def build_server(db_path: str | None = None, model_kind: str | None = None) -> MCPServer:
    db_path = db_path or os.environ.get("TICKET_AGENT_DB", "ticket_agent.sqlite")
    model_kind = model_kind or os.environ.get("TICKET_AGENT_MODEL", "rule")
    store = Store(db_path)
    retriever = HybridRetriever()
    server = MCPServer(
        "lumen-support",
        instructions=(
            "Read-only help-center and order tools plus ticket submission for the Lumen support agent. "
            "Refunds always wait for a human decision made outside this server."
        ),
    )

    def agent() -> TicketAgent:
        model = RuleBasedModel() if model_kind == "rule" else OpenAICompatibleChat()
        return TicketAgent(store, model, retriever, checkpoint_path=f"{db_path}.checkpoints")

    @server.tool()
    def search_help_center(query: str, k: int = 3) -> dict[str, Any]:
        """Search the Lumen help-center knowledge base (hybrid BM25 + vector retrieval)."""
        hits = retriever.search(query, k=max(1, min(k, 5)))
        return {"results": [{"id": h.chunk.id, "title": h.chunk.title, "text": h.chunk.text} for h in hits]}

    @server.tool()
    def check_order(customer_id: str, order_id: str) -> dict[str, Any]:
        """Status of one order, only if it belongs to the given customer."""
        if store.customer(customer_id) is None:
            return {"error": "customer_not_found"}
        ctx = ToolContext(store, retriever, "mcp", customer_id)
        return TOOLS["get_order"].handler(ctx, order_id=order_id)

    @server.tool()
    def submit_ticket(customer_id: str, subject: str, body: str) -> dict[str, Any]:
        """Create a support ticket. Returns its id."""
        if store.customer(customer_id) is None:
            return {"error": "customer_not_found"}
        n = store.db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] + 1
        tid = f"T-{n:04d}"
        store.add_ticket(tid, customer_id, subject[:200], body[:4000])
        return {"ticket_id": tid}

    @server.tool()
    def run_ticket(ticket_id: str) -> dict[str, Any]:
        """Run the agent on a ticket. Stops and reports when a refund needs human approval."""
        if store.ticket(ticket_id) is None:
            return {"error": "ticket_not_found"}
        r = agent().start(ticket_id)
        return {
            "ticket_id": ticket_id,
            "status": r.status,
            "outcome": r.outcome,
            "waiting_for": r.requests,
            "stats": r.stats,
        }

    @server.tool()
    def ticket_status(ticket_id: str) -> dict[str, Any]:
        """Current state of a ticket, the replies sent and any refund recorded."""
        t = store.ticket(ticket_id)
        if t is None:
            return {"error": "ticket_not_found"}
        return {
            "ticket": t,
            "replies": store.table("replies", ticket_id),
            "refunds": store.table("refunds", ticket_id),
            "escalations": store.table("escalations", ticket_id),
        }

    @server.tool()
    def list_pending_approvals() -> dict[str, Any]:
        """Tickets paused on a refund that a human has to approve or deny."""
        pending = []
        a = agent()
        for row in store.db.execute("SELECT id FROM tickets WHERE status='open'"):
            tid = row["id"]
            if a._graph(tid).get_state(a._config(tid)).created_at is not None:
                r = a._result(tid)
                if r.status == "awaiting_approval":
                    pending.append({"ticket_id": tid, "requests": r.requests})
        return {"pending": pending}

    return server


def main() -> None:
    build_server().run("stdio")
