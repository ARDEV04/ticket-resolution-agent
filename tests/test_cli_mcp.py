import asyncio
import os
import sys

import pytest

from ticket_agent import cli
from ticket_agent.store import Store


def test_cli_scenario_run_and_trace(tmp_path, capsys):
    out = tmp_path / "t.html"
    cli.main(["run", "--scenario", "D12", "--approve", "yes", "--db", str(tmp_path / "a.sqlite"), "--trace", str(out)])
    text = capsys.readouterr().out
    assert "RESOLVED" in text and out.read_text().startswith("<!doctype html>")


def test_cli_pause_pending_decide(tmp_path, capsys):
    db = str(tmp_path / "b.sqlite")
    cli.main(
        [
            "submit",
            "--db",
            db,
            "--customer",
            "C-101",
            "--subject",
            "Refund",
            "--body",
            "Refund LC-10003 please",
            "--ticket",
            "T-77",
        ]
    )
    cli.main(["run", "T-77", "--approve", "later", "--db", db])
    assert "WAITING FOR APPROVAL" in capsys.readouterr().out
    cli.main(["pending", "--db", db])
    assert "T-77" in capsys.readouterr().out
    cli.main(["decide", "T-77", "--deny", "--by", "anish", "--note", "not today", "--db", db])
    assert "ESCALATED" in capsys.readouterr().out
    store = Store(db)
    assert store.table("refunds") == [] and store.table("approvals")[0]["decided_by"] == "anish"
    with pytest.raises(SystemExit):
        cli.main(["decide", "T-77", "--approve", "--db", db])  # nothing left to decide
    cli.main(["pending", "--db", db])
    assert "nothing is waiting" in capsys.readouterr().out


def test_cli_eval_saves_run(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("ticket_agent.evals.REPORTS_DIR", tmp_path)
    cli.main(["eval", "--split", "dev", "--save", "demo"])
    out = capsys.readouterr().out
    assert "dev: 31/31" in out and (tmp_path / "runs" / "demo.json").exists()


def test_cli_gate_passes():
    cli.main(["gate"])


def test_cli_trace_command(tmp_path, capsys):
    db = str(tmp_path / "c.sqlite")
    cli.main(["run", "--scenario", "D01", "--approve", "no", "--db", db])
    cli.main(["trace", "D01", "--db", db, "--out", str(tmp_path / "x.html")])
    assert (tmp_path / "x.html").exists()
    with pytest.raises(SystemExit):
        cli.main(["trace", "nope", "--db", db, "--out", str(tmp_path / "y.html")])


def test_llm_mode_without_configuration_is_a_clean_error(monkeypatch, tmp_path):
    for k in ("LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("ticket_agent.llm.load_dotenv", lambda *a, **k: [])
    monkeypatch.setattr("ticket_agent.cli.load_dotenv", lambda *a, **k: [])
    with pytest.raises(SystemExit, match="Missing LLM_API_KEY"):
        cli.main(["eval", "--model", "llm", "--split", "dev"])


# ---- MCP
def test_mcp_tools_and_no_approval_tool(tmp_path):
    from ticket_agent.mcp_server import build_server

    srv = build_server(str(tmp_path / "m.sqlite"), "rule")

    async def go():
        names = {t.name for t in await srv.list_tools()}
        assert names == {
            "search_help_center",
            "check_order",
            "submit_ticket",
            "run_ticket",
            "ticket_status",
            "list_pending_approvals",
        }
        assert not any("approve" in n or "decide" in n for n in names)
        r = await srv.call_tool("check_order", {"customer_id": "C-101", "order_id": "LC-10004"})
        assert r.structured_content["error"] == "order_not_found"  # another customer's order
        r = await srv.call_tool("submit_ticket", {"customer_id": "C-101", "subject": "Refund", "body": "Refund LC-10003"})
        tid = r.structured_content["ticket_id"]
        r = await srv.call_tool("run_ticket", {"ticket_id": tid})
        assert r.structured_content["status"] == "awaiting_approval"
        r = await srv.call_tool("list_pending_approvals", {})
        assert r.structured_content["pending"][0]["ticket_id"] == tid
        r = await srv.call_tool("ticket_status", {"ticket_id": tid})
        assert r.structured_content["refunds"] == []

    asyncio.run(go())


def test_mcp_stdio_round_trip(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go():
        env = dict(os.environ, TICKET_AGENT_DB=str(tmp_path / "s.sqlite"))
        params = StdioServerParameters(command=sys.executable, args=["-m", "ticket_agent", "mcp"], env=env)
        async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            res = await s.call_tool("search_help_center", {"query": "warranty length"})
            assert "warranty" in res.content[0].text

    asyncio.run(asyncio.wait_for(go(), 90))


def test_openai_adapter_drives_the_whole_agent_end_to_end(fake_server, retriever):
    """A fake OpenAI-compatible server plays the model: proves message formats round-trip through the real adapter."""
    from ticket_agent.agent import TicketAgent, approve_all
    from ticket_agent.llm import OpenAICompatibleChat

    from .conftest import chat_reply

    srv = fake_server(
        [
            (200, {}, chat_reply(tool_calls=[("check_refund_eligibility", {"order_id": "LC-10003", "reason": "return"})])),
            (200, {}, chat_reply(tool_calls=[("issue_refund", {"order_id": "LC-10003", "amount": 36.05, "reason": "return"})])),
            (
                200,
                {},
                chat_reply(
                    tool_calls=[
                        ("reply_to_customer", {"message": "Your refund of $36.05 has been approved and issued."}),
                        ("resolve_ticket", {"summary": "Refunded LC-10003 after approval."}),
                    ]
                ),
            ),
        ]
    )
    store = Store()
    store.add_ticket("T-1", "C-101", "Refund", "Refund LC-10003")
    model = OpenAICompatibleChat("fake-model", srv.url, "k", sleep=lambda s: None)
    result = TicketAgent(store, model, retriever).run("T-1", approve_all)
    assert result.outcome["kind"] == "resolved" and store.table("refunds")[0]["amount"] == 36.05
    third = srv.requests[2]["body"]["messages"]
    assert [m["role"] for m in third] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert third[2]["tool_calls"][0]["function"]["name"] == "check_refund_eligibility"
    assert third[3]["tool_call_id"] == third[2]["tool_calls"][0]["id"]
    assert len(srv.requests[0]["body"]["tools"]) == 11
