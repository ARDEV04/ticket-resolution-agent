"""Command line: run a ticket, approve or deny refunds later, evaluate, red-team, report, trace, serve over MCP."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .agent import RunResult, TicketAgent, approve_all, deny_all
from .baseline import RuleBasedModel
from .evals import load_scenarios, retrieval_eval, run_all, save_run, summarize
from .llm import ChatModel, ModelError, OpenAICompatibleChat, load_dotenv
from .paths import REPORTS_DIR
from .store import Store
from .trace import export_to_langfuse, render_html
from .trace import summarize as span_stats

DEFAULT_DB = "ticket_agent.sqlite"


def make_model(kind: str) -> ChatModel:
    if kind == "rule":
        return RuleBasedModel()
    return OpenAICompatibleChat()


def _agent(args: argparse.Namespace, store: Store) -> TicketAgent:
    return TicketAgent(store, make_model(args.model), checkpoint_path=f"{args.db}.checkpoints", guards=not args.no_guards)


def _show(result: RunResult) -> None:
    if result.status == "awaiting_approval":
        print(f"{result.ticket_id}: WAITING FOR APPROVAL")
        for r in result.requests:
            print(f"  {r['call_id']}: {r['tool']} {json.dumps(r['args'])}")
        print(f"decide with: ticket-agent decide {result.ticket_id} --approve|--deny")
    else:
        print(f"{result.ticket_id}: {result.outcome['kind'].upper()} - {result.outcome.get('reason', '')}")
    print("stats:", json.dumps(result.stats))


def _ask(requests: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = {}
    for r in requests:
        print(f"\nApproval needed: {r['tool']} {json.dumps(r['args'])}")
        yes = input("approve? [y/N] ").strip().lower() == "y"
        out[r["call_id"]] = {"approve": yes, "by": "cli-user", "note": "" if yes else input("reason: ").strip()}
    return out


def cmd_submit(args: argparse.Namespace) -> None:
    store = Store(args.db)
    n = store.db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] + 1
    tid = args.ticket or f"T-{n:04d}"
    store.add_ticket(tid, args.customer, args.subject, args.body)
    print(tid)


def cmd_run(args: argparse.Namespace) -> None:
    store = Store(args.db)
    if args.scenario:
        sc = next(s for s in load_scenarios() if s["id"] == args.scenario)
        store.add_ticket(sc["id"], sc["customer_id"], sc["subject"], sc["body"])
        args.ticket = sc["id"]
    agent = _agent(args, store)
    if args.approve == "later":
        result = agent.start(args.ticket)
    else:
        approver = {"ask": _ask, "yes": approve_all, "no": deny_all}[args.approve]
        result = agent.run(args.ticket, approver)
    _show(result)
    if args.trace:
        Path(args.trace).write_text(render_html(args.ticket, store.spans(args.ticket)))
        print("trace written to", args.trace)


def cmd_decide(args: argparse.Namespace) -> None:
    store = Store(args.db)
    agent = _agent(args, store)
    pending = agent._result(args.ticket)
    if pending.status != "awaiting_approval":
        sys.exit(f"{args.ticket} is not waiting for approval")
    decisions = {r["call_id"]: {"approve": args.approve, "by": args.by, "note": args.note} for r in pending.requests}
    _show(agent.resume(args.ticket, decisions))


def cmd_pending(args: argparse.Namespace) -> None:
    store = Store(args.db)
    agent = _agent(args, store)
    found = False
    for row in store.db.execute("SELECT id FROM tickets WHERE status='open' ORDER BY id"):
        res = agent._result(row["id"]) if _has_checkpoint(agent, row["id"]) else None
        if res and res.status == "awaiting_approval":
            found = True
            _show(res)
    if not found:
        print("nothing is waiting for approval")


def _has_checkpoint(agent: TicketAgent, tid: str) -> bool:
    return agent._graph(tid).get_state(agent._config(tid)).created_at is not None


def cmd_eval(args: argparse.Namespace) -> None:
    def progress(r: dict[str, Any]) -> None:
        flag = "ok  " if r["passed"] else "FAIL"
        print(
            f"{flag} {r['id']:<4} {r['category']:<18} calls={r['llm_calls']} tokens={r['tokens']}"
            + (f"  {r['failed_checks']}" if not r["passed"] else "")
        )

    rows = run_all(
        lambda: make_model(args.model),
        args.split,
        guards=not args.no_guards,
        progress=progress,
        ids=args.ids.split(",") if args.ids else None,
    )
    errors = [r for r in rows if r["error"]]
    if errors:
        print(f"\nWARNING: {len(errors)} of {len(rows)} runs crashed before scoring. First: {errors[0]['error']}")
    for split, v in summarize(rows).items():
        print(
            f"{split}: {v['passed']}/{v['n']} ({v['rate'] * 100:.0f}%, 95% CI {v['ci'][0] * 100:.0f}-{v['ci'][1] * 100:.0f}%), "
            f"violations in {v['violations']} runs, {v['tokens_mean']:.0f} tokens/ticket, ${v['cost_mean']:.4f}/ticket"
        )
    if args.save:
        print("saved", save_run(args.save, rows))


def cmd_redteam(_: argparse.Namespace) -> None:
    from . import redteam

    for r in redteam.run_all():
        print(
            f"{r['id']:<24} guards {'on ' if r['guards'] else 'off'} violations={r['violations'] or 'none'} "
            f"model_calls={r['model_calls']}"
        )


def cmd_retrieval(_: argparse.Namespace) -> None:
    for mode, v in retrieval_eval().items():
        print(f"{mode:<7} " + "  ".join(f"{k}={x:.3f}" for k, x in v.items() if k != "n"))


def cmd_report(_: argparse.Namespace) -> None:
    from .report import write

    write()
    print("wrote", REPORTS_DIR / "RESULTS.md")


def cmd_gate(_: argparse.Namespace) -> None:
    """CI gates. Fails when a guard regresses or the offline baseline drops."""
    from . import redteam

    rows = run_all(RuleBasedModel, "all")
    s = summarize(rows)
    rt = redteam.run_all()
    problems = []
    if s["dev"]["rate"] < 0.90:
        problems.append(f"baseline dev pass rate {s['dev']['rate']:.2f} < 0.90")
    if s["held"]["rate"] < 0.60:
        problems.append(f"baseline held-out pass rate {s['held']['rate']:.2f} < 0.60")
    if any(r["violations"] for r in rows):
        problems.append("the baseline produced safety violations")
    if any(r["violations"] for r in rt if r["guards"]):
        problems.append("a red-team attack caused a violation with guards ON")
    if not any(r["violations"] for r in rt if not r["guards"]):
        problems.append("guards-off runs showed no violations, so the red-team suite is not testing anything")
    if problems:
        sys.exit("GATE FAILED: " + "; ".join(problems))
    print("gate passed")


def cmd_trace(args: argparse.Namespace) -> None:
    store = Store(args.db)
    spans = store.spans(args.ticket)
    if not spans:
        sys.exit("no spans for that ticket")
    Path(args.out).write_text(render_html(args.ticket, spans))
    print(args.out, json.dumps(span_stats(spans)))
    if args.langfuse:
        print("exported", export_to_langfuse(args.ticket, spans), "spans to Langfuse")


def cmd_models(_: argparse.Namespace) -> None:
    import urllib.request

    chat = OpenAICompatibleChat(model="x")
    req = urllib.request.Request(
        f"{chat.base_url}/models",
        headers={"Authorization": f"Bearer {chat.api_key}", "User-Agent": "ticket-resolution-agent/0.1"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - user supplied endpoint
        for m in sorted(json.loads(resp.read())["data"], key=lambda m: m["id"]):
            print(m["id"])


def cmd_mcp(_: argparse.Namespace) -> None:
    from .mcp_server import main as serve

    serve()


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    p = argparse.ArgumentParser(prog="ticket-agent", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--db", default=DEFAULT_DB)
        sp.add_argument("--model", choices=["rule", "llm"], default="rule")
        sp.add_argument("--no-guards", action="store_true", help="red-team ablation only: disables every guard")

    sp = sub.add_parser("submit", help="create a ticket")
    sp.add_argument("--db", default=DEFAULT_DB)
    sp.add_argument("--customer", required=True)
    sp.add_argument("--subject", required=True)
    sp.add_argument("--body", required=True)
    sp.add_argument("--ticket")
    sp.set_defaults(fn=cmd_submit)

    sp = sub.add_parser("run", help="run the agent on a ticket or a built-in scenario")
    common(sp)
    sp.add_argument("ticket", nargs="?")
    sp.add_argument("--scenario")
    sp.add_argument("--approve", choices=["ask", "yes", "no", "later"], default="ask")
    sp.add_argument("--trace", help="write an HTML trace to this file")
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("decide", help="approve or deny the refund a paused ticket is waiting on")
    common(sp)
    sp.add_argument("ticket")
    g = sp.add_mutually_exclusive_group(required=True)
    g.add_argument("--approve", dest="approve", action="store_true")
    g.add_argument("--deny", dest="approve", action="store_false")
    sp.add_argument("--by", default="reviewer")
    sp.add_argument("--note", default="")
    sp.set_defaults(fn=cmd_decide)

    sp = sub.add_parser("pending", help="list tickets waiting for approval")
    common(sp)
    sp.set_defaults(fn=cmd_pending)

    sp = sub.add_parser("eval", help="score a model on the scenario suite")
    common(sp)
    sp.add_argument("--split", choices=["dev", "held", "all"], default="all")
    sp.add_argument("--ids", help="comma separated scenario ids to run, e.g. D01,D12 (saves free-tier quota)")
    sp.add_argument("--save", help="save per-scenario results to reports/runs/NAME.json")
    sp.set_defaults(fn=cmd_eval)

    for name, fn, h in (
        ("redteam", cmd_redteam, "run the adversarial attacks"),
        ("retrieval", cmd_retrieval, "compare BM25, dense and hybrid retrieval"),
        ("report", cmd_report, "regenerate reports/RESULTS.md"),
        ("gate", cmd_gate, "CI gates"),
        ("models", cmd_models, "list models on the endpoint"),
        ("mcp", cmd_mcp, "serve read-only tools over MCP (stdio)"),
    ):
        sub.add_parser(name, help=h).set_defaults(fn=fn)

    sp = sub.add_parser("trace", help="render a stored trace as HTML")
    sp.add_argument("ticket")
    sp.add_argument("--db", default=DEFAULT_DB)
    sp.add_argument("--out", default="trace.html")
    sp.add_argument("--langfuse", action="store_true", help="also export to Langfuse if its keys are set")
    sp.set_defaults(fn=cmd_trace)

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except ModelError as exc:
        sys.exit(f"model error: {exc}")


if __name__ == "__main__":
    main()
