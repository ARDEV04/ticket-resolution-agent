import os

import pytest

from ticket_agent.budget import Budget, call_key, exceeded, new_counters, register_call
from ticket_agent.llm import MalformedOutput, ModelError, OpenAICompatibleChat, Usage, load_dotenv
from ticket_agent.policy import Policy
from ticket_agent.pricing import Pricing

from .conftest import chat_reply

MSGS = [{"role": "user", "content": "hi"}]


def chat(server, sleeps=None, **kw):
    sleeps = sleeps if sleeps is not None else []
    return OpenAICompatibleChat("m", server.url, "key", sleep=sleeps.append, **kw), sleeps


def test_tool_call_parsing_usage_and_request_shape(fake_server):
    srv = fake_server([(200, {}, chat_reply(tool_calls=[("get_order", {"order_id": "LC-10003"})]))])
    c, _ = chat(srv)
    r = c.complete(MSGS, [{"name": "get_order", "description": "d", "parameters": {"type": "object"}}])
    assert r.tool_calls[0].name == "get_order" and r.tool_calls[0].arguments == {"order_id": "LC-10003"}
    assert r.usage == Usage(11, 7) and r.usage.total == 18
    body = srv.requests[0]["body"]
    assert body["tools"][0]["type"] == "function" and body["tool_choice"] == "auto" and body["temperature"] == 0
    assert srv.requests[0]["headers"]["Authorization"] == "Bearer key"


def test_invalid_json_arguments_are_flagged_not_raised(fake_server):
    srv = fake_server([(200, {}, chat_reply(tool_calls=[("get_order", "{not json")]))])
    c, _ = chat(srv)
    call = c.complete(MSGS, []).tool_calls[0]
    assert call.parse_error and call.arguments == {}


def test_rate_limit_is_retried_honouring_retry_after(fake_server):
    srv = fake_server([(429, {"Retry-After": "3"}, '{"error":"slow down"}'), (200, {}, chat_reply("ok"))])
    c, sleeps = chat(srv)
    assert c.complete(MSGS, []).content == "ok"
    assert c.retries == 1 and 3.0 <= sleeps[0] <= 3.8


def test_wait_hint_in_message_body_is_used(fake_server):
    body = '{"error":{"message":"Rate limit reached. Please try again in 1.5s."}}'
    srv = fake_server([(429, {}, body), (200, {}, chat_reply("ok"))])
    c, sleeps = chat(srv)
    c.complete(MSGS, [])
    assert 1.5 <= sleeps[0] <= 2.0


def test_server_errors_back_off_exponentially_then_succeed(fake_server):
    srv = fake_server([(503, {}, "{}"), (502, {}, "{}"), (200, {}, chat_reply("ok"))])
    c, sleeps = chat(srv)
    c.complete(MSGS, [])
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0]


def test_retries_are_bounded(fake_server):
    srv = fake_server([(429, {}, "{}")] * 10)
    c, _ = chat(srv, max_retries=2)
    with pytest.raises(ModelError, match="HTTP 429"):
        c.complete(MSGS, [])
    assert len(srv.requests) == 3


def test_client_errors_are_not_retried_and_show_the_body(fake_server):
    srv = fake_server([(404, {}, '{"error":{"code":"model_not_found"}}')])
    c, _ = chat(srv)
    with pytest.raises(ModelError, match="model_not_found"):
        c.complete(MSGS, [])
    assert len(srv.requests) == 1


def test_malformed_tool_call_from_provider(fake_server):
    srv = fake_server([(400, {}, '{"error":{"code":"tool_use_failed","failed_generation":"<bad>"}}')])
    c, _ = chat(srv)
    with pytest.raises(MalformedOutput):
        c.complete(MSGS, [])


def test_min_interval_spaces_requests(fake_server):
    srv = fake_server([(200, {}, chat_reply("a")), (200, {}, chat_reply("b"))])
    now = [100.0]
    sleeps = []
    c = OpenAICompatibleChat(
        "m",
        srv.url,
        "k",
        min_interval=2.0,
        sleep=lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s)),
        clock=lambda: now[0],
    )
    c.complete(MSGS, [])
    now[0] += 0.5
    c.complete(MSGS, [])
    assert sleeps and sleeps[-1] == pytest.approx(1.5)


def test_missing_configuration_is_a_clear_error(monkeypatch):
    for k in ("LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("ticket_agent.llm.load_dotenv", lambda *a, **k: [])
    with pytest.raises(ModelError, match="LLM_API_KEY, LLM_MODEL"):
        OpenAICompatibleChat()


def test_dotenv_tolerates_shell_syntax_and_keeps_existing(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('\ufeff# c\nLLM_API_KEY="abc"\n$env:LLM_MODEL=m1\nexport LLM_BASE_URL=http://x/v1\nEMPTY=\n')
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "kept")
    assert load_dotenv([env]) == [env]
    assert os.environ["LLM_API_KEY"] == "abc" and os.environ["LLM_MODEL"] == "m1" and os.environ["LLM_BASE_URL"] == "kept"


def test_pricing(monkeypatch):
    assert Pricing().cost(Usage(1000, 1000)) == 0
    assert Pricing(0.5, 1.5).cost(Usage(2_000_000, 1_000_000)) == pytest.approx(2.5)
    monkeypatch.setenv("LLM_PRICE_IN", "0.1")
    monkeypatch.setenv("LLM_PRICE_OUT", "0.4")
    assert Pricing.from_env() == Pricing(0.1, 0.4)


def test_budget_limits_and_loop_counter():
    b = Budget(max_steps=2, max_tokens=10, max_cost_usd=1.0, max_tool_errors=1)
    c = new_counters()
    assert exceeded(c, b) is None
    for field, value, text in (
        ("steps", 2, "step"),
        ("tokens", 10, "token"),
        ("cost", 1.0, "cost"),
        ("tool_errors", 1, "invalid"),
    ):
        d = new_counters()
        d[field] = value
        assert text in exceeded(d, b)
    assert [register_call(c, "t", {"a": 1, "b": 2}) for _ in range(3)] == [1, 2, 3]
    assert register_call(c, "t", {"b": 2, "a": 1}) == 4  # argument order does not matter
    assert call_key("t", {"x": 1}) != call_key("t", {"x": 2})


def test_policy():
    p = Policy()
    assert p.needs_approval("issue_refund", {"amount": 0.01}) and p.needs_approval("issue_refund", {"amount": "junk"})
    assert not p.needs_approval("reply_to_customer", {})
    assert not Policy(auto_refund_limit=20).needs_approval("issue_refund", {"amount": 19.99})
    assert Policy(auto_refund_limit=20).needs_approval("issue_refund", {"amount": 20.01})
