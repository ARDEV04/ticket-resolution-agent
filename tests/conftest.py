from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ticket_agent.agent import TicketAgent
from ticket_agent.retrieval import HybridRetriever
from ticket_agent.store import Store


@pytest.fixture(scope="session")
def retriever() -> HybridRetriever:
    return HybridRetriever()


@pytest.fixture
def store() -> Store:
    s = Store()
    yield s
    s.close()


@pytest.fixture
def make_agent(store, retriever):
    def make(model, customer="C-101", subject="Hello", body="Hello there", ticket="T-1", **kw):
        store.add_ticket(ticket, customer, subject, body)
        return TicketAgent(store, model, retriever, **kw)

    return make


class FakeServer:
    """A local HTTP server that answers with prepared (status, headers, body) tuples and records requests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", 0))
                outer.requests.append(
                    {
                        "path": self.path,
                        "body": json.loads(self.rfile.read(length) or b"{}"),
                        "headers": dict(self.headers),
                    }
                )
                status, headers, body = outer.responses.pop(0) if outer.responses else (500, {}, "{}")
                payload = body if isinstance(body, str) else json.dumps(body)
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload.encode())

            def log_message(self, *args):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def fake_server():
    servers = []

    def make(responses):
        s = FakeServer(responses)
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.close()


def chat_reply(content=None, tool_calls=None, prompt=11, completion=7, model="fake-model"):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [
            {
                "id": f"id{i}",
                "type": "function",
                "function": {"name": n, "arguments": a if isinstance(a, str) else json.dumps(a)},
            }
            for i, (n, a) in enumerate(tool_calls)
        ]
    return {
        "choices": [{"message": msg}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
        "model": model,
    }
