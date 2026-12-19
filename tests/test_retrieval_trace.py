import time

import numpy as np
import pytest

from ticket_agent.retrieval import (
    BM25,
    HashingEmbedder,
    HybridRetriever,
    OpenAICompatibleEmbedder,
    load_chunks,
    tokenize,
)
from ticket_agent.trace import KIND_COLORS, export_to_langfuse, render_html, summarize

from .conftest import chat_reply  # noqa: F401


def test_chunks_are_self_describing_and_ids_unique():
    chunks = load_chunks()
    assert len(chunks) == len({c.id for c in chunks}) >= 40
    assert all(c.title in c.content for c in chunks)


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The returns were refunded") == ["return", "refund"]


def test_bm25_prefers_the_matching_chunk():
    chunks = load_chunks()
    bm = BM25(chunks)
    scores = bm.scores("warranty for electronics")
    assert chunks[max(range(len(scores)), key=scores.__getitem__)].article == "warranty"
    assert max(bm.scores("zzzz qqqq")) == 0


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(128)
    a, b = e.embed(["return policy"]), e.embed(["return policy"])
    assert np.array_equal(a, b) and np.linalg.norm(a[0]) == pytest.approx(1.0)
    sim = lambda x, y: float(e.embed([x])[0] @ e.embed([y])[0])  # noqa: E731
    assert sim("returning items", "return item") > sim("returning items", "gift card balance")


def test_modes_and_fusion(retriever):
    q = "how long is the warranty on electronics"
    assert retriever.search(q, 3, "bm25")[0].chunk.article == "warranty"
    hybrid = retriever.search(q, 3)
    assert len(hybrid) == 3 and hybrid[0].score >= hybrid[1].score >= hybrid[2].score
    assert hybrid[0].rank_bm25 is not None and hybrid[0].rank_dense is not None
    assert all(h.rank_dense is None for h in retriever.search(q, 3, "bm25"))
    with pytest.raises(ValueError):
        retriever.search(q, mode="magic")


def test_gibberish_still_returns_dense_neighbours_but_no_bm25_hits(retriever):
    assert retriever.search("qqqq zzzz", 3, "bm25") == []
    assert len(retriever.search("qqqq zzzz", 3, "dense")) == 3


def test_openai_compatible_embedder(fake_server):
    data = [{"index": 1, "embedding": [0.0, 2.0]}, {"index": 0, "embedding": [3.0, 0.0]}]
    srv = fake_server([(200, {}, {"data": data}), (200, {}, {"data": data})])
    emb = OpenAICompatibleEmbedder("embed-model", srv.url, "k")
    assert emb.dim == 2
    out = emb.embed(["a", "b"])
    assert out.tolist() == [[1.0, 0.0], [0.0, 1.0]]  # reordered by index and normalised
    assert srv.requests[0]["path"].endswith("/embeddings")


def test_retriever_accepts_a_custom_embedder():
    class Constant:
        dim = 4

        def embed(self, texts):
            return np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (len(texts), 1))

    r = HybridRetriever(embedder=Constant())
    assert r.search("warranty", 2, "bm25")[0].chunk.article == "warranty"


# ---- traces
def span(kind, name, **kw):
    t = time.time()
    return {"kind": kind, "name": name, "start": t, "end": t + 0.01, "input": None, "output": None, **kw}


def test_summarize_counts():
    spans = [
        span("llm", "m", tokens=100, cost=0.01),
        span("llm", "m", tokens=50, cost=0.02),
        span("guard", "t", blocked=True),
        span("tool", "x", error=True),
        span("approval", "issue_refund"),
    ]
    s = summarize(spans)
    assert s["llm_calls"] == 2 and s["tokens"] == 150 and s["cost_usd"] == pytest.approx(0.03)
    assert s["blocked"] == 2 and s["approvals"] == 1 and summarize([])["seconds"] == 0.0


def test_html_is_self_contained_and_escapes_content():
    html = render_html(
        "T-1", [span("tool", "get_order", output={"x": "<script>alert(1)</script>"}), span("guard", "g", blocked=True)]
    )
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "http://" not in html and "https://" not in html and "<link" not in html
    assert KIND_COLORS["tool"] in html and KIND_COLORS["guard"] in html


class FakeObs:
    def __init__(self, log, kwargs):
        self.log, self.kwargs, self.ended = log, kwargs, False
        log.append(kwargs)

    def start_observation(self, **kw):
        return FakeObs(self.log, kw)

    def end(self):
        self.ended = True


class FakeLangfuse:
    def __init__(self):
        self.log, self.flushed = [], False

    def start_observation(self, **kw):
        return FakeObs(self.log, kw)

    def flush(self):
        self.flushed = True


def test_langfuse_export_maps_spans_and_usage():
    client = FakeLangfuse()
    spans = [
        span("llm", "m", model="m", prompt_tokens=10, completion_tokens=5, cost=0.002),
        span("tool", "get_order"),
        span("guard", "issue_refund", blocked=True),
    ]
    assert export_to_langfuse("T-9", spans, client) == 3
    root, llm, tool, guard = client.log
    assert root["as_type"] == "agent" and llm["as_type"] == "generation" and tool["as_type"] == "tool"
    assert guard["as_type"] == "guardrail" and guard["metadata"]["blocked"] is True
    assert llm["usage_details"] == {"input": 10, "output": 5} and llm["cost_details"] == {"total": 0.002}
    assert client.flushed


def test_langfuse_export_is_a_noop_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    assert export_to_langfuse("T-1", [span("tool", "x")]) == 0


def test_langfuse_export_works_with_the_real_sdk_objects_offline():
    """Uses the real Langfuse client with tracing disabled, so no network is touched. Proves the method names exist."""
    langfuse = pytest.importorskip("langfuse")
    client = langfuse.Langfuse(public_key="pk-lf-test", secret_key="sk-lf-test", host="http://127.0.0.1:9", tracing_enabled=False)
    spans = [
        span("llm", "m", model="m", prompt_tokens=1, completion_tokens=1, cost=0.0),
        span("tool", "x"),
        span("guard", "g", blocked=True),
    ]
    assert export_to_langfuse("T-1", spans, client) == 3
