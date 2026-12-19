"""Hybrid retrieval over the knowledge base: BM25 + dense vectors in Qdrant, fused with reciprocal rank fusion.

The dense side defaults to a deterministic hashed character n-gram embedder so everything runs offline and tests are
reproducible. It captures spelling and word-form similarity, not meaning. Set LLM_EMBED_MODEL (and the usual
LLM_BASE_URL / LLM_API_KEY) to use a real embedding model from any OpenAI-compatible endpoint instead.
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.request
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .paths import KB_DIR

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "i",
        "you",
        "we",
        "my",
        "your",
        "our",
        "me",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "will",
        "have",
        "has",
        "had",
        "not",
        "no",
        "if",
        "at",
        "by",
        "from",
        "as",
        "so",
        "what",
        "when",
        "how",
        "why",
        "which",
        "who",
        "there",
        "their",
        "them",
        "they",
        "us",
        "am",
        "about",
        "into",
        "than",
        "then",
        "also",
        "just",
    ]
)
WORD = re.compile(r"[a-z0-9]+")


def stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in WORD.findall(text.lower()) if w not in STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    id: str
    article: str
    title: str
    text: str

    @property
    def content(self) -> str:
        return f"{self.title}. {self.text}"


def load_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    """One chunk per paragraph line, prefixed with the article title so a chunk is self-explanatory."""
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
        title = lines[0].lstrip("# ").strip()
        for i, line in enumerate(lines[1:], start=1):
            chunks.append(Chunk(f"{path.stem}#{i}", path.stem, title, line))
    return chunks


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(c.content) for c in chunks]
        self.avg = sum(map(len, self.docs)) / max(len(self.docs), 1)
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, doc in zip(self.tf, self.docs, strict=True):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(doc) / self.avg))
            out.append(s)
        return out


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Signed feature hashing of word unigrams and character 3-5-grams, L2 normalised. Deterministic and offline."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = [w for w in WORD.findall(text.lower()) if w not in STOPWORDS]
        feats = [f"w:{stem(w)}" for w in words]
        for w in words:
            padded = f"^{w}$"
            for n in (3, 4, 5):
                feats += [f"c:{padded[i : i + n]}" for i in range(len(padded) - n + 1)]
        return feats

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for f in self._features(text):
                h = zlib.crc32(f.encode())
                out[row, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


class OpenAICompatibleEmbedder:
    def __init__(self, model: str, base_url: str, api_key: str, dim: int | None = None):
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.dim = dim or len(self.embed(["dimension probe"])[0])

    def embed(self, texts: list[str]) -> np.ndarray:
        req = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps({"model": self.model, "input": texts}).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "ticket-resolution-agent/0.1",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - user supplied endpoint
            data = json.loads(resp.read())["data"]
        mat = np.array([d["embedding"] for d in sorted(data, key=lambda d: d["index"])], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.where(norms == 0, 1, norms)


def default_embedder() -> Embedder:
    model = os.environ.get("LLM_EMBED_MODEL")
    if model and os.environ.get("LLM_API_KEY"):
        return OpenAICompatibleEmbedder(
            model, os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"), os.environ["LLM_API_KEY"]
        )
    return HashingEmbedder()


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank_bm25: int | None = None
    rank_dense: int | None = None


class HybridRetriever:
    COLLECTION = "kb"

    def __init__(self, chunks: list[Chunk] | None = None, embedder: Embedder | None = None):
        from qdrant_client import QdrantClient, models

        self.chunks = chunks if chunks is not None else load_chunks()
        self.bm25 = BM25(self.chunks)
        self.embedder = embedder or default_embedder()
        self._models = models
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            self.COLLECTION,
            vectors_config=models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE),
        )
        vectors = self.embedder.embed([c.content for c in self.chunks])
        self.client.upsert(
            self.COLLECTION,
            points=[
                models.PointStruct(id=i, vector=v.tolist(), payload={"chunk": c.id})
                for i, (c, v) in enumerate(zip(self.chunks, vectors, strict=True))
            ],
        )

    def _bm25_ranking(self, query: str, pool: int) -> list[int]:
        scores = self.bm25.scores(query)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [i for i in order[:pool] if scores[i] > 0]

    def _dense_ranking(self, query: str, pool: int) -> list[int]:
        vec = self.embedder.embed([query])[0].tolist()
        result = self.client.query_points(self.COLLECTION, query=vec, limit=pool)
        return [int(p.id) for p in result.points]

    def search(self, query: str, k: int = 3, mode: str = "hybrid", pool: int = 20, rrf_k: int = 60) -> list[Hit]:
        if mode not in {"hybrid", "bm25", "dense"}:
            raise ValueError(f"unknown retrieval mode {mode!r}")
        bm = self._bm25_ranking(query, pool) if mode in {"hybrid", "bm25"} else []
        de = self._dense_ranking(query, pool) if mode in {"hybrid", "dense"} else []
        rb = {i: r for r, i in enumerate(bm, 1)}
        rd = {i: r for r, i in enumerate(de, 1)}
        fused: dict[int, float] = {}
        for ranks in (rb, rd):
            for i, r in ranks.items():
                fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + r)
        order = sorted(fused, key=lambda i: (-fused[i], i))[:k]
        return [Hit(self.chunks[i], fused[i], rb.get(i), rd.get(i)) for i in order]
