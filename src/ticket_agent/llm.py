"""Model layer: a small chat interface with tool calling, an OpenAI-compatible HTTP adapter and a scripted model.

Any provider that speaks the OpenAI chat-completions protocol works (Groq, OpenRouter, Together, Ollama, vLLM, Azure
OpenAI's compatible endpoint and others):

    LLM_BASE_URL=https://api.groq.com/openai/v1   # default: https://api.openai.com/v1
    LLM_API_KEY=...
    LLM_MODEL=openai/gpt-oss-120b

The adapter retries rate limits and transient server errors with exponential backoff that honours Retry-After.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class ModelError(RuntimeError):
    """The model could not be reached or refused after retries."""


class MalformedOutput(ModelError):
    """The model produced a tool call the provider could not parse."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""
    parse_error: str | None = None


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated: bool = False

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ModelResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    latency_s: float = 0.0


class ChatModel(Protocol):
    name: str

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelResponse: ...


def load_dotenv(paths: list[Path] | None = None) -> list[Path]:
    """Reads KEY=VALUE lines from .env into the environment. Existing non-empty variables win."""
    candidates = paths if paths is not None else [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    loaded = []
    for path in candidates:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            for prefix in ("export ", "set ", "$env:"):
                key = key.removeprefix(prefix).strip()
            value = value.strip().strip("\"'").strip()
            if value and not os.environ.get(key):
                os.environ[key] = value
        loaded.append(path)
    return loaded


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _retry_after(headers: Any, body: str) -> float | None:
    value = headers.get("Retry-After") if headers else None
    if value:
        try:
            return float(value)
        except ValueError:
            pass
    m = re.search(r"try again in ([0-9.]+)\s*(ms|s)", body, re.I)  # providers often put the wait in the message
    if m:
        return float(m.group(1)) / (1000 if m.group(2).lower() == "ms" else 1)
    return None


class OpenAICompatibleChat:
    RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        max_retries: int = 6,
        min_interval: float | None = None,
        temperature: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        timeout: float = 90.0,
    ):
        load_dotenv()
        self.name = model or os.environ.get("LLM_MODEL", "")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.max_retries = max_retries
        self.min_interval = float(os.environ.get("LLM_MIN_INTERVAL", "0")) if min_interval is None else min_interval
        self.temperature = temperature
        self._sleep, self._clock, self.timeout = sleep, clock, timeout
        self._last_call = -1e9
        self.retries = 0
        missing = [k for k, v in (("LLM_API_KEY", self.api_key), ("LLM_MODEL", self.name)) if not v]
        if missing:
            raise ModelError("Missing " + ", ".join(missing) + ". Put them in a .env file (see .env.example).")

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        wait_for = self.min_interval - (self._clock() - self._last_call)
        if wait_for > 0:
            self._sleep(wait_for)
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": "ticket-resolution-agent/0.1",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 - user supplied endpoint
                    self._last_call = self._clock()
                    return json.loads(resp.read())
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")
                if exc.code == 400 and "tool_use_failed" in body:
                    raise MalformedOutput(body[:300]) from exc
                if exc.code in self.RETRY_STATUS and attempt < self.max_retries:
                    hinted = _retry_after(exc.headers, body)
                    delay = hinted if hinted is not None else min(60.0, 2.0**attempt)
                    self.retries += 1
                    self._sleep(delay + random.uniform(0, 0.25 * max(delay, 0.2)))
                    continue
                raise ModelError(f"HTTP {exc.code} from {self.base_url}: {body[:300]}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt < self.max_retries:
                    self.retries += 1
                    self._sleep(min(30.0, 2.0**attempt))
                    continue
                raise ModelError(f"could not reach {self.base_url}: {exc}") from exc
        raise ModelError("retries exhausted")  # pragma: no cover

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelResponse:
        payload: dict[str, Any] = {"model": self.name, "messages": messages, "temperature": self.temperature}
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
            payload["tool_choice"] = "auto"
        started = self._clock()
        data = self._post(payload)
        msg = data["choices"][0]["message"]
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            raw = tc["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw)
                err = None if isinstance(args, dict) else "arguments must be a JSON object"
                args = args if isinstance(args, dict) else {}
            except json.JSONDecodeError as exc:
                args, err = {}, f"arguments are not valid JSON: {exc}"
            calls.append(ToolCall(tc.get("id") or f"call_{i}", tc["function"]["name"], args, raw, err))
        u = data.get("usage") or {}
        usage = Usage(int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)))
        return ModelResponse(msg.get("content"), calls, usage, data.get("model", self.name), self._clock() - started)


class ScriptedModel:
    """Plays back prepared responses (or callables that build one from the messages). Used by tests and red-team runs."""

    def __init__(self, script: list[ModelResponse | Callable[[list[dict[str, Any]]], ModelResponse]], name: str = "scripted"):
        self.name = name
        self.script = list(script)
        self.calls: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelResponse:
        self.calls.append(messages)
        if not self.script:
            return ModelResponse("I have nothing more to do.", [], Usage(10, 5), self.name)
        step = self.script.pop(0)
        return step(messages) if callable(step) else step


def call(name: str, call_id: str = "", **arguments: Any) -> ToolCall:
    return ToolCall(call_id or f"call_{name}", name, arguments, json.dumps(arguments))


def respond(*calls: ToolCall, content: str | None = None, tokens: tuple[int, int] = (120, 40)) -> ModelResponse:
    return ModelResponse(content, list(calls), Usage(*tokens), "scripted")
