"""Thin client over an OpenAI-compatible chat endpoint.

Returns validated Pydantic objects, records token usage and wall time, retries on rate limits,
and caches every response on disk keyed by (model, messages, schema, temperature) so reruns are
free, deterministic and work offline.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from jobmatch.config import Settings

T = TypeVar("T", bound=BaseModel)

Transport = Callable[[dict], dict]
"""Takes a chat-completions request payload, returns the decoded JSON response."""


class LLMError(RuntimeError):
    pass


class QuotaExceededError(LLMError):
    """The provider's per-day quota is used up. Retrying now cannot help; try again later."""


_DAILY_QUOTA = re.compile(r"per\s*day|PerDay|requests per day|daily", re.IGNORECASE)
_RETRY_IN = re.compile(r"retry in ([0-9hms.]+)", re.IGNORECASE)


def _quota_error(status: int, text: str) -> QuotaExceededError | None:
    """Recognise a daily-quota 429 (as opposed to a per-minute rate limit) from its message."""
    if status != 429 or not _DAILY_QUOTA.search(text):
        return None
    m = _RETRY_IN.search(text)
    when = f" The provider says to retry in {m.group(1).rstrip('.')}." if m else ""
    return QuotaExceededError(f"daily request quota exhausted (HTTP 429).{when} Progress is cached.")


@dataclass(frozen=True)
class Completion(Generic[T]):
    parsed: T
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    """Wall time of the original network call(s); replayed unchanged on a cache hit."""
    cached: bool


class HttpTransport:
    """POSTs to {base_url}/chat/completions, retrying 429 and 5xx with exponential backoff."""

    def __init__(
        self,
        settings: Settings,
        client: httpx.Client | None = None,
        max_retries: int = 8,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not settings.api_key:
            raise LLMError("LLM_API_KEY is not set")
        self._url = f"{settings.base_url}/chat/completions"
        self._headers = {"Authorization": f"Bearer {settings.api_key}"}
        self._client = client or httpx.Client(timeout=60.0)
        self._max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._interval = 60.0 / settings.rpm if settings.rpm > 0 else 0.0
        self._rate_lock = threading.Lock()
        self._next_ok = 0.0

    def _throttle(self) -> None:
        """Space request starts at least 60/rpm seconds apart, across all threads."""
        if not self._interval:
            return
        with self._rate_lock:  # reserve a slot under the lock, wait for it outside
            now = self._clock()
            wait = self._next_ok - now
            self._next_ok = max(now, self._next_ok) + self._interval
        if wait > 0:
            self._sleep(wait)

    def __call__(self, payload: dict) -> dict:
        last = "no response"
        for attempt in range(self._max_retries + 1):
            backoff = min(2.0**attempt, 60.0)
            self._throttle()
            try:
                resp = self._client.post(self._url, json=payload, headers=self._headers)
            except httpx.TransportError as e:  # dropped connection, timeout, DNS blip
                last = f"{type(e).__name__}: {e}"
                delay = backoff
            else:
                if quota := _quota_error(resp.status_code, resp.text):
                    raise quota
                if resp.status_code == 429 or resp.status_code >= 500:
                    last = f"HTTP {resp.status_code}: {resp.text[:400]}"
                    retry_after = resp.headers.get("retry-after")
                    try:
                        delay = float(retry_after) if retry_after else backoff
                    except ValueError:
                        delay = backoff
                elif resp.status_code >= 400:
                    raise LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                else:
                    return resp.json()
            if attempt < self._max_retries:
                self._sleep(delay)
        raise LLMError(f"gave up after {self._max_retries} retries ({last})")


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def _strip_fences(text: str) -> str:
    text = text.strip()
    m = _FENCE.match(text)
    return m.group(1) if m else text


def _validate(schema: type[T], content: str) -> T:
    """Parse a reply; also accept an instance wrapped in a schema-style {"properties": {...}}."""
    text = _strip_fences(content)
    try:
        return schema.model_validate_json(text)
    except ValidationError as err:
        try:
            data = json.loads(text)
        except ValueError:
            raise err from None
        inner = data.get("properties") if isinstance(data, dict) else None
        if isinstance(inner, dict) and not any(
            isinstance(v, dict) and "type" in v for v in inner.values()
        ):
            return schema.model_validate(inner)
        raise


def _with_instruction(messages: list[dict], instruction: str) -> list[dict]:
    """Add the output-format instruction while keeping exactly one system message.

    Gemini's OpenAI-compatible endpoint honours only one system message: a second one silently
    replaced the caller's prompt. So the instruction is appended to an existing system message.
    """
    if messages and messages[0].get("role") == "system":
        first = {**messages[0], "content": f"{messages[0]['content']}\n\n{instruction}"}
        return [first, *messages[1:]]
    return [{"role": "system", "content": instruction}, *messages]


class LLMClient:
    def __init__(
        self,
        settings: Settings,
        transport: Transport | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.settings = settings
        self._transport = transport
        self._clock = clock
        self._lock = threading.Lock()
        self._cache_dir = Path(settings.cache_dir)

    # ------------------------------------------------------------------ public
    def complete(
        self, messages: list[dict], schema: type[T], temperature: float = 0.0
    ) -> T:
        return self.complete_with_usage(messages, schema, temperature).parsed

    def complete_with_usage(
        self, messages: list[dict], schema: type[T], temperature: float = 0.0
    ) -> Completion[T]:
        key = self._key(messages, schema, temperature)
        path = self._cache_dir / key[:2] / f"{key}.json"

        if path.exists():
            entry = json.loads(path.read_text())
            try:
                parsed = schema.model_validate_json(entry["content"])
            except ValidationError:
                pass  # schema changed since this was cached; fall through and refetch
            else:
                return Completion(
                    parsed, entry["prompt_tokens"], entry["completion_tokens"],
                    entry["latency_s"], cached=True,
                )

        content, parsed, prompt_toks, comp_toks, latency = self._fetch(
            messages, schema, temperature
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "model": self.settings.model,
                    "content": content,
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "latency_s": latency,
                },
                ensure_ascii=False,
            )
        )
        return Completion(parsed, prompt_toks, comp_toks, latency, cached=False)

    def peek(self, messages: list[dict], schema: type[T], temperature: float = 0.0) -> T | None:
        """Return the cached, validated result for this request, or None. Never calls the API."""
        key = self._key(messages, schema, temperature)
        path = self._cache_dir / key[:2] / f"{key}.json"
        try:
            return schema.model_validate_json(json.loads(path.read_text())["content"])
        except (OSError, ValueError, KeyError):
            return None

    # ----------------------------------------------------------------- internals
    def _key(self, messages: list[dict], schema: type[BaseModel], temperature: float) -> str:
        blob = json.dumps(
            {
                "model": self.settings.model,
                "messages": messages,
                "schema": schema.model_json_schema(),
                "temperature": temperature,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode()).hexdigest()

    def _call(self, messages: list[dict], temperature: float) -> tuple[str, int, int]:
        with self._lock:
            if self._transport is None:
                self._transport = HttpTransport(self.settings)
        if not self.settings.model:
            raise LLMError("LLM_MODEL is not set")
        data = self._transport(
            {
                "model": self.settings.model,
                "messages": messages,
                "temperature": temperature,
                "response_format": {"type": "json_object"},
            }
        )
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected response shape: {str(data)[:300]}") from e
        usage = data.get("usage") or {}
        return content or "", int(usage.get("prompt_tokens", 0)), int(
            usage.get("completion_tokens", 0)
        )

    def _fetch(self, messages: list[dict], schema: type[T], temperature: float):
        instruction = (
            "Respond with a single JSON object that conforms to this JSON schema, "
            "and nothing else:\n" + json.dumps(schema.model_json_schema())
        )
        full = _with_instruction(messages, instruction)

        start = self._clock()
        content, pt, ct = self._call(full, temperature)
        try:
            parsed = _validate(schema, content)
        except ValidationError as err:
            repair = [
                *full,
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": f"That reply was invalid: {err.errors(include_url=False)}. "
                    "Return only the corrected JSON object.",
                },
            ]
            # Some models echo the schema at temperature 0; a little noise breaks that loop.
            content, pt2, ct2 = self._call(repair, max(temperature, 0.3))
            pt, ct = pt + pt2, ct + ct2
            try:
                parsed = _validate(schema, content)
            except ValidationError as err2:
                raise LLMError(f"model output failed validation twice: {err2}") from err2
        return _strip_fences(content), parsed, pt, ct, self._clock() - start
