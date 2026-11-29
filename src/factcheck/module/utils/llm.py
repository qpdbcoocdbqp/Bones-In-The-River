from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    NotRequired,
    Protocol,
    TypedDict,
    cast,
    runtime_checkable,
)

from pydantic import BaseModel, ValidationError

from .cache import DiskCache, cache_key

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessageParam

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_TEMPERATURE = 0


class LLMError(Exception):
    """Base class of LLM errors: missing config, connection failure, malformed response."""


class LLMTransportError(LLMError):
    """Connection, auth, timeout, HTTP errors. Retrying will not help, so no retry."""


class LLMFormatError(LLMError):
    """The server responded, but not with valid JSON or not matching the schema. Worth retrying."""


JSONSchema = dict[str, Any]


class LLMClient(Protocol):
    model: str

    def complete(
        self, prompt: str, system: str | None = None, schema: JSONSchema | None = None
    ) -> str:
        """`schema`: a JSON Schema the answer must follow; a client that can constrain decoding
        to it should, others may ignore it (complete_json validates the answer anyway)."""
        ...


@runtime_checkable
class Discarding(Protocol):
    """Optional: a caching client that can forget a response the caller rejected, so a rerun asks
    the server again instead of replaying the same malformed answer."""

    def discard(
        self, prompt: str, system: str | None = None, schema: JSONSchema | None = None
    ) -> None: ...


@dataclass
class Usage:
    """Cost of the calls a client answered. A cache hit counts the tokens and latency recorded when
    the response was first fetched, so runs with and without the cache stay comparable."""

    calls: int = 0  # requests actually sent to the server
    cache_hits: int = 0
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0  # of prompt_tokens, those the server reused from its prompt cache
    completion_tokens: int = 0
    llm_seconds: float = 0.0  # summed call latency; above wall time when calls run in parallel


class _Entry(TypedDict):
    """One cached chat response with what it cost when it was fetched."""

    text: str
    prompt_tokens: int
    cached_prompt_tokens: NotRequired[int]  # absent in entries cached before it was recorded
    completion_tokens: int
    seconds: float


class OpenAICompatClient:
    """OpenAI-compatible endpoint (e.g. llama.cpp, vLLM, LM Studio).

    Configuration comes from .env or environment variables: BASE_URL, API_KEY, MODEL (the `model`
    argument overrides MODEL; the `base_url` / `api_key` arguments override BASE_URL / API_KEY).
    Environment variables take precedence over the .env file.

    With a schema, the request asks for `response_format: json_schema` (constrained decoding in
    llama.cpp / vLLM). `thinking=False` sends `chat_template_kwargs.enable_thinking=false`: models
    with a reasoning mode (e.g. gemma-4-it) otherwise spend most of their output tokens on hidden
    reasoning before the JSON (measured: 392 vs 53 tokens on a two-statement judge call).
    """

    def __init__(
        self,
        model: str | None = None,
        env_file: Path = Path(".env"),
        timeout: float = 900.0,
        base_url: str | None = None,
        api_key: str | None = None,
        cache: DiskCache | None = None,
        thinking: bool = False,
    ) -> None:
        from dotenv import dotenv_values  # lazy: not needed unless this backend is used
        from openai import OpenAI

        file_values = dotenv_values(env_file) if env_file.exists() else {}

        def setting(name: str) -> str | None:
            return os.environ.get(name) or file_values.get(name)

        base_url = base_url or setting("BASE_URL")
        api_key = api_key or setting("API_KEY")
        resolved_model = model or setting("MODEL")
        missing = [
            n
            for n, v in (("BASE_URL", base_url), ("API_KEY", api_key), ("MODEL", resolved_model))
            if not v
        ]
        if missing or not resolved_model:
            raise LLMError(
                f"Missing settings: {', '.join(missing)} "
                f"(put them in {env_file} or the environment)"
            )
        self.model = resolved_model
        self.usage = Usage()
        self.thinking = thinking
        self._cache = cache
        self._lock = threading.Lock()
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def _key(self, prompt: str, system: str | None, schema: JSONSchema | None) -> str:
        # the base URL is left out on purpose: the same model behind another URL answers the same
        return cache_key("chat", self.model, _TEMPERATURE, self.thinking, schema, system, prompt)

    def discard(
        self, prompt: str, system: str | None = None, schema: JSONSchema | None = None
    ) -> None:
        if self._cache is not None:
            self._cache.delete(self._key(prompt, system, schema))

    def complete(
        self, prompt: str, system: str | None = None, schema: JSONSchema | None = None
    ) -> str:
        key = self._key(prompt, system, schema)
        if self._cache is not None and (hit := self._cache.get(key)) is not None:
            entry = cast(_Entry, json.loads(hit))
            self._record(entry, cached=True)
            return entry["text"]
        entry = self._fetch(prompt, system, schema)
        self._record(entry, cached=False)
        if self._cache is not None:
            self._cache.put(key, json.dumps(entry, ensure_ascii=False).encode("utf-8"))
        return entry["text"]

    def _record(self, entry: _Entry, *, cached: bool) -> None:
        with self._lock:
            self.usage.cache_hits += cached
            self.usage.calls += not cached
            self.usage.prompt_tokens += entry["prompt_tokens"]
            self.usage.cached_prompt_tokens += entry.get("cached_prompt_tokens", 0)
            self.usage.completion_tokens += entry["completion_tokens"]
            self.usage.llm_seconds += entry["seconds"]

    def _fetch(self, prompt: str, system: str | None, schema: JSONSchema | None) -> _Entry:
        messages: list[ChatCompletionMessageParam] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        options: dict[str, Any] = {
            "extra_body": {"chat_template_kwargs": {"enable_thinking": self.thinking}}
        }
        if schema is not None:
            options["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            }
        started = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self.model, messages=messages, temperature=_TEMPERATURE, **options
            )
        # the SDK has many connection/timeout/HTTP error types; convert all to LLMTransportError
        except Exception as exc:
            raise LLMTransportError(f"LLM call failed: {type(exc).__name__}: {exc}") from exc
        if not response.choices:
            raise LLMTransportError("LLM response has no choices")
        usage = response.usage  # optional in the OpenAI-compatible protocol
        return {
            "text": response.choices[0].message.content or "",
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "cached_prompt_tokens": _cached_tokens(usage),
            "completion_tokens": usage.completion_tokens if usage else 0,
            "seconds": round(time.perf_counter() - started, 3),
        }


def _cached_tokens(usage: object) -> int:
    """prompt_tokens_details.cached_tokens if the server reports it (llama.cpp, vLLM, OpenAI)."""
    details = getattr(usage, "prompt_tokens_details", None)
    return int(getattr(details, "cached_tokens", None) or 0)


def extract_json(text: str) -> object:
    """Extract the JSON object from the first `{` to the last `}` of the response (after removing
    <think> blocks)."""
    text = _THINK.sub("", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise LLMFormatError("No JSON object in response")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMFormatError(f"JSON parse failed: {exc}") from exc


def complete_json[T: BaseModel](
    client: LLMClient,
    prompt: str,
    schema: type[T],
    *,
    system: str | None = None,
    retries: int = 2,
    json_schema: JSONSchema | None = None,
) -> T:
    """Call the client and validate against the schema.

    Only format mismatches are retried (up to `retries` times), and the retry includes why the last
    one was rejected: with temperature 0,
    resending verbatim just returns the same response. Connection errors (LLMTransportError)
    propagate without retry.
    """
    rejected: str | None = None
    for _ in range(retries + 1):
        text = prompt
        if rejected:
            text += (
                f"\n\nYour previous answer was rejected ({rejected}). "
                "Answer again with ONLY the JSON object, in exactly the requested format."
            )
        raw = client.complete(text, system=system, schema=json_schema)
        try:
            return schema.model_validate(extract_json(raw))
        except LLMFormatError as exc:
            rejected = str(exc)
        except ValidationError as exc:
            rejected = f"does not match the schema: {str(exc)[:200]}"
        if isinstance(client, Discarding):  # don't let the cache replay a rejected answer
            client.discard(text, system=system, schema=json_schema)
    raise LLMFormatError(f"Still unparseable after {retries} retries: {rejected}")
