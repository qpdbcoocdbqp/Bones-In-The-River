from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

from .cache import DiskCache, cache_key
from .llm import LLMError, LLMTransportError


class Embedder(Protocol):
    model: str

    def embed(self, texts: Sequence[str], *, query: bool = False) -> list[list[float]]:
        """Vectors for `texts`; query=True for search queries (asymmetric models use different
        prefixes for queries and documents)."""
        ...


class Reranker(Protocol):
    model: str

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        """One relevance score per document, in the order given (higher = more relevant)."""
        ...


def _setting(name: str, env_file: Path, default: str) -> str:
    """One setting, where an empty value in the environment / .env is a real value (no prefix)."""
    from dotenv import dotenv_values

    if name in os.environ:
        return os.environ[name]
    values = dotenv_values(env_file) if env_file.exists() else {}
    value = values.get(name)
    return default if value is None else value


def _resolve(
    prefix: str,
    model: str | None,
    env_file: Path,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[str | None, str | None, str | None]:
    """(model, base_url, api_key): explicit arguments first, then `<prefix>_MODEL/_BASE_URL/
    _API_KEY`, falling back to the chat settings BASE_URL / API_KEY. Environment variables take
    precedence over the .env file."""
    from dotenv import dotenv_values  # lazy, like OpenAICompatClient

    file_values = dotenv_values(env_file) if env_file.exists() else {}

    def setting(name: str) -> str | None:
        return os.environ.get(name) or file_values.get(name)

    return (
        model or setting(f"{prefix}_MODEL"),
        base_url or setting(f"{prefix}_BASE_URL") or setting("BASE_URL"),
        api_key or setting(f"{prefix}_API_KEY") or setting("API_KEY"),
    )


# Task prefixes the model was trained with. Without them embeddinggemma-2 recalled 3/9 quotes in
# the top 3 passages, with them 8/9 (examples/shopify).
_PREFIXES = {
    "embeddinggemma": ("task: search result | query: ", "title: none | text: "),
}


def _default_prefixes(model: str) -> tuple[str, str]:
    name = model.lower()
    return next((p for key, p in _PREFIXES.items() if key in name), ("", ""))


def _tagged(model: str, tag: str) -> tuple[str, ...]:
    """What identifies the model in a cache key. The tag tells apart two models served under the
    same name; without one the key is what it always was."""
    return (model, f"tag:{tag}") if tag else (model,)


class OpenAICompatEmbedder:
    """`/v1/embeddings` of an OpenAI-compatible server (llama.cpp, vLLM, LM Studio, ...).

    Settings: EMBED_MODEL (required), EMBED_BASE_URL / EMBED_API_KEY (default to BASE_URL /
    API_KEY), EMBED_QUERY_PREFIX / EMBED_DOC_PREFIX (default: the model's own task prefixes, known
    for embeddinggemma), EMBED_CACHE_TAG (change it when the server puts another model behind the
    same name, so that cached vectors and indexes are not reused). The source is English and the
    statements Chinese, so use a multilingual model (e.g. embeddinggemma, bge-m3).
    """

    def __init__(
        self,
        model: str | None = None,
        env_file: Path = Path(".env"),
        batch_size: int = 32,
        timeout: float = 300.0,
        base_url: str | None = None,
        api_key: str | None = None,
        cache: DiskCache | None = None,
    ) -> None:
        from openai import OpenAI

        name, base_url, api_key = _resolve("EMBED", model, env_file, base_url, api_key)
        missing = [
            n
            for n, v in (("EMBED_MODEL", name), ("BASE_URL", base_url), ("API_KEY", api_key))
            if not v
        ]
        if missing or not name:
            raise LLMError(
                f"Missing settings: {', '.join(missing)} "
                f"(put them in {env_file} or the environment)"
            )
        self.model = name
        default_query, default_doc = _default_prefixes(name)
        self._query_prefix = _setting("EMBED_QUERY_PREFIX", env_file, default_query)
        self._doc_prefix = _setting("EMBED_DOC_PREFIX", env_file, default_doc)
        self._identity = _tagged(name, _setting("EMBED_CACHE_TAG", env_file, ""))
        self._batch_size = batch_size
        self._cache = cache
        # what makes vectors comparable: another model or prefix means a different vector space
        identity = "|".join(self._identity)
        self.fingerprint = f"{identity}|{self._query_prefix}|{self._doc_prefix}"
        self.requests = 0  # embedding requests sent to the server
        self.cache_hits = 0  # texts answered from the cache
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def embed(self, texts: Sequence[str], *, query: bool = False) -> list[list[float]]:
        """The cache key is the text as sent, prefix included, so changing EMBED_QUERY_PREFIX /
        EMBED_DOC_PREFIX can never return a vector made with the old prefix. With a cache, every
        vector goes through float32 (fresh ones too), so a cached rerun returns exactly what the
        first run did."""
        prefix = self._query_prefix if query else self._doc_prefix
        sent = [prefix + t for t in texts]
        if self._cache is None:
            return self._fetch(sent)
        keys = [cache_key("embed", *self._identity, t) for t in sent]
        found = self._cache.get_many(list(dict.fromkeys(keys)))
        todo = list(dict.fromkeys(t for t, k in zip(sent, keys, strict=True) if k not in found))
        fresh = {
            cache_key("embed", *self._identity, t): np.asarray(v, dtype=np.float32).tobytes()
            for t, v in zip(todo, self._fetch(todo), strict=True)
        }
        self._cache.put_many(fresh)
        self.cache_hits += sum(k in found for k in keys)
        found |= fresh
        return [np.frombuffer(found[k], dtype=np.float32).tolist() for k in keys]

    def _fetch(self, sent: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(sent), self._batch_size):
            batch = list(sent[start : start + self._batch_size])
            self.requests += 1
            try:
                response = self._client.embeddings.create(model=self.model, input=batch)
            except Exception as exc:  # same reasoning as OpenAICompatClient.complete
                raise LLMTransportError(
                    f"Embedding call failed: {type(exc).__name__}: {exc}"
                ) from exc
            data = sorted(response.data, key=lambda d: d.index)
            if len(data) != len(batch):
                raise LLMTransportError(
                    f"Embedding response has {len(data)} vectors for {len(batch)} texts"
                )
            vectors.extend(list(d.embedding) for d in data)
        return vectors


class HTTPReranker:
    """`POST {base_url}/rerank` with `{model, query, documents}` -> `{results: [{index,
    relevance_score}]}`, the Jina / Cohere shape that vLLM and llama.cpp servers also speak.

    per_passage: one passage per request, one request at a time, each score cached on its own. A
    batching server's scores depend on what else is in the batch (measured: up to 0.14 apart, and
    different again on every run), so only this mode gives a passage one fixed score; a larger
    `recall_k` then only pays for the passages it adds. About 2.8x slower on a cold cache.
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        timeout: float = 120.0,
        cache: DiskCache | None = None,
        cache_tag: str = "",
        per_passage: bool = False,
    ) -> None:
        self.model = model
        self._identity = _tagged(model, cache_tag)
        self._per_passage = per_passage
        self._one_at_a_time = threading.Lock()
        self._counting = threading.Lock()
        self._url = base_url.rstrip("/") + "/rerank"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._timeout = timeout
        self._cache = cache
        self.requests = 0
        self.cache_hits = 0  # answers from the cache: whole calls, or passages with per_passage
        self.documents = 0  # passages scored, cached ones included
        self.seconds = 0.0  # latency of the requests of this run (summed; cache hits cost nothing)

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        with self._counting:
            self.documents += len(documents)
        if not self._per_passage:
            return self._cached("rerank", query, documents)
        return [self._cached("rerank-passage", query, [d])[0] for d in documents]

    def _cached(self, kind: str, query: str, documents: Sequence[str]) -> list[float]:
        if self._cache is None:
            return self._timed(query, documents)
        key = cache_key(kind, *self._identity, query, list(documents))
        hit = self._cache.get(key)
        # older versions stored null for a document the server had not scored: ask again
        if hit is not None and None not in (cached := json.loads(hit)):
            with self._counting:
                self.cache_hits += 1
            return [float(x) for x in cached]
        scores = self._timed(query, documents)
        self._cache.put(key, json.dumps(scores).encode())
        return scores

    def _timed(self, query: str, documents: Sequence[str]) -> list[float]:
        with self._one_at_a_time if self._per_passage else nullcontext():
            started = time.perf_counter()
            scores = self._fetch(query, documents)
            elapsed = time.perf_counter() - started
        with self._counting:
            self.seconds += elapsed
        return scores

    def _fetch(self, query: str, documents: Sequence[str]) -> list[float]:
        with self._counting:
            self.requests += 1
        payload = {"model": self.model, "query": query, "documents": list(documents)}
        try:
            response = httpx.post(
                self._url, json=payload, headers=self._headers, timeout=self._timeout
            )
            response.raise_for_status()
            results = response.json()["results"]
            scores = {int(item["index"]): float(item["relevance_score"]) for item in results}
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise LLMTransportError(f"Rerank call failed: {type(exc).__name__}: {exc}") from exc
        if set(scores) != set(range(len(documents))):
            raise LLMTransportError(
                f"Rerank response does not score each of the {len(documents)} documents "
                f"(got {len(scores)} scores)"
            )
        return [scores[i] for i in range(len(documents))]


def make_reranker(
    model: str | None = None,
    env_file: Path = Path(".env"),
    base_url: str | None = None,
    api_key: str | None = None,
    cache: DiskCache | None = None,
) -> HTTPReranker | None:
    """A reranker from RERANK_MODEL / RERANK_BASE_URL / RERANK_API_KEY (the last two default to
    BASE_URL / API_KEY), RERANK_CACHE_TAG (change it when the server puts another model behind
    the same name, so that the cached scores are not reused) and RERANK_PER_PASSAGE (1: see
    HTTPReranker). None if no rerank model is configured."""
    name, base_url, api_key = _resolve("RERANK", model, env_file, base_url, api_key)
    if not name:
        return None
    if not base_url or not api_key:
        raise LLMError(f"Missing BASE_URL or API_KEY for the reranker (put them in {env_file})")
    per_passage = _setting("RERANK_PER_PASSAGE", env_file, "").strip().lower()
    if per_passage not in ("", "0", "1", "true", "false"):
        raise LLMError(f"RERANK_PER_PASSAGE must be 0 or 1, not {per_passage!r}")
    return HTTPReranker(
        name,
        base_url,
        api_key,
        cache=cache,
        cache_tag=_setting("RERANK_CACHE_TAG", env_file, ""),
        per_passage=per_passage in ("1", "true"),
    )
