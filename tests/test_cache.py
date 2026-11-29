from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from factcheck.module.utils.cache import DiskCache
from factcheck.module.utils.embed import HTTPReranker, OpenAICompatEmbedder
from factcheck.module.utils.llm import OpenAICompatClient, complete_json


class _Chat:
    """Stands in for openai.OpenAI().chat.completions: answers from a list, counts calls."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = answers
        self.calls = 0
        self.requests: list[dict[str, object]] = []

    def create(self, **request: object) -> SimpleNamespace:
        self.requests.append(request)
        text = self.answers[self.calls]
        self.calls += 1
        message = SimpleNamespace(message=SimpleNamespace(content=text))
        usage = SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=3,
            prompt_tokens_details=SimpleNamespace(cached_tokens=4),
        )
        return SimpleNamespace(choices=[message], usage=usage)


def _client(tmp_path, monkeypatch, chat: _Chat, cache: DiskCache | None) -> OpenAICompatClient:
    for name in ("BASE_URL", "API_KEY", "MODEL"):
        monkeypatch.delenv(name, raising=False)
    client = OpenAICompatClient(
        "m", tmp_path / "none.env", base_url="http://x/v1", api_key="k", cache=cache
    )
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=chat))
    return client


class Answer(BaseModel):
    value: int


def test_llm_cache_replays_and_keeps_original_cost(tmp_path, monkeypatch):
    cache = DiskCache(tmp_path / "llm.sqlite3")
    chat = _Chat(['{"value": 1}'])
    first = _client(tmp_path, monkeypatch, chat, cache)
    assert first.complete("p", system="s") == '{"value": 1}'

    again = _client(tmp_path, monkeypatch, chat, DiskCache(tmp_path / "llm.sqlite3"))
    assert again.complete("p", system="s") == '{"value": 1}'
    assert chat.calls == 1  # second run never reached the server
    assert again.usage.calls == 0 and again.usage.cache_hits == 1
    assert again.usage.prompt_tokens == 10 and again.usage.completion_tokens == 3
    assert again.usage.cached_prompt_tokens == 4


def test_llm_cache_key_includes_system_prompt(tmp_path, monkeypatch):
    chat = _Chat(['{"value": 1}', '{"value": 2}'])
    client = _client(tmp_path, monkeypatch, chat, DiskCache(tmp_path / "c.sqlite3"))
    client.complete("p", system="a")
    assert client.complete("p", system="b") == '{"value": 2}'
    assert chat.calls == 2


def test_rejected_answer_is_not_replayed(tmp_path, monkeypatch):
    cache = DiskCache(tmp_path / "llm.sqlite3")
    chat = _Chat(["no json here", '{"value": 5}', '{"value": 7}'])
    client = _client(tmp_path, monkeypatch, chat, cache)
    assert complete_json(client, "p", Answer).value == 5  # retried with the rejection reason

    rerun = _client(tmp_path, monkeypatch, chat, cache)
    # the bad first answer was discarded, so the original prompt goes to the server again
    assert complete_json(rerun, "p", Answer).value == 7
    assert chat.calls == 3


class _Embeddings:
    def __init__(self) -> None:
        self.inputs: list[list[str]] = []

    def create(self, model: str, input: list[str]) -> SimpleNamespace:
        self.inputs.append(list(input))
        data = [
            SimpleNamespace(index=i, embedding=[float(len(t)), 0.1]) for i, t in enumerate(input)
        ]
        return SimpleNamespace(data=data)


def _embedder(tmp_path, monkeypatch, cache, query_prefix="q: ") -> tuple:
    for name in ("EMBED_QUERY_PREFIX", "EMBED_DOC_PREFIX", "EMBED_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EMBED_QUERY_PREFIX", query_prefix)
    embedder = OpenAICompatEmbedder(
        "e", tmp_path / "none.env", base_url="http://x/v1", api_key="k", cache=cache, batch_size=2
    )
    fake = _Embeddings()
    embedder._client = SimpleNamespace(embeddings=fake)
    return embedder, fake


def test_embed_cache_second_run_sends_nothing(tmp_path, monkeypatch):
    path = tmp_path / "embed.sqlite3"
    first, fake1 = _embedder(tmp_path, monkeypatch, DiskCache(path))
    texts = ["aa", "bbb", "aa", "c"]
    vectors = first.embed(texts)
    assert fake1.inputs == [["aa", "bbb"], ["c"]]  # duplicates sent once

    second, fake2 = _embedder(tmp_path, monkeypatch, DiskCache(path))
    assert second.embed(texts) == vectors  # identical, not just close
    assert fake2.inputs == [] and second.requests == 0 and second.cache_hits == 4


def test_embed_cache_partial_hit_sends_only_new_texts(tmp_path, monkeypatch):
    path = tmp_path / "embed.sqlite3"
    first, _ = _embedder(tmp_path, monkeypatch, DiskCache(path))
    first.embed(["aa"])
    second, fake = _embedder(tmp_path, monkeypatch, DiskCache(path))
    second.embed(["aa", "dd"])
    assert fake.inputs == [["dd"]]


def test_embed_cache_key_changes_with_prefix(tmp_path, monkeypatch):
    path = tmp_path / "embed.sqlite3"
    first, _ = _embedder(tmp_path, monkeypatch, DiskCache(path), query_prefix="q: ")
    first.embed(["aa"], query=True)
    second, fake = _embedder(tmp_path, monkeypatch, DiskCache(path), query_prefix="query: ")
    second.embed(["aa"], query=True)
    assert fake.inputs == [["query: aa"]]  # new prefix, so not served from the old vector


def test_rerank_cache_keeps_missing_scores(tmp_path, monkeypatch):
    cache = DiskCache(tmp_path / "embed.sqlite3")
    reranker = HTTPReranker("r", "http://x/v1", "k", cache=cache)
    calls = []

    def fake_post(url, json, headers, timeout):
        calls.append(json)
        body = {"results": [{"index": 0, "relevance_score": 0.5}]}  # skipped document 1
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)

    monkeypatch.setattr("factcheck.module.utils.embed.httpx.post", fake_post)
    assert reranker.rerank("q", ["a", "b"]) == [0.5, float("-inf")]
    assert reranker.rerank("q", ["a", "b"]) == [0.5, float("-inf")]
    assert len(calls) == 1 and reranker.cache_hits == 1


def test_disk_cache_round_trip(tmp_path):
    cache = DiskCache(tmp_path / "sub" / "c.sqlite3")
    cache.put_many({"a": b"1", "b": b"2"})
    assert cache.get_many(["a", "b", "z"]) == {"a": b"1", "b": b"2"}
    cache.delete("a")
    assert cache.get("a") is None


@pytest.mark.parametrize("n", [1, 1200])
def test_disk_cache_get_many_over_variable_limit(tmp_path, n):
    cache = DiskCache(tmp_path / "c.sqlite3")
    cache.put_many({str(i): b"x" for i in range(n)})
    assert len(cache.get_many([str(i) for i in range(n)])) == n


def test_schema_is_sent_as_response_format_and_thinking_is_off(tmp_path, monkeypatch):
    chat = _Chat(['{"value": 1}', '{"value": 2}'])
    client = _client(tmp_path, monkeypatch, chat, DiskCache(tmp_path / "c.sqlite3"))
    schema = {"type": "object", "properties": {"value": {"type": "integer"}}}
    assert complete_json(client, "p", Answer, json_schema=schema).value == 1
    request = chat.requests[0]
    assert request["response_format"]["json_schema"]["schema"] == schema
    assert request["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    # the schema is part of the cache key: without it the same prompt is a different request
    assert client.complete("p") == '{"value": 2}'
    assert "response_format" not in chat.requests[1]
