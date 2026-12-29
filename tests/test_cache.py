from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from factcheck.module.utils.cache import DiskCache, cache_key
from factcheck.module.utils.embed import HTTPReranker, OpenAICompatEmbedder
from factcheck.module.utils.llm import LLMTransportError, OpenAICompatClient, complete_json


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


def test_rerank_answer_without_every_score_is_an_error_and_not_cached(tmp_path, monkeypatch):
    cache = DiskCache(tmp_path / "embed.sqlite3")
    reranker = HTTPReranker("r", "http://x/v1", "k", cache=cache)
    calls = []

    def fake_post(url, json, headers, timeout):
        calls.append(json)
        body = {"results": [{"index": 0, "relevance_score": 0.5}]}  # skipped document 1
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)

    monkeypatch.setattr("factcheck.module.utils.embed.httpx.post", fake_post)
    for _ in range(2):
        with pytest.raises(LLMTransportError, match="does not score"):
            reranker.rerank("q", ["a", "b"])
    assert len(calls) == 2 and reranker.cache_hits == 0


def test_rerank_scores_cached_with_a_gap_are_asked_again(tmp_path, rerank_posts):
    cache = DiskCache(tmp_path / "c.sqlite3")
    cache.put(cache_key("rerank", "r", "q", ["a", "bb"]), b"[0.5, null]")  # an older version
    reranker = HTTPReranker("r", "http://x/v1", "k", cache=cache)
    assert [reranker.rerank("q", ["a", "bb"]) for _ in range(2)] == [[1, 2], [1, 2]]
    assert (len(rerank_posts), reranker.cache_hits) == (1, 1)


@pytest.fixture
def rerank_posts(monkeypatch):
    """Documents of every request sent; a document's score is its length."""
    posts: list[list[str]] = []

    def fake_post(url, json, headers, timeout):
        posts.append(json["documents"])
        results = [{"index": i, "relevance_score": len(d)} for i, d in enumerate(json["documents"])]
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"results": results})

    monkeypatch.setattr("factcheck.module.utils.embed.httpx.post", fake_post)
    return posts


def test_rerank_cache_tag_separates_models_of_the_same_name(tmp_path, rerank_posts):
    cache = DiskCache(tmp_path / "c.sqlite3")
    for tag in ("", "v2"):
        HTTPReranker("r", "http://x/v1", "k", cache=cache, cache_tag=tag).rerank("q", ["a"])
    again = HTTPReranker("r", "http://x/v1", "k", cache=cache, cache_tag="v3")
    again.rerank("q", ["a"])
    assert len(rerank_posts) == 3 and again.cache_hits == 0
    assert cache.get(cache_key("rerank", "r", "q", ["a"])) is not None  # no tag: the old key


def test_rerank_per_passage_only_asks_for_new_passages(tmp_path, rerank_posts):
    cache = DiskCache(tmp_path / "c.sqlite3")
    reranker = HTTPReranker("r", "http://x/v1", "k", cache=cache, per_passage=True)
    assert reranker.rerank("q", ["a", "bb"]) == [1, 2]
    assert reranker.rerank("q", ["ccc", "bb", "a"]) == [3, 2, 1]
    assert rerank_posts == [["a"], ["bb"], ["ccc"]]
    assert (reranker.requests, reranker.cache_hits, reranker.documents) == (3, 2, 5)


def test_rerank_per_passage_does_not_reuse_batch_scores(tmp_path, rerank_posts):
    cache = DiskCache(tmp_path / "c.sqlite3")
    HTTPReranker("r", "http://x/v1", "k", cache=cache).rerank("q", ["a"])
    HTTPReranker("r", "http://x/v1", "k", cache=cache, per_passage=True).rerank("q", ["a"])
    assert len(rerank_posts) == 2


def test_embed_cache_tag_separates_models_of_the_same_name(tmp_path, monkeypatch):
    path = tmp_path / "embed.sqlite3"
    first, _ = _embedder(tmp_path, monkeypatch, DiskCache(path))
    first.embed(["aa"])
    monkeypatch.setenv("EMBED_CACHE_TAG", "v2")
    second, fake = _embedder(tmp_path, monkeypatch, DiskCache(path))
    second.embed(["aa"])
    assert fake.inputs == [["aa"]]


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
