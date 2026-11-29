from collections.abc import Sequence

import numpy as np

from factcheck.module.app.text import parse_body
from factcheck.module.cite.index import build_index, index_key, load_or_build
from factcheck.module.cite.retrieval import RetrievalVerifier
from factcheck.module.models import Reference
from factcheck.module.utils.vectors import PassageIndex, VectorStore, unit_rows
from tests.fakes import FakeClient

VOCAB = ["merchants", "customers", "brand", "weather", "harbour", "revenue"]


class CountingEmbedder:
    """Bag of the VOCAB words; counts the texts it was asked to embed."""

    model = "fake"
    fingerprint = "fake|q|d"

    def __init__(self) -> None:
        self.texts = 0

    def embed(self, texts: Sequence[str], *, query: bool = False) -> list[list[float]]:
        self.texts += len(texts)
        return [[float(t.lower().count(w)) + 0.01 for w in VOCAB] for t in texts]


MERCHANTS = Reference(id="m", text="Merchants keep their own customers and brand. " * 40)
WEATHER = Reference(id="w", text="The weather was mild and the harbour stayed quiet. " * 40)


def test_search_ranks_passages_over_all_references():
    embedder = CountingEmbedder()
    index = build_index([MERCHANTS, WEATHER], embedder, 300, 50)
    query = unit_rows(embedder.embed(["merchants customers brand"]))
    hits = index.search(query, 5)[0]
    assert len(hits) == 5
    assert {h.ref_id for h in hits} == {"m"}  # every best passage belongs to the merchants text
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert all(MERCHANTS.text[h.start : h.end].strip() for h in hits)


def test_index_round_trips_through_disk(tmp_path):
    embedder = CountingEmbedder()
    index = build_index([MERCHANTS, WEATHER], embedder, 300, 50)
    index.save(tmp_path / "i.npz")
    loaded = PassageIndex.load(tmp_path / "i.npz")
    assert loaded is not None
    assert loaded.ref_ids == index.ref_ids
    assert np.array_equal(loaded.vectors, index.vectors)
    assert np.array_equal(loaded.spans, index.spans)
    assert PassageIndex.load(tmp_path / "missing.npz") is None
    (tmp_path / "bad.npz").write_bytes(b"not an npz")
    assert PassageIndex.load(tmp_path / "bad.npz") is None  # unreadable: rebuild instead of crash


def test_second_run_loads_the_index_and_embeds_nothing(tmp_path):
    refs = [MERCHANTS, WEATHER]
    first = CountingEmbedder()
    index, loaded = load_or_build(refs, first, 300, 50, tmp_path)
    assert not loaded and first.texts == len(index)

    second = CountingEmbedder()
    again, loaded = load_or_build(refs, second, 300, 50, tmp_path)
    assert loaded and second.texts == 0
    assert np.array_equal(again.vectors, index.vectors)


def test_index_is_rebuilt_when_anything_it_depends_on_changes(tmp_path):
    refs = [MERCHANTS, WEATHER]
    load_or_build(refs, CountingEmbedder(), 300, 50, tmp_path)
    edited = [MERCHANTS, Reference(id="w", text=WEATHER.text + "one more sentence.")]
    for other_refs, chars in ((edited, 300), (refs, 400)):
        embedder = CountingEmbedder()
        _, loaded = load_or_build(other_refs, embedder, chars, 50, tmp_path)
        assert not loaded and embedder.texts > 0

    other_model = CountingEmbedder()
    other_model.fingerprint = "fake|q2|d"  # another prefix means another vector space
    assert index_key(refs, other_model, 300, 50) != index_key(refs, CountingEmbedder(), 300, 50)


def test_vector_store_persists_and_ignores_a_corrupt_file(tmp_path):
    store = VectorStore(tmp_path / "v.npz")
    store.put({"a": unit_rows([[1.0, 0.0]])[0], "b": unit_rows([[0.0, 1.0]])[0]})
    store.save()
    again = VectorStore(tmp_path / "v.npz")
    assert len(again) == 2 and again.get(["a", "z"]).keys() == {"a"}
    (tmp_path / "v.npz").write_bytes(b"junk")
    assert len(VectorStore(tmp_path / "v.npz")) == 0


def _sentences():
    return [
        s for b in parse_body("merchants customers brand。weather harbour。") for s in b.sentences
    ]


def test_sentences_are_judged_only_against_the_sources_their_passages_come_from(tmp_path):
    prompts: list[str] = []

    def respond(prompt: str) -> str:
        prompts.append(prompt)
        return '{"results": []}'

    verifier = RetrievalVerifier(
        FakeClient(respond),
        CountingEmbedder(),
        passage_chars=300,
        passage_overlap=50,
        recall_k=3,
        top_k=3,
        index_dir=tmp_path,
    )
    sentences = _sentences()
    verifier.prepare(sentences, [MERCHANTS, WEATHER])
    # with a recall of 3 passages, each sentence only reaches the reference that owns them
    assert {(s.id, ref) for s, ref in zip(sentences, ("m", "w"), strict=True)} == set(
        verifier._recalled or {}
    )
    for sentence, other in zip(sentences, (WEATHER, MERCHANTS), strict=True):
        result = verifier.verify([sentence], other)
        assert result.calls == 0  # no passage of that source was recalled: no judge call
    assert prompts == []


def test_claim_vectors_are_kept_between_runs(tmp_path):
    def run() -> int:
        embedder = CountingEmbedder()
        verifier = RetrievalVerifier(
            FakeClient(lambda _: '{"results": []}'),
            embedder,
            passage_chars=300,
            passage_overlap=50,
            index_dir=tmp_path,
        )
        verifier.prepare(_sentences(), [MERCHANTS, WEATHER])
        return embedder.texts

    assert run() > 0
    assert run() == 0  # passages AND claims came from disk
