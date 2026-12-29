import json

import pytest
from typer.testing import CliRunner

from factcheck.cli import app
from factcheck.module.app.text import parse_body
from factcheck.module.cite.facts import article_title, fact_scores, split_facts
from factcheck.module.cite.retrieval import RetrievalVerifier
from factcheck.module.cite.triples import Fact, Triple, write_triples
from factcheck.module.models import Reference
from tests.fakes import FakeClient
from tests.test_retrieval import FILLER, FakeEmbedder, FakeReranker

ROYALTY = "They pay a royalty on every copy."


class FactEmbedder:
    """Knows only the words "royalty" and "rent"; every other text looks the same to it."""

    model = "fact-embed"

    def embed(self, texts, *, query=False):
        return [["royalty" in t, "rent" in t, 0.01] for t in texts]


def _triple(text, quote, subject):
    start = text.index(quote)
    span = {"ref": "R1", "start": start, "end": start + len(quote), "quote": quote}
    return Triple(subject=subject, relation="is", object="paid", **span)


def _split(subject="royalty"):
    fact = {"claim": "x", "subject": subject, "relation": "is", "object": "paid"}
    return json.dumps({"facts": [fact, {"subject": "no relation"}]})


def _sentences(body="版稅。"):
    return [s for b in parse_body(body) for s in b.sentences]


def test_title_is_the_first_line_with_text():
    assert article_title("\n\n## The title\n\nText.") == "The title"
    assert article_title("") == ""


def test_split_shows_title_and_previous_sentence_and_keeps_good_facts():
    client = FakeClient([_split(), "no json"])
    facts, failed = split_facts(_sentences("甲。乙。"), "標題", client, retries=0)
    assert [f.phrase for f in facts["p1s1"]] == ["royalty is paid"]
    assert list(failed) == ["p1s2"]
    assert "標題" in client.prompts[0] and "Previous sentence: 甲。" in client.prompts[1]


def test_passages_overlapping_the_closest_triple_score_highest():
    text = ROYALTY + " " + "They also pay rent."
    triples = [_triple(text, "They also pay rent.", "rent"), _triple(text, ROYALTY, "royalty")]
    facts = {"s1": [Fact(subject="royalty", relation="is", object="paid")], "s2": []}
    passages = [("R1", 0, 20), ("R1", 34, len(text)), ("R2", 0, 20)]
    scores = fact_scores(facts, triples, [Reference(id="R1", text=text)], passages, FactEmbedder())
    assert list(scores) == ["s1"]  # no facts, no vote
    assert set(scores["s1"]) == set(passages[:2])
    assert scores["s1"][passages[0]] > scores["s1"][passages[1]]


@pytest.mark.parametrize("reranker", [None, FakeReranker()])
def test_triples_change_what_the_judge_reads(reranker):
    # in the 4th passage: too far down without the triples, within reach of the fusion with them
    text = FILLER[: len(FILLER) // 2] + ROYALTY + " " + FILLER
    target = text.index(ROYALTY)

    def shown(answer, triples):
        verifier = RetrievalVerifier(
            FakeClient([answer]),
            _Blind(),
            reranker,
            top_k=2,
            pad=0,
            passage_chars=400,
            passage_overlap=100,
            triples=triples,
            retries=0,
        )
        plans, errors = verifier.plan(_sentences(), [Reference(id="R1", text=text)])
        ranges = plans["p1s1", "R1"].ranges or []
        return any(a <= target < b for a, b in ranges), errors, verifier.prompt_version

    triples = [_triple(text, ROYALTY, "royalty")]
    found, errors, version = shown(_split(), triples)
    assert found and errors == [] and version.endswith("+retrieve+triples")
    assert not shown(_split(), [])[0]
    found, errors, _ = shown("no json", triples)  # falls back to the order without triples
    assert not found
    assert len(errors) == 1 and "not split" in errors[0]


class _Blind(FactEmbedder):
    """Passages (long texts) all look the same, only facts are told apart."""

    def embed(self, texts, *, query=False):
        return super().embed([t if len(t) < 100 else "" for t in texts])


def test_answer_without_the_facts_field_counts_as_failed():
    facts, failed = split_facts(_sentences(), "", FakeClient(["{}"]), retries=0)
    assert facts == {} and list(failed) == ["p1s1"]


@pytest.mark.parametrize(
    ("ref", "text", "message"),
    [("R1", "x" + ROYALTY, "extract them again"), ("R9", ROYALTY, "none of the triples")],
)
def test_triples_of_other_references_are_refused_before_any_request(ref, text, message):
    client, embedder = FakeClient([]), FakeEmbedder()
    verifier = RetrievalVerifier(client, embedder, triples=[_triple(ROYALTY, ROYALTY, "royalty")])
    with pytest.raises(ValueError, match=message):
        verifier.plan(_sentences(), [Reference(id=ref, text=text)])
    assert client.prompts == [] and embedder.calls == []


def test_probe_reports_triples_of_other_references(tmp_path, monkeypatch):
    refs = tmp_path / "refs"
    refs.mkdir()
    (refs / "R1.md").write_text(FILLER, encoding="utf-8")
    (tmp_path / "body.md").write_text("版稅。", encoding="utf-8")
    (tmp_path / "golden.json").write_text('{"sentences": []}', encoding="utf-8")
    write_triples([_triple(ROYALTY, ROYALTY, "royalty")], tmp_path / "t.jsonl")
    for name in ("BASE_URL", "API_KEY", "MODEL", "EMBED_MODEL"):
        monkeypatch.setenv(name, "http://localhost")
    paths = {"body": "body.md", "refs": "refs", "golden": "golden.json", "triples": "t.jsonl"}
    options = [x for k, v in paths.items() for x in (f"--{k}", str(tmp_path / v))]
    command = ["probe", *options, "--no-rerank", "--cache-dir", str(tmp_path / "cache")]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 2, result.output
    assert "extract them again" in result.output
