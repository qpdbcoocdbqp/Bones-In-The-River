import json

import pytest
from pydantic import ValidationError

from factcheck.module.app.text import parse_body, unit_spans
from factcheck.module.cite.staged import (
    FindResponse,
    LocateResponse,
    SplitResponse,
    StagedVerifier,
    number_units,
    picks_to_spans,
)
from factcheck.module.models import Label, Reference
from tests.fakes import FakeClient
from tests.test_retrieval import SOURCE, TARGET, FakeEmbedder


def test_unit_spans_are_verbatim_non_overlapping_and_bounded():
    text = "Hello world. This is it!  Next one\nand " + "word " * 120 + "end."
    spans = unit_spans(text, max_chars=100)
    assert all(b - a <= 100 for a, b in spans)
    assert all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))
    assert text[spans[0][0] : spans[0][1]] == "Hello world."
    assert text[spans[1][0] : spans[1][1]] == "This is it!"


def test_picks_to_spans_drops_bad_picks_and_stays_in_one_excerpt():
    text = "One a. Two b. Three c. Four d. " * 4
    ranges = [(0, 30), (60, 90)]
    units = number_units(text, ranges)
    picks = [
        {"first": 2, "last": 3},
        {"first": 3, "last": 2},  # reversed
        {"first": 1, "last": 99},  # outside the units
        "nonsense",
        {"first": 2, "last": 3},  # duplicate
        {"first": 4, "last": 5},  # would run into the next excerpt: cut at its end
    ]
    spans, notes = picks_to_spans(picks, units, ranges)
    assert [text[a:b] for a, b in spans] == ["Two b. Three c.", "Four d."]
    assert len(notes) == 3


def _client(evidence: str, second: str | None = None):
    """LOCATE picks the TARGET unit; SPLIT gives two claims; FIND answers `evidence` for the
    first claim and `second` (default: the same) for the other."""

    def reply(prompt: str) -> str:
        if "Which units state it?" in prompt:
            lines = [line for line in prompt.splitlines() if TARGET in line]
            n = int(lines[0].split("]")[0].lstrip("["))
            return json.dumps({"picks": [{"first": n, "last": n}]})
        if "QUOTE (from" not in prompt:
            return json.dumps({"claims": ["merchants keep customers", "merchants keep brand"]})
        return json.dumps({"evidence": [evidence, evidence if second is None else second]})

    return FakeClient(reply)


def _split_prompts(client: FakeClient) -> list[str]:
    return [p for p in client.prompts if "Which units" not in p and "QUOTE (from" not in p]


def test_staged_pipeline_quotes_from_source_and_confirms_with_evidence():
    client = _client("Merchants keep their own customers and brand.")
    verifier = StagedVerifier(client, FakeEmbedder(), top_k=1, pad=50)
    sentences = [s for b in parse_body("merchants customers brand。") for s in b.sentences]
    result = verifier.verify(sentences, Reference(id="r1", text=SOURCE))
    judgement = result.judgements["p1s1"]
    assert judgement.label is Label.SUPPORTED
    assert judgement.span is not None
    assert SOURCE[judgement.span[0] : judgement.span[1]] == TARGET
    assert result.errors == []
    assert result.calls == 3  # locate, split, find


def test_staged_no_evidence_in_quote_gives_not_enough_info():
    # FIND has no verdict of its own: no claim evidenced in the quote = unrelated, not partial
    client = _client("words the quote never contains")
    verifier = StagedVerifier(client, FakeEmbedder(), top_k=1, pad=50)
    sentences = [s for b in parse_body("merchants customers brand。") for s in b.sentences]
    judgement = verifier.verify(sentences, Reference(id="r1", text=SOURCE)).judgements["p1s1"]
    assert judgement.label is Label.NOT_ENOUGH_INFO
    assert judgement.quote is None and judgement.span is None


def test_staged_evidence_for_some_claims_gives_partial():
    client = _client("Merchants keep their own customers", "words the quote never contains")
    verifier = StagedVerifier(client, FakeEmbedder(), top_k=1, pad=50)
    sentences = [s for b in parse_body("merchants customers brand。") for s in b.sentences]
    result = verifier.verify(sentences, Reference(id="r1", text=SOURCE))
    assert result.judgements["p1s1"].label is Label.PARTIAL


def test_staged_splits_a_sentence_once_for_all_references():
    client = _client("Merchants keep their own customers and brand.")
    verifier = StagedVerifier(client, FakeEmbedder(), top_k=1, pad=50)
    sentences = [s for b in parse_body("merchants customers brand。") for s in b.sentences]
    references = [Reference(id="r1", text=SOURCE), Reference(id="r2", text=SOURCE)]
    verifier.prepare(sentences, references)  # as annotate does: one index over both sources
    first, second = (verifier.verify(sentences, r) for r in references)
    assert len(_split_prompts(client)) == 1
    assert (first.calls, second.calls) == (3, 2)  # the second source reuses the split


def test_staged_counts_no_locate_call_without_units():
    client = _client("unused")
    verifier = StagedVerifier(client, FakeEmbedder(), top_k=1, pad=50)
    sentence = next(s for b in parse_body("merchants customers brand。") for s in b.sentences)
    reference = Reference(id="r1", text=SOURCE)
    (judgement,), calls = verifier._judge_ranges(sentence, reference, [(0, 0)], "r1/p1s1", [])
    assert calls == 0 and client.prompts == []
    assert judgement.label is Label.NOT_ENOUGH_INFO


def test_unit_spans_split_cjk_sentences_without_spaces():
    text = "營收成長5%。毛利率下降！是否持續？" + "未完"
    assert [text[a:b] for a, b in unit_spans(text)] == [
        "營收成長5%。",
        "毛利率下降！",
        "是否持續？",
        "未完",
    ]


def test_unit_spans_keep_closing_quotes_and_brackets():
    text = 'He said "revenue rose 5%." Next (it fell.) Then 「好。」結束'
    assert [text[a:b] for a, b in unit_spans(text)] == [
        'He said "revenue rose 5%."',
        "Next (it fell.)",
        "Then 「好。」",
        "結束",
    ]


def test_unit_spans_never_inverted_on_long_whitespace_runs():
    text = "start" + " " * 700 + "\t" * 400 + "end. 一二三四五" * 80
    spans = unit_spans(text, max_chars=100)
    assert all(a < b for a, b in spans)
    assert all(text[a:b] == text[a:b].strip() for a, b in spans)
    assert all(b - a <= 100 for a, b in spans)
    assert all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))


def test_unit_spans_cut_long_cjk_runs_at_a_comma():
    text = "甲" * 80 + "，" + "乙" * 80
    spans = unit_spans(text, max_chars=100)
    assert [text[a:b] for a, b in spans] == ["甲" * 80 + "，", "乙" * 80]


def test_mark_rejects_staged_without_retrieve(tmp_path):
    from typer.testing import CliRunner

    from factcheck.cli import app

    body = tmp_path / "body.md"
    body.write_text("句子。", encoding="utf-8")
    refs = tmp_path / "refs"
    refs.mkdir()
    args = ["mark", "--body", str(body), "--refs", str(refs), "--out", str(tmp_path / "out")]
    result = CliRunner().invoke(app, [*args, "--no-retrieve", "--staged"])
    assert result.exit_code == 2
    assert "--staged needs --retrieve" in result.output


@pytest.mark.parametrize("answer", [LocateResponse, SplitResponse, FindResponse])
def test_staged_answers_need_their_field(answer):
    with pytest.raises(ValidationError):
        answer.model_validate({})
