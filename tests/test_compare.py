import json

import pytest
from typer.testing import CliRunner

from factcheck.cli import app
from factcheck.module.cite.citations import CitationReport, Tally, score_citations
from factcheck.module.cite.compare import compare
from factcheck.module.models import (
    Annotation,
    Block,
    BlockResult,
    GoldCitation,
    GoldSentence,
    Judgement,
    Label,
    RunMeta,
    Sentence,
    SentenceResult,
)


def _report(*rows: tuple[int, int, int]) -> CitationReport:
    """One (sentences with a source, labeled sentences, system citations) per paragraph; every
    sentence has one golden citation."""
    return CitationReport(
        paragraphs={
            f"p{i}s1": Tally(labeled=n, sourced=k, citations=n, found=k, system_citations=s)
            for i, (k, n, s) in enumerate(rows)
        }
    )


def test_identical_runs_differ_by_exactly_zero():
    run = _report((1, 2, 2), (0, 1, 1), (3, 4, 5))
    result = compare([(run, run)])
    for diff in (result.recall, result.precision):
        assert (diff.delta, diff.low, diff.high) == (0, 0, 0)


def test_hand_computed_values_and_constant_shift():
    # B finds a source for one more of two sentences in EVERY paragraph, so every resample differs
    # by 1/2 in recall and (one quote per paragraph, always right against never right) by 1 in
    # precision
    a = _report((0, 2, 1), (0, 2, 1), (0, 2, 1))
    b = _report((1, 2, 1), (1, 2, 1), (1, 2, 1))
    result = compare([(a, b)])
    assert (result.recall.a, result.recall.b) == (0, 0.5)
    assert (result.recall.delta, result.recall.low, result.recall.high) == (0.5, 0.5, 0.5)
    assert (result.precision.delta, result.precision.low, result.precision.high) == (1, 1, 1)


def test_interval_of_a_hand_enumerable_case():
    # two paragraphs, B wins only in the second: resamples are 11, 12, 21, 22 (1/4 each), i.e.
    # recall differences 0, 1/2, 1/2, 1 -> the 2.5% and 97.5% points are the extremes 0 and 1
    result = compare([(_report((0, 1, 1), (0, 1, 1)), _report((0, 1, 1), (1, 1, 1)))])
    assert result.recall.delta == 0.5
    assert (result.recall.low, result.recall.high) == (0, 1)
    assert compare([(_report((0, 1, 1), (0, 1, 1)), _report((0, 1, 1), (1, 1, 1)))]) == result


def test_articles_are_pooled_by_sentence_and_resampled_separately():
    # article 1: B better by one sentence in each of 2 paragraphs; article 2: no change. Every
    # article keeps its own number of paragraphs, so every resample gives the same difference.
    first = (_report((0, 1, 1), (0, 1, 1)), _report((1, 1, 1), (1, 1, 1)))
    second = (_report((1, 3, 3), (1, 3, 3)), _report((1, 3, 3), (1, 3, 3)))
    result = compare([first, second])
    assert (result.paragraphs, result.fewest) == (4, 2)
    assert (result.recall.a, result.recall.b) == (0.25, 0.5)
    assert (result.recall.low, result.recall.high) == (0.25, 0.25)


def test_more_citations_of_a_sourced_sentence_change_precision_only():
    def run(found: int) -> CitationReport:
        tally = Tally(labeled=1, sourced=1, citations=3, found=found, system_citations=3)
        return CitationReport(paragraphs={"p1s1": tally, "p2s1": tally})

    result = compare([(run(1), run(3))])
    assert (result.recall.a, result.recall.b) == (1, 1)
    assert (result.precision.a, result.precision.b) == (1 / 3, 1)


def test_single_paragraph_articles_have_no_interval():
    # one possible resample: an interval of width 0 would read as perfect certainty
    one = (_report((0, 2, 1)), _report((1, 2, 1)))
    for runs in ([one], [one, one]):
        result = compare(runs)
        assert result.recall.delta == 0.5
        assert (result.recall.low, result.recall.high) == (None, None)


def test_no_system_citation_leaves_precision_undefined():
    result = compare([(_report((0, 1, 0)), _report((1, 1, 1)))])
    assert (result.precision.a, result.precision.b, result.precision.delta) == (None, 1, None)
    assert result.recall.delta == 1


@pytest.mark.parametrize("other", [_report((0, 2, 1)), _report((0, 1, 1), (0, 1, 1)), _report()])
def test_runs_over_different_golden_citations_are_refused(other):
    with pytest.raises(ValueError):
        compare([(_report((0, 1, 1)), other)])


def _annotation(*found: bool) -> Annotation:
    """One paragraph per flag; its only sentence cites R1 (0, 8) if the flag is set."""
    blocks = []
    for i, hit in enumerate(found, start=1):
        sid = f"p{i}s1"
        judgement = Judgement(
            sentence_id=sid,
            ref_id="R1",
            label=Label.SUPPORTED if hit else Label.NOT_ENOUGH_INFO,
            quote="evidence" if hit else None,
            span=(0, 8) if hit else None,
        )
        result = SentenceResult(
            sentence=Sentence(id=sid, text=sid, claim=sid), judgements=[judgement]
        )
        blocks.append(BlockResult(block=Block(kind="paragraph", text="x"), results=[result]))
    return Annotation(
        meta=RunMeta(model="m", prompt_version="v", ref_ids=["R1"], calls=7, elapsed_s=1.5),
        blocks=blocks,
    )


def test_report_counts_per_paragraph_add_up():
    annotation = _annotation(True, False)
    gold = {
        s: GoldSentence(
            id=s, label="partial", citations=[GoldCitation(ref="R1", quote="q", span=(0, 8))]
        )
        for s in ("p1s1", "p2s1")
    }
    report = score_citations(annotation, gold)
    assert report.paragraphs == {
        "p1s1": Tally(labeled=1, sourced=1, citations=1, found=1, system_citations=1),
        "p2s1": Tally(labeled=1, sourced=0, citations=1, found=0, system_citations=0),
    }


def test_compare_command_prints_articles_total_and_cost(tmp_path):
    (tmp_path / "refs").mkdir()
    (tmp_path / "refs" / "R1.md").write_text("the evidence for the claim is here", encoding="utf-8")
    rows = [
        {
            "id": f"p{i}s1",
            "label": "partial",
            "citations": [{"ref": "R1", "quote": "the evidence for the claim"}],
        }
        for i in (1, 2)
    ]
    gold = tmp_path / "golden.json"
    gold.write_text(json.dumps({"sentences": rows}), encoding="utf-8")
    paths = {}
    for name, flags in (("a", (False, True)), ("b", (True, True))):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(_annotation(*flags).model_dump_json(), encoding="utf-8")
    one = ["--a", str(paths["a"]), "--b", str(paths["b"]), "--golden", str(gold)]
    result = CliRunner().invoke(app, ["compare", *one, *one])
    assert result.exit_code == 0, result.output
    assert "ALL (4 paragraphs)" in result.output
    assert result.output.count("A=0.500 B=1.000 B-A=+0.500") == 3  # recall; precision is 1 and 1
    assert "cost A: 7 verifier calls, 1.5s" in result.output
    assert "only 2 paragraphs in an article" in result.output
    rows[0]["sentence"] = "another article"
    gold.write_text(json.dumps({"sentences": rows}), encoding="utf-8")
    other = CliRunner().invoke(app, ["compare", *one])
    assert other.exit_code == 2 and "Cannot score" in other.output
    short = CliRunner().invoke(app, ["compare", *one, "--a", str(paths["a"])])
    assert short.exit_code == 2
