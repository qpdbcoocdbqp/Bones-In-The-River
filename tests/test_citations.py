import json
from collections import Counter

import pytest

from factcheck.module.cite.citations import (
    MISSED_JUDGEMENT,
    MISSED_RETRIEVAL,
    OVER_STRICT,
    SHARED_QUOTE,
    UNLOCATED,
    WRONG_PASSAGE,
    check_same_article,
    score_citations,
)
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
from factcheck.module.refer.io import read_golden


def _counts(report):
    return Counter(e.category for e in report.errors)


def _judgement(sid, ref, label=Label.SUPPORTED, span=None, note="", shown=None):
    return Judgement(
        sentence_id=sid,
        ref_id=ref,
        label=label,
        quote="q" if span else None,
        span=span,
        note=note,
        shown=shown,
    )


def _annotation(*results: tuple[str, list[Judgement]]) -> Annotation:
    return Annotation(
        meta=RunMeta(model="m", prompt_version="v", ref_ids=["r1", "r2"]),
        blocks=[
            BlockResult(
                block=Block(kind="paragraph", text="x"),
                results=[
                    SentenceResult(sentence=Sentence(id=sid, text=sid, claim=sid), judgements=js)
                    for sid, js in results
                ],
            )
        ],
    )


def _full(sid, ref="r1", span=(100, 150)) -> GoldSentence:
    return GoldSentence(
        id=sid,
        label="full",
        single_passage_full=True,
        citations=[GoldCitation(ref=ref, quote="g", span=span, alone=True)],
    )


def test_correct_quote_overlapping_gold_counts_as_strict_hit():
    annotation = _annotation(("s1", [_judgement("s1", "r1", span=(120, 170))]))
    report = score_citations(annotation, {"s1": _full("s1")})
    assert report.precision == 1.0 and report.recall == 1.0
    assert report.errors == []


def test_right_source_wrong_passage_is_not_a_hit():
    annotation = _annotation(("s1", [_judgement("s1", "r1", span=(500, 560))]))
    report = score_citations(annotation, {"s1": _full("s1")})
    assert _counts(report)[WRONG_PASSAGE] == 1
    assert report.precision == 0.0 and report.recall == 0.0


def test_quote_that_only_touches_the_gold_passage_is_not_a_hit():
    annotation = _annotation(("s1", [_judgement("s1", "r1", span=(50, 100))]))
    assert score_citations(annotation, {"s1": _full("s1")}).found == 0


def test_sentence_without_citation_is_not_labeled():
    none = {"s1": GoldSentence(id="s1", label="none")}
    annotation = _annotation(("s1", [_judgement("s1", "r1", span=(0, 40))]))
    report = score_citations(annotation, none)
    assert (report.citations, report.system_citations, report.errors) == (0, 0, [])
    assert report.precision is None and report.recall is None


def test_wrong_source_counts_against_precision_and_uncited_only_against_recall():
    annotation = _annotation(
        ("s1", [_judgement("s1", "r1", span=(120, 170))]),
        ("s2", [_judgement("s2", "r2", span=(0, 40))]),
        ("s3", [_judgement("s3", "r1", label=Label.NOT_ENOUGH_INFO, shown=[(0, 400)])]),
    )
    report = score_citations(annotation, {sid: _full(sid) for sid in ("s1", "s2", "s3")})
    assert (report.found, report.citations) == (1, 3)
    assert report.system_citations == 2 and report.precision == 0.5
    assert _counts(report) == {MISSED_RETRIEVAL: 1, MISSED_JUDGEMENT: 1}


def test_one_found_citation_gives_the_sentence_a_source():
    gold = GoldSentence(
        id="s1",
        label="partial",
        citations=[
            GoldCitation(ref="r1", quote="g", span=(0, 10)),
            GoldCitation(ref="r1", quote="h", span=(300, 310)),
            GoldCitation(ref="r2", quote="i", span=(50, 60)),
            GoldCitation(ref="r2", quote="j", span=None),
        ],
    )
    cited = [
        _judgement("s1", "r1", span=(5, 8)),
        _judgement("s1", "r2", label=Label.PARTIAL, span=(55, 80)),
    ]
    report = score_citations(_annotation(("s1", cited)), {"s1": gold})
    assert (report.found, report.citations) == (2, 4)
    assert (report.sourced, report.labeled, report.recall) == (1, 1, 1.0)
    assert report.precision == 1.0  # both system quotes are right
    assert _counts(report) == {WRONG_PASSAGE: 1, UNLOCATED: 1}


def test_every_wrong_quote_of_a_sentence_lowers_precision():
    cited = [_judgement("s1", "r1", span=(0, 10)), _judgement("s1", "r2", span=(0, 10))]
    report = score_citations(_annotation(("s1", cited)), {"s1": _cites("s1", (0, 10))})
    assert report.recall == 1.0 and report.precision == 0.5


def _cites(sid, *spans):
    return GoldSentence(
        id=sid,
        label="partial",
        citations=[GoldCitation(ref="r1", quote="g", span=span) for span in spans],
    )


def test_one_quote_finds_only_one_citation():
    annotation = _annotation(("s1", [_judgement("s1", "r1", span=(0, 100))]))
    report = score_citations(annotation, {"s1": _cites("s1", (10, 20), (50, 60))})
    assert (report.found, report.citations) == (1, 2)
    assert _counts(report) == {SHARED_QUOTE: 1}


def test_matching_finds_as_many_citations_as_possible():
    wide, narrow = (0, 100), (10, 20)  # citation 1 fits both quotes, citation 2 only the wide one
    cited = [_judgement("s1", "r1", span=wide), _judgement("s1", "r1", span=narrow)]
    report = score_citations(_annotation(("s1", cited)), {"s1": _cites("s1", (10, 20), (50, 60))})
    assert (report.found, report.citations) == (2, 2)


def test_same_passage_must_be_found_for_each_sentence():
    annotation = _annotation(("s1", [_judgement("s1", "r1", span=(0, 10))]), ("s2", []))
    gold = {sid: _cites(sid, (0, 10)) for sid in ("s1", "s2")}
    report = score_citations(annotation, gold)
    assert (report.found, report.citations) == (1, 2)
    assert (report.sourced, report.labeled, report.recall) == (1, 2, 0.5)


def test_quote_dropped_by_recheck_is_over_strict():
    dropped = _judgement(
        "s1", "r1", label=Label.NOT_ENOUGH_INFO, note="Recheck: the quote is unrelated"
    )
    report = score_citations(_annotation(("s1", [dropped])), {"s1": _full("s1")})
    assert _counts(report)[OVER_STRICT] == 1


def test_missed_retrieval_vs_missed_judgement():
    not_shown = _judgement("s1", "r1", label=Label.NOT_ENOUGH_INFO, shown=[(0, 90)])
    shown = _judgement("s2", "r1", label=Label.NOT_ENOUGH_INFO, shown=[(50, 400)])
    whole = _judgement("s3", "r1", label=Label.NOT_ENOUGH_INFO)  # full-text mode: shown=None
    report = score_citations(
        _annotation(("s1", [not_shown]), ("s2", [shown]), ("s3", [whole])),
        {sid: _full(sid) for sid in ("s1", "s2", "s3")},
    )
    assert _counts(report)[MISSED_RETRIEVAL] == 1 and _counts(report)[MISSED_JUDGEMENT] == 2


def test_read_golden_locates_quotes(tmp_path):
    refs = tmp_path / "refs"
    refs.mkdir()
    text = "Intro text here. Merchants keep their own customers and brand. Outro."
    (refs / "r1.md").write_text(text, encoding="utf-8")
    golden = {
        "refs": ["r1"],
        "sentences": [
            {
                "id": "p1s1",
                "sentence": "x",
                "label": "full",
                "single_passage_full": True,
                "citations": [
                    {"ref": "r1", "quote": "merchants keep their own customers", "alone": True}
                ],
            },
            {"id": "p1s2", "sentence": "y", "label": "none", "citations": None},
        ],
    }
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(golden), encoding="utf-8")
    loaded = read_golden(path, refs)
    span = loaded["p1s1"].citations[0].span
    assert span is not None and text[span[0] : span[1]] == "Merchants keep their own customers"
    assert loaded["p1s1"].single_passage_full and loaded["p1s2"].label == "none"


def test_unlocated_gold_quote_is_its_own_category_and_not_a_hit():
    gold = {"s1": _full("s1", span=None), "s2": _full("s2", span=None)}
    annotation = _annotation(
        ("s1", [_judgement("s1", "r1", span=(0, 40))]),
        ("s2", [_judgement("s2", "r1", label=Label.NOT_ENOUGH_INFO, shown=[])]),
    )
    report = score_citations(annotation, gold)
    assert _counts(report)[UNLOCATED] == 2
    assert report.found == 0
    assert _counts(report)[MISSED_RETRIEVAL] == 0


def test_golden_of_another_text_is_refused():
    run = _annotation(("s1", []), ("s2", []))  # the text of a sentence is its id
    same = {sid: _full(sid).model_copy(update={"sentence": f" {sid}\n"}) for sid in ("s1", "s2")}
    check_same_article(run, same)
    changed = same | {"s2": same["s2"].model_copy(update={"sentence": "edited"})}
    with pytest.raises(ValueError, match="differ from the checked article: s2"):
        check_same_article(run, changed)


def test_only_a_windowed_run_may_lack_golden_sentences():
    run = _annotation(("s1", []))
    golden = {sid: _full(sid) for sid in ("s1", "s2")}
    with pytest.raises(ValueError, match="not in the checked article: s2"):
        check_same_article(run, golden)
    run.meta.window = (0, 1)
    check_same_article(run, golden)
