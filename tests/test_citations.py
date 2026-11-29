import json

from factcheck.module.cite.citations import (
    CORRECT,
    FALSE_POSITIVE,
    MISSED_JUDGEMENT,
    MISSED_RETRIEVAL,
    OVER_STRICT,
    UNLOCATED,
    WRONG_PASSAGE,
    WRONG_SOURCE,
    intersection_length,
    score_citations,
    union_length,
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


def test_span_arithmetic():
    assert union_length([(0, 10), (5, 20), (30, 31)]) == 21
    assert intersection_length([(0, 10), (5, 20)], [(15, 40)]) == 5
    assert intersection_length([(0, 5)], [(5, 9)]) == 0


def test_correct_quote_overlapping_gold_counts_as_strict_hit():
    annotation = _annotation(("s1", [_judgement("s1", "r1", span=(120, 170))]))
    report = score_citations(annotation, {"s1": _full("s1")})
    assert report.counts[CORRECT] == 1 and report.tp_strict == 1 and report.tp_id == 1
    assert report.char_precision == 30 / 50 and report.char_recall == 30 / 50
    assert report.errors == []


def test_right_source_wrong_passage_is_id_hit_but_not_strict():
    annotation = _annotation(("s1", [_judgement("s1", "r1", span=(500, 560))]))
    report = score_citations(annotation, {"s1": _full("s1")})
    assert report.counts[WRONG_PASSAGE] == 1
    assert report.by_id.recall == 1.0 and report.strict.recall == 0.0
    assert report.hit_rate == 0.0


def test_wrong_source_and_false_positive():
    annotation = _annotation(
        ("s1", [_judgement("s1", "r2", span=(0, 40))]),
        ("s2", [_judgement("s2", "r1", span=(0, 40))]),
    )
    gold = {"s1": _full("s1"), "s2": GoldSentence(id="s2", label="none")}
    report = score_citations(annotation, gold)
    assert report.counts[WRONG_SOURCE] == 1 and report.counts[FALSE_POSITIVE] == 1
    assert report.system_full == 2 and report.gold_full == 1


def test_multi_passage_full_is_not_single_full():
    gold = GoldSentence(
        id="s1",
        label="full",
        single_passage_full=False,
        citations=[GoldCitation(ref="r1", quote="g", span=(0, 10))],
    )
    annotation = _annotation(("s1", [_judgement("s1", "r1", span=(0, 10))]))
    assert score_citations(annotation, {"s1": gold}).counts[FALSE_POSITIVE] == 1
    assert gold.row().level == "partial"


def test_downgraded_by_recheck_is_over_strict():
    partial = _judgement("s1", "r1", label=Label.PARTIAL, span=(100, 150), note="Missing: x")
    dropped = _judgement(
        "s2", "r1", label=Label.NOT_ENOUGH_INFO, note="Recheck: the quote is unrelated"
    )
    report = score_citations(
        _annotation(("s1", [partial]), ("s2", [dropped])),
        {"s1": _full("s1"), "s2": _full("s2")},
    )
    assert report.counts[OVER_STRICT] == 2


def test_missed_retrieval_vs_missed_judgement():
    not_shown = _judgement("s1", "r1", label=Label.NOT_ENOUGH_INFO, shown=[(0, 90)])
    shown = _judgement("s2", "r1", label=Label.NOT_ENOUGH_INFO, shown=[(50, 400)])
    whole = _judgement("s3", "r1", label=Label.NOT_ENOUGH_INFO)  # full-text mode: shown=None
    report = score_citations(
        _annotation(("s1", [not_shown]), ("s2", [shown]), ("s3", [whole])),
        {sid: _full(sid) for sid in ("s1", "s2", "s3")},
    )
    assert report.counts[MISSED_RETRIEVAL] == 1 and report.counts[MISSED_JUDGEMENT] == 2
    assert (report.retrieval_shown, report.retrieval_pairs) == (1, 2)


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
    assert loaded["p1s1"].row().refs == {"r1"}
    assert loaded["p1s2"].row().level == "none"


def test_unlocated_gold_quote_is_its_own_category_and_keeps_id_tp():
    gold = {"s1": _full("s1", span=None), "s2": _full("s2", span=None)}
    annotation = _annotation(
        ("s1", [_judgement("s1", "r1", span=(0, 40))]),
        ("s2", [_judgement("s2", "r1", label=Label.NOT_ENOUGH_INFO, shown=[])]),
    )
    report = score_citations(annotation, gold)
    assert report.counts[UNLOCATED] == 2
    assert report.tp_id == 1 and report.tp_strict == 0
    assert report.counts[MISSED_RETRIEVAL] == 0 and report.retrieval_pairs == 0
