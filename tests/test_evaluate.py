import csv
import json
from pathlib import Path

from factcheck.module.app.sheet import sample_sentences, sheet_rows
from factcheck.module.models import (
    Annotation,
    Block,
    BlockResult,
    Judgement,
    Label,
    RunMeta,
    Sentence,
    SentenceResult,
)
from factcheck.module.refer.io import write_label_sheet


def _result(sid: str, *judgements: tuple[str, Label]) -> SentenceResult:
    sentence = Sentence(id=sid, text=sid, claim=sid)
    return SentenceResult(
        sentence=sentence,
        judgements=[
            Judgement(sentence_id=sid, ref_id=ref, label=label, quote="q")
            for ref, label in judgements
        ],
    )


def _annotation(blocks: list[list[SentenceResult]]) -> Annotation:
    meta = RunMeta(model="m", prompt_version="v", ref_ids=["r1", "r2"])
    return Annotation(
        meta=meta,
        blocks=[
            BlockResult(block=Block(kind="paragraph", text=f"para{i}"), results=results)
            for i, results in enumerate(blocks)
        ],
    )


ANNOTATION = _annotation(
    [
        [
            _result("p1s1", ("r1", Label.SUPPORTED)),  # 對：gold full r1
            _result("p1s2", ("r2", Label.SUPPORTED)),  # 來源錯：gold full r1
            _result("p1s3", ("r1", Label.PARTIAL)),  # gold none → 在「任何相關」是 FP
        ],
        [
            _result("p2s1"),  # 系統沒找到，gold full r1 → FN
            _result("p2s2", ("r1", Label.SUPPORTED)),  # 未標註 → 不計
        ],
    ]
)


def test_sample_is_stratified_deterministic_and_in_body_order():
    results = (
        [_result(f"p1s{i}", ("r1", Label.SUPPORTED)) for i in range(1, 5)]
        + [_result(f"p2s{i}", ("r1", Label.PARTIAL)) for i in range(1, 5)]
        + [_result(f"p3s{i}") for i in range(1, 5)]
    )
    annotation = _annotation([results])
    ids = [r.sentence.id for r in sample_sentences(annotation, 6, seed=1)]
    assert len(set(ids)) == 6
    assert [i[:2] for i in ids] == sorted(i[:2] for i in ids)  # 依內文順序
    assert sum(i.startswith("p1") for i in ids) == 2  # 每層 2 句
    assert [r.sentence.id for r in sample_sentences(annotation, 6, seed=1)] == ids


def test_sample_fills_shortfall_from_other_strata():
    results = [_result("p1s1", ("r1", Label.SUPPORTED))] + [_result(f"p3s{i}") for i in range(1, 8)]
    assert len(sample_sentences(_annotation([results]), 6, seed=0)) == 6


def test_sheet_rows_are_blind_by_default_and_show_hints_on_request():
    annotation = _annotation([[_result("p1s1", ("r1", Label.SUPPORTED)), _result("p1s2")]])
    blind = sheet_rows(annotation, n=2)
    assert "system_label" not in blind[0]
    assert blind[0]["gold"] == ""
    assert blind[0]["available_refs"] == "r1;r2"
    hinted = sheet_rows(annotation, n=2, hints=True)
    assert hinted[0]["system_label"] == "supported"
    assert hinted[0]["system_refs"] == "r1"
    assert hinted[1]["system_label"] == "none"


def test_label_sheet_roundtrip_keeps_chinese(tmp_path: Path):
    path = tmp_path / "s.csv"
    row = {"sentence_id": "p1s1", "sentence": "中文句子。", "gold": "", "gold_refs": ""}
    write_label_sheet([row], path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        assert next(csv.DictReader(f))["sentence"] == "中文句子。"


def test_cli_sheet_writes_the_sheet_and_strata(tmp_path: Path):
    from typer.testing import CliRunner

    from factcheck.cli import app

    annotations = tmp_path / "annotations.json"
    annotations.write_text(ANNOTATION.model_dump_json(), encoding="utf-8")
    runner = CliRunner()

    sheet_path = tmp_path / "sheet.csv"
    result = runner.invoke(
        app, ["sheet", "--annotations", str(annotations), "--out", str(sheet_path), "--n", "4"]
    )
    assert result.exit_code == 0, result.output
    with sheet_path.open(encoding="utf-8-sig", newline="") as f:
        assert len(list(csv.DictReader(f))) == 4
    assert (tmp_path / "sheet.strata.json").exists()


def test_cli_sheet_with_nothing_to_sample_exits_cleanly(tmp_path: Path):
    from typer.testing import CliRunner

    from factcheck.cli import app

    empty = _annotation([])
    annotations = tmp_path / "annotations.json"
    annotations.write_text(empty.model_dump_json(), encoding="utf-8")
    result = CliRunner().invoke(
        app, ["sheet", "--annotations", str(annotations), "--out", str(tmp_path / "s.csv")]
    )
    assert result.exit_code == 2
    assert "Cannot create label sheet" in result.output


def test_cli_eval_prints_one_recall_and_precision(tmp_path: Path):
    from typer.testing import CliRunner

    from factcheck.cli import app

    refs = tmp_path / "refs"
    refs.mkdir()
    text = "Intro text here. Merchants keep their own customers and brand. Outro."
    (refs / "r1.md").write_text(text, encoding="utf-8")
    quote = "Merchants keep their own customers"
    start = text.index(quote)
    cited: dict[str, object] = {"label": "full", "single_passage_full": True}
    cited["citations"] = [{"ref": "r1", "quote": quote, "alone": True}]
    golden = tmp_path / "golden.json"
    golden.write_text(
        json.dumps({"sentences": [{"id": "p1s1", **cited}, {"id": "p1s2", **cited}]}),
        encoding="utf-8",
    )
    right, wrong = (_result(sid, ("r1", Label.SUPPORTED)) for sid in ("p1s1", "p1s2"))
    right.judgements[0].span = (start, start + len(quote))
    wrong.judgements[0].span = (0, 10)  # right source, wrong passage
    annotations = tmp_path / "annotations.json"
    annotations.write_text(_annotation([[right, wrong]]).model_dump_json(), encoding="utf-8")

    runner = CliRunner()
    args = ["eval", "--annotations", str(annotations), "--golden", str(golden)]
    ok = runner.invoke(app, args)
    assert ok.exit_code == 0, ok.output
    assert "Recall=0.50 (1/2 sentences with a source)" in ok.output
    assert "precision=0.50 (1/2 system citations)" in ok.output
    assert ok.output.count("precision=") == 1
    assert runner.invoke(app, [*args, "--min-recall", "0.4"]).exit_code == 0
    assert runner.invoke(app, [*args, "--min-recall", "0.9"]).exit_code == 1
