import json

import pytest
from typer.testing import CliRunner

from factcheck import cli
from factcheck.module.cite.graph import KnowledgeGraph
from factcheck.module.cite.triples import Triple, extract, read_triples, write_triples
from factcheck.module.models import Reference
from factcheck.module.utils.llm import LLMTransportError
from tests.fakes import FakeClient
from tests.test_retrieval import FILLER

FACT = "The studio keeps ten percent of every ticket."


def _found(quote=FACT, subject="The studio", **changes):
    fact = {"subject": subject, "relation": "keeps", "object": "ten percent", "quote": quote}
    return fact | {"subject_zh": "片場", "object_zh": "一成"} | changes


def _answer(*triples):
    return json.dumps({"triples": list(triples)})


def _triple(text, **changes):
    fact = {
        "subject": "The studio",
        "relation": "keeps",
        "object": "ten percent",
        "subject_zh": "片場",
        "object_zh": "一成",
    }
    start = text.index(FACT)
    span = {"ref": "R1", "start": start, "end": start + len(FACT), "quote": FACT}
    return Triple(**(fact | span | changes))


def test_only_triples_whose_quote_is_in_the_source_are_kept():
    text = FILLER + FACT
    invented = _found(quote="The studio lost a fortune on its last three movies.")
    client = FakeClient([_answer(_found(), invented, _found(object=""), {"subject": "x"})])
    result = extract([Reference(id="R1", text=text)], client, chunk_chars=5000)
    assert result.dropped == 3
    (triple,) = result.triples
    assert text[triple.start : triple.end] == triple.quote == FACT.rstrip(".")
    assert (triple.subject_zh, triple.object_zh) == ("片場", "一成")


def test_a_fact_in_the_overlap_of_two_pieces_counts_once():
    text = "a" * 440 + " " + FACT + " " + "b" * 440
    client = FakeClient(lambda prompt: _answer(_found()) if FACT in prompt else _answer())
    result = extract([Reference(id="R1", text=text)], client, chunk_chars=520, overlap=150)
    assert sum(FACT in p for p in client.prompts) == 2
    assert len(result.triples) == 1


def test_unusable_answer_is_reported_and_the_rest_continues():
    references = [Reference(id=r, text=FACT) for r in ("R1", "R2")]
    result = extract(references, FakeClient(["no json", _answer(_found())]), retries=0)
    assert [e.split("[")[0] for e in result.errors] == ["R1"]
    assert [t.ref for t in result.triples] == ["R2"]


def test_limit_sends_only_the_first_pieces():
    client = FakeClient(lambda _: _answer())
    references = [Reference(id=r, text=FACT) for r in ("R1", "R2", "R3")]
    assert extract(references, client, limit=2).pieces == len(client.prompts) == 2


def test_file_round_trip(tmp_path):
    triples = [_triple(FACT, subject_zh="片場\u2028")]
    write_triples(triples, tmp_path / "t.jsonl")
    assert read_triples(tmp_path / "t.jsonl") == triples


def test_chinese_name_leads_to_the_passage_that_states_the_fact():
    text = FILLER + FACT + " " + FILLER
    a = text.index(FACT)
    passages = [("R1", 0, a), ("R1", a, a + len(FACT)), ("R1", a + len(FACT), len(text))]
    reference = Reference(id="R1", text=text)
    assert KnowledgeGraph([reference], passages).rank("片場") == {}
    graph = KnowledgeGraph([reference], passages, [_triple(text)])
    scores = graph.rank("片場")
    assert max(scores, key=scores.__getitem__) == passages[1]
    edge = graph.graph.edges["@the studio", "@ten percent"]
    assert edge["facts"] == [["The studio", "keeps", "ten percent"]]


def test_triples_of_a_changed_reference_are_refused():
    changed = Reference(id="R1", text="x" + FACT)
    with pytest.raises(ValueError, match="extract them again"):
        KnowledgeGraph([changed], [("R1", 0, 40)], [_triple(FACT)])


def test_command_writes_nothing_when_the_server_is_down(tmp_path, monkeypatch):
    def down(*_, **__):
        raise LLMTransportError("down")

    monkeypatch.setattr(cli.OpenAICompatClient, "_fetch", down)
    for name in ("BASE_URL", "API_KEY", "MODEL"):
        monkeypatch.setenv(name, "http://localhost")
    (tmp_path / "R1.md").write_text(FILLER, encoding="utf-8")
    out = tmp_path / "t.jsonl"
    command = ["triples", "--refs", str(tmp_path), "--out", str(out), "--cache-dir", str(tmp_path)]
    result = CliRunner().invoke(cli.app, command)
    assert result.exit_code == 2
    assert "run again to continue" in result.output
    assert not out.exists()


@pytest.mark.parametrize(
    ("name", "kept"),
    [("speaker", 0), ("The company", 0), ("they", 0), ("Figma", 1), ("company culture", 1)],
)
def test_names_that_point_at_nobody_are_dropped(name, kept):
    client = FakeClient([_answer(_found(subject=name))])
    result = extract([Reference(id="R1", text=FACT)], client)
    assert (len(result.triples), result.dropped) == (kept, 1 - kept)


def test_answer_without_the_triples_field_is_an_error():
    result = extract([Reference(id="R1", text=FACT)], FakeClient([json.dumps(_found())]), retries=0)
    assert result.triples == [] and len(result.errors) == 1


def test_file_without_triples_is_refused(tmp_path):
    (tmp_path / "t.jsonl").write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="holds no triples"):
        read_triples(tmp_path / "t.jsonl")


def test_detailed_facts_show_the_opening_and_get_a_period():
    said = "We expect it to reach ten percent next year."
    text = "Interview with Ann Lee of Studio X. " + FILLER + said
    fact = _found(
        quote=said, subject="Studio X", object="ten percent", metric="margin", time="next year"
    )
    client = FakeClient(lambda p: _answer(fact) if said in p else _answer())
    reference = Reference(id="R1", text=text, as_of="2026-09")
    result = extract([reference], client, detailed=True, chunk_chars=1500)
    (triple,) = result.triples
    assert (triple.as_of, triple.period) == ("2026-09", "2027")
    assert triple.phrase == "Studio X margin keeps ten percent 2027"
    last = client.prompts[-1]
    assert "Ann Lee" in last.split("</opening>")[0] and "Date: 2026-09" in last
    assert last.split("<before>\n")[1].split("\n</before>")[0] in text


def test_plain_triples_keep_their_phrase_and_prompt():
    client = FakeClient([_answer(_found())])
    (triple,) = extract([Reference(id="R1", text=FACT, as_of="2026")], client).triples
    assert triple.phrase == "The studio keeps ten percent"
    assert "<opening>" not in client.prompts[0]


def test_a_time_the_source_does_not_say_is_dropped():
    client = FakeClient([_answer(_found(time="Q2 2026"))])
    (triple,) = extract(
        [Reference(id="R1", text=FACT, as_of="2026")], client, detailed=True
    ).triples
    assert (triple.time, triple.period) == ("", "")


def test_facts_that_differ_only_in_metric_are_both_kept():
    both = [_found(metric=m) for m in ("revenue", "backlog")]
    client = FakeClient([_answer(*both)])
    result = extract([Reference(id="R1", text=FACT)], client, detailed=True)
    assert [t.metric for t in result.triples] == ["revenue", "backlog"]


def test_time_is_found_across_a_line_break():
    text = "The studio will keep ten percent next\nyear."
    fact = _found(quote=text, time="next year", kind="guidance")
    reference = Reference(id="R1", text=text, as_of="2026")
    (triple,) = extract([reference], FakeClient([_answer(fact)]), detailed=True).triples
    assert triple.period == "2027"


def test_metric_is_reached_by_its_chinese_name():
    triple = _triple(FACT, metric="gross margin", metric_zh="毛利率")
    graph = KnowledgeGraph([Reference(id="R1", text=FACT)], [("R1", 0, len(FACT))], [triple])
    assert "@gross margin" in graph.terms("毛利率")
