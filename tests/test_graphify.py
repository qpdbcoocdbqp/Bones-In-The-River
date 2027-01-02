import json

import numpy as np
import pytest
from typer.testing import CliRunner

from factcheck.cli import app
from factcheck.module.app.text import parse_body
from factcheck.module.cite.graphify import GraphifyGraph, piece_name, write_corpus
from factcheck.module.cite.probe import NoLLM
from factcheck.module.cite.retrieval import RetrievalVerifier, fuse
from factcheck.module.cite.triples import Triple
from factcheck.module.models import Reference
from tests.fakes import FakeClient
from tests.test_retrieval import FILLER, FakeEmbedder


class AxisEmbedder:
    """Every concept of the test graph has its own direction."""

    model = "axis"

    def embed(self, texts, *, query=False):
        axes = {"royalty rate": 0, "harbour": 1, "licence": 2}
        return [np.eye(3)[axes[t]].tolist() for t in texts]


def _graph_file(path, nodes, links=()):
    data = {
        "nodes": [{"id": i, "label": label, "source_file": f} for i, label, f in nodes],
        "links": [{"source": a, "target": b} for a, b in links],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


TEXT = "The harbour is quiet. " + "The royalty rate went up. " + "Nothing else."
PASSAGES = [("R1", 0, 21), ("R1", 22, 47), ("R1", 48, 61)]


def _graph(path, nodes, links=()):
    reference = Reference(id="R1", text=TEXT)
    return GraphifyGraph(_graph_file(path, nodes, links), [reference], PASSAGES, AxisEmbedder())


def test_corpus_names_say_where_each_piece_is(tmp_path):
    text = "A sentence of the reference. " * 300
    written = write_corpus([Reference(id="R1", text=text)], tmp_path / "corpus")
    files = sorted((tmp_path / "corpus" / "R1").iterdir())
    assert len(files) == written > 1
    for file in files:
        start, end = map(int, file.stem.split("-")[:2])
        assert file.read_text(encoding="utf-8").strip() == text[start:end].strip()


def test_corpus_folder_must_be_empty(tmp_path):
    (tmp_path / "old.md").write_text("old", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        write_corpus([Reference(id="R1", text=TEXT)], tmp_path)


def test_passage_naming_the_closest_concept_wins(tmp_path):
    nodes = [
        ("a", "Royalty rates", f"R1/{piece_name(TEXT, 0, 61)}"),
        ("b", "Harbour", f"R1/{piece_name(TEXT, 0, 61)}"),
    ]
    scores = _graph(tmp_path / "g.json", nodes).rank(np.array([1, 0, 0], dtype=np.float32))
    assert max(scores, key=scores.__getitem__) == PASSAGES[1]


def test_a_related_concept_lifts_its_passage(tmp_path):
    nodes = [
        (
            "a",
            "Licence",
            "R1\\" + piece_name(TEXT, 48, 61),
        ),  # graphify on Windows; the word is not there
        ("b", "Harbour", f"R1/{piece_name(TEXT, 0, 61)}"),
    ]
    asked = np.array([0, 0, 1], dtype=np.float32)
    alone = _graph(tmp_path / "a.json", nodes).rank(asked)
    linked = _graph(tmp_path / "b.json", nodes, [("a", "b")]).rank(asked)
    assert max(alone, key=alone.__getitem__) == PASSAGES[2]
    assert linked[PASSAGES[0]] > alone[PASSAGES[0]]


def test_graph_of_other_references_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no node of these references"):
        _graph(tmp_path / "g.json", [("a", "Harbour", f"R9/{piece_name(TEXT, 0, 61)}")])


def test_graph_of_another_text_with_the_same_id_is_an_error(tmp_path):
    other = TEXT.replace("harbour", "station")
    with pytest.raises(ValueError, match="another text of R1"):
        _graph(tmp_path / "g.json", [("a", "Harbour", f"R1/{piece_name(other, 0, 61)}")])


def test_wrong_graph_fails_before_any_llm_call(tmp_path):
    text = "They pay a royalty on every copy."
    triple = Triple(
        subject="a", relation="b", object="c", quote=text, ref="r1", start=0, end=len(text)
    )
    client = FakeClient([])
    verifier = RetrievalVerifier(
        client,
        FakeEmbedder(),
        triples=[triple],
        graphify=_graph_file(tmp_path / "g.json", []),
    )
    sentences = [s for b in parse_body("版稅。") for s in b.sentences]
    with pytest.raises(ValueError, match="no node of these references"):
        verifier.plan(sentences, [Reference(id="r1", text=text)])
    assert client.prompts == []


def test_weights_scale_a_vote():
    a, b, c = (0, 1), (1, 2), (2, 3)
    assert fuse([a, b, c], [c, b, a], weights=[0.0]) == [a, b, c]
    assert fuse([a, b, c], [c, b, a], weights=[2.0]) == [c, b, a]


def test_weight_decides_whether_graphify_changes_the_selection(tmp_path):
    text = FILLER + "They pay a royalty on every copy. " + FILLER
    target = text.index("royalty")
    path = _graph_file(
        tmp_path / "g.json", [("a", "royalty", f"r1/{piece_name(text, 0, len(text))}")]
    )
    sentences = [s for b in parse_body("版稅。") for s in b.sentences]

    def shown(weight):
        verifier = RetrievalVerifier(
            NoLLM(),
            FakeEmbedder(),
            top_k=1,
            pad=0,
            passage_chars=400,
            passage_overlap=100,
            graphify=path,
            graphify_weight=weight,
        )
        plans, errors = verifier.plan(sentences, [Reference(id="r1", text=text)])
        assert errors == []
        return any(a <= target < b for a, b in plans["p1s1", "r1"].ranges or [])

    assert not shown(0)
    assert shown(20)  # one place first has to outweigh six places in the cosine order


def test_run_is_named_in_the_prompt_version(tmp_path):
    path = tmp_path / "g.json"
    verifier = RetrievalVerifier(NoLLM(), FakeEmbedder(), graphify=path, graphify_weight=0.25)
    assert verifier.prompt_version.endswith("+retrieve+graphify0.25")


def test_corpus_command(tmp_path):
    refs = tmp_path / "refs"
    refs.mkdir()
    (refs / "R1.md").write_text(FILLER, encoding="utf-8")
    command = ["graphify-corpus", "--refs", str(refs), "--out", str(tmp_path / "corpus")]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 0, result.output
    assert list((tmp_path / "corpus" / "R1").glob("*.md"))
    assert CliRunner().invoke(app, command).exit_code == 2  # already written
