import json

import networkx as nx
import pytest
from typer.testing import CliRunner

from factcheck.cli import app
from factcheck.module.app.text import parse_body
from factcheck.module.cite.graph import KnowledgeGraph
from factcheck.module.cite.probe import NoLLM
from factcheck.module.cite.retrieval import RetrievalVerifier, fuse
from factcheck.module.models import Reference
from tests.test_retrieval import FILLER, FakeEmbedder, FakeReranker

TEXTS = {
    "a": ["Gross margin fell this quarter.", "The harbour stayed quiet."],
    "b": ["Backlog reached $2.6 billion.", "Gross profit is not the point here."],
}


def _graph():
    references, passages = [], []
    for ref, parts in TEXTS.items():
        text = " ".join(parts)
        references.append(Reference(id=ref, text=text))
        passages += [(ref, text.index(p), text.index(p) + len(p)) for p in parts]
    return KnowledgeGraph(references, passages), passages


@pytest.mark.parametrize(
    ("statement", "best"),
    [("毛利率下降", 0), ("積壓達 26 億美元", 2), ("the harbour", 1)],
)
def test_statement_finds_the_passage_with_its_terms(statement, best):
    graph, passages = _graph()
    scores = graph.rank(statement)
    assert max(scores, key=scores.__getitem__) == passages[best]


def test_chinese_figure_and_english_figure_are_one_node():
    graph, _ = _graph()
    assert "#2.6e+09" in graph.terms("26 億美元")


def test_longest_chinese_term_wins():
    graph, _ = _graph()
    assert set(graph.terms("毛利率")) == {"gross", "margin", "gross margin"}


def test_statement_without_known_terms():
    graph, passages = _graph()
    assert graph.rank("嗯") == {}
    scores = graph.rank("嗯", {passages[3]: 1.0})
    assert max(scores, key=scores.__getitem__) == passages[3]


def test_only_passages_of_one_reference_are_neighbours():
    graph, _ = _graph()
    following = [(u, v) for u, v, kind in graph.graph.edges(data="kind") if kind == "next"]
    assert following == [(0, 1), (2, 3)]


def test_fuse_rewards_agreement_and_keeps_every_passage():
    a, b, c = (0, 1), (1, 2), (2, 3)
    assert fuse([a, b, c], [a, b, c]) == [a, b, c]
    assert fuse([a, b, c], [b, c, a])[0] == b
    assert fuse([a, b], [b, a]) == [a, b]  # tie: the first order decides


def test_graph_changes_the_selection_only_when_switched_on():
    # the embedder does not know "royalty" (版稅) and the reranker matches words, so only the graph
    # tells the passages apart
    text = FILLER + "They pay a royalty on every copy. " + FILLER
    sentences = [s for b in parse_body("版稅。") for s in b.sentences]
    reference = Reference(id="r1", text=text)
    target = text.index("royalty")

    def shown(graph: bool, reranker=None) -> bool:
        verifier = RetrievalVerifier(
            NoLLM(),
            FakeEmbedder(),
            reranker,
            top_k=2,
            pad=0,
            graph=graph,
            passage_chars=400,
            passage_overlap=100,
        )
        plans, errors = verifier.plan(sentences, [reference])
        assert errors == []
        return any(a <= target < b for a, b in plans["p1s1", "r1"].ranges or [])

    assert not shown(False)
    assert shown(True)
    assert shown(True, FakeReranker())


def test_graph_run_is_named_in_the_prompt_version():
    names = [
        RetrievalVerifier(NoLLM(), FakeEmbedder(), graph=g).prompt_version for g in (False, True)
    ]
    assert names[0].endswith("+retrieve")
    assert names[1].endswith("+retrieve+graph")


def test_command_writes_a_loadable_graph_and_answers_a_query(tmp_path):
    refs = tmp_path / "refs"
    refs.mkdir()
    (refs / "R1.md").write_text(FILLER + "Gross margin fell. " + FILLER, encoding="utf-8")
    out = tmp_path / "graph.json"
    result = CliRunner().invoke(
        app, ["graph", "--refs", str(refs), "--out", str(out), "--query", "毛利率", "--top", "1"]
    )
    assert result.exit_code == 0, result.output
    assert "Terms: gross, margin, gross margin" in result.output
    loaded = nx.node_link_graph(json.loads(out.read_text(encoding="utf-8")), edges="edges")
    assert loaded.nodes["gross margin"]["kind"] == "term"


def test_command_reads_only_r_md_files(tmp_path):
    command = ["graph", "--refs", str(tmp_path), "--out", str(tmp_path / "graph.json")]
    for name in ("R1.txt", "notes.md"):
        (tmp_path / name).write_text(FILLER, encoding="utf-8")
    assert CliRunner().invoke(app, command).exit_code == 2  # nothing it may read
    (tmp_path / "R1.md").write_text(FILLER, encoding="utf-8")
    assert CliRunner().invoke(app, command).exit_code == 0
    nodes = json.loads((tmp_path / "graph.json").read_text(encoding="utf-8"))["nodes"]
    assert {n["ref"] for n in nodes if n["kind"] == "passage"} == {"R1"}
