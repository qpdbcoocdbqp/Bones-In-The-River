"""Tune how much each ranking counts when passages are chosen for the judge (no LLM calls).

For every weight setting: how many golden quotes lie entirely in the text the judge would read.
Weights are chosen on all articles but one and scored on that one (leave one article out), so the
number reported as held out never saw the article it is measured on.

    PYTHONUTF8=1 PYTHONPATH=src python scripts/tune_votes.py \
        --graphs out/graphify_gemma coreweave figma shopify taketwo
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

from factcheck.module.app.text import parse_body
from factcheck.module.cite.graph import KnowledgeGraph
from factcheck.module.cite.graphify import GraphifyGraph
from factcheck.module.cite.index import load_or_build
from factcheck.module.cite.probe import NoLLM
from factcheck.module.cite.retrieval import (
    _RANK_SMOOTHING,
    RetrievalVerifier,
    _graph_scores,
    merge_ranges,
)
from factcheck.module.refer.io import (
    MIN_REF_CHARS,
    load_body,
    load_references,
    read_golden,
    screen_references,
)
from factcheck.module.utils.cache import DiskCache
from factcheck.module.utils.embed import OpenAICompatEmbedder, make_reranker

VOTERS = ("rerank", "cosine", "graph", "graphify")
TOP_K = (3, 5, 8, 16)
TUNE_ON = (3, 5, 8)  # depths whose hits are summed when choosing weights: less noise than one
RECALL_K, CHARS, OVERLAP, PAD = 120, 800, 200, 200


def load(name: str, graphs: Path, cache_dir: Path):
    """Per golden quote: paragraph, span, the passages of its reference and their ranks."""
    folder = Path("examples") / name
    cache = DiskCache(cache_dir / "embed.sqlite3")
    embedder, reranker = OpenAICompatEmbedder(cache=cache), make_reranker(cache=cache)
    assert reranker is not None, "set RERANK_MODEL"
    refs, _ = screen_references(load_references(folder / "refs"), folder / "refs", MIN_REF_CHARS)
    golden = read_golden(folder / "golden.json", folder / "refs")
    paragraphs = [b.sentences for b in parse_body(load_body(folder / "body.md"))]
    sentences = [s for p in paragraphs for s in p]
    paragraph = {s.id: i for i, p in enumerate(paragraphs) for s in p}
    texts = {r.id: r.text for r in refs}
    index, _ = load_or_build(refs, embedder, CHARS, OVERLAP, cache_dir / "index")
    verifier = RetrievalVerifier(NoLLM(), embedder, reranker, index_dir=cache_dir / "index")
    claims = verifier._claim_matrix(sentences)
    terms = KnowledgeGraph(refs, index.passages())
    concepts = GraphifyGraph(
        graphs / name / "graphify-out" / "graph.json", refs, index.passages(), embedder
    )
    quotes, lost = [], []
    for s, vector, hits in zip(sentences, claims, index.search(claims, RECALL_K), strict=True):
        gold = golden.get(s.id)
        by_ref: dict[str, list] = {}
        for c in gold.citations if gold else []:
            by_ref.setdefault(c.ref, []).append(c)
        if not by_ref:
            continue
        by_graph, by_graphify = _graph_scores(terms, s, hits), concepts.rank(vector)
        for ref, citations in by_ref.items():
            spans = [(h.start, h.end) for h in hits if h.ref_id == ref]
            located = [c.span for c in citations if spans and c.span is not None]
            lost += [paragraph[s.id]] * (len(citations) - len(located))
            if not located:
                continue
            scores = reranker.rerank(s.claim, [texts[ref][a:b] for a, b in spans])
            first = sorted(range(len(spans)), key=lambda i: -scores[i])
            orders = [first, list(range(len(spans)))]
            orders += [
                sorted(first, key=lambda i: -v.get((ref, *spans[i]), 0.0))
                for v in (by_graph, by_graphify)
            ]
            ranks = np.empty((len(VOTERS), len(spans)))
            for row, order in zip(ranks, orders, strict=True):
                row[order] = np.arange(len(spans))
            quotes.append((paragraph[s.id], located, spans, len(texts[ref]), ranks))
    return quotes, lost, len(paragraphs)


def hits_of(article, weights) -> tuple[np.ndarray, int]:
    """(paragraph x top_k) golden quotes shown, and characters shown at top 5 for gold pairs."""
    quotes, _, paragraphs = article
    found, chars = np.zeros((paragraphs, len(TOP_K))), 0
    for p, located, spans, length, ranks in quotes:
        votes = np.asarray(weights) @ (1 / (_RANK_SMOOTHING + ranks))
        order = np.lexsort((ranks[0], -votes))
        for j, k in enumerate(TOP_K):
            ranges = merge_ranges(
                [(max(0, spans[i][0] - PAD), min(length, spans[i][1] + PAD)) for i in order[:k]]
            )
            found[p, j] += sum(any(a <= x and y <= b for a, b in ranges) for x, y in located)
            chars += sum(b - a for a, b in ranges) if k == 5 else 0
    return found, chars


def interval(change: list[np.ndarray]) -> str:
    """95% bootstrap interval of a change in quotes, paragraphs redrawn within each article."""
    rng = np.random.default_rng(0)
    draws = sum(c[rng.integers(0, len(c), (5000, len(c)))].sum(axis=1) for c in change)
    low, high = np.percentile(draws, [2.5, 97.5])
    return f"{sum(c.sum() for c in change):+.0f} [{low:+.0f}, {high:+.0f}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("articles", nargs="+")
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("out/.cache"))
    parser.add_argument(
        "--steps", default="0,0.05,0.1,0.25,0.5,1", help="weights tried next to rerank 1"
    )
    args = parser.parse_args()
    steps = [float(x) for x in args.steps.split(",")]
    data = {name: load(name, args.graphs, args.cache_dir) for name in args.articles}
    total = {n: sum(len(q[1]) for q in a[0]) + len(a[1]) for n, a in data.items()}
    print("golden quotes:", total, "=", sum(total.values()))

    grid = [(1.0, *w) for w in itertools.product(steps, repeat=3)]
    grid += [(0.0, 1.0, *w) for w in itertools.product(steps, repeat=2)]
    table = {w: {n: hits_of(a, w) for n, a in data.items()} for w in grid}
    base = (1.0, 0.0, 0.0, 0.0)
    tuned = [TOP_K.index(k) for k in TUNE_ON]

    def value(w, names) -> float:
        return sum(table[w][n][0][:, tuned].sum() / total[n] for n in names) / len(names)

    def best(allowed, names):  # on ties the smaller weights, i.e. closest to rerank alone
        return max(allowed, key=lambda w: (round(value(w, names), 9), -sum(w[1:]), w[0]))

    def line(label, per_article) -> None:
        sums = sum(f.sum(axis=0) for f in per_article.values())
        cells = "  ".join(
            f"top{k} {sums[j]:.0f}"
            + interval([per_article[n][:, j] - table[base][n][0][:, j] for n in data]).join("()")
            for j, k in enumerate(TOP_K)
        )
        print(f"{label:<44} {cells}")

    print("\nweights:", " ".join(VOTERS), "| hits (change from rerank alone, 95% interval)")
    for w in (
        base,
        (0.0, 1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0, 0.0),
        (1.0, 0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0, 1.0),
        (1.0, 1.0, 1.0, 1.0),
    ):
        if w in table:
            line(str(w), {n: table[w][n][0] for n in data})

    families = {
        "without graphify": [w for w in grid if w[3] == 0],
        "rerank + graphify": [w for w in grid if w[0] and not w[1] and not w[2]],
        "all": grid,
    }
    print("\nheld out (weights chosen on the other articles)")
    for label, allowed in families.items():
        others = {n: [m for m in data if m != n] for n in data}
        picks = {n: best(allowed, rest) for n, rest in others.items() if rest}
        for n, w in picks.items():
            print(f"  {label}: {n} gets {w}")
        if picks:
            line(f"  {label}", {n: table[w][n][0] for n, w in picks.items()})
    print("\nchosen on all articles")
    for label, allowed in families.items():
        w = best(allowed, list(data))
        line(f"  {label} {w}", {n: table[w][n][0] for n in data})
        chars = sum(table[w][n][1] for n in data) / sum(table[base][n][1] for n in data)
        print(
            f"    characters shown at top 5: {chars:.2f}x; per article at top 5:",
            {
                n: f"{table[base][n][0][:, 1].sum():.0f}->{table[w][n][0][:, 1].sum():.0f}"
                for n in data
            },
        )
    top = sorted(grid, key=lambda w: -value(w, list(data)))[:10]
    print("\nbest 10 on all articles:", *(f"{value(w, list(data)):.4f} {w}" for w in top), sep="\n")


if __name__ == "__main__":
    sys.exit(main())
