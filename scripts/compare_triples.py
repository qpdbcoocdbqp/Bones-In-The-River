"""Compare extractions of triples by how many golden quotes reach the judge (no judging).

Each FILE votes next to the reranker as `mark --triples FILE` would, with several weights. Only
references every file covers are scored. The LLM splits the sentences once (cached).

    PYTHONUTF8=1 PYTHONPATH=src python scripts/compare_triples.py \
        --article figma out/graph/figma.triples.jsonl out/facts/figma.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tune_votes import CHARS, OVERLAP, RECALL_K, TOP_K, hits_of, interval

from factcheck.module.app.text import parse_body
from factcheck.module.cite.facts import article_title, fact_scores, split_facts
from factcheck.module.cite.index import load_or_build
from factcheck.module.cite.retrieval import RetrievalVerifier
from factcheck.module.cite.triples import read_triples
from factcheck.module.refer.io import (
    MIN_REF_CHARS,
    load_body,
    load_references,
    read_golden,
    screen_references,
)
from factcheck.module.utils.cache import DiskCache
from factcheck.module.utils.embed import OpenAICompatEmbedder, make_reranker
from factcheck.module.utils.llm import OpenAICompatClient


def load(name: str, files: list[Path], cache_dir: Path):
    """The article as tune_votes.hits_of reads it: ranks by rerank, then by each file."""
    folder = Path("examples") / name
    cache = DiskCache(cache_dir / "embed.sqlite3")
    client = OpenAICompatClient(cache=DiskCache(cache_dir / "llm.sqlite3"))
    embedder, reranker = OpenAICompatEmbedder(cache=cache), make_reranker(cache=cache)
    assert reranker is not None, "set RERANK_MODEL"
    refs, _ = screen_references(load_references(folder / "refs"), folder / "refs", MIN_REF_CHARS)
    golden = read_golden(folder / "golden.json", folder / "refs")
    body = load_body(folder / "body.md")
    paragraphs = [b.sentences for b in parse_body(body)]
    cited = {sid for sid, g in golden.items() if g.citations}
    sentences = [s for p in paragraphs for s in p if s.id in cited]
    paragraph = {s.id: i for i, p in enumerate(paragraphs) for s in p}
    extracted = [read_triples(f) for f in files]
    covered = set.intersection(*({t.ref for t in ts} for ts in extracted))
    extracted = [[t for t in ts if t.ref in covered] for ts in extracted]
    for file, triples in zip(files, extracted, strict=True):
        print(f"  {file}: {len(triples)} triples of {sorted(covered)}")
    facts, failed = split_facts(sentences, article_title(body), client, workers=2)
    print(f"  {len(sentences)} sentences, {len(failed)} could not be split")
    texts = {r.id: r.text for r in refs}
    index, _ = load_or_build(refs, embedder, CHARS, OVERLAP, cache_dir / "index")
    claims = RetrievalVerifier(
        client, embedder, reranker, index_dir=cache_dir / "index"
    )._claim_matrix(sentences)
    by_file = [fact_scores(facts, ts, refs, index.passages(), embedder) for ts in extracted]
    quotes, lost = [], []
    for s, hits in zip(sentences, index.search(claims, RECALL_K), strict=True):
        for ref in sorted({c.ref for c in golden[s.id].citations} & covered):
            spans = [(h.start, h.end) for h in hits if h.ref_id == ref]
            found = [c.span for c in golden[s.id].citations if c.ref == ref]
            located = [x for x in found if spans and x is not None]
            lost += [paragraph[s.id]] * (len(found) - len(located))
            if not located:
                continue
            scores = reranker.rerank(s.claim, [texts[ref][a:b] for a, b in spans])
            first = sorted(range(len(spans)), key=lambda i: -scores[i])
            votes = [scores_of.get(s.id) for scores_of in by_file]
            ranks = np.empty((1 + len(files), len(spans)))
            for row, vote in zip(ranks, [None, *votes], strict=True):
                order = (
                    sorted(first, key=lambda i: -vote.get((ref, *spans[i]), 0.0)) if vote else first
                )
                row[order] = np.arange(len(spans))
            quotes.append((paragraph[s.id], located, spans, len(texts[ref]), ranks))
    return quotes, lost, len(paragraphs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--article", nargs="+", action="append", required=True, metavar=("NAME", "FILE")
    )
    parser.add_argument("--weights", default="0.25,0.5,1,2")
    parser.add_argument("--cache-dir", type=Path, default=Path("out/.cache"))
    args = parser.parse_args()
    count = {len(a) - 1 for a in args.article}
    if len(count) > 1 or count == {0}:
        parser.error("give every article the same number of files")
    n_files = count.pop()
    data = {}
    for name, *files in args.article:
        print(name)
        data[name] = load(name, [Path(f) for f in files], args.cache_dir)
    print("golden quotes:", sum(sum(len(q[1]) for q in a[0]) + len(a[1]) for a in data.values()))

    def found(row: int, weight: float):
        weights = [1.0] + [0.0] * n_files
        weights[row] = weight
        return [hits_of(a, weights)[0] for a in data.values()]

    def line(label: str, now, before) -> None:
        cells = "  ".join(
            f"top{k} {sum(f[:, j].sum() for f in now):.0f} "
            + interval([x[:, j] - y[:, j] for x, y in zip(now, before, strict=True)])
            for j, k in enumerate(TOP_K)
        )
        print(f"{label:<26} {cells}")

    base = found(0, 1.0)
    line("rerank", base, base)
    for weight in [float(w) for w in args.weights.split(",")]:
        runs = [found(i + 1, weight) for i in range(n_files)]
        for i, run in enumerate(runs):
            line(f"+ file {i + 1} x {weight:g}", run, base)
        if n_files == 2:
            line("    file 2 minus file 1", runs[1], runs[0])


if __name__ == "__main__":
    main()
