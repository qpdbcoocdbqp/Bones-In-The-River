"""Votes on passages from a graph that graphify (https://github.com/Graphify-Labs/graphify) built.

graphify notes only the file a node comes from. So the references are first written out as small
files named after the characters they hold and a digest of them (`R1/0003000-0006000-1a2b3c4d.md`);
that file name then says which part of the reference a node is about, and whether the reference is
still the same text. The words of its label say which passages of that part. Nodes with the same
label are one concept, whatever file they come from.

A query starts from the concepts whose labels are closest to the statement (by embedding) and
spreads over the relations between concepts to the passages (personalized PageRank).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from factcheck.module.app.text import chunk_spans
from factcheck.module.models import Reference
from factcheck.module.utils.embed import Embedder
from factcheck.module.utils.vectors import Matrix, digest, unit_rows

from .graph import Passage

_PIECE_CHARS = 3000
_PIECE_OVERLAP = 200

_WORD = re.compile(r"\w+")
_PIECE_FILE = re.compile(r"^(.+)/(\d+)-(\d+)-([0-9a-f]+)\.md$")
_CLOSEST = 20  # concepts a query starts from
_START_SHARPNESS = 20.0  # similarity .05 below the closest concept: about a third of its weight
_NEAR_BEST = 0.6  # a label is about the passages that hold this share of what the best one holds
_DAMPING = 0.5  # low: stay close to the concepts the statement is about


def piece_name(text: str, start: int, end: int) -> str:
    return f"{start:07d}-{end:07d}-{digest(text[start:end])[:8]}.md"


def write_corpus(references: Sequence[Reference], directory: Path) -> int:
    """Write the pieces graphify reads; returns how many. ValueError if the folder is not empty:
    pieces of an older text would end up in the graph too."""
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"{directory} is not empty")
    written = 0
    for reference in references:
        folder = directory / reference.id
        folder.mkdir(parents=True)
        for start, end in chunk_spans(reference.text, _PIECE_CHARS, _PIECE_OVERLAP):
            if piece := reference.text[start:end].strip():
                name = piece_name(reference.text, start, end)
                (folder / name).write_text(piece + "\n", encoding="utf-8")
                written += 1
    return written


def _words(text: str) -> list[str]:
    return [w.removesuffix("s") for w in _WORD.findall(text.lower())]


class GraphifyGraph:
    def __init__(
        self,
        path: Path,
        references: Sequence[Reference],
        passages: Sequence[Passage],
        embedder: Embedder,
    ) -> None:
        """ValueError if the graph was not built from the corpus of these references."""
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        texts = {r.id: r.text for r in references}
        self.passages = list(passages)
        held = [Counter(_words(texts[r][a:b])) for r, a, b in passages]
        spread = Counter(w for words in held for w in words)
        rarity = {w: math.log(1 + len(held) / n) for w, n in spread.items()}

        self.graph: Any = nx.Graph()
        self.graph.add_nodes_from(range(len(held)))
        concept: dict[str, str] = {}  # graphify's node id -> concept, its normalised label
        for node in data["nodes"]:
            source = _PIECE_FILE.match(str(node.get("source_file", "")).replace("\\", "/"))
            name = " ".join(_words(str(node.get("label", ""))))
            if source is None or source[1] not in texts or not name:
                continue
            ref, start, end = source[1], int(source[2]), int(source[3])
            if digest(texts[ref][start:end])[:8] != source[4]:
                raise ValueError(f"{path} was built from another text of {ref}; build it again")
            concept[node["id"]] = name
            share: dict[int, float] = {}
            for i, (r, a, b) in enumerate(passages):
                if r == ref and a < end and start < b:
                    share[i] = sum(rarity[w] for w in set(name.split()) if w in held[i])
            best = max(share.values(), default=0.0)
            for i, found in share.items():
                if found >= _NEAR_BEST * best:  # no word found anywhere: all of the piece
                    self.graph.add_edge(name, i, weight=1.0)
        if not concept:
            raise ValueError(f"{path} holds no node of these references (see write_corpus)")
        for edge in data.get("links") or data.get("edges") or []:
            ends = concept.get(edge["source"]), concept.get(edge["target"])
            if None not in ends and ends[0] != ends[1]:
                self.graph.add_edge(*ends, weight=1.0)
        self._concepts = sorted(set(concept.values()))
        self._vectors = unit_rows(embedder.embed(self._concepts))

    def rank(self, statement: Matrix) -> dict[Passage, float]:
        """Relevance of every passage to the statement, given as its unit vector."""
        similar = self._vectors @ statement
        closest = (-similar).argsort(kind="stable")[:_CLOSEST]
        weights = np.exp((similar[closest] - similar[closest[0]]) * _START_SHARPNESS)
        start = {self._concepts[i]: float(w) for i, w in zip(closest, weights, strict=True)}
        scores = nx.pagerank(self.graph, alpha=_DAMPING, personalization=start, weight="weight")
        return {p: float(scores[i]) for i, p in enumerate(self.passages)}
