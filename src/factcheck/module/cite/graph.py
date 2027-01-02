"""Knowledge graph of the references. Building and querying it calls no model.

Nodes are passages and the terms they mention: words, two-word phrases and figures ("26 億" and
"2.6 billion" are one node). Edges: a passage mentions a term (rarer terms weigh more), or two
passages follow each other. Triples an LLM extracted before (triples.py) add entity nodes, joined by
their relation and to the passages that state it. Chinese statements
reach the English terms through `concepts.txt` and the entities through the Chinese names the LLM
gave them.

A query is a personalized PageRank that starts from the terms of the statement and from its most
similar passages, so a passage also gains from sharing rare terms with other relevant passages.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any

import networkx as nx

from factcheck.module.app.text import figures
from factcheck.module.models import Reference

from .triples import Triple, check_triples

Passage = tuple[str, int, int]  # reference id, start, end

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'’-]*[A-Za-z0-9]")
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’.,%-]*[A-Za-z0-9%]|[A-Za-z0-9]")  # figures too
_CONCEPTS = Path(__file__).with_name("concepts.txt")
_COMMON_SHARE = 0.25  # a word in more than this share of the passages tells them apart too little
_COMMON_MIN = 5  # ... unless it is in fewer passages than this (tiny corpora)
_PHRASE_BOOST = 1.5
_NEXT_WEIGHT = 10.0  # a passage and the next one; a term mentioned once weighs about 1-6
_RELATION_WEIGHT = 3.0  # two entities of one triple
_ENTITY = "@"  # starts the node id of an entity, so that it never equals a term
_DAMPING = 0.5  # low: stay close to the statement's own terms


def _word(text: str) -> str:
    """Lower case, without possessive and plural s."""
    word = text.lower().replace("’", "'").removesuffix("'s")
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _figure_terms(text: str) -> list[str]:
    return [f"#{value:.4g}{'%' if percent else ''}" for percent, value in figures(text)]


@lru_cache(maxsize=1)
def _concepts() -> list[tuple[str, tuple[str, ...]]]:
    """(Chinese term, English words), longest Chinese term first."""
    lines = _CONCEPTS.read_text(encoding="utf-8").splitlines()
    pairs = [line.split("|") for line in lines if line.strip() and not line.startswith("#")]
    found = [(chinese, tuple(_word(w) for w in english.split())) for chinese, english in pairs]
    return sorted(found, key=lambda p: -len(p[0]))


def _entity(name: str) -> str:
    return " ".join(_word(m) for m in _TOKEN.findall(name))


class KnowledgeGraph:
    def __init__(
        self,
        references: Sequence[Reference],
        passages: Sequence[Passage],
        triples: Sequence[Triple] = (),
    ) -> None:
        """Triples of other references are ignored; ValueError if one does not match the text."""
        texts = {r.id: r.text for r in references}
        self.passages = list(passages)
        words = [[_word(m) for m in _WORD.findall(texts[r][a:b])] for r, a, b in passages]
        spread = Counter(w for ws in words for w in set(ws))
        limit = max(_COMMON_MIN, _COMMON_SHARE * len(passages))
        common = {w for w, n in spread.items() if n > limit}

        mentions: list[Counter[str]] = []
        for (ref, a, b), ws in zip(passages, words, strict=True):
            terms = Counter(w for w in ws if w not in common)
            terms.update(f"{x} {y}" for x, y in pairwise(ws) if not {x, y} & common)
            terms.update(_figure_terms(texts[ref][a:b]))
            mentions.append(terms)
        spread = Counter(t for terms in mentions for t in terms)
        self._rarity = {t: math.log(1 + len(passages) / n) for t, n in spread.items()}

        self.graph: Any = nx.Graph()
        for i, (ref, a, b) in enumerate(passages):
            self.graph.add_node(i, kind="passage", ref=ref, start=a, end=b)
        for i, terms in enumerate(mentions):
            for term, count in terms.items():
                weight = self._rarity[term] * (1 + math.log(count))
                self.graph.add_node(term, kind="figure" if term.startswith("#") else "term")
                self.graph.add_edge(i, term, kind="mentions", weight=weight)
        for i, (this, following) in enumerate(pairwise(passages)):
            if this[0] == following[0]:
                self.graph.add_edge(i, i + 1, kind="next", weight=_NEXT_WEIGHT)
        self._chinese: dict[str, set[str]] = {}  # Chinese name -> entity nodes
        self._add_triples(check_triples(triples, texts))

    def _add_triples(self, triples: Sequence[Triple]) -> None:
        stated: dict[str, set[int]] = {}  # entity node -> passages that state a fact about it
        for t in triples:
            holding = {
                i
                for i, (ref, a, b) in enumerate(self.passages)
                if ref == t.ref and a <= t.start and t.end <= b
            } or {
                i
                for i, (ref, a, b) in enumerate(self.passages)
                if ref == t.ref and a < t.end and t.start < b
            }
            ends: list[str] = []
            names = (
                (t.subject, t.subject_zh, True),
                (t.object, t.object_zh, True),
                (t.metric, t.metric_zh, False),  # found by name, but the relation is not its own
            )
            for name, chinese, related in names:
                if not (key := _entity(name)):
                    continue
                node = _ENTITY + key
                if related:
                    ends.append(node)
                self.graph.add_node(node, kind="entity")
                stated.setdefault(node, set()).update(holding)
                if len(chinese.strip()) > 1:  # one character would match by accident
                    self._chinese.setdefault(chinese.strip(), set()).add(node)
            if len(ends) == 2 and ends[0] != ends[1]:
                if not self.graph.has_edge(*ends):
                    self.graph.add_edge(*ends, kind="relation", weight=_RELATION_WEIGHT, facts=[])
                self.graph.edges[ends]["facts"].append([t.subject, t.relation, t.object])
        for node, holding in stated.items():
            if not holding:
                continue
            self._rarity[node] = math.log(1 + len(self.passages) / len(holding))
            for i in holding:
                self.graph.add_edge(i, node, kind="states", weight=self._rarity[node])

    def terms(self, statement: str) -> dict[str, float]:
        """The terms of the graph a statement mentions, with their weight."""
        words = [_word(m) for m in _WORD.findall(statement)]
        phrases = [f"{x} {y}" for x, y in pairwise(words)]
        found: dict[str, float] = {}
        for term in (*words, *phrases, *_figure_terms(statement)):
            if term in self._rarity:
                found[term] = self._rarity[term] * (_PHRASE_BOOST if " " in term else 1.0)
        rest = statement
        for chinese, english in _concepts():
            if chinese not in rest:
                continue
            rest = rest.replace(chinese, " ")  # so 毛利 does not match again inside 毛利率
            candidates = [*english, " ".join(english)] if len(english) == 2 else english
            known = [t for t in dict.fromkeys(candidates) if t in self._rarity]
            for term in known:  # the alternatives share one weight
                weight = self._rarity[term] / math.sqrt(len(known))
                found[term] = max(found.get(term, 0.0), weight)
        return found | self._entities(statement)

    def _entities(self, statement: str) -> dict[str, float]:
        """Entities the statement names in English, or by the Chinese name the LLM gave them."""
        tokens = [_word(m) for m in _TOKEN.findall(statement)]
        spans = (tokens[i:j] for i in range(len(tokens)) for j in range(i + 1, len(tokens) + 1))
        named = {_ENTITY + " ".join(span) for span in spans}
        for chinese, nodes in self._chinese.items():
            if chinese in statement:
                named |= nodes
        return {n: self._rarity[n] * _PHRASE_BOOST for n in sorted(named) if n in self._rarity}

    def rank(
        self, statement: str, similar: Mapping[Passage, float] | None = None
    ) -> dict[Passage, float]:
        """Relevance of every passage to the statement (empty: it reaches nothing in the graph).
        `similar`: passages to start from besides the terms, e.g. the best cosine hits."""
        start: dict[int | str, float] = {}
        terms = self.terms(statement)
        for term, weight in terms.items():
            start[term] = 0.5 * weight / sum(terms.values())
        if similar:
            total = sum(similar.values())
            index = {p: i for i, p in enumerate(self.passages)}
            for passage, weight in similar.items():
                start[index[passage]] = 0.5 * weight / total
        if not start:
            return {}
        scores = nx.pagerank(self.graph, alpha=_DAMPING, personalization=start, weight="weight")
        return {p: float(scores[i]) for i, p in enumerate(self.passages)}

    def to_json(self) -> dict[str, Any]:
        """networkx node-link format; `networkx.node_link_graph(data, edges="edges")` loads it."""
        data: dict[str, Any] = nx.node_link_data(self.graph, edges="edges")
        return data
