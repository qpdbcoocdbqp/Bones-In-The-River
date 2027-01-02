"""Verifier that shows the LLM only the passages worth reading.

Once per run: the passages of ALL references go into one vector index (saved on disk, so it is not
rebuilt next time) and each sentence is searched against it by cosine similarity. The sources a
sentence is judged against are the ones that own its best `recall_k` passages. The optional rerank
of every (sentence, reference) also happens here, before the first LLM call, so a server that holds
one model at a time is not made to swap between the two. Then per (sentence, reference): the best
few passages (plus some context) -> ONE small judge call -> the same quote check and strict recheck
as LLMVerifier. With `graph`, the knowledge graph of the references (graph.py) also votes on which
passages are best; with `triples`, so do the facts the passages state (facts.py); with `graphify`,
so does a graph built by graphify (graphify.py). Sentences run on a thread pool.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from factcheck.module.models import Judgement, Label, Reference, Sentence
from factcheck.module.utils.embed import Embedder, Reranker
from factcheck.module.utils.llm import LLMClient, LLMTransportError
from factcheck.module.utils.vectors import (
    Hit,
    Matrix,
    PassageIndex,
    VectorStore,
    digest,
    fingerprint_of,
    unit_rows,
)

from .facts import fact_scores, split_facts
from .graph import KnowledgeGraph, Passage
from .graphify import GraphifyGraph
from .index import load_or_build
from .prompts import PROMPT_VERSION
from .triples import Triple, check_triples
from .verifier import JudgeItem, LLMVerifier, VerifyResult

_GAP = "\n\n[...]\n\n"  # between non-adjacent excerpts; `[...]` is ignored by the quote check

Span = tuple[int, int]

# (recall_k, top_k) when not given. With a reranker the judge reads about half the text; fewer
# golden quotes reach it than with cosine's 16, but about as many are cited (docs/rerank.md).
_COSINE_DEPTH = (60, 16)
_RERANK_DEPTH = (120, 5)

_GRAPH_STARTS = 10  # best cosine hits a graph query starts from, besides the statement's terms
_START_SHARPNESS = 20.0  # cosine .05 below the best hit: about a third of its weight
GRAPHIFY_WEIGHT = 0.05  # more only loses golden quotes (docs/graph.md, section 5)
_RANK_SMOOTHING = 30  # reciprocal rank fusion: 1 / (30 + rank)


@dataclass(frozen=True)
class Vote:
    scores: Mapping[Span, float]  # of the recalled passages of one reference
    weight: float = 1.0  # next to the rerank (or cosine) order, which counts 1


@dataclass(frozen=True)
class Selection:
    ranges: list[Span] | None  # None: skipped, no passage reached min_score
    best_score: float | None  # highest rerank score; None without a reranker


def fuse(
    first: Sequence[Span], *others: Sequence[Span], weights: Sequence[float] | None = None
) -> list[Span]:
    """Reciprocal rank fusion of orders of the same passages; on ties `first` decides. `weights`:
    how much each of `others` counts next to `first`, which counts 1 (default: all the same)."""
    votes = dict.fromkeys(first, 0.0)
    for order, weight in zip(
        (first, *others), (1.0, *(weights or [1.0] * len(others))), strict=True
    ):
        for i, span in enumerate(order):
            votes[span] += weight / (_RANK_SMOOTHING + i)
    return sorted(first, key=lambda span: -votes[span])


def merge_ranges(ranges: Sequence[Span]) -> list[Span]:
    """Union of (start, end) ranges: overlapping or touching ones are joined, sorted by start."""
    merged: list[Span] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


class RetrievalVerifier(LLMVerifier):
    def __init__(
        self,
        client: LLMClient,
        embedder: Embedder,
        reranker: Reranker | None = None,
        *,
        passage_chars: int = 800,
        passage_overlap: int = 200,
        recall_k: int | None = None,
        top_k: int | None = None,
        pad: int = 200,
        min_score: float | None = None,
        top_refs: int | None = None,
        graph: bool = False,
        triples: Sequence[Triple] = (),
        title: str = "",
        graphify: Path | None = None,
        graph_weight: float = 1.0,
        graphify_weight: float = GRAPHIFY_WEIGHT,
        workers: int = 4,
        retries: int = 2,
        max_quotes: int = 1,
        index_dir: Path | None = None,
    ) -> None:
        default_recall, default_top = _COSINE_DEPTH if reranker is None else _RERANK_DEPTH
        # a default never contradicts the other, explicit value
        if recall_k is None:
            recall_k = max(default_recall, top_k or 0)
        if top_k is None:
            top_k = min(default_top, recall_k)
        if not 1 <= top_k <= recall_k:
            raise ValueError("need 1 <= top_k <= recall_k")
        if workers < 1:
            raise ValueError("workers must be at least 1")
        if top_refs is not None and top_refs < 1:
            raise ValueError("top_refs must be at least 1")
        if graph_weight < 0 or graphify_weight < 0:
            raise ValueError("weights must not be negative")
        super().__init__(client, retries=retries, max_quotes=max_quotes)
        self._use_graph = graph
        self._graphify = graphify  # graph.json
        self._graph_weight = graph_weight
        self._graphify_weight = graphify_weight
        self._triples = triples
        self._title = title  # of the article; only used with triples
        self.prompt_version = f"{PROMPT_VERSION}+{self._mode()}"
        self._embedder = embedder
        self._reranker = reranker
        self._passage_chars = passage_chars
        self._passage_overlap = passage_overlap
        self._recall_k = recall_k
        self._top_k = top_k
        self._pad = pad
        self._min_score = min_score
        self._top_refs = top_refs
        self._workers = workers
        self._index_dir = index_dir
        self._claims = VectorStore(
            None
            if index_dir is None
            else index_dir / f"claims-{digest(fingerprint_of(embedder))[:16]}.npz"
        )
        self.index_loaded: bool | None = None  # whether the passage index came from disk
        self.index_size = 0
        # (sentence id, ref id) -> that reference's recalled passages, best first
        self._recalled: dict[tuple[str, str], list[Span]] | None = None
        # same keys -> what the judge will read, and the rerank errors met on the way
        self._selected: dict[tuple[str, str], tuple[Selection, list[str]]] = {}
        # same keys -> votes on the recalled passages by the graphs and by the facts, if used
        self._votes: dict[tuple[str, str], list[Vote]] = {}
        self._split_errors: dict[tuple[str, str], str] = {}

    def _mode(self) -> str:
        used = (
            (_weighted("graph", self._graph_weight), self._use_graph),
            ("triples", self._triples),
            (_weighted("graphify", self._graphify_weight), self._graphify),
            (f"quotes{self._max_quotes}", self._max_quotes > 1),
        )
        return "+".join(["retrieve", *(name for name, on in used if on)])

    def prepare(self, sentences: Sequence[Sentence], references: Sequence[Reference]) -> None:
        """Index the references (or load the saved index), then recall and rerank the passages of
        every sentence. ValueError if the triples or the graphify graph are not of these
        references."""
        # before any request: a wrong file must not cost one LLM call per sentence first
        if self._triples and not check_triples(self._triples, {r.id: r.text for r in references}):
            raise ValueError("none of the triples belongs to one of the references")
        index, self.index_loaded = load_or_build(
            references, self._embedder, self._passage_chars, self._passage_overlap, self._index_dir
        )
        self.index_size = len(index)
        self._recalled = self._recall(sentences, index, references)
        self._selected = self._select_all(sentences, references)

    def _select_all(
        self, sentences: Sequence[Sentence], references: Sequence[Reference]
    ) -> dict[tuple[str, str], tuple[Selection, list[str]]]:
        claims = {s.id: s.claim for s in sentences}
        texts = {r.id: r.text for r in references}

        def run(item: tuple[tuple[str, str], list[Span]]) -> tuple[Selection, list[str]]:
            (sid, ref_id), passages = item
            split_error = self._split_errors.get((sid, ref_id))
            errors = [split_error] if split_error else []
            where = f"{ref_id}/{sid}"
            votes = self._votes.get((sid, ref_id), [])
            return self.select(claims[sid], passages, texts[ref_id], where, errors, votes), errors

        recalled = self._recalled or {}
        with ThreadPoolExecutor(max_workers=self._workers) as pool:
            return dict(zip(recalled, pool.map(run, recalled.items()), strict=True))

    def _recall(
        self,
        sentences: Sequence[Sentence],
        index: PassageIndex,
        references: Sequence[Reference],
    ) -> dict[tuple[str, str], list[Span]]:
        recalled: dict[tuple[str, str], list[Span]] = {}
        self._votes = {}
        self._split_errors = {}
        if not sentences or not len(index):
            return recalled
        graph = KnowledgeGraph(references, index.passages()) if self._use_graph else None
        concepts = (
            GraphifyGraph(self._graphify, references, index.passages(), self._embedder)
            if self._graphify is not None
            else None
        )  # before the facts: a wrong file must not cost one LLM call per sentence first
        by_facts, failed = self._fact_scores(sentences, index, references)
        claims = self._claim_matrix(sentences)
        hits = index.search(claims, self._recall_k)
        for sentence, claim, sentence_hits in zip(sentences, claims, hits, strict=True):
            voters = [
                (scores, weight)
                for scores, weight in (
                    (
                        _graph_scores(graph, sentence, sentence_hits) if graph else {},
                        self._graph_weight,
                    ),
                    (by_facts.get(sentence.id, {}), 1.0),
                    (concepts.rank(claim) if concepts else {}, self._graphify_weight),
                )
                if scores
            ]
            refs = self._best_refs(sentence_hits)
            if sentence.id in failed:  # reported once, not for every reference
                self._split_errors[sentence.id, refs[0]] = (
                    f"{sentence.id} no triples used, sentence not split: {failed[sentence.id]}"
                )
            for ref_id in refs:
                recalled[sentence.id, ref_id] = [
                    (h.start, h.end) for h in sentence_hits if h.ref_id == ref_id
                ]
                self._votes[sentence.id, ref_id] = [
                    Vote(
                        {p: scores.get((ref_id, *p), 0.0) for p in recalled[sentence.id, ref_id]},
                        weight,
                    )
                    for scores, weight in voters
                ]
        return recalled

    def _fact_scores(
        self,
        sentences: Sequence[Sentence],
        index: PassageIndex,
        references: Sequence[Reference],
    ) -> tuple[dict[str, dict[Passage, float]], dict[str, str]]:
        """(sentence id -> scores of the passages, sentence id -> why it was not split)."""
        if not self._triples:
            return {}, {}
        facts, failed = split_facts(
            sentences, self._title, self._client, workers=self._workers, retries=self._retries
        )
        scores = fact_scores(facts, self._triples, references, index.passages(), self._embedder)
        return scores, failed

    def _best_refs(self, hits: Sequence[Hit]) -> list[str]:
        """References owning the recalled passages, best first (top_refs keeps the first N)."""
        refs = list(dict.fromkeys(h.ref_id for h in hits))
        return refs if self._top_refs is None else refs[: self._top_refs]

    def _claim_matrix(self, sentences: Sequence[Sentence]) -> Matrix:
        """Unit vectors of the claims; each is embedded once ever (kept in the vector store)."""
        claims = sorted({s.claim for s in sentences})
        keys = {c: digest("claim", fingerprint_of(self._embedder), c) for c in claims}
        found = self._claims.get(list(keys.values()))
        todo = [c for c in claims if keys[c] not in found]
        if todo:
            fresh = unit_rows(self._embedder.embed(todo, query=True))
            self._claims.put({keys[c]: fresh[i] for i, c in enumerate(todo)})
            self._claims.save()
            found = self._claims.get(list(keys.values()))
        return np.stack([found[keys[s.claim]] for s in sentences])

    def verify(self, sentences: Sequence[Sentence], reference: Reference) -> VerifyResult:
        self._transport_failures = 0
        if self._recalled is None:  # called without `annotate`: this one reference is the corpus
            self.prepare(sentences, [reference])
        recalled = self._recalled or {}
        judgements = {
            s.id: Judgement(
                sentence_id=s.id, ref_id=reference.id, label=Label.NOT_ENOUGH_INFO, shown=[]
            )
            for s in sentences
        }
        todo = [s for s in sentences if (s.id, reference.id) in recalled]
        if not todo:
            return VerifyResult(judgements=judgements)

        errors: list[str] = []
        extra: dict[str, list[Judgement]] = {}
        calls = 0
        with ThreadPoolExecutor(max_workers=self._workers) as pool:
            futures = [
                pool.submit(
                    self._verify_sentence, s, reference, *self._selected[s.id, reference.id]
                )
                for s in todo
            ]
            for sentence, future in zip(todo, futures, strict=True):
                (judgements[sentence.id], *more), used, found_errors = future.result()
                if more:
                    extra[sentence.id] = more
                calls += used
                errors += found_errors
        return VerifyResult(judgements=judgements, errors=errors, calls=calls, extra=extra)

    def plan(
        self, sentences: Sequence[Sentence], references: Sequence[Reference]
    ) -> tuple[dict[tuple[str, str], Selection], list[str]]:
        """What `annotate` would show the judge, without calling the LLM: (sentence id, ref id) ->
        Selection for every pair that has a recalled passage. For tuning the retrieval against
        golden quotes in seconds (`factcheck probe`)."""
        self.prepare(sentences, references)
        plans = {key: selection for key, (selection, _) in self._selected.items()}
        errors = [e for _, found in self._selected.values() for e in found]
        return plans, errors

    def _verify_sentence(
        self,
        sentence: Sentence,
        reference: Reference,
        selection: Selection,
        rerank_errors: Sequence[str],
    ) -> tuple[list[Judgement], int, list[str]]:
        where = f"{reference.id}/{sentence.id}"
        errors = list(rerank_errors)
        if selection.ranges is None:
            skipped = Judgement(
                sentence_id=sentence.id,
                ref_id=reference.id,
                label=Label.NOT_ENOUGH_INFO,
                note="No passage scored above the rerank threshold",
                shown=[],
            )
            return [skipped], 0, errors
        found, calls = self._judge_ranges(sentence, reference, selection.ranges, where, errors)
        return [j.model_copy(update={"shown": selection.ranges}) for j in found], calls, errors

    def _judge_ranges(
        self,
        sentence: Sentence,
        reference: Reference,
        ranges: Sequence[Span],
        where: str,
        errors: list[str],
    ) -> tuple[list[Judgement], int]:
        """Judge one sentence against the selected excerpts of one reference: (judgements, best
        first; LLM calls). The hook subclasses replace (StagedVerifier); selection and `shown` stay
        here."""
        text = reference.text
        source = _GAP.join(text[a:b] for a, b in ranges)
        response = self.judge([sentence], source, where, errors)

        found: list[Judgement] = []
        for raw in response.results if response else []:
            try:
                item = JudgeItem.model_validate(raw)
            except ValidationError:
                errors.append(f"{where} skipped malformed item: {str(raw)[:80]}")
                continue
            if item.id != sentence.id:
                errors.append(f"{where} model returned a different sentence id: {item.id}")
                continue
            found.append(self._check(item, reference.id, text, ranges))
        judgements, confirm_calls = self._resolve(sentence, reference, found, errors)
        return judgements, 1 + confirm_calls

    def select(
        self,
        claim: str,
        passages: Sequence[Span],
        text: str,
        where: str,
        errors: list[str],
        votes: Sequence[Vote] = (),
    ) -> Selection:
        """Rerank (optional) the recalled passages of one reference (best cosine first), apply the
        min_score skip, fuse with the order each of `votes` gives (passages it scores the same keep
        their order), then pad and merge the top_k (what the judge would read)."""
        scores: list[float] | None = None
        if self._reranker is not None:
            try:
                scores = self._reranker.rerank(claim, [text[a:b] for a, b in passages])
            except LLMTransportError as exc:
                errors.append(f"{where} rerank failed, using embedding order: {exc}")
        if scores is None:
            ranked = list(passages)
        else:
            best = max(scores)
            if self._min_score is not None and best < self._min_score:
                return Selection(ranges=None, best_score=best)
            order = sorted(zip(scores, passages, strict=True), key=lambda p: p[0], reverse=True)
            ranked = [span for _, span in order]
        if votes:
            orders = [sorted(ranked, key=lambda p: -v.scores[p]) for v in votes]
            ranked = fuse(ranked, *orders, weights=[v.weight for v in votes])
        ranges = merge_ranges(
            [
                (max(0, a - self._pad), min(len(text), b + self._pad))
                for a, b in ranked[: self._top_k]
            ]
        )
        return Selection(ranges=ranges, best_score=None if scores is None else max(scores))


def _weighted(name: str, weight: float) -> str:
    return name if weight == 1 else f"{name}{weight:g}"


def _graph_scores(
    graph: KnowledgeGraph, sentence: Sentence, hits: Sequence[Hit]
) -> dict[Passage, float]:
    starts = hits[:_GRAPH_STARTS]
    similar = {
        (h.ref_id, h.start, h.end): math.exp((h.score - starts[0].score) * _START_SHARPNESS)
        for h in starts
    }
    return graph.rank(sentence.claim, similar)
