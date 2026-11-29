"""Citation-level metrics against golden.json (dev/next_marker.md §3, §3.1).

golden.json holds verbatim quotes, located as character ranges, so these metrics are deterministic
and need no LLM: did the system cite the right *passage*, not just the right source?
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

from factcheck.module.models import Annotation, GoldSentence, Judgement, Label, SentenceResult

from .evaluate import Score

Span = tuple[int, int]

# error category of one sentence (errors.csv)
CORRECT = "correct"
WRONG_PASSAGE = "wrong_passage"  # right source, but the quote misses every gold passage
WRONG_SOURCE = "wrong_source"  # full on a source that holds no gold passage
FALSE_POSITIVE = "false_positive"  # full where gold is partial / none
MISSED_RETRIEVAL = "missed_retrieval"  # no gold passage was inside what the judge was shown
OVER_STRICT = "over_strict"  # the judge found a quote, the recheck downgraded it
MISSED_JUDGEMENT = "missed_judgement"  # the gold passage was shown, the judge reported nothing
UNLOCATED = "unlocated"  # gold alone quotes cannot be located in the reference; fix golden.json
CATEGORIES = (
    UNLOCATED,
    CORRECT,
    WRONG_PASSAGE,
    WRONG_SOURCE,
    FALSE_POSITIVE,
    MISSED_RETRIEVAL,
    OVER_STRICT,
    MISSED_JUDGEMENT,
)

_RECHECK_DROPPED = "Recheck: "  # note prefix LLMVerifier._confirm sets when it drops a quote


def _merge(spans: Collection[Span]) -> list[Span]:
    merged: list[Span] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def union_length(spans: Collection[Span]) -> int:
    return sum(b - a for a, b in _merge(spans))


def intersection_length(xs: Collection[Span], ys: Collection[Span]) -> int:
    """Characters inside both the union of xs and the union of ys."""
    return sum(max(0, min(b, d) - max(a, c)) for a, b in _merge(xs) for c, d in _merge(ys))


def _inside(span: Span, ranges: Collection[Span]) -> bool:
    return any(a <= span[0] and span[1] <= b for a, b in ranges)


@dataclass
class SentenceError:
    sentence_id: str
    category: str
    gold_label: str
    gold_refs: str  # ;-separated, as in the label sheets
    system_refs: str  # sources the system judged full
    gold_quote: str
    system_quote: str
    note: str


@dataclass
class CitationReport:
    """Full support against golden.json's single-passage standard (`single_passage_full`).

    - by_id: TP if a full source is a source of a gold `alone` passage (as score_sentences).
    - strict (FEVER-score style): TP only if that quote also overlaps a gold alone passage.
    - hit_rate: strict TP / by-id TP, how often "right source" is also "right passage".
    - chars: overlap of system full quotes with gold alone quotes over by-id TP sentences;
      low precision = quotes too long or off target, low recall = quotes too short.
    - retrieval_recall (retrieval mode only): gold alone passages lying entirely inside what the
      judge was shown (`Judgement.shown`) / all gold alone passages of the pairs that have it.
    """

    system_full: int = 0
    gold_full: int = 0
    tp_id: int = 0
    tp_strict: int = 0
    overlap_chars: int = 0
    system_chars: int = 0
    gold_chars: int = 0
    retrieval_pairs: int = 0
    retrieval_shown: int = 0
    counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(CATEGORIES, 0))
    errors: list[SentenceError] = field(default_factory=list)

    @property
    def by_id(self) -> Score:
        return Score(tp=self.tp_id, system=self.system_full, gold=self.gold_full)

    @property
    def strict(self) -> Score:
        return Score(tp=self.tp_strict, system=self.system_full, gold=self.gold_full)

    @property
    def hit_rate(self) -> float | None:
        return self.tp_strict / self.tp_id if self.tp_id else None

    @property
    def char_precision(self) -> float | None:
        return self.overlap_chars / self.system_chars if self.system_chars else None

    @property
    def char_recall(self) -> float | None:
        return self.overlap_chars / self.gold_chars if self.gold_chars else None

    @property
    def char_f1(self) -> float | None:
        p, r = self.char_precision, self.char_recall
        return None if p is None or r is None or p + r == 0 else 2 * p * r / (p + r)

    @property
    def retrieval_recall(self) -> float | None:
        return self.retrieval_shown / self.retrieval_pairs if self.retrieval_pairs else None


def score_citations(annotation: Annotation, golden: Mapping[str, GoldSentence]) -> CitationReport:
    """Compare each golden sentence with the system output (sentences without gold are skipped)."""
    report = CitationReport()
    for block in annotation.blocks:
        for result in block.results:
            gold = golden.get(result.sentence.id)
            if gold is None:
                continue
            category = _score_one(result, gold, report)
            if category is None:
                continue
            report.counts[category] += 1
            if category != CORRECT:
                report.errors.append(_error(result, gold, category))
    return report


def _score_one(result: SentenceResult, gold: GoldSentence, report: CitationReport) -> str | None:
    """Add one sentence to the totals; return its category (None: neither side says full)."""
    alone: dict[str, list[Span]] = {}
    for c in gold.citations:
        if c.alone and c.span is not None:
            alone.setdefault(c.ref, []).append(c.span)
    by_ref = {j.ref_id: j for j in result.judgements}
    for ref, spans in alone.items():
        shown = by_ref[ref].shown if ref in by_ref else None
        if shown is not None:
            report.retrieval_pairs += len(spans)
            report.retrieval_shown += sum(_inside(s, shown) for s in spans)

    full = [j for j in result.with_label(Label.SUPPORTED) if j.span is not None]
    report.system_full += bool(full)
    report.gold_full += gold.single_passage_full
    if not gold.single_passage_full:
        return FALSE_POSITIVE if full else None

    if not alone:  # alone quotes exist but none could be located: passage checks impossible
        alone_refs = {c.ref for c in gold.citations if c.alone}
        if any(j.ref_id in alone_refs for j in full):
            report.tp_id += 1  # keep by_id in line with score_sentences
        return UNLOCATED

    on_gold: dict[str, list[Span]] = {}
    for j in full:
        if j.ref_id in alone and j.span is not None:
            on_gold.setdefault(j.ref_id, []).append(j.span)
    if on_gold:
        report.tp_id += 1
        report.system_chars += sum(union_length(s) for s in on_gold.values())
        report.gold_chars += sum(union_length(alone[r]) for r in on_gold)
        overlap = sum(intersection_length(s, alone[r]) for r, s in on_gold.items())
        report.overlap_chars += overlap
        report.tp_strict += overlap > 0
        return CORRECT if overlap > 0 else WRONG_PASSAGE
    if full:
        return WRONG_SOURCE
    return _miss(alone, by_ref)


def _miss(alone: Mapping[str, list[Span]], by_ref: Mapping[str, Judgement]) -> str:
    """Why a single-passage-full sentence was not judged full on any gold source."""
    judged = [by_ref[r] for r in alone if r in by_ref]
    if any(j.label is Label.PARTIAL or j.note.startswith(_RECHECK_DROPPED) for j in judged):
        return OVER_STRICT
    if any(j.shown is None or any(_inside(s, j.shown) for s in alone[j.ref_id]) for j in judged):
        return MISSED_JUDGEMENT
    return MISSED_RETRIEVAL


def _error(result: SentenceResult, gold: GoldSentence, category: str) -> SentenceError:
    cited = [c for c in gold.citations if c.alone] or gold.citations
    full = [j for j in result.with_label(Label.SUPPORTED) if j.span is not None]  # as scored
    notes = [j for j in result.judgements if j.label is not Label.SUPPORTED and j.note]
    return SentenceError(
        sentence_id=gold.id,
        category=category,
        gold_label="full(single)" if gold.single_passage_full else gold.label,
        gold_refs=";".join(sorted({c.ref for c in cited})),
        system_refs=";".join(j.ref_id for j in full),
        gold_quote=" | ".join(c.quote for c in cited),
        system_quote=" | ".join(j.quote or "" for j in full),
        note=" | ".join(f"{j.ref_id}: {j.note}" for j in notes),
    )
