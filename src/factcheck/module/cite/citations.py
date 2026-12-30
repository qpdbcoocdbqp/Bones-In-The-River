"""Strict precision / recall against golden.json (dev/next_marker.md §3, §3.1).

golden.json holds verbatim quotes, located as character ranges, so the score is deterministic
and needs no LLM: did the system cite the right *passage*, not just the right source?
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

from factcheck.module.models import (
    Annotation,
    GoldCitation,
    GoldSentence,
    Judgement,
    Label,
    SentenceResult,
)

Span = tuple[int, int]

# why one golden citation was not found (errors.csv)
WRONG_PASSAGE = "wrong_passage"  # cited that source, but another passage of it
SHARED_QUOTE = "shared_quote"  # its only quote already counts for another golden citation
MISSED_RETRIEVAL = "missed_retrieval"  # the passage was not inside what the judge was shown
OVER_STRICT = "over_strict"  # the judge found a quote there, the recheck dropped it
MISSED_JUDGEMENT = "missed_judgement"  # the passage was shown, the judge reported nothing
UNLOCATED = "unlocated"  # the quote cannot be located in the reference; fix golden.json

_RECHECK_DROPPED = "Recheck: "  # note prefix LLMVerifier._confirm sets when it drops a quote


def _overlaps(x: Span, y: Span) -> bool:
    return x[0] < y[1] and y[0] < x[1]


def _match(
    citations: Sequence[GoldCitation], cited: Sequence[tuple[Judgement, Span]]
) -> dict[int, int]:
    """One-to-one: golden citation index -> index of the quote that finds it, as many as possible
    (augmenting paths), so one quote never counts for two citations."""
    owner: dict[int, int] = {}  # quote -> citation

    def assign(i: int, tried: set[int]) -> bool:
        gold = citations[i]
        for q, (judgement, span) in enumerate(cited):
            if q in tried or gold.span is None or judgement.ref_id != gold.ref:
                continue
            if not _overlaps(span, gold.span):
                continue
            tried.add(q)
            if q not in owner or assign(owner[q], tried):
                owner[q] = i
                return True
        return False

    for i in range(len(citations)):
        assign(i, set())
    return {i: q for q, i in owner.items()}


def _inside(span: Span, ranges: Collection[Span]) -> bool:
    return any(a <= span[0] and span[1] <= b for a, b in ranges)


@dataclass
class CitationError:
    """One golden citation the system did not find."""

    sentence_id: str
    category: str
    gold_label: str
    gold_ref: str
    gold_quote: str
    system_refs: str  # sources the system cited (full or partial) for the sentence
    system_quote: str
    note: str


@dataclass
class Tally:
    """Counts of one paragraph."""

    labeled: int = 0  # sentences with a golden citation
    sourced: int = 0  # those with at least one golden citation found
    citations: int = 0
    found: int = 0
    system_citations: int = 0


@dataclass
class CitationReport:
    """Labeled sentences are those with a citation in golden.json; the others count nowhere.

    - recall: labeled sentences with a source / ALL labeled sentences. A sentence has a source if
      at least one of its golden citations is found; finding more of them changes nothing.
      Found: a quote the system cited (full or partial) for that very sentence overlaps the
      passage, in the same source (an unlocatable citation is never found). Matched one-to-one
      within the sentence: a passage golden cites for several sentences has to be found for each,
      and a quote counts for one citation only.
    - precision: golden citations found / quotes the system cited for labeled sentences.
    """

    citations: int = 0
    found: int = 0
    labeled: int = 0
    sourced: int = 0  # labeled sentences with at least one golden citation found
    system_citations: int = 0
    errors: list[CitationError] = field(default_factory=list)
    # first labeled sentence id of each paragraph that has one -> its counts (for compare)
    paragraphs: dict[str, Tally] = field(default_factory=dict)

    @property
    def recall(self) -> float | None:
        return self.sourced / self.labeled if self.labeled else None

    @property
    def precision(self) -> float | None:
        return self.found / self.system_citations if self.system_citations else None


def check_same_article(annotation: Annotation, golden: Mapping[str, GoldSentence]) -> None:
    """ValueError if golden was labeled on another text: sentences are matched by id (p3s2), which
    says nothing about the article. Only a run with a window may lack golden sentences."""
    texts = {r.sentence.id: r.sentence.text for b in annotation.blocks for r in b.results}
    differ = [
        sid
        for sid, gold in golden.items()
        if gold.sentence and sid in texts and gold.sentence.split() != texts[sid].split()
    ]
    if differ:
        raise ValueError(f"golden sentences differ from the checked article: {_some(differ)}")
    missing = [sid for sid in golden if sid not in texts]
    if missing and annotation.meta.window is None:
        raise ValueError(
            f"golden sentences not in the checked article: {_some(missing)} (an output of "
            "--window from before the window was recorded has to be made again)"
        )


def _some(ids: Sequence[str]) -> str:
    return ", ".join(ids[:5]) + (f" and {len(ids) - 5} more" if len(ids) > 5 else "")


def score_citations(annotation: Annotation, golden: Mapping[str, GoldSentence]) -> CitationReport:
    """Compare every golden citation with the system output."""
    report = CitationReport()
    for block in annotation.blocks:
        tally: Tally | None = None
        for result in block.results:
            gold = golden.get(result.sentence.id)
            if gold is None or not gold.citations:
                continue
            cited = _cited(result)
            match = _match(gold.citations, cited)
            report.labeled += 1
            report.sourced += bool(match)
            report.citations += len(gold.citations)
            report.found += len(match)
            report.system_citations += len(cited)
            if tally is None:
                tally = report.paragraphs[gold.id] = Tally()
            tally.labeled += 1
            tally.sourced += bool(match)
            tally.citations += len(gold.citations)
            tally.found += len(match)
            tally.system_citations += len(cited)
            report.errors += [
                _error(result, gold, c, _why_missed(c, result, cited))
                for i, c in enumerate(gold.citations)
                if i not in match
            ]
    return report


def _cited(result: SentenceResult) -> list[tuple[Judgement, Span]]:
    """The judgements that cite a located quote, full ones first."""
    return [
        (j, j.span)
        for label in (Label.SUPPORTED, Label.PARTIAL)
        for j in result.with_label(label)
        if j.span is not None
    ]


def _why_missed(
    citation: GoldCitation, result: SentenceResult, cited: Collection[tuple[Judgement, Span]]
) -> str:
    if citation.span is None:
        return UNLOCATED
    spans = [span for j, span in cited if j.ref_id == citation.ref]
    if any(_overlaps(span, citation.span) for span in spans):
        return SHARED_QUOTE
    if spans:
        return WRONG_PASSAGE
    judged = [j for j in result.judgements if j.ref_id == citation.ref]
    if any(j.note.startswith(_RECHECK_DROPPED) for j in judged):
        return OVER_STRICT
    if any(j.shown is None or _inside(citation.span, j.shown) for j in judged):
        return MISSED_JUDGEMENT
    return MISSED_RETRIEVAL


def _error(
    result: SentenceResult, gold: GoldSentence, citation: GoldCitation, category: str
) -> CitationError:
    cited = [j for j, _ in _cited(result)]
    notes = [j for j in result.judgements if j.label is not Label.SUPPORTED and j.note]
    return CitationError(
        sentence_id=gold.id,
        category=category,
        gold_label="full(single)" if gold.single_passage_full else gold.label,
        gold_ref=citation.ref,
        gold_quote=citation.quote,
        system_refs=";".join(j.ref_id for j in cited),
        system_quote=" | ".join(j.quote or "" for j in cited),
        note=" | ".join(f"{j.ref_id}: {j.note}" for j in notes),
    )
