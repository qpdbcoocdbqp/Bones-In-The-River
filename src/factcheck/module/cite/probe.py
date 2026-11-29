"""Stages A-C of dev/next_marker.md §2 without the LLM: for one retrieval setting, how many gold
passages reach the judge and how much text that costs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from factcheck.module.models import GoldSentence, Reference, Sentence

from .retrieval import Selection

Span = tuple[int, int]


@dataclass
class ProbeResult:
    gold_passages: int = 0  # gold `alone` passages of single-passage-full sentences
    kept: int = 0  # stage A: their (sentence, ref) pair survived top_refs
    shown: int = 0  # stage B: the passage lies entirely inside what the judge would read
    pairs: int = 0  # (sentence, ref) pairs that would get a judge call
    chars: int = 0  # characters shown to the judge over those pairs
    skipped: int = 0  # stage C: pairs dropped by min_score before any LLM call
    # stage C: best rerank score of each pair, split by whether gold cites that ref for the
    # sentence at all (full or partial) -- to place min_score between the two distributions
    positive_scores: list[float] = field(default_factory=list)
    negative_scores: list[float] = field(default_factory=list)

    @property
    def recall(self) -> float | None:
        return self.shown / self.gold_passages if self.gold_passages else None

    @property
    def kept_rate(self) -> float | None:
        return self.kept / self.gold_passages if self.gold_passages else None


def score_plan(
    plans: Mapping[tuple[str, str], Selection],
    sentences: Sequence[Sentence],
    references: Sequence[Reference],
    golden: Mapping[str, GoldSentence],
) -> ProbeResult:
    result = ProbeResult()
    for (sid, ref_id), selection in plans.items():
        if selection.ranges is None:
            result.skipped += 1
        else:
            result.pairs += 1
            result.chars += sum(b - a for a, b in selection.ranges)
        if selection.best_score is not None:
            gold = golden.get(sid)
            cited = gold is not None and any(c.ref == ref_id for c in gold.citations)
            (result.positive_scores if cited else result.negative_scores).append(
                selection.best_score
            )
    known = {r.id for r in references}
    for s in sentences:
        gold = golden.get(s.id)
        if gold is None or not gold.single_passage_full:
            continue
        for c in gold.citations:
            if not c.alone or c.span is None or c.ref not in known:
                continue
            result.gold_passages += 1
            planned = plans.get((s.id, c.ref))
            if planned is None:
                continue
            result.kept += 1
            if planned.ranges is not None and any(
                a <= c.span[0] and c.span[1] <= b for a, b in planned.ranges
            ):
                result.shown += 1
    return result


class NoLLM:
    """The probe never judges; a call here would be a bug, so fail loudly."""

    model = "none"

    def complete(
        self, prompt: str, system: str | None = None, schema: dict[str, Any] | None = None
    ) -> str:
        raise RuntimeError("probe must not call the LLM")
