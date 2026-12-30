"""Paired comparison of two runs over the same articles: the recall / precision difference and its
bootstrap confidence interval.

Sentences of one paragraph share passages, so whole paragraphs are resampled, the same ones for
both runs; every article keeps its own number of paragraphs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .citations import CitationReport, Tally

# (paragraphs, 4): sentences with a source, labeled sentences, citations found, system citations
Counts = NDArray[np.int64]
Metric = NDArray[np.float64]

_RECALL, _PRECISION = 0, 2  # column of the numerator; the denominator is the next one


@dataclass(frozen=True)
class Difference:
    """One metric of run A and of run B, and B - A (None: a denominator is zero)."""

    a: float | None
    b: float | None
    low: float | None = None  # 95% interval of b - a
    high: float | None = None

    @property
    def delta(self) -> float | None:
        return None if self.a is None or self.b is None else self.b - self.a


@dataclass(frozen=True)
class Comparison:
    recall: Difference
    precision: Difference
    paragraphs: int
    fewest: int  # paragraphs of the article that has the fewest


def compare(
    runs: Sequence[tuple[CitationReport, CitationReport]], *, samples: int = 2000, seed: int = 0
) -> Comparison:
    """`runs`: the (A, B) reports of each article. No interval if every article has a single
    paragraph: there is only one possible resample, which would look like perfect certainty."""
    pairs = [_aligned(a, b) for a, b in runs]
    total = np.stack([sum_counts([p[i] for p in pairs]) for i in (0, 1)])
    sizes = [len(a) for a, _ in pairs]
    varied = max(sizes) > 1
    draws = _resample(pairs, samples if varied else 0, np.random.default_rng(seed))
    return Comparison(
        recall=_difference(total, draws, _RECALL),
        precision=_difference(total, draws, _PRECISION),
        paragraphs=sum(sizes),
        fewest=min(sizes),
    )


def sum_counts(parts: Sequence[Counts]) -> Counts:
    return np.sum([p.sum(axis=0) for p in parts], axis=0, dtype=np.int64)


def _aligned(a: CitationReport, b: CitationReport) -> tuple[Counts, Counts]:
    """Both runs' counts per paragraph, in the same order."""
    if not a.paragraphs:
        raise ValueError("no sentence with a golden citation in the run")
    gold_a, gold_b = (
        {k: (t.labeled, t.citations) for k, t in r.paragraphs.items()} for r in (a, b)
    )
    if gold_a != gold_b:
        raise ValueError("the two runs do not cover the same golden citations")
    return _counts(a, list(gold_a)), _counts(b, list(gold_a))


def _counts(report: CitationReport, keys: Sequence[str]) -> Counts:
    def row(t: Tally) -> tuple[int, int, int, int]:
        return t.sourced, t.labeled, t.found, t.system_citations

    return np.array([row(report.paragraphs[k]) for k in keys], dtype=np.int64)


def _resample(
    pairs: Sequence[tuple[Counts, Counts]], samples: int, rng: np.random.Generator
) -> Counts:
    """(samples, 2 runs, 4): total counts of each resample."""
    total = np.zeros((samples, 2, 4), dtype=np.int64)
    for a, b in pairs:
        both = np.stack([a, b], axis=1)  # (paragraphs, 2, 4)
        picks = rng.integers(0, len(both), size=(samples, len(both)))
        total += both[picks].sum(axis=1)
    return total


def _difference(total: Counts, draws: Counts, numerator: int) -> Difference:
    def ratio(counts: Counts) -> Metric:
        below = counts[..., numerator + 1].astype(np.float64)
        result = np.full(below.shape, np.nan)
        np.divide(counts[..., numerator], below, out=result, where=below > 0)
        return result

    a, b = (None if np.isnan(v) else float(v) for v in ratio(total))
    if a is None or b is None:
        return Difference(a, b)
    sampled = ratio(draws)
    deltas = sampled[:, 1] - sampled[:, 0]
    deltas = deltas[~np.isnan(deltas)]
    if not len(deltas):
        return Difference(a, b)
    low, high = np.percentile(deltas, [2.5, 97.5])
    return Difference(a, b, float(low), float(high))
