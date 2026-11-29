from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Label(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = (
        "partially_supported"  # relevant but incomplete: the quote covers only part of the sentence
    )
    NOT_ENOUGH_INFO = "not_enough_info"


class Reference(BaseModel):
    id: str
    text: str
    title: str = ""  # from sources.json; tells the recheck who speaks and what the document covers

    @property
    def name(self) -> str:
        """How prompts refer to the document: the id alone says nothing (e.g. "R1")."""
        return f"{self.id}: {self.title}" if self.title else self.id


class Sentence(BaseModel):
    id: str  # e.g. "p3s2": sentence 2 of paragraph 3
    text: str  # original text (Markdown kept)
    claim: str  # plain text sent to the judge (link syntax removed)
    context: str = ""  # the previous sentence of the paragraph, to resolve words like 這／此


class Block(BaseModel):
    kind: Literal["verbatim", "paragraph"]  # verbatim: headings, rules; emitted as-is, not verified
    text: str
    sentences: list[Sentence] = Field(default_factory=list)


class Judgement(BaseModel):
    """One sentence's judgement against one reference. quote and span are set only if the quote
    check passed."""

    sentence_id: str
    ref_id: str
    label: Label
    quote: str | None = None
    span: tuple[int, int] | None = None  # character range of the quote in the full reference text
    note: str = ""
    # ranges of the reference text the judge was shown (retrieval mode); [] = the pair was skipped
    # before any LLM call; None = the whole reference was shown
    shown: list[tuple[int, int]] | None = None


class SentenceResult(BaseModel):
    sentence: Sentence
    judgements: list[Judgement] = Field(default_factory=list)

    def with_label(self, label: Label) -> list[Judgement]:
        return [j for j in self.judgements if j.label is label]


class BlockResult(BaseModel):
    block: Block
    results: list[SentenceResult] = Field(default_factory=list)

    def ref_ids(self, label: Label) -> list[str]:
        """Union of reference ids judged as `label` over all sentences in the paragraph, in order of
        first appearance."""
        seen: dict[str, None] = {}
        for result in self.results:
            for judgement in result.with_label(label):
                seen.setdefault(judgement.ref_id)
        return list(seen)


class RunMeta(BaseModel):
    model: str
    prompt_version: str
    calibrated: bool = False
    ref_ids: list[str]
    calls: int = 0  # judge + recheck calls the verifier made (format retries not counted)
    errors: list[str] = Field(default_factory=list)
    elapsed_s: float | None = None  # wall time of annotate
    usage: dict[str, float] = Field(
        default_factory=dict
    )  # client / embedder cost counters (requests, cache hits, tokens); see cli.mark


class Annotation(BaseModel):
    meta: RunMeta
    blocks: list[BlockResult]


class SampleMeta(BaseModel):
    """Sampling info of the label sheet: stratum population sizes, and the stratum of each sampled
    sentence. Used for weighting in evaluation."""

    population: dict[str, int]
    sampled: dict[str, str]  # sentence_id -> stratum


GoldLevel = Literal["full", "partial", "none"]


class GoldRow(BaseModel):
    """Human label: whether the sentence is fully supported / partially related / unsourced in the
    given references, and by which."""

    sentence_id: str
    level: GoldLevel
    refs: frozenset[str] = frozenset()


class GoldCitation(BaseModel):
    """One quote of golden.json, located in the reference text."""

    ref: str
    quote: str
    span: tuple[int, int] | None  # None: the quote cannot be located uniquely in the raw text
    alone: bool = False  # this passage alone fully supports the sentence


class GoldSentence(BaseModel):
    """One sentence of golden.json (examples/<name>/golden.json)."""

    id: str
    label: GoldLevel  # full = the citations together fully support the sentence
    single_passage_full: bool = False  # one passage alone does (the only kind `mark` outputs)
    citations: list[GoldCitation] = Field(default_factory=list)
    note: str = ""

    def row(self) -> GoldRow:
        """As a golden.single.csv row: full only if one passage alone supports the sentence."""
        if self.single_passage_full:
            return GoldRow(
                sentence_id=self.id,
                level="full",
                refs=frozenset(c.ref for c in self.citations if c.alone),
            )
        level: GoldLevel = "partial" if self.label == "full" else self.label
        return GoldRow(
            sentence_id=self.id, level=level, refs=frozenset(c.ref for c in self.citations)
        )


class RefResult(BaseModel):
    """Outcome of downloading one reference link (one entry of sources.json)."""

    id: str
    title: str
    url: str
    file: str | None  # None when the download failed or the text was unusable
    error: str | None = None


class ManualRef(BaseModel):
    """A reference whose content is unusable and has to be fetched by hand."""

    id: str
    title: str
    url: str | None
    reason: str
