from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import batched
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from factcheck.module.app.text import (
    appears_in,
    chunk_spans,
    locate_in_excerpts,
    means_nothing,
    missing_figures,
)
from factcheck.module.models import Judgement, Label, Reference, Sentence
from factcheck.module.utils.llm import LLMClient, LLMFormatError, LLMTransportError, complete_json

from .prompts import (
    CONFIRM_SCHEMA,
    CONFIRM_SYSTEM,
    MAX_QUOTE_CHARS,
    PROMPT_VERSION,
    build_confirm_prompt,
    build_judge_prompt,
    judge_schema,
    judge_system,
)

MAX_TRANSPORT_FAILURES = (
    3  # abort after this many consecutive connection failures instead of timing out on every batch
)

# Of several judgements for the same (sentence, reference), keep the best: supported >
# partially_supported > not_enough_info
_RANK = {Label.SUPPORTED: 0, Label.PARTIAL: 1, Label.NOT_ENOUGH_INFO: 2}


class JudgeItem(BaseModel):
    id: str
    quote: str
    note: str = ""  # judge-v7 no longer asks for it (it restated the quote); kept for old answers

    @field_validator("id", mode="before")
    @classmethod
    def _strip_brackets(cls, value: object) -> object:
        """The prompt marks sentences as `[p1s1]`; the model sometimes returns the brackets too."""
        return value.strip().strip("[]").strip() if isinstance(value, str) else value


class JudgeResponse(BaseModel):
    # Items are not validated yet: one bad item (e.g. quote is null) must not invalidate the other
    # valid items in the batch. Required: an answer without the field is malformed, not "no quote"
    results: list[Any]


class ClaimEvidence(BaseModel):
    claim: str
    evidence: str = ""  # words of the quote that state the claim; empty = not stated


class ConfirmResponse(BaseModel):
    verdict: Literal["full", "partial", "unrelated"]
    missing: str = ""  # details the quote does not state
    claims: list[ClaimEvidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def _missing_from_claims(self) -> ConfirmResponse:
        """judge-v10 asks for claim + evidence pairs; what is missing is derived from them. A
        verdict of "full" with a claim that has no evidence is contradictory, so it is not
        trusted: the claim counts as missing and the verdict drops to partial."""
        if self.claims:
            absent = [c.claim for c in self.claims if not c.evidence.strip()]
            self.missing = "; ".join(absent)
            if absent and self.verdict == "full":
                self.verdict = "partial"
        return self

    def verified(self, quote: str) -> ConfirmResponse:
        """Trust only evidence that really occurs in the quote, and derive the verdict from it:
        every claim evidenced = full; some = partial; none = unrelated if the model said so,
        else partial. (The model's own verdict was seen to contradict its claim list both ways:
        "partial" with every claim evidenced, "full" with a claim missing.)"""
        if not self.claims:
            return self
        absent = [c.claim for c in self.claims if not appears_in(c.evidence, quote)]
        verdict: Literal["full", "partial", "unrelated"]
        if not absent:
            verdict = "full"
        elif len(absent) == len(self.claims) and self.verdict == "unrelated":
            verdict = "unrelated"
        else:
            verdict = "partial"
        return self.model_copy(update={"verdict": verdict, "missing": "; ".join(absent)})

    @field_validator("missing", mode="before")
    @classmethod
    def _flatten(cls, value: object) -> object:
        """The model sometimes answers `"missing": null` (nothing missing) or a list of the missing
        claims instead of one string."""
        if value is None:
            return ""
        if isinstance(value, list):
            return "; ".join(str(item) for item in value)
        return value


@dataclass
class VerifyResult:
    judgements: dict[
        str, Judgement
    ]  # sentence_id -> final judgement of that sentence against this reference
    errors: list[str] = field(default_factory=list)
    calls: int = 0
    # sentence_id -> further quotes of this reference, besides the one in `judgements`
    extra: dict[str, list[Judgement]] = field(default_factory=dict)


class Verifier(Protocol):
    model: str
    prompt_version: str

    def verify(self, sentences: Sequence[Sentence], reference: Reference) -> VerifyResult: ...


@runtime_checkable
class Preparing(Protocol):
    """Optional: a verifier that wants to see all sentences and references before the first
    verify call (e.g. to skip unlikely sentence/reference pairs)."""

    def prepare(self, sentences: Sequence[Sentence], references: Sequence[Reference]) -> None: ...


def pick_best(sentence_id: str, ref_id: str, candidates: Sequence[Judgement]) -> Judgement:
    """Pick the best judgement; on ties keep the first; among not_enough_info prefer one with an
    explanation (downgrade reason)."""
    if not candidates:
        return Judgement(sentence_id=sentence_id, ref_id=ref_id, label=Label.NOT_ENOUGH_INFO)
    return min(candidates, key=lambda j: (_RANK[j.label], not j.note))


def pick_several(
    sentence_id: str, ref_id: str, candidates: Sequence[Judgement], limit: int
) -> list[Judgement]:
    """The best judgement first, then further ones that cite another passage (at most `limit`)."""
    ranked = sorted(candidates, key=lambda j: _RANK[j.label])  # stable: the model's order
    kept: list[Judgement] = []
    for judgement in ranked:
        if (span := judgement.span) is None or len(kept) == limit:
            continue
        if not any(k.span and span[0] < k.span[1] and k.span[0] < span[1] for k in kept):
            kept.append(judgement)
    return kept or [pick_best(sentence_id, ref_id, candidates)]


class LLMVerifier:
    def __init__(
        self,
        client: LLMClient,
        *,
        max_chars: int = 30_000,
        overlap: int = 500,
        batch_size: int = 1,
        retries: int = 2,
        max_quotes: int = 1,
    ) -> None:
        if max_quotes < 1:
            raise ValueError("max_quotes must be at least 1")
        self._max_quotes = max_quotes
        self.model = client.model
        several = f"+quotes{max_quotes}" if max_quotes > 1 else ""
        self.prompt_version = PROMPT_VERSION + several
        self._client = client
        self._max_chars = max_chars
        self._overlap = overlap
        self._batch_size = batch_size
        self._retries = retries
        self._transport_failures = 0
        self._lock = threading.Lock()  # _call may run on several threads (RetrievalVerifier)

    def verify(self, sentences: Sequence[Sentence], reference: Reference) -> VerifyResult:
        self._transport_failures = 0
        candidates: dict[str, list[Judgement]] = {s.id: [] for s in sentences}
        errors: list[str] = []
        calls = 0
        for start, end in chunk_spans(reference.text, self._max_chars, self._overlap):
            chunk = reference.text[start:end]
            # consecutive calls on the same chunk (friendly to prompt caching)
            for batch in batched(sentences, self._batch_size):
                calls += 1
                where = f"{reference.id}[{start}:{end}]"
                response = self.judge(batch, chunk, where, errors)
                if response is None:
                    continue
                batch_ids = {s.id for s in batch}
                for raw in response.results:
                    try:
                        item = JudgeItem.model_validate(raw)
                    except ValidationError:
                        errors.append(f"{where} skipped malformed item: {str(raw)[:80]}")
                        continue
                    if item.id not in batch_ids:
                        errors.append(
                            f"{where} model returned a sentence id not in this batch: {item.id}"
                        )
                        continue
                    candidates[item.id].append(
                        self._check(item, reference.id, reference.text, [(start, end)])
                    )

        by_id = {s.id: s for s in sentences}
        result = VerifyResult(judgements={}, errors=errors)
        for sid, found in candidates.items():
            (first, *more), checks = self._resolve(by_id[sid], reference, found, errors)
            result.judgements[sid] = first
            if more:
                result.extra[sid] = more
            calls += checks
        result.calls = calls
        return result

    def _resolve(
        self,
        sentence: Sentence,
        reference: Reference,
        found: Sequence[Judgement],
        errors: list[str],
    ) -> tuple[list[Judgement], int]:
        """Stage 2: strictly check supported candidates one by one until one passes. Checking only
        the first would be wrong: if it gets downgraded, a better quote in a later chunk would never
        get a chance. With max_quotes > 1 every candidate is checked, since each may be cited.
        Returns the final judgements (best first) and the number of check calls made."""
        calls = 0
        confirmed: list[Judgement] = []
        for judgement in (j for j in found if j.label is Label.SUPPORTED):
            calls += 1
            confirmed.append(self._confirm(judgement, sentence, reference.name, errors))
            if self._max_quotes == 1 and confirmed[-1].label is Label.SUPPORTED:
                break
        everything = confirmed + [j for j in found if j.label is Label.NOT_ENOUGH_INFO]
        if self._max_quotes == 1:
            return [pick_best(sentence.id, reference.id, everything)], calls
        return pick_several(sentence.id, reference.id, everything, self._max_quotes), calls

    def judge(
        self, sentences: Sequence[Sentence], source: str, where: str, errors: list[str]
    ) -> JudgeResponse | None:
        """One judge call over `sentences` against `source`."""
        return self._call(
            build_judge_prompt(sentences, source),
            JudgeResponse,
            where,
            errors,
            system=judge_system(self._max_quotes),
            json_schema=judge_schema([s.id for s in sentences], self._max_quotes),
        )

    def _call[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        where: str,
        errors: list[str],
        *,
        system: str,
        json_schema: dict[str, Any],
    ) -> T | None:
        """Call and validate; on failure record it and return None. Abort the whole run after
        repeated connection failures."""
        if self._transport_failures >= MAX_TRANSPORT_FAILURES:  # another thread already gave up
            raise LLMTransportError("aborting: repeated connection failures")
        try:
            result = complete_json(
                self._client,
                prompt,
                schema,
                system=system,
                retries=self._retries,
                json_schema=json_schema,
            )
        except LLMTransportError as exc:
            with self._lock:
                self._transport_failures += 1
                failures = self._transport_failures
            errors.append(f"{where} {exc}")
            if failures >= MAX_TRANSPORT_FAILURES:
                raise LLMTransportError(
                    f"{MAX_TRANSPORT_FAILURES} consecutive connection failures, aborting: {exc}"
                ) from exc
            return None
        except LLMFormatError as exc:
            self._transport_failures = 0  # the server responded, just in the wrong format
            errors.append(f"{where} {exc}")
            return None
        self._transport_failures = 0
        return result

    def _confirm(
        self, judgement: Judgement, sentence: Sentence, doc: str, errors: list[str]
    ) -> Judgement:
        """Strictly check whether the quote ALONE fully states the sentence.

        full is kept; partial is downgraded to partially related; unrelated is downgraded to
        not_enough_info. If the check call fails, conservatively treat as partially related.
        """
        where = f"{judgement.ref_id}/{judgement.sentence_id} recheck"
        result = self._call(
            build_confirm_prompt(sentence, judgement.quote or "", doc),
            ConfirmResponse,
            where,
            errors,
            system=CONFIRM_SYSTEM,
            json_schema=CONFIRM_SCHEMA,
        )
        if result is None:
            return judgement.model_copy(
                update={
                    "label": Label.PARTIAL,
                    "note": "Recheck failed; full support not confirmed",
                }
            )
        return self._apply_verdict(result.verified(judgement.quote or ""), judgement, sentence)

    @staticmethod
    def _apply_verdict(
        result: ConfirmResponse, judgement: Judgement, sentence: Sentence
    ) -> Judgement:
        """Turn a verified recheck into the judgement's final label (the hooks in code)."""
        if result.verdict == "full" and (
            wrong := missing_figures(sentence.claim, judgement.quote or "")
        ):
            # the quote has to contain every figure of the statement, not just be on topic
            return judgement.model_copy(
                update={
                    "label": Label.PARTIAL,
                    "note": f"Missing: figure(s) {', '.join(wrong)} not in the quote",
                }
            )
        if result.verdict == "full":
            return judgement
        if result.verdict == "partial":
            missing = "" if means_nothing(result.missing) else result.missing.strip()
            note = f"Missing: {missing}" if missing else judgement.note
            return judgement.model_copy(update={"label": Label.PARTIAL, "note": note})
        return judgement.model_copy(
            update={
                "label": Label.NOT_ENOUGH_INFO,
                "quote": None,
                "span": None,
                "note": "Recheck: the quote is unrelated to the sentence",
            }
        )

    @staticmethod
    def _check(
        item: JudgeItem, ref_id: str, text: str, shown: Sequence[tuple[int, int]]
    ) -> Judgement:
        """Check the model's quote: reasonable length, actually present in what it was shown
        (ranges of the reference text) and uniquely locatable; otherwise downgrade."""

        def downgrade(reason: str) -> Judgement:
            return Judgement(
                sentence_id=item.id, ref_id=ref_id, label=Label.NOT_ENOUGH_INFO, note=reason
            )

        if len(item.quote) > MAX_QUOTE_CHARS:
            return downgrade(
                f"quote too long ({len(item.quote)} chars), "
                "cannot serve as evidence for the sentence"
            )
        span = locate_in_excerpts(item.quote, text, shown)
        if span is None:
            return downgrade(
                "quote check failed (not in source, too short, "
                "or appears multiple times so cannot be located)"
            )
        start, end = span
        if end - start > MAX_QUOTE_CHARS:
            return downgrade(f"located quote too long ({end - start} chars)")
        return Judgement(
            sentence_id=item.id,
            ref_id=ref_id,
            label=Label.SUPPORTED,
            quote=text[start:end],
            span=span,
            note=item.note,
        )
