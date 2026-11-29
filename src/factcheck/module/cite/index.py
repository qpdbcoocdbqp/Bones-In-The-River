"""Build (or load) the passage index of a set of references."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from factcheck.module.app.text import chunk_spans
from factcheck.module.models import Reference
from factcheck.module.utils.embed import Embedder
from factcheck.module.utils.vectors import PassageIndex, digest, fingerprint_of, unit_rows


def passage_spans(text: str, passage_chars: int, overlap: int) -> list[tuple[int, int]]:
    return [(a, b) for a, b in chunk_spans(text, passage_chars, overlap) if text[a:b].strip()]


def index_key(
    references: Sequence[Reference], embedder: Embedder, passage_chars: int, overlap: int
) -> str:
    """Changes whenever the vectors would: another model or prefix, another way of cutting
    passages, or any reference whose text changed."""
    return digest(
        fingerprint_of(embedder),
        passage_chars,
        overlap,
        *(f"{r.id}:{digest(r.text)}" for r in references),
    )


def build_index(
    references: Sequence[Reference], embedder: Embedder, passage_chars: int, overlap: int
) -> PassageIndex:
    ref_index: list[int] = []
    spans: list[tuple[int, int]] = []
    texts: list[str] = []
    for r, reference in enumerate(references):
        for a, b in passage_spans(reference.text, passage_chars, overlap):
            ref_index.append(r)
            spans.append((a, b))
            texts.append(reference.text[a:b])
    vectors = unit_rows(embedder.embed(texts)) if texts else np.empty((0, 0), dtype=np.float32)
    return PassageIndex(
        [r.id for r in references],
        np.asarray(ref_index, dtype=np.int32),
        np.asarray(spans, dtype=np.int64).reshape(-1, 2),
        vectors,
    )


def load_or_build(
    references: Sequence[Reference],
    embedder: Embedder,
    passage_chars: int,
    overlap: int,
    directory: Path | None,
) -> tuple[PassageIndex, bool]:
    """(index, loaded from disk). With a directory the index is saved after a build, so the next
    run with the same references and settings embeds nothing."""
    path = None
    if directory is not None:
        key = index_key(references, embedder, passage_chars, overlap)
        path = directory / f"passages-{key[:16]}.npz"
        if (index := PassageIndex.load(path)) is not None:
            return index, True
    index = build_index(references, embedder, passage_chars, overlap)
    if path is not None:
        index.save(path)
    return index, False
