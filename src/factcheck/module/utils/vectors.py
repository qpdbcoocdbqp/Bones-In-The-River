"""On-disk vector store and passage index (numpy only).

Why not a vector database: the corpus is a few thousand passages (a handful of references), so an
exact search is one matrix product (milliseconds). What matters is not rebuilding: embeddings are
computed once, saved as `.npz`, and loaded in a fraction of a second on the next run.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float32]


def unit_rows(vectors: Sequence[Sequence[float]] | Matrix) -> Matrix:
    """Float32 rows scaled to length 1, so a dot product is the cosine similarity."""
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, 1.0, norms)).astype(np.float32)


def fingerprint_of(embedder: object) -> str:
    """What makes two vectors comparable: the model and the prefixes used (embedders without a
    `fingerprint` are identified by their model name)."""
    fingerprint = getattr(embedder, "fingerprint", None)
    return str(fingerprint if fingerprint is not None else getattr(embedder, "model", "?"))


def digest(*parts: object) -> str:
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()


class _Hashable(Protocol):
    id: str
    text: str


@dataclass(frozen=True)
class Hit:
    ref_id: str
    start: int
    end: int
    score: float


class PassageIndex:
    """Unit vectors of every passage of a set of references, searchable by cosine similarity."""

    VERSION = 1

    def __init__(
        self,
        ref_ids: Sequence[str],
        ref_index: NDArray[np.int32],
        spans: NDArray[np.int64],
        vectors: Matrix,
    ) -> None:
        self.ref_ids = list(ref_ids)
        self.ref_index = ref_index
        self.spans = spans
        self.vectors = vectors

    def __len__(self) -> int:
        return int(self.vectors.shape[0])

    def passages(self) -> list[tuple[str, int, int]]:
        """(reference id, start, end) of every passage, in index order."""
        owners = (self.ref_ids[i] for i in self.ref_index)
        return [(ref, int(a), int(b)) for ref, (a, b) in zip(owners, self.spans, strict=True)]

    def search(self, queries: Matrix, k: int) -> list[list[Hit]]:
        """The k most similar passages (over all references) for each query row, best first."""
        if not len(self):
            return [[] for _ in range(len(queries))]
        scores = queries @ self.vectors.T  # (queries, passages)
        k = min(k, scores.shape[1])
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        results: list[list[Hit]] = []
        for q in range(len(queries)):
            order = top[q][np.argsort(-scores[q, top[q]])]
            results.append(
                [
                    Hit(
                        self.ref_ids[self.ref_index[i]],
                        int(self.spans[i, 0]),
                        int(self.spans[i, 1]),
                        float(scores[q, i]),
                    )
                    for i in order
                ]
            )
        return results

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            version=np.int32(self.VERSION),
            ref_ids=np.array(self.ref_ids),
            ref_index=self.ref_index,
            spans=self.spans,
            vectors=self.vectors,
        )
        tmp.replace(path)  # a half-written file is never seen as the index

    @classmethod
    def load(cls, path: Path) -> PassageIndex | None:
        """None if the file is missing, unreadable or of another version (then rebuild)."""
        try:
            with np.load(path, allow_pickle=False) as data:
                if int(data["version"]) != cls.VERSION:
                    return None
                return cls(
                    [str(r) for r in data["ref_ids"]],
                    data["ref_index"],
                    data["spans"],
                    data["vectors"],
                )
        except (OSError, ValueError, KeyError):
            return None


class VectorStore:
    """key -> unit vector, persisted as one `.npz` (the embeddings of the article's sentences)."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._vectors: dict[str, Matrix] = {}
        self._dirty = False
        if path is not None and path.exists():
            try:
                with np.load(path, allow_pickle=False) as data:
                    keys, matrix = data["keys"], data["vectors"]
                    self._vectors = {str(k): matrix[i] for i, k in enumerate(keys)}
            except (OSError, ValueError, KeyError):
                self._vectors = {}

    def __len__(self) -> int:
        return len(self._vectors)

    def get(self, keys: Sequence[str]) -> dict[str, Matrix]:
        return {k: self._vectors[k] for k in keys if k in self._vectors}

    def put(self, items: Mapping[str, Matrix]) -> None:
        if items:
            self._vectors.update(items)
            self._dirty = True

    def save(self) -> None:
        if self._path is None or not self._dirty:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(self._vectors)
        tmp = self._path.with_suffix(".tmp.npz")
        np.savez(tmp, keys=np.array(keys), vectors=np.stack([self._vectors[k] for k in keys]))
        tmp.replace(self._path)
        self._dirty = False
