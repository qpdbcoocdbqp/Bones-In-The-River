"""A small on-disk key -> bytes store (sqlite), shared by the LLM and embedding caches.

"Temporary" means it can be deleted at any time and rebuilt by rerunning; nothing else depends on
it. One connection per store, guarded by a lock, because RetrievalVerifier calls the LLM from a
thread pool.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

DEFAULT_CACHE_DIR = Path("out/.cache")


def cache_key(*parts: object) -> str:
    """sha256 of the parts as JSON, so ("a", "bc") and ("ab", "c") differ."""
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()


class DiskCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value BLOB)")
        self._db.commit()

    def get(self, key: str) -> bytes | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return None if row is None else bytes(row[0])

    def get_many(self, keys: list[str]) -> dict[str, bytes]:
        found: dict[str, bytes] = {}
        with self._lock:
            for start in range(0, len(keys), 500):  # stay under sqlite's variable limit
                chunk = keys[start : start + 500]
                marks = ",".join("?" * len(chunk))
                rows = self._db.execute(
                    f"SELECT key, value FROM cache WHERE key IN ({marks})", chunk
                ).fetchall()
                found.update((k, bytes(v)) for k, v in rows)
        return found

    def put_many(self, items: dict[str, bytes]) -> None:
        with self._lock:
            self._db.executemany(
                "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)", items.items()
            )
            self._db.commit()

    def put(self, key: str, value: bytes) -> None:
        self.put_many({key: value})

    def delete(self, key: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM cache WHERE key = ?", (key,))
            self._db.commit()
