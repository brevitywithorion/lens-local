"""Local SQLite + NumPy vector index with SHA-256 incremental indexing and profile guard."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from lens_local.embedder import Embedder
from lens_local.models import PhotoItem, SearchResult


class ProfileMismatchError(ValueError):
    """Raised when the requested model profile does not match the index's recorded profile."""


@dataclass(frozen=True)
class IndexStats:
    indexed_new: int
    skipped_unchanged: int
    total_photos: int
    profile: str
    model_id: str


class LocalVectorIndex:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS index_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS photos (
                    source TEXT NOT NULL,
                    external_id TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    local_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    modified_at TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    indexed_at TEXT NOT NULL,
                    PRIMARY KEY (source, external_id)
                )
                """
            )

    def get_recorded_profile(self) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM index_meta WHERE key = 'profile'").fetchone()
            return str(row["value"]) if row else None

    def get_meta(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM index_meta").fetchall()
            return {str(r["key"]): str(r["value"]) for r in rows}

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM photos")
            conn.execute("DELETE FROM index_meta")

    def _ensure_profile(self, embedder: Embedder, rebuild: bool = False) -> None:
        recorded = self.get_recorded_profile()
        if recorded is not None and recorded != embedder.profile.name:
            if not rebuild:
                raise ProfileMismatchError(
                    f"Index at '{self.db_path}' was built with profile '{recorded}', "
                    f"not '{embedder.profile.name}'. Pass --profile {recorded} or --rebuild."
                )
            self.clear()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO index_meta (key, value) VALUES ('profile', ?)",
                (embedder.profile.name,),
            )
            conn.execute(
                "INSERT OR REPLACE INTO index_meta (key, value) VALUES ('model_id', ?)",
                (embedder.profile.model_id,),
            )
            conn.execute(
                "INSERT OR REPLACE INTO index_meta (key, value) VALUES ('dimension', ?)",
                (str(embedder.profile.dimension),),
            )

    def index_items(
        self,
        items: Iterable[PhotoItem],
        embedder: Embedder,
        rebuild: bool = False,
    ) -> IndexStats:
        self._ensure_profile(embedder, rebuild=rebuild)
        indexed_new = 0
        skipped_unchanged = 0
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            for item in items:
                existing = conn.execute(
                    "SELECT sha256 FROM photos WHERE source = ? AND external_id = ?",
                    (item.source, item.external_id),
                ).fetchone()
                if existing and str(existing["sha256"]) == item.sha256:
                    skipped_unchanged += 1
                    continue

                vec = embedder.embed_image(item.local_path).astype(np.float32)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO photos
                    (source, external_id, display_name, local_path, sha256, modified_at, embedding, indexed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.source,
                        item.external_id,
                        item.display_name,
                        str(item.local_path),
                        item.sha256,
                        item.modified_at,
                        vec.tobytes(),
                        now_iso,
                    ),
                )
                indexed_new += 1

            total = int(conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0])

        return IndexStats(
            indexed_new=indexed_new,
            skipped_unchanged=skipped_unchanged,
            total_photos=total,
            profile=embedder.profile.name,
            model_id=embedder.profile.model_id,
        )

    def search(
        self,
        query: str,
        embedder: Embedder,
        top_k: int = 5,
        source: str | None = None,
    ) -> list[SearchResult]:
        recorded = self.get_recorded_profile()
        if recorded is None:
            return []
        if recorded != embedder.profile.name:
            raise ProfileMismatchError(
                f"Cannot search index built with profile '{recorded}' using profile '{embedder.profile.name}'."
            )

        q_vec = embedder.embed_text(query).astype(np.float32)
        with self._connect() as conn:
            if source:
                rows = conn.execute(
                    "SELECT source, external_id, display_name, local_path, modified_at, embedding "
                    "FROM photos WHERE source = ?",
                    (source,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT source, external_id, display_name, local_path, modified_at, embedding FROM photos"
                ).fetchall()

        if not rows:
            return []

        matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        scores = matrix @ q_vec
        ranked_indices = np.argsort(-scores)[: max(1, top_k)]
        results: list[SearchResult] = []
        for idx in ranked_indices:
            row = rows[int(idx)]
            results.append(
                SearchResult(
                    score=round(float(scores[int(idx)]), 4),
                    source=str(row["source"]),
                    external_id=str(row["external_id"]),
                    display_name=str(row["display_name"]),
                    local_path=str(row["local_path"]),
                    modified_at=str(row["modified_at"]),
                )
            )
        return results

    def status(self) -> dict[str, object]:
        meta = self.get_meta()
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0])
            by_source_rows = conn.execute(
                "SELECT source, COUNT(*) AS cnt FROM photos GROUP BY source ORDER BY source"
            ).fetchall()
        return {
            "db_path": str(self.db_path),
            "profile": meta.get("profile"),
            "model_id": meta.get("model_id"),
            "total_photos": total,
            "by_source": {str(r["source"]): int(r["cnt"]) for r in by_source_rows},
        }
