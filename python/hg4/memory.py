"""Persistent >1M-token on-demand context retrieval addon for HG4 Engine.

Supports two storage backends:
1. **SQLite FTS5** (``--memory-db ./memory.db``): Zero-dependency, single-node
   local persistence using SQLite's built-in FTS5 BM25 inverted index with WAL
   mode. Ideal for local CLI/server deployments with <1-5 ms recall latency.
2. **PostgreSQL** (``--memory-dsn postgresql://...``): Multi-worker production
   persistence using ``psycopg`` (v3) or ``psycopg2`` with GIN-indexed
   ``tsvector`` full-text search and ``ts_rank_cd`` scoring.

Both backends share:
- Automatic secret redaction (``sk-...``, ``ghp_...``, ``hf_...``, ``AIza...``,
  ``AKIA...``) before persistence so credentials never land in storage.
- Word-boundary-aware chunking for arbitrary-length turns (>1M tokens).
- Belief-collapse via ``supersedes_id`` so corrected/updated facts mark prior
  facts inactive and never pollute recall.
- Constant GPU KV cache footprint: only a bounded ``[Persistent Context Recall]``
  block (``max_chars``) is injected into the hot 4k-8k context window.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

_SECRET_RE = re.compile(
    r"(?:"
    r"sk-[A-Za-z0-9_-]{8,}"
    r"|gh[pousr]_[A-Za-z0-9_]{10,}"
    r"|hf_[A-Za-z0-9]{10,}"
    r"|AIza[0-9A-Za-z_-]{10,}"
    r"|AKIA[0-9A-Z]{10,}"
    r")"
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
        "did", "do", "does", "for", "from", "had", "has", "have", "how", "i",
        "if", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or",
        "our", "please", "should", "so", "tell", "than", "that", "the", "their",
        "them", "then", "there", "these", "they", "this", "to", "us", "was",
        "we", "were", "what", "when", "where", "which", "who", "why", "will",
        "with", "would", "you", "your",
    }
)


def redact_secrets(text: str) -> str:
    """Redact common API keys and tokens before persisting text."""
    if not text:
        return text
    return _SECRET_RE.sub("[REDACTED]", text)


def chunk_text(text: str, chunk_chars: int = 800, overlap_chars: int = 100) -> list[str]:
    """Split text into overlapping, word-boundary-aligned chunks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_chars:
        return [cleaned]

    chunks: list[str] = []
    n = len(cleaned)
    start = 0
    step_floor = max(1, chunk_chars // 2)
    while start < n:
        end = min(n, start + chunk_chars)
        if end < n:
            ws = cleaned.rfind(" ", start + step_floor, end)
            nl = cleaned.rfind("\n", start + step_floor, end)
            split_at = max(ws, nl)
            if split_at > start:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = max(start + 1, end - overlap_chars)
        if next_start < end:
            ws_back = cleaned.find(" ", next_start, end)
            if ws_back != -1:
                next_start = ws_back + 1
        start = next_start
    return chunks


def _extract_fts5_terms(query: str, max_terms: int = 16) -> list[str]:
    tokens = _TOKEN_RE.findall(query)
    if not tokens:
        return []
    keywords = [t for t in tokens if t.lower() not in _STOPWORDS]
    selected = keywords if keywords else tokens
    deduped: list[str] = []
    seen: set[str] = set()
    for tok in selected:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            deduped.append(f'"{tok}"')
        if len(deduped) >= max_terms:
            break
    return deduped


def _format_recall_block(records: list[dict[str, Any]], max_chars: int) -> str:
    if not records or max_chars <= 0:
        return ""
    header = "[Persistent Context Recall]\n"
    if len(header) >= max_chars:
        return header[:max_chars]

    lines: list[str] = []
    used = len(header)
    for rec in records:
        role = rec.get("role") or "memory"
        snippet = " ".join(str(rec.get("content") or "").split())
        if not snippet:
            continue
        line = f"- ({role}) {snippet}\n"
        if used + len(line) > max_chars:
            remaining = max_chars - used
            if remaining > 24:
                lines.append(line[: remaining - 4].rstrip() + "...\n")
            break
        lines.append(line)
        used += len(line)

    if not lines:
        return ""
    return (header + "".join(lines)).rstrip()


class _SQLiteBackend:
    """Zero-dependency SQLite FTS5 backend with WAL mode and BM25 ranking."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode = WAL;")
            cur.execute("PRAGMA synchronous = NORMAL;")
            cur.execute("PRAGMA temp_store = MEMORY;")
            cur.execute("PRAGMA mmap_size = 67108864;")
            cur.execute("PRAGMA cache_size = -16384;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    group_id INTEGER NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    active INTEGER NOT NULL DEFAULT 1,
                    superseded_by INTEGER,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memories_session_active
                    ON memories(session_id, active);
                CREATE INDEX IF NOT EXISTS idx_memories_group
                    ON memories(group_id);
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    content,
                    session_id UNINDEXED,
                    role UNINDEXED,
                    tokenize = 'unicode61'
                );
                """
            )
            self._conn.commit()

    def ingest_chunks(
        self,
        session_id: str,
        role: str,
        chunks: list[str],
        supersedes_id: int | None = None,
    ) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            first_id = 0
            inserted_ids: list[int] = []
            for idx, chunk in enumerate(chunks):
                cur.execute(
                    "INSERT INTO memories (group_id, session_id, role, content, chunk_index, active, created_at) "
                    "VALUES (0, ?, ?, ?, ?, 1, ?)",
                    (session_id, role, chunk, idx, now),
                )
                row_id = int(cur.lastrowid)
                if idx == 0:
                    first_id = row_id
                inserted_ids.append(row_id)
                cur.execute(
                    "INSERT INTO memories_fts (rowid, content, session_id, role) VALUES (?, ?, ?, ?)",
                    (row_id, chunk, session_id, role),
                )

            if inserted_ids:
                placeholders = ",".join("?" for _ in inserted_ids)
                cur.execute(
                    f"UPDATE memories SET group_id = ? WHERE id IN ({placeholders})",
                    (first_id, *inserted_ids),
                )

            if supersedes_id is not None and first_id > 0:
                sid = int(supersedes_id)
                stale_rows = cur.execute(
                    "SELECT id FROM memories WHERE (id = ? OR group_id = ?) AND active = 1",
                    (sid, sid),
                ).fetchall()
                stale_ids = [int(r["id"]) for r in stale_rows]
                if stale_ids:
                    ph = ",".join("?" for _ in stale_ids)
                    cur.execute(
                        f"UPDATE memories SET active = 0, superseded_by = ? WHERE id IN ({ph})",
                        (first_id, *stale_ids),
                    )
                    cur.execute(f"DELETE FROM memories_fts WHERE rowid IN ({ph})", stale_ids)

            self._conn.commit()
            return first_id

    def _run_fts5(self, cur: sqlite3.Cursor, fts_query: str, session_id: str | None, top_k: int) -> list[sqlite3.Row]:
        if session_id is not None:
            # FTS5-first top-K when single-session or low-collision; over-fetch 4x for session filter.
            rows = cur.execute(
                "SELECT m.id, m.group_id, m.session_id, m.role, m.content, m.created_at, sub.score "
                "FROM ("
                "  SELECT rowid, bm25(memories_fts) AS score "
                "  FROM memories_fts "
                "  WHERE memories_fts MATCH ? "
                "  ORDER BY score ASC LIMIT ?"
                ") sub "
                "JOIN memories m ON m.id = sub.rowid "
                "WHERE m.session_id = ? AND m.active = 1 "
                "ORDER BY sub.score ASC LIMIT ?",
                (fts_query, int(top_k) * 4, session_id, int(top_k)),
            ).fetchall()
            if len(rows) >= int(top_k):
                return rows
            return cur.execute(
                "SELECT m.id, m.group_id, m.session_id, m.role, m.content, m.created_at, "
                "bm25(memories_fts) AS score "
                "FROM memories_fts "
                "JOIN memories m ON m.id = memories_fts.rowid "
                "WHERE memories_fts MATCH ? AND m.session_id = ? AND m.active = 1 "
                "ORDER BY score ASC LIMIT ?",
                (fts_query, session_id, int(top_k)),
            ).fetchall()
        return cur.execute(
            "SELECT m.id, m.group_id, m.session_id, m.role, m.content, m.created_at, sub.score "
            "FROM ("
            "  SELECT rowid, bm25(memories_fts) AS score "
            "  FROM memories_fts "
            "  WHERE memories_fts MATCH ? "
            "  ORDER BY score ASC LIMIT ?"
            ") sub "
            "JOIN memories m ON m.id = sub.rowid "
            "WHERE m.active = 1 "
            "ORDER BY sub.score ASC LIMIT ?",
            (fts_query, int(top_k), int(top_k)),
        ).fetchall()

    def recall_records(
        self,
        query: str,
        session_id: str | None = None,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        terms = _extract_fts5_terms(query)
        if not terms or top_k <= 0:
            return []

        with self._lock:
            cur = self._conn.cursor()
            rows: list[sqlite3.Row] = []
            if len(terms) > 1:
                rows = self._run_fts5(cur, " AND ".join(terms), session_id, top_k)
            if not rows:
                rows = self._run_fts5(cur, " OR ".join(terms), session_id, top_k)

        return [
            {
                "id": int(r["id"]),
                "group_id": int(r["group_id"]),
                "session_id": r["session_id"],
                "role": r["role"],
                "content": r["content"],
                "created_at": float(r["created_at"]),
                "score": float(r["score"]),
            }
            for r in rows
        ]

    def count(self, active_only: bool = True, session_id: str | None = None) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if active_only:
            clauses.append("active = 1")
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            row = self._conn.execute(f"SELECT COUNT(*) AS cnt FROM memories {where}", params).fetchone()
            return int(row["cnt"]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class _PostgresBackend:
    """PostgreSQL backend using psycopg (v3) or psycopg2 with GIN tsvector FTS."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._lock = threading.RLock()
        self._conn = self._connect(dsn)
        self._init_schema()

    @staticmethod
    def _connect(dsn: str) -> Any:
        try:
            import psycopg

            return psycopg.connect(dsn)
        except ImportError:
            try:
                import psycopg2

                return psycopg2.connect(dsn)
            except ImportError as exc:
                raise ImportError(
                    "PostgreSQL memory backend requires `psycopg` or `psycopg2`. "
                    "Install one with `pip install psycopg[binary]` or use `--memory-db` for SQLite FTS5."
                ) from exc

    def _init_schema(self) -> None:
        with self._lock:
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS hg4_memories (
                        id BIGSERIAL PRIMARY KEY,
                        group_id BIGINT NOT NULL,
                        session_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        content_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
                        chunk_index INTEGER NOT NULL DEFAULT 0,
                        active BOOLEAN NOT NULL DEFAULT TRUE,
                        superseded_by BIGINT,
                        created_at DOUBLE PRECISION NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_hg4_memories_tsv
                        ON hg4_memories USING GIN (content_tsv);
                    CREATE INDEX IF NOT EXISTS idx_hg4_memories_session_active
                        ON hg4_memories (session_id, active);
                    CREATE INDEX IF NOT EXISTS idx_hg4_memories_group
                        ON hg4_memories (group_id);
                    """
                )
            self._conn.commit()

    def ingest_chunks(
        self,
        session_id: str,
        role: str,
        chunks: list[str],
        supersedes_id: int | None = None,
    ) -> int:
        now = time.time()
        with self._lock:
            with self._conn.cursor() as cur:
                first_id = 0
                inserted_ids: list[int] = []
                for idx, chunk in enumerate(chunks):
                    cur.execute(
                        "INSERT INTO hg4_memories (group_id, session_id, role, content, chunk_index, active, created_at) "
                        "VALUES (0, %s, %s, %s, %s, TRUE, %s) RETURNING id",
                        (session_id, role, chunk, idx, now),
                    )
                    row_id = int(cur.fetchone()[0])
                    if idx == 0:
                        first_id = row_id
                    inserted_ids.append(row_id)

                if inserted_ids:
                    cur.execute(
                        "UPDATE hg4_memories SET group_id = %s WHERE id = ANY(%s)",
                        (first_id, inserted_ids),
                    )

                if supersedes_id is not None and first_id > 0:
                    sid = int(supersedes_id)
                    cur.execute(
                        "UPDATE hg4_memories SET active = FALSE, superseded_by = %s "
                        "WHERE (id = %s OR group_id = %s) AND active = TRUE",
                        (first_id, sid, sid),
                    )
            self._conn.commit()
            return first_id

    def recall_records(
        self,
        query: str,
        session_id: str | None = None,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        tokens = _TOKEN_RE.findall(query)
        if not tokens or top_k <= 0:
            return []
        keywords = [t for t in tokens if t.lower() not in _STOPWORDS] or tokens
        ts_or = " | ".join(keywords[:16])

        with self._lock:
            with self._conn.cursor() as cur:
                if session_id is not None:
                    cur.execute(
                        "SELECT id, group_id, session_id, role, content, created_at, "
                        "ts_rank_cd(content_tsv, to_tsquery('english', %s)) AS score "
                        "FROM hg4_memories "
                        "WHERE active = TRUE AND session_id = %s "
                        "AND content_tsv @@ to_tsquery('english', %s) "
                        "ORDER BY score DESC LIMIT %s",
                        (ts_or, session_id, ts_or, int(top_k)),
                    )
                else:
                    cur.execute(
                        "SELECT id, group_id, session_id, role, content, created_at, "
                        "ts_rank_cd(content_tsv, to_tsquery('english', %s)) AS score "
                        "FROM hg4_memories "
                        "WHERE active = TRUE "
                        "AND content_tsv @@ to_tsquery('english', %s) "
                        "ORDER BY score DESC LIMIT %s",
                        (ts_or, ts_or, int(top_k)),
                    )
                rows = cur.fetchall()

        return [
            {
                "id": int(r[0]),
                "group_id": int(r[1]),
                "session_id": r[2],
                "role": r[3],
                "content": r[4],
                "created_at": float(r[5]),
                "score": float(r[6]),
            }
            for r in rows
        ]

    def count(self, active_only: bool = True, session_id: str | None = None) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if active_only:
            clauses.append("active = TRUE")
        if session_id is not None:
            clauses.append("session_id = %s")
            params.append(session_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            with self._conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) FROM hg4_memories {where}", params)
                row = cur.fetchone()
                return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class PersistentMemoryStore:
    """Unlimited (>1M token) persistent on-demand context retrieval store.

    Provides zero-dependency SQLite FTS5 persistence (``db_path``) for local
    single-node deployments and PostgreSQL ``tsvector`` persistence (``dsn``)
    for multi-worker production servers.
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        dsn: str | None = None,
        chunk_chars: int = 800,
        overlap_chars: int = 100,
    ) -> None:
        if dsn and db_path:
            raise ValueError("Specify either `db_path` (SQLite FTS5) or `dsn` (PostgreSQL), not both.")
        if not dsn and not db_path:
            raise ValueError("Specify either `db_path` (SQLite FTS5) or `dsn` (PostgreSQL).")

        self.chunk_chars = chunk_chars
        self.overlap_chars = overlap_chars
        self.backend_name = "postgres" if dsn else "sqlite-fts5"
        self._backend: _SQLiteBackend | _PostgresBackend = (
            _PostgresBackend(dsn) if dsn else _SQLiteBackend(db_path)  # type: ignore[arg-type]
        )

    def ingest(
        self,
        session_id: str,
        role: str,
        content: str,
        supersedes_id: int | None = None,
    ) -> int:
        """Redact secrets, chunk content, and persist into full-text storage.

        If ``supersedes_id`` is provided, all chunks belonging to that prior
        fact are marked inactive (belief-collapse) so stale facts never
        pollute recall. Returns the primary integer ID of the ingested fact.
        """
        sanitized = redact_secrets(str(content or ""))
        chunks = chunk_text(sanitized, chunk_chars=self.chunk_chars, overlap_chars=self.overlap_chars)
        if not chunks:
            return 0
        return self._backend.ingest_chunks(
            session_id=str(session_id or "default"),
            role=str(role or "user"),
            chunks=chunks,
            supersedes_id=supersedes_id,
        )

    def recall_records(
        self,
        query: str,
        session_id: str | None = None,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        """Return raw top-K active matching chunks ranked by BM25 / ts_rank_cd."""
        return self._backend.recall_records(query=query, session_id=session_id, top_k=top_k)

    def recall(
        self,
        query: str,
        session_id: str | None = None,
        top_k: int = 6,
        max_chars: int = 2400,
    ) -> str:
        """Retrieve top-K active facts and format a bounded ``[Persistent Context Recall]`` block."""
        records = self.recall_records(query=query, session_id=session_id, top_k=top_k)
        return _format_recall_block(records, max_chars=max_chars)

    def count(self, active_only: bool = True, session_id: str | None = None) -> int:
        """Return total stored chunk count."""
        return self._backend.count(active_only=active_only, session_id=session_id)

    def close(self) -> None:
        self._backend.close()

    def __enter__(self) -> PersistentMemoryStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
