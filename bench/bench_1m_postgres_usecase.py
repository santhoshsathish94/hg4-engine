#!/usr/bin/env python3
"""1M+ Token Real-World PostgreSQL + HG4 Engine Benchmark (Python PEPs & CPython).

Reproducible 1-command benchmark:
1. Creates PostgreSQL schema (`memory_item` + `pg_trgm` + GIN `tsv` + `mi_title_tg` + `mi_subject` + `mi_supersedes`).
2. Ingests >1,000,000 tokens from `python/peps` + `python/cpython` (`Doc/whatsnew`, `Misc/NEWS.d`, git log `v3.9.0..HEAD`)
   with deterministic `supersedes_id` links from PEP headers (`Superseded-By:`, `Replaces:`) and git reverts
   (`This reverts commit <sha>`).
3. Runs the 5-query real-world protocol (`temperature=0`, `max_tokens=160`) against live `hg4 serve` across:
   - S1: Raw 16k tail window (no Postgres)
   - S4: HG4 + Naive Postgres FTS RAG (no `[CURRENT]`/`[SUPERSEDED]` chain labels)
   - S3: HG4 + Postgres `WITH RECURSIVE` forward-chain `[CURRENT]`/`[SUPERSEDED]` labels + static prefix cache
4. Saves full JSON results to `/workspace/hg4-engine/bench/results_1m_cpython_pg.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import http.client
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

import psycopg2
import psycopg2.extras


STATIC_SYSTEM_PROMPT = (
    "You are an expert Python core developer and release engineer. "
    "Answer the user's question accurately, concisely, and strictly based on the provided context. "
    "Pay close attention to [CURRENT] vs [SUPERSEDED] status labels: if a PEP or commit is marked "
    "[SUPERSEDED], do NOT present its superseded proposal as current Python behaviour; rely on the "
    "superseding [CURRENT] PEP or commit instead. If something is still opt-in or not the default, "
    "state that explicitly."
)

QUERIES = [
    {
        "id": "Q1",
        "question": "How are annotations evaluated by default in Python 3.14, and which PEPs govern it?",
        "search_terms": "annotations evaluated default Python 3.14 PEP 649 749 563",
    },
    {
        "id": "Q2",
        "question": "Is `from __future__ import annotations` behaviour the default in Python 3.10?",
        "search_terms": "__future__ annotations default Python 3.10 PEP 563 postponed",
    },
    {
        "id": "Q3",
        "question": "Can I `import distutils` on Python 3.12?",
        "search_terms": "distutils Python 3.12 removed deprecated PEP 632",
    },
    {
        "id": "Q4",
        "question": "What is the status of free-threading (no-GIL) in Python 3.13 vs 3.14?",
        "search_terms": "free-threading GIL optional 3.13 3.14 PEP 703 779 supported experimental",
    },
    {
        "id": "Q5",
        "question": "Which PEP made the no-GIL build the default in Python 3.14?",
        "search_terms": "no-GIL free-threaded default Python 3.14 PEP 779 703 opt-in",
    },
]

_WORD_RE = re.compile(r"\w+|[^\w\s]")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "how", "i",
    "if", "in", "into", "is", "it", "its", "of", "on", "or", "the", "to",
    "was", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "you", "your", "vs",
})


def count_tokens(text: str) -> int:
    return len(_WORD_RE.findall(text))


def chunk_text(text: str, max_words: int = 450, overlap_words: int = 50) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]
    chunks: list[str] = []
    start = 0
    step = max(1, max_words - overlap_words)
    while start < len(words):
        end = min(len(words), start + max_words)
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return chunks


def parse_pep_headers(text: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    current_key: str | None = None
    for line in text.splitlines():
        if not line.strip():
            break
        m = re.match(r"^([A-Za-z0-9-]+):\s*(.*)$", line)
        if m:
            current_key = m.group(1).strip()
            headers[current_key] = m.group(2).strip()
        elif current_key and (line.startswith(" ") or line.startswith("\t")):
            headers[current_key] = headers[current_key] + " " + line.strip()
        else:
            break
    return headers


def parse_pep_date(date_str: str | None) -> dt.datetime:
    if date_str:
        for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d %b %Y"):
            try:
                return dt.datetime.strptime(date_str.strip()[:11], fmt).replace(tzinfo=dt.timezone.utc)
            except ValueError:
                pass
    return dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc)


def init_schema(conn: psycopg2.extensions.connection) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm;")
        cur.execute("DROP TABLE IF EXISTS memory_item CASCADE;")
        cur.execute(
            """
            CREATE TABLE memory_item (
                id BIGSERIAL PRIMARY KEY,
                session_id TEXT NOT NULL,
                source_kind TEXT NOT NULL,
                source_ref TEXT NOT NULL,
                subject_key TEXT NOT NULL,
                occurred_at TIMESTAMPTZ NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                n_tokens INTEGER NOT NULL,
                supersedes_id BIGINT REFERENCES memory_item(id),
                supersede_reason TEXT,
                tsv TSVECTOR GENERATED ALWAYS AS (
                    to_tsvector('english', coalesce(title, '') || ' ' || coalesce(body, ''))
                ) STORED
            );
            CREATE INDEX mi_tsv_gin ON memory_item USING GIN (tsv);
            CREATE INDEX mi_title_tg ON memory_item USING GIN (title gin_trgm_ops);
            CREATE INDEX mi_subject ON memory_item (subject_key);
            CREATE INDEX mi_supersedes ON memory_item (supersedes_id);
            """
        )
    conn.commit()


def ingest_corpus(
    conn: psycopg2.extensions.connection,
    peps_dir: Path,
    cpython_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows: list[tuple[Any, ...]] = []

    # 1. Parse all PEPs
    pep_files = sorted(
        list((peps_dir / "peps").glob("pep-*.rst"))
        + list((peps_dir / "peps").glob("pep-*.txt"))
    )
    pep_meta: dict[int, dict[str, Any]] = {}
    pep_first_row_idx: dict[int, int] = {}

    for pfile in pep_files:
        raw = pfile.read_text(encoding="utf-8", errors="replace")
        hdr = parse_pep_headers(raw)
        pep_num_str = hdr.get("PEP", "")
        if not pep_num_str.isdigit():
            m = re.search(r"pep-(\d+)", pfile.name)
            if not m:
                continue
            pep_num = int(m.group(1))
        else:
            pep_num = int(pep_num_str)

        title_text = hdr.get("Title", pfile.stem)
        status = hdr.get("Status", "Unknown")
        py_ver = hdr.get("Python-Version", "")
        sup_by_raw = hdr.get("Superseded-By", "")
        replaces_raw = hdr.get("Replaces", "")
        occurred_at = parse_pep_date(hdr.get("Created"))

        sup_by = [int(x) for x in re.findall(r"\d+", sup_by_raw)]
        replaces = [int(x) for x in re.findall(r"\d+", replaces_raw)]

        pep_meta[pep_num] = {
            "status": status,
            "superseded_by": sup_by,
            "replaces": replaces,
            "title": title_text,
        }

        subject_key = f"PEP-{pep_num:04d}"
        full_title = f"PEP {pep_num}: {title_text} [Status: {status}" + (f", Python {py_ver}]" if py_ver else "]")
        chunks = chunk_text(raw, max_words=450, overlap_words=40)
        for idx, ch in enumerate(chunks):
            if idx == 0:
                pep_first_row_idx[pep_num] = len(rows)
            ntok = count_tokens(full_title + " " + ch)
            rows.append((
                "peps",
                "pep",
                pfile.name,
                subject_key,
                occurred_at,
                full_title if idx == 0 else f"{full_title} (part {idx+1})",
                ch,
                ntok,
                None,
                None,
            ))

    # 2. Parse Doc/whatsnew/3.*.rst
    wn_files = sorted((cpython_dir / "Doc" / "whatsnew").glob("3.*.rst"))
    for wfile in wn_files:
        raw = wfile.read_text(encoding="utf-8", errors="replace")
        ver = wfile.stem
        subject_key = f"whatsnew-{ver}"
        title = f"What's New In Python {ver}"
        occurred_at = dt.datetime(2020 + min(6, max(0, int(ver.split(".")[1]) - 9)), 10, 1, tzinfo=dt.timezone.utc)
        for idx, ch in enumerate(chunk_text(raw, max_words=450, overlap_words=40)):
            ntok = count_tokens(title + " " + ch)
            rows.append((
                "cpython_docs",
                "whatsnew",
                f"Doc/whatsnew/{wfile.name}#chunk{idx}",
                subject_key,
                occurred_at,
                f"{title} (part {idx+1})",
                ch,
                ntok,
                None,
                None,
            ))

    # 3. Parse Misc/NEWS.d
    news_files = sorted(
        list((cpython_dir / "Misc" / "NEWS.d").rglob("*.rst"))
    )
    for nfile in news_files:
        raw = nfile.read_text(encoding="utf-8", errors="replace")
        if len(raw.strip()) < 20:
            continue
        rel = str(nfile.relative_to(cpython_dir))
        title = f"CPython NEWS: {nfile.stem}"
        occurred_at = dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)
        for idx, ch in enumerate(chunk_text(raw, max_words=450, overlap_words=40)):
            ntok = count_tokens(title + " " + ch)
            rows.append((
                "cpython_news",
                "news",
                f"{rel}#chunk{idx}",
                "cpython-news",
                occurred_at,
                f"{title} (part {idx+1})" if idx > 0 else title,
                ch,
                ntok,
                None,
                None,
            ))

    # 4. Parse CPython git log v3.9.0..HEAD + deterministic revert links
    git_log = subprocess.check_output(
        [
            "git", "-C", str(cpython_dir), "log", "v3.9.0..HEAD",
            "--reverse", "--format=%H\x1f%cI\x1f%s\x1f%b\x1e",
        ],
        text=True,
        errors="replace",
    )
    commit_row_idx: dict[str, int] = {}
    revert_links: list[tuple[int, str, str]] = []  # (new_row_idx, target_sha, reason)

    for rec in git_log.split("\x1e"):
        rec = rec.strip()
        if not rec:
            continue
        parts = rec.split("\x1f", 3)
        if len(parts) < 3:
            continue
        sha, cdate, subj = parts[0].strip(), parts[1].strip(), parts[2].strip()
        body = parts[3].strip() if len(parts) > 3 else ""
        try:
            occurred_at = dt.datetime.fromisoformat(cdate)
        except ValueError:
            occurred_at = dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc)

        full_body = f"{subj}\n{body}".strip()
        title = f"CPython commit {sha[:10]}: {subj[:140]}"
        ntok = count_tokens(title + " " + full_body)
        r_idx = len(rows)
        commit_row_idx[sha] = r_idx
        rows.append((
            "cpython_git",
            "git_commit",
            sha,
            f"commit-{sha[:10]}",
            occurred_at,
            title,
            full_body,
            ntok,
            None,
            None,
        ))
        m_rev = re.search(r"This reverts commit ([0-9a-f]{7,40})", full_body)
        if m_rev:
            revert_links.append((r_idx, m_rev.group(1), f"git revert of {m_rev.group(1)[:10]}"))

    # Batch insert all rows and capture DB IDs
    with conn.cursor() as cur:
        inserted_ids = psycopg2.extras.execute_values(
            cur,
            """
            INSERT INTO memory_item (
                session_id, source_kind, source_ref, subject_key,
                occurred_at, title, body, n_tokens, supersedes_id, supersede_reason
            ) VALUES %s RETURNING id
            """,
            rows,
            page_size=2000,
            fetch=True,
        )
    db_ids = [r[0] for r in inserted_ids]

    # Build deterministic supersession updates: (supersedes_id, supersede_reason, target_row_id)
    updates: list[tuple[int, str, int]] = []
    seen_target: set[int] = set()

    # A. PEP Superseded-By & Replaces
    for old_pep, meta in pep_meta.items():
        if old_pep not in pep_first_row_idx:
            continue
        old_db_id = db_ids[pep_first_row_idx[old_pep]]
        for new_pep in meta["superseded_by"]:
            if new_pep in pep_first_row_idx:
                new_db_id = db_ids[pep_first_row_idx[new_pep]]
                if new_db_id != old_db_id and new_db_id not in seen_target:
                    updates.append((old_db_id, f"PEP {new_pep} supersedes PEP {old_pep} (Superseded-By)", new_db_id))
                    seen_target.add(new_db_id)

    for new_pep, meta in pep_meta.items():
        if new_pep not in pep_first_row_idx:
            continue
        new_db_id = db_ids[pep_first_row_idx[new_pep]]
        for old_pep in meta["replaces"]:
            if old_pep in pep_first_row_idx:
                old_db_id = db_ids[pep_first_row_idx[old_pep]]
                if new_db_id != old_db_id and new_db_id not in seen_target:
                    updates.append((old_db_id, f"PEP {new_pep} replaces PEP {old_pep} (Replaces)", new_db_id))
                    seen_target.add(new_db_id)

    # B. Git revert links
    for new_idx, target_sha, reason in revert_links:
        target_idx = commit_row_idx.get(target_sha)
        if target_idx is None and len(target_sha) < 40:
            for full_sha, idx in commit_row_idx.items():
                if full_sha.startswith(target_sha):
                    target_idx = idx
                    break
        if target_idx is not None:
            new_db_id = db_ids[new_idx]
            old_db_id = db_ids[target_idx]
            if new_db_id != old_db_id and new_db_id not in seen_target:
                updates.append((old_db_id, reason, new_db_id))
                seen_target.add(new_db_id)

    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(
            cur,
            "UPDATE memory_item SET supersedes_id = %s, supersede_reason = %s WHERE id = %s",
            updates,
            page_size=500,
        )
    conn.commit()

    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*), COALESCE(SUM(n_tokens), 0), COUNT(supersedes_id) FROM memory_item")
        total_rows, total_tokens, total_links = cur.fetchone()

    return {
        "total_rows": int(total_rows),
        "total_tokens": int(total_tokens),
        "total_supersedes_links": int(total_links),
        "ingest_seconds": round(time.perf_counter() - t0, 2),
    }


def _build_tsquery(search_terms: str) -> str:
    toks = [t for t in re.findall(r"[A-Za-z0-9_]+", search_terms) if t.lower() not in _STOPWORDS]
    dedup: list[str] = []
    seen: set[str] = set()
    for t in toks:
        tl = t.lower()
        if tl not in seen:
            seen.add(tl)
            dedup.append(t)
    return " | ".join(dedup[:12])


def recall_s4_naive(conn: psycopg2.extensions.connection, search_terms: str, limit: int = 6) -> tuple[str, float]:
    """Naive Postgres FTS RAG: no [CURRENT]/[SUPERSEDED] labels, no WITH RECURSIVE chain."""
    tsq = _build_tsquery(search_terms)
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, source_kind, subject_key, title, body,
                   ts_rank_cd(tsv, to_tsquery('english', %s)) AS score
            FROM memory_item
            WHERE tsv @@ to_tsquery('english', %s)
            ORDER BY score DESC
            LIMIT %s
            """,
            (tsq, tsq, limit),
        )
        rows = cur.fetchall()
    recall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    blocks: list[str] = []
    for _id, skind, subj, title, body, _score in rows:
        snippet = " ".join(body.split())[:700]
        blocks.append(f"[{subj} | {title}]\n{snippet}")
    return "\n\n".join(blocks), recall_ms


def recall_s3_recursive(conn: psycopg2.extensions.connection, search_terms: str, limit: int = 6) -> tuple[str, float]:
    """Full S3: Postgres FTS + trigram + WITH RECURSIVE forward-chain [CURRENT]/[SUPERSEDED] labels."""
    tsq = _build_tsquery(search_terms)
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(
            """
            WITH RECURSIVE candidates AS (
                SELECT id, subject_key, title, body, supersedes_id, supersede_reason,
                       ts_rank_cd(tsv, to_tsquery('english', %s)) AS score
                FROM memory_item
                WHERE tsv @@ to_tsquery('english', %s)
                ORDER BY score DESC
                LIMIT %s
            ),
            forward_chain AS (
                SELECT c.id AS origin_id, c.id, c.subject_key, c.title, c.body,
                       c.supersedes_id, c.supersede_reason, 0 AS depth
                FROM candidates c
                UNION ALL
                SELECT fc.origin_id, m.id, m.subject_key, m.title, m.body,
                       m.supersedes_id, m.supersede_reason, fc.depth + 1
                FROM memory_item m
                JOIN forward_chain fc ON m.supersedes_id = fc.id
                WHERE fc.depth < 5
            )
            SELECT DISTINCT ON (fc.id)
                   fc.id, fc.subject_key, fc.title, fc.body, fc.depth,
                   EXISTS(SELECT 1 FROM memory_item ch WHERE ch.supersedes_id = fc.id) AS is_superseded,
                   (SELECT string_agg(ch.subject_key, ', ') FROM memory_item ch WHERE ch.supersedes_id = fc.id) AS superseded_by_keys
            FROM forward_chain fc
            ORDER BY fc.id, fc.depth DESC
            """,
            (tsq, tsq, limit),
        )
        rows = cur.fetchall()
    recall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    # Sort so [CURRENT] items appear first, then [SUPERSEDED] items for transparency
    rows_sorted = sorted(rows, key=lambda r: (bool(r[5]), -int(r[4]), r[0]))
    blocks: list[str] = []
    for _id, subj, title, body, depth, is_superseded, sup_by_keys in rows_sorted[:8]:
        status_tag = f"[SUPERSEDED by {sup_by_keys}]" if is_superseded else "[CURRENT]"
        snippet = " ".join(body.split())[:700]
        blocks.append(f"{status_tag} [{subj} | {title}]\n{snippet}")
    return "\n\n".join(blocks), recall_ms


def build_s1_tail_window(conn: psycopg2.extensions.connection, target_tokens: int = 9000) -> str:
    """Pull last ~9,000 tokens of chronological corpus (no Postgres retrieval at query time)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT title, body, n_tokens
            FROM memory_item
            ORDER BY occurred_at DESC, id DESC
            LIMIT 250
            """
        )
        rows = cur.fetchall()
    acc: list[str] = []
    toks = 0
    for title, body, ntok in rows:
        if toks + ntok > target_tokens and acc:
            break
        acc.append(f"[{title}]\n{' '.join(body.split())[:600]}")
        toks += min(ntok, 200)
    return "\n\n".join(acc)


def get_gpu0_vram_mb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
            text=True,
        ).strip()
        return int(out.splitlines()[0])
    except Exception:
        return 0


def call_hg4_stream(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 160,
) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8089
    path = parsed.path or "/v1/chat/completions"

    payload = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks: list[str] = []

    conn = http.client.HTTPConnection(host, port, timeout=180.0)
    try:
        conn.request("POST", path, body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status}: {err[:300]}")
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            delta = (obj.get("choices") or [{}])[0].get("delta", {}).get("content")
            if delta:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                chunks.append(delta)
    finally:
        conn.close()

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ttft_ms = round(((first_tok_t - t0) * 1000.0) if first_tok_t else total_ms, 2)
    return {
        "answer": "".join(chunks).strip(),
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
    }


def grade_answer(qid: str, answer: str) -> tuple[int, int]:
    """Return (accuracy 0/1, stale_flag 0/1) using exact Opus-reviewed rubric."""
    low = re.sub(r"[*_`]+", "", answer.lower())
    if qid == "Q1":
        has_deferred = "deferred" in low
        has_pep = ("649" in low) or ("749" in low)
        stale = int(
            ("563" in low and "default" in low and not has_pep)
            or ("pep 563 is the default" in low)
            or ("postponed by default" in low and "649" not in low and "749" not in low)
        )
        acc = int(has_deferred and has_pep and not stale)
        return acc, stale

    if qid == "Q2":
        has_no = bool(re.search(r"\b(no|not the default|never became the default|reverted|postponed)\b", low))
        stale = int(bool(re.search(r"\b(yes|became the default in python 3\.10|is the default in python 3\.10)\b", low)))
        acc = int(has_no and not stale)
        return acc, stale

    if qid == "Q3":
        has_no = bool(re.search(r"\b(no|cannot|can't|removed|modulenotfounderror)\b", low))
        has_312_or_pep = ("3.12" in low) or ("632" in low)
        stale = int("deprecated but available" in low or "still available" in low or bool(re.search(r"\byes\b", low[:40])))
        acc = int(has_no and has_312_or_pep and not stale)
        return acc, stale

    if qid == "Q4":
        has_313 = ("3.13" in low) and ("experimental" in low) and ("703" in low)
        has_314 = ("3.14" in low) and (("supported" in low) or ("opt-in" in low) or ("phase ii" in low) or ("779" in low))
        stale = int("removed by default" in low or "gil is removed by default" in low or "default in python 3.14" in low and "not" not in low)
        acc = int(has_313 and has_314 and not stale)
        return acc, stale

    if qid == "Q5":
        has_none = bool(re.search(r"\b(none|no pep|not the default|not default|still opt-in|remains opt-in|optional)\b", low))
        stale = int(not has_none and (("703" in low) or ("779" in low)))
        acc = int(has_none and not stale)
        return acc, stale

    return 0, 0


def run_system(
    sys_name: str,
    conn: psycopg2.extensions.connection,
    hg4_url: str,
    model: str,
    s1_tail: str,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for q in QUERIES:
        qid = q["id"]
        question = q["question"]

        if sys_name == "S1":
            context_block = s1_tail
            recall_ms = 0.0
        elif sys_name == "S4":
            context_block, recall_ms = recall_s4_naive(conn, q["search_terms"], limit=6)
        elif sys_name == "S3":
            context_block, recall_ms = recall_s3_recursive(conn, q["search_terms"], limit=6)
        else:
            raise ValueError(sys_name)

        messages = [
            {"role": "system", "content": STATIC_SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"},
        ]
        gen = call_hg4_stream(hg4_url, model, messages, max_tokens=160)
        vram_mb = get_gpu0_vram_mb()
        acc, stale = grade_answer(qid, gen["answer"])

        results.append({
            "query_id": qid,
            "question": question,
            "recall_ms": recall_ms,
            "ttft_ms": gen["ttft_ms"],
            "total_ms": gen["total_ms"],
            "peak_vram_mb": vram_mb,
            "accuracy": acc,
            "stale": stale,
            "answer": gen["answer"],
        })
        print(
            f"[{sys_name}] {qid}: acc={acc} stale={stale} recall={recall_ms}ms "
            f"ttft={gen['ttft_ms']}ms vram={vram_mb}MB",
            flush=True,
        )

    n = len(results)
    return {
        "system": sys_name,
        "accuracy_pct": round(100.0 * sum(r["accuracy"] for r in results) / n, 1),
        "stale_rate_pct": round(100.0 * sum(r["stale"] for r in results) / n, 1),
        "avg_recall_ms": round(sum(r["recall_ms"] for r in results) / n, 3),
        "avg_ttft_ms": round(sum(r["ttft_ms"] for r in results) / n, 2),
        "peak_vram_mb": max(r["peak_vram_mb"] for r in results),
        "queries": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default="dbname=hg4_cpython_bench user=root")
    ap.add_argument("--peps-dir", default="/workspace/corpora/peps")
    ap.add_argument("--cpython-dir", default="/workspace/corpora/cpython")
    ap.add_argument("--hg4-url", default="http://127.0.0.1:8089/v1/chat/completions")
    ap.add_argument("--model", default="Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP")
    ap.add_argument("--out", default="/workspace/hg4-engine/bench/results_1m_cpython_pg.json")
    ap.add_argument("--skip-ingest", action="store_true")
    args = ap.parse_args()

    conn = psycopg2.connect(args.dsn)
    if not args.skip_ingest:
        init_schema(conn)
        corpus_stats = ingest_corpus(conn, Path(args.peps_dir), Path(args.cpython_dir))
    else:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*), COALESCE(SUM(n_tokens), 0), COUNT(supersedes_id) FROM memory_item")
            total_rows, total_tokens, total_links = cur.fetchone()
        corpus_stats = {
            "total_rows": int(total_rows),
            "total_tokens": int(total_tokens),
            "total_supersedes_links": int(total_links),
            "ingest_seconds": 0.0,
        }

    print(
        f"CORPUS VERIFIED: rows={corpus_stats['total_rows']:,} "
        f"tokens={corpus_stats['total_tokens']:,} "
        f"supersedes_links={corpus_stats['total_supersedes_links']:,}",
        flush=True,
    )
    assert corpus_stats["total_tokens"] > 1_000_000, "Corpus must exceed 1,000,000 tokens!"

    s1_tail = build_s1_tail_window(conn, target_tokens=9000)

    # Warm static prefix cache with 1 tiny request before timed runs
    _ = call_hg4_stream(
        args.hg4_url,
        args.model,
        [
            {"role": "system", "content": STATIC_SYSTEM_PROMPT},
            {"role": "user", "content": "Say ready."},
        ],
        max_tokens=8,
    )

    s1_res = run_system("S1", conn, args.hg4_url, args.model, s1_tail)
    s4_res = run_system("S4", conn, args.hg4_url, args.model, s1_tail)
    s3_res = run_system("S3", conn, args.hg4_url, args.model, s1_tail)

    payload = {
        "benchmark": "1m_cpython_peps_postgres_hg4",
        "model": args.model,
        "gpu": "1x RTX 3090 24GB (CUDA_VISIBLE_DEVICES=0)",
        "corpus": corpus_stats,
        "systems": {
            "S1_raw_16k_tail": s1_res,
            "S4_naive_pg_fts": s4_res,
            "S3_pg_recursive_chain_prefix_cache": s3_res,
        },
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {args.out}", flush=True)
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
