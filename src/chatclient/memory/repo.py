"""Database access for summaries and background jobs, and the fuzzy text search the
notes use (tables from storage migration 3)."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from chatclient.storage import Store
from chatclient.text import search_text
from chatclient.timeutil import to_iso, utcnow

# Lower runs first: free local work, then the notes, then the rarer summaries.
JOB_PRIORITY = {"index": 0, "notes": 1, "segment": 2, "synopsis": 3}


@dataclass
class Summary:
    id: int
    session_id: int
    kind: str  # segment | synopsis
    start_message_id: int | None
    end_message_id: int | None
    content: str
    updated_at: str


@dataclass
class Job:
    id: int
    session_id: int | None
    kind: str
    payload: dict[str, Any]
    attempts: int


def _summary(r: sqlite3.Row) -> Summary:
    return Summary(
        r["id"], r["session_id"], r["kind"], r["start_message_id"], r["end_message_id"],
        r["content"], r["updated_at"],
    )  # fmt: skip


_WORD = re.compile(r"\w+", re.UNICODE)


def _grams(word: str) -> list[str]:
    return [word[i : i + 3] for i in range(len(word) - 2)]


def shares_a_word_start(query: str, doc: str) -> bool:
    """True if the beginning of some query word appears in ``doc``.

    Word endings vary (suffixes, plurals, tenses) while beginnings carry the meaning,
    so a hit must share at least 2 of the first 4 letter-triples of a query word:
    "lighthouses" ~ "lighthouse", "painted" ~ "painting", but "running" ≁ "singing"
    (they only share their ending). Generic: no word lists, no language rules."""
    doc_grams = {g for w in _WORD.findall(search_text(doc)) for g in _grams(w)}
    for word in _WORD.findall(search_text(query)):
        head = _grams(word)[:4]
        if len(head) >= 2 and sum(g in doc_grams for g in head) >= max(2, len(head) // 2):
            return True
    return False


def trigram_query(text: str, limit: int = 64) -> str | None:
    """A fuzzy full-text query: every 3-letter piece of every word, OR-ed together.

    Ranking (bm25) does the rest: a stored "lighthouse" shares lig/igh/ght/… with the
    query word "lighthouses", so it ranks high, while pieces common to many texts count
    for little. Works the same for any language; nothing to maintain."""
    grams: list[str] = []
    for word in _WORD.findall(search_text(text)):
        for i in range(len(word) - 2):
            g = word[i : i + 3]
            if g not in grams:
                grams.append(g)
    if not grams:
        return None
    return " OR ".join('"' + g.replace('"', '""') + '"' for g in grams[:limit])


class MemoryRepo:
    def __init__(self, store: Store):
        self.store = store
        self.conn = store.conn

    # ── summaries ───────────────────────────────────────────────────────────

    def add_summary(
        self,
        session_id: int,
        kind: str,
        content: str,
        *,
        start_message_id: int | None = None,
        end_message_id: int | None = None,
    ) -> Summary:
        now = to_iso(utcnow())
        cur = self.conn.execute(
            """INSERT INTO summaries(session_id, kind, start_message_id, end_message_id,
               content, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (session_id, kind, start_message_id, end_message_id, content.strip(), now, now),
        )
        row = self.conn.execute("SELECT * FROM summaries WHERE id = ?", (cur.lastrowid,)).fetchone()
        return _summary(row)

    def summaries(self, session_id: int, kind: str) -> list[Summary]:
        rows = self.conn.execute(
            "SELECT * FROM summaries WHERE session_id = ? AND kind = ? "
            "ORDER BY COALESCE(end_message_id, 0), id",
            (session_id, kind),
        ).fetchall()
        return [_summary(r) for r in rows]

    # ── job queue ───────────────────────────────────────────────────────────

    def enqueue(
        self, session_id: int | None, kind: str, payload: dict[str, Any] | None = None
    ) -> bool:
        """Add a job unless the same one is already waiting. Returns True if added."""
        body = json.dumps(payload or {}, sort_keys=True, ensure_ascii=False)
        exists = self.conn.execute(
            "SELECT 1 FROM jobs WHERE session_id IS ? AND kind = ? AND payload_json = ? "
            "AND status IN ('pending', 'running')",
            (session_id, kind, body),
        ).fetchone()
        if exists:
            return False
        now = to_iso(utcnow())
        self.conn.execute(
            "INSERT INTO jobs(session_id, kind, payload_json, priority, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, kind, body, JOB_PRIORITY.get(kind, 5), now, now),
        )
        return True

    def next_job(self) -> Job | None:
        """Cheapest work first (indexing), then notes, then summaries."""
        now = to_iso(utcnow())
        row = self.conn.execute(
            "SELECT * FROM jobs WHERE status = 'pending' AND (run_after IS NULL OR run_after <= ?) "
            "ORDER BY priority, id LIMIT 1",
            (now,),
        ).fetchone()
        if row is None:
            return None
        self.conn.execute(
            "UPDATE jobs SET status = 'running', updated_at = ? WHERE id = ?", (now, row["id"])
        )
        return Job(
            row["id"],
            row["session_id"],
            row["kind"],
            json.loads(row["payload_json"]),
            row["attempts"],
        )

    def finish_job(self, job_id: int) -> None:
        self.conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))

    def release_job(self, job_id: int) -> None:
        """Interrupted (e.g. the user started typing): back to the queue, no penalty."""
        self.conn.execute("UPDATE jobs SET status = 'pending' WHERE id = ?", (job_id,))

    def fail_job(self, job_id: int, error: str, retry_after: str | None, give_up: bool) -> None:
        self.conn.execute(
            "UPDATE jobs SET status = ?, attempts = attempts + 1, error = ?, run_after = ?, "
            "updated_at = ? WHERE id = ?",
            (
                "failed" if give_up else "pending",
                error[:500],
                retry_after,
                to_iso(utcnow()),
                job_id,
            ),
        )

    def reset_stale_jobs(self) -> None:
        """Jobs left 'running' by a previous run that was closed mid-job."""
        self.conn.execute("UPDATE jobs SET status = 'pending' WHERE status = 'running'")

    def job_stats(self) -> dict[str, int]:
        rows = self.conn.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall()
        return {r[0]: r[1] for r in rows}

    def last_job_error(self, since: str | None = None) -> str | None:
        """The latest job error, only if it happened after ``since`` (the last success):
        an old, already-fixed problem is not worth showing."""
        row = self.conn.execute(
            "SELECT error FROM jobs WHERE error IS NOT NULL AND updated_at > ? "
            "ORDER BY updated_at DESC LIMIT 1",
            (since or "",),
        ).fetchone()
        return row[0] if row else None
