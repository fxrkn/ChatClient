"""The notes: what a character remembers, one self-contained sentence each.

A note made by the extractor model carries its evidence: the message it comes from and the
exact words there. That link does most of the work here:

- a note whose message was undone (or replaced by another version) is hidden, and comes
  back if that branch does;
- a passage that already gave a note doesn't give another when the message is read
  again, and one whose note was deleted never does.

Messages and chats are linked by their UUIDs, so notes survive the database being
rebuilt from the files.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from chatclient.memory.repo import shares_a_word_start, trigram_query
from chatclient.storage import Message, Store
from chatclient.text import search_text, text_key
from chatclient.timeutil import to_iso, utcnow

SEALED = "sealed"  # read marker of a message said in private: never shown to a memory model


@dataclass(frozen=True)
class Scope:
    """Whose notes: a character's (across all chats with it), or one chat's."""

    session_uuid: str
    character_id: int | None = None
    shared: bool = True  # False: each chat with the character remembers on its own

    @property
    def across_chats(self) -> bool:
        return self.character_id is not None and self.shared

    def where(self) -> tuple[str, tuple[Any, ...]]:
        if self.across_chats:
            return "character_id = ?", (self.character_id,)
        return "session_uuid = ?", (self.session_uuid,)


@dataclass
class Note:
    id: int
    character_id: int | None
    session_uuid: str | None
    source_uuid: str | None  # the message it comes from; None: written by hand
    said_by: str | None  # "user" | "char"
    text: str
    quote: str
    start: int | None  # where the quote is in that message
    end: int | None
    day: str | None
    pinned: bool
    locked: bool  # written or corrected by hand: the extractor model can't replace it
    deleted: bool  # only a marker is left, without the text
    replaced_by: int | None
    created_at: str
    key: str  # fingerprint of the text; stays when the note is deleted
    hidden: bool = False  # its message isn't on the active branch
    outdated: bool = False  # a newer note took its place

    @property
    def current(self) -> bool:
        return not (self.deleted or self.hidden or self.outdated)


def _note(r: sqlite3.Row) -> Note:
    return Note(
        r["id"], r["character_id"], r["session_uuid"], r["source_uuid"], r["said_by"],
        r["text"], r["quote"], r["start"], r["end"], r["day"], bool(r["pinned"]),
        bool(r["locked"]), bool(r["deleted"]), r["replaced_by"], r["created_at"], r["key"],
    )  # fmt: skip


def content_key(m: Message) -> str:
    return hashlib.sha256(m.content.encode("utf-8")).hexdigest()[:16]


class NoteStore:
    def __init__(self, store: Store):
        self.store = store
        self.conn = store.conn

    # ── reading ─────────────────────────────────────────────────────────────

    def all(self, scope: Scope) -> list[Note]:
        """Every note of the scope, oldest first, with ``hidden`` and ``outdated`` worked
        out against the branches that are active now."""
        where, args = scope.where()
        rows = self.conn.execute(f"SELECT * FROM notes WHERE {where} ORDER BY id", args).fetchall()
        notes = {r["id"]: _note(r) for r in rows}
        off_branch = {
            r[0]
            for r in self.conn.execute(
                f"""WITH RECURSIVE active(id, parent_id) AS (
                      SELECT m.id, m.parent_id FROM sessions s
                        JOIN messages m ON m.id = s.head_message_id
                        WHERE s.uuid IN (SELECT session_uuid FROM notes WHERE {where})
                      UNION
                      SELECT m.id, m.parent_id FROM messages m JOIN active a ON m.id = a.parent_id
                    )
                    SELECT n.id FROM notes n JOIN messages m ON m.uuid = n.source_uuid
                    WHERE n.{where} AND m.id NOT IN (SELECT id FROM active)""",
                (*args, *args),
            )
        }
        for n in notes.values():
            n.hidden = n.id in off_branch
        for n in notes.values():
            newer = notes.get(n.replaced_by) if n.replaced_by else None
            n.outdated = newer is not None and not newer.hidden
        return list(notes.values())

    def current(self, scope: Scope) -> list[Note]:
        return [n for n in self.all(scope) if n.current]

    def listed(self, scope: Scope, query: str = "") -> list[Note]:
        """For /memory: pinned first, then newest; outdated ones included."""
        notes = [n for n in self.all(scope) if not n.deleted and not n.hidden]
        if query.strip():
            rank = {i: r for r, i in enumerate(self.search(scope, query))}
            return sorted((n for n in notes if n.id in rank), key=lambda n: rank[n.id])
        return sorted(notes, key=lambda n: (not n.pinned, -n.id))

    def get(self, scope: Scope, note_id: int) -> Note | None:
        """A note of this scope that the user can see (never another character's)."""
        return next(
            (n for n in self.all(scope) if n.id == note_id and not n.deleted and not n.hidden),
            None,
        )

    def search(self, scope: Scope, text: str, limit: int = 40) -> list[int]:
        """Notes sharing the beginnings of words with ``text``, best first."""
        query = trigram_query(text)
        if not query:
            return []
        where, args = scope.where()
        try:
            rows = self.conn.execute(
                f"""SELECT n.id, n.text FROM notes_fts f JOIN notes n ON n.id = f.rowid
                    WHERE notes_fts MATCH ? AND n.{where}
                    ORDER BY bm25(notes_fts) LIMIT ?""",
                (query, *args, limit * 3),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [r[0] for r in rows if shares_a_word_start(text, r[1])][:limit]

    # ── writing ─────────────────────────────────────────────────────────────

    def add(
        self,
        scope: Scope,
        text: str,
        *,
        source: Message | None = None,
        quote: str = "",
        span: tuple[int, int] | None = None,
        day: str | None = None,
        pinned: bool = False,
        locked: bool = False,
        replaces: int | None = None,
    ) -> Note:
        said_by = None if source is None else ("user" if source.role == "user" else "char")
        start, end = span or (None, None)
        text = " ".join(text.split())
        with self.store.tx():
            cur = self.conn.execute(
                'INSERT INTO notes(character_id, session_uuid, source_uuid, said_by, text, "key", '
                'quote, start, "end", day, pinned, locked, created_at) '
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    scope.character_id, scope.session_uuid, source.uuid if source else None,
                    said_by, text, text_key(text), quote, start, end, day, int(pinned),
                    int(locked), to_iso(utcnow()),
                ),
            )  # fmt: skip
            nid = int(cur.lastrowid or 0)
            self.conn.execute(
                "INSERT INTO notes_fts(rowid, norm_text) VALUES (?, ?)", (nid, search_text(text))
            )
            if replaces is not None:
                self.conn.execute("UPDATE notes SET replaced_by = ? WHERE id = ?", (nid, replaces))
        return _note(self.conn.execute("SELECT * FROM notes WHERE id = ?", (nid,)).fetchone())

    def edit(self, note_id: int, text: str) -> None:
        """The user's own wording: from now on the extractor model can't replace it."""
        text = " ".join(text.split())
        with self.store.tx():
            self.conn.execute(
                'UPDATE notes SET text = ?, "key" = ?, locked = 1 WHERE id = ?',
                (text, text_key(text), note_id),
            )
            self._unindex(note_id)
            self.conn.execute(
                "INSERT INTO notes_fts(rowid, norm_text) VALUES (?, ?)",
                (note_id, search_text(text)),
            )

    def pin(self, note_id: int, pinned: bool) -> None:
        self.conn.execute("UPDATE notes SET pinned = ? WHERE id = ?", (int(pinned), note_id))

    def restore(self, note_id: int) -> None:
        """An outdated note counts again (the change was a misunderstanding)."""
        self.conn.execute(
            "UPDATE notes SET replaced_by = NULL, locked = 1 WHERE id = ?", (note_id,)
        )

    def delete(self, note_id: int) -> None:
        """Forget it for good. The text goes; what stays is where it came from and a
        fingerprint, so the same thing isn't noted again. A note it had replaced stays
        outdated: forgetting the new address must not bring the old one back."""
        with self.store.tx():
            self._unindex(note_id)
            self.conn.execute(
                "UPDATE notes SET deleted = 1, text = '', quote = '', pinned = 0 WHERE id = ?",
                (note_id,),
            )

    def _unindex(self, note_id: int) -> None:
        self.conn.execute("DELETE FROM notes_fts WHERE rowid = ?", (note_id,))
        self.conn.execute("DELETE FROM note_vectors WHERE note_id = ?", (note_id,))

    def repeats(
        self, known: Iterable[Note], text: str, source: Message, span: tuple[int, int]
    ) -> bool:
        """Whether ``known`` already covers a new note: the same sentence is kept (or was
        deleted by the user), or that passage of the message was noted before."""
        key = text_key(text)
        for n in known:
            here = n.source_uuid == source.uuid and n.start is not None and n.end is not None
            if here and n.start < span[1] and span[0] < n.end:
                return True
            if (n.deleted or n.current) and n.key == key:
                return True
        return False

    # ── vectors ─────────────────────────────────────────────────────────────

    def without_vector(self, model: str, limit: int) -> list[tuple[int, str]]:
        rows = self.conn.execute(
            "SELECT n.id, n.text FROM notes n LEFT JOIN note_vectors v "
            "ON v.note_id = n.id AND v.model = ? "
            "WHERE v.note_id IS NULL AND n.deleted = 0 ORDER BY n.id DESC LIMIT ?",
            (model, limit),
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def save_vector(self, note_id: int, model: str, blob: bytes) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO note_vectors(note_id, model, vector) VALUES (?, ?, ?)",
            (note_id, model, blob),
        )

    def vectors(self, model: str) -> list[tuple[int, bytes]]:
        rows = self.conn.execute(
            "SELECT note_id, vector FROM note_vectors WHERE model = ?", (model,)
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    # ── which messages the extractor has read ──────────────────────────────────

    def _reads(self, session_uuid: str) -> dict[str, str]:
        rows = self.conn.execute(
            "SELECT message_uuid, content_key FROM note_reads WHERE session_uuid = ?",
            (session_uuid,),
        ).fetchall()
        return {r[0]: r[1] for r in rows}

    def begin(self, session_uuid: str, branch: Sequence[Message]) -> None:
        """Memory starts with the exchange in which the extractor first works in a chat: what
        was said before counts as read, so an old chat is never sent off in bulk."""
        if self._reads(session_uuid):
            return
        last_user = max((i for i, m in enumerate(branch) if m.role == "user"), default=len(branch))
        earlier = list(branch[:last_user])
        if earlier:
            self.mark_read(session_uuid, earlier)
        else:  # nothing before it: still note that reading has begun
            self._mark(session_uuid, [("", "")])

    def unread(self, session_uuid: str, branch: Sequence[Message]) -> list[Message]:
        """Messages not read yet, or changed since (a continued reply)."""
        reads = self._reads(session_uuid)
        if not reads:
            return []
        return [m for m in branch if reads.get(m.uuid) not in (content_key(m), SEALED)]

    def sealed(self, session_uuid: str) -> set[str]:
        return {u for u, key in self._reads(session_uuid).items() if key == SEALED}

    def mark_read(self, session_uuid: str, messages: Iterable[Message]) -> None:
        self._mark(session_uuid, [(m.uuid, content_key(m)) for m in messages])

    def seal(self, session_uuid: str, messages: Iterable[Message]) -> None:
        self._mark(session_uuid, [(m.uuid, SEALED) for m in messages] or [("", "")])

    def _mark(self, session_uuid: str, rows: Iterable[tuple[str, str]]) -> None:
        with self.store.tx():
            self.conn.executemany(
                "INSERT OR REPLACE INTO note_reads(session_uuid, message_uuid, content_key) "
                "VALUES (?, ?, ?)",
                [(session_uuid, u, key) for u, key in rows],
            )
