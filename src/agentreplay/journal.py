"""Append-only, versioned event journal backed by SQLite."""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import threading
from pathlib import Path

from agentreplay.events import Chunk, ErrorInfo, Event

JOURNAL_VERSION = 1
# Stamped in the SQLite header (PRAGMA application_id), so any file can be identified without
# reading a table whose shape a future version might change.
_APPLICATION_ID = 0x41525031  # "ARP1"


class UnsupportedJournalVersion(Exception):
    pass


class NotAJournal(Exception):
    pass


class Journal:
    def __init__(self, db: sqlite3.Connection, version: int) -> None:
        self._db = db
        self.version = version
        self._lock = threading.Lock()  # sync clients in worker threads append to the same journal

    @classmethod
    def create(cls, path: Path) -> Journal:
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing journal {path}")
        db = _connect(path)
        db.execute("CREATE TABLE events (seq INTEGER PRIMARY KEY, data TEXT NOT NULL)")
        db.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
        db.execute(f"PRAGMA user_version = {JOURNAL_VERSION}")
        return cls(db, JOURNAL_VERSION)

    @classmethod
    def open(cls, path: Path) -> Journal:
        path = Path(path)
        if not path.exists():  # sqlite3.connect would silently create an empty file
            raise FileNotFoundError(f"no journal at {path}")
        db = _connect(path)
        try:
            (app_id,) = db.execute("PRAGMA application_id").fetchone()
            (version,) = db.execute("PRAGMA user_version").fetchone()
        except sqlite3.DatabaseError:
            app_id = None
        if app_id != _APPLICATION_ID:
            db.close()
            raise NotAJournal(f"{path} is not an agentreplay journal")
        if version != JOURNAL_VERSION:
            db.close()
            raise UnsupportedJournalVersion(
                f"{path} has journal_version {version}; this agentreplay reads version {JOURNAL_VERSION}"
            )
        return cls(db, version)

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Journal:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def append(self, event: Event) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO events (seq, data) VALUES (?, ?)",
                (event.seq, json.dumps(dataclasses.asdict(event))),
            )

    def events(self) -> list[Event]:
        with self._lock:
            rows = self._db.execute("SELECT data FROM events ORDER BY seq").fetchall()
        return [_decode(json.loads(data)) for (data,) in rows]


def _connect(path: Path) -> sqlite3.Connection:
    # autocommit: every append is durable on its own, so a crashed run stays replayable up to the crash
    return sqlite3.connect(path, isolation_level=None, check_same_thread=False)


def _decode(d: dict) -> Event:
    if d["error"] is not None:
        d["error"] = ErrorInfo(**d["error"])
    if d["chunks"] is not None:
        d["chunks"] = tuple(Chunk(**c) for c in d["chunks"])
    return Event(**d)
