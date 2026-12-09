"""SQLite storage: one file, safe across threads, inspectable with any SQLite tool."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    key        TEXT PRIMARY KEY,
    kind       TEXT NOT NULL,          -- 'result' or 'embedding'
    query      TEXT NOT NULL,          -- normalized query, for inspection
    value      TEXT NOT NULL,          -- JSON
    negative   INTEGER NOT NULL DEFAULT 0,
    cost_ms    REAL,                   -- how long the original call took
    created    REAL NOT NULL,
    last_used  REAL NOT NULL,
    expires    REAL,                   -- unix time, NULL = never
    hits       INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS entries_last_used ON entries(last_used);
CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value REAL NOT NULL DEFAULT 0);
"""


class Store:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        if path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def query(self, sql: str, args: tuple = ()) -> list[tuple]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def meta(self, name: str, default: str | None = None) -> str | None:
        rows = self.query("SELECT value FROM meta WHERE name = ?", (name,))
        return rows[0][0] if rows else default

    def set_meta(self, name: str, value: str) -> None:
        with self.tx() as db:
            db.execute("INSERT INTO meta(name, value) VALUES(?, ?) "
                       "ON CONFLICT(name) DO UPDATE SET value = excluded.value", (name, value))

    def add(self, name: str, amount: float) -> None:
        with self.tx() as db:
            db.execute("INSERT INTO counters(name, value) VALUES(?, ?) "
                       "ON CONFLICT(name) DO UPDATE SET value = value + excluded.value",
                       (name, amount))

    def counters(self) -> dict[str, float]:
        return dict(self.query("SELECT name, value FROM counters"))

    def close(self) -> None:
        with self._lock:
            self._db.close()
