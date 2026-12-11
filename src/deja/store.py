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
    hits       INTEGER NOT NULL DEFAULT 0,
    vector     BLOB,                   -- unit-length float32, only for fresh non-empty results
    scope      TEXT,                   -- settings + data generation + model: who may be compared
    origin     TEXT                    -- a meaning hit points at the entry it borrowed from
);
CREATE INDEX IF NOT EXISTS entries_last_used ON entries(last_used);
CREATE TABLE IF NOT EXISTS shadow_log (
    id         INTEGER PRIMARY KEY,
    created    REAL NOT NULL,
    model      TEXT NOT NULL,
    query      TEXT NOT NULL,          -- the new question
    neighbour  TEXT,                   -- the closest cached question, if any
    sim        REAL,
    guard      TEXT,                   -- a guard's reason to refuse, if any
    negative   INTEGER NOT NULL DEFAULT 0,
    same       INTEGER NOT NULL,       -- would reuse have given the same answer?
    kind       TEXT NOT NULL DEFAULT 'shadow'  -- 'shadow' (watch only) or 'audit' (a real reuse)
);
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
        self._migrate()
        self._db.executescript(SCHEMA)
        self._db.execute("CREATE INDEX IF NOT EXISTS entries_scope ON entries(scope)")

    def _migrate(self) -> None:
        """Add the 0.2 columns to a cache file made by deja 0.1 (existing entries keep working)."""
        cols = {r[1] for r in self._db.execute("PRAGMA table_info(entries)")}
        if cols:
            for name, kind in (("vector", "BLOB"), ("scope", "TEXT"), ("origin", "TEXT")):
                if name not in cols:
                    self._db.execute(f"ALTER TABLE entries ADD COLUMN {name} {kind}")
        log_cols = {r[1] for r in self._db.execute("PRAGMA table_info(shadow_log)")}
        if log_cols and "kind" not in log_cols:
            self._db.execute("ALTER TABLE shadow_log ADD COLUMN kind TEXT NOT NULL "
                             "DEFAULT 'shadow'")

    def data_version(self) -> int:
        """Changes when *another* connection commits: tells us to reload in-memory indexes."""
        with self._lock:
            return self._db.execute("PRAGMA data_version").fetchone()[0]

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
