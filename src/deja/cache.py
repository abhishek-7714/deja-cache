"""The Cache: exact-match result cache + embedding cache, with versioned keys."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import time
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from deja.normalize import normalize
from deja.store import Store

F = TypeVar("F", bound=Callable[..., Any])
DISABLE_ENV = "DEJA_DISABLED"
DAY = 24 * 3600.0


class _Miss:
    def __repr__(self) -> str:
        return "MISS"

    def __bool__(self) -> bool:
        return False


MISS: Any = _Miss()
"""Returned by :meth:`Cache.get` when there is no usable entry (``None`` can be a real value)."""


def default_is_negative(value: Any) -> bool:
    """Empty answers ("nothing found") are negative: they are kept for a shorter time."""
    return value is None or value == [] or value == {} or value == ""


def fingerprint(obj: Any) -> str:
    """Stable short hash of any JSON-serialisable object (key order does not matter)."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


class Cache:
    """A safe cache for slow, repeated calls.

    Exact repeats (after :func:`deja.normalize.normalize`) are answered from a local SQLite file.
    Everything that can change an answer goes into the key, so stale answers are never served:

    * ``version``: your settings (model names, parameters). Change it and old entries stop matching.
    * :meth:`bump`: call when your *data* changes (e.g. new documents indexed). Results recompute;
      cached embeddings are kept, because they depend on the model, not the data.

    Args:
        path: SQLite file, or ``":memory:"`` for a per-process cache.
        version: anything JSON-serialisable describing what the answers depend on.
        ttl: seconds a result stays valid (``None`` = until evicted or invalidated).
        negative_ttl: seconds an empty answer ("nothing found") stays valid. Default one day,
            since new data may answer it later.
        max_entries: size cap; least recently used entries are evicted first.
        is_negative: decides which values count as "nothing found".
        on_event: optional callback ``(event: dict) -> None`` for tracing/metrics.
        clock: time source (seconds); injectable for tests.
    """

    def __init__(self, path: str = ":memory:", *, version: Any = None, ttl: float | None = None,
                 negative_ttl: float | None = DAY, max_entries: int = 10_000,
                 is_negative: Callable[[Any], bool] = default_is_negative,
                 on_event: Callable[[dict], None] | None = None,
                 clock: Callable[[], float] = time.time):
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.store = Store(path)
        self.version = version
        self.ttl, self.negative_ttl, self.max_entries = ttl, negative_ttl, max_entries
        self.is_negative, self.on_event, self.clock = is_negative, on_event, clock

    # ---- switches -------------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        """False when the ``DEJA_DISABLED`` environment variable is set to 1/true/yes."""
        return os.environ.get(DISABLE_ENV, "").strip().lower() not in ("1", "true", "yes")

    @property
    def generation(self) -> int:
        return int(self.store.meta("generation", "0"))

    def bump(self) -> int:
        """Mark the underlying data as changed: every cached *result* stops matching.

        Cached embeddings survive. Returns the new generation number.
        """
        new = self.generation + 1
        self.store.set_meta("generation", str(new))
        with self.store.tx() as db:  # old-generation results can never match again: free space
            db.execute("DELETE FROM entries WHERE kind = 'result'")
        self._emit("bump", generation=new)
        return new

    # ---- keys -----------------------------------------------------------------------------
    def _key(self, kind: str, text: str, extra: Any = None) -> str:
        parts = {"k": kind, "q": text, "v": self.version, "x": extra}
        if kind == "result":
            parts["g"] = self.generation
        return fingerprint(parts) + fingerprint([text, extra])  # 32 hex chars

    # ---- results --------------------------------------------------------------------------
    def get(self, query: str, *, extra: Any = None) -> Any:
        """The cached value for ``query``, or :data:`MISS`."""
        if not self.enabled:
            return MISS
        return self._get("result", normalize(query), extra)

    def set(self, query: str, value: Any, *, extra: Any = None,
            cost_ms: float | None = None) -> None:
        """Store ``value`` (must be JSON-serialisable). ``cost_ms`` = how long computing it took,
        used to report time saved."""
        if not self.enabled:
            return
        negative = self.is_negative(value)
        ttl = self.negative_ttl if negative else self.ttl
        self._set("result", normalize(query), value, extra, cost_ms, ttl, negative)

    def memoize(self, fn: F | None = None, *, key: Callable[..., Any] | None = None) -> Any:
        """Decorator: cache ``fn(query, *args, **kwargs)``.

        The first argument is the query text; other arguments become part of the key, or pass
        ``key=lambda *a, **kw: ...`` to choose what does. The wrapper gains ``.fresh(...)``,
        which always recomputes (and refreshes the cache).
        """
        def wrap(f: F) -> F:
            def extra_for(args: tuple, kwargs: dict) -> Any:
                if key is not None:
                    return key(*args, **kwargs)
                return [list(args[1:]), kwargs] if (args[1:] or kwargs) else None

            def compute(args: tuple, kwargs: dict, extra: Any) -> Any:
                started = time.perf_counter()
                value = f(*args, **kwargs)
                self.set(args[0], value, extra=extra,
                         cost_ms=(time.perf_counter() - started) * 1000)
                return value

            @functools.wraps(f)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                if not args or not isinstance(args[0], str):
                    raise TypeError("the first argument of a memoized function must be the "
                                    "query text")
                extra = extra_for(args, kwargs)
                hit = self.get(args[0], extra=extra)
                return hit if hit is not MISS else compute(args, kwargs, extra)

            def fresh(*args: Any, **kwargs: Any) -> Any:
                return compute(args, kwargs, extra_for(args, kwargs))

            wrapper.fresh = fresh  # type: ignore[attr-defined]
            return wrapper  # type: ignore[return-value]

        return wrap(fn) if fn is not None else wrap

    # ---- embeddings -----------------------------------------------------------------------
    def embeddings(self, embed: Callable[[list[str]], Sequence[Sequence[float]]], *,
                   model: Any = None) -> Callable[[list[str]], list[list[float]]]:
        """Wrap a batch embedding function so the same text is never embedded twice.

        ``embed`` takes a list of texts and returns one vector per text. Only texts not in the
        cache are sent, in one batch, and order is preserved. ``model`` (e.g. its name) is part of
        the key, so switching models never mixes vectors. Text is used exactly as given (no
        normalization): embedding models can be sensitive to case and punctuation.
        """
        def cached(texts: list[str]) -> list[list[float]]:
            texts = list(texts)
            if not self.enabled:
                return [list(v) for v in embed(texts)]
            out: list[Any] = [self._get("embedding", t, model) for t in texts]
            todo = list(dict.fromkeys(t for t, v in zip(texts, out, strict=True) if v is MISS))
            if todo:
                started = time.perf_counter()
                vectors = [list(map(float, v)) for v in embed(todo)]
                if len(vectors) != len(todo):
                    raise ValueError(f"embed returned {len(vectors)} vectors for {len(todo)} texts")
                each = (time.perf_counter() - started) * 1000 / len(todo)
                new = dict(zip(todo, vectors, strict=True))
                for t, v in new.items():
                    self._set("embedding", t, v, model, each, None, False)
                out = [new[t] if v is MISS else v for t, v in zip(texts, out, strict=True)]
            return out

        return cached

    # ---- maintenance ----------------------------------------------------------------------
    def clear(self) -> int:
        """Delete every entry and reset stats. Returns how many entries were removed."""
        with self.store.tx() as db:
            n = db.execute("DELETE FROM entries").rowcount
            db.execute("DELETE FROM counters")
        return n

    def stats(self) -> dict[str, Any]:
        """Result hits/misses/hit rate, embedding hits/misses, measured time saved, entry counts."""
        c = self.store.counters()
        hits, misses = int(c.get("hits:result", 0)), int(c.get("misses:result", 0))
        e_hits, e_misses = int(c.get("hits:embedding", 0)), int(c.get("misses:embedding", 0))
        rows = dict(self.store.query("SELECT kind, COUNT(*) FROM entries GROUP BY kind"))
        return {
            "hits": hits, "misses": misses,
            "hit_rate": hits / (hits + misses) if hits + misses else 0.0,
            "embedding_hits": e_hits, "embedding_misses": e_misses,
            "saved_seconds": c.get("saved_ms", 0.0) / 1000,
            "results": rows.get("result", 0), "embeddings": rows.get("embedding", 0),
            "generation": self.generation, "path": self.store.path,
        }

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> Cache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- internals ------------------------------------------------------------------------
    def _get(self, kind: str, text: str, extra: Any) -> Any:
        key, now = self._key(kind, text, extra), self.clock()
        rows = self.store.query("SELECT value, expires, cost_ms FROM entries WHERE key = ?", (key,))
        if not rows or (rows[0][1] is not None and rows[0][1] <= now):
            if rows:  # expired
                with self.store.tx() as db:
                    db.execute("DELETE FROM entries WHERE key = ?", (key,))
            self.store.add(f"misses:{kind}", 1)
            self._emit("miss", kind=kind, query=text)
            return MISS
        value, _, cost = rows[0]
        with self.store.tx() as db:
            db.execute("UPDATE entries SET last_used = ?, hits = hits + 1 WHERE key = ?",
                       (now, key))
        self.store.add(f"hits:{kind}", 1)
        if cost:
            self.store.add("saved_ms", cost)
        self._emit("hit", kind=kind, query=text, saved_ms=cost)
        return json.loads(value)

    def _set(self, kind: str, text: str, value: Any, extra: Any, cost_ms: float | None,
             ttl: float | None, negative: bool) -> None:
        try:
            blob = json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"deja stores JSON only; this value cannot be stored: {exc}") \
                from exc
        now = self.clock()
        with self.store.tx() as db:
            db.execute(
                "INSERT INTO entries(key, kind, query, value, negative, cost_ms, created,"
                " last_used, expires) VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET"
                " value=excluded.value, negative=excluded.negative, cost_ms=excluded.cost_ms,"
                " created=excluded.created, last_used=excluded.last_used, expires=excluded.expires",
                (self._key(kind, text, extra), kind, text, blob, int(negative), cost_ms, now, now,
                 None if ttl is None else now + ttl))
            over = db.execute("SELECT COUNT(*) FROM entries").fetchone()[0] - self.max_entries
            if over > 0:
                db.execute("DELETE FROM entries WHERE key IN (SELECT key FROM entries "
                           "ORDER BY last_used LIMIT ?)", (over,))
        self._emit("store", kind=kind, query=text, negative=negative)

    def _emit(self, event: str, **data: Any) -> None:
        if self.on_event is not None:
            with contextlib.suppress(Exception):  # a broken hook must never break the cache
                self.on_event({"event": event, **data})
