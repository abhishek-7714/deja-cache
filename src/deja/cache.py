"""The Cache: exact-match result cache + embedding cache, with versioned keys."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import random
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, TypeVar

from deja.guards import check
from deja.normalize import normalize
from deja.semantic import Semantic, VectorIndex, calibrate, pack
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
        semantic: optional :class:`deja.Semantic` to also match questions that *mean* the same
            (see :meth:`get_similar`). Start in shadow mode and run ``deja calibrate``.
    """

    def __init__(self, path: str = ":memory:", *, version: Any = None, ttl: float | None = None,
                 negative_ttl: float | None = DAY, max_entries: int = 10_000,
                 is_negative: Callable[[Any], bool] = default_is_negative,
                 on_event: Callable[[dict], None] | None = None,
                 clock: Callable[[], float] = time.time,
                 semantic: Semantic | None = None):
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.store = Store(path)
        self.version = version
        self.ttl, self.negative_ttl, self.max_entries = ttl, negative_ttl, max_entries
        self.is_negative, self.on_event, self.clock = is_negative, on_event, clock
        self.semantic = semantic
        self._lock = threading.RLock()
        self._indexes: dict[str, VectorIndex] = {}  # scope -> vectors, loaded on first use
        self._seen_version = self.store.data_version()
        # shadow mode: closest neighbour found at lookup, graded when the fresh value is set
        self._pending: OrderedDict[tuple[str, str], dict] = OrderedDict()
        self._pool: ThreadPoolExecutor | None = None  # background rewording, started on demand
        self._jobs: set[Future] = set()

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
        # One write transaction: two workers never get the same number, and no result saved
        # under the new generation can be removed by this cleanup.
        with self.store.tx() as db:
            row = db.execute("SELECT value FROM meta WHERE name = 'generation'").fetchone()
            new = int(row[0] if row else 0) + 1
            db.execute("INSERT INTO meta(name, value) VALUES('generation', ?) "
                       "ON CONFLICT(name) DO UPDATE SET value = excluded.value", (str(new),))
            # old-generation results can never match again: free space
            db.execute("DELETE FROM entries WHERE kind = 'result'")
        self._forget_indexes()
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
            cost_ms: float | None = None, vector: Sequence[float] | None = None) -> None:
        """Store ``value`` (must be JSON-serialisable). ``cost_ms`` = how long computing it took,
        used to report time saved.

        ``vector`` (the query's embedding) makes this entry findable by meaning. Only fresh,
        non-empty values are indexed: "nothing found" is never reused by meaning, since a
        rephrasing might find something. In shadow mode, this is also where the neighbour found
        by :meth:`get_similar` is graded against the fresh value.
        """
        if not self.enabled:
            return
        text = normalize(query)
        negative = self.is_negative(value)
        ttl = self.negative_ttl if negative else self.ttl
        sem = self._semantic_active()
        blob = scope = None
        if sem is not None and vector is not None:
            scope = self._scope(extra)
            self._grade(scope, text, value)
            if not negative:
                blob = pack(vector)
        self._set("result", text, value, extra, cost_ms, ttl, negative, blob, scope)
        if blob is not None and sem is not None and sem.reword is not None:
            self._reword_later(sem, query, text, extra, scope, cost_ms)

    def wait(self) -> None:
        """Block until background rewording (see ``Semantic(reword=...)``) has finished."""
        while self._jobs:
            for job in list(self._jobs):
                job.result()

    # ---- meaning matches --------------------------------------------------------------------
    def get_similar(self, query: str, vector: Sequence[float], *, extra: Any = None) -> Any:
        """A cached value for a question that *means* the same as ``query``, or :data:`MISS`.

        Call it after :meth:`get` missed, with the query's embedding (which you need for your own
        search anyway). In ``"shadow"`` mode this always returns MISS but remembers the closest
        cached question, so :meth:`set` can record whether reusing it would have been right.
        In ``"on"`` mode it reuses when similarity >= threshold and no guard objects; the new
        wording is then saved as an exact entry pointing at the original.
        """
        sem = self._semantic_active()
        if sem is None:
            return MISS
        text, scope, blob = normalize(query), self._scope(extra), pack(vector)
        found = self._nearest(scope, blob)
        if found is None:
            if sem.mode == "shadow":
                self._remember(scope, text, {"sim": None})
            return MISS
        key, neighbour, sim, value, cost = found
        guard = check(sem.guards, neighbour, text)
        if sem.mode == "shadow":
            self._remember(scope, text, {"sim": sim, "guard": guard, "neighbour": neighbour,
                                         "value": value})
            self._emit("shadow", query=text, neighbour=neighbour, sim=sim, guard=guard)
            return MISS
        threshold = 1.0 if sem.threshold is None else sem.threshold
        if not sim >= threshold or guard:  # written so a NaN similarity is a miss too
            self.store.add("misses:semantic", 1)
            self._emit("miss", kind="semantic", query=text, sim=sim, guard=guard)
            return MISS
        now = self.clock()
        with self.store.tx() as db:
            db.execute("UPDATE entries SET last_used = ?, hits = hits + 1 WHERE key = ?",
                       (now, key))
        if self._key("result", text, extra) != key:  # a pointer to itself would lose the answer
            self._set("result", text, None, extra, cost, self.ttl, False, origin=key)
        if sem.audit_rate and random.random() < sem.audit_rate:
            self._remember(scope, text, {"sim": sim, "guard": guard, "neighbour": neighbour,
                                         "value": value, "kind": "audit"})
        self.store.add("hits:semantic", 1)
        if cost:
            self.store.add("saved_ms", cost)
        self._emit("hit", kind="semantic", query=text, neighbour=neighbour, sim=sim,
                   saved_ms=cost)
        return value

    def wants_audit(self, query: str, *, extra: Any = None) -> bool:
        """True right after :meth:`get_similar` served a meaning hit that was picked for a
        check-up: run the real search and :meth:`set` its result to record whether it agreed."""
        if self.semantic is None:
            return False
        with self._lock:
            obs = self._pending.get((self._scope(extra), normalize(query)))
        return bool(obs and obs.get("kind") == "audit")

    def shadow_log(self, model: str | None = None) -> list[dict]:
        """Shadow-mode observations for one model (default: this cache's model)."""
        model = model or (self.semantic.model if self.semantic else None)
        sql = ("SELECT created, model, query, neighbour, sim, guard, negative, same, kind "
               "FROM shadow_log" + (" WHERE model = ?" if model else "") + " ORDER BY id")
        names = ("created", "model", "query", "neighbour", "sim", "guard", "negative", "same",
                 "kind")
        rows = self.store.query(sql, (model,) if model else ())
        return [dict(zip(names, r, strict=True)) for r in rows]

    def calibrate(self, *, max_wrong: float = 0.01, confidence: float = 0.95,
                  model: str | None = None, thresholds: Sequence[float] | None = None) -> dict:
        """Suggest a threshold from shadow-mode observations (:func:`deja.semantic.calibrate`)."""
        log = self.shadow_log(model)
        for o in log:
            o["same"] = bool(o["same"])
        report = calibrate(log, max_wrong=max_wrong, confidence=confidence,
                           thresholds=thresholds)
        report["model"] = model or (self.semantic.model if self.semantic else None)
        return report

    def reset_shadow_log(self) -> int:
        """Delete all shadow-mode observations (e.g. after changing what ``outcome`` means)."""
        with self.store.tx() as db:
            return db.execute("DELETE FROM shadow_log").rowcount

    def memoize(self, fn: F | None = None, *, key: Callable[..., Any] | None = None) -> Any:
        """Decorator: cache ``fn(query, *args, **kwargs)``.

        The first argument is the query text; other arguments become part of the key, or pass
        ``key=lambda *a, **kw: ...`` to choose what does. The function's module and name are
        always part of the key, so two memoized functions never share answers. The wrapper gains
        ``.fresh(...)``, which always recomputes (and refreshes the cache).
        """
        def wrap(f: F) -> F:
            name = (f"{getattr(f, '__module__', None)}."
                    f"{getattr(f, '__qualname__', type(f).__qualname__)}")

            def extra_for(args: tuple, kwargs: dict) -> Any:
                if key is not None:
                    extra = key(*args, **kwargs)
                else:
                    extra = [list(args[1:]), kwargs] if (args[1:] or kwargs) else None
                return {"fn": name, "x": extra}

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
        self._forget_indexes()
        return n

    def stats(self) -> dict[str, Any]:
        """Result hits/misses/hit rate, embedding hits/misses, measured time saved, entry counts."""
        c = self.store.counters()
        hits, misses = int(c.get("hits:result", 0)), int(c.get("misses:result", 0))
        e_hits, e_misses = int(c.get("hits:embedding", 0)), int(c.get("misses:embedding", 0))
        rows = dict(self.store.query("SELECT kind, COUNT(*) FROM entries GROUP BY kind"))
        vectors = self.store.query("SELECT COUNT(*) FROM entries WHERE vector IS NOT NULL")[0][0]
        shadow = self.store.query("SELECT COUNT(*) FROM shadow_log")[0][0]
        return {
            "hits": hits, "misses": misses,
            "semantic_hits": int(c.get("hits:semantic", 0)),
            "semantic_misses": int(c.get("misses:semantic", 0)),
            "semantic_mode": self.semantic.mode if self.semantic else "off",
            "rewordings_kept": int(c.get("rewordings:kept", 0)),
            "rewordings_dropped": int(c.get("rewordings:dropped", 0)),
            "reword_errors": int(c.get("errors:reword", 0)),
            "vectors": vectors, "shadow_observations": shadow,
            "hit_rate": hits / (hits + misses) if hits + misses else 0.0,
            "embedding_hits": e_hits, "embedding_misses": e_misses,
            "saved_seconds": c.get("saved_ms", 0.0) / 1000,
            "results": rows.get("result", 0), "embeddings": rows.get("embedding", 0),
            "generation": self.generation, "path": self.store.path,
        }

    def close(self) -> None:
        try:
            self.wait()
        finally:  # a failed background job must not leave the file open
            if self._pool is not None:
                self._pool.shutdown(wait=True)
            self.store.close()

    def __enter__(self) -> Cache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- internals ------------------------------------------------------------------------
    def _get(self, kind: str, text: str, extra: Any) -> Any:
        key, now = self._key(kind, text, extra), self.clock()
        rows = self.store.query("SELECT value, expires, cost_ms, origin FROM entries WHERE key = ?",
                                (key,))
        if rows and rows[0][3]:  # a borrowed wording: the answer lives in the original entry
            sem = self._semantic_active()
            if sem is None or sem.mode != "on":
                rows = []  # served only while meaning reuse is on; kept for shadow comparisons
            elif original := self._live_row(rows[0][3], now):
                rows = [(original[0], rows[0][1], rows[0][2], None)]
            else:
                rows = [(None, now, None, None)]  # original gone: treat as expired
        if not rows or (rows[0][1] is not None and rows[0][1] <= now):
            if rows:  # expired
                with self.store.tx() as db:
                    db.execute("DELETE FROM entries WHERE key = ?", (key,))
            self.store.add(f"misses:{kind}", 1)
            self._emit("miss", kind=kind, query=text)
            return MISS
        value, _, cost, _ = rows[0]
        with self.store.tx() as db:
            db.execute("UPDATE entries SET last_used = ?, hits = hits + 1 WHERE key = ?",
                       (now, key))
        self.store.add(f"hits:{kind}", 1)
        if cost:
            self.store.add("saved_ms", cost)
        self._emit("hit", kind=kind, query=text, saved_ms=cost)
        return json.loads(value)

    def _set(self, kind: str, text: str, value: Any, extra: Any, cost_ms: float | None,
             ttl: float | None, negative: bool, vector: bytes | None = None,
             scope: str | None = None, origin: str | None = None,
             keep_existing: bool = False) -> bool:
        """Write one entry. With ``keep_existing``, an entry already under that key is left
        alone (checked and written in one transaction); returns False when nothing was written."""
        try:
            blob = json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"deja stores JSON only; this value cannot be stored: {exc}") \
                from exc
        now, key = self.clock(), self._key(kind, text, extra)
        on_conflict = "NOTHING" if keep_existing else (
            "UPDATE SET"
            " value=excluded.value, negative=excluded.negative, cost_ms=excluded.cost_ms,"
            " created=excluded.created, last_used=excluded.last_used, expires=excluded.expires,"
            " vector=excluded.vector, scope=excluded.scope, origin=excluded.origin")
        with self.store.tx() as db:
            if vector is not None and scope is not None:  # refuse before anything is saved
                other = db.execute("SELECT length(vector) FROM entries WHERE scope = ? AND "
                                   "vector IS NOT NULL AND key != ? LIMIT 1",
                                   (scope, key)).fetchone()
                if other and other[0] != len(vector):
                    raise ValueError(f"vector has {len(vector) // 4} numbers; this cache's "
                                     f"vectors for the same model have {other[0] // 4}")
            old = db.execute("SELECT scope FROM entries WHERE key = ? AND vector IS NOT NULL",
                             (key,)).fetchone()
            written = db.execute(
                "INSERT INTO entries(key, kind, query, value, negative, cost_ms, created,"
                " last_used, expires, vector, scope, origin) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)"
                f" ON CONFLICT(key) DO {on_conflict}",
                (key, kind, text, blob, int(negative), cost_ms, now, now,
                 None if ttl is None else now + ttl, vector, scope, origin)).rowcount
            if not written:
                return False
            over = db.execute("SELECT COUNT(*) FROM entries").fetchone()[0] - self.max_entries
            if over > 0:  # evicted vectors go with their rows; lookups re-check rows by key
                db.execute("DELETE FROM entries WHERE key IN (SELECT key FROM entries "
                           "ORDER BY last_used LIMIT ?)", (over,))
        with self._lock:
            if old is not None:  # the replaced vector may sit in a loaded index: reload it
                self._indexes.pop(old[0], None)
            if vector is not None and scope is not None and scope in self._indexes:
                index = self._indexes[scope]
                if index.dim in (0, len(vector) // 4):
                    index.add(key, text, vector)
                else:  # its rows have all gone since loading: reload from the file
                    del self._indexes[scope]
        self._emit("store", kind=kind, query=text, negative=negative)
        return True

    def _semantic_active(self) -> Semantic | None:
        sem = self.semantic
        return sem if sem is not None and sem.mode != "off" and self.enabled else None

    def _scope(self, extra: Any) -> str:
        """Entries may only be compared within one scope: same settings, data and model."""
        assert self.semantic is not None
        return fingerprint({"v": self.version, "g": self.generation, "x": extra,
                            "m": self.semantic.model})

    def _forget_indexes(self) -> None:
        with self._lock:
            self._indexes.clear()
            self._pending.clear()

    def _live_row(self, key: str, now: float) -> tuple | None:
        """(value, cost_ms, expires, key) of a live entry that may be reused by meaning; a
        pointer is followed to its original, whose key is returned. "Nothing found" never is."""
        for _hop in range(2):
            rows = self.store.query(
                "SELECT value, cost_ms, expires, origin, negative FROM entries WHERE key = ?",
                (key,))
            if not rows or (rows[0][2] is not None and rows[0][2] <= now) or rows[0][4]:
                return None
            if not rows[0][3]:
                return (*rows[0][:3], key)
            key = rows[0][3]
        return None

    def _reword_later(self, sem: Semantic, query: str, text: str, extra: Any, scope: str,
                      cost_ms: float | None) -> None:
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(2, thread_name_prefix="deja-reword")
            job = self._pool.submit(self._reword, sem, query, text, extra, scope, cost_ms)
            self._jobs.add(job)
        job.add_done_callback(self._jobs.discard)

    def _reword(self, sem: Semantic, query: str, text: str, extra: Any, scope: str,
                cost_ms: float | None) -> None:
        """Store guard-passing rewordings of ``text`` as findable pointers to its answer."""
        origin = self._key("result", text, extra)
        try:
            raw = list(sem.reword(query))
        except Exception as exc:
            self._reword_failed(text, exc)
            return
        keep: list[str] = []
        for wording in raw:
            w = normalize(str(wording))
            if not w or w == text or w in keep:
                continue
            if check(sem.guards, text, w):
                self.store.add("rewordings:dropped", 1)
                continue
            if self.store.query("SELECT 1 FROM entries WHERE key = ?",
                                (self._key("result", w, extra),)):
                continue  # has an answer of its own (checked again when saving)
            keep.append(w)
        keep = keep[:sem.max_rewordings]
        if not keep:
            return
        assert sem.embed is not None
        try:
            vectors = list(sem.embed(keep))
            if len(vectors) != len(keep):
                raise ValueError(f"embed returned {len(vectors)} vectors for {len(keep)} texts")
            blobs = [pack(vector) for vector in vectors]
        except Exception as exc:
            self._reword_failed(text, exc)
            return
        if self._live_row(origin, self.clock()) is None:
            return  # the answer went away meanwhile
        kept: list[str] = []
        try:
            for w, blob in zip(keep, blobs, strict=True):
                # never overwrite an answer saved for this wording during the embedding call
                if self._set("result", w, None, extra, cost_ms, self.ttl, False, blob, scope,
                             origin=origin, keep_existing=True):
                    kept.append(w)
        except Exception as exc:
            self._reword_failed(text, exc)
        if kept:
            self.store.add("rewordings:kept", len(kept))
            self._emit("reworded", query=text, kept=kept)

    def _reword_failed(self, text: str, exc: Exception) -> None:
        self.store.add("errors:reword", 1)
        self._emit("reword_error", query=text, error=f"{type(exc).__name__}: {exc}")

    def _nearest(self, scope: str, blob: bytes) -> tuple | None:
        """(key, cached question, similarity, value, cost_ms) of the closest live entry."""
        for _attempt in range(2):
            with self._lock:
                seen = self.store.data_version()
                if seen != self._seen_version:  # another process wrote: reload from disk
                    self._indexes.clear()
                    self._seen_version = seen
                index = self._indexes.get(scope)
                if index is None:  # live rows only, so a dead one cannot hide a valid match
                    now = self.clock()
                    rows = self.store.query(
                        "SELECT e.key, e.query, e.vector FROM entries e"
                        " LEFT JOIN entries o ON o.key = e.origin"
                        " WHERE e.scope = ? AND e.vector IS NOT NULL AND e.kind = 'result'"
                        " AND (e.expires IS NULL OR e.expires > ?)"
                        " AND (e.origin IS NULL OR (o.negative = 0"
                        " AND (o.expires IS NULL OR o.expires > ?)))", (scope, now, now))
                    index = self._indexes[scope] = VectorIndex(rows)
                found = index.nearest(blob)
            if found is None:
                return None
            pos, sim = found
            row = self._live_row(index.keys[pos], self.clock())
            if row is not None:
                return row[3], index.queries[pos], sim, json.loads(row[0]), row[1]
            with self._lock:  # evicted or expired since loading: rebuild once and retry
                self._indexes.pop(scope, None)
        return None

    def _remember(self, scope: str, text: str, observation: dict) -> None:
        with self._lock:
            self._pending[(scope, text)] = observation
            self._pending.move_to_end((scope, text))
            while len(self._pending) > 1000:  # lookups whose fresh value never arrived
                self._pending.popitem(last=False)

    def _grade(self, scope: str, text: str, value: Any) -> None:
        """Shadow mode: was the neighbour's answer the same as this fresh one? Log it."""
        assert self.semantic is not None
        with self._lock:
            obs = self._pending.pop((scope, text), None)
        if obs is None:
            return
        sim = obs["sim"]
        same = sim is not None and self.semantic.same(obs["value"], value)
        keep_text = sim is not None and sim >= self.semantic.log_floor
        with self.store.tx() as db:
            db.execute("INSERT INTO shadow_log(created, model, query, neighbour, sim, guard, "
                       "negative, same, kind) VALUES(?,?,?,?,?,?,?,?,?)",
                       (self.clock(), self.semantic.model, text,
                        obs.get("neighbour") if keep_text else None, sim, obs.get("guard"),
                        0, int(same), obs.get("kind", "shadow")))

    def _emit(self, event: str, **data: Any) -> None:
        if self.on_event is not None:
            with contextlib.suppress(Exception):  # a broken hook must never break the cache
                self.on_event({"event": event, **data})
