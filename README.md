# deja

**A safe, plug-and-play cache for slow, repeated calls**: searches, LLM prompts, paid APIs.
Add three lines; repeated questions come back in under a millisecond, and you never get a stale answer.

```bash
pip install deja-cache        # or: uv add deja-cache
```

```python
from deja import Cache

cache = Cache("cache.db", version={"model": "my-model-v2"})

@cache.memoize
def search(question):
    ...   # anything slow: a vector search, an LLM call, a paid API

search("How do I fly a kite?")   # runs normally, result saved
search("how do I fly a kite")    # same question → answered from the cache in ~0.1 ms
```

No server, no account, no dependencies. Everything stays in one local SQLite file.

## Why another cache?

Caching is easy. **Caching without ever serving a wrong or stale answer** is the hard part, and it's
where most caches for AI apps quietly fail. deja is built around that:

| Problem | What deja does |
|---|---|
| You change a model or a setting, but old answers keep coming back | Put your settings in `version=`. Change anything and old entries simply stop matching. Nothing to remember to clear. |
| Your data changes (new documents indexed) | Call `cache.bump()`. Results recompute; nothing stale is served. |
| A "nothing found" answer gets stuck after new data arrives | Empty answers are kept for a shorter time (one day by default) and cleared on `bump()`. |
| Near-identical questions mean different things ("kite **with** a tail" / "kite **without** a tail") | deja only matches exact repeats after cosmetic cleanup (case, spacing, trailing `?!.`). It never drops words like "not", numbers or code. |
| Pickled cache files can run code when loaded | deja stores JSON only. |
| You need to turn it off right now | `DEJA_DISABLED=1` bypasses the cache everywhere; `search.fresh(q)` recomputes one call. |

## The embedding cache (a free win for AI apps)

Embedding a query often costs a few hundred milliseconds of network time. Wrap your embedding
function once and the same text is never sent twice. Only new texts go out, in one batch:

```python
embed = cache.embeddings(my_embed_function, model="voyage-4")   # list[str] -> list[vector]
vectors = embed(["first question", "second question"])
```

Embeddings survive `bump()`: they depend on the model, not on your data. So after new documents
arrive, a repeated question still skips the embedding call.

## Real numbers

Measured in a personal chat-search app (vector search plus a reranker, about 1 s per search),
370 test questions run three times:

| Run | Average | Slowest 1 in 20 | Notes |
|---|---|---|---|
| First time (empty cache) | 1,028 ms | 1,356 ms | every question computed and stored |
| Asked again | **0.2 ms** | **0.5 ms** | 370 / 370 from the cache, results identical |
| Asked again after new data (`bump()`) | 586 ms | 859 ms | results recomputed, **0 embedding calls** |

## API

```python
Cache(
    path=":memory:",        # SQLite file, or ":memory:" for a per-process cache
    version=None,           # anything JSON-able your answers depend on (models, settings)
    ttl=None,               # seconds a result stays valid; None = until evicted/invalidated
    negative_ttl=86400,     # seconds an empty ("nothing found") answer stays valid
    max_entries=10_000,     # least recently used entries are evicted first
    is_negative=...,        # which values count as "nothing found" (default: None, [], {}, "")
    on_event=None,          # callback(dict) on every hit / miss / store / bump, for metrics
)
```

| Method | What it does |
|---|---|
| `@cache.memoize` | Cache a function whose first argument is the query text. Other arguments become part of the key (or pass `key=lambda *a, **kw: ...`). Adds `.fresh(...)` to force a recompute. |
| `cache.get(q)` / `cache.set(q, value, cost_ms=...)` | Manual use. `get` returns `deja.MISS` when there is no entry (`None` can be a real value). |
| `cache.embeddings(fn, model=...)` | Wrap a batch embedding function. |
| `cache.bump()` | Your data changed: every cached result stops matching; embeddings are kept. |
| `cache.stats()` | Hits, misses, hit rate, embedding reuse, and **measured** time saved. |
| `cache.clear()` | Delete everything. |

Safe to share across threads. Values must be JSON-serialisable.

## Command line

```bash
deja stats cache.db      # hits 120 · misses 300 · hit rate 29% · time saved 115.2 s
deja inspect cache.db    # most-used entries, with how long each originally took
deja clear cache.db
```

## Use cases

- **Search / RAG:** cache the final results and the query embedding; `bump()` after re-indexing.
- **LLM prompts:** cache answers to repeated prompts; put the model name and temperature in `version`.
- **Paid or rate-limited APIs:** geocoding, translation, enrichment; `ttl=` keeps answers fresh.
- **Notebooks and scripts:** re-run experiments without re-paying for every call.

## Roadmap

deja v0.1 deliberately does **exact** matching only. Matching by *meaning* ("semantic caching")
catches rephrased questions, but published tests show around 30% of such matches can be wrong with
loose settings. It is planned, with safety built in:

- an opt-in meaning tier that refuses to run without a threshold you chose,
- guards that reject matches differing in negation, numbers or names,
- a `calibrate` command that picks the threshold from your own examples at an error rate you set,
- a shadow mode that logs what the cache *would* have returned before you trust it,
- an optional small local embedding model, so lookups need no network call.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```

MIT licence.
