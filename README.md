# deja

[![PyPI](https://img.shields.io/pypi/v/deja-cache)](https://pypi.org/project/deja-cache/)
[![Python](https://img.shields.io/pypi/pyversions/deja-cache)](https://pypi.org/project/deja-cache/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**Docs and guides: [dejacache.vercel.app](https://dejacache.vercel.app)**

**A safe, plug-and-play cache for slow, repeated calls**: searches, LLM prompts, paid APIs.
Add three lines; repeated questions come back in under a millisecond, and you never get a stale answer.

```bash
pip install deja-cache        # or: uv add deja-cache
pip install "deja-cache[fast]"     # optional: NumPy, faster meaning matches on big caches
pip install "deja-cache[claude]"   # optional: ready-made Claude reworder (see below)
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
deja calibrate cache.db  # suggest a meaning-match threshold from shadow mode
deja clear cache.db
```

## Use cases

- **Search / RAG:** cache the final results and the query embedding; `bump()` after re-indexing.
- **LLM prompts:** cache answers to repeated prompts; put the model name and temperature in `version`.
- **Paid or rate-limited APIs:** geocoding, translation, enrichment; `ttl=` keeps answers fresh.
- **Notebooks and scripts:** re-run experiments without re-paying for every call.

## Matching by meaning (v0.2, opt-in)

Exact matching misses rephrasings ("when did I fix my bike" / "when was my bike repaired").
deja can also reuse answers for questions that *mean* the same, but a wrong match is silent, so
it never does so until **your own traffic** has shown which setting is safe.

```python
from deja import MISS, Cache, Semantic

cache = Cache("cache.db", version=settings, semantic=Semantic(
    mode="shadow",                  # off -> shadow -> on
    model="voyage-4",               # vectors from different models are never compared
    agrees=lambda cached, fresh: cached[:1] == fresh[:1],  # what "an acceptable reuse" means
))

def search(query):
    hit = cache.get(query)                       # 1. exact repeat
    if hit is not MISS:
        return hit
    vector = embed(query)                        # you need it for your search anyway
    hit = cache.get_similar(query, vector)       # 2. same meaning (never hits in shadow mode)
    if hit is not MISS:
        return hit
    result = run_search(vector)
    cache.set(query, result, vector=vector)      # 3. stores it; in shadow mode, grades step 2
    return result
```

**How to tune it**

1. **Shadow mode.** On every miss deja finds the closest earlier question and, when your fresh
   result arrives, records whether reusing it would have been acceptable (`agrees`). Answers
   never change. Real traffic grades itself: no labelling.
2. **`deja calibrate cache.db --max-wrong 0.02`** prints, for each setting, how often a reuse
   would happen and how often it would have been wrong, and suggests the lowest setting whose
   *cautious* error estimate (95% upper bound) is within your limit. With too little evidence it
   says so instead of guessing; `--confidence 0.8` asks for less proof.
3. **Turn it on**: `Semantic(mode="on", threshold=<suggested>, ...)`. A meaning hit is also saved
   as an exact entry that *points* at the original, so it dies with it.

**Choosing `agrees`.** Search results wobble when the same question is reworded. If `agrees`
demands identical results, calibrate blames the cache for the search's own noise. A good rule
for ranked results: "the cached top item is in the fresh top 3".

**Safety rules built in**

- No default threshold: it depends on your model (in our tests one model was safe at 0.94,
  another needed 0.97).
- "Nothing found" is never reused by meaning: a rephrasing might find something.
- Guards veto close matches that differ in negation ("not", "without") or numbers ("2023" vs
  "2024"). Add your own: `guards=[*DEFAULT_GUARDS, my_guard]`, where
  `my_guard(earlier, new)` returns a reason to refuse or `None`.
- Settings, data generation (`bump()`) and model are part of every vector's scope.
- No dependencies: plain Python by default; NumPy is used automatically if installed.

We tested a "names" guard too (refuse when an uncommon word changes). With a strong embedding
model it cost ~45 good reuses per mistake prevented, and with a weak one it never beat simply
raising the threshold, so it is not built in.

**Word order (opt-in).** `word_order_guard` refuses matches whose shared words swap places
("did Alice beat Bob" vs "did Bob beat Alice", "from Delhi to Pune" vs "from Pune to Delhi"),
while allowing one phrase moved as a whole ("in 2010 he moved to Paris" vs "he moved to Paris in
2010"). Turn it on with `guards=[*DEFAULT_GUARDS, word_order_guard]` when who-does-what matters
(routes, comparisons, "A vs B"). On PAWS, a public word-swap test set, it cut wrong reuses at 0.94
from 49.7% to 16.4%; on QQP it cost almost nothing (351 -> 350 rewordings reused). On our own
test set it also cut wrong reuses (1.4% -> 0.4%) but gave up 23% of good reuses, because people
often shuffle words when they re-ask. So it is not on by default. It only looks at word
positions, so two neighbouring words that trade places with nothing else shared ("convert USD
EUR" vs "convert EUR USD") and pronoun swaps ("did he call her" vs "did she call him") get
through; role words help ("convert USD to EUR" vs "convert EUR to USD" is refused).

## Rewording after asking (v0.3, opt-in)

People ask the same thing in many ways. With `reword=`, each time a **new** answer is saved deja
asks a model for a few careful rewordings of the question, in the background, and stores those
that pass the guards as extra ways to find that answer. Later wordings then land close to one
of them.

```python
from deja import Cache, Semantic
from deja.extras import claude_reworder      # pip install "deja-cache[claude]"

cache = Cache("cache.db", semantic=Semantic(
    mode="shadow", model="my-embedder",
    embed=my_embed,                  # texts -> vectors, the same model you search with
    reword=claude_reworder(),        # or any function: question -> list of rewordings
))
```

- **No wait for your users.** `set()` returns at once; the rewording runs on a background thread.
  (`cache.wait()` blocks until it is done, handy in scripts and tests.)
- **One model call per new answer, never per question.** Rewording every incoming question
  instead cost us 1.7 s per question and caught fewer rewordings.
- **Same safety rules.** Rewordings that change a negation or a number are dropped; "nothing
  found" is never reworded; rewordings point at their answer and die with it; shadow mode and
  `calibrate` measure them like everything else. A failing reworder never breaks `set()`.
- `deja stats` shows how many rewordings were stored and dropped.

Measured on 500 live searches (100 questions, each asked again with different capitals and
punctuation, reworded twice, and paired with one trick question):

| | No cache | Cache (exact + meaning, 0.90) | Cache + rewording |
|---|---|---|---|
| Total time | 515 s | 332 s | 325 s |
| Rewordings answered from the cache (of 200) | 0 | 54 | **70** |
| Answers contradicting a fresh search | — | 8 | 8 |
| Trick questions with a changed "not" or number reused | — | 0 | 0 |

Rewording is worth it when people often re-ask in their own words (support bots, shared search);
for a single user the gain is modest.

## How it compares

Same vectors and the same questions for every tool, offline (harness in
[`benchmarks/`](benchmarks/)). Three test sets: one private, two public.

**Private set** (190 real re-asked questions, Voyage `voyage-4` vectors, 1,710 searches, most of
them trick variants). Rephrasings answered from the cache while at most 2% of reused answers were
wrong:

| Tool | Rephrasings reused (≤2% wrong) | Reuses "nothing found"? |
|---|---|---|
| **deja** | **158** | no |
| sulci | 46 | yes |
| llm-semantic-cache | 46 | yes |
| GPTCache | 46 | yes |
| semanticcache | 44 | yes |

Allow 5% wrong answers and the tools end up close (45–49% of rephrasings). deja's lead is in
staying safe. GPTCache was first listed at 22: its default 1,000-entry limit had evicted half the
store. Corrected 2026-12-12 (see `benchmarks/adapters/gptcache.py`).

**Public sets** (`bge-small-en-v1.5` vectors, 7 tools; anyone can rerun them, see
[`benchmarks/public/`](benchmarks/public/)):

- **QQP** (1,000 same-meaning and 1,000 different Quora question pairs): **no lead for deja.** No
  tool stayed under 2% wrong. At ≤5%: GPTCache, RedisVL, sulci and llm-semantic-cache reused 123,
  deja 121, semanticcache's guard 54, vCache 10. QQP's look-alike questions rarely differ by a
  "not" or a number, so deja's guards have little to catch.
- **PAWS** (700 + 700 pairs where the trick pair has the same words in another order): every tool
  that only compares vectors, deja included, was wrong about half the time. Only semanticcache's
  strict guard was safe (80 reused, 0% wrong). deja with `word_order_guard` reused 545 at 16.4%
  wrong (0.94).

**Speed** (PAWS, 1,400 saved questions, each tool run alone, cutoff 0.94):

| Tool | Lookup p50 / p95 | Save p50 | Server? |
|---|---|---|---|
| semanticcache | 0.08–0.10 / 0.11–0.33 ms | 0.08 ms | no |
| **deja** | **0.12 / 0.16 ms** | **0.06 ms** | no |
| RedisVL | 0.47 / 0.86 ms | 0.37 ms | Redis |
| GPTCache | 0.71 / 1.02 ms | 0.39 ms | no |
| sulci, llm-semantic-cache | 50–130 ms | | no |

Your data will differ: run shadow mode and `deja calibrate` on your own traffic.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```

MIT licence.
