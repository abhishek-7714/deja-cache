# Semantic-cache benchmark

Compares deja with other open-source semantic caches on one question: how many rephrasings of an
earlier question can be answered from the cache, and how often is a served answer contradicted
by a fresh search ("trick questions" that look similar but ask something different make this hard).
No network and no model is used: every tool is fed the same precomputed, unit-length vectors.

## Data (not in this repo)

Two JSONL files, passed with `--variants` and `--results`:

* variants: one row per variant `{base_id, id, query, label, trap, ...}`. `label` is `"same"` (a
  rephrasing) or `"near"` (a trick question); `trap` is one of `negation entity number topic
  scope` for `near` rows.
* results: one row per base question and variant `{id, query, top: [[chat_id, score], ...],
  answered: bool, vector: [floats]}`, the fresh search result and the question's embedding.

The value cached per question is the list of chat ids if `answered`, else `[]` ("nothing found").

## Protocol

Replay order: every base question (sorted by id), then every variant in file order. For each item:
look it up with its vector; on a hit grade the served value against the item's own fresh value
(`in_fresh_top3`: both empty, or the served top chat is in the fresh top 3); on a miss insert it.
"Nothing found" values are inserted for every tool (deja excludes them from meaning matches by
design). Metrics: rephrasings and trick questions reused and contradicted (per trap type), overall
error = contradicted / reused, lookup latency (p50/p95) and insert latency (p50).

Thresholds are swept over equivalent cosine values 0.86 ... 0.98; each adapter converts to its
tool's units (e.g. GPTCache: `t = (1 + cos) / 2`). `run.py` checks every conversion first with a
two-vector test (cos 0.93 must hit at 0.92 and miss at 0.94).

## Running

One virtualenv per tool (see `requirements-<tool>.txt`), then, inside that tool's environment:

    python benchmarks/run.py --tool deja --variants variants.jsonl --results variant-results.jsonl --out out/
    python benchmarks/report.py --runs out/ --meta meta.json --out results/

Tools (`--tool`): `deja`, `semanticcache`, `gptcache`, `llm_semantic_cache` (put its clone on
`PYTHONPATH`; needs Python 3.11+), `sulci`. `meta.json` holds the measured environment size and
package counts per tool. `report.py` writes `results.json` and `results.md` (matched-error table,
latency and size, full sweep per tool). Add a tool by writing `adapters/<tool>.py` (see
`adapters/__init__.py` for the interface).

`run.py` blocks sockets, so a tool that tries to reach the network fails loudly. The data is
private: keep it out of this repo and share only the aggregate numbers.
