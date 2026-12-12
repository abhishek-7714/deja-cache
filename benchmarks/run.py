"""Replay a rephrasing / trick-question test set through one semantic cache and sweep its threshold.

Usage (run inside the tool's own virtualenv):

    python benchmarks/run.py --tool deja --variants variants.jsonl --results variant-results.jsonl \
        --out out/

Protocol (identical for every tool): all base questions first (sorted by id), then every variant
in file order, like live traffic.  For each item: look it up with its precomputed vector; on a
hit, grade the served value against that item's own fresh value; on a miss, insert it.
No network is used: the runner blocks sockets, and every tool is fed the precomputed vectors.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import socket
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

COSINE_SWEEP = (0.86, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98)
# "different": a labelled non-duplicate from a public pair dataset (QQP, PAWS), no trap type.
TRAPS = ("negation", "entity", "number", "topic", "scope", "different")
KINDS = ("base", "same", *TRAPS)


@dataclass
class Item:
    """One question to replay."""

    id: str
    kind: str  # "base", "same" (a rephrasing) or the trap type of a "near" variant
    query: str
    vector: np.ndarray  # float32, unit length
    fresh: list[str]  # chat ids the fresh search returned ([] = nothing found)


def in_fresh_top3(cached: list, fresh: list) -> bool:
    """Reuse is fine unless the fresh search contradicts it: both found nothing, or the cached
    top chat is among the fresh top 3 (the search itself wobbles between wordings)."""
    if not cached or not fresh:
        return cached == fresh
    return cached[0] in fresh[:3]


def value_of(row: dict) -> list[str]:
    """What gets cached, reduced to chat ids: [] when the search found nothing."""
    return [cid for cid, _ in row["top"]] if row["answered"] and row["top"] else []


def load_items(variants_path: Path, results_path: Path) -> list[Item]:
    """Replay order: every base question (sorted by id), then the variants in file order."""
    variants = [json.loads(x) for x in variants_path.read_text().splitlines() if x.strip()]
    results = {r["id"]: r for r in (json.loads(x) for x in results_path.read_text().splitlines()
                                    if x.strip())}

    def make(item_id: str, kind: str) -> Item:
        row = results[item_id]
        vec = np.asarray(row["vector"], dtype=np.float64)
        vec = (vec / np.linalg.norm(vec)).astype(np.float32)  # unit length for every tool
        return Item(item_id, kind, row["query"], vec, value_of(row))

    bases = sorted({v["base_id"] for v in variants if v["base_id"] in results})
    items = [make(b, "base") for b in bases]
    items += [make(v["id"], "same" if v["label"] == "same" else v["trap"])
              for v in variants if v["id"] in results]
    return items


def percentile(values: list[float], q: float) -> float:
    """q in 0..100, nearest-rank (no interpolation)."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q / 100 * len(ordered)) - 1))]


def replay(cache: Any, items: list[Item], needs_fresh: bool = False) -> dict[str, Any]:
    """Run the protocol against ``cache`` (lookup/insert interface) and return aggregate numbers.
    ``needs_fresh``: the tool calls the backend itself on some lookups (vCache explores), so it is
    handed the fresh value that call would return; serving it is a miss, not a hit."""
    stats = {k: {"n": 0, "reused": 0, "wrong": 0} for k in KINDS}
    lookup_ms: list[float] = []
    insert_ms: list[float] = []
    nothing_served = nothing_wrong = 0
    for it in items:
        t0 = time.perf_counter()
        served = (cache.lookup(it.query, it.vector, it.fresh) if needs_fresh
                  else cache.lookup(it.query, it.vector))
        lookup_ms.append((time.perf_counter() - t0) * 1000)
        s = stats[it.kind]
        s["n"] += 1
        if served is not None:
            s["reused"] += 1
            bad = not in_fresh_top3(served, it.fresh)
            s["wrong"] += bad
            if not served:  # served "nothing found"
                nothing_served += 1
                nothing_wrong += bad
            continue
        t0 = time.perf_counter()
        # Nothing-found values are inserted too: the protocol leaves exclusion to the tool.
        cache.insert(it.query, it.fresh, it.vector)
        insert_ms.append((time.perf_counter() - t0) * 1000)
    reused = sum(s["reused"] for s in stats.values())
    wrong = sum(s["wrong"] for s in stats.values())
    return {
        "kinds": stats,
        "reused": reused,
        "wrong": wrong,
        "error_rate": wrong / reused if reused else 0.0,
        "same_reused": stats["same"]["reused"],
        "same_wrong": stats["same"]["wrong"],
        "trap_reused": sum(stats[t]["reused"] for t in TRAPS),
        "trap_wrong": sum(stats[t]["wrong"] for t in TRAPS),
        "nothing_found_served": nothing_served,
        "nothing_found_wrong": nothing_wrong,
        "lookup_ms_p50": statistics.median(lookup_ms),
        "lookup_ms_p95": percentile(lookup_ms, 95),
        "insert_ms_p50": statistics.median(insert_ms) if insert_ms else float("nan"),
        "inserts": len(insert_ms),
    }


LOOPBACK = ("127.0.0.1", "::1", "localhost")


def block_network() -> None:
    """Make any attempt to reach another machine fail loudly (the run must be offline).
    Loopback stays open, for tools that need a local server (RedisVL -> Redis on localhost)."""
    connect, connect_ex, getaddrinfo = (socket.socket.connect, socket.socket.connect_ex,
                                        socket.getaddrinfo)

    def local(address: Any) -> bool:
        return isinstance(address, str) or (isinstance(address, tuple) and address[0] in LOOPBACK)

    def guard(real: Any) -> Any:
        def call(self: Any, address: Any) -> Any:
            if not local(address):
                raise RuntimeError(f"network access is disabled in this benchmark: {address}")
            return real(self, address)
        return call

    def resolve(host: Any, *a: Any, **k: Any) -> Any:
        if host not in LOOPBACK:
            raise RuntimeError(f"network access is disabled in this benchmark: {host}")
        return getaddrinfo(host, *a, **k)

    socket.socket.connect = guard(connect)  # type: ignore[method-assign]
    socket.socket.connect_ex = guard(connect_ex)  # type: ignore[method-assign]
    socket.getaddrinfo = resolve  # type: ignore[assignment]


def self_test(adapter: Any, options: dict) -> list[str]:
    """Two-vector check that the cosine -> native threshold conversion is right: a pair with
    cosine 0.93 must hit at 0.92 and miss at 0.94.  Returns a list of problems (empty = ok)."""
    a = np.zeros(int(os.environ.get("BENCH_DIM", "1024")), dtype=np.float32)
    b = a.copy()
    a[0] = 1.0
    b[0], b[1] = 0.93, float(np.sqrt(1 - 0.93**2))
    problems = []
    for thr, expect_hit in ((0.92, True), (0.94, False)):
        with tempfile.TemporaryDirectory() as tmp:
            cache = adapter.make(thr, workdir=tmp, **options)
            cache.insert("how do I reset my password", ["x"], a)
            hit = cache.lookup("how can I reset my password", b) is not None
            getattr(cache, "close", lambda: None)()
        if hit != expect_hit:
            problems.append(f"cos 0.93 at threshold {thr}: hit={hit}, expected {expect_hit}")
    return problems


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tool", required=True, help="adapter name (file in benchmarks/adapters)")
    p.add_argument("--variants", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="folder for <tool>.json")
    p.add_argument("--thresholds", type=float, nargs="*", default=None,
                   help="override the sweep (cosine values, or the adapter's own SWEEP)")
    p.add_argument("--self-test-only", action="store_true")
    args = p.parse_args(argv)

    items = [] if args.self_test_only else load_items(args.variants, args.results)
    if items:  # adapters size their indexes from this (e.g. 384 for bge-small, 1024 for voyage-4)
        os.environ["BENCH_DIM"] = str(len(items[0].vector))
    block_network()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    adapter = importlib.import_module(f"adapters.{args.tool}")
    sweep = tuple(args.thresholds) if args.thresholds else getattr(adapter, "SWEEP", COSINE_SWEEP)
    setting = getattr(adapter, "SETTING", "cosine")  # what ``threshold`` means in the results

    failed = False
    for name, options in adapter.VARIANTS.items():
        problems = self_test(adapter, options) if getattr(adapter, "CHECK_UNITS", True) else []
        print(f"[{args.tool}/{name}] unit self-test: {problems if problems else 'ok'}",
              flush=True)
        failed = failed or bool(problems)
    if failed:  # a wrong threshold conversion would make every number below meaningless
        print(f"[{args.tool}] unit self-test failed: no sweep run, no results written",
              file=sys.stderr, flush=True)
        return 1
    if args.self_test_only:
        return 0

    print(f"{len(items)} items ({sum(i.kind == 'base' for i in items)} base)", flush=True)
    runs = []
    for name, options in adapter.VARIANTS.items():
        for thr in sweep:
            with tempfile.TemporaryDirectory() as tmp:
                cache = adapter.make(thr, workdir=tmp, **options)
                res = replay(cache, items, getattr(adapter, "NEEDS_FRESH", False))
                getattr(cache, "close", lambda: None)()
            res.update(tool=args.tool, variant=name, setting=setting, threshold=thr,
                       native=getattr(adapter, "native", lambda t: t)(thr))
            runs.append(res)
            print(f"[{args.tool}/{name}] thr={thr}: reused {res['reused']} "
                  f"(same {res['same_reused']}) wrong {res['wrong']} "
                  f"err {res['error_rate']:.1%} lookup p50 {res['lookup_ms_p50']:.2f} ms",
                  flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.tool}.json").write_text(json.dumps(runs, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
