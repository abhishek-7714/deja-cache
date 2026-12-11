"""Command line: ``deja stats|inspect|calibrate|clear <cache.db>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from deja.cache import Cache


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="deja", description="Inspect a deja cache file.")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, text in (("stats", "hits, misses, time saved"), ("inspect", "most-used entries"),
                       ("calibrate", "suggest a meaning-match threshold from shadow mode"),
                       ("clear", "delete every entry")):
        s = sub.add_parser(name, help=text)
        s.add_argument("path", type=Path)
        if name == "inspect":
            s.add_argument("--limit", type=int, default=20)
        if name in ("stats", "calibrate"):
            s.add_argument("--json", action="store_true")
        if name == "calibrate":
            s.add_argument("--max-wrong", type=float, default=0.01,
                           help="highest share of wrong reuses you accept (default 0.01 = 1%%)")
            s.add_argument("--confidence", type=float, default=0.95,
                           help="how sure the suggestion must be (default 0.95)")
            s.add_argument("--model", help="embedding model (default: the most recent one)")
    args = p.parse_args(argv)
    if not args.path.exists():
        print(f"no cache file at {args.path}", file=sys.stderr)
        return 1
    with Cache(str(args.path)) as cache:
        if args.cmd == "stats":
            s = cache.stats()
            if args.json:
                print(json.dumps(s, indent=2))
            else:
                print(f"hits {s['hits']} · misses {s['misses']} · hit rate {s['hit_rate']:.0%}"
                      f" · time saved {s['saved_seconds']:.1f} s")
                print(f"embeddings reused {s['embedding_hits']} times"
                      f" · {s['embedding_misses']} computed")
                print(f"{s['results']} results · {s['embeddings']} embeddings"
                      f" · data generation {s['generation']}")
                print(f"meaning matches: {s['semantic_hits']} reused · {s['vectors']} questions "
                      f"indexed · {s['shadow_observations']} shadow observations")
                if s["rewordings_kept"] or s["reword_errors"]:
                    print(f"rewordings: {s['rewordings_kept']} stored · "
                          f"{s['rewordings_dropped']} dropped by guards · "
                          f"{s['reword_errors']} errors")
        elif args.cmd == "calibrate":
            return _calibrate(cache, args)
        elif args.cmd == "inspect":
            rows = cache.store.query(
                "SELECT kind, hits, negative, cost_ms, query FROM entries "
                "ORDER BY hits DESC, last_used DESC LIMIT ?", (args.limit,))
            for kind, hits, negative, cost, query in rows:
                tag = " (nothing found)" if negative else ""
                cost_s = f"{cost:.0f} ms" if cost else "-"
                print(f"{kind:9} {hits:>4} hits  {cost_s:>8}  {query[:70]}{tag}")
        elif args.cmd == "clear":
            print(f"removed {cache.clear()} entries")
    return 0


def _calibrate(cache: Cache, args: argparse.Namespace) -> int:
    models = [m for (m,) in cache.store.query(
        "SELECT model FROM shadow_log GROUP BY model ORDER BY MAX(id) DESC")]
    model = args.model or (models[0] if models else None)
    report = cache.calibrate(max_wrong=args.max_wrong, confidence=args.confidence, model=model)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    if len(models) > 1 and not args.model:
        print(f"note: log has several models ({', '.join(models)}); showing {model}")
    print(f"model {model} · {report['observations']} questions observed in shadow mode · "
          f"limit {report['max_wrong']:.1%} wrong, {report['confidence']:.0%} sure\n")
    print("setting | would reuse   | wrong       | cautious wrong")
    for r in report["rows"]:
        mark = "  <- suggested" if r["threshold"] == report["suggested"] else ""
        print(f"  {r['threshold']:.2f}  | {r['reused']:>5} {r['reuse_rate']:>6.1%} | "
              f"{r['wrong']:>4} {r['wrong_rate']:>5.1%} | {r['cautious_wrong_rate']:>6.1%}{mark}")
    print()
    if report["suggested"] is None:
        print(f"no suggestion: {report['reason']}")
    else:
        print(f"suggested threshold: {report['suggested']}  (lowest setting whose cautious "
              f"error estimate is within {report['max_wrong']:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
