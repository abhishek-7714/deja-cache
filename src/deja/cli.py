"""Command line: ``deja stats|inspect|clear <cache.db>``."""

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
                       ("clear", "delete every entry")):
        s = sub.add_parser(name, help=text)
        s.add_argument("path", type=Path)
        if name == "inspect":
            s.add_argument("--limit", type=int, default=20)
        if name == "stats":
            s.add_argument("--json", action="store_true")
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


if __name__ == "__main__":
    raise SystemExit(main())
