"""Merge the per-tool JSON files written by run.py into one results.json and a markdown report.

    python benchmarks/report.py --runs out/ --meta meta.json --out results/

``meta.json`` maps tool -> {"site_packages_mb", "packages_installed", "python", ...} (measured
with ``du`` and ``uv pip freeze`` on each tool's environment).  Pure standard library.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ALL_TRAPS = ("negation", "entity", "number", "topic", "scope", "different")


def load_runs(folder: Path) -> list[dict]:
    runs: list[dict] = []
    for f in sorted(folder.glob("*.json")):
        runs += json.loads(f.read_text())
    return runs


def label(run: dict) -> str:
    return run["tool"] if run["variant"] in ("default",) else f"{run['tool']} ({run['variant']})"


def setting(run: dict) -> str:
    """What ``threshold`` means for this run; files from before the field existed are cosine."""
    return run.get("setting", "cosine")


def at(run: dict) -> str:
    """The setting this run used, e.g. "cos 0.94" or "delta 0.005"."""
    if setting(run) == "cosine":
        return f"cos {run['threshold']:.2f}"
    return f"{setting(run)} {run['threshold']:g}"


def matched(rows: list[dict], cap: float) -> dict | None:
    """Row with the most rephrasings reused while the overall error rate stays <= cap."""
    ok = [r for r in rows if r["error_rate"] <= cap]
    return max(ok, key=lambda r: (r["same_reused"], r["threshold"]), default=None)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def sweep_table(rows: list[dict], same_total: int, traps: list[str], trap_total: int) -> list[str]:
    name = setting(rows[0])
    head = ["thr (cos)" if name == "cosine" else name, "native", f"same reused/{same_total}",
            "same wrong", *[f"{t} r/w" for t in traps], f"traps r/w (of {trap_total})",
            "all reused", "all wrong", "error",
            "'nothing found' served"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in sorted(rows, key=lambda r: r["threshold"]):
        k = r["kinds"]
        thr = f"{r['threshold']:.2f}" if name == "cosine" else f"{r['threshold']:g}"
        cells = [thr, f"{r['native']:.4g}", str(r["same_reused"]),
                 str(r["same_wrong"]),
                 *[f"{k[t]['reused']}/{k[t]['wrong']}" for t in traps],
                 f"{r['trap_reused']}/{r['trap_wrong']}", str(r["reused"]), str(r["wrong"]),
                 pct(r["error_rate"]),
                 f"{r['nothing_found_served']} ({r['nothing_found_wrong']} wrong)"]
        out.append("| " + " | ".join(cells) + " |")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--adapters", type=Path, default=Path(__file__).parent / "adapters")
    args = p.parse_args(argv)

    runs = load_runs(args.runs)
    meta: dict[str, Any] = json.loads(args.meta.read_text())
    groups: dict[str, list[dict]] = {}
    for r in runs:
        groups.setdefault(label(r), []).append(r)

    kinds = runs[0]["kinds"]  # every run replays the same items
    same_total = kinds["same"]["n"]
    traps = [t for t in ALL_TRAPS if kinds.get(t, {}).get("n")]
    trap_total = sum(kinds[t]["n"] for t in traps)
    md = ["# Semantic cache benchmark", "",
          f"{same_total} rephrasings and {trap_total} trick questions ("
          + ", ".join(f"{t} {kinds[t]['n']}" for t in traps) + "), "
          "replayed in live order; error = contradicted / reused over every served hit.", ""]

    md += ["## Matched-error comparison (best rephrasing reuse at a given error cap)", "",
           f"| tool | cap | setting | rephrasings reused /{same_total} "
           "| all reused | error |",
           "|---|---|---|---|---|---|"]
    headline = {}
    for name, rows in groups.items():
        for cap in (0.02, 0.05):
            m = matched(rows, cap)
            headline[f"{name}@{cap}"] = None if m is None else {
                "setting": setting(m), "threshold": m["threshold"], "same_reused": m["same_reused"],
                "reused": m["reused"], "error_rate": m["error_rate"]}
            md.append(f"| {name} | <= {cap:.0%} | " + (
                "none in sweep | 0 | 0 | -" if m is None else
                f"{at(m)} | {m['same_reused']} ({pct(m['same_reused'] / same_total)})"
                f" | {m['reused']} | {pct(m['error_rate'])}") + " |")
    md.append("")

    md += ["## Latency, size, setup", "",
           "Latency is from the cos 0.94 run; tools with another setting show the one used.", "",
           "| tool | measured at | lookup p50 ms | lookup p95 ms | insert p50 ms "
           "| site-packages MB | packages | adapter lines | python |", "|" + "---|" * 9]
    for name, rows in groups.items():
        r = next((x for x in rows
                  if setting(x) == "cosine" and abs(x["threshold"] - 0.94) < 1e-9), rows[0])
        tool = rows[0]["tool"]
        mt = meta.get(tool, {})
        adapter = args.adapters / f"{tool}.py"
        loc = "?"
        if adapter.exists():
            loc = sum(1 for ln in adapter.read_text().splitlines() if ln.strip())
        md.append(f"| {name} | {at(r)} | {r['lookup_ms_p50']:.2f} | {r['lookup_ms_p95']:.2f} | "
                  f"{r['insert_ms_p50']:.2f} | {mt.get('site_packages_mb', '?')} | "
                  f"{mt.get('packages_installed', '?')} | {loc} | {mt.get('python', '?')} |")
    md.append("")

    for name, rows in groups.items():
        md += [f"## Sweep: {name}", "", *sweep_table(rows, same_total, traps, trap_total), ""]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(
        {"runs": runs, "matched": headline, "meta": meta}, indent=1))
    (args.out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
