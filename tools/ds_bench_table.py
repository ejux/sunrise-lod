#!/usr/bin/env python3
"""Markdown rows for docs/ds-bench.md from tools/ds_bench.py runs.

  python tools/ds_bench_table.py old-lod base trace ...   # labels under run/ds-bench/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "run" / "ds-bench"


def f(v, digits=1, unit=""):
    return "–" if v is None else f"{v:.{digits}f}{unit}"


def row(label: str) -> str:
    s = json.loads((RUNS / label / "summary.json").read_text(encoding="utf-8"))
    fill = s.get("fill") or {}
    settle = f(fill.get("settle"), 0, " s") if not fill.get("capped") else ">600 s"
    fill_s = f"{f(fill.get('first'), 1)} / {f(fill.get('t50'), 0)} / {f(fill.get('t90'), 0)} / {settle}"

    def ph(name):
        p = s.get(name) or {}
        return f"{f(p.get('p50'), 2)} / {f(p.get('p99'), 2)}"

    def gpu(name):
        return f(((s.get(name) or {}).get("gpu_p50")), 2)

    rss = s.get("peak_rss_mb")
    rss_s = "–" if rss is None else f"{rss:,.0f} MB"
    return (
        f"| `{label}`{' (INVALID: ' + (s['refused'][0][:60] if s.get('refused') else 'no compute dispatches') + ')' if s.get('valid') is False else ''} | {fill_s} | {ph('out')} | {ph('back')} | {ph('hold')} "
        f"| {gpu('out')} / {gpu('hold')} | {rss_s} |"
    )


HEADER = (
    "| Run | Spawn fill first / t50 / t90 / settle (s) | Out-flight frame P50 / P99 (ms) "
    "| Back-flight frame P50 / P99 (ms) | Hold frame P50 / P99 (ms) | GPU P50 out / hold (ms) "
    "| Peak RSS |\n|---|---|---|---|---|---|---|"
)


def main() -> int:
    print(HEADER)
    for label in sys.argv[1:]:
        print(row(label))
    return 0


if __name__ == "__main__":
    sys.exit(main())
