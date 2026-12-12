#!/usr/bin/env python3
"""Run-to-run spread of Distant Sunrises flight benches (tools/ds_bench.py summaries).

  python tools/ds_bench_spread.py run/ds-bench/n1 run/ds-bench/n2 run/ds-bench/n3 ...

Prints, per run and as median and spread ((max - min) / median), the out-flight chunk-to-screen
latency p50 (all columns, DS-generated `g`, vanilla-loaded `v`), new full-detail far columns per
second, and frame P99. Refuses runs whose renderer size or bench arguments differ, so a spread is
only ever measured between identical setups.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

# Arguments that may differ between runs of the same setup.
FREE_ARGS = {"label", "exe", "out", "ctl"}


def get(d: dict, *path):
    for k in path:
        d = (d or {}).get(k)
    return d


def main() -> int:
    runs = []
    for arg in sys.argv[1:]:
        s = json.loads((Path(arg) / "summary.json").read_text(encoding="utf-8"))
        runs.append(s)
    if not runs:
        print(__doc__)
        return 2
    sizes = {tuple(get(s, "renderer", "size") or ()) for s in runs}
    setups = {json.dumps({k: v for k, v in (s.get("args") or {}).items() if k not in FREE_ARGS},
                         sort_keys=True) for s in runs}
    if len(sizes) > 1 or len(setups) > 1:
        print(f"different setups, not comparable: sizes {sizes}")
        for s in runs:
            print(" ", s["label"], get(s, "renderer", "size"), {k: v for k, v in (s.get("args") or {}).items()
                                                               if k not in FREE_ARGS})
        return 1
    cols = {
        "lat_p50": ("chunks", "out", "latency_ms", "p50"),
        "lat_g_p50": ("chunks", "out", "latency_g_ms", "p50"),
        "lat_v_p50": ("chunks", "out", "latency_v_ms", "p50"),
        "lat_n": ("chunks", "out", "latency_ms", "n"),
        "full_per_s": ("chunks", "out", "far_new_full_per_s"),
        "any_per_s": ("chunks", "out", "far_new_any_per_s"),
        "out_p99": ("out", "p99"),
    }
    print("label".ljust(14) + "".join(c.rjust(11) for c in cols) + "  valid")
    for s in runs:
        row = [get(s, *p) for p in cols.values()]
        print(s["label"].ljust(14) + "".join(
            (f"{v:.1f}" if isinstance(v, float) else str(v)).rjust(11) for v in row) + f"  {s.get('valid')}")
    med, spr = [], []
    for p in cols.values():
        v = [x for x in (get(s, *p) for s in runs) if isinstance(x, (int, float))]
        if len(v) < 2:
            med.append("-")
            spr.append("-")
            continue
        m = statistics.median(v)
        med.append(f"{m:.1f}")
        spr.append(f"{(max(v) - min(v)) / m * 100:.0f}%" if m else "-")
    print("median".ljust(14) + "".join(x.rjust(11) for x in med))
    print("spread".ljust(14) + "".join(x.rjust(11) for x in spr))
    return 0


if __name__ == "__main__":
    sys.exit(main())
