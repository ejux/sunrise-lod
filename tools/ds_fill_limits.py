"""Fill-limit counters per phase (docs/ds-fill-recon.md, "What limits full detail in flight").

Usage: python tools/ds_fill_limits.py <label>
"""

import csv
import json
import sys


def main():
    label = sys.argv[1]
    base = f"run/ds-bench/{label}"
    s = json.load(open(f"{base}/summary.json"))
    rows = list(csv.DictReader(open(f"{base}/ds-frames.csv")))
    ph = s["phase_wall"]
    f = lambda r, c: float(r.get(c) or 0)
    for name in ("fill", "out", "back", "hold"):
        a, b = ph[name]
        sel = [r for r in rows if a <= int(r["t_unix_us"]) / 1e6 <= b]
        d = b - a
        tot = lambda c: sum(f(r, c) for r in sel)
        ticks = max(tot("server_ticks"), 1)
        workers = max((f(r, "g_gen_workers") for r in sel), default=1) or 1
        at_cap = sum(1 for r in sel if f(r, "legacy_backlog") >= 512) / max(len(sel), 1)
        print(f"== {name} ({d:.0f}s, {len(sel)} frames, {ticks / d:.1f} server ticks/s)")
        print(
            f"  legacy backlog at cap {at_cap:.0%} of frames; budget used {tot('legacy_spent_us') / ticks:.0f} us/tick of 4000;"
            f" passes over budget {tot('legacy_over_cap') / d:.1f}/s"
        )
        print(
            f"  gen workers {workers:.0f}, busy {tot('gen_busy_us') / 1e6 / d / workers:.0%};"
            f" in flight mean {tot('g_gen_in_flight') / max(len(sel), 1):.0f}"
            f"; distant skipped (no server time) {tot('distant_no_time') / ticks:.0%} of ticks"
        )
        print(
            f"  gen jobs done/s d0 {tot('gen_done_d0') / d:.1f} (x16 chunks = {16 * tot('gen_done_d0') / d:.0f})"
            f" coarse {tot('gen_done_coarse') / d:.1f}"
        )
        if tot("gen_busy_d0_us") or tot("actor_iters"):
            d0 = tot("gen_busy_d0_us") / 1e3
            co = (tot("gen_busy_us") - tot("gen_busy_d0_us")) / 1e3
            n0, nc = max(tot("gen_done_d0"), 1), max(tot("gen_done_coarse"), 1)
            print(
                f"  gen time: d0 {d0 / 1e3 / d:.2f} worker-s/s ({d0 / n0:.0f} ms/job),"
                f" coarse {co / 1e3 / d:.2f} worker-s/s ({co / nc:.0f} ms/job)"
            )
            it = max(tot("actor_iters"), 1)
            ph_ = {k: tot(f"actor_{k}_us") / 1e6 / d for k in ("chunks", "grids", "propagate", "mesh")}
            print(
                f"  actor: {it / d:.0f} iterations/s, busy s/s "
                + "  ".join(f"{k} {v:.2f}" for k, v in ph_.items())
                + f"  (total {sum(ph_.values()):.2f}; {sum(ph_.values()) * 1e3 * d / it:.1f} ms/iteration)"
            )
        print(
            f"  octree chunks/s: loaded {tot('oct_loaded') / d:.0f}  saved {tot('oct_saved') / d:.0f}"
            f"  generated {tot('oct_generated') / d:.0f}  dropped {tot('oct_dropped') / d:.1f}"
        )
        if name in ("out", "back", "hold") and sel:
            ft = sorted(f(r, "frame_us") for r in sel)
            p99 = ft[int(0.99 * (len(ft) - 1))]
            hi = [r for r in sel if f(r, "frame_us") >= p99]
            lo = [r for r in sel if f(r, "frame_us") < p99]
            cols = ("upload_sections", "upload_quad_bytes", "flush_bytes", "table_bytes", "upload_us", "flush_us")
            m = lambda rs, c: sum(f(r, c) for r in rs) / max(len(rs), 1)
            share = lambda rs: sum(1 for r in rs if f(r, "upload_sections") > 0) / max(len(rs), 1)
            print(f"  frames >= P99 ({p99 / 1000:.2f} ms, n={len(hi)}) vs the rest, means:")
            for c in cols:
                print(f"    {c:18s} {m(hi, c):12.0f}  vs {m(lo, c):10.0f}")
            print(f"    frames with any upload: {share(hi):.0%} vs {share(lo):.0%}")


if __name__ == "__main__":
    main()
