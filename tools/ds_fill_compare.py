"""Compare fill runs on the recon metrics (docs/ds-fill-recon.md).

Usage: python tools/ds_fill_compare.py recon fix4 ...

Per run: full-detail chunk columns/s and resident at the end of each phase, any-detail coverage at
the far end, seconds from the start of the return flight until any-detail coverage gets back to
95 % of the post-fill level ("never" if it doesn't), mesh queue mean/max, mesher queue mean/max,
generation jobs per second and flight P99.
"""

import csv
import json
import sys


def load(label):
    base = f"run/ds-bench/{label}"
    s = json.load(open(f"{base}/summary.json"))
    rows = list(csv.DictReader(open(f"{base}/ds-frames.csv")))
    return s, rows


def in_phase(rows, a, b):
    return [r for r in rows if a <= int(r["t_unix_us"]) / 1e6 <= b]


def mean_max(sel, col):
    if not sel or col not in sel[0]:
        return "n/a"
    v = [float(r[col]) for r in sel]
    return f"{sum(v) / len(v):.0f}/{max(v):.0f}"


def rate(sel, col, secs):
    if not sel or col not in sel[0]:
        return float("nan")
    return sum(float(r[col]) for r in sel) / secs


def main():
    for label in sys.argv[1:]:
        s, rows = load(label)
        ph = s["phase_wall"]
        ch = s["chunks"]
        target = 0.95 * ch["fill"]["resident_end"]
        back_start = ph["back"][0]
        recover = "never"
        for r in rows:
            t = int(r["t_unix_us"]) / 1e6
            if t >= back_start and float(r["chunks_resident"]) >= target:
                recover = f"{t - back_start:.0f}s"
                break
        print(f"== {label} ({s['renderer'].get('size')}) valid={s['valid']}")
        print(
            f"  full detail/s: out {ch['out']['loaded_full_per_s']}  back {ch['back']['loaded_full_per_s']}"
            f"  hold {ch['hold']['loaded_full_per_s']}"
        )
        print(
            f"  far end (end of out): any {ch['out']['resident_end']}  full {ch['out']['resident_full_end']};"
            f"  after fill: any {ch['fill']['resident_end']}  full {ch['fill']['resident_full_end']};"
            f"  end of hold: any {ch['hold']['resident_end']}  full {ch['hold']['resident_full_end']}"
        )
        print(f"  recover to 95% of fill coverage after back start: {recover}")
        for name in ("fill", "out", "back", "hold"):
            a, b = ph[name]
            sel = in_phase(rows, a, b)
            d = b - a
            print(
                f"  {name:5s} p99 {s[name].get('p99', float('nan')):6.2f}  dirty {mean_max(sel, 'g_mesh_dirty'):>12s}"
                f"  mesher {mean_max(sel, 'g_mesh_pending'):>8s}"
                f"  gen d0/coarse {rate(sel, 'gen_enq_d0', d):5.1f}/{rate(sel, 'gen_enq_coarse', d):5.1f}"
                f"  up d0/coarse {rate(sel, 'up_d0', d):5.0f}/{rate(sel, 'up_coarse', d):5.0f}"
                f"  meshes/s {rate(sel, 'meshes_done', d):5.0f}"
                f"  mesher busy s/s {rate(sel, 'mesher_busy_us', d) / 1e6:4.2f}"
                f"  cancelled/s {rate(sel, 'mesh_cancelled', d):5.0f}"
                f"  nb skipped/s {rate(sel, 'neighbour_skipped', d):5.0f}"
                f"  uploads/s {rate(sel, 'up_d0', d) + rate(sel, 'up_coarse', d):5.0f}"
            )


if __name__ == "__main__":
    main()
