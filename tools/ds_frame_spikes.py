#!/usr/bin/env python3
"""Match DS's per-frame rows (ds_bench.py --frame-log) against the spike frames of each flight.

usage: python tools/ds_frame_spikes.py run/ds-bench/<label> [--spike-ms 30]

For each phase (out, back, hold) it prints spike frames vs the rest: how many carry an arena
growth, uploads, completed meshes, a render-thread lock wait, or a long `rt.inner` hold by another
thread; how much of the spike frames' time the render-thread lock waits account for; and the sites
of the longest waits and holds. A spike is a frame over --spike-ms, or over the phase's own P99
when --spike-ms is 0.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def load(run: Path) -> tuple[list[dict], dict]:
    rows = []
    with (run / "ds-frames.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if k.endswith("_site") or k == "hold_thread":
                    continue
                r[k] = float(v) if v else 0.0
            rows.append(r)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    return rows, summary


def describe(name: str, rows: list[dict], spike_ms: float) -> dict:
    ms = [r["frame_us"] / 1000 for r in rows]
    thr = spike_ms or pct(ms, 99)
    spikes = [r for r in rows if r["frame_us"] / 1000 > thr]
    rest = [r for r in rows if r["frame_us"] / 1000 <= thr]

    def share(group: list[dict], key: str, minimum: float = 0.0) -> float:
        return sum(1 for r in group if r[key] > minimum) / len(group) if group else float("nan")

    def mean(group: list[dict], key: str) -> float:
        return statistics.fmean(r[key] for r in group) if group else float("nan")

    out = {
        "phase": name,
        "frames": len(rows),
        "spike_threshold_ms": round(thr, 2),
        "spikes": len(spikes),
        "frame_ms_p50": round(pct(ms, 50), 2),
        "frame_ms_p99": round(pct(ms, 99), 2),
        "frame_ms_max": round(max(ms), 2) if ms else None,
    }
    for key, minimum in [
        ("grow_events", 0),
        ("upload_sections", 0),
        ("meshes_done", 0),
        ("render_wait_us", 1000),
        ("hold_max_us", 5000),
    ]:
        label = {"render_wait_us": "render_wait_over_1ms", "hold_max_us": "hold_over_5ms"}.get(key, key)
        out[f"{label}_share_spike"] = round(share(spikes, key, minimum), 3)
        out[f"{label}_share_rest"] = round(share(rest, key, minimum), 3)
    for key in ["render_wait_us", "hold_max_us", "upload_quad_bytes", "flush_bytes", "grow_copy_bytes",
                "meshes_done", "upload_sections"]:
        out[f"{key}_mean_spike"] = round(mean(spikes, key), 1)
        out[f"{key}_mean_rest"] = round(mean(rest, key), 1)
    # Newer columns (absent in older logs): DS's upload/flush time on the client tick, sections the
    # upload budget left queued, and the legacy ingest backlog.
    for key in ["upload_us", "flush_us"]:
        if rows and key in rows[0]:
            out[f"{key}_mean_spike"] = round(mean(spikes, key), 1)
            out[f"{key}_mean_rest"] = round(mean(rest, key), 1)
            out[f"{key}_max"] = round(max(r[key] for r in rows), 1)
            p50_us = pct([r["frame_us"] for r in rows], 50)
            ex = sum(max(0.0, r["frame_us"] - p50_us) for r in spikes)
            out[f"spike_excess_explained_by_{key}"] = round(sum(r[key] for r in spikes) / ex, 3) if ex else None
    if rows and "upload_left" in rows[0]:
        out["upload_left_max"] = int(max(r["upload_left"] for r in rows))
        out["upload_left_end"] = int(rows[-1]["upload_left"])
    if rows and "legacy_backlog_max" in rows[0]:
        out["legacy_backlog_max"] = int(max(r["legacy_backlog_max"] for r in rows))
        out["legacy_backlog_end"] = int(rows[-1]["legacy_backlog"])
        zero = next((r["t_unix_us"] for r in rows if r["legacy_backlog"] == 0 and r["legacy_backlog_max"] == 0), None)
        out["legacy_backlog_first_zero_s"] = round((zero - rows[0]["t_unix_us"]) / 1e6, 1) if zero is not None else None
    # How much of the spike frames' excess over the median the render-thread waits explain.
    p50_us = pct([r["frame_us"] for r in rows], 50)
    excess = sum(max(0.0, r["frame_us"] - p50_us) for r in spikes)
    waited = sum(r["render_wait_us"] for r in spikes)
    out["spike_excess_explained_by_render_wait"] = round(waited / excess, 3) if excess else None
    out["top_wait_sites_spike"] = Counter(r["render_wait_site"] for r in spikes if r["render_wait_site"]).most_common(5)
    out["top_hold_sites_spike"] = Counter(r["hold_site"] for r in spikes if r["hold_site"]).most_common(5)
    out["top_hold_threads_spike"] = Counter(r["hold_thread"] for r in spikes if r["hold_thread"]).most_common(3)
    if len(rows) > 2:
        xs = [r["frame_us"] for r in rows]
        for key in ["render_wait_us", "hold_max_us", "upload_quad_bytes", "flush_bytes", "meshes_done"]:
            ys = [r[key] for r in rows]
            try:
                out[f"corr_frame_{key}"] = round(statistics.correlation(xs, ys), 3)
            except statistics.StatisticsError:
                out[f"corr_frame_{key}"] = None
    out["grow_frames"] = [
        {"t": r["t_unix_us"], "frame_ms": round(r["frame_us"] / 1000, 2), "copied": int(r["grow_copy_bytes"])}
        for r in rows if r["grow_events"]
    ]
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--spike-ms", type=float, default=30.0)
    a = p.parse_args()
    rows, summary = load(a.run)
    phases = summary.get("phase_wall") or {}
    result = []
    for name in ("fill", "out", "back", "hold"):
        if name not in phases or len(phases[name]) != 2:
            continue
        t0, t1 = (t * 1e6 for t in phases[name])
        sel = [r for r in rows if t0 <= r["t_unix_us"] <= t1]
        if sel:
            result.append(describe(name, sel, a.spike_ms))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
