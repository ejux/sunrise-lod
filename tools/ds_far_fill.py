#!/usr/bin/env python3
"""Far-ring fill timing: fly to y=300 at spawn, wait for the ring, /tp to --tp-x, then poll
`ds status` and shoot at fixed delays. Writes run/ds-shots/<label>/farfill.json.

  python tools/ds_far_fill.py --exe run/ds-bench/bin-<b>/sunrise-official.exe --label <label>
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_bench  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--exe", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--tp-x", type=int, default=100000)
    p.add_argument("--tp-z", type=int, default=0)
    p.add_argument("--mode", default="ds", help="ds, or vanilla (no DS) for A/B shots")
    p.add_argument("--y", type=int, default=300)
    p.add_argument("--watch", type=int, default=60, help="seconds to poll after the tp")
    p.add_argument("--shots", default="1,3,10,30", help="seconds after the tp")
    p.add_argument("--frame-log", action="store_true", help="a DS_FRAME_LOG row per frame (for 1%%/0.1%% lows)")
    p.add_argument("--no-poll", action="store_true", help="shots only (status chat covers the view)")
    p.add_argument("--resources", default=str(ROOT / ".local/sunrise-client/26.3"))
    p.add_argument("--ds-setting", action="append", default=[])
    p.add_argument("--pack", help="shader pack zip (copied into the run's home)")
    p.add_argument("--quick", action="store_true", help="no spawn fill wait: look, /tp, shoot (near-LOD checks)")
    p.add_argument("--no-tp", action="store_true", help="with --quick: no /tp, time from world ready (load-in check)")
    p.add_argument("--pitch", default="15")
    p.add_argument("--env", action="append", default=[], help="KEY=VALUE for the game process")
    p.add_argument("--fly-z", type=int, default=0, help="with --quick: 3 s after the tp fly this far along +z; shots count from landing")
    p.add_argument("--fly-secs", type=float, default=8)
    p.add_argument("--pre-tp", type=float, default=0, help="with --quick: seconds to wait before the tp (a profile capture starts late)")
    p.add_argument("--ctl", default=str(ROOT / "target/fast/sunrise-ctl.exe"))
    a = p.parse_args()
    out = ROOT / "run/shots" / time.strftime("%Y-%m-%d") / a.label
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ns = argparse.Namespace(
        exe=a.exe, ctl=a.ctl, resources=a.resources,
        mode=a.mode, label=a.label, out=str(out.parent), pack=a.pack, graphics=None, rd=12,
        far=128, width=1280, height=720, fullscreen=True, max_fps=144, ds_setting=a.ds_setting,
        frame_log=a.frame_log, env=a.env, seed=1234,
    )
    ds_bench.write_settings(out, ns)
    with (out / "options.txt").open("a", encoding="utf-8") as f:
        f.write('renderClouds:"false"\nchatVisibility:2\n')
    g = ds_bench.Game(ns, out)
    shots = out / "shots"
    shots.mkdir()
    rec: dict = {"label": a.label, "tp_x": a.tp_x, "polls": [], "shots": []}
    g.start()
    try:
        deadline = time.time() + 300
        while not g.sock.exists() and time.time() < deadline:
            time.sleep(1)
        g.call("wait-ready", timeout=600)
        for c in ("gamerule advance_time false", "gamerule advance_weather false", "weather clear"):
            g.call("command", c)
        g.call("time", "6000")
        def status() -> str:
            st = g.call("command", "ds status").get("chat") or ""
            return " ".join(map(str, st)) if isinstance(st, list) else str(st)

        # Spawn fill first: wait until every held tile count equals its need.
        for _ in range(0 if a.quick else 120):
            m = re.search(r"far_tiles=(\d+)/(\d+)", status())
            if m and m.group(1) == m.group(2) and int(m.group(2)) > 0:
                break
            time.sleep(2)
        if a.quick:
            g.call("command", "gamemode spectator")  # no falling after the tp
            g.call("look", "0", a.pitch)
            time.sleep(a.pre_tp)
            if not a.no_tp:
                g.call("command", f"tp @s {a.tp_x} {a.y} {a.tp_z}")
            if a.fly_z:
                time.sleep(3)
                g.call("fly", str(a.tp_x), str(a.y), "0", str(a.tp_x), str(a.y), str(a.fly_z),
                       str(a.fly_secs), a.pitch, "raw", timeout=a.fly_secs + 60)
        else:
            time.sleep(15)  # let the chat overlay fade
            g.call("command", f"tp @s {a.tp_x} {a.y} 0")
            g.call("fly", str(a.tp_x), str(a.y), "0", str(a.tp_x), str(a.y), "1", "1", a.pitch, timeout=120)
        t0 = time.time()
        rec["tp_unix"] = t0
        shot_at = sorted(float(v) for v in a.shots.split(",") if v)
        while (dt := time.time() - t0) < a.watch:
            if a.no_poll:
                st = ""
            else:
                st = status()
            m = re.search(r"far_tiles=(\S+) far_sampled=(\d+) far_ms=(\d+) .*?far_levels=(\S+)", st)
            rec["polls"].append({"t": round(dt, 2), "tiles": m and m.group(1), "sampled": m and int(m.group(2)),
                                 "levels": m and m.group(4), "raw": st[-400:]})
            while shot_at and dt >= shot_at[0]:
                n = shot_at.pop(0)
                s0 = time.time()
                g.call("screenshot", str(shots / f"tp{int(n * 1000):05d}ms.png"), timeout=60)
                rec["shots"].append({"want": n, "got": round(time.time() - t0, 2), "span": [s0, time.time()]})
            time.sleep(0.02 if a.no_poll else 0.5)
    finally:
        g.stop()
    rec["summary"] = summary(out, rec)
    (out / "farfill.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec["summary"]))
    return 0


def summary(out: Path, rec: dict) -> dict:
    """Frames from the tp on: worst, 1% low (fps over the slowest 1%), median; ring full time."""
    full = next((p["t"] for p in rec["polls"]
                 if p["tiles"] and len(set(p["tiles"].split("/"))) == 1), None)
    res: dict = {"ring_full_s": full}
    csv_path = next(out.rglob("ds-frames.csv"), None)
    if csv_path and rec.get("tp_unix"):
        import csv
        t0 = rec["tp_unix"] * 1e6
        # Frames ending during a screenshot (or just after) measure the shot, not the game.
        spans = [(a * 1e6, b * 1e6 + 2e5) for a, b in (s["span"] for s in rec["shots"])]
        with csv_path.open(encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["frame_us"] and int(r["t_unix_us"]) >= t0]
        ms = sorted((int(r["frame_us"]) / 1000 for r in rows
                     if not any(a <= int(r["t_unix_us"]) <= b for a, b in spans)), reverse=True)
        # Ring full: the last frame with tiles still missing (the gauge reads 0 once all are in).
        busy = [int(r["t_unix_us"]) for r in rows if int(r["g_ring_missing"] or 0) > 0]
        if busy:
            res["ring_full_s"] = round((busy[-1] - t0) / 1e6, 2)
        if ms:
            n = max(1, len(ms) // 100)
            res.update(frames=len(ms), worst_ms=round(ms[0], 1),
                       low1_fps=round(1000 * n / sum(ms[:n]), 1), median_ms=round(ms[len(ms) // 2], 2))
    return res


if __name__ == "__main__":
    sys.exit(main())
