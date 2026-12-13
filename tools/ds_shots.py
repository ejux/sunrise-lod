#!/usr/bin/env python3
"""Screenshots of Distant Sunrises from fixed viewpoints after a spawn fill, for A/B visual checks.

One cold game (seed 1234, RD 12, far 128 unless --far): fill for --fill seconds at y=160, then shots
looking down from high up (ocean holes, missing water) and along the vanilla/LOD boundary. Shots go
to run/ds-shots/<label>/shots/; the log is scanned for errors. Judging the shots is manual.

  python tools/ds_shots.py --exe run/ds-bench/bin-<b>/sunrise-official.exe --label <label> [--pack ZIP]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_bench  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# (name, y, pitch, yaw or None): pitch 90 looks straight down.
VIEWS = [
    ("01-horizon-y160", 160, 5, None),
    ("02-boundary-y160", 160, 25, None),
    ("03-down-y300", 300, 70, None),
    ("04-down-y600", 600, 80, None),
    ("05-down-y2000", 2000, 85, None),
    ("06-oblique-y600", 600, 35, None),
    ("07-sea-level-y70", 70, 3, None),
    ("08-down-y1000", 1000, 89, None),
    # Vanilla/LOD water seam and open section edges, seen from just above the sea and from a hill.
    ("09-sea-level-y64", 64, 8, None),
    ("10-edge-y100", 100, 14, None),
]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exe", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--pack")
    p.add_argument("--graphics", action="append")
    p.add_argument("--fill", type=int, default=150)
    p.add_argument("--far", type=int, default=128)
    p.add_argument("--settle", type=int, default=12, help="seconds after each move before the shot")
    p.add_argument("--ds-setting", action="append", default=[])
    p.add_argument("--resources", default=str(ROOT / ".local/sunrise-client/26.3"))
    p.add_argument("--view", action="append", default=[],
                   help="name:y:pitch[:dz[:dx]], repeatable; replaces the default views (dz: blocks along +z; dx: x of the view direction, z being 1)")
    a = p.parse_args()
    views = [(f[0], int(f[1]), int(f[2]), int(f[3]) if len(f) > 3 else None, float(f[4]) if len(f) > 4 else 0.0)
             for f in (v.split(":") for v in a.view)] or [v + (0.0,) for v in VIEWS]
    out = ROOT / "run/shots" / time.strftime("%Y-%m-%d") / a.label
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ns = argparse.Namespace(
        exe=a.exe, ctl=str(ROOT / "target/fast/sunrise-ctl.exe"), resources=a.resources,
        mode="ds", label=a.label, out=str(out.parent), pack=a.pack, graphics=a.graphics, rd=12,
        far=a.far, width=1280, height=720, fullscreen=True, max_fps=144, ds_setting=a.ds_setting,
        frame_log=False, env=[], seed=1234,
    )
    ds_bench.write_settings(out, ns)
    # Clouds off: from high up they look like sky-coloured holes in the terrain.
    with (out / "options.txt").open("a", encoding="utf-8") as f:
        f.write('renderClouds:"false"\nchatVisibility:2\n')
    g = ds_bench.Game(ns, out)
    shots = out / "shots"
    shots.mkdir()
    record: dict = {"label": a.label, "exe": a.exe, "pack": a.pack, "steps": []}
    g.start()
    try:
        deadline = time.time() + 300
        while not g.sock.exists() and time.time() < deadline:
            time.sleep(1)
        g.call("wait-ready", timeout=600)
        for c in ("gamerule advance_time false", "gamerule advance_weather false", "weather clear"):
            g.call("command", c)
        g.call("time", "6000")
        st = g.call("state")
        pos = (st.get("player") or {}).get("pos") or [0, 0, 0]
        x, z = round(pos[0]), round(pos[2])

        def hold(y: int, pitch: int, dz: int = 0, dx: float = 0.0) -> None:
            zz = z + dz
            g.call("fly", str(x), str(y), str(zz), str(x + dx), str(y), str(zz + 1), "1", str(pitch), timeout=120)

        hold(160, 0)
        time.sleep(a.fill)
        for name, y, pitch, dz, dx in views:
            hold(y, pitch, dz or 0, dx)
            time.sleep(a.settle)
            g.call("screenshot", str(shots / f"{name}.png"), timeout=60)
            record["steps"].append({"name": name, "y": y, "pitch": pitch})
    finally:
        g.stop()
    log = out / "logs" / "latest.log"
    if log.exists():
        record["log_errors"] = [
            line.strip() for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
            if "ERROR" in line or "panicked" in line
        ][:40]
    (out / "shots.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({"label": a.label, "shots": len(record["steps"]),
                      "log_errors": len(record.get("log_errors", []))}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
