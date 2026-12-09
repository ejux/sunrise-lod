#!/usr/bin/env python3
"""Visual checks of Distant Sunrises under a shader pack (or none): one cold game per setup.

Shots (PNG, in run/ds-fluxy/<label>/shots/): the horizon and the vanilla/LOD boundary from y=160,
the sea surface near sea level, a low sun for shadows, after a 1,000-block flight (no far terrain
vanishing), after a window resize, and after F3+T (resource reload). `/ds status` is kept after
every step (pack binding, arena), and the log is scanned for errors. Judging the shots is manual.

Setups (see docs/ds-log.md):
  --label nopack
  --label fluxy   --pack <Fluxy zip>                      (dh_terrain / dh_water / dh_shadow)
  --label nodh    --pack <Fluxy zip> --strip-dh           (a copy without its dh_ programs)
  --label oit     --graphics improvedTransparency:true
The user's pack file is only ever copied, never changed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_bench  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def strip_dh(src: Path, dst: Path) -> None:
    """Copy a pack zip without any `dh_*` program files."""
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if Path(item.filename).name.startswith("dh_"):
                continue
            zout.writestr(item, zin.read(item.filename))


def resize_window(pid: int, w: int, h: int) -> str:
    ps = f"""
Add-Type @'
using System; using System.Runtime.InteropServices;
public class W {{ [DllImport("user32.dll")] public static extern bool MoveWindow(IntPtr h,int x,int y,int w,int ht,bool r); }}
'@
$p = Get-Process -Id {pid}
[W]::MoveWindow($p.MainWindowHandle, 60, 60, {w}, {h}, $true)
"""
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exe", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--pack")
    p.add_argument("--strip-dh", action="store_true")
    p.add_argument("--graphics", action="append")
    p.add_argument("--fill", type=int, default=240, help="seconds to let the spawn fill run")
    p.add_argument("--resources", default=str(ROOT / "run/res-fresh"))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fullscreen", action="store_true",
                   help="borderless fullscreen; the resize step then toggles F11 (windowed and back)")
    a = p.parse_args()
    out = ROOT / "run/ds-fluxy" / a.label
    if out.exists():
        import shutil
        shutil.rmtree(out)
    out.mkdir(parents=True)
    pack = a.pack
    if pack and a.strip_dh:
        stripped = out.parent / f"{Path(pack).stem}-nodh.zip"
        strip_dh(Path(pack), stripped)
        pack = str(stripped)
    ns = argparse.Namespace(
        exe=a.exe, ctl=str(ROOT / "run/native-g0/sunrise-ctl.exe"), resources=a.resources,
        mode="ds", label=a.label, out=str(out.parent), pack=pack, graphics=a.graphics, rd=12, far=128,
        width=a.width, height=a.height, fullscreen=a.fullscreen,
    )
    ds_bench.write_settings(out, ns)
    g = ds_bench.Game(ns, out)
    shots = out / "shots"
    shots.mkdir()
    record: dict = {"label": a.label, "pack": pack, "graphics": a.graphics, "steps": []}

    def step(name: str) -> None:
        st = g.call("command", "ds status").get("chat")
        g.call("screenshot", str(shots / f"{name}.png"), timeout=60)
        record["steps"].append({"name": name, "t": time.time(), "status": st})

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
        hold = lambda y, pitch, secs="1": g.call(  # noqa: E731
            "fly", str(x), str(y), str(z), str(x), str(y), str(z + 1), secs, str(pitch), timeout=120)
        hold(160, 0)
        time.sleep(a.fill)
        step("01-horizon-y160")
        hold(160, 20)
        step("02-boundary-pitch20")
        g.call("look", "90", "10")
        step("03-boundary-side")
        hold(72, 5)
        time.sleep(5)
        step("04-sea-level")
        g.call("time", "12500")
        time.sleep(3)
        hold(160, 10)
        step("05-low-sun-shadows")
        g.call("time", "6000")
        g.call("fly", str(x), "160", str(z), str(x), "160", str(z + 1000), "40", "0", timeout=200)
        step("06-after-flight-1000")
        g.call("fly", str(x), "160", str(z + 1000), str(x), "160", str(z), "40", "0", timeout=200)
        step("07-back-at-spawn")
        size = lambda: (g.call("status").get("renderer") or {}).get("size")  # noqa: E731
        record["size_before_resize"] = size()
        if a.fullscreen:
            # A borderless window can't be moved/resized; leaving fullscreen and coming back is
            # the resize a player makes, and it rebuilds the swapchain twice.
            g.call("key", "f11", "tap")
            time.sleep(5)
            record["size_after_resize"] = size()
            step("08-after-resize")
            g.call("key", "f11", "tap")
        else:
            record["resize"] = resize_window(g.proc.pid, 1600, 900)
            time.sleep(5)
            record["size_after_resize"] = size()
            step("08-after-resize")
            record["resize_back"] = resize_window(g.proc.pid, a.width, a.height)
        time.sleep(5)
        record["size_after_resize_back"] = size()
        g.call("key", "f3", "down")
        g.call("key", "t", "tap")
        g.call("key", "f3", "up")
        time.sleep(25)
        step("09-after-f3t")
        hold(160, 20)
        step("10-boundary-after-f3t")
    finally:
        g.stop()
    log = (out / "stdout.log").read_text(encoding="utf-8", errors="replace").splitlines()
    record["log_errors"] = [l for l in log if " ERROR " in l or "panicked" in l or "WARN" in l and "distant" in l.lower()][:80]
    (out / "fluxy.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({"steps": [s["name"] for s in record["steps"]], "errors": len(record["log_errors"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
