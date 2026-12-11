#!/usr/bin/env python3
"""Distant Sunrises flight benchmark: the PR #7186 route, run the same way for every build.

One cold game per run, a fresh world (seed 1234, creative), RD 12, far terrain 128 chunks:

1. spawn fill: poll the far-terrain counter once a second from the first in-world frame;
   `first` = first non-zero, `t50` / `t90` = first time at 50 % / 90 % of the final value,
   `settle` = the last change before 30 s without one (cap --fill-cap);
   (the player is held in creative flight at FLY_Y over spawn, facing +Z);
2. out-flight: `fly` +FLIGHT blocks along +Z at SPEED blocks/s, raw frame times;
3. back-flight: the same back along -Z;
4. hold: `bench HOLD raw` at the end point.

GPU frame time is read with `gpu-passes on`. Peak RSS is the OS's peak working set of the process,
read just before quitting. Every reply is kept in OUT/<label>/ next to `summary.json`.

  python tools/ds_bench.py --exe target/fast/sunrise-official.exe --mode ds --label base
  python tools/ds_bench.py --exe ../old/target/fast/sunrise-client.exe --mode old --label old-lod
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


class Game:
    def __init__(self, args: argparse.Namespace, home: Path) -> None:
        self.args = args
        self.home = home
        self.sock = home / "ctl.json"
        self.ctl = str(Path(args.ctl).resolve())
        self.proc: subprocess.Popen | None = None
        self.log = (home / "replies.jsonl").open("a", encoding="utf-8")
        self.log_lock = threading.Lock()

    def call(self, *cmd: str, timeout: float = 60.0) -> dict:
        t = time.time()
        r = subprocess.run(
            [self.ctl, "--socket", str(self.sock), "--timeout", str(int(timeout)), *cmd],
            capture_output=True,
            text=True,
            timeout=timeout + 30,
        )
        line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "{}"
        try:
            reply = json.loads(line)
        except json.JSONDecodeError:
            reply = {"error": f"unparsed: {r.stdout[-400:]} {r.stderr[-400:]}"}
        with self.log_lock:
            self.log.write(json.dumps({"t": t, "cmd": cmd, "reply": reply}) + "\n")
            self.log.flush()
        return reply

    def start(self) -> None:
        a = self.args
        env = dict(os.environ, SUNRISE_NO_AUDIO="1")
        if a.mode == "ds" or getattr(a, "frame_log", False):
            # DS's diagnostic rows (extras/mods/distant-sunrises/src/frame_log.rs). DS's fill and
            # latency metrics come from this log, so a DS run always writes it: lean by default
            # (a row per 250 ms, no lock timing), a row per frame with --frame-log.
            env["DS_FRAME_LOG"] = str(self.home / "ds-frames.csv")
            if not getattr(a, "frame_log", False):
                env["DS_FRAME_LOG_EVERY_MS"] = "250"
        for kv in getattr(a, "env", None) or []:
            k, _, v = kv.partition("=")
            env[k] = v
        argv = [
            str(Path(a.exe).resolve()),
            "--resources", str(Path(a.resources).resolve()),
            "--game-dir", str(self.home),
            "--home", str(self.home),
            "--world", "dsbench",
            "--seed", str(getattr(a, "seed", 1234)),
            "--creative",
            "--render-distance", str(a.rd),
            "--width", str(a.width),
            "--height", str(a.height),
            "--control",
            "--control-socket", str(self.sock),
        ]
        if getattr(a, "fullscreen", False):
            # Borderless on the primary monitor; --width/--height should match its size.
            argv.append("--fullscreen")
        out = (self.home / "stdout.log").open("w")
        self.proc = subprocess.Popen(argv, cwd=self.home, env=env, stdout=out, stderr=subprocess.STDOUT)

    def peak_rss_mb(self) -> float | None:
        if not self.proc:
            return None
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"(Get-Process -Id {self.proc.pid}).PeakWorkingSet64"],
            capture_output=True, text=True,
        )
        try:
            return int(r.stdout.strip()) / 1e6
        except ValueError:
            return None

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.call("quit", timeout=60)
            try:
                self.proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def write_settings(home: Path, a: argparse.Namespace) -> None:
    home.mkdir(parents=True, exist_ok=True)
    # As tools/perf_bench.py (VSync off, no pause without focus), but with a frame cap the game
    # reaches (--max-fps), so the render thread's share of the CPU is the same from run to run.
    (home / "options.txt").write_text(
        f"renderDistance:{a.rd}\nsimulationDistance:12\nmaxFps:{a.max_fps}\nenableVsync:false\nfov:0.0\n"
        "pauseOnLostFocus:false\ninactivityFpsLimit:minimized\n",
        encoding="utf-8",
    )
    graphics = []
    if a.mode == "old":
        graphics.append(f"lodDistance:{a.far}")
    if a.pack:
        dest = home / "shaderpacks"
        dest.mkdir(exist_ok=True)
        shutil.copy2(a.pack, dest / Path(a.pack).name)
        graphics.append(f"pickedShaderPack:{Path(a.pack).name}")
    if a.graphics:
        graphics.extend(a.graphics)
    (home / "sunrise-graphics.txt").write_text("\n".join(graphics) + "\n", encoding="utf-8")
    if a.mode == "ds":
        (home / "sunrise-mods.txt").write_text("mod.distantsunrises:true\n", encoding="utf-8")
        # DS settings, one file per key, as the game persists them (choice = option index).
        sdir = home / "sunrise-mods" / ".sunrise-mod-data" / "distantsunrises"
        for kv in getattr(a, "ds_setting", None) or []:
            k, _, v = kv.partition("=")
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir / k).write_text(v, encoding="utf-8")


SETTLE_QUIET = 30

DS_FIELDS = re.compile(r"(arena_bytes|ingest_q|gen_pool)=(\d+)")


def fill_counter(g: Game, mode: str) -> tuple[int | None, bool]:
    """Far-terrain geometry resident on the GPU, and whether the producer side is idle."""
    if mode == "old":
        lod = g.call("status").get("lod") or {}
        return lod.get("resident_quads"), not lod.get("pending_observations")
    chat = g.call("command", "ds status").get("chat") or []
    line = next((c for c in chat if "arena_bytes=" in c), "")
    f = dict(DS_FIELDS.findall(line))
    if "arena_bytes" not in f:
        return None, False
    return int(f["arena_bytes"]), f.get("ingest_q") == "0" and f.get("gen_pool") == "0"


CHUNK_COLS = ("chunks_resident", "chunks_resident_full", "chunks_loaded_total")
# The fair fill metric, the same for DS (gauges in its frame log) and the old LOD (status.lod):
# running counts of distinct chunk columns beyond the vanilla render distance ever drawn at any
# detail / at full detail. Tiles changing detail are not counted again.
FAR_COLS = {"ds": ("g_far_new_any", "g_far_new_full"), "old": ("far_new_any", "far_new_full")}


class ChunkPoller(threading.Thread):
    """Old LOD only (DS writes these columns into its frame log): samples `status.lod.chunks_*`
    once a second into <label>/chunks.csv, in the same unit and definitions as DS's columns."""

    def __init__(self, g: Game, path: Path) -> None:
        super().__init__(daemon=True)
        self.g, self.path, self.stop_ev = g, path, threading.Event()

    def run(self) -> None:
        with self.path.open("w", encoding="utf-8") as f:
            cols = CHUNK_COLS + FAR_COLS["old"]
            f.write("t_unix_us," + ",".join(cols) + "\n")
            lat = self.path.with_suffix(".latency.csv").open("w", encoding="utf-8")
            lat.write("t_unix_us,latency_ms\n")
            while not self.stop_ev.wait(1.0):
                lod = self.g.call("status").get("lod") or {}
                now = int(time.time() * 1e6)
                if all(k in lod for k in cols):
                    f.write(f"{now}," + ",".join(str(lod[k]) for k in cols) + "\n")
                    f.flush()
                for ms in lod.get("latency_ms") or []:
                    lat.write(f"{now},{ms}\n")
                lat.flush()


def chunk_summary(home: Path, mode: str, phases: dict) -> dict | None:
    """Per phase: chunk columns resident (any detail, full detail) at the phase's end, and chunk
    columns that became resident at full detail per second over the phase."""
    import csv
    src = home / ("ds-frames.csv" if mode == "ds" else "chunks.csv")
    if not src.exists():
        return None
    rows = []
    with src.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                rows.append((int(r["t_unix_us"]) / 1e6, *(int(r[k]) for k in CHUNK_COLS)))
            except (KeyError, ValueError, TypeError):
                pass
    if not rows:
        return None
    out = {}
    for name, wall in phases.items():
        if len(wall) != 2:
            continue
        t0, t1 = wall
        inside = [r for r in rows if t0 <= r[0] <= t1]
        before = [r for r in rows if r[0] < t0]
        if not inside:
            continue
        start = before[-1] if before else inside[0]
        end = inside[-1]
        out[name] = {
            **far_rates(home, mode, t0, t1),
            "resident_end": end[1],
            "resident_full_end": end[2],
            "resident_max": max(r[1] for r in inside),
            "loaded_full_per_s": round((end[3] - start[3]) / max(t1 - t0, 1e-9), 1),
            "loaded_full": end[3] - start[3],
        }
    return out


def far_rates(home: Path, mode: str, t0: float, t1: float) -> dict:
    """The fair fill metric over [t0, t1]: new far chunk columns per second (any / full detail),
    and chunk-to-screen latency percentiles of the columns first drawn at full detail."""
    import csv
    src = home / ("ds-frames.csv" if mode == "ds" else "chunks.csv")
    any_k, full_k = FAR_COLS.get(mode, (None, None))
    out: dict = {}
    if any_k and src.exists():
        rows = []
        with src.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    rows.append((int(r["t_unix_us"]) / 1e6, int(r[any_k]), int(r[full_k])))
                except (KeyError, ValueError, TypeError):
                    pass
        before = [r for r in rows if r[0] < t0]
        inside = [r for r in rows if t0 <= r[0] <= t1]
        if inside:
            a = before[-1] if before else inside[0]
            b = inside[-1]
            dt = max(t1 - t0, 1e-9)
            out["far_new_any_per_s"] = round((b[1] - a[1]) / dt, 1)
            out["far_new_full_per_s"] = round((b[2] - a[2]) / dt, 1)
            out["far_new_any_total"] = b[1]
            out["far_new_full_total"] = b[2]
    lat = src.with_suffix(".latency.csv")
    if lat.exists():
        ms = []
        with lat.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    if t0 <= int(r["t_unix_us"]) / 1e6 <= t1:
                        ms.append((int(r["latency_ms"]), r.get("src") or ""))
                except (KeyError, ValueError, TypeError):
                    pass
        def stats(v: list[int]) -> dict:
            v = sorted(v)
            q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
            return {"n": len(v), "p50": q(0.5), "p90": q(0.9), "p99": q(0.99)}

        if ms:
            out["latency_ms"] = stats([m for m, _ in ms])
            # By data source: `g` = DS's generation workers, `v` = chunks vanilla loaded.
            for tag in ("g", "v"):
                part = [m for m, src in ms if src == tag]
                if part:
                    out[f"latency_{tag}_ms"] = stats(part)
    return out


TRACE_KV = re.compile(r"(\w+)=(\d+)")


class FillTrace:
    """The mod's planner rebuilds (`/ds fill-trace`), collected per bench phase."""

    def __init__(self, g: Game, mode: str) -> None:
        self.g, self.on, self.seen = g, mode == "ds", 0

    def take(self) -> dict | None:
        if not self.on:
            return None
        chat = self.g.call("command", f"ds fill-trace {self.seen}").get("chat") or []
        rebuilds, open_epoch = [], {}
        for line in chat:
            if not line.startswith("ds-fill-trace "):
                continue
            kv = {k: int(v) for k, v in TRACE_KV.findall(line)}
            if line.startswith("ds-fill-trace open"):
                open_epoch = kv
            elif kv.get("seq", 0) > self.seen:
                rebuilds.append(kv)
        rebuilds.sort(key=lambda r: r["seq"])
        if rebuilds:
            self.seen = rebuilds[-1]["seq"]
        resets = [r for r in rebuilds if not r.get("initial")]
        plan = [r["plan_us"] for r in rebuilds]
        return {
            "rebuilds": len(rebuilds),
            "plan_us_p50": pct(plan, 50),
            "plan_us_max": max(plan) if plan else None,
            "leaves_max": max((r["leaves"] for r in rebuilds), default=None),
            # What the cursors re-walked over resident leaves after each reset (the epoch a
            # rebuild closes is the one that followed the previous reset).
            "rescan_covered_per_reset_p50": pct([r["prev_covered_evals"] for r in resets], 50),
            "rescan_covered_per_reset_max": max((r["prev_covered_evals"] for r in resets), default=None),
            "rescan_disk_resident_per_reset_p50": pct([r["prev_disk_resident"] for r in resets], 50),
            "rescan_scan_us_per_reset_p50": pct([r["prev_scan_us"] for r in resets], 50),
            "rescan_scan_us_per_reset_max": max((r["prev_scan_us"] for r in resets), default=None),
            "open_epoch": open_epoch,
            "records": rebuilds,
        }


def frame_stats(reply: dict) -> dict:
    frames = reply.get("frame_ms") or []
    out = {
        "frames": len(frames),
        "p50": pct(frames, 50),
        "p95": pct(frames, 95),
        "p99": pct(frames, 99),
        "p999": pct(frames, 99.9),
        "max": max(frames) if frames else None,
    }
    if frames:
        # 1% / 0.1% lows as fps of the mean of the worst 1% / 0.1% frames; a stutter is a frame
        # over twice the median (and over 16 ms).
        worst = sorted(frames, reverse=True)
        for name, frac in (("low1_fps", 0.01), ("low01_fps", 0.001)):
            top = worst[: max(1, int(len(worst) * frac))]
            out[name] = round(1000.0 / (sum(top) / len(top)), 1)
        med = out["p50"] or 0.0
        out["stutters"] = sum(1 for f in frames if f > max(2 * med, 16.0))
    gpu = reply.get("gpu") or {}
    out["gpu_p50"] = gpu.get("p50_ms")
    out["gpu_p99"] = gpu.get("p99_ms")
    return out


def run(a: argparse.Namespace) -> dict:
    home = Path(a.out).resolve() / a.label
    if home.exists():
        shutil.rmtree(home)
    write_settings(home, a)
    g = Game(a, home)
    summary: dict = {"label": a.label, "mode": a.mode, "exe": a.exe, "pack": a.pack, "args": vars(a)}
    g.start()
    trace = FillTrace(g, a.mode)
    poller = None
    phases = summary["phase_wall"] = {}
    try:
        # The control endpoint is written once the game is up; sunrise-ctl doesn't wait for it.
        deadline = time.time() + 300
        while not g.sock.exists() and time.time() < deadline:
            if g.proc and g.proc.poll() is not None:
                raise RuntimeError(f"game exited early ({g.proc.returncode}); see {home / 'stdout.log'}")
            time.sleep(1)
        ready = g.call("wait-ready", timeout=600)
        summary["renderer"] = (g.call("status").get("renderer") or {})
        summary["ready"] = "error" not in ready
        g.call("time", "6000")
        g.call("command", "gamerule advance_time false")
        g.call("command", "gamerule advance_weather false")
        g.call("command", "weather clear")
        for cmd in getattr(a, "ds_cmd", None) or []:
            g.call("command", cmd)
        st = g.call("state")
        pos = (st.get("player") or {}).get("pos") or [0, 0, 0]
        x, z = round(pos[0]), round(pos[2])
        y = a.fly_y
        # A one-second flight to the start point: unlike `tp`, it leaves the player in creative
        # flight there, so the spawn fill is watched from the same height as the flights.
        g.call("fly", str(x), str(y), str(z), str(x), str(y), str(z + 1), "1", "0", timeout=60)

        if a.frame_log and a.mode == "old":
            poller = ChunkPoller(g, home / "chunks.csv")
            poller.start()
        # 1. spawn fill
        t0 = time.time()
        samples: list[tuple[float, int]] = []
        last_change = t0
        last = None
        while time.time() - t0 < a.fill_cap:
            v, idle = fill_counter(g, a.mode)
            now = time.time() - t0
            if v is not None:
                samples.append((now, v))
                if v != last:
                    last, last_change = v, now
                # Settled: no growth for SETTLE_QUIET seconds. Queue idleness isn't required: the old
                # far terrain keeps observations pending after its geometry stops changing.
                if v and now - last_change >= SETTLE_QUIET:
                    break
            time.sleep(max(0.0, 1.0 - (time.time() - t0 - now)))
        phases["fill"] = [t0, time.time()]
        final = samples[-1][1] if samples else 0
        capped = time.time() - t0 >= a.fill_cap

        def first_at(frac: float) -> float | None:
            for t, v in samples:
                if final and v >= frac * final and v > 0:
                    return round(t, 1)
            return None

        pl = g.call("state").get("player") or {}
        summary["fill_camera"] = {"position": pl.get("position"), "flying": pl.get("flying")}
        summary["fill_trace"] = trace.take()
        summary["fill"] = {
            "first": first_at(1e-9),
            "t50": first_at(0.5),
            "t90": first_at(0.9),
            "settle": None if capped else round(last_change, 1),
            "capped": capped,
            "final": final,
            "samples": samples,
        }

        g.call("gpu-passes", "detail" if a.gpu_detail else "on")
        secs = a.flight / a.speed
        if a.profile or a.gpu_detail:
            # Diagnostic only: the capture perturbs the timings it records.
            extra = ["--gpu", "detail"] if a.gpu_detail else ["--wall", "--hz", "500"]
            summary["profile_start"] = g.call("profile", "start", "--seconds", str(int(secs) + 5), *extra)
        phases["out"] = [time.time()]
        out = g.call("fly", str(x), str(y), str(z), str(x), str(y), str(z + a.flight), str(secs), "0", "raw",
                     timeout=secs + 120)
        phases["out"].append(time.time())
        summary["out"] = frame_stats(out)
        if a.profile or a.gpu_detail:
            summary["profile"] = g.call("profile", "stop", timeout=180)
        summary["out"]["fill_trace"] = trace.take()
        phases["back"] = [time.time()]
        back = g.call("fly", str(x), str(y), str(z + a.flight), str(x), str(y), str(z), str(secs), "0", "raw",
                      timeout=secs + 120)
        phases["back"].append(time.time())
        summary["back"] = frame_stats(back)
        summary["back"]["fill_trace"] = trace.take()
        phases["hold"] = [time.time()]
        hold = g.call("bench", str(a.hold), "raw", timeout=a.hold + 60)
        phases["hold"].append(time.time())
        summary["hold"] = frame_stats(hold)
        summary["hold"]["fill_trace"] = trace.take()
        if a.mode == "ds":
            summary["status_end"] = g.call("command", "ds status").get("chat")
        summary["memory"] = g.call("memory")
        summary["renderer_end"] = (g.call("status").get("renderer") or {})
        summary["peak_rss_mb"] = g.peak_rss_mb()
    finally:
        if poller:
            poller.stop_ev.set()
            poller.join(timeout=5)
        g.stop()
    summary["chunks"] = chunk_summary(home, a.mode, phases)
    # A refused pipeline or no compute dispatches means the far terrain wasn't really drawn.
    log = (home / "stdout.log").read_text(encoding="utf-8", errors="replace")
    summary["refused"] = [l for l in log.splitlines() if "refused" in l][:10]
    end = " ".join(summary.get("status_end") or [])
    m = re.search(r"compute_dispatches=(\d+)", end)
    summary["compute_dispatches_end"] = int(m.group(1)) if m else None
    summary["valid"] = not summary["refused"] and (a.mode != "ds" or bool(summary["compute_dispatches_end"]))
    (home / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exe", required=True)
    p.add_argument("--ctl", default=str(ROOT / "run/native-g0/sunrise-ctl.exe"))
    p.add_argument("--resources", default=str(ROOT / "run/res-fresh"))
    p.add_argument("--mode", choices=["ds", "old", "none"], required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--out", default=str(ROOT / "run/ds-bench"))
    p.add_argument("--pack")
    p.add_argument("--profile", action="store_true",
                   help="diagnostic: capture a .hzperf (all threads, timeline) over the out-flight")
    p.add_argument("--gpu-detail", action="store_true",
                   help="diagnostic: per-pass GPU times and fragment counts over the out-flight (.hzperf)")
    p.add_argument("--graphics", action="append", help="extra sunrise-graphics.txt line")
    p.add_argument("--rd", type=int, default=12)
    p.add_argument("--seed", type=int, default=1234, help="world seed (1234 = the usual route)")
    p.add_argument("--far", type=int, default=128)
    p.add_argument("--max-fps", type=int, default=144,
                   help="frame cap (vanilla maxFps; 260 = unlimited). Pick one the game reaches")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--frame-log", action="store_true",
                   help="DS per-frame rows (lock waits, arena growth, uploads, meshes, chunk coverage) to "
                        "<label>/ds-frames.csv; with --mode old, chunk coverage at 1 Hz to <label>/chunks.csv")
    p.add_argument("--ds-setting", action="append", default=[], metavar="KEY=VALUE",
                   help="DS setting written before start, e.g. distant_generation_stage=0 (Surface)")
    p.add_argument("--ds-cmd", action="append", default=[], metavar="COMMAND",
                   help="Chat command run after the world is ready, before the fill (e.g. 'ds threads aggressive').")
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                   help="extra environment variable for the game (A/B switches such as DS_UPLOAD_BUDGET_US)")
    p.add_argument("--fullscreen", action="store_true",
                   help="borderless fullscreen (pass the monitor's size as --width/--height)")
    p.add_argument("--fly-y", type=int, default=160)
    p.add_argument("--flight", type=int, default=2000)
    p.add_argument("--speed", type=float, default=16.0)
    p.add_argument("--hold", type=int, default=30)
    p.add_argument("--fill-cap", type=int, default=600)
    a = p.parse_args()
    s = run(a)
    brief = {k: s.get(k) for k in ("label", "out", "back", "hold", "peak_rss_mb", "chunks")}
    for phase in ("out", "back", "hold"):
        ft = (brief.get(phase) or {}).get("fill_trace")
        if ft:
            ft.pop("records", None)
    brief["fill"] = {k: v for k, v in (s.get("fill") or {}).items() if k != "samples"}
    print(json.dumps(brief, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
