#!/usr/bin/env python3
"""In-game check of Distant Sunrises' BlueMap source (docs/ds-bluemap.md), all on 127.0.0.1.

Starts the synthetic map (tools/ds_bluemap_server.py), a local dedicated server (offline mode,
creative, seed 1234) and a client joining it with DS on and the map named in its
config/distantsunrises-bluemap.txt, then takes screenshots from a few viewpoints. With --off the
client names no map (the same run without BlueMap, for comparison). Everything goes to
run/ds-shots/<label>/; every process started here is stopped at the end.

  python tools/ds_bluemap_shots.py --exe run/ds-bench/bin-<b>/sunrise-official.exe --label <label>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_bench  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# (name, y, pitch, yaw offset as a look-at direction (dx, dz))
VIEWS = [
    ("horizon-north-y120", 120, 4, (0, -1)),
    ("horizon-east-y120", 120, 4, (1, 0)),
    ("oblique-y400", 400, 30, (1, 1)),
    ("down-y900", 900, 80, (0, 1)),
]


def wait_port(port: int, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket() as s:
            s.settimeout(1)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(1)
    return False


class RemoteGame(ds_bench.Game):
    """ds_bench's client, joining a server instead of opening a world."""

    def start(self) -> None:
        a = self.args
        # The server runs DS (see above), whose sync would stop the feed: feed anyway.
        env = dict(os.environ, SUNRISE_NO_AUDIO="1", DS_BLUEMAP_WITH_SYNC="1")
        argv = [
            str(Path(a.exe).resolve()),
            "--resources", str(Path(a.resources).resolve()),
            "--game-dir", str(self.home),
            "--home", str(self.home),
            "--server", f"127.0.0.1:{a.game_port}",
            "--render-distance", str(a.rd),
            "--width", str(a.width),
            "--height", str(a.height),
            "--control",
            "--control-socket", str(self.sock),
        ]
        out = (self.home / "stdout.log").open("w")
        self.proc = subprocess.Popen(argv, cwd=self.home, env=env, stdout=out, stderr=subprocess.STDOUT)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exe", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--resources", default=str(ROOT / "run/res-fresh"))
    p.add_argument("--off", action="store_true", help="name no map (baseline)")
    p.add_argument("--game-port", type=int, default=25599)
    p.add_argument("--map-port", type=int, default=18100)
    p.add_argument("--rd", type=int, default=6)
    p.add_argument("--far", type=int, default=256)
    p.add_argument("--fill", type=int, default=90)
    p.add_argument("--settle", type=int, default=15)
    a = p.parse_args()
    out = ROOT / "run/ds-shots" / a.label
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    client, server, tiles, shots = out / "client", out / "server", out / "map", out / "shots"
    for d in (client, server, tiles, shots):
        d.mkdir(parents=True, exist_ok=True)
    record: dict = {"label": a.label, "exe": a.exe, "off": a.off, "steps": []}
    procs: list[subprocess.Popen] = []
    g = None
    try:
        # The map.
        mp = subprocess.Popen(
            [sys.executable, str(ROOT / "tools/ds_bluemap_server.py"), "--port", str(a.map_port),
             "--dir", str(tiles), "--radius", str(a.far * 16)],
            stdout=subprocess.PIPE, stderr=(out / "map.log").open("w"), text=True,
        )
        procs.append(mp)
        record["map"] = json.loads(mp.stdout.readline())
        if not wait_port(a.map_port, 60):
            raise RuntimeError("map server didn't start")
        # The server.
        (server / "eula.txt").write_text("eula=true\n", encoding="utf-8")
        (server / "server.properties").write_text(
            f"online-mode=false\nserver-port={a.game_port}\nserver-ip=127.0.0.1\ngamemode=creative\n"
            "level-seed=1234\nspawn-protection=0\nallow-flight=true\nview-distance=8\n"
            "enforce-secure-profile=false\nwhite-list=false\n",
            encoding="utf-8",
        )
        # A Sunrise server refuses a client whose mods differ, so it runs DS too.
        (server / "sunrise-mods.txt").write_text("mod.distantsunrises:true\n", encoding="utf-8")
        sp = subprocess.Popen(
            [str(Path(a.exe).resolve()), "--resources", str(Path(a.resources).resolve()), "--dedicated",
             "--nogui", "--port", str(a.game_port), "--world", "world"],
            cwd=server, env=dict(os.environ, SUNRISE_NO_AUDIO="1"), stdin=subprocess.PIPE,
            stdout=(server / "stdout.log").open("w"), stderr=subprocess.STDOUT, text=True,
        )
        procs.append(sp)
        if not wait_port(a.game_port, 600):
            raise RuntimeError("game server didn't start")
        # The client.
        ns = argparse.Namespace(
            exe=a.exe, ctl=str(ROOT / "run/native-g0/sunrise-ctl.exe"), resources=a.resources,
            mode="ds", label=a.label, out=str(out), pack=None, graphics=None, rd=a.rd, far=a.far,
            width=1280, height=720, fullscreen=False, max_fps=144,
            ds_setting=[f"render_distance_chunks={a.far}"], frame_log=False, env=[], seed=1234,
            game_port=a.game_port,
        )
        ds_bench.write_settings(client, ns)
        with (client / "options.txt").open("a", encoding="utf-8") as f:
            f.write('renderClouds:"false"\n')
        (client / "config").mkdir(exist_ok=True)
        if not a.off:
            (client / "config/distantsunrises-bluemap.txt").write_text(
                f"blueMap: 127.0.0.1:{a.game_port} http://127.0.0.1:{a.map_port}\n", encoding="utf-8"
            )
        g = RemoteGame(ns, client)
        g.start()
        deadline = time.time() + 300
        while not g.sock.exists() and time.time() < deadline:
            time.sleep(1)
        record["ready"] = g.call("wait-ready", timeout=600)
        st = g.call("state")
        pos = (st.get("player") or {}).get("pos") or [0, 0, 0]
        x, z = round(pos[0]), round(pos[2])
        record["spawn"] = [x, z]

        def hold(y: int, pitch: int, d: tuple[int, int]) -> None:
            g.call("fly", str(x), str(y), str(z), str(x + d[0]), str(y), str(z + d[1]), "1", str(pitch),
                   timeout=120)

        hold(120, 0, (0, 1))
        time.sleep(a.fill)
        for name, y, pitch, d in VIEWS:
            hold(y, pitch, d)
            time.sleep(a.settle)
            g.call("screenshot", str(shots / f"{name}.png"), timeout=60)
            status = g.call("command", "ds status").get("chat")
            record["steps"].append({"name": name, "y": y, "pitch": pitch, "status": status})
    finally:
        if g is not None:
            g.stop()
        for proc in reversed(procs):
            if proc.poll() is None:
                if proc.stdin:
                    try:
                        proc.stdin.write("stop\n")
                        proc.stdin.flush()
                        proc.wait(timeout=60)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=30)
    log = client / "logs" / "latest.log"
    if log.exists():
        text = log.read_text(encoding="utf-8", errors="replace").splitlines()
        record["log_errors"] = [line.strip() for line in text if "ERROR" in line or "panicked" in line][:40]
        record["log_bluemap"] = [line.strip() for line in text if "BlueMap" in line][:20]
    (out / "shots.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({"label": a.label, "shots": len(record["steps"]),
                      "log_errors": len(record.get("log_errors", [])),
                      "log_bluemap": record.get("log_bluemap", [])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
