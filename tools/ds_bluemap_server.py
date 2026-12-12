#!/usr/bin/env python3
"""A stand-in BlueMap web map for testing Distant Sunrises' BlueMap source (docs/ds-bluemap.md).

Writes synthetic lowres tiles in BlueMap's layout (`settings.json`, `maps/world/settings.json`,
`maps/world/tiles/<level>/x../z...png`) into a folder (a new temp folder by default) and serves it
over HTTP on 127.0.0.1 only. The terrain is easy to tell from Minecraft's: rolling sine hills,
sea below y 62, sand, grass, stone and snow by height, and a sharp 40-block-high ridge along
every x and z multiple of 1024.

  python tools/ds_bluemap_server.py [--port 8100] [--radius 4096] [--dir DIR] [--no-serve]

Then name it for the server in the client's config/distantsunrises-bluemap.txt:
  blueMap: <server address> http://127.0.0.1:<port>
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import math
import struct
import sys
import tempfile
import zlib
from pathlib import Path

TILE = 100  # lowres tileSize: blocks a level-1 tile spans per axis
FACTOR = 5  # lodFactor
LEVELS = 3  # lodCount


def height_at(x: int, z: int) -> int:
    h = 64 + 30 * math.sin(x / 160.0) * math.cos(z / 190.0) + 12 * math.sin((x + z) / 57.0)
    if x % 1024 in range(0, 24) or z % 1024 in range(0, 24):
        h += 40
    return int(h)


def colour_at(x: int, z: int) -> tuple[int, int, int]:
    h = height_at(x, z)
    if h < 62:
        return (0x3F, 0x76, 0xE4)  # water
    if h < 65:
        return (0xDB, 0xCF, 0xA3)  # sand
    if h > 112:
        return (0xF5, 0xFA, 0xFA)  # snow
    if h > 96:
        return (0x7E, 0x7E, 0x7E)  # stone
    return (0x7F, 0xB2, 0x38)  # grass


def block_of(level: int, tile: int, pixel: int) -> int:
    """The block coordinate a pixel of `level` stands for (its middle), BlueMap's packing
    (`LowresLayer.saveTile`): each level packs FACTOR tiles of the one below, TILE / FACTOR
    pixels each."""
    groups = TILE // FACTOR
    while level > 1:
        sub, group = divmod(pixel, groups)
        sub = min(sub, FACTOR - 1)
        tile = tile * FACTOR + sub
        pixel = group * FACTOR + FACTOR // 2
        level -= 1
    return tile * TILE + pixel


def png_rgba(width: int, height: int, rows: list[bytes]) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = b"".join(b"\x00" + r for r in rows)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def tile_png(level: int, tx: int, tz: int) -> bytes:
    side = TILE + 1
    colour_rows, data_rows = [], []
    for pz in range(side):
        bz = block_of(level, tz, pz)
        crow, drow = bytearray(), bytearray()
        for px in range(side):
            bx = block_of(level, tx, px)
            r, g, b = colour_at(bx, bz)
            crow += bytes((r, g, b, 255))
            hi, lo = struct.pack(">h", height_at(bx, bz))
            drow += bytes((0, hi, lo, 255))
        colour_rows.append(bytes(crow))
        data_rows.append(bytes(drow))
    return png_rgba(side, side * 2, colour_rows + data_rows)


def tile_path(x: int, z: int) -> str:
    """The web app's `pathFromCoords`: (12, -3) -> x1/2/z-3."""
    def digits(n: int) -> str:
        return ("-" if n < 0 else "") + "".join(c + "/" for c in str(abs(n)))

    return ("x" + digits(x) + "z" + digits(z))[:-1]


def generate(root: Path, radius: int) -> int:
    (root / "maps/world").mkdir(parents=True, exist_ok=True)
    (root / "settings.json").write_text(
        json.dumps({"version": "5.4", "maps": ["world"], "mapDataRoot": "maps", "liveDataRoot": "maps"}),
        encoding="utf-8",
    )
    (root / "maps/world/settings.json").write_text(
        json.dumps({"name": "Synthetic", "lowres": {"tileSize": [TILE, TILE], "lodFactor": FACTOR, "lodCount": LEVELS}}),
        encoding="utf-8",
    )
    count = 0
    for level in range(1, LEVELS + 1):
        span = TILE * FACTOR ** (level - 1)
        # Level 1 only near the middle (it is only read for fine cells near the player).
        reach = min(radius, 1024) if level == 1 else radius
        n = reach // span + 1
        for tx in range(-n, n):
            for tz in range(-n, n):
                path = root / "maps/world/tiles" / str(level) / (tile_path(tx, tz) + ".png")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(tile_png(level, tx, tz))
                count += 1
    return count


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # one line a request is noise
        pass


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--radius", type=int, default=4096, help="blocks around 0,0 with tiles")
    p.add_argument("--dir", help="folder to write the map into (default: a new temp folder)")
    p.add_argument("--no-serve", action="store_true", help="only write the tiles")
    a = p.parse_args()
    root = Path(a.dir) if a.dir else Path(tempfile.mkdtemp(prefix="ds-bluemap-"))
    n = generate(root, a.radius)
    print(json.dumps({"dir": str(root), "tiles": n, "url": f"http://127.0.0.1:{a.port}"}), flush=True)
    if a.no_serve:
        return 0
    handler = functools.partial(Quiet, directory=str(root))
    with http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler) as server:
        server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
