# Distant Sunrises: BlueMap far terrain

Branch `ds-bluemap` (local, from `ds-perf`). This ports the engine's BlueMap source, which was
removed in 172342a (`bluemap.rs`) and c207659eb3 (`bluemap_detect.rs`), into Distant Sunrises.
On a multiplayer server that runs [BlueMap](https://github.com/BlueMap-Minecraft/BlueMap), DS can
draw far terrain from the server's web map, out to DS's render distance, where it has nothing
better.

## What it does

- **Source** (`extras/mods/distant-sunrises/src/bluemap.rs`). It fetches the map's lowres tiles
  over HTTP (`ureq`) around the player, one request at a time, nearest first. Failures back off
  from 15 s up to 10 min. Tiles are cached on disk under
  `<instance>/distant_sunrises/bluemap/<server>/`: at most 256 MiB, oldest pruned first, fetched
  again after 3 days and drawn from the cache meanwhile. The cache is dropped when the map's
  lowres settings change.
- **Decoding.** A tile is a PNG of `(size + 1)` x `2 (size + 1)` pixels. The top half is colour.
  The bottom half holds height (green and blue, signed 16-bit) and block light (red). Each coarser
  level packs `lodFactor` tiles of the level below (`Lowres::locate`). Map ids are picked per
  dimension (`world`, `world_nether`, `..._the_end`) unless the player names them.
- **Columns.** Each pixel becomes a `LodColumn` with the new `SOURCE_BLUEMAP` source. BlueMap's
  colour goes on top at its height. The column reaches 8 blocks under its lowest neighbour's top,
  so slopes close up and the map's edge shows no wall. Where the colour is nearest water, it gets
  3 blocks of water over a sand floor. A 2D section is built at the coarsest lowres level fine
  enough for its cells. Where that level's tile is out of the download radius, coarser levels
  stand in.
- **Rendering** (`src/bluemap_feed.rs`). DS draws only from its 32³ octree store. The 2D column
  store (`DimensionLodStore`) is planning and API state that the renderer never reads (see
  "Findings"). So the feed works like this:
  1. Each client tick it plans DS's desired sections around the camera. Leaves past d4 are split
     into d4 sections, they are sorted nearest first, and sections that vanilla fully covers are
     left out.
  2. A builder thread builds each section as 2D columns.
  3. It converts them with `octree::lod_section_to_octree`. Every voxel is the nearest palette
     block (DS's own block and biome colours), so it is drawn by the normal mesher and shaders.
  4. It hands the sections to the ingest actor (`ControlCmd::BlueMapSection`).
- **Priority** (the old rules: real terrain first, BlueMap only where nothing else is):
  - `OctreeIngestStore::put_bluemap_section` stores a section only on an empty position, or over
    an older BlueMap section.
  - Any real write takes the position over and starts from an empty section: loaded or generated
    ingest, a saved `.dhoct` record (`adopt_section`), a synced section (`replace_section`), or a
    propagated parent. BlueMap can't take that position back.
  - BlueMap sections are never marked dirty, so they are never saved to disk.
  - In the 2D column store, `source_rank` puts `SOURCE_BLUEMAP` below the generated and loaded
    sources. The others keep their numbers because those numbers are saved.
  - The feed does not run on a server with DS's own octree sync (its data is real terrain) or in
    single player.
- **Refresh.** When a tile arrives, the sections over its area (plus a margin) are rebuilt.
  Sections that waited for a tile are retried every 5 s. The plan is made again after 64 blocks
  of movement.

## Settings

- **`config/distantsunrises-bluemap.txt`** (the game's `config/` folder, beside `options.txt`).
  This file is the per-server address setting. Nothing is fetched for a server it doesn't name,
  unless auto-detect is on:

  ```
  # blueMap: <server address as typed to join> <map URL> [<level>=<map id> ...]
  blueMap: play.example.net https://map.example.net nether=world_nether
  # Optional: how far around you tiles are downloaded (chunks, or blocks with a b).
  # Default: DS's render distance.
  radius: 256
  ```

  The address must match what you typed to join, port included. It is compared case-insensitively.
  The file is read when you join a server or change dimension.
- **Options > Mods > Distant Sunrises > "Find Server BlueMap"** (`bluemap_auto_detect`), **off by
  default**. When it is on, a server with no `blueMap:` line is probed at a few likely addresses:
  - `http://host:8100`
  - `https://map.host` and `http://map.host`
  - `https://host` and `http://host`
  - for `play.`/`mc.`-style hosts, `map.<parent domain>`, except on shared dynamic-DNS and
    hosting domains

  A probe only counts if the answer is BlueMap's own `settings.json`. The answer is remembered
  per server in `detected.txt`: a found map for a week, "none" for a day.

## How to test

- Unit tests: `cargo test --profile fast -p distantsunrises --lib`. The BlueMap tests are
  `bluemap::tests`, `bluemap_feed::tests`,
  `octree_ingest::tests::bluemap_sections_fill_gaps_and_give_way_to_real_data` and
  `lod::tests::bluemap_columns_rank_below_real_and_generated_ones`. They encode synthetic tiles
  and cover:
  - decoding, path layout and pixel location at every level
  - settings files, column conversion and octree voxels
  - the priority rules
  - disk-cache pruning
  - auto-detect candidates and remembering
  - downloads, and detection against an in-process HTTP server on 127.0.0.1
- A stand-in map: `python tools/ds_bluemap_server.py --port 8100`. It writes synthetic tiles in
  BlueMap's layout to a temp folder and serves them on 127.0.0.1 only. The terrain is sine hills,
  sea below y 62, and a 40-block ridge on every multiple of 1024.
- In game: `python tools/ds_bluemap_shots.py --exe run/ds-bench/bin-<b>/sunrise-official.exe
  --label <label> --resources <prepared resources> [--off]`. It starts the stand-in map, a local
  offline dedicated server and a client joining it with the map named, then takes screenshots to
  `run/ds-shots/<label>/shots`. `--off` runs the same thing without naming a map, for comparison.
  A Sunrise server refuses a client whose mods differ from its own ("Your mods don't match this
  server's"), so a local server has to run DS too. That gives it DS's sync channel, which
  normally stops the feed. So the script sets `DS_BLUEMAP_WITH_SYNC=1` for the client, a
  testing-only override that feeds BlueMap anyway. BlueMap still gives way to the sections the
  server syncs. A plain vanilla server would need no override, but none is used here.

## Untested

- A real BlueMap server: real tile sizes (500), real colours (the palette match was only checked
  against DS's own colours), HTTPS, and gzip `Content-Encoding`. The old engine also unzipped
  gzipped PNG bodies; this port doesn't, because no HTTP decompression is compiled in.
- Auto-detect against real hosts. It was only tested against local servers.
- Long sessions: disk-cache pruning in game, memory with many tiles, and how BlueMap sections
  behave across evictions (an evicted BlueMap section can come back from the kept cache unmarked;
  real data still overwrites it).
- Nether and End maps, and servers with several maps per dimension.
- Timing and frame cost (benchmarks are paused).

## Findings and open issues

- **The 2D column store isn't drawn.** `DimensionLodStore` is only used for:
  - planning (the desired leaves)
  - legacy generation gating
  - the mod API (`get_column_data`, submits)
  - saves
  
  The renderer reads the octree store only (`lod_section_to_octree` had no caller outside its own
  test). So BlueMap goes to the octree store, built through the 2D `LodColumn` form. This also
  means that `f47be7bc27` (canopy on the d5/d6 2D columns) changes nothing on screen. The octree
  levels already drew the canopy.
- DS does not keep what a vanilla multiplayer server sends past the render distance, so on such a
  server BlueMap is the only far terrain. The engine kept those chunks (the "visited-chunk
  cache" item in `docs/ds-handoff.md`).
- `ureq` with TLS is now linked into DS, so it is in the dedicated server build too. DS is
  `side = "both"`.
- Water depth is a guess (3 blocks), because BlueMap's lowres tiles carry only the top height.
