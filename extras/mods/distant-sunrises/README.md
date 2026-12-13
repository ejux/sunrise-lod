# Distant Sunrises for Sunrise

A native Sunrise port of [Distant Sunrises](https://gitlab.com/distant-sunrises-team/distant-sunrises/)
(originally by James Seibel and contributors) with a GPU-driven octree renderer. It runs entirely on
Sunrise's general mod API: `sunrise-mod.toml` has no `[[native.mixin]]` rows and no other
`[native.*]` table, and there are no WGSL shaders. All shaders are GLSL.

## Architecture

- **32³ octree sections.** Terrain is stored and meshed as 32×32×32 voxel sections (`src/octree.rs`,
  `src/octree_ingest.rs`). Loaded chunks and distant ungenerated terrain (sampled off-thread with
  `DetachedChunkGenerator`) are ingested into per-dimension octree stores by `src/pipeline.rs`.
- **Packed quads.** A greedy mesher (`src/mesh.rs`) merges faces of the same model, biome and
  light into packed quads (`PackedQuad`, defined in `mesh.rs`).
- **Baked atlas.** The model bakery (`src/bakery.rs`) bakes each block model into six small faces.
  The texels go into one 1024×1024 dynamic texture; a per-model record and a biome tint table go
  into storage buffers.
- **GPU arena.** `src/gpu_arena.rs` keeps every section's quads in one persistent storage-buffer
  arena. A section that cannot be stored keeps its previous mesh.
- **GPU octree traversal and indirect draws.** Each frame compute shaders select the visible
  sections at the right detail and build indirect draw commands; opaque and translucent indirect
  draws then pull quads from the arena. Fog, shading and overdraw-prevention settings feed the
  quad uniform block. (Being rebuilt; see `docs/cleanroom-spec.md`.)
- **Shader packs.** When the active Iris/OptiFine shader pack compiles `dh_terrain`, `dh_water` or
  `dh_shadow`, the mod's vertex prelude links against the pack's program and the pack-linked
  pipelines draw instead (`src/shader_pack.rs`).
- **Storage.** Octree sections are stored as `DHLOD003` records (DH-exact palette and run layout with a
  CRC32) in crash-safe `.dhoct` region files under `<world_dir>/distant_sunrises/<dimension>/`
  (`src/storage.rs`), written and loaded on a background IO worker. `src/dh_v2.rs` decodes Distant
  Horizons' `FullDataSourceV2` payloads (LZ4, Zstd, LZMA2) for the public API.
- **Multiplayer: `octree_sync`.** `src/network.rs` (`octree_sync`) streams octree sections from a
  published server to remote clients over one raw, optional play channel
  (`distantsunrises:octree_sync`) in Distant Horizons' wire layout: session-config negotiation,
  per-player rate and concurrency limiters, timestamp-based "up to date" replies, chunked payloads
  (1,048,000-byte splits) and real-time partial updates. Receive buffers are size- and count-capped.
  Clients without the mod, and servers without it, are never blocked from joining.
- **Public API.** `src/api.rs` offers `LodWorldGenerator` overrides, `RemoteLodProvider` clients,
  column and section submission, `FullDataSourceV2` decoding and cache queries.
- **Client UI.** Mod settings (`Options > Mods`), `/ds` and `/distantsunrises` client commands,
  controls keybinds, and F3 debug entries. Distant Generation Stage offers Surface, Features
  (the default), and Full + Lighting. An old Distant Generation Mode value is not reused;
  reselect Surface or Full + Lighting if you prefer either to Features.

## Differences from the original

- Sections are 32³ voxel octree nodes, not 64×64 column quadtree cells, and the renderer is a
  GPU-driven one rather than Distant Horizons' OpenGL one.
- Existing Java Distant Horizons `.sqlite` databases are not read; the mod keeps its own `.dhoct`
  region files.
- The multiplayer protocol follows Distant Horizons' message layout but is a different channel and
  is not compatible with Java DH servers or clients.

## Known limits

- The GPU arena has a fixed upper size and no distance-based eviction yet: once it is full, new
  sections are not stored (the failure is logged).
- `octree_sync` serves the overworld only.
- Shader-pack shadows draw with the camera-culled command list, so casters outside the view are
  missing from shadow maps.

## Building

Requires `cargo-sunrise-mod` matching the pinned Sunrise Dev/SDK commit in `sunrise-mod.toml`:

```sh
cargo sunrise-mod check
cargo sunrise-mod build
```

`tools/bench_far_terrain.py` runs the like-for-like far-terrain benchmark against a baseline
Sunrise.

## License

Licensed under LGPL-3.0-or-later (`LICENSE.LESSER.txt` and `LICENSE.txt`), matching upstream
Distant Sunrises. Logos remain under CC BY-SA 4.0 (`LICENSE-LOGOS.txt`).
