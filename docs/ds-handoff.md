# Distant Sunrises perf work: handoff (updated 2026-12-12, desktop)

Branch `ds-perf` (local only, never pushed), from PR #7186 head `f991388`. Full numbers are in
`docs/ds-bench.md`, and every decision with its reasons is in `docs/ds-log.md`. This file is the
summary and the to-do list.

## Far ring visual pass (2026-12-11 late, session 01SYyPZMvN): read this first

Shots `run/shots/2026-12-11/<build>-{nopack,flux}.png` (spawn, y=300, pitch 15, `ds_far_fill.py --tp-x 0
--pack ...`); Daniel's own shots of the v3 build in `run/shots/2026-12-11/user/`.
- 31e6217021 (v1): walls on every height step (the "walls only for cliffs" rule let sky show through as white
  slivers at coastlines), LOD Bayer dither-out at its reach removed, per-cell brightness grain removed, water
  sub-samples count as one colour in the cell's mode pick.
- 9bfbb92e26 (v3/v4): **one approach for packs and no packs.** Ring geometry moved to
  `shaders/include/far_ring_geom.glsl`; the native vsh includes it, and the far ring pipeline carries a
  `PackBinding` (dh_terrain slot, aux DH depth, stencil mask) whose prelude is the same file with names spelled
  out (preludes are parsed alone: no `#define`, binding defines don't apply, `gl_VertexIndex` is uint there).
  Under Fluxxy the ring now gets the pack's gbuffers, lighting, fog; no smearing, no dark blotches, and its flat
  water fills where LOD water is missing. `dhFarPlane` = max(Iris value, far terrain distance capped at 65,536)
  (`pack_far_plane`), so the ring is no longer cut at ~2.9k blocks. `DS_FAR_RING_PACK=0` still turns it off.
- v4: Daniel's shots showed 32-block ring boxes over vanilla terrain and over the LOD next to the player. Ring
  cells whose centre is inside vanilla's loaded square are dropped, and inside the LOD reach the ring sinks 1.5
  cells so the LOD always wins (still visible where the LOD has not filled).
- Not done: finest ring cell = coarsest LOD cell (ring level 0 is 32 blocks), surface rules per column
  (badlands bands, stone cliffs), AO fade, spruce canopy cells near-black next to snow, the hard cut at the
  vanilla square while the LOD fills.
- **Parked by Daniel (2026-12-12 via another session):** far terrain may stay low-res; blocky far terrain with
  seed-placed trees (SeedGen-like) is for later. **New focus: the near LOD just past vanilla** — after load or
  /tp it shows a gap or giant blocks for a long time; target coarse first, normal terrain within ~0.5 s:
  (1) keep drawing the coarse parent until children are ready (gpu_arena.rs ~1002: a d0 section draws only
  when all 8 siblings are done), (2) nearest-first generate/ingest/mesh/upload, drop superseded builds, upload
  cap scaled by backlog (render_bridge.rs ~836), (3) GPU generation for the near rings, (4) meshers fed,
  throttle not starving near work. Check with shots at 0.25/0.5/1/2 s after load and /tp.

## NEXT JOB: prepare the public GitHub release (not started; read this first)

Daniel's brief (2026-12-12): prepare the public release of Distant Sunrises. No helpers, short test runs.
- **Push nothing public.** Work in a new branch or worktree; never rewrite ds-perf. When ready, push only to a NEW
  PRIVATE repo `ejux/distant-sunrises` (`gh repo create ejux/distant-sunrises --private`, not a fork: forks are
  public), then stop and report: repo URL, what was scrubbed, the numbers, blockers.
1. Legal: keep LGPL-3.0 (LICENSE.txt, LICENSE.LESSER.txt, modification notices); credit arismoko/distant-sunrises
   (Ari's port) in the README; check each third-party file's license (LICENSE-LOGOS.txt too). Nothing from Voxy and
   no mention of Voxy, Mobius or any other project. If the mod needs unreleased engine changes, tell Daniel instead.
2. No personal info beyond the GitHub page (ejux): scrub paths, usernames, machine names, emails from code, docs,
   logs, configs, screenshots. Squash into a few commits authored by ejux's noreply address
   (`gh api user` -> `<id>+ejux@users.noreply.github.com`).
3. No Claude: no Co-Authored-By/Claude-Session lines (every ds-perf commit has them, so squash fresh), no mention of
   Claude or AI anywhere (this handoff mentions session ids: do not ship docs/ds-handoff.md).
4. Benchmarks, same seed and /tp spot: DS off / Ari's original / this version: time until the view looks complete,
   time until all tiles are done, worst frame, 1% low, memory. Short runs (`tools/ds_far_fill.py`, recipe below).
   Simple PNG charts + a plain-language table.
5. README: shader screenshot on top (Fluxxy: `run/native-p1/shaderpacks/fluxxy_shader-1.0.0.zip`), what it is,
   features in plain words, benchmarks, install/build, now being worked on (keeping finished tiles, real cliffs,
   cheaper biome search), credits, license.
6. A release zip.

Found so far (quick checks, mod folder `extras/mods/distant-sunrises`):
- **Blocker to raise first: unreleased engine change.** The GPU-time pacer (8eda73823c) uses
  `ClientFrameStats::gpu_time_ns`, added on ds-perf in `crates/sunrise-mod-vocab` + `crates/sunrise-client-gameplay`
  (4 files, +10 lines). Released engines lack it: either ask Daniel, or make the mod build without it (it already
  falls back to the frame-time Pace when the reading is None, but the field must exist to compile). The mod depends
  on `sunrise-mod-api` by path (`../../../crates/sunrise-mod-api`): a standalone repo needs a published/git dep.
- **Voxy:** 21 files mention voxy/mobius, including 8 shaders named `voxy_*.csh/.vsh/.fsh`, `src/bakery.rs` and
  README.md. Each needs checking for origin: rewrite or remove if derived, rename if only the name.
- No "claude"/"anthropic" string in the mod folder; no "Daniel", user paths or email found by grep (check
  screenshots/logs/configs and git metadata separately).
- Licenses present: LICENSE.txt, LICENSE.LESSER.txt, LICENSE-LOGOS.txt; code_of_conduct.md, README.md exist.

## GPU-resident LOD: build progress (2026-12-12, session 01SYyPZQPy): read this first

All six design steps are in; the GPU-resident ring is the default LOD (setting "Octree LOD", `octree_lod`, off;
`DS_LOD_SOURCE=gpu|octree` overrides). Octree path untouched behind the setting.
- 690e317115 step 1: the far-gen kernel (`ds_far_gen.csh`, `ring.x == 1`) samples and colours ring cells straight
  into the level rings (`far_gen_gpu::lut_words` per-biome table); CPU only picks tiles (`far_ring::take_gpu_jobs`,
  nearest first in each level's own cells) and marks them written. No readback, no CPU sampling, no row uploads.
- 96439539e5 step 2: level 0 = 1 block, 18 levels (`far_ring::base_shift`), reach >= LOD distance. A coarse cell
  hides only where the finer level's tiles over it are written (`FarLevel.finer_tiles`, `far_finer_covers` in
  `far_ring_geom.glsl`); coarse tiles under a written finer window skipped (`covered_by_finer`); no sink in GPU mode.
- cf12a79528 step 3: small moves dispatch only the strips a window gains (`entered_strips`), jumps drop all tiles.
- ccb1b1ce45 step 4: canopy crowns rolled in the kernel (`canopy_covered` = `canopy::canopy_run`) on levels up to
  128 blocks, raised 5-8; water flat at 63 with depth tint (step 1).
- e3cdda476d step 5: setting; GPU mode forces distant generation off (loaded chunks still ingested). Also fixed a
  lock-order deadlock (far-ring worker vs render thread over far_gen_gpu's `SHARED`): neither side nests them now.
- 8eda73823c step 6: `ClientFrameStats::gpu_time_ns` (engine: the always-on GpuTimer's last reading, set in
  `game_client.rs`); `far_gen_gpu::GpuPace` grows ring cells while frame GPU time stays under quietest x1.25 + 2 ms.

Check recipe: `python tools/ds_far_fill.py --exe run/ds-bench/bin-<label>/sunrise-official.exe --label <l> --quick
--tp-x 100000 --y 220 --pitch 25 --shots 1,3,10 --watch 11 --no-poll` (+ `--frame-log --shots ""` for frame times,
`--fly-z 400 --fly-secs 8` for flying, `--no-tp`, `--pack run/native-p1/shaderpacks/fluxxy_shader-1.0.0.zip`).
Frame-log columns: `ring_jobs`, `ring_cells`, `g_ring_missing`, `g_ring_budget`, `g_gpu_us`. Shots `run/ds-shots/r*`.

Where it stands (bin-r6, /tp 100000): frames smooth (worst 78 ms, 1% low 25.5 fps over 14 s, no shots), Fluxxy and
`--no-tp` fine. **Not yet met: whole view sharp in ~3 s.** The fill is GPU-bound: each ring cell runs the whole
surface program + biome search; ~2k cells/frame take the frame's GPU time from ~9 to ~25 ms, so ~130 tiles/s,
~1.1k of ~3.1k tiles missing at 14 s. Loosening the pacer only costs frames (tried, reverted).

Cost cuts (same session, later):
- `DS_RING_NO_BIOME=1` (cost switch, biome 0): the whole ring fills in < 2 s, so the biome search was nearly all of
  a cell's cost.
- c2ecf4c2f8: climate parameter points as a search tree (`far_gen_gpu::climate_tree`, kernel `biome_search`, exact,
  self-checked against the scan). Fill ~2.3x: all tiles at ~9.5 s after /tp 100000 (was ~1.1k of 3.1k missing at
  14 s); median frame 9.8 -> 7.3 ms, 1% low 25.5 -> 29 fps.
- 24e3606f51: for 6 s after a jump the ring stands in over vanilla's square, 4 blocks under it (no more air under
  the player after a /tp). The 6 s is a guess (`VANILLA_LOAD_SECS`).

Session 2 (2026-12-12, after the usage reset). Shots of every run: `run/shots/2026-12-12/<run>/`.
- a1b0477ec5e: air under the player from high up: after the 6 s stand-in, the ring cut vanilla's square although
  vanilla skips sections farther below than its reach. The cut now also needs the cell within reach vertically
  (r9hi gap at 10 s, r10hi none).
- Cost switch `DS_RING_NO_BIOME=2` (climate noises run, no search): fill ~2 s. So the *search*, not the noises, was
  the cost. 5a77b229040: search nearest child first, pruned before the push: fill 9.5 -> ~6 s.
- Tried and reverted: a workgroup warm start (thread 0 searches, the rest start from its fit): 6 -> 7 s, the serial
  first search costs more than the pruning saves. Biome per quart (fine levels): skipped, vanilla's biome zoom
  jitters each block among 8 quarts, so cells cannot just share, and it helps 2 of ~12 levels.
- 5b9ae1abe01: on-screen tiles first (`View.look`, x4 for tiles outside the view cone). View looks complete at 3 s
  after /tp 100000 (r14s), all tiles at ~6 s; worst 83 ms, 1% low 26.8 fps, median 7.3 ms.
- Daniel's play photo (mid/far all one pinkish grey, a sky wedge under a big slope): the wedge matched the
  high-camera gap above (fixed). The pink colour was **not reproduced** (r9hi, r10hi, r10in, Fluxxy r9hiflux and
  r10influx all show green/sand/snow). The LUT (`lut_words`) comes from `colors::block_color` at program build,
  so a resource pack or world with other biomes could change it: ask for his pack, world and position.
- Still seen: at 1 s after /tp a patch of sky through vanilla's half-loaded water under the player (r14s 1 s, gone
  at 3 s).

Floor estimate (/tp 100000, ~3.1k tiles x 1024 = ~3.2M cells, pacer at ~15 ms GPU/frame): surface only ~2.1M cells/s
(< 1.5 s), + climate noises ~1.6M/s (~2 s), + tree search now ~0.55M/s (~6 s). On-screen first needs ~40% of the
cells for a sharp view: ~2.4 s now, ~0.8 s at the noise floor. So the 3 s view goal is met for this view; making
the whole ring ~3 s needs a ~3x cheaper search.

Next, ranked:
1. Cheaper search: per-thread warm start over 2+ cells per invocation (own previous pick as the bound, no barrier);
   or a shallower tree with wider leaves scanned linearly (less stack, less divergence). Measure with the switch.
2. Coarse-first refine: sample a level at half resolution first (1/4 of the cells), draw it, refine later.
3. Build coarse levels by downsampling finer results where the finer window covers (heights match below 128-block
   levels: no band limit there); today those tiles are skipped instead, so this only matters outside the window.
4. The ~60-110 ms spike ~2 s after every /tp is not the mod's: in r14fl's 83 ms frame the mod's own time is ~10 ms
   (render_wait 4.2 ms, legacy_spent 5 ms), g_gpu_us 4.6 ms, 2 server ticks; same with `DS_RING_NO_BIOME=1`. It is
   engine-side (likely chunk arrival after the jump): profile the engine, not the mod. Side note: `oct_saved` /
   `oct_dropped` still tick in GPU mode, so the octree saver still runs (cheap here, but unneeded).
5. Keep finished tiles across revisits and restarts (GPU ring kept per level + a disk cache of the 8-byte samples).
6. Replace the 6 s stand-in guess with vanilla's real loaded chunks.

Older next steps (session 1):
1. Still short of the 3 s goal (~10 s now). Measure the biome's remaining share again with `DS_RING_NO_BIOME=1`, then:
   biome once per quart (4x4 cells) on 1-2 block levels (shared in a workgroup, or a quart-resolution pass first);
   FINDTOP starting from the coarser level's height + margin instead of the top bound; fewer noise octaves on coarse
   levels (the band limit already drops some: `band_limited`, levels >= 128 blocks).
2. Replace the 6 s stand-in guess with vanilla's real progress (loaded chunks around the camera).
3. **Real cliffs:** the GPU program is vanilla's *preliminary* surface (`RouterField::ChunkSurfaceLevel`, an
   interpolated FINDTOP over 4-block cells), so the 1- and 2-block levels are sampled directly but still show no cliff
   finer than 4 blocks: the source is bilinear there. Real cliffs need a top search over `FinalDensity` with linear
   refinement between 8-block lattice points; the exporter (`sunrise-core/src/density/export.rs`) lacks BlendedNoise
   (base 3D noise), Beardifier (0 for LOD) and the cave samplers: port them to `export_eval.rs` + `ds_far_gen.csh`,
   export the final density next to the preliminary one, use it for levels 0-1. Until then the fine levels could use
   the 4-block corner path (identical result, 4x cheaper) if speed matters more.
4. GPU time reading is the frame's span (start to end timestamps), not our passes alone: a per-pass timestamp for mod
   compute passes (`gfx/mod_compute.rs`, `timestamp_writes: None`) would pace more precisely.
5. Not checked: memory (18 rings x 2 MB), the vertex cost of 12+ levels x 511^2 cells (F3 "Sunrise GPU"),
   `sunrise-client-gameplay` unit tests for the two edited `ClientFrameStats` literals (game build compiles).

## GPU-resident LOD: design for the next session (2026-12-12)

Daniel's decision: the whole view sharp ~3 s after load or /tp (SeedGen Vulkanite shows a whole seed in ~3 s),
smooth frames (judge by worst frame and 1% lows). Today's path (GPU sample -> readback -> CPU grid -> one-thread
octree ingest -> CPU mesh -> upload) fills the fine near ring in ~5 s and everything in 35-40 s: throughput-bound
by design. Build a path with no readback and no CPU voxels; keep the octree path behind a setting.

**Start from the far ring: it already is half of this.** `far_ring_gpu.rs` draws a heightfield clipmap from GPU
buffers with block-style tops and walls on every height step (`shaders/include/far_ring_geom.glsl`, used by
`core/ds_far_ring.vsh`), routes through the pack's dh_terrain with a `PackBinding` (`far_ring_gpu.rs:81`
`pack_prelude`, `render_bridge.rs:1773` `far_ring_drawn`), and sinks under vanilla/LOD. What's missing: (a) the
samples come back to the CPU for colouring (`far_ring.rs` RawTile -> colour -> 8-byte samples, `SAMPLE_BYTES`),
(b) its finest level is 32 blocks, (c) the CPU decides which tiles to fill.

Data layout (one clipmap, toroidal):
- L levels, cell 1, 2, 4, ... blocks; each level a 256x256 (try 512) ring texture/buffer centred on the camera,
  wrapped by world position (`x mod 256`), so a move rewrites only the strip that scrolled in.
- Per cell 8 bytes, same as today's ring sample so `far_ring_geom.glsl` keeps working: `height_u16 | tag<<16`,
  `rgb | flags<<24` (flags: water, tree canopy, valid). Water level and depth tint go in tag/flags.
- A per-level validity word per 16x16 block of cells (GPU-side), so the vertex shader drops cells not yet written
  and the next coarser level shows through instead (no holes, no giant blocks: a level is drawn only where its
  cells are valid, coarser levels fill the rest, the finest valid level wins per spot).

Passes per frame (render thread, inside the existing compute pass slot `far_gen_gpu.rs:418` `setup`):
1. Gen: `ds_far_gen.csh` (456 lines, surface program from `generator.gpu_surface_program()`) writes height + biome
   per cell straight into the level buffer, not into a readback slot. Cell-corner sampling keeps the one-lattice-
   corner fast path (`far_gen_gpu.rs:357` `surface_range`); level 0/1 interpolate from level 2 on the GPU (what
   `gen_worker.rs:766` `from_d2` does on the CPU now).
2. Colour: a second small kernel (or the end of the first) maps biome id + height to the surface block's colour
   with a biome LUT uploaded once (port `far_ring::surface_block` + the colour tables in `colors.rs` /
   `resource_colors.rs` into a 256-entry buffer: top colour, side colour, water tint, canopy tint).
3. Draw: the far ring pipeline, extended to the new levels; under a pack via the same dh_terrain binding.
- Order: nearest first by level: every frame finish the strips that scrolled in, then the finest level's
  invalid blocks nearest the camera, then coarser. The CPU only hands the kernel a list of block indices.

Per-frame GPU budget: measure with GPU timestamps if the host has them; otherwise pace by cells per frame with a
fixed budget (start ~64k cells/frame = 16 tiles of 64x64 at corner cost) and the frame-time back-off of today's
`Pace` (`far_gen_gpu.rs` ~245). Lesson from this session: a floor the pacer can't drop below cost 40 ms frames
(`FLOOR` 8 -> 2, 2ff62e8c63). Target: level 0..3 around the camera valid in ~1 s, all levels in ~3 s.

/tp and movement: on a jump larger than a level's extent, mark the whole level invalid (validity words to 0, one
clear) and refill nearest first; coarser levels keep showing what they can until refilled. Small moves scroll
the toroidal window and invalidate only the new strip. Dimension or seed change: drop everything.

Vanilla and the old LOD: draw under vanilla chunks as the ring does now (cells inside vanilla's loaded square are
dropped, `far_ring_geom.glsl`). Trees: canopy cells raised a few blocks with leaf colour where the biome has
forest (`canopy.rs` rules), no real trees. Setting `lod_source = gpu | octree` (default gpu); octree keeps the
existing pipeline untouched for fallback and multiplayer servers that send real LOD data.

Build steps, each committed with its check (quick 1 s / 3 s / 10 s shots after /tp, far ring off and on, frame
log worst frame / 1% low, Fluxxy now and then):
1. Gen writes into a GPU level buffer and the ring draws it (no readback) for the existing 32-block levels; CPU
   colouring replaced by the LUT kernel. Check: shots match today's ring, `gpu_tiles` readbacks drop to 0.
2. Finer levels 16..1 block with validity words and the coarser fallback. Check: 1 s / 3 s shots from y=220
   pitch 25 at tp-x 100000, no holes, no giant blocks.
3. Toroidal scroll + /tp invalidation + nearest-first block list. Check: flying shots, frame log.
4. Water (depth tint, flat surface at sea level) and canopy tint. Check: ocean and forest shots.
5. Setting + octree fallback; turn off octree generation when `gpu` (vanilla chunk ingest may stay for the
   seam). Check: `--no-tp` load, Fluxxy, memory.
6. Pacing by GPU time, worst-frame check during a /tp fill.

Scheduling code that carries over: nearest-first order (`lod.rs:870` `fill_order_key`, `lod.rs:839`
`with_previews`), the d2 tile cache idea (`gen_worker.rs:739` `d2_tile`). Open: the "fine detail-0 never
starts" question from the other session is answered by 81925bd18e (generated but never meshed: mesher queue),
not a scheduling bug.

## All LOD on the GPU pass (2026-12-12, session 01SYyPZQaw): earlier state

Daniel's goal: every LOD level from the GPU, detail 0 included; real chunks stay on the CPU; LOD only has
to look right. Real-looking near LOD ~0.5 s after load or /tp, smooth frames (judge by worst frame, 1% lows).
Checks: frame log + `ds status`, shots at ~1 s / ~3 s after /tp, now and then a `--no-tp` load and Fluxxy.

Ranked plan (from a read-only pass; state column kept current):

| # | Hotspot | Cost today | Fix | Check | State |
|---|---|---|---|---|---|
| 1 | `gen_worker.rs` ~887: GPU only for `detail >= 1`; d0 surface leaves run `sample_column_grid(Exact)` on the 5 CPU workers, 4 enqueues/tick while near loading (`lib.rs` ~1801), pool pause at 2 d0 jobs/worker (`gen_worker.rs` ~395) | the fine near ring trickles in over seconds (`g_near_fine` ~1.5k of 2.6k at 3.5 s) | d0 surface jobs (no feature stage) built from the **d2 ancestor's GPU tile** (a d2 tile spans 4x4 d0 sections at 4-block spacing, vanilla's biome resolution): heights bilinear, biome nearest, tile cached by d2 position; no tile yet: ask the GPU for that d2 tile once and cache it. Run on the GPU helper threads, outside the near-loading cap and the d0 pause. Trees stay the CPU upgrade pass. | `gen_done_d0`, `g_near_fine` per 0.5 s; shots 1 s / 3 s | **done** 257ff9ab01 (d0), 81925bd18e (d1 too; d2+ tiles on cell corners: 4x cheaper kernel) |
| 2 | `octree_ingest.rs` ~839 (d0) and ~1007 (coarse): water written **one voxel per `write()`**, each `write` 3-4 SipHash map ops (`bluemap`, `complete_sections`, `sections`, `dirty`) | deep ocean = ~40-60 writes per column x 4096: the ocean grids are the slow ones in the ~8 ms/grid actor cost (`actor_grids_us`), so the backlog cap stalls ocean LOD | per-voxel only for the top 15 water voxels (sky light varies), one fill below | `actor_grids_us` per grid; deep-ocean shot | **done** 257ff9ab01: d0 grid 8.0 -> 3.0 ms (`gpu_grid_ingest_timing`, ignored test); also Fx hasher on the store's position maps, stone only to below the lowest neighbour |
| 3 | deep ocean shows far-ring water near the player (handoff next step 1, play-test water patchwork) | most visible defect from high up | after 1-2, check whether it's only throughput; if not, trace an ocean column through `grid_from_gpu_with` -> ingest -> mesher | shot y=300 pitch 55 over tp-x 100000 | **done**: it was #7. Grids and meshes are right (`deep_ocean_gpu_grid_meshes_a_sea_surface`) |
| 4 | ~50 ms frames for seconds after /tp | 1% lows | frame-log split: DS upload / flush / tables (`PendingTables::Full` rewrites the whole atlas when new blocks appear, `render_bridge.rs` ~800), tree rebuild on arena grow (`gpu_arena.rs` ~1626), or vanilla | worst frame, 1% low | **mostly done** 2ff62e8c63: it was the GPU gen pacer floor (8 tiles/frame, GPU time the pacer can't see). 6 s after /tp: worst 172 -> 75 ms, 1% low 8.6 -> 20.8 fps. Left: arena growth (one 172 ms frame with a 32 MB grow copy), one 77 ms render wait on `lib.rs:323` while the server held `lib.rs:948` |
| 5 | GPU ~150 tiles/s, ~5 ms/tile (`far_gen_gpu.rs` `setup`): after 1 only d1+ tiles use it | caps coarse fill | batch only if the trace still shows the GPU queue as the limit | `lod_gpu`, queue length | not needed for near LOD (d0/d1 off the GPU, d2+ corners 4x cheaper). Far ring tiles now finish ~19 s after /tp (was ~10 s): a GPU-time pacer would win both back |
| 6 | children wait on in-flight ancestors (`lib.rs` 1392 `has_self_or_ancestor`) | ~0.3 s per level | after 1 a d0 waiting on its d2 is wanted (it reuses the tile); recheck only if the trace shows waits | | |
| 7 | **found while checking 3**: mesh dispatch runs only between ingest-actor iterations (`pipeline.rs` `MESH_JOBS_PER_THREAD`), ~40 ms each with GPU grids | meshers idle, dirty backlog 20k at 6 s: generated LOD never meshed (this was "deep ocean has no LOD") | queue 64 jobs/thread (was 12), 1024 empties per dispatch (was 256) | `g_mesh_dirty`, `g_near_fine`, shots far ring off | **done** 81925bd18e |
| - | checked, not hot: opacity string compares (`pipeline.rs` ~105, once per new block id), dense downsample copies (fixed f2d42d122c), fsyncs (`storage.rs`, save drain, not on the ingest path per grid); double RLE / per-voxel SipHash outside #2 only if the trace points there | | | | |

**Next, in order** (state at 2ff62e8c63, build `run/ds-bench/bin-g6`):
1. Ingest actor saturated (~70-90% busy on grids + propagation after a /tp): fine fill now waits on it. Options:
   ingest grids in parallel (per-section writes are independent across d0 stacks), or skip propagation for
   GPU levels that already have their own direct coarse sample.
2. Arena growth spike (32 MB copy in one frame) and the `lib.rs:323` render wait (server held `lib.rs:948`).
3. Far ring fill slower with the pacer floor 2: measure GPU time (timestamp queries, if the host offers them)
   and pace by it.
4. Play-test leftovers: the thin dark arc a third down from the horizon (LOD outer edge or ring seam, not
   checked); the water patchwork is gone in shots (`g5s`, `g6flux`). Tree upgrade pass is still CPU
   (`generate_area`) by design: trees aren't GPU work.
5. d0/d1 heights are bilinear from 4-block samples: smooth, no cliffs finer than 4 blocks. Fine for LOD;
   check the look at the vanilla seam in a play test.

Results so far (`ds_far_fill.py --quick --tp-x 100000 --y 220 --pitch 25`, scratch trace = sums per 0.5 s of the
frame log; shots `run/ds-shots/<label>/shots`): baseline n9 fine near ring 1.5k of 2.6k columns at 3.5 s and stays
there; g5 (81925bd18e) 1.9k at 2.5 s, all 2.6k at 5.5 s. Far ring off (`--ds-setting far_terrain_distance=0`): LOD
fills the whole view by 3 s (`g5s`); Fluxxy at 3 s fills to the horizon, no log errors (`g6flux`); `--no-tp` load
fine (`g6load`). Before, only sections with land showed (`g4s`, `oc2`). Trap: the engine caps a
mod's log at 100 lines, so diagnostics go in frame-log counters, not `log::warn!`. Status chat covers shots: shot
runs use `--no-poll`; frame-log runs without shots (each shot stalls the render thread ~0.4 s).

## Near LOD fill pass (2026-12-12, session 01SYyPZLMF): earlier state

Daniel's order: (1) near terrain sparse 1 s after /tp, (2) no gap (coarse parent until children are
ready), (3) nearest first in every queue + upload cap by backlog, (4) refine coarse, 2x, 4x. Target:
real-looking near terrain about 0.5 s after load or /tp, coarse first.

| Commit | What |
|---|---|
| ec3ae3521d | GPU coarse jobs on 32 `ds-gpugen` threads (they held the 5 CPU workers for the readback: ~45 jobs/s cap); near-loading 4/tick cap only for detail 0; **coarse previews** (each leaf's ancestors 1 and 2 levels up, octree levels only) in `DimensionLodStore::with_previews`; list order `fill_order_key` = distance / cell (d0/d1 as 4-block cells), previews before leaves, sections wholly inside vanilla's square last; urgent GPU tiles FIFO (were LIFO); frame_log `CTRS` was one short (**every gauge column in older ds-frames.csv is shifted one left**: `g_gen_in_flight` shows under `gen_area_window`, etc.) |
| 66e11341cd | mesh queue horizon lane nearest first by section width (was coarsest first); upload cap 1x..4x by backlog (`backlog_scale`); gauges `g_near_any` / `g_near_fine` (ring 16 chunks past RD, any detail / 2-block voxels or finer) |
| 950d92964f | back-pressure: no gen dispatch while the ingest actor has > 32 items (it fell 500+ behind on a plain load, meshers idle); `ds_far_fill.py --no-tp` |

Results (`ds_far_fill.py --quick --tp-x 100000 --y 220 --pitch 25 --frame-log`, scratch `trace.py` sums per 0.5 s):
- Near ring covered at some detail by 1.0 s; fine (<= 2-block) ~1.5k of 2.6k columns at 3.5 s. Columns beyond
  vanilla with LOD 23-30k at 1 s (baseline 7.7k), 50k+ at 4 s.
- (2) is the existing GPU rule (`gpu_arena.rs` `visible()`: a meshed parent hides its children until all 8
  resolve); the gap was parents that didn't exist near the player, which the previews now create. (4) is the
  previews: 4-block, then 2-block GPU tiles, then the exact CPU detail 0, each replacing the last.
- Load without /tp: fine with the back-pressure (loaded-chunk LOD 14.3k at 7 s vs 16.5k baseline, 4.2k without).
  Fluxxy: works, no errors (`run/ds-shots/n9-flux`). Shots `run/ds-shots/n9/shots`, `n4` (1 s / 3 s).
- Tried and reverted: urgent GPU tiles past the pacer (frames 130 ms, ~5 ms per 64x64 tile: **GPU budget is
  ~150 tiles/s**); distance / sqrt(cell) (no gain); priority pop in the gen pool instead of FIFO (fine coverage
  stalled at ~400, fewer mid islands at 3 s; suspect a starved ancestor job blocking its children through
  `has_self_or_ancestor`).

Play test (Daniel, 2026-12-12, build `run/ds-play-near/play.bat` = bin-n9 / 950d92964f, Fluxxy, seed 1234,
creative, RD 12). Shot `run/shots/2026-12-12/user/2026-12-12_00.01.00.png`: /tp 0 5000 0 after 20000 and 10000,
looking down.
- Land LOD fills the whole view under the pack, right down to the spot under the player (the old "empty middle
  disc from y=2000", issue (c), is gone here). Biomes read clearly: grass, sand, badlands orange, snow peaks.
- Water is the weak spot: LOD water only in blocky section-aligned patches (bright blue, mostly shallow and
  coastal); the open ocean between them is the flat dark far-ring water. Same root as next step 1 below; from
  high up it reads as a patchwork, so it's the most visible defect now.
- A thin dark arc crosses the view about a third down from the horizon: probably the LOD's outer edge or the
  far-ring seam. Not checked.
- F3: 32 fps at a 32 Hz fifo (vsync over the remote session, not a cost), shader pack GPU 8.0 ms (dh_terrain
  2.5, dh_water 1.6), Sunrise GPU 0.5 ms, server 4.1 ms/tick.

Next, in order:
1. **Deep ocean has no LOD near the player** (dark flat far-ring water shows through, light-blue LOD squares only
   where shallow; see `run/ds-shots/n6b/shots/tp05000ms.png` from y=300 pitch 55). Same as play-test issue (a)
   below. This is why `g_near_fine` stops near half on the tp-x 100000 spot. Check what the coarse/d0 jobs
   produce for ocean columns (GPU `grid_from_gpu_with` water spans, mesher output, empty-mesh retire).
2. Ingest actor cost: ~8 ms per coarse grid (`actor_grids_us`), single thread; it caps coarse throughput with the
   GPU. Parallelise grid ingest or make it cheaper; then raise `INGEST_BACKLOG_CAP`.
3. A detail-0 child waits for its in-flight preview ancestors (`has_self_or_ancestor`), a ~0.3 s chain per level;
   letting children start while an ancestor is in flight would shorten it (check ingest ordering first).
4. Frames run ~50 ms (20 fps) for seconds after a /tp in every build, baseline too: find out what (vanilla
   chunk meshing? GPU gen at 8 tiles/frame?) before raising GPU throughput.
5. Old items below: GPU heights are the router's preliminary surface (smoother), check the look at d1-d2.

## Near LOD after /tp (2026-12-12 night, previous session): earlier state

Check: `ds_far_fill.py --quick --tp-x 100000 --y 220 --pitch 25 --shots ... --no-poll` (spectator, ~40 s a run;
add `--env DS_FAR_GEN=cpu` for the CPU reference, drop `--no-poll` to log `ds status` into farfill.json,
`--frame-log` for frame times). Shots `run/shots/2026-12-11/near/` (`g1long.png`, `g3long.png` sheets).
- e458adcd74: coarse jobs (detail >= 1) sample the surface on the GPU (`far_gen_gpu::sample(.., urgent)`), turned
  into a ColumnGrid on the server thread (`pipeline::grid_from_gpu`); urgent requests jump the far-ring queue;
  the GPU pacer floor is 8 tiles/frame (it fell to 1 during the /tp chunk burst: ~100 tiles/s). `lod_gpu=N` in
  ds status. Result: more coarse LOD at 8 s than before, but still **nothing near for the first ~2 s** and giant
  flat coarse cells (white/yellow/green 64-128 block boxes) at 8 s.
- Found the ~2 s gap: on /tp ~80 old-spot gen jobs stayed in flight (holding pool capacity) and finished first,
  then the actor dropped each as out of range (`distant_dropped` counter); the new spot was only enqueued one
  for one as they freed up. Also the disk-load phase (lib.rs ~866) rebuilt the desired cache first, so the
  sampler's `recentered` branch (and its queue drop) never ran. Fix: `drop_stale_jobs` on either recenter drops
  waiting jobs and in-flight jobs beyond render distance (`GenWorkerPool::drop_in_flight_outside`). Frame log:
  first coarse uploads 0-0.5 s after /tp (was 2.5 s); `near/g9.png` (top before, bottom after, 1 s / 3 s).
- Trace recipe: `--frame-log`, then sum per 0.5 s: gen_enq_coarse, gen_done_coarse, distant_dropped,
  actor_grids_us, up_coarse, up_d0 (scratch `trace.py`, easy to rewrite).
- Measurement trap: each engine screenshot stalls the render thread 0.3-0.9 s (frame log: 908 ms frame right
  after the 0.25 s shot), so dense shot series slow down what they measure.
- Next, in order: (1) near LOD still sparse at 1 s: check enqueue rate (4 jobs/tick while near_loading) and
  nearest-first order, (2) keep coarse parents drawn until children
  are ready (gpu_arena.rs ~1002), (3) nearest-first queues + upload cap by backlog (render_bridge.rs ~836),
  (4) refine coarse, 2x, 4x so giant cells shrink fast; detail-0 near ring GPU surface first, (5) GPU heights are the router's preliminary
  surface (smoother than exact), fine for coarse, check the look at d1-d2.

## Takeover (2026-12-11 evening, new session): earlier state

Daniel's order: 1 far ring (coarse-first, GPU gen), 2 frame pacing, 3 finish and merge the paused
branches, 4 far-terrain polish + off-by-default GPU caves, 5 memory pass, 6 review, tests, release
prep on a clean `ds-release` branch. At most 2 helpers; local only; Co-Authored-By on commits.
Judge changes by 1% / 0.1% lows, worst frame, stutter count, memory (`ds_bench.py` summary now has
`low1_fps`, `low01_fps`, `stutters`, `p999`, `max`).

| Item | State |
| --- | --- |
| Uncommitted at takeover | none on ds-perf (parallel propagate 91d308c42d and canopy-2048 f47be7bc27 were committed); far-ring worktree had edits: committed |
| 1a far ring drawing | **done**, merged (6227633cd1). Shots `run/ds-shots/ff-C1/shots`, `far1`. 245 tests pass |
| 1b coarse-first, cores-2 | **done** (e0a8ff28e8). Coarse view about 2 s after /tp 100000, all levels about 32 s (CPU, 14 threads) |
| 1c GPU generation | helper running on ds-far-ring (worktree agent-a531c6f1b05b703f0) |
| 2 frame pacing | code committed (bc320cf3e3): render thread try_lock, 1 ms upload budget; **A/B bench pending** (needs no other game running) |
| 3 finish and merge | **merged** into ds-perf, 280 tests pass; in-game shots/benches still to do (BlueMap shots, seam stone edges, area-trees DS switch) |
| 4, 5, 6 | not started |

**2026-12-11 22:45 note via another session (Daniel: "yes please, also add the optimizations"):** the far ring
looks blurry; sharpness and speed list forwarded to the far-ring helper (flat nearest-filtered cells with one id
per cell, mode not average, finest ring cell = coarsest LOD cell and one source per spot, flat water layer, cliff
skirts + border overdraw, per-face shading, AO fade past 600 blocks, two-levels-coarser-first fill). Write own code;
only LGPL/MIT sources (DH, Nvidium, Bobby, Turbo, BlueMap, cubiomes) may be ported, keeping notices; Voxy and SeedGen
are not open source. **Before release (item 6): confirm no Voxy code was copied** (the base README calls the renderer
"Voxy-style" with Voxy's quad layout and voxy_* shaders; Voxy is all rights reserved).

**PAUSED 2026-12-11 night at Daniel's request (usage nearly out). All helpers stopped, nothing running.**
State of ds-perf (HEAD ba7c902535 + this note): items 1 (far ring: sharper ring, coarse-first CPU fill, GPU generation
merged; coarse view ~3 s after /tp, all tiles 9.6 s on GPU) and 3 (five branches) merged, 283 tests pass.
**Play-test issues found 2026-12-11 night (build `bin-play`, ds-perf 79ef65cbba, Fluxxy, run/ds-play-night/home/screenshots):**
(a) Sky-coloured empty floor under the LOD at y=140/373/1265: distant LOD terrain floats, no ocean water or seabed beyond the
vanilla chunk edge (shots 18.56.11, .16, 18.55.09). (b) Real water ends in a zig-zag at the loaded-disc edge: suspect the
ds-seam-edges change (translucent LOD hidden over the whole loaded disc); bisect by reverting 2a619e1bb1. Earlier build
`water-flux1` showed LOD ocean fine under Fluxxy. (c) Looking down from y=2000 the middle disc under the player is empty
(18.55.41/.54). (d) Far ring is not drawn under a shader pack (known, pack routing not built). (e) F3 shows 32 fps with the
pack, shader pack GPU ~8 ms: check vsync vs real cost. Launcher: copy sunrise-mods.txt, sunrise-graphics.txt and shaderpacks/
from run/ds-play-tonight/home into a new home or DS and the pack are missing.

**Far ring under a shader pack, findings (2026-12-11 night, Fluxxy, bin-play):**
- Ring off under a pack (original gate in `far_ring_drawn`, render_bridge.rs): no smearing, but an empty ring of sky-coloured
  floor between the loaded chunks and the far LOD while the LOD fills (and nothing under the player from y=2000).
- Ring on under a pack (`opaque_stage(host.shader_pack_active())` in `prepare_draws`): huge bright vertical streaks
  ("texture smearing") in tile-wide strips. Cutting cliff walls under a third of the cell (ds_far_ring.vsh, `abs(h2 - h) <
  max(0.35 * spacing, 0.01)`) did NOT cure it (smearing came back with the ring on). Tops also render darker than the LOD.
- Theory: the pack linearises LOD depth with a finite dhFarPlane ((rd_blocks + 512) * sqrt2, see `submit_pack_uniforms`);
  the ring writes infinite-far reversed depth (`clip.z = cam.y` in the vsh) out to 33M blocks, so pack passes that
  reconstruct positions from depth (SSR, fog, shadows, SSAO) smear. Attempt 1 (commit after b3ee7b5062): under a pack the
  fragment shader discards ring pixels past dhFarPlane (`misc.w`, FrameInputs.max_distance). Untested by shot.
- If that fails: route the ring through the pack's dh_terrain program with a DH-style vertex format and finite-far depth
  (the plan in docs/ds-far-ring.md "Untested and open"), or draw the ring natively only before the pack's deferred pass.
- Env switches: `DS_FAR_RING_PACK=0` turns the ring off under a pack.

Resume list, in order:
1. Frame pacing A/B bench (item 2 code is in bc320cf3e3, unbenched): build before/after binaries, `--fill-cap 180`, compare
   low1_fps / low01_fps / stutters / max. Also the GPU-ring fill showed 1% low 25 fps and worst frames 200-250 ms after /tp
   (p99 20.0 vs 17.3 ms CPU): investigate before trusting the GPU default.
2. Item 1 leftovers: sharpness item 2 (finest ring cell = coarsest LOD cell, one source per spot), item 6 (surface rules /
   steep stone / badlands bands), compressed disk cache, "start two levels coarser", coarse view 3 s -> 1 s.
3. Item 4 (not started; helper was just beginning): area-averaged colour without blur, long-range shadows, no white haze band,
   far caves off by default via GPU 3D density. Branch ds-far-ring (worktree agent-a531c6f1b05b703f0), clean.
4. Item 5 memory pass: branch ds-memory (worktree .claude/worktrees/ds-memory), 3 commits (batched quad uploads, narrow
   palette indices, memory cap + VRAM report + F3 overlay) plus a WIP commit 0b073d0149 (untested, uncommitted work saved).
   No A/B numbers yet. Merge into ds-perf only after tests + numbers.
5. Item 3 leftovers: BlueMap stand-in shots (`tools/ds_bluemap_shots.py`, bin-bm), seam stone-edge fix, area-trees DS switch
   shots; ds-coverage worktree has a WIP commit (98f27a121d, tests, untested).
6. Item 6: review, tests, `ds-release` branch (no other mod/project names, no personal info, GitHub noreply email, 3-way bench
   with charts, README, zip). Confirm no Voxy code was copied.

Game lock: helpers create `run/game.lock` (mkdir) around any game run; only one game at a time.
Older helpers' pause (below) is superseded: those branches are being finished by the item-3 helper.

## Queue from 08:38 (2026-12-11), Daniel via another session: work top to bottom

Same rules: local on ds-perf, one commit + one 180 s bench per item, verify before building,
log reverts, note items needing Daniel and move on.
1. Fluxxy water: engine skips vanilla sections past RD in 3D when DS + pack are on, behind an OFF-by-default setting.
2. Skip uniform sections: already done (0ed9ebc mesher, f2d42d122c downsample, ingest uniform-air skip).
3. Bitmask meshing: already done (1302d60).
4. Parallel parent rebuilds (propagation) across worker threads.
5. Far-terrain disk cache + a clear-cache option for cold benches; check d5/d6 wait for disk reload.
6. Engine: bulk biome reads as ids, storage id (caa24c741c exists, DS not using it), surface-only height search.
7. Fake far ring: low-res seed heightmap past the voxel LOD, biome colour + darker tint for trees, fog blend.
8. BlueMap far-terrain source (port from R/bluemap.rs before 172342a).
Progress (10:20): 1 e9f0a7e6b1, 4 91d308c42d, 5 2cbc40e754, 6-biome c3fc9dfae3, 2D canopy
f47be7bc27. Benches paused by Daniel (redo later). Next: parallel helpers in worktrees, one
branch each (see ds-log "parallel helpers").
Also answer: does the canopy fill all 2048 chunks (screenshot). Extras if time: water seam,
stone at section edges, memory limit setting, shot set as regression check, another seed/RD bench.

## Update 02:05 (2026-12-11): visual fixes done

| Commit | What |
|---|---|
| 83ee8a989b | LOD mask only within vanilla's 3D reach: no ocean holes looking down from high up |
| 006d12dd7b | No stand-ins more than ~2 levels too coarse: empty instead of giant cubes |
| bfce7f4c35 | Real trees to RD + 32 (was RD + 4); LOD cap 2048 chunks |
| 1bbcc0e166 | Stand-in forest canopy past the tree ring (`canopy.rs`) |
| 4659c874b2 | Fluxxy LOD water: cause logged; fix needs an engine OK (see ds-log) |

Numbers: see ds-log (tree ring +12 s to 90% fill, no frame cost; 2048 costs +330 MB live heap / +830 MB committed,
P99 fine). Play build: `run/ds-play-tonight/play.bat` -> `bin-isempty`. Screenshots in
`run/ds-shots/` (`canopy`, `far2048`, `water-fluxxy`, `water-fluxA`, `early-*`).
Reverted: top-down mesh order (no visible effect).
Next (queued by Daniel): verify six code-read findings against local code, fix the ones that
hold (one commit + 180 s bench each), then opt-in engine surface-sweep start with parity test.

## Latest (2026-12-11, overnight session): read this first

**Done** (local on `ds-perf`, nothing pushed; numbers and reasons in ds-log.md):

| Commit | What |
|---|---|
| 4b645ff130 | Bench made repeatable (5 runs within 14 %) |
| 5dd8168360 | Ingest actor freed: cheap save mapping, one-pass `to_rle`, steady mesh dispatch |
| 65f463cb80 | Engine: `SectionSnapshot::blocks_into` / `light_into` (bulk section reads) |
| edd7168ca0 | Coarse regeneration loop fixed (eviction margin = parent diagonal), bulk ingest, `set_cached` |
| 417145b51f | 12 mesher jobs per thread (meshers ran dry between actor iterations) |
| f2d42d122c | Cheaper mip downsample (no dense copies, uniform children in one step) |
| 0652e1d3b5 | Kept cache trimmed only when due or over budget (neutral) |
| caa24c741c | Engine: `SectionSnapshot::storage_id` (unchanged-section check; not used by DS yet) |

Reverted: hold-until-publish for `PENDING_DISTANT` (no effect), eviction scan gate (not neutral).

Bench (seed 1234, RD 12, far 128): session start, median of 5 (`m2`) vs final build, median of 2
(`finr1`, `finr2`; runs 3-5 stopped at Daniel's request):

| | m2 | final |
|---|---|---|
| Latency p50 (chunk to screen) | 13,576 ms | 223 ms |
| Full-detail sections/s | 15.4 | 51.1 |
| Frame P99, flying out | 18.8 ms | 15.7 ms |
| Ingest per chunk | ~3.3 ms | 0.5-1.1 ms |
| Coarse jobs in a 180 s fill | 2,145 (90 % repeats) | 211 (0 repeats) |

Cost: about 600 MB more live heap (far coarse terrain stays resident instead of regenerating).

Play build: `run/ds-play-tonight/play.bat` (bin-fin, commit caa24c741c, Fluxxy picked).
Screenshot tool for A/B visual checks: `tools/ds_shots.py`.

**Left, in Daniel's order** (from his play test, screenshots in `run/ds-play-tonight/home/screenshots`):
1. Ocean holes without shaders (square tiles with sky showing); check pre-eviction build g3 vs now.
   Also the dark seam where vanilla and LOD water meet, and open section edges showing stone.
2. Shader (Fluxxy) LOD water missing at some positions and heights (seabed shows instead).
3. Hide coarse sections far too big for their distance; leave the spot empty instead of cubes.
4. Trees past render distance: real trees in the first ring past vanilla, cheap fake canopy in
   forest biomes beyond; measure the cost.
5. Far-distance cap to 2048 chunks: add the coarse detail levels it needs; measure memory, fill
   time, frame P99 once.
Then a fresh play build, smoke test, short summary. Proposed engine additions (not done): bulk
biome slot reads, coarse sampler solid/air run skipping.

## Remind Daniel when the optimization steps are done

Parked by Daniel on 2026-12-09. Don't build these until optimization steps 0-6 are finished, then
remind him:
- **BlueMap far-terrain source.** Port it from `R/bluemap.rs` and `R/bluemap_detect.rs` at the
  commit before 172342a, with a per-server address setting and opt-in auto-detect.
- **Visited-chunk cache for multiplayer servers** (surface columns).
- **LOD Server Support client** (protocol from github.com/VoX/lod-server-support, MIT).
- **Fluxy's GPU cost** and the four Fluxy visual checks.

## Visual bug: stuck coarse cubes (fixed 2026-12-10)

Giant translucent coarse cubes over vanilla terrain came from coarse parents that could never hand
off (34 at the spawn, now 0; details in ds-log.md). `/ds handoff` prints the blockers. The LOD is
masked over loaded vanilla chunks. Open: bench noise (latency varies ~5x between identical runs).


## Optimization plan progress (Daniel's steps 0-6, started 2026-12-09)

- **Step 0, fair baseline: done** (ds-bench.md "Step 0"). Against the old LOD:
  - DS matches it at any detail (257-299 vs 232-282 new far columns/s).
  - It trails at full detail (29 vs 36/s).
  - Latency is much worse (p50 4-5 s vs 0.5-0.7 s) and P99 is 2x (12-14 vs 6-7 ms at 4K).
  - RAM per column is a third (11-12 vs 31-32 KB).
  - Targets: above 70 full-detail columns/s, below 11 KB per column, P99 at most 13.8 ms out.
- **Step 1, code study:** the reading is done (four reports, key claims checked in code). No
  `docs/ds-model.md` yet. Session B's research (`../ds-research/docs/research/summary.md`)
  covers most of it.
- **Step 2, surface mode: done.** "Far Terrain Detail" and "Surface-Only Beyond" settings.
  - Surface everywhere past the vanilla edge: median latency 5.5 -> 1.5 s, full detail
    28.5 -> 34.2/s.
  - Features up to render distance + 4 (the current default) keeps the first ring slow.
  - **Open for Daniel:** should the default distance be the render distance itself?
- **Done since** (ds-fill-recon.md has each):
  - Coarse jobs take 84 % of generation time (about 320 ms each), which makes the coarse sampler
    (step 3) the generation lever.
  - Reverted, no gain or worse: mesh top-ups between ingest sub-batches, a loaded-chunk intake
    budget, per-chunk publishing.
  - Kept: dispatch counters, RAM gauges, legacy store eviction (-30 MiB on 4,000 blocks, bounded
    from then on).
- **Display is 1080p again** since `subb2`. Compare P99 only within the same resolution. Latency
  medians need 2-3 runs (single runs vary 2.4 vs 4.1 s).
- **Next:**
  - Per-hop latency stamps (step 6), to find why the 2.9k dirty queue drains at only about 357/s
    while meshers idle.
  - The coarse sampler (step 3).
  - The unaccounted 430 MiB of RSS.
  - Retry look-ahead only after step 3. sunrise-world changes for the sampler are approved; ask
    before any other engine change.

## Current state (desktop PC, 2026-12-09)

- Moved to the desktop (i9-11900K, 32 GB, RTX 3070, monitor 1920x1080). Laptop numbers don't
  compare with it; everything below the "Laptop" heading in ds-bench.md is laptop-only.
- All 217 `distantsunrises` lib tests pass (1 ignored: `mesher_timing`).
- Flight stutter: cause found and half fixed. The server thread held DS's `rt.inner` mutex for up to
  42 ms in `ingest_chunk_snapshots` while the render thread needed it every frame. Legacy ingest is
  now budgeted and locked per batch: out-flight P99 14.78 -> 12.58 ms at 1080p, fill unchanged. The
  old LOD is at 7.1 ms. Audit, evidence and verdicts: `docs/ds-stutter.md`.
- **Display check first:** since midday Windows reports only a virtual 1280x720 `WinDisc` display
  and the game's borderless fullscreen came up at 3840x2160, so the afternoon runs are 4K
  (labelled in ds-bench.md). Reconnect the monitor as primary (or check its size with the
  PowerShell `System.Windows.Forms.Screen` query) before any 1080p run; ds_bench.py records
  `renderer.size` in summary.json.
- Chunk coverage, in chunk columns (16x16 blocks), for DS and the old LOD in one unit (frame log
  columns `chunks_*`; old LOD branch `oldlod-coverage` in `sunrise-oldlod`, already built into
  `run/ds-bench/bin-oldlod`; summary.json `chunks`). After the fill DS covers the same ground as the
  old LOD (55.8k vs 54.9k) and 4x the full-detail area, but in flight it adds 4.3 full-detail
  columns/s against the old LOD's 56, and its covered ground halves at the far end (28.3k vs 55.0k).
- Partial node-table upload and an upload time cap: measured A/B, no change, reverted (bde28f2 /
  09be478).
- New diagnostics: `DS_FRAME_LOG=<csv>` (or `ds_bench.py --frame-log`) writes one row per frame
  (`src/frame_log.rs`); `tools/ds_frame_spikes.py run/ds-bench/<label> [--spike-ms 0]` matches
  spikes against it. `rt.inner` is a `TimedMutex` (plain lock when the log is off).
- `ds_bench.py` / `ds_fluxy.py` take `--fullscreen --width 1920 --height 1080` (1080p borderless,
  what Daniel plays at; all new rows and every GPU/Fluxy measurement use it) and `--resources`.
  Resources: the installed dev build's prepared folder (see "How to run the tools").
- The Fluxy checks are still half done (`nodh`, `oit` not run; screenshots not reviewed).
- `docs/DS_DONE.md` doesn't exist. The Stop hook lives in `C:\Users\Daniel\dev\distant-sunrises\.claude\`
  and only blocks stopping while `.claude\away` exists there.
- Local side branch `ds-shadow-traversal`: the parked shadow traversal.

## Results

### Desktop, 1080p borderless (single runs)

| Run | Fill first / t50 / t90 / settle | Flight out P50 / P99 | Flight back P50 / P99 | Hold P50 / P99 | GPU fly / hold | Peak RSS |
|---|---|---|---|---|---|---|
| `old-lod-1080` | 0.1 / 24 / 143 / 205 s | 2.97 / 7.11 | 2.33 / 6.45 | 1.01 / 2.44 | 0.70 / 0.54 | 4,039 MB |
| `head-1080` (609f791) | 0.1 / 82 / 118 / >600 s | 3.71 / 14.49 | 3.09 / 8.91 | 2.46 / 6.50 | 0.88 / 0.56 | 2,623 MB |
| `lockbudget-1080` (current code; HEAD adds diagnostics only) | 0.0 / 83 / 119 / >600 s | 3.58 / 12.58 | 2.99 / 8.35 | 2.36 / 6.62 | 0.85 / 0.55 | 2,665 MB |

720p rows (`old-lod-pc`, `head-pc`) and the instrumented `framelog-1080` are in ds-bench.md.

### Laptop (not comparable with the desktop)


Frame columns are P50 / P99 ms. "Fill" is first / 50% / 90% / settled. Single runs. Noise on this
laptop: P99 ±3 ms, GPU ±0.3 ms, RSS ±1.2 GB, t90 ±50 s.

| Run | Fill | Flight out | Flight back | Hold | GPU fly / hold | Peak RSS |
|---|---|---|---|---|---|---|
| `old-lod` (old far terrain) | 0.1 / 51 / 290 / 479 s | 9.44 / 16.06 | 11.87 / 21.34 | 9.02 / 12.21 | 7.56 / 7.35 | 5,560 MB |
| `base` (PR head) | 0.2 / 79 / 161 / >600 s | 7.13 / 42.65 | 7.63 / 24.38 | 6.33 / 18.21 | 5.08 / 5.78 | 4,511 MB |
| `bitmask` (**current HEAD**) | 0.3 / 95 / 192 / >600 s | 8.81 / 44.28 | 8.20 / 25.53 | 6.60 / 16.34 | 7.00 / 4.98 | 3,158 MB |
| `rev-fluxy` (HEAD minus bitmask, Fluxy) | 0.1 / 106 / 186 / >600 s | 72.90 / 124.93 | 76.96 / 102.83 | 74.11 / 82.66 | 67.33 / 69.53 | 4,532 MB |
| `nods-fluxy` (Fluxy, DS off) | – | 45.99 / 63.87 | 45.92 / 60.99 | 44.42 / 47.57 | 41.88 / 40.64 | 3,501 MB |

`base` isn't a fair comparison. Its per-voxel mesher finished only ~690 sections in the run (8 MB of
quads); HEAD meshes and draws ~4,400 (42 MB). Most of HEAD's extra frame and GPU time is drawing six
times the terrain. `DS_MESH_ORACLE=1` showed both meshers produce identical output.

**Invalid rows.** From `count` to `budget`, the game refused DS's cmdgen pipeline: the layout
declared `RenderQueue` read-only and the shader writes it. Those rows are struck through in
ds-bench.md. 6949da5 fixed it, and the binding test now checks `readonly`. Every decision taken on
those rows was measured again.

### Per item

| Item | Outcome | Evidence |
|---|---|---|
| PR regression: PIPELINE.lock() | Already fixed upstream (ingest actor, dfa4f71) | ds-log |
| PR regression: VOXY_MAX_SECTIONS prealloc | Already fixed upstream (arena grows from 16k, f991388) | ds-log |
| PR regression: per-column biome Strings | **Still open.** The fix (premap dedup, f083959) makes flight P99 worse: `srv2` 62.7 vs 44.6 ms | `rev` vs `srv2` |
| 3.1 Count-driven indirect draws | Kept (569480e) | flight P50 9.21 vs 10.07, GPU 7.28 vs 8.34 (`fix` vs `fixnocount`) |
| 3.2 Clipmap planner | Not built. Plan rebuilds take 0.2–0.4 ms. A covered-leaf memo cut the re-scan 12x but moved no frame number, so it was reverted | fill-trace, `memo` |
| 3.3 Two-phase Hi-Z | Not built. Ceiling: 0.8 frag/px for the whole world pass without a pack (<1 ms to gain); under Fluxy it could gain at most part of `dh_terrain`'s 4.8 ms | `gpud`, `gpud-fluxy` |
| 3.4 Near-to-far order | Reverted (3c2bb42) | hold 11.22 / GPU 9.01 with it vs 6.23 / 4.87 without |
| 3.5 Uniform-section fast path | Kept, inside the palette mesher (0ed9ebc) | mesher 2,002 → 534 µs/section |
| 3.6 Incremental mips, early exit | Kept (06cdc58); covered by tests, no separate bench | – |
| 3.7 Bitmask greedy + dense block table | Kept (1302d60): 30% less mesh CPU (541 → 374–390 µs), identical quads; the frame table is neutral. **Revert 1302d60 if frame time is the only bar** | `mesher_timing`, `bitmask` vs `rev` |
| 3.8 Shadow traversal + cascades | Not kept; parked on `ds-shadow-traversal`. Cascades don't apply (Fluxy owns one 2048 map over 112 blocks) | flight P50 76.5 vs 72.9, GPU 70.2 vs 67.3 |
| Upload budget (1 MiB/tick) | Dropped | within noise; client upload 0.3 ms, node-tree flush 2.5 ms per tick |

### Fluxy checks (`bitmask` build, `run/ds-fluxy/<label>/`)

| Setup | Ran | Log errors | Resize | Notes |
|---|---|---|---|---|
| `nopack` | yes | 0 | ok | screenshots not reviewed |
| `fluxy` | yes | 0 | ok | pack_bound 1/1/1 (dh_terrain, dh_water, dh_shadow linked); screenshots not reviewed |
| `nodh` | **no** (stopped for the move) | – | – | – |
| `oit` | **no** | – | – | – |

Two oddities in the `/ds status` of both completed runs, not yet investigated:
- `drawn` is identical before and after the 1,000-block flight (step 06), which suggests the flight
  didn't move the camera or the counter is stale.
- After F3+T, `drawn` (4,426) is larger than `arena_sections` (3,261), so the frame stats probably
  aren't refreshed after a reload.

## Next steps, in priority order

1. **Restore 1080p**: the monitor as primary display (see Current state), then re-run
   `old-lod-1080`'s binary as `oldcov` and HEAD with `--frame-log` at 1080p so the coverage and
   timing columns have 1080p rows.
2. **Rest of the flight P99** (12.6 ms vs 7.1 ms for the old LOD at 1080p). On P99 frames DS's
   own measured work now explains little: upload ~1 %, flush 4-12 %, lock waits 8-12 %. The other
   75-85 % is outside DS's measured code. Next: time the engine side of those frames
   (`flush_mod_storage` per write, the laps around DS's hooks), which is engine work: ask Daniel
   first. On DS's side, the flush's CPU (`resolved_children_of` walks every resident section on
   every flush) is the one cost left to cut.
3. **Flight coverage and the flush: done.** docs/ds-fill-recon.md has every run.
   - Fill fixes (4, 1, cancel, 2): full detail in flight 3.8 -> 28 chunk columns/s, far end
     fully covered, no backlog.
   - Incremental node-table flush (`IncTree` in `gpu_arena.rs`, run `incflush`): flush per
     upload frame 2.1 ms -> 78 µs. P99 out / back / hold 13.27 / 7.76 / 3.82 ms, the best yet
     (the return is back at the pre-fix 7.77 baseline).
   - Next, in order:
     a. **CPU load preset: built, kept; Aggressive doesn't pay off yet** (runs bal, aggr,
        bal2, aggr2; ds-fill-recon.md "CPU load preset"). `thread_preset` now sets workers,
        meshers, ingest and upload budgets (3 threads left for the game). Workers run below
        normal priority, and a throttle backs off on server or frame overrun. Aggressive (9
        workers) generates 60 % more but fills only 8-15/s: the single ingest actor saturates
        and starves mesh dispatch. Fix that first (dispatch between chunk sub-batches, or split
        the actor), then re-bench Aggressive.
     b. **Velocity look-ahead: tried, reverted** (run `ahead` vs `bal`): full detail out
        28.2 -> 25.8/s. With saturated workers it delays the near ring. Revisit once
        generation has headroom.
     c. **Uploads spread across frames: kept** (run `frameup` vs `bal`): P99 out 14.47 ->
        13.76, back 7.38 -> 7.24 ms, same fill. Up to 4 sections per frame in `prepare_draws`;
        the tick keeps growth and tables.
     d. Surface-only full detail for the outer ring, if a fresh world still falls short of
        48/s.
     e. Ingest scan outside `rt.inner`, for lock waits.
   - `fill_trace.rs` and `mesh.rs` carry uncommitted changes that aren't from these sessions.
     They were in every bench binary from `fix4` on. Check them before committing.
4. **Retry the biome String fix** (f083959), then **Fluxy's GPU cost** at 1080p only, the visual
   checks (`nodh`, `oit`, screenshot review, the two `/ds status` oddities), `docs/DS_DONE.md`.
5. Skipped for now (engine, Daniel's call): `host.on(MOD_ID)` reads the mods overrides file on
   every call (ds-stutter.md #5).
6. Housekeeping: revert commits 83b313f, 58e3a27, 9382150 lack the Co-Authored-By trailer;
   `cargo fmt` differences in `fill_trace.rs`, `mesh.rs`, `octree_ingest.rs` from earlier commits;
   an `unused_assignments` warning in `mesh.rs:285`.

## How to run the tools

Prerequisites (Git Bash, from the repo root):

```sh
# game resources: on the desktop, reuse the installed dev build's (pass with --resources):
#   RES="$APPDATA/sunrise/launcher/versions/dev-2026-12-02-814d486/.local/sunrise-client/26.3"
#   target/fast/sunrise-prepare.exe --check --output "$RES"   # exit 0 = usable by this tree
# or prepare fresh (private, never commit): needs a JDK and a Minecraft install
cargo run --release -p sunrise-prepare -- --output run/res-fresh
# the control client both scripts use (their default path is run/native-g0/sunrise-ctl.exe)
cargo build --profile fast -p sunrise-client-lib --bin sunrise-ctl
mkdir -p run/native-g0 && cp target/fast/sunrise-ctl.exe run/native-g0/
```

Build a binary to bench (about 15 s incremental; never while a bench runs):

```sh
sh tools/ds_build_bench.sh <label>        # -> run/ds-bench/bin-<label>/sunrise-official.exe
```

Benchmark (about 15–17 min; prints a JSON brief; writes `run/ds-bench/<label>/summary.json`):

```sh
python tools/ds_bench.py --exe run/ds-bench/bin-<label>/sunrise-official.exe --mode ds --label <label>
#   --pack PATH.zip        run under a shader pack (copied into the run's own game home)
#   --mode none            DS off (baseline); --mode old = old far terrain (old-LOD worktree exe)
#   --fill-cap N           stop the spawn fill after N s (default 600)
#   --gpu-detail           per-pass GPU times + fragment counts (.hzperf in <label>/reports/)
#   --profile              wall-clock samples (Linux only; Windows has no sampler)
#   --graphics LINE        extra sunrise-graphics.txt line, e.g. improvedTransparency:true
python tools/ds_bench_table.py old-lod base <label>    # markdown rows for docs/ds-bench.md
target/fast/sunrise-perf.exe query gpu run/ds-bench/<label>/reports/<file>.hzperf --side client
```

A run is only valid if `summary.json` has `"valid": true` (no refused pipeline, compute dispatches
> 0). The table script marks an invalid run.

Visual checks (about 8 min each; screenshots in `run/ds-fluxy/<label>/shots/`, statuses and log errors in
`fluxy.json`):

```sh
E=run/ds-bench/bin-<label>/sunrise-official.exe
P=<path to>/fluxxy_shader-1.0.0-OPTIMIZED.zip
python tools/ds_fluxy.py --exe $E --label nopack
python tools/ds_fluxy.py --exe $E --label fluxy --pack $P
python tools/ds_fluxy.py --exe $E --label nodh  --pack $P --strip-dh   # makes a stripped copy; the pack is untouched
python tools/ds_fluxy.py --exe $E --label oit   --graphics improvedTransparency:true
```

Other useful commands:

```sh
cargo test -p distantsunrises --lib
cargo test -p distantsunrises --release --lib mesher_timing -- --ignored --nocapture
DS_MESH_ORACLE=1 python tools/ds_bench.py ...    # logs "ds-mesh-oracle mismatch" if the meshers disagree
git -c core.hooksPath=.githooks commit -s ...    # the repo's commit hooks (public tree check)
```

The old-LOD baseline used a worktree at `../sunrise-oldlod` on `a6b0aee30304`:
`git worktree add ../sunrise-oldlod a6b0aee30304`, then build `sunrise-client` there.

## Parallel helpers (state at 2026-12-11 ~16:15 UTC, after the 5-hour usage limit stop)

All on ds-perf head fb80559f67. Worktrees under `.claude/worktrees/agent-<id>/`. Local only, no push/PR.
Benchmarks paused (Daniel). None had committed yet when the limit hit; uncommitted work is in each worktree.

| Item | Branch | Worktree id | Done | Left |
| --- | --- | --- | --- | --- |
| BlueMap port | ds-bluemap | a634c521acc5e4ba3 | Cargo.toml deps + lod.rs rank rule started (uncommitted) | module, tests, local tile server, shots, docs/ds-bluemap.md |
| Area tree gen (engine) | ds-area-trees | ae31d9b3576ddc92c | edits in mod-vocab detached_generator.rs, gameplay native_detached_generation.rs, sim vanillagen.rs (uncommitted) | engine area fn, DS switch, parity test, docs/ds-area-trees.md |
| Water seam + stone edges | ds-seam-edges | abad1a259af208cd9 | tools/ds_shots.py view edit (uncommitted) | causes, fixes, before/after shots, docs/ds-seam-edges.md |
| Auto detail / coarse-first / ring size | ds-auto-detail | a46a68ae12dae0e12 | config/lib/lod/commands/lang edits (uncommitted) | tests, FOV hook if needed, docs/ds-auto-detail.md |
| Fake far terrain | ds-far-ring | a531c6f1b05b703f0 | reading only | whole new spec (below) |
| Storage id + height search | ds-ingest-engine | a51d1a23eadeb570d | octree_ingest.rs edit (uncommitted) | finish, tests, docs/ds-ingest-engine.md |
| Correctness review | ds-review | a9709f9a9139ab22b | started, no findings yet | whole review, docs/ds-review.md |
| Test coverage | ds-coverage | a15e46475349a9a9f | tests in canopy/config/lod/mesh/octree_ingest (uncommitted) | finish, docs/ds-coverage.md |

Run at most 6 at once. Merge into ds-perf one at a time after `cargo test --profile fast -p distantsunrises --lib`
(and touched engine crates) pass; log each merge in ds-log.md.

Far terrain target (Daniel, 16:1x): beat SeedGen Vulkanite (whole seed from altitude, but flat lighting and a
white haze band). 13-level geometry clipmap, 511 samples/side, finest spacing 32, toroidal updates, fine levels
off by camera height, out to the world border. Heights from the router's 2D chunk_surface_level, band-limited
noise on coarse levels; biome colour from DS tint tables; real LOD columns overwrite the seed estimate; per-seed
tile disk cache; dithered blend at the real-LOD edge with the clipmap ~1 block lower; canopy colour + 5-8 block
raise on the first 2-3 levels; flat water at 63 coloured by depth, flagged for dh_water; reverse-Z Depth32Float,
infinite far plane, camera-relative f64. Exponential height fog with sky-coloured scattering (no horizon band),
slope shading + AO + soft sun, optional planet curvature. With a shader pack route via dh_terrain/dh_water,
capped ~262,144 blocks; beyond that a pack-free layer. Shots from y=300, 600, 1500 to run/ds-shots/far-terrain.

Done on ds-perf before the helpers: e9f0a7e6b1 Fluxxy water (engine), 91d308c42d parallel propagation,
2cbc40e754 disk cache clear + d5/d6 reload wait, f47be7bc27 2D canopy, c3fc9dfae3 biome dedupe. 233 DS tests pass.
Upstream check: DS was never on upstream main; c1098d99b6 (merged in 172342a) deleted the engine's old far
terrain; DS would ship as a separate native mod (.smod in sunrise-native-mods/, built by the launcher).

**16:18 usage cut (Daniel: "chill out with the subagents its eating my usage").** Only far terrain
(ds-far-ring) and BlueMap (ds-bluemap) keep running. Paused with WIP commits on their branches: area trees
(ds-area-trees), seam/edges (ds-seam-edges), auto detail (ds-auto-detail), storage id/height (ds-ingest-engine).
Not started: review (ds-review), coverage (ds-coverage, has uncommitted tests in its worktree). Resume later by
messaging each helper; benches still paused.
Paused WIP heads: ds-auto-detail a69bb8ad9c (A done+tested 9ad96c36b4, 240 pass; B uncompiled; C plan in
partc_surface_only_beyond.wip.txt). ds-ingest-engine bfb16347ac (storage-id skip, uncompiled; item 2 IS reachable:
zoom, Extreme<=12/High<=10 RD, Surface stage). ds-seam-edges 5c4b4d2e84 (shot views only; leads in commit msg).
ds-area-trees d65cd109c6 (engine generate_area 655f13f5cc builds; tests + DS switch uncompiled). Finding: today's
detached_chunk decorates only the centre of its 3x3, so trees from neighbouring chunks are missing at chunk borders.
