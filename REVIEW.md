# Distant Sunrises review

Scope: `extras/mods/distant-sunrises` (Rust and shaders) and the engine code it calls.
Ranked by what the player sees or feels. Paths are relative to `extras/mods/distant-sunrises`.

## How the fixes were checked

- `cargo check -p distantsunrises --tests` and `cargo check -p distantsunrises`: no errors, and since the third pass no warnings from the mod either (item 15's dead code is gone).
- `cargo test -p distantsunrises --lib`: 284 passed at the start of the first pass, 292 after the second, 294 after the third, 301 so far in the fourth (new tests are named under each fix). 2 ignored.
- Third and fourth passes: no shader was edited, so nothing needed the translator.
- Fourth-pass scratch timings (release; the scratch test was deleted afterwards): eviction and bring-back scans at 216k stored and 216k kept sections, before and after item 24 (below). The mesher's own timing test (`mesh::octree_mesh_tests::mesher_timing`, ignored, run by hand) gives the item 22 numbers. A second scratch test timed `face_signatures` and `NeighborBorders::from_neighbors` on 64 terrain sections for item 26.
- Edited shaders were run through the engine's translator (`sunrise_mod_pipeline::translate`, which calls `sunrise_glsl::translate`, with backend checks on) using the bindings the mod declares, in a scratch test that was deleted afterwards. First pass: the far ring and water programs. Second pass: `lod_quad` and `lod_quad_translucent` after item 12. A deliberately broken member name made the check fail, so it does catch errors. The shader-pack prelude change (item 12) only goes through pack linking, which needs a pack, so it was checked by reading only.
- **No in-game checks were possible.** The snapshot has no prepared Minecraft resources (`--resources`), and the rules didn't allow fetching them from elsewhere on the machine. Every "check in game" below still needs doing. Judge by worst frame and 1% lows in the frame log, not average fps. Take screenshots about 1 s and 3 s after a `/tp`.
- Scratch release-build timings (first pass, since removed): `plan_desired_sections` + `with_previews` takes 107 µs at rd 128, 152 µs at rd 512 and 224 µs at rd 2048. Far-ring per-frame bookkeeping (item 7, before its fix) takes 165 µs with 9 active levels.

## Fifth pass: in-game checks and GPU generation

Checked in game this time: a scratch home and world (`run/`, ignored), prepared resources read in place, the
game driven over its control socket, A/B screenshots of DS (render distance 12) against vanilla (32) from the same
camera at an inland spot (-40000, 40000), a coast (20000, 600), snowy plains (22720, 248) and a frozen coast
(17248, -1832). Screenshots are under `run/shots/2026-12-13/`. Frame logs (`DS_FRAME_LOG`) for the stalls.

### 27. Render-thread stalls of 100–420 ms: low-priority far-ring threads held `rt.inner`
`src/gen_worker.rs` (`PriorityBoost`), `src/frame_log.rs` (`TimedMutex`). The far-ring samplers run at below-normal
priority and were preempted while holding the runtime lock (`far_ring.rs` `overlay_from_store`), so the render
thread waited on them. A lowered thread now runs at normal priority while it holds a DS lock. After /tp the worst
frames went from 1424/430 ms to about 110–130 ms. The one 704 ms frame left came from vanilla at startup, with no
DS lock held.

### 28. Item 25's dark patch: LOD water cut one chunk further out than its floor
`src/render_bridge.rs` (`vanilla_drawn_bits`), `shaders/include/lod_quad_frag.glsl`. The LOD was cut by distance, not
by what vanilla draws. It is now cut only over chunks vanilla actually draws (an 81 x 81 bitmap per frame), and
translucent water starts one chunk inside the floor's cut. Only two specks and a slightly darker doubled water rim
remain at (20000, 600).

### 29. Black areas after /tp, and holes before vanilla draws
`src/far_ring_gpu.rs`, `shaders/include/far_ring_geom.glsl`. Sunk far-ring cells were shaded with their sunk y
(as deep sea floor, so black). Over chunks vanilla does not draw yet, the ring now stands in instead of sinking.
After a /tp there is a coarse ring everywhere within 1 s, mostly detail by 3 s, complete by 10 s.

### 30. Far terrain coloured by a biome-name guess instead of the surface rules
Engine: `sunrise_core::density::export_rules` (format and CPU evaluator), `sunrise-world`
`worldgen/generator/gpu_rules.rs` (flattening), `SurfaceProgram::rules`. Mod: `ds_far_gen.csh` (`rule_block`),
`far_gen_gpu.rs` (buffers), `RawTile` v4 (top block per entry), `pipeline.rs` (`grid_from_gpu_with`). The noise
settings' surface rules are flattened for the top block and evaluated per column on the GPU. The daily test
`gpu_surface_rules_match_the_top_blocks` checks the evaluator against the generator's top blocks: 17 of 2000
differ. `Steep` uses lattice neighbours, and the positional randoms and the temperature noise are stand-ins.
`DS_RING_NO_BIOME=3` tints cells coloured by the rules magenta.

### 31. Stand-in canopy from a hand-written table (dense dark spruce where vanilla has sparse broadleaf)
`src/vegetation.rs`, `src/canopy.rs`. Exact tree positions can't be computed on the GPU: vanilla's placement
stream interleaves with each tree's own random draws and obstruction checks. Instead, the canopy is measured per
biome: a low-priority thread scans the biomes around the camera and generates three decorated 3x3-chunk areas of
each. It measures crown cover, leaves, leaf-layer height and trees per area, and keeps the result in
`vegetation.txt` beside the far-ring cache. About 20 biomes are measured in the first two minutes. The GPU
colour table is rewritten and the rings start over when new results arrive. `DS_VEGETATION_SURVEY=0` turns it off.

### 32. Snowy biomes drawn green far away
`ds_far_gen.csh` (`frost_at`), `far_gen_gpu.rs`, `pipeline.rs`, `far_ring.rs`. Vanilla's last feature,
`freeze_top_layer`, puts snow on cold ground and ice on cold water. The far terrain does the same from the biome's
temperature at the block, and snows over cold crowns. Checked against vanilla at snowy plains and a frozen coast.

### Decided against (fifth pass)
- Exact tree placement on the GPU: see 31.
- Aquifer lakes above sea level: vanilla's aquifers fall back to sea level near the surface, and 1.18+ has no
  surface water lakes, so they are rare. The A/B shots match lakes and coasts.
- GPU meshing and downsampling, and merging the octree into the far ring: in GPU mode, meshing costs about 13% of
  one background core (282 µs a section, ~470 a second) and the actor about 7%; generation costs nothing on the
  CPU. The far ring already overlays real LOD data. A compute mesher would replace a lot of tested code for
  little gain.

## Sixth pass: trees and level seams (player report)

Report: distant trees were blobs unlike the real ones and changed colour on approach; the far levels showed where
they met, with rivers jumping sideways from one level to the next. Checked in GPU mode with `DS_RING_NO_BIOME=4`
(each level its own hue: level 0 red, 1 green, 2 blue, 3 yellow, 4 magenta, 5 cyan) and A/B against vanilla 32 at
(-40000, 40000). Shots: `run/shots/2026-12-13/tint-*.png`, `trees-*.png`, `ab/trees-jungle*`.

### 34. Two far levels drawn over the same ground
`src/far_ring.rs` (`take_uploads`). On the GPU path a level's draw hole was `finer_hole`, the fill hole, which
closes while the finer level is about to switch off (flying height 0.6-1 of its switch-off altitude) so that the
coarser level's centre is written in time. Both levels then drew there: the finer one's crowns poked through the
coarser cells. The draw hole now follows the finer level being active; its written tiles still decide which cells
hide, so nothing opens before they are in.

### 35. Rivers jumping sideways between levels
`ds_far_gen.csh` (`cell_level`). A cell 2 or more blocks wide took one point at its centre, so a narrow river fell in
or out of it by chance and broke up, moved or vanished from one level to the next. The cell is now water or land by
the majority of four sub-samples at its quarters (ties keep the centre's), at the mean height of that majority:
what the finer level's cells show. Four more surface evaluations per coarse cell, on the GPU.

### 36. Distant trees: vanilla's own, where vanilla grows them
Engine: `GeneratorWorker::tree_blocks_area` (`sunrise-world`), `VanillaTerrain::detached_trees`,
`DetachedChunkGenerator::stand_in_trees` (vocab change `stand-in-trees`). Mod: `src/tree_lod.rs`, box mode in
`far_ring_geom.glsl`, `far_ring_gpu.rs` (`draw_trees`), `ds_far_gen.csh` (`ring_cell`). Item 31 measured canopy
per biome but still drew raised cells at made-up spots. Now, for each 2 x 2-chunk area out to 1024 blocks (nearest
first, three low-priority threads), the GPU gives the ground of the area and the chunk around it (one 64 x 64 tile
at 1-block spacing: the ring's own heights and surface blocks); the engine fills stand-in chunks with it (biomes
generated, dirt under that surface block, water to sea level) and decorates them with the biome tree features only,
with vanilla's seeds, placement and tree code. The blocks those leave are kept as vertical runs and drawn by the
ring's pipeline as boxes: whole blocks to 320 blocks, 2-block voxels to 640, 4-block beyond, hidden over the chunks
vanilla draws. The 1-4 block levels draw ground only; coarser levels tint the ground by canopy cover instead of
raising cells. `DS_TREES=0` turns the trees off.
- Daily test `stand_in_trees_stand_where_the_real_ones_do`: tree columns against generated chunks, 252 of 465
  shared over six areas (one forest area 170 of 170). A feature's trees share one random: where the stand-in ground
  differs from the real one (estimate height, a missing cave or rock), a tree can fail or change shape and the
  feature's later trees move.
- In game: the A/B shows the same acacias and jungle as vanilla 32. About 90 ms of one background core per area
  (`/ds status` `trees=held/growing/boxes/ms`); 3,300 areas within 90 s of a /tp. GPU time per frame went from
  6.3 to 8.4 ms (median, `g_gpu_us`) with about 350,000 boxes; the frame rate was capped at 30 by the unfocused
  window in both runs.
- Grass step walls use `grass_block_side` (its green fringe) instead of plain dirt: LOD hills read browner than
  vanilla's at the edge.

### 37. Trees in the ground and in rivers next to vanilla's chunks (player report)
`far_ring_geom.glsl` (`far_box_vertex`). Tree boxes were hidden only over chunks vanilla had drawn, like the ring.
Inside vanilla's square but not drawn yet, they stood on the stand-in ground, a few blocks off the real one, so
crowns showed sunk into vanilla's hills or standing in its rivers. They are now hidden anywhere inside vanilla's
square (vanilla grows its own trees there), and areas wholly inside it are not grown at all.

### 38. Trees took 90 s to fill the reach after a /tp; the far ring's GPU budget stuck at its floor under a shader pack
`src/tree_lod.rs`, `src/far_gen_gpu.rs` (`GpuPace`, the tile batch). `/ds status` now splits an area's time
(`trees=held/growing/boxes/ms(gpu wait)/from disk`): 147 of 170 ms was waiting for the GPU tile, and with three
blocking workers at most three tiles were in flight. Now 40 workers wait on tiles (urgent, ahead of other tiles,
up to 12 a frame charged to the ring's GPU budget) and at most cores - 4 of them grow trees at a time. On-screen
areas go first. Grown areas are written to `trees/` beside the far ring's cache (`DSTR` v1: paint names, then
runs), so a place seen before has its trees at once (3,120 areas read back at launch). Separately, `GpuPace`
treated every frame over 20 ms as slow and halved: under the player's shader pack every frame is, so the ring
budget sat at 1,024 cells a frame. A slow frame is now one well over the median of recent frames (and never over
three times the quickest). Measured in an unfocused window capped near 30 fps with the shader pack on: after a
/tp to unseen ground the terrain is in by 3 s, near trees by about 6 s, the full 1,024-block reach of trees by
about 30 s (was 90). A focused window at a higher frame rate dispatches more tiles a second.
- Tests: `a_saved_area_reads_back_with_its_paints`, `areas_inside_vanilla_are_left_to_vanilla`,
  `ring_pace_grows_when_every_frame_is_slow_anyway`.

### 33. The far-gen kernel took 36 s to compile on a cold shader cache (fifth pass; fixed in the sixth)
`ds_far_gen.csh` (`main`). Measured with a compile-time log the engine now writes for any mod pipeline that takes
20 ms or more (`gfx/mod_compute.rs` `compile`, `gfx/mod_pipelines.rs` `compile`), on a cold driver cache (the kernel
changed by one array length): 35.8 s, during startup, behind the loading screen; the item's 3 s frames had grown with
item 35's four sub-samples. Every call of `run`, the node-program interpreter, is a whole inlined copy for the
driver to compile, and the kernel had ten (the surface, four cell sub-samples, the climate, the surface rules twice
with two steepness neighbours each). `main` now steps through its evaluations in a loop with the one call of
`run`; a rule that needs steepness marks it, the two neighbours run as further steps, and the rules are asked
again. Cold compile: 0.59 s. Same output: screenshots at two fixed cameras against the old kernel differ only by
clouds and water shimmer (mean 9-12 of 765). Worst frame in a run with /tp fills: 530 ms (the cold run with the
old kernel had a 28.9 s one).

### 39. Octree mode: the ingest actor was the fill's bottleneck after a /tp (column-grid writes)
`src/octree_ingest.rs` (`ingest_column_grid`, `apply_fills`, `ColumnFill`), `src/octree.rs` (`fill_columns`,
`PackedIndices::fill_strided`). Frame log of a /tp fill on unseen ground (`DS_LOD_SOURCE=octree`): from 2 to 8 s
the actor never waited (`actor_wait_us` 0) while the mesher was about half busy; most of its time was
`ingest_column_grid` (480-680 ms a second), then chunk ingest and propagation. A scratch benchmark (since removed)
put a 64 x 64 detail-2 grid at 3.5 ms, of which 2 ms was writing the column runs one voxel at a time through
`PackedIndices::get`/`set` (shift, mask and a widening check per voxel), and the rest four map lookups per run
(`write`). A grid's runs are now gathered and written to each section once (`apply_fills`: grouped in arrival
order, columns marked known after, as each was after its own writes), a section takes them in bulk
(`fill_columns`, the palette searched once per change of voxel) and a column run is one strided packed write.
Benchmark: 3.46 -> 1.59 ms a coarse grid, 1.31 -> 0.81 ms a detail-0 grid. In game, grid ingest per coarse cell
1.82 -> 0.99 us; after the /tp the actor was saturated only from 2 to 5 s and the queue was empty by 6 s; worst
frame 198 ms (2.8 s before), 1% low 9.9 fps (6.6), on a 30 fps capped unfocused window with the shader pack on.
Octree memory unchanged (266 MB). Test: `fill_columns_matches_fill_column`.

## Seventh pass: the tree reach in 3 s

Goal: after a /tp to unseen ground the full 1,024-block tree reach fills in about 3 s (it took ~30, item 38).
Checks: `run/shots/2026-12-13/<run>/<x>_<z>/` (1 s, 3 s and done shots, `fill.txt`: `/ds status` every
0.3 s), frame logs `ds-frames-<run>.csv` in the scratch home. GPU mode, unfocused window (~30 fps cap),
shader pack on. `/ds status` now ends the trees part with `trees_missing=` (areas in reach not held or
growing); the reach is in when it and the growing count are 0.

### 40. Tree areas 6 x 6 chunks, their biomes from the GPU
Engine: `GeneratorWorker::tree_blocks_area` (`stand_in_biomes`), `SeededPipeline::zoom`,
`VanillaTerrain::biome_id`, `DetachedChunkGenerator::stand_in_trees` (new `biomes` argument). Mod:
`src/tree_lod.rs` (`AREA` 6, four tiles an area), `src/far_gen_gpu.rs` (`sample_tiles`). A release
benchmark (since removed) put a 2 x 2 area at 0.99 ms a chunk of trees, 0.71 of it biomes: every chunk
of the 4 x 4 window got all 1,536 of its quarts from the climate noises. Areas are now 6 x 6 chunks
(an 8 x 8 window: four 64 x 64 tiles, asked for together), and the chunks' quart biomes are rebuilt from
the biome the GPU tile already gives each column (the zoomed biome at its surface): each column's zoom
picks a quart at the surface, which gets that biome; a quart column takes the nearest such quart above
or below, else its middle column's biome. Underground quarts are the surface's (only surface trees are
kept). Daily test `column_biomes_grow_the_trees_generated_biomes_do`: 18,708 of 18,708 tree blocks the
same over six 6 x 6 areas, at about half the time (8-10 ms an area of 36 chunks; 33 in a forest).
Saved areas: `DSTR` v2 (v1 files were 2 x 2 areas and are grown again).
- In game, three /tps to unseen ground: the full reach in 5.6-5.9 s (was ~30). An area takes ~440 ms,
  ~390 of it waiting for its four GPU tiles: the tile rate (`URGENT_TILES` a frame) is the limit now.
- Frames during the fill, trees on / off (`DS_TREES=0`, other unseen spots): 1% low 3-4 / 3-6 fps,
  worst 415-675 / 234-1,013 ms. The stalls are the terrain and vanilla side (DS's render-thread
  times stay small in them); the trees cost a little of the 1% low.

### 41. Tree ground: shared tiles, rough past 320 blocks, a share beside the terrain
`src/tree_lod.rs` (`tiles`, `EXACT`, `ROUGH_STEP`, `grow`), `src/far_gen_gpu.rs` (`urgent_tiles`,
`sample_tiles`). Measured with `/ds status` splitting an area's time (`ms(gpu,gate,grow)`: GPU wait,
grower-slot wait, the engine's growing) and the ring's progress (`far_levels`, logged by the check).
- Areas are 8 x 8 chunks, 2 x 2 tiles, and their windows' tiles are kept in a small cache
  (`TILE_CACHE`) that neighbouring areas share: 4.7 tiles asked an area instead of 16.
- The ground kernel is expensive: frames with 8-32k ring cells had median 62 ms frames (GPU timer
  readings under the shader pack miss most of it), and 1-block ground for the whole 1,024-block
  reach was ~900 tiles, more GPU work than the terrain ring. Areas reaching within `EXACT` (320
  blocks) keep exact 1-block ground and vanilla's trees; farther ones sample every 4 blocks
  (`ROUGH_STEP`: one tile covers 256 blocks) and interpolate the height (biome and top block from
  the nearest sample). They grow again exactly once the camera comes within 320; only exact areas
  are saved.
- Tree tiles were charged to the far ring's GPU budget and, at 12 a frame (or the frame-time pacer's
  count, up to 24), starved the ring: it went 0 cells for seconds. While the ring has tiles to write
  the trees now take 2 a frame; otherwise 360 a second (more in a long frame, at most 48). Without
  GPU readings the ring's budget is the pacer's count less the tiles taken (it was the tiles'
  allowance, which a tree-tile floor turned into 0).
- The growers ran below normal priority and got a quarter of a core after a /tp (thread cycles over
  TSC cycles, a scratch probe since removed); they now run at normal while growing (render and
  server threads stay above). A release benchmark (since removed) put an 8 x 8 area at 43 ms on one
  thread and 69 ms each on 12. Grown areas are drawn before they are written to disk.
- In game, three /tps to unseen ground: trees in 5.7-6.3 s (item 40: 5.6-5.9 s, but the ring got
  nothing meanwhile), and the ring at 40 s 1,853-2,756 of ~3,450 tiles against 1,251-1,883 for the
  commit before item 40 (`59c22fdb`, same check).
- Tests: `urgent_tiles_keep_their_rate_through_long_frames`, `areas_reaching_within_exact_grow_on_exact_ground`.

### The far ring itself fills slowly (found in the seventh pass, open)
On unseen ground the GPU ring has its coarse levels (8-11) by ~3 s but its 1-8 block levels only a
few percent written; at 40 s about a third to two thirds (same on `59c22fdb`, trees on or off). The
near ground meanwhile shows the coarse levels' big cells: the blocky look in the player's shots. Its
budget is `GpuPace`: the ring's share is taken to be the GPU reading over the quietest one of the
last 240 frames, so anything else that raises GPU time after a /tp (~300k tree boxes drawn with no
culling, vanilla's chunks) is read as ring cost and the budget sits at its 1,024-cell floor (median
`g_ring_budget` 0 after tiles). Coarse levels look done early only because a 10-30k-block jump barely
moves their windows; the fine levels start from nothing, and `missing_tiles`' order is fine.
- Cost: with the budget fixed at 16,384 cells a frame (a scratch override, since removed) the ring
  filled in 12-15 s, but frames went from 30 fps (1% low 12-17, worst 78-171 ms, item 41's build)
  to 12-13 fps (1% low 4, worst 264-301 ms): about 3 us of GPU a cell under the shader pack (coarse
  cells run the surface five times for item 35's sub-samples, plus the rules' steepness pair). The
  whole ring is ~3.1M cells, ~9 s of GPU here: it can't fill in 3 s without a cheaper kernel.
- Next, in order: (1) the pacer: shrink on the GPU-reading share only when the GPU is the
  bottleneck (reading near the frame time), else grow unless the frame is slow; keep
  `ring_pace_grows_when_every_frame_is_slow_anyway` (frames swing 19-42 ms under the pack whatever
  the ring does), add a test that a rising reading with frames under the cap doesn't shrink the
  budget, and check fill time and 1% lows against item 41's numbers (`run/shots/2026-12-13/rough`).
  (2) Cull the tree boxes to the view (`far_ring_gpu.rs` `draw_trees`: draw ranges per area from
  `tree_lod::build_loop`). (3) A cheaper kernel for coarse levels: take the sub-samples' heights
  from the finer level's written cells instead of four more surface searches.

### Next for the seventh pass's goal (trees in ~3 s, then deterministic features)
- Trees: 5.7-6.3 s now, bound by the GPU tiles (2 a frame while the ring has work, ~260 tiles a /tp:
  ~130 exact within 410 blocks, the rest rough). Fewer exact tiles (`EXACT` 256) or a larger share
  once the ring paces by its real cost. On-screen and near areas already go first (`next_area`); the
  grower slots (`growing`) wake in no order, so a far area can grow before a near one queued after it.
- Step 5, deterministic feature placement (not started): make the real world gen place each chunk's
  features in a fixed order whatever the load order, so the LOD can predict every tree and stop
  hiding its trees inside vanilla's square. From vanilla's code only: `ChunkGenerator.applyBiomeDecoration`
  seeds each feature from the chunk and its index, but a feature writes into the 3 x 3 region, so
  what a chunk's trees meet depends on which neighbours decorated first. Design to write before
  code: decorate a chunk only once its neighbours that can write into it have, in a fixed order
  (for example by chunk position), in the engine's generation scheduler, and add a harness that
  generates the same area in two load orders and compares blocks.

### Open (sixth pass)
- Octree mode, next: propagation (`propagate_with_opacities`) is now the actor's largest share during a fill
  (260-435 ms a second from 2 to 10 s after a /tp). Measure it the same way (scratch benchmark of a propagation
  after a batch of grids, then the frame log's `actor_propagate_us`) before changing it; the per-level
  `parallel_map` thread spawns (item 15) are one known cost.
- No frustum culling for the tree boxes: all are drawn each frame (36 vertices each, most collapsed).
- `DS_RING_NO_BIOME=4` (level hues) stays as a debug switch.

## Fixed (committed)

### 25. Holes next to the player after `/tp`: sections dropped from the mesh queue were never queued again (fourth pass)
`src/pipeline.rs` (`Pipeline::parked`, `unpark`, `dispatch_meshes_for_camera`)

- **Problem:** The mesh dispatch drops a queued section that lies beyond the last eviction request's radius (`evict_limit`), on the grounds that eviction retires it anyway. Nothing queued it again until something wrote to it. But that limit can be a request behind the camera. Right after a `/tp`, sections of the new area that were ingested and popped before the first eviction request with the new camera met the old camera's limit. A mesher refill reuses the last mesh request, so even the dispatch camera can be stale. Those sections stayed in the store unmeshed: holes near the player that stayed until the section was written again. An unsaved section (eviction skips those) that the camera came back to was lost the same way.
- **Fix:** A section dropped for distance is parked. Each eviction request queues the parked sections that are back within range, and forgets those that left the store (evicted ones come back through bring-back, which queues them).
- **Test:** `a_section_dropped_beyond_a_stale_eviction_limit_is_meshed_once_back_in_range`.
- **Check in game:** `/tp` 20k blocks several times in a row (to generated and to saved terrain) and screenshot ~1 s and ~3 s after each, then again after 10 s: no square holes in the LOD next to the vanilla edge that stay. `MeshCancelled` in the frame log may still count drops right after a `/tp`; the sections should still mesh within a tick or two.

### 22. Meshing limited how fast terrain filled in after `/tp` (fourth pass)
`src/mesh.rs` (`mesh_octree_section`, `transpose32`), `src/octree.rs` (`PackedIndices::decode_all`)

- **Problem:** The mesher read every cell of every slice of all six faces (6 × 32³ cells) to find the visible faces, though in terrain most cells have no model or sit against a full occluder inside the section. That took about 350 µs per section on the timing test. The pool has one mesher thread on machines with 8 cores or fewer (`meshing_threads`), so a fill of tens of thousands of sections after a `/tp` queued for many seconds behind it.
- **Fix:** The first pass now builds bit rows of "has a model" and "full occluder" per voxel (each row also transposed, so a slice row of any face is one word). The slice scan visits only cells whose voxel has a model and whose neighbour inside the section isn't a full occluder. Every emission path already rejects the other cells, so the quads are the same. The rows come straight from the palette indices through a per-entry class table, and the indices are decoded a word at a time. About 99 µs per section, 3.5× faster.
- **Tests:** `palette_mesher_matches_the_reference_quad_for_quad` (unchanged, still passes: same quads, order and AABB as the reference mesher, with and without loaded borders, at detail 0 and 1, and for uniform sections), new `transpose32_swaps_rows_and_bits` and `decode_all_matches_get_at_every_width`.
- **Check in game:** `/tp` 20k blocks into new terrain with the frame log on. Screenshots ~1 s and ~3 s after: noticeably more LOD meshed at both, most visibly on machines with 8 cores or fewer. In the frame log, `MesherBusyUs` per meshed section should fall by about 3×, and the `MeshPending`/`MeshDirty` gauges should drain sooner. Worst frame and 1% lows should not get worse (the meshers run at lowered priority). `DS_MESH_ORACLE=1` compares both meshers on every section in game and logs any mismatch: there should be none.

### 26. Actor time per touched section and per mesh job (fourth pass)
`src/octree.rs` (`NeighborBorders::extract_slab`, `PackedIndices::decode_run`), `src/pipeline.rs` (`face_signatures`)

- **Problem:** On the single ingest actor, every touched section gets six face signatures (20 µs) and every mesh job reads six neighbour slabs (15 µs), one packed-index lookup per voxel. With meshing 3.5× faster (item 22), this serial work is a larger share of what limits the fill.
- **Fix:** A uniform section's slab is filled directly, and Y and Z layers decode their contiguous index runs a word at a time (X layers stay strided). The signature hash runs four interleaved chains, so its multiplies overlap. Signatures are only compared with each other within a session, so the changed values don't matter. Scratch timing: 8.5 µs and 6 µs.
- **Test:** `extract_slab_matches_per_voxel_reads` (every face, every palette width, and a uniform section). `neighbour_is_requeued_only_when_the_shared_border_changes` still passes.
- **Check in game:** During a `/tp` fill, the frame log's `ActorPropagateUs` (which includes `queue`) and `ActorMeshUs` per second should drop. Walls between neighbouring LOD sections should still appear and disappear as before when blocks change at a section border.

### 23. The coverage log overflowed during every fill, so item 17's patching never ran when it mattered (fourth pass)
`src/octree_ingest.rs` (`Logged::write`, `take_proof`, `forget_column_stack`, `mark_column_known`)

- **Problem:** Each voxel write logged its section's proof removal even when there was no proof, and each column logged its stack. One chunk logged about 300 keys, one detail-0 distant grid several thousand. The 65536-key log overflowed after a few hundred chunks, and the next coverage refresh fell back to a full copy of every coverage map. That is the cost item 17 removed, and it came back exactly during a `/tp` fill.
- **Fix:** A removal is logged only when there was an entry, an already known column isn't logged, and a key written again straight after itself is logged once. The log still holds every key whose entry changed, so the patched snapshot is the same.
- **Test:** `a_chunk_ingest_logs_only_the_coverage_it_changes`. `a_patched_coverage_snapshot_matches_a_full_copy` still passes.
- **Check in game:** As for item 17: during a `/tp` fill in a world with a lot of stored LOD, the actor's `ActorPublishUs` should stay roughly flat instead of jumping to the full-copy cost every 50 ms. Screenshots ~1 s and ~3 s after `/tp` should be at least as far along as before.

### 24. Eviction and bring-back scanned every stored and kept section 20 times a second (fourth pass)
`src/octree_ingest.rs` (`take_evictable_out_of_range`, `EvictScan`), `src/kept.rs` (`take_coarsest_in_range`, `idle`)

- **Problem:** Every client tick posts an evict request. For each one the ingest actor scanned every stored section for eviction candidates, and every kept section for bring-back. At 216k sections of each that took 2.3 ms + 2.0 ms per request even with the camera still. Right after a `/tp`, when nearly everything is out of range, it collected and partly sorted every stored section on each request to evict 64: 7.1 ms. That is up to about 18% of the actor's time, taken from ingest and mesh dispatch exactly while the new area fills.
- **Fix:** The eviction scan keeps its sorted candidates (farthest first, same tie order) and hands them out over the following requests, checking each again against the current request. A new scan runs only once those are handed out and the result can differ: the camera moved further than the smallest distance between an in-range section and its radius, new sections came in, the radii changed, or the last scan passed over unsaved sections (retried once a second). The bring-back scan is skipped after a scan that found nothing while the camera is closer to that scan's position than the nearest kept entry is to its radius, until another section is kept or the radii change. Both are exact, since a section's horizontal distance changes at most as much as the camera moves. Averaged over 20 requests, including the one full scan: 0.14 ms still, 0.11 ms for bring-back, 1.0 ms right after `/tp`.
- **Tests:** `eviction_hands_out_one_scan_farthest_first_and_rescans_when_it_can_differ`, `an_idle_scan_is_skipped_only_while_nothing_can_be_in_range`.
- **Check in game:** After a long flight (so the store holds many sections), stand still: the actor's `ActorEvictUs` per second in the frame log should drop to near zero. Then `/tp` 20k blocks: `ActorEvictUs` should stay well below its old per-tick cost while `EvictD0`/`EvictCoarse` keep counting 64 per tick, and screenshots ~1 s and ~3 s after should be at least as far along as before. Fly back to the old area: the kept sections should still come back coarsest first (`BroughtBack` counts).

### 1. Far ring and ring water rasterized every dropped cell, then discarded it per pixel
`assets/.../include/far_ring_geom.glsl:165`, `core/ds_far_ring.vsh`, `core/ds_far_water.vsh`

- **Problem:** Cells outside the level's band, inside the finer level's hole, or under vanilla terrain only got `keep = false`. They were still rasterized at full size and thrown away in the fragment shader. The water pass was worse: it drew every *land* cell of every level as a sea-level translucent quad and then discarded it. That is full-screen-scale overdraw per level, and `discard` also turns off early-Z.
- **Cost:** For each dropped cell, a full quad of fragment shading. For the water pass this is roughly the whole visible ring area per level. It is the largest GPU cost in the mod, and it gets worse looking toward the horizon.
- **Fix:** The vertex shader now collapses dropped quads to a degenerate point (`v.cull`). The water pass collapses anything that is not `keep && water`. Per-vertex `keep` still feeds the fragment discard, so partially kept quads look the same as before.
- **Check:** The frame log's `g_gpu_us` / GPU time should drop clearly, with the biggest change over land toward the horizon. Screenshots ~1 s and ~3 s after `/tp` should be identical to before.

### 2. Texture/flat-colour flicker in the LOD fade band
`assets/.../include/lod_quad_frag.glsl:24-26`

- **Problem:** `dFdx/dFdy(uv)` were evaluated after the per-pixel dither `discard`. Derivatives are undefined there, because the helper lanes are dead. As a result, the texels-per-pixel choice between texture and flat colour flickered across the fade band.
- **Fix:** The derivatives are now computed at the top of `main()`, before any discard.
- **Check:** Walk slowly with the LOD/vanilla boundary in view. The dither band should not shimmer between textured and flat.

### 19. Distant trees too light (third pass)
`src/bakery.rs` (`bake_model`), `src/resource_colors.rs` (`reload_from_resources`), `src/colors.rs` (`leaf_hole_factor`)

- **Problem:** Far away a face is drawn in its flat colour (`lod_flat_colour`, once a texel is under about a third of a pixel), and that colour was the average of the leaf texture's *opaque* texels only, at full alpha. A canopy therefore turned into solid, sunlit leaf texels in the distance. Up close the textured LOD shows the holes, and through them darker leaves behind; vanilla does the same, and its ambient occlusion darkens those inner leaf faces to a shade brightness of 0.2 (`getShadeBrightness` for full-collision blocks, which leaves are). So trees brightened with distance, and were lighter than vanilla's. The far ring's canopy colour and every other distant leaf colour (`block_color`) came from the same opaque-only texture average.
- **Fix:** A leaf face's flat colour is now `coverage × colour + (1 − coverage) × 0.2 × colour`: holes count as AO-shaded leaves. The same factor goes onto the leaf texture averages in `resource_colors`, so the far ring's canopy and the other distant leaf colours match the LOD. Only blocks named `*leaves` change. Textured faces close by and glass and other cutout blocks look the same as before.
- **Test:** `a_leaf_faces_flat_colour_counts_its_holes_as_shaded_leaves`.
- **Check in game:** In a forest (oak, birch, jungle, dark oak), screenshot the view ~1 s and ~3 s after `/tp` with the LOD filled out to the horizon. Trees should no longer get lighter with distance: the textured near LOD, the flat-coloured LOD further out and the far ring's canopy should be the same shade, and close to vanilla's trees at the vanilla edge. Compare a screenshot from before the fix: distant canopies should be visibly darker, open grass unchanged.

### 21. Mangrove leaves took the biome's foliage colour (third pass)
`src/colors.rs` (`tint_source_for_block`, `block_color`, `MANGROVE_FOLIAGE`)

- **Problem:** Vanilla tints mangrove leaves with a fixed colour (`FoliageColor` mangrove, `0x92C648`), as it does spruce and birch. The mod gave them the biome's foliage tint, so mangrove swamps' trees were the wrong green in the LOD, the far ring's canopy and every other distant colour.
- **Fix:** Mangrove leaves use the fixed tint everywhere the mod picks a leaf tint.
- **Test:** `tint_sources_follow_vanilla_providers` gained the mangrove case.
- **Check in game:** In a mangrove swamp, screenshot at the vanilla/LOD edge: LOD mangrove canopies should match vanilla's colour.

### 3. Blank LOD for several frames when the node buffer filled
`src/render_bridge.rs:852` (`upload_frame_slice`), `src/gpu_arena.rs:855` (`node_room_for_one`)

- **Problem:** A frame-slice upload could add octree nodes past the node buffer's capacity. The flush then failed with `NodesFull` and set `published = false`, so all LOD draws were skipped until the next 20 Hz client tick grew the buffer. The whole LOD visibly blinked out.
- **Fix:** Before a frame-slice upload, check that one section's worst case (`MAX_OCTREE_DETAIL + 1` nodes) still fits. If it doesn't, the section goes back to the queue for the tick path, which grows the buffer first, just like `GeometryFull` and `SectionsFull`. A new test pins the worst-case node count.
- **Check:** Fly fast over a large new area with the frame log on. There should be no frames with zero LOD draws.

### 20. A throttled generation worker held its finished section back (third pass)
`src/gen_worker.rs` (`worker_loop`)

- **Problem:** A worker running under a run-time ratio below 1 (the Minimal Impact preset, a small machine while vanilla chunks load, or the frame/server throttle, which kicks in exactly when frames run slower than 40 fps) slept `busy × (1/ratio − 1)` *before* handing the finished section over. At ratio 0.5 a 300 ms CPU job reached the screen 300 ms late, and its in-flight slot stayed taken for that time. The sleep is meant to give the CPU back, not to delay data that is already done.
- **Fix:** The result is pushed first; the worker idles afterwards, before its next job (cancelled jobs idle the same way). Throughput and CPU share are unchanged; only the delivery comes earlier.
- **Check in game:** With the thread preset at Minimal Impact (or in a scene that runs under 40 fps), `/tp` 20k blocks and screenshot ~1 s and ~3 s later: more LOD should be filled at both shots than before. In the frame log, the chunk-to-screen latency the fill trace records for generated chunks should drop by about the job time; worst frame and 1% lows should not change.

### 4. Client tick waited on the runtime lock four times per tick on the render thread
`src/lib.rs:2696` (`client_tick_body`)

- **Problem:** The render hooks use `try_lock` on purpose. The client tick, which also runs on the render thread, took blocking `rt.inner.lock()` four times and read `DhConfig` from the host twice. Each lock can wait behind a server-thread hold (legacy ingest batches of up to 1 ms, pick scans, and `storage::load_tree_upgrades` disk IO at `lib.rs:1468`).
- **Cost:** Up to about 4 × 1 ms in the worst case, on the tick frame.
- **Fix:** One read of `active_dimension` at the top, one main block that also produces the BlueMap inputs, and the config read once and reused. Behaviour is unchanged.
- **Check:** In the frame log, lock waits on tick frames should drop to two samples.

### 5. Far-ring level buffer leaked when an upload failed
`src/far_ring_gpu.rs:421`

- **Problem:** When `write_range` failed, the code dropped the handle (`rings[level] = None`) without releasing the buffer. The next upload then allocated another 511² × sample-size buffer.
- **Fix:** Release it first.
- **Note:** Fixed in the second pass (see item 11): a failed write now marks the whole level dirty.

### 6. Far ring vertex load: every cell of every level went through the vertex shader
`src/far_ring_gpu.rs` (`block_cells`, `visible_ranges`, `prepare`)

- **Problem:** Each active level drew all 511² cells × 3 quads (top plus two walls), up to 9 or more levels, plus a tops-only water pass. Nothing was culled before the vertex shader, though at most about a quarter of each ring is in view.
- **Fix:** The shared index buffer is now laid out in 32×32-cell blocks, each block's ring cells first and its always-hidden centre cells last. Each frame, every block's bounds (x/z from its cells plus the wall overhang, y from the sample encoding's whole range, minus the octree path's 1.5-spacing sink and the curvature drop at its far corner) is tested against the four side planes of the view frustum in f64. Visible blocks that are adjacent in the index buffer merge into one `draw_mesh` range, so a level costs about one draw per visible block row (16 at most), for the terrain and the water pass alike. No wrap is needed: the cells are window-relative (`uv`), and the toroidal slot wrap stays in the shader's fetch. A level whose finer level draws still skips the centre cells, now per block, and blocks wholly inside the centre drop out.
- **Tests:** `index_buffer_is_block_ordered_with_each_centre_last`, `culling_keeps_what_is_in_front_and_drops_what_is_behind`, `frustum_planes_match_render_bridge_convention`.
- **Check in game:** Frame log GPU time (`g_gpu_us`) should drop roughly with the visible fraction: compare looking at the horizon against before. Also compare worst frame and 1% lows over 30 s of flying with the far ring on. Screenshots ~1 s and ~3 s after `/tp` should match before. Turn fast (flick 180°) and screenshot the screen edges: there should be no missing ring cells at the borders. Check from high up (y 1000+) looking straight down, and with curvature on.

### 8. Server thread waited on the ingest actor twice per requested section
`src/network.rs` (`ServerSource::begin_section`, `ServerSyncRegistry::collect_answers`, `server_tick`), `src/pipeline.rs` (`ControlCmd::ServeSection`, `SERVED`)

- **Problem:** Every LOD request from a player blocked the server thread on two round trips to the ingest actor (timestamp, then DTO), each waiting until the actor came round, which takes up to one actor iteration (32 chunks plus propagation, often milliseconds).
- **Fix:** A source can now answer in the background. `handle` admits the request, posts one `ServeSection` command to the actor and returns at once. The actor checks the timestamp and builds the DTO, then pushes the answer to `SERVED`. The next `server_tick` hands the answers out: section data goes on the player's sender as before, and "not modified" replies go straight out. The limiter slot is held until the answer arrives. If the actor is dead the old synchronous path runs, and a dying actor answers every queued request with "not modified".
- **Test:** `a_background_source_answers_on_the_next_tick_without_blocking`.
- **Check in game:** On a dedicated or LAN server with a DS client joining, watch the server's TPS / MSPT while the client fills its LOD (fly fast). The server-side frame log should show no more ingest-wait time on the server thread. Answers come one server tick later, so the client's fill should not be noticeably slower.

### 9. Model atlas rebuilt and re-uploaded whole on every new block state
`src/pipeline.rs` (`client_tick`, `ClientModelState`), `src/render_bridge.rs` (`PendingTables::Append`, `queue_model_append`, `write_atlas`)

- **Problem:** Each time new block states were baked, the tick rebuilt a 4 MiB atlas vec and every model's words, then queued a full 4 MiB texture upload plus the whole model table.
- **Fix:** The atlas and words are kept in `ClientModelState`. Only models baked since the last upload are encoded, and they are queued as an append: their words at their model offset, the tint table, and only the atlas rows their tiles touched (`update_dynamic_texture_region`). A full upload still happens for a new arena, after a model reset (resource reload, `/ds remesh`), before the atlas exists, or when an earlier upload is still pending. A lost arena drops a pending append, and the replacement gets full tables.
- **Test:** `an_append_writes_its_models_at_their_offset_and_only_its_atlas_rows`.
- **Check in game:** Explore into new biomes (new block states) with the frame log on. Tick frames should no longer show multi-ms spikes when models arrive (`upload` time). New blocks should show correct textures right away. After F3+T, everything should still be textured.

### 10. Tick and frame-slice upload budgets added up on one frame
`src/render_bridge.rs` (`TICK_UPLOAD_US`, `frame_slice_budget`, `upload_frame_slice`)

- **Problem:** On a tick frame, the tick uploaded for up to its budget × backlog scale (up to 4×), and then the frame slice added another 1 ms × scale. That could be about 8 ms of uploads on one frame.
- **Fix:** The tick records its upload time, and the next frame slice only gets what is left of the shared budget (the CPU profile's budget × scale), never more than its old cap. Frames without a tick behave as before.
- **Test:** `the_frame_slice_gets_only_what_the_tick_left`.
- **Check in game:** `/tp` 20k blocks into new terrain with the frame log on. The worst frame and 1% lows over the next 10 s should improve, and every tick frame's upload time should stay under the single budget. The fill should take about as long as before.

### 12. LOD fog jumped when the ring became resident; dry land below y=63 darkened
`assets/.../include/lod_quad_frag.glsl`, `lod_quad_blocks.glsl`, `src/render_bridge.rs` (`quad_params_bytes`), `src/far_ring_gpu.rs` (`fog_near`), `src/shader_pack.rs` (pack prelude)

- **Problem:** The LOD quads' far-ring fog took `misc.w` (the ring-water threshold, 0 unless the ring is GPU-resident) as its start, while the ring itself starts its fog at vanilla's edge (`FarLevel.blend.z`). The two disagreed on the octree path, and the LOD's fog jumped when residency changed. The sea-floor darkening used a fixed sea level of 63, so dry valleys and badlands floors below 63 went dark. Under a shader pack the same test painted them sea-floor blue.
- **Fix:** `QuadParams` gained `far.x`, the far ring's own fog start for this frame (160 bytes now; the pack prelude declares it too). The depth tint, and the pack prelude's sea-floor colour, now apply only to faces without full sky light. Water columns store `15 − depth` sky light, and vanilla chunks carry real light, so sea floors still darken, while open-air land keeps sky 15.
- **Check in game:** Find a valley floor below y=63 (badlands, or a deep river valley) at LOD distance. It should be lit like the land around it, with and without a shader pack. Ocean floors should still darken with depth. With the far ring on, fly from the octree path to the GPU-resident path (or toggle the setting) and screenshot: the fog at the LOD/ring seam should not jump.

### 16. A failed far-ring GPU dispatch left holes that never filled (found in the second pass)
`src/far_ring.rs` (`forget_gpu_jobs`, `forget_jobs_in`), `src/far_gen_gpu.rs` (`unbuffered`)

- **Problem:** `take_gpu_jobs` marks tiles as written when it hands out jobs. When the compute pass was not added or the pipeline was missing, `forget_gpu_jobs` only removed the one tile at each job's `(i0, j0)` corner. A strip the moved window gained spans many tiles, so its cells were never redone, and an unrelated tile was redone instead. Jobs whose ring buffer couldn't be created were skipped silently but stayed marked written. The player saw ring cells keeping the old window's samples, which fail the tag check and draw as holes until the window jumps.
- **Fix:** Forget every tile a job's rectangle overlaps, and forget jobs that have no ring buffer.
- **Test:** `a_forgotten_strip_marks_every_tile_it_crosses_missing`.
- **Check in game:** Hard to trigger on purpose (it needs a failed dispatch). After the `DS_FAR_GEN` fallback or a device reset, fly 1000 blocks: the ring should have no permanent holes.

### 7. Far-ring bookkeeping every frame on the render thread
`src/far_ring.rs` (`State::generation`, `draw_cache`, `missing_cache`, `any_missing`, `take_uploads`, `take_gpu_jobs`)

- **Problem:** Every frame rebuilt hash sets of needed and drawn tiles for all levels (`ready`, unused on the GPU-resident path, plus `drawn_tiles` and `gpu_complete`). `missing_tiles` (allocate, then sort every missing tile of every level) ran twice per frame, in `gpu_work_pending` and again in `take_gpu_jobs`. That was 165 µs with 9 levels, plus about 70 allocations.
- **Fix:** A generation counter is bumped whenever tiles land or are forgotten, a window moves, a level's activity or holes change, or the levels reset. The per-level `(ready, finer tile bits, gpu complete)` triple and whether anything is missing are cached per generation. `ready` is no longer computed on the GPU-resident path. `take_gpu_jobs` only builds and sorts the missing list when something is missing and budget is left. On a still frame with a full ring, the cost is now a few comparisons.
- **Check in game:** Stand still with the ring complete, then fly. The frame log's render-thread time for the far ring (`prepare` and the ring gauges) should drop on still frames. `RingMissing` should read 0 once the ring is full. Screenshots after `/tp` should match before, with no holes where a finer level hands over.

### 11. Far-ring uploads: up to 384 separate `write_range` calls per frame
`src/far_ring_gpu.rs` (`merge_rows`, `prepare`)

- **Fix:** Runs of consecutive rows of one level go out as one write. Two more fixes ride along: a level whose buffer couldn't be created no longer loses the rows it took that frame, and a failed write marks the whole level dirty (`far_ring::mark_level_dirty`, item 5's note).
- **Test:** `consecutive_rows_of_a_level_merge_into_one_write`.
- **Check in game:** On the octree path (not GPU-resident), `/tp` and watch the worst frame while the ring uploads. There should be fewer, larger writes, and the ring should fill as before.

### 5 (note). A failed ring write now re-uploads the whole level
See item 11: the lost level's rows are all marked dirty, and nothing else of the level is written that frame.

### 14. Blocking lock on the F3 path
`src/render_bridge.rs` (`stats`)

- **Fix:** `stats()` uses `try_lock` and shows the last counts when the server holds `rt.inner`.
- **Left as is:** `begin_render_frame` still blocks once, on the very first frame (no `LAST_PARAMS` yet). A fallback there would draw that frame with a default config, which is worse than one wait at world start.
- **Check in game:** With F3 open during heavy ingest (fly fast on a busy server), the frame log's lock-wait samples on the render thread should no longer show `stats`.

### 13. Transition hitch on remote level unload and logout
`src/pipeline.rs` (`Pipeline::clear_all`)

- **Problem:** On a remote level unload or logout, the render thread waits on `pipeline::clear_all` (a barrier) and then `shutdown_and_join`. Inside the barrier the actor freed every store and kept section of the session, which can be hundreds of MB.
- **Fix:** The actor moves those maps to a short-lived `ds-retire` thread and frees them there, so the barrier ends once the actor's current slice is done. The joins stay synchronous: the actor and its queue are shared, so a still-running old actor would race the next session's.
- **Check in game:** After a long session on a server, disconnect (and change dimension on the server). The frame log's worst frame around the transition should drop.

### 18. Legacy remote provider: request plan rebuilt every tick under the runtime lock
`src/lib.rs` (`client_tick_body`, `PLAN`)

- **Fix:** The plan is cached per camera chunk, config and render distance. Within a chunk, the populated and requested checks still run every tick on the cached list.
- **Check in game:** On a server with a legacy LOD provider, tick frames' render-thread time should drop by about 0.1–0.2 ms while standing still.

### 17. Coverage snapshot copied from scratch up to 20 times a second
`src/pipeline.rs` (`publish_dim_status_delta`), `src/octree_ingest.rs` (`Logged`, `CoverageCache`, `coverage_snapshot`)

- **Problem:** While ingest runs, the actor copied every complete section key and partial column stack into fresh hash maps every 50 ms: O(stored sections) per publish, which slowed ingest and so the fill.
- **Fix:** The three coverage maps are wrapped in `Logged`, which records each key written (reads go through `Deref`, so the compiler rejects any write that skips the log). The store keeps the published snapshot and the one before it (the spare). A refresh patches the spare in place with the keys written since it was current, looking each key's current state up, and publishes it. It copies whole only when a reader still holds the spare (server-thread picks hold one only for the pick) or more than 65536 keys changed. `Arc::make_mut` alone would not have helped: `STATUS` always holds the published snapshot, so it would copy every time. Cost: one extra snapshot per dimension in memory.
- **Test:** `a_patched_coverage_snapshot_matches_a_full_copy` (random writes, held snapshots, log overflow; checks the patched snapshot equals a full copy and that the spare is reused).
- **Check in game:** The actor's `ActorPublishUs` counter in the frame log during a `/tp` fill in a world with a lot of stored LOD should fall from growing with the store size to roughly flat. The fill after `/tp` (screenshots ~1 s and ~3 s) should be at least as far along as before.

## Open, ranked

### 15. Minor
- `lod_reset.csh` clears `2*misc.x` translucent commands even when compaction is on. The cost is tiny.
- The opaque LOD shader uses `discard` for dither and cutout, so it gets no early-Z. That is inherent to the dither fade.
- Shader-pack prelude: per-vertex `!keep` collapses wall quads whose corners disagree into slivers.
- The far-ring worker calls `needed_tiles(...).contains(..)` per finished tile (`far_ring.rs` `worker_loop`), which allocates the whole needed list for one membership test. That is on a worker, so it is cheap to leave.
- The far ring now issues up to about 16 draws per level and pass (one per visible block row, item 6). If the engine's per-draw cost ever shows up, merge rows whose gap is small.
- Dead code: fixed in the third pass. The five test-build warnings went (`far_gen_gpu` `Request.key` and the `key` argument of `sample`, `gpu_arena` `Slot.complete`, `mesh` `rows` initial value, the test `SAND`, the `SectionQuads` import), and so did the plain build's three (`ingest_chunk_snapshot` import, `ensure_desired_cache`, `free_blocks`/`largest_free`, all test-only and now `#[cfg(test)]`).
- Found in the third pass, all off the render thread and small:
  - The IO worker (`storage.rs` `run_io_worker`) scans the whole legacy load queue for each task and clones a `PathBuf` and a `String` per queued load to probe `pending_saves`, under the queue lock that the render thread's `drain_responses` also takes. The queue is short in practice (8 loads a tick); key the saves by a borrowed tuple or keep a set of keys if it ever grows.
  - The ingest actor clones the whole block opacity table (`opacities_snapshot`, one byte per block state) for each propagation. Keep it in an `Arc` swapped on change.
  - `mesh_queue` re-buckets an entry on pop whenever its 64-block ring changed since it was pushed, so while flying one pop can walk many stale entries. Ordering stays right; the cost is on the actor.
  - Found in the fourth pass: `IngestQueue::pop_chunk` drops a queued chunk beyond the d0 eviction radius of the last eviction request (`evict_bounds`), and right after a `/tp` that can be the old camera's, like item 25. A dropped *loaded* chunk is not ingested again until it reloads. It lies inside vanilla's render distance, where the LOD isn't drawn, and the distant planner generates the area once it is needed, so the player is unlikely to see it. Dropped distant grids are requested again. If it ever shows, park dropped loaded chunks as item 25 does.
  - Found in the fourth pass: `parallel_map` (`octree_ingest.rs`, propagation) starts up to four scoped OS threads for each level of each propagation, twice per actor iteration during a fill. A scratch timing gave about 0.23 ms per call with trivial work on Windows, so roughly 1 ms per actor iteration. The plans still run faster in parallel, so the spawn pays for itself. A persistent pool would save that millisecond, but rayon isn't among the mod's dependencies, and a hand-written pool would need lifetime erasure for the borrowed store.
  - Found in the fourth pass: `request_stored_sections_for_leaves` (`pipeline.rs`) asks disk only for detail-0 rows `-2..=9` (blocks −64..319). A datapack dimension taller than that never loads its higher or lower saved sections from disk. They are regenerated instead, so this costs time, not holes. Take the range from the store's `y_bounds`.
  - `gen_worker::detail0_paused` walks the done list and the in-flight map on every detail-0 enqueue. Both are small (bounded by `MAX_DONE_CHUNKS` and the pool capacity).

## Checked and found correct
- `lod_ssao_apply` UVs: `gl_FragCoord / (2 × SSAO size)` maps full-resolution pixel `p` to SSAO texel `p / 2` exactly, odd viewports included. The first pass listed this as a bug; it isn't one.
- `lod_select` facing and visibility logic (face ids 0..5 = -Y,+Y,-Z,+Z,-X,+X)
- The items buffer size (3 × sections)
- Sort-key bit layout
- `gpu_arena` slot allocation and reuse
- Chain node lifetime

## Reviewed in the second pass
- `far_ring.rs`, `far_gen_gpu.rs` (job dispatch, readback, program upload), `ds_far_gen.csh` (ring cell encoding, tag/slot maths against `far_ring_geom.glsl`: consistent), the ingest actor loop (`pipeline.rs` ~1479–2192), the mesh worker, `client_tick_body` and `pipeline::client_tick`, `bluemap_feed::tick`, the octree-sync server path in `network.rs`, sky light of water columns in `octree_ingest.rs`.
- Found correct: ring sample tags and toroidal slots agree between the generator and the vertex shader; the mesh worker skips superseded jobs before meshing; the actor's control queue survives `ClearAll`, so a queued answer is never lost.
- `ds_far_gen.csh` keeps `float v[256]` per invocation (1 KiB of private memory, so it spills). That is inherent to the node-program interpreter and is paced by the GPU budget, so it is not listed as a bug.

## Reviewed in the third pass
- `octree.rs` (packed palette storage, `set_cached`, RLE encode and decode, `mip_voxels`, `downsample_2x2x2_onto`, the legacy `LodSection` adapter), `gen_worker.rs` (queueing, back-pressure, throttle, the worker loop, GPU and d2 paths), `mesh_queue.rs`, `canopy.rs`, `colors.rs`, `resource_colors.rs` (texture averages, colormap sampling; the PNG decoder only skimmed), `bakery.rs`, `storage.rs` (the IO worker, `RegionCache` save and load paths, the queue).
- Found correct: the mip's translucent class is meant for water and stained glass, and the real opacity table gives leaves 15 (`default_translucent`), so canopies don't erode at coarse levels. The IO worker never holds its queue lock during disk work, and saves coalesce per key. `set_cached` agrees with `set` (it has a randomized test). The mesh queue terminates and serves the horizon its share.

## Reviewed in the fourth pass
- `octree_ingest.rs` in full (store bookkeeping, eviction, the coverage log and snapshot, `ingest_column_grid` at detail 0 and coarse, chunk ingest and `write_vanilla_section`, `propagate_dirty` and `plan_parent`), the ingest actor loop again for what limits the fill (bursts, evict and bring-back, mesh dispatch, publish), `mesh.rs` (the mesher, light and fluid rules, quad packing), the mesh worker and `dispatch_meshes_for_camera`/`queue`/`apply_mesh_completions` in `pipeline.rs`, `kept.rs`, the planner in `lod.rs` (`plan_desired_sections`, `with_previews`, `fill_order_key`, `collect_leaf_nodes`), the disk request collector, and `api.rs` (skimmed: its calls take `rt.inner` on the caller's thread, with no per-frame render path).
- Found correct: the mesher's light nibbles agree with `Voxel` and `PackedQuad`. Mesh workers skip superseded jobs, and stale completions are dropped by epoch. Bring-back's 16-per-tick cap and its mesh-backlog gate don't limit a fill on return, because the disk path also loads every leaf section that isn't present (kept or not), and `adopt_section` takes whichever arrives first. Parent sections in the planner hand off correctly with the 20/19 hysteresis. Inside-vanilla leaves going last in `fill_order_key` is deliberate: vanilla covers them.

## Not reviewed
Next steps for a fifth pass, in this order:
1. In game, the checks listed under items 22–26 (and the older ones still open). Judge by worst frame and 1% lows in the frame log, with screenshots ~1 s and ~3 s after `/tp`. After item 22 the mesher may no longer be the bottleneck: compare `ActorWorkUs` against `ActorWaitUs` and `MesherBusyUs` during a fill to see whether the actor now is.
2. If the actor is the bottleneck, look next at: the minor `opacities_snapshot` clone per batch, `parallel_map` spawns (above), the `String`-keyed maps in `apply_mesh_completions`/`section_epoch` (a `String` allocated per completion), and `pop_chunk`'s stale bound (above).
3. The files not yet read: `bluemap.rs`, `bluemap_feed.rs` beyond `tick`, `commands.rs`, `config.rs`, `dh_v2.rs` and `fill_trace.rs`. None of them runs on the render thread per frame, except through the paths reviewed above.
