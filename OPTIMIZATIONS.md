# Distant Sunrises: optimization audit

Scope: the GPU-resident path (the default, `octree_lod` off), where the far ring is the
whole LOD: `far_gen_gpu.rs` + `ds_far_gen.csh` generate every level's samples on the GPU,
`far_ring.rs` schedules the tiles, `far_ring_gpu.rs` + `far_ring_geom.glsl` draw them,
`tree_lod.rs` grows and draws trees on GPU readback tiles. Read from the code only (no notes,
docs or history). No build or in-game run was made, so every number below is an estimate
from the code, and each item says how to check it.

Paths are relative to `extras/mods/distant-sunrises/`.

## How the fill time is spent

Almost all of the fill's GPU time is the terrain surface. A surface evaluation is the INTERP
of four lattice-corner FINDTOPs, and each FINDTOP steps down 8 blocks at a time from
`preliminary + 48` (`generator.rs:3207`). Every step re-runs `sloped_cheese`'s Y-dependent
nodes, `base_3d_noise` included, through the interpreter. Climate (one evaluation per cell)
and the surface rules are small next to that.

Corner FINDTOPs per ring cell today (`ds_far_gen.csh:800-846`, `far_gen_gpu.rs:744-761`).
The lattice cell is taken as 4 blocks, which is what `surface_range` checks:

| level | spacing | lattice fast path | surface evals per cell | corner FINDTOPs per cell | cells (window less finer hole) | corner FINDTOPs |
|---|---|---|---|---|---|---|
| 0 | 1 | no (step 1 not aligned) | 1 (no sub-samples) | 4 | 261k | 1.0M |
| 1 | 2 | no (step 2 not aligned) | 5 (centre + 4 sub-samples) | 20 | 196k | 3.9M |
| 2 | 4 | yes | 5 | 5 | 196k | 1.0M |
| 3 | 8 | yes | 5 | 5 | 196k | 1.0M |
| 4..9 | 16..512 | yes | 5 | 5 | 196k each | 5.9M |
| | | | | | total | about 12.8M |

Level 1 alone is about 30% of the fill, and levels 0+1 about 40%. Both lie inside or right
around vanilla's square. Items 1 and 2 below act on this table directly.

---

## A. Fill-time wins (largest first)

### 1. Levels 0-3 evaluate the same lattice corners up to 60 times: share them (exact, no look change)

- Where: `ds_far_gen.csh:809-827` (each sample and sub-sample runs `run(surface)`),
  `far_gen_gpu.rs:744-761` (`surface_range` takes the corner-only path only on a 4-aligned grid).
- Why it costs: the surface is a bilinear INTERP of four lattice-corner FINDTOPs. At 1-block
  spacing, 16 cells share each set of corners, yet every cell runs all four FINDTOPs (64x the
  distinct work). At 2-block spacing each cell runs 5 surface evals x 4 corners = 20 FINDTOPs
  where about 0.33 distinct corners per cell exist. At 4 and 8 blocks the sub-samples snap to
  lattice points that are the neighbouring cells' centres (step 4) or shared midpoints (step 8).
- Fix: for a job at spacing <= 8, first dispatch a lattice pass. It runs the corner-0 FINDTOP
  set (the existing fast path) once per 4-block lattice point covering the job rectangle plus
  a one-point border, and writes height and preliminary to a scratch storage buffer. The cell
  pass then reads the four corners and does the INTERP arithmetic itself
  (`ds_far_gen.csh:337-343`). The steepness neighbours (`P_STEEP_X/Z`, +4 blocks) are lattice
  points too, so they come from the same buffer. In the same frame's compute pass this is one
  extra dispatch per level. The result is bit-identical to today's INTERP.
- Savings: levels 0-3 go from about 6.9M to about 1.1M corner FINDTOPs. Total fill work drops
  from about 12.8M to about 7.0M, roughly 45%: the 9 s of GPU work becomes about 5 s.
- Check: `DS_FAR_GEN_VERIFY=1` parity must stay where it is. In the frame log, compare
  `RingCells` and total GPU ms over the fill, and time from /tp to `RingMissing` = 0.

### 2. Sub-samples are not shared between cells (levels >= 4): sample cell corners

- Where: `ds_far_gen.csh:800, 812-815, 835-846`.
- Why it costs: each cell takes its centre plus four sub-samples at +-spacing/4. None of those
  points is shared with another cell, so every cell costs 5 surface evals.
- Fix: put the four sub-samples on the cell corners (+-spacing/2) and compute them in a corner
  pass, the same scratch-buffer pattern as item 1. Each corner serves four cells, so a cell
  costs 1 corner eval plus its centre (2 evals), or 1 eval if the centre is dropped and the
  majority/tie rule runs on the four corners. This changes the sampling pattern slightly, but
  it does the same job (the cell stands for its footprint, so rivers don't flicker between levels).
- Savings: levels >= 4 go from 5.9M to 2.4M (centre kept) or 1.2M (centre dropped). On top
  of item 1 the total is about 3.5M or 2.3M corner FINDTOPs, 70-80% below today. That brings
  the fill to about 2.5-3.5 s of GPU work.
- Check: same counters as item 1. Take screenshots of a coastline and a river at a 64-block
  level before and after, to confirm that water and land don't jump between levels.

### 3. Tree tiles take 8192 cells off the ring's budget every frame

- Where: `far_gen_gpu.rs:37-43` (2 urgent tiles a frame while the ring pends),
  `far_gen_gpu.rs:991-998` (`b.saturating_sub(batch.len() * SAMPLES)`), `tree_lod.rs:45, 362`
  (every tree area within 1088 blocks is urgent).
- Why it costs: right after a /tp the ring budget is small (`GpuPace` starts at 2048 cells
  and halves to 1024 on every slow frame, and frames are slow then). Two 64x64 tree tiles
  cost 8192 "cells", so the ring gets nothing from the budget until it grows past that, and
  at a typical 10-20k budget it gets about half. The 1-block tree tiles are also unaligned, so
  each sample runs all four corner FINDTOPs (`tree_lod.rs:355`). One tile therefore costs
  about as much as 3,300 level-4 ring cells.
- Fix: during the first fill (`ring_pending`), give the urgent tiles their own small budget
  instead of subtracting from the ring's, or make them 0 a frame until the ring's on-screen
  tiles are written. Once item 1 lands, the tree ground should come from the lattice-pass
  path as well, with `step 1` requests using a shared-corner dispatch.
- Savings: up to about 2x ring throughput in the first 1-3 s after a /tp. This is most of the
  "seconds of nothing" at the start.
- Check: in the frame log, `RingBudget` against `RingCells` per frame for the first 3 s after
  /tp. Today `RingCells` should be close to `RingBudget - 8192` or 0.

### 4. Stale GPU requests survive a /tp and run before the new location's

- Where: `far_gen_gpu.rs:298-304` (queue), `tree_lod.rs:257-282` (`set_camera` drops held
  areas but not queued requests), `tree_lod.rs:602-631`.
- Why it costs: 40 tree workers each wait on several tiles. After a /tp, every tile already
  queued for the old position stays in `SHARED.queue` and is dispatched, read back and then
  thrown away. These urgent requests go ahead of the new area's tiles, at 2 a frame, so
  roughly 100-200 stale tiles take 1-3 s of the urgent lane and (through item 3) of the
  ring's budget. Requests whose caller already gave up after `ANSWER_TIMEOUT` (8 s) are
  dispatched as well.
- Fix: stamp each `Request` with a camera epoch, or the area/tile key plus a deadline. In
  `setup`, drop requests from an older epoch or past their deadline when popping (answer
  `None`). Bump the epoch in `tree_lod::set_camera` when the area jumps by more than `KEEP`.
- Savings: removes the stale backlog entirely, 1-3 s of the tree lane and part of the ring's
  budget after a long /tp.
- Check: count dispatched-but-unclaimed readbacks (a counter where `req.reply.send` fails).
  It should be about 0 after the fix.

### 5. A vegetation update throws away the whole ring, levels that don't use canopy included

- Where: `far_gen_gpu.rs:520-538` (`refresh_vegetation` -> `far_ring::restart_levels`),
  `far_ring.rs:893-902`, `ds_far_gen.csh:768` (the canopy only tints cells with `step > 4`).
- Why it costs: each newly surveyed biome bumps `vegetation::version`. At most every 10 s,
  every level then restarts and the full ring is generated again. Levels 0-2 (spacing 1-4)
  never read the canopy words, and they are about 47% of today's work (see the table). A /tp
  into biomes this world hasn't surveyed gets one or more full extra fills.
- Fix: restart only the levels with spacing > 4, and don't clear their tiles. Mark them for
  re-dispatch at low priority (behind missing tiles), so the old samples keep drawing until
  they are overwritten.
- Savings: on a fresh-biome /tp, from one or more full extra fills (9 s each today) down to
  the coarse levels only, done after the visible fill.
- Check: run with an empty `vegetation.txt`, /tp to a forest, and count `RingCells` over 30 s.

### 6. Every tile job is its own tiny dispatch

- Where: `far_gen_gpu.rs:1063-1099` (one `dispatch` per job, 1024 threads = 16 workgroups),
  and `1042-1062` for readback tiles.
- Why it costs: a 32x32 tile is 16 workgroups of 64, far too few to fill a GPU, and FINDTOP
  makes the threads finish at very different times. Consecutive dispatches write the same
  ring buffer (`Out`). If the host inserts a storage barrier between them, as wgpu-style
  usage tracking does for read-write storage, each tiny dispatch drains the GPU before the
  next starts. A 20k-cell frame becomes 20 serialized, under-filled dispatches.
- Fix: upload the frame's job rectangles (level, i0, j0, w, h, prefix cell offset) to a small
  storage buffer and issue one dispatch per level, or one in total with the ring buffer
  chosen per job. Each thread finds its job by binary search over the prefix offsets.
- Savings: unknown without a profile. On drivers that serialize, 1.3-2x kernel throughput is
  plausible. It also cuts the per-dispatch bind and uniform overhead.
- Check: compare GPU ms per 10k ring cells before and after with a GPU profiler (RenderDoc or
  Nsight) on one fill frame. The tell is gaps between the `far_gen` dispatches.

### 7. Under a shader pack, the pacer cannot see the ring's cost

- Where: `far_gen_gpu.rs:621-682` (`GpuPace`).
- Why it costs: the code itself notes that `gpu_time_ns` misses this work under a pack. The
  budget is then driven only by "slow frame -> halve", plus a x1.25 cap on growth per reading.
  It saw-tooths, and right after a /tp (when frames are noisy from chunk loading) it sits near
  `MIN` = 1024 cells. The target share is also relative (`quiet * 0.25 + 2 ms`), so a heavy
  pack whose quiet frame is long gets a small absolute GPU slice.
- Fix: estimate the cost per cell directly. Keep a running regression of `frame_ms` against
  cells dispatched in the frame it shows up in (or against corner-FINDTOP units, so level cost
  differences don't confuse it). Set `budget = target_ms / ms_per_cell`, with an absolute
  target (for example 6-8 ms a frame), and allow a larger target for the first few seconds
  after `since_jump()` while the view is empty. Charge jobs in cost units (level 1 cells cost
  4-5x level 4+ cells until items 1 and 2 land).
- Savings: steadier, higher average throughput under packs. Expect 1.5-2x fill speed with a
  pack and fewer spikes, since the controller stops overshooting and then halving.
- Check: in the frame log, the `RingBudget` trace over a fill with a pack on, plus the 1%-low
  frame time.

### 8. FINDTOP starts 48 blocks above the estimate (CPU and GPU together)

- Where: `crates/sunrise-world/src/worldgen/generator.rs:3207-3225`, `ds_far_gen.csh:362-383`.
- Why it costs: every step is a full `sloped_cheese` evaluation. Starting at `preliminary + 48`
  on an 8-block grid costs about 6 steps before the usual crossing near the estimate.
- Fix: probe at `preliminary + 8`. If that is air, step down as now. If it is solid, step up
  until air, then refine. This only differs where there is a second air-solid crossing
  between +8 and +48 (overhangs), and the CPU reference (`export_eval.rs`) must change with it.
- Savings: about 30-50% of the FINDTOP steps, which multiplies with every item above.
- Check: `DS_FAR_GEN_VERIFY=1` and the `density_parity` binary for the height error;
  screenshots of a mountain range for overhang artifacts.

### 9. Band-limit only from 128-block spacing

- Where: `far_ring.rs:61` (`BAND_LIMIT_SHIFT = 7`), `ds_far_gen.csh:111-119`.
- Why it costs: levels at 4-64 blocks evaluate every octave, including those far above the
  level's Nyquist rate. Those octaves only alias, and they are skipped further out anyway.
- Fix: band-limit from 8 or 16-block spacing. The weight ramp already exists.
- Savings: depends on the octave spread of `base_3d_noise` and the climate noises; probably
  10-30% on levels 3-6. Look at it after items 1-2.
- Check: ring cells per GPU ms on those levels, and screenshots for shimmer at those distances.

### 10. A medium /tp dispatches huge unpaced strips in one frame

- Where: `far_ring.rs:969-985` (a move under HALF/2 keeps tiles and adds `entered_strips`),
  `far_ring.rs:1286-1292` (strips are taken "whatever the budget").
- Why it costs: a /tp of about 2,000 blocks moves the 16-block level by 125 samples (< 127),
  so it is not treated as a jump. That gives two strips of about 125 x 511 cells, around 128k
  cells, plus 64k on the 32-block level, all dispatched in one frame. With today's per-cell
  cost that is hundreds of ms of GPU in one frame: the worst frame and the 1% low. This hurts
  frame time more than fill time.
- Fix: when a frame's strips exceed the budget, hand the excess back as missing tiles
  (`forget_jobs_in` on the strip, exactly what it is for) so they go through the paced path.
  Or treat a move of more than ~16 samples as a jump for that level.
- Savings: removes a multi-hundred-ms spike on mid-range teleports and fast flight.
- Check: the frame log's worst frame after `/tp ~2000 ~ ~`, with `RingCells` in that frame.

### 11. Levels 0-1 are generated first, under vanilla's square

- Where: `far_ring.rs:1204-1238` (priority `d / spacing`: level 0's nearest tiles come
  first), `far_ring.rs:1307`.
- Why it costs: level 0 (±255 blocks) and most of level 1 lie inside vanilla's render
  distance. They only stand in until vanilla's chunks load, but they rank ahead of the
  visible far levels. Item 1 makes them cheap, so this matters less after it.
- Fix: until item 1 lands, scale the priority of tiles wholly inside `view.vanilla_blocks`
  the way off-screen tiles already are (x4).
- Savings: the visible far ring completes 1-2 s sooner today. Small after item 1.
- Check: screenshots 1 s and 3 s after /tp.

### 12. (Large, structural) Compile the density program to GLSL instead of interpreting it

- Where: `ds_far_gen.csh:40` (`float v[256]` per thread), `246-389` (the interpreter),
  `577` (`rule_noise[32]`), the 40-entry stacks.
- Why it costs: 1 KB+ of dynamically indexed private memory per thread lives in
  scratch/local memory. Every node reads its opcode and operands from a storage buffer, and
  every Perlin layer re-reads its constants. Occupancy and latency are both poor.
- Fix: generate straight-line GLSL from `SurfaceProgram` when the program is built
  (constants folded, `v[]` as named locals, one function per node set), compile once and cache.
  This also answers the 36 s cold-compile note at `ds_far_gen.csh:780-786`, since the
  generated code has no ten inlined interpreter copies.
- Savings: typically 3-10x for an interpreter-to-codegen move on GPUs. It is the biggest item,
  and the costliest to build and keep in parity.
- Check: the same parity and frame-log counters.

---

## B. Frame time (worst frame, 1% lows)

### 13. Readback tiles are decoded on the render thread

- Where: `far_gen_gpu.rs:864-877` (inside `setup`, under the `GPU` lock: bytes -> `Vec<u32>`,
  `raw_from_words`, `note_biomes`).
- Why it costs: `raw_from_words` calls `RawTile::put_top` 4096 times. That is a linear palette
  search with two string compares per entry (`far_ring.rs:233-249`), and `to_owned()` on each
  new entry. At about 50-100 µs a tile and up to 48 urgent tiles a frame, that is up to about
  5 ms on the render thread.
- Fix: send the raw byte vector over `req.reply` and let the waiting thread decode it. The
  channel type changes to `Option<Vec<u8>>`, or to an enum.
- Savings: up to a few ms in the frames that answer many tiles.
- Check: the `HookFarGenUs` counter in the frame log.

### 14. Ring bookkeeping is redone every frame during the fill

- Where: `far_ring.rs:1303` (`st.generation += 1` per taken tile), which invalidates
  `draw_cache` (`far_ring.rs:1077-1095`: `drawn_tiles` + `gpu_complete` for every level) and
  `missing_cache`. `missing_tiles` then runs twice a frame (`gpu_work_pending` ->
  `any_missing`, then `take_gpu_jobs:1294`).
- Why it costs: with about 10 levels x 289 tiles, each pass does `needed_tiles`, a
  `HashMap<(i32,i32), Arc<Vec<Sample>>>` lookup per tile plus 4 more in `covered_by_finer`,
  builds a `HashSet` per level and sorts. That is roughly 50k SipHash lookups a frame, about
  1-1.5 ms of render-thread CPU through the whole fill.
- Fix: keep each level's written tiles as the 32x32 bitset (`tile_bits` already defines the
  layout) instead of a HashMap. Bump `generation` once per `take_gpu_jobs` call, not per tile.
  Have `take_gpu_jobs` return the "anything left" flag so `gpu_work_pending` doesn't recompute it.
- Savings: about 1 ms a frame during the fill.
- Check: the frame log's CPU time for the far-gen hook and `prepare`.

### 15. Tree LOD rebuild clones every run under the shared lock, then re-uploads everything

- Where: `tree_lod.rs:853-865` (`st.areas.iter().map(|(a, r)| (*a, r.clone()))` under the
  state lock), `tree_lod.rs:257-282` (`set_camera` takes that lock from the client tick),
  `far_ring_gpu.rs:842-864` (the whole box buffer is re-written on every new version).
- Why it costs: hundreds of thousands to millions of runs are copied while the client tick's
  `set_camera` and every tree worker wait. Then every 400 ms during the fill, several MB are
  written on the render thread. Both show up as periodic hitches in the 1% lows.
- Fix: store areas as `Arc<Vec<Run>>` so the snapshot is pointer copies. Write the box buffer
  per area into fixed slots (or double-buffer and write only the changed areas' ranges).
- Savings: removes a periodic multi-ms stall on the client tick and the render thread.
- Check: the frame log's worst frames during the first 10 s after /tp in a forest.

### 16. Tree boxes: all six faces, every box, every frame, no culling

- Where: `tree_lod.rs:67` (36 vertices a box), `far_ring_gpu.rs:918` (one non-indexed draw of
  all boxes), `far_ring_geom.glsl` `far_box_vertex`.
- Why it costs: every box out to 1024 blocks runs 36 vertex invocations, including the
  bottom face, faces pointing away from the camera and boxes behind the camera. A forest
  within the 1-block zone is hundreds of thousands of boxes, so 10M+ vertex invocations a
  frame (twice under a pack with a shadow pass, if the pack draws it there).
- Fix: draw 18 vertices a box and pick the three camera-facing faces in the vertex shader
  from the sign of (box centre - camera). Drop the bottom face. Sort boxes by area and draw
  only the area ranges that pass the frustum test already written for the ring
  (`visible_ranges`).
- Savings: about 50% of the tree vertex work from face selection, and about 60-70% more from
  frustum culling at a normal FOV.
- Check: GPU ms a frame in a dense forest view, trees on vs `DS_TREES=0`.

### 17. Ring draw: 12 vertex invocations a cell, most walls collapse

- Where: `far_ring_geom.glsl` `far_ring_vertex`, `far_ring_gpu.rs:338-357` (3 quads a cell).
- Why it costs: about 10 levels x about 200k drawn cells x 12 vertices is about 25M vertex
  invocations a frame, plus the water pass. Each does 1-2 storage fetches and the hole,
  vanilla and tile tests. On flat ground most walls end with `abs(h2 - h) < 0.01` and are
  collapsed after all that work.
- Fix: in the ring job's compute pass (which already writes the samples), also compact the
  list of cells with real walls per 32x32 block. Draw tops from the static index buffer and
  walls indirectly from the compacted list.
- Savings: probably 40-60% of the ring's vertex work. Needs a profile to rank it against the
  pack's own cost.
- Check: GPU ms for the `far_ring` draws in RenderDoc.

### 18. `vanilla_drawn_bits` runs twice a frame

- Where: `far_ring_gpu.rs:667`, `render_bridge.rs:1779`.
- Fix: compute it once per frame and keep it in the frame state. A small saving.

---

## C. Memory

### 19. Ring index buffers: about 25 MB of VRAM

- Where: `far_ring_gpu.rs:338-357, 582-616`. 511² cells x 18 u32 indices is 18.8 MB, and the
  tops-only copy for water is another 6.3 MB.
- Fix: draw non-indexed and derive the cell from `gl_VertexIndex` with the block-ordered
  layout in the shader (block = vi / (BLOCK² x 18), and so on). Culled ranges still map to
  contiguous vertex ranges. This loses the post-transform reuse of 2 of 6 vertices, so do it
  together with item 17 or only if VRAM is tight.

### 20. Ring buffers: 18 x 2.09 MB are allocated lazily, never shrunk

- Where: `far_ring_gpu.rs:489-509`. Levels past `view.levels` keep their buffer after the reach
  is lowered. Release the rings of levels that stay inactive for a while. About 2 MB each.

### 21. Tree tile cache: 768 x about 20 KB plus palettes

- Where: `tree_lod.rs:578`. About 15-20 MB of RAM, fine. If item 1 replaces the 1-block tree
  ground with lattice data, keep lattice heights (about 1/16 the size) instead.

---

## D. Correctness notes found along the way

- `ds_far_gen.csh:800, 814` with the corner-only path (`far_gen_gpu.rs:744-761`). The fast path
  is chosen from the grid's alignment, but at spacing 4 and 8 the sub-samples sit at ±1 and ±2
  blocks, which are not lattice points. If corner 0's context floors to the lattice, the four
  sub-samples become `(x-4|x, z-4|z)`: one of them duplicates the centre, and the cell is
  biased toward -x/-z by half a lattice cell. If it doesn't floor, those heights are wrong.
  Item 1 removes the question.
- `far_gen_gpu.rs:1001`: `take_gpu_jobs` marks tiles written before the dispatch. When
  `ring_buffer` fails for a level, `forget_gpu_jobs` puts them back, but `RingCells` and the
  budget were already spent. This is harmless but skews the pacer.

## Suggested order

Items 1 and 3 first: together they should reach the 5 s target, and item 1 keeps the output
exact. Then 4, 10, 13 and 14 for worst frames, 2 or 8 for margin under heavy packs, and 6
once a GPU profile shows whether the dispatches serialize.
