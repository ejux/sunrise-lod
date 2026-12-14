# Distant Sunrises: GPU path audit

Scope: `extras/mods/distant-sunrises`, traced end to end from the code. This covers the far-gen
kernel and its queue (`far_gen_gpu.rs`, `ds_far_gen.csh`), the pacers, the far ring's jobs,
uploads and draws (`far_ring.rs`, `far_ring_gpu.rs`, `far_ring_geom.glsl`, `ds_far_ring.*`), the
tree tiles and boxes (`tree_lod.rs`, box mode), the host readback path it relies on
(`crates/sunrise-client-render/src/gfx/mod_readback.rs`, `mod_frame_graph.rs`), and the octree
selection and quad pipelines (`lod_select.csh`, `lod_quad_*.glsl`). Nothing was built or run. Every
claim below comes from reading code, and the "check" lines say how to confirm it in game.
REVIEW.md was read only after the findings were written; the comparison is at the end.

Ranked by expected effect on worst frame and 1% lows. "Spike" means a single long frame; "steady"
means a cost paid every frame.

---

## 1. Window strips go out unbudgeted: a /tp of a few thousand blocks writes ~100k+ cells in one frame (spike)

- `src/far_ring.rs:973-978` marks a move as "near" when it is under `HALF/2` = 127 samples. A near
  move keeps the window's tiles and queues `entered_strips`, which can be up to 127 x 511 = 65k cells
  per level.
- `src/far_ring.rs:1286-1292` (`take_gpu_jobs`) drains every strip of every level "whatever the
  budget". Only missing tiles are paced.
- A /tp of about 2,000 blocks is "near" for every level with 16-block or coarser spacing. Level 4 gets
  a strip of about 125 x 511 cells, level 5 about 62 x 511, level 6 about 31 x 511, and so on: roughly
  130k cells in one dispatch batch. REVIEW's measured cost under a shader pack is about 3 µs of GPU
  per cell, which comes to about 0.4 s of GPU in one frame. Short teleports, `/spreadplayers`, and
  respawns a few thousand blocks away all hit this. Fast flight does not, because each strip is
  then only 2 x 511 cells.
- **Fix:** on a near move, don't queue strips. Instead, remove from `level.tiles` every tile the
  gained rectangle overlaps (the same loop as `forget_jobs_in`). `missing_tiles` then redoes those
  tiles nearest first under `GpuPace`'s budget. Meanwhile the coarser level shows through, because
  `finer_tiles` is built from written tiles. The waste is the old part of each edge tile, at most
  31 columns per strip. Delete `Level::strips` and `entered_strips`. Keep the jump branch as it is.
- **Check:** `/tp ~2000 ~ ~` on generated ground with the frame log on. Today expect one frame of
  several hundred ms with `RingCells` > 100k. After the fix, `RingCells` per frame should stay
  within `RingBudget`, and the worst frame should be near the steady state.

## 2. Urgent tiles grow with frame time, so a slow frame buys a slower one (positive feedback, spike)

- `far_gen_gpu.rs:37-43`: `urgent_tiles = 360 tiles/s x frame time`, capped at 48. At 100 ms that is
  36 tiles. `far_gen_gpu.rs:965-972`: when the ring has nothing pending, `allowed =
  paced.max(urgent)`, so the urgent count bypasses both pacers.
- Each tile is 4,096 samples with a full biome search. Tree tiles at step 1 also miss the
  lattice-corner fast path (`surface_range`, `far_gen_gpu.rs:744-760`: `step % cx != 0`), so they
  run all four corners, about 4x a ring cell. 48 of them is about 200k full-cost samples, plus
  the readback work in item 3.
- `far_gen_gpu.rs:996-998` subtracts the tiles from the ring's budget, but nothing caps the tiles
  themselves. One long frame (GC, chunk burst) raises the next frame's tile count, which makes that
  frame longer too.
- **Fix:** charge urgent tiles to `GpuPace` in cells: `urgent.min(budget_cells / (4 * SAMPLES)).max(1)`.
  The factor 4 accounts for the unaligned tree tiles. Use a fixed per-frame count, not one scaled
  by `frame_ns`. Keep at least one tile a frame so trees still progress. Update the
  `urgent_tiles_keep_their_rate_through_long_frames` test to the new rule.
- **Check:** `/tp` to unseen forest with `DS_TREES=1`. Watch the frame log's worst frame for the
  first 5 s and `lod_gpu=` in `/ds status`. Compare runs with `DS_TREES=0`: today's gap in worst
  frame is mostly this. Expect `trees_missing` to take a little longer to reach 0, with no frame
  over about 2x the median.

## 3. One staging buffer per tile, created on the render thread behind two blocking error-scope pops (CPU spike)

- `far_gen_gpu.rs:1061` calls `request_readback` once per tile, up to 48 times a frame.
- `mod_readback.rs:158-175`: each request does `create_buffer` for a 32 KiB `MAP_READ` buffer plus
  `push_error_scope` x2 and `pollster::block_on(pop)` x2. Each completion then needs its own
  `map_async`, `get_mapped_range`, a `to_vec`, and on the mod side a `chunks_exact` into a new
  `Vec<u32>` (`far_gen_gpu.rs:868-871`). Allocating 48 buffers a frame causes allocator churn in
  the driver. The error-scope pops can sync with the device queue on some backends, which is
  render-thread time the pacers can't see.
- **Fix (mod side, no engine change):** give each frame's batch contiguous slots and read them back
  with one ticket. Keep `free` as a ring of `SLOTS`, take `n` consecutive slots, and call
  `out.request_readback(host, first * TILE_BYTES, n * TILE_BYTES)` after the last dispatch. Store
  `(ticket, first, Vec<Request>)` in flight. Split the batch where the ring wraps, which costs at
  most two tickets a frame. Decode words with `bytemuck::cast_slice` instead of rebuilding them.
- **Fix (engine, optional):** pool the staging buffers by size in `ModReadbacks`, and validate
  sizes up front instead of using error scopes.
- **Check:** the frame log's `HookFarGenUs` during a tree fill. It should drop from about
  1-3 ms, scaling with tiles, to under 0.3 ms. A PIX or RenderDoc capture should show one copy per
  frame instead of dozens.

## 4. Tree boxes: every box every frame, back faces rasterised, whole buffer re-uploaded every 400 ms (steady and spike)

- `far_ring_gpu.rs:914-919` draws `boxes x 36` non-indexed vertices with no frustum test.
  REVIEW counts about 300k boxes after a fill, which is about 11M vertex invocations a frame,
  including everything behind the camera.
- The ring pipeline is `.cull(false)` (`far_ring_gpu.rs:203`) because ring walls wind both ways.
  Trees share it, so the back half of every box is rasterised and depth-tested too, including the
  bottom face (`far_ring_geom.glsl:109`), which is never seen from above.
- `tree_lod.rs:845-953` rebuilds every box whenever `dirty` (each grown area, each area-boundary
  move), at most every 400 ms. `far_ring_gpu.rs:842-864` then uploads the whole byte vector (MBs)
  with `write_range`, on the render thread, during the fill when frames are already heavy. The
  buffer also reallocates whenever it grows past a power of two.
- **Fix:**
  - (a) In `far_box_vertex`, collapse a face whose outward normal points away from the camera.
    The test is `dot(n, face_centre_rel) > 0`, and it is uniform over the face's 6 vertices.
    Set `v.cull = true`, so the vertex shader writes `gl_Position = 0`.
  - (b) Cull per area: keep the build output ordered by area with a `(area, first_box, count)`
    table in `Built`. In `draw_trees`, test each area's AABB against `frustum_planes` (y range
    from its runs) and draw only the visible ranges, merging adjacent ones as `visible_ranges` does.
  - (c) Upload only changed areas: give each area a fixed slab in the buffer, or append and
    compact rarely, and write just the slabs that changed.
- **Check:** `/ds status` boxes count and the frame log's `GpuUs` looking at the sky versus at a
  forest, with `DS_TREES=0`/`1`. After (a) and (b), looking away from the trees should cost about
  nothing. After (c), there should be no 400 ms-period spikes in `frame_time` during a fill.

## 5. Ring levels under vanilla's square still run every vertex; walls there rasterise and discard (steady, 1% lows)

- `far_ring_gpu.rs:690-750`: `visible_ranges` culls by frustum only. Level 0 (1 block, ±255) sits
  entirely inside vanilla's square from render distance 16 up, and levels 1-2 mostly do from 32.
  Every one of their visible cells still runs 12 vertex invocations with 2-3 storage fetches and a
  bitmap lookup (`far_ring_geom.glsl:139-237`).
- `far_ring_geom.glsl:229`: tops over vanilla collapse (`part == 0 && over_vanilla`), but walls
  never do. The comment at 228 says this is because `over_vanilla` depends on the corner's y. So
  every step wall at 1-4 block spacing under vanilla's terrain is rasterised and then discarded per
  pixel (`ds_far_ring.fsh:44`). This is the remainder of REVIEW item 1.
- **Fix:**
  - (a) CPU: in `visible_ranges`, take vanilla's reach and `standing_in`. When not standing in, skip
    a block whose whole xz box is inside `vanilla_reach - 16` and whose chunks are all drawn (test
    the bitmap from `vanilla_drawn_bits`, already computed this frame). Pass the bits in and compute
    them once (see item 12).
  - (b) GPU: for walls, compute `over_vanilla` at both `lo` and `hi` heights. Collapse the wall when
    both are over vanilla (and the chunk is drawn), so the decision is uniform across the quad.
- **Check:** at render distance 16-32 on flat-ish terrain, compare `GpuUs` with the ring on against
  `DS_RING_NO_BIOME=4` (level hues, which shows which levels draw where). Expect a few ms less on an
  iGPU, less on a dGPU. No visual change, except during the 1.5 s stand-in after a /tp, which (a)
  must keep drawing.

## 6. One failed readback disables the GPU path and leaves every queued request waiting 8 s (bug, hitch)

- Three places store `FAILED = true` and leave queued and in-flight requests unanswered:
  - `far_gen_gpu.rs:878-883`, on a readback error;
  - `:1024-1029`, when the pipeline is missing;
  - `:1114-1116`, when the pass can't be added.
- After that, `setup` returns at line 856-858. Nothing answers the other `in_flight` entries or
  `SHARED.queue`, whose `Sender`s stay alive in the static. Every waiting thread (up to 40 tree
  workers and the far-ring samplers) blocks until `ANSWER_TIMEOUT` = 8 s (`far_gen_gpu.rs:308-312`).
  Then everything falls back to the CPU sampler for the rest of the run, which is far slower.
- A readback is "Lost", and returns `Err`, whenever the frame graph didn't run the node
  (`mod_readback.rs:208-211`). This happens when the mod graph is skipped on a cycle or a compile
  error (`mod_frame_graph.rs:868-879`) or when a shader pack skips the stage. That is a single bad
  frame, not a broken GPU.
- **Fix:**
  - (a) Add `fn fail_all(gpu)`, which drains `SHARED.queue` and `in_flight` and replies `None`, and
    call it wherever `FAILED` is set.
  - (b) Treat a lost readback as retryable: answer `None` for that tile only and count it. Set
    `FAILED` only after N consecutive losses, say 30, or on an actual device error.
- **Check:** force a loss: temporarily return early before `add_compute_pass` for one frame in a dev
  build, or set `DS_FAR_GEN=gpu` with a pack that skips the opaque stage. Today `/ds status` shows
  `far_gen=…(failed)` and trees stall about 8 s. After the fix the next frame carries on.

## 7. Readback tickets leaked on a program change (leak)

- `far_gen_gpu.rs:891-894`: on a new program (dimension change), `old.in_flight` tickets are dropped
  without `ticket.release(host)`. `mod_readback.rs` keeps a `Ticket` (with its staging buffer) until
  it is polled or released (`storage_buffer.rs:163-167`), so each dimension change can strand up to
  `SLOTS` x 32 KiB = 5 MiB of staging memory until the mod unloads.
- **Fix:** `let _ = ticket.release(host);` in that loop. Release the tickets in `fail_all` (item 6)
  too.
- **Check:** hop through a portal 20 times while a tree fill runs and watch process GPU memory or
  the readback table size (a debug count in `ModReadbacks`). It should stay flat.

## 8. Ring buffers keep the old dimension's samples (stale data)

- On a dimension change `far_ring.rs:913-924` resets every level on the CPU, but the GPU rings
  (`far_ring_gpu.rs` `Gpu::rings`) aren't cleared. The vertex shader accepts any sample whose
  valid bit is set and whose tag (the low bytes of i and j) matches (`far_ring_geom.glsl:36-40`).
  So at the same coordinates, the old dimension's terrain draws until its tiles are rewritten.
  This shows up, for example, going to the End near 0,0 or using `/execute in` teleports at equal
  coordinates.
- **Fix:** when `changed_dim` is set, raise a flag that `far_ring_gpu::prepare` acts on by
  releasing `rings` (they are recreated zeroed on the next `ring_buffer`). Alternatively, fold a
  2-bit dimension epoch into the tag: there is room if the tag uses 7 bits per axis.
- **Check:** stand near 0,0 in the overworld, `/execute in minecraft:the_end run tp @s 0 100 0`, and
  look for overworld hills in the End's void for a second or more.

## 9. `missing_tiles` scanned and sorted twice per frame during a fill (CPU, render thread)

- `take_gpu_jobs` bumps `st.generation` for every tile it takes (`far_ring.rs:1303`), which
  invalidates `any_missing`'s cache. The next frame, `gpu_work_pending` (called from
  `far_gen_gpu.rs:951`) rebuilds `missing_tiles` in full, and `take_gpu_jobs` builds it again
  (`far_ring.rs:1293-1297`). Each build walks the needed tiles of 18 levels (several thousand), with
  up to 4 hash lookups each in `covered_by_finer`, then sorts. All of that happens on the render
  thread under the far ring's state lock.
- **Fix:** have `take_gpu_jobs` return `pending: bool`: true when the missing list held more than it
  took, computed from the list it already has. Use that instead of calling `gpu_work_pending`
  first. Move the tile insertions' generation bump to one increment after the loop.
- **Check:** the frame log's `HookFarGenUs` during a fill should drop by the scan time (expect
  0.2-1 ms on large reaches).

## 10. Tree ground tiles recompute what the ring's fine levels already computed (wasted GPU)

- Exact tree areas (`tree_lod.rs:355`, step 1, within 320 blocks) ask for 64 x 64 tiles at 1-block
  spacing. That is the same noise, climate and rules as ring level 0, plus levels 1-2 over that
  ground. It is computed twice, and the tree copy runs 4 lattice corners per sample (item 2).
- Each area's window reaches one chunk past it, so areas at the edge of the reach and around
  vanilla's square fetch a full 64-block tile for a 16-block apron.
- **Fix (cheap):** align exact tree tiles to the lattice cell. Ask with origins that are multiples of
  `cx` and step `cx`, then interpolate on the CPU, as the rough path already does with
  `ROUGH_STEP`. Alternatively, drop `EXACT` to 256, which REVIEW also suggests.
- **Fix (bigger):** have the ring kernel also write the biome index into a side buffer for levels
  0-1 and read it back per tree area instead of separate tiles.
- **Check:** `/ds status` `lod_gpu=` count after a /tp, and the trees' time to fill, against GPU time
  per frame.

## 11. The frame-time pacer's floor is the fastest frame of the last 240 (throughput, minor)

- `far_gen_gpu.rs:602`: `quiet` is the minimum of the last 240 frame times. One unusually fast frame
  (a menu, a frame skipped by a frame cap, a loading screen) makes every later frame look slow for
  4-8 s, and the tile count sits at `FLOOR`. `GpuPace` has the same pattern with `recent` (line 658).
- **Fix:** use a low percentile (the 10th) instead of the minimum, as `GpuPace` already does for
  `frames` with the median.
- **Check:** open and close the pause menu during a fill. Today `RingBudget` and tiles drop and stay
  low for seconds.

## 12. Smaller items

- `vanilla_drawn_bits` walks every rendered chunk column twice a frame (`far_ring_gpu.rs:667`,
  `render_bridge.rs:1779`). Compute it once per frame and share it.
- `FarFrame`, 976 bytes with the 832-byte chunk bitmap, is bound inline on every ring draw: about
  16 per level, x2 with water, plus trees, so about 300 KB of uniform data per frame. Check
  whether `inline_uniform` deduplicates identical bytes. If it doesn't, move `vdrawn` into a small
  storage buffer written once per frame.
- `far_ring_gpu.rs:766-768` and `796-799`: a stale-mesh error `return`s from `prepare`, dropping the
  remaining levels, the water and the trees for that frame. That causes a one-frame blank after a
  resource reload. Use `continue` and recreate the mesh on the next frame.
- `far_ring_gpu.rs:775-779`: when `water_hole != hole`, the water pass re-runs `visible_ranges` with
  centre cells included. That is the whole window's tops (4 vertices a cell) for that level. It only
  matters while the finer level is about to switch off.
- `far_gen_gpu.rs:940-941`: rebuilding the buffers for a new program skips that frame's dispatches.
  This is harmless, but the first tile after a dimension change waits a frame longer.

## Found while tracing: the ring leaves a slit at vanilla's border (this is the white seam)

`far_ring_geom.glsl:191-207` draws cell `(u, v)` centred on its sample, `[i*s - s/2, i*s + s/2]`,
and hides it by the chunk under that centre. At level 0, sample `i` is block `[i, i+1)`
(`ds_far_gen.csh:793-794`), so the cells sit half a block towards −x and −z. On the −x and −z sides
of every drawn chunk run, the last kept cell ends s/2 short of vanilla's first block. With the ring
1 block lower and vanilla's border faces culled, the sky shows through that slit. PLAN-dither-transition.md,
step 1, has the fix.

---

## Compared with REVIEW.md afterwards

- **Already there:**
  - Tree boxes drawn without culling (REVIEW "Open (sixth pass)", seventh-pass next step 2). Item 4
    adds back-face collapse and the whole-buffer re-uploads, which REVIEW doesn't mention.
  - `GpuPace` misreading other GPU time as ring cost (seventh pass, next step 1). Item 11 is a
    separate pacer problem.
  - Wall slivers in the pack prelude (item 15). The first item-5 fix overlaps REVIEW item 6's
    block culling, which handles the frustum but not vanilla's square.
- **Not in REVIEW:** items 1, 2, 3, 6, 7, 8, 9, 10, the vanilla-square part of 5, and the seam
  cause. REVIEW's slow fine-level fill is consistent with items 1 and 2: unbudgeted strips and
  urgent tiles both eat the frame time the pacer then reacts to.
- **REVIEW items rechecked and still correct in the code:** 1 (dropped cells collapse, tops only),
  5 (a lost ring buffer is re-uploaded), 6 (per-block culling), 16 (failed dispatch: jobs
  forgotten, `far_gen_gpu.rs:1101-1103`).
