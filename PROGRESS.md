# Distant Sunrises: implementation progress

Plan sources: OPTIMIZATIONS.md (O1..O21), GPU-AUDIT.md (A1..A12), PLAN-exact-near-lod.md,
PLAN-key-placement.md section 10, PLAN-overscan.md, PLAN-dither-transition.md, REVIEW.md.

Checks: `tools/ds_far_fill.py --quick --frame-log --no-poll` (the scratch wrapper passes
`--tp-x -40000 --tp-z 40000 --y 140`, shots 1/3/8 s), output in `run/shots/<date>/<run>/`.
Resources: `C:/Users/Daniel/source/ds-review/.local/sunrise-client/26.3`. Pack: fluxxy_shader-1.0.0.zip.
Build: `sh tools/ds_build_bench.sh <label>`. Numbers: frames from the /tp on (worst, 1% low fps,
median), ring full = last frame with `g_ring_missing > 0`.

## Baseline (bcc16d7b)

| run | ring full | worst | 1% low | median |
|---|---|---|---|---|
| pack, (20000, 0) y 300 | 10.4 s | 389 ms | 5.3 fps | 14.6 ms |
| no pack, (-40000, 40000) y 140 | 12.0 s | 77 ms | 26.9 fps | 8.9 ms |

## Done

1. White ring (step 1). `far_ring_geom.glsl`: cells of 1-8 blocks cover their sample's blocks
   (`far_align`, they sat half a cell towards -x/-z); hidden only when the whole footprint is in
   drawn chunks; GPU ring at the real height (was 1 block low; octree path keeps the block);
   walls at vanilla's edge and at a finer level's hole edge stay while the far cell draws (they
   belonged to the hidden cell, so the +x/+z edges showed sky); past the 81x81 bitmap vanilla's
   disc decides. No pack: ring full 12.0 s, worst 149 ms, 1% low 21 fps (noise vs baseline).
   Pack: 12.0 s, worst 249 ms, 1% low 8.2.

2. Stutters (step 2), plus the readback items of step 3 that live in the same code.
   - Strips a window gains go out only when they fit the frame's budget; otherwise their tiles
     count as missing and go through the paced path (A1/O10).
   - Urgent (tree) tiles: a fixed count a frame, never scaled by frame time (A2): 2 while the
     ring pends (not charged to it), else what the budget buys at 4 cells a sample, 1-12.
   - Stale urgent requests from before a jump (epoch bumped by `tree_lod::set_camera`) and
     requests older than the 8 s answer timeout are dropped unrun (O4).
   - One readback a frame for the batch's contiguous slots; tiles decoded on the waiting thread
     (O13, A3); a lost readback answers its tiles `None` and only 30 in a row turn the GPU path
     off (A6); `fail_all` answers everything waiting; tickets released on a program change (A7).
   - `take_gpu_jobs` keeps `ring_pending()` (no second `missing_tiles` scan a frame) and bumps
     the generation once (A9/O14 partly).
   Pack: worst 249 -> 62 ms, 1% low 8.2 -> 17.2 fps. No pack: worst 149 -> 30 ms, 1% low 21 -> 38.
   /tp 2,500 blocks (strips): worst 68 -> 36 ms, 1% low 29 -> 43.
   Fill: still ~2,000 of ~3,450 tiles missing at 11 s (budget 1-3k cells a frame at ~3 us of GPU
   a cell); the missing count jumps back up at ~4 s: a vegetation update restarts every level (O5).

3. Step 3, first part.
   - Vegetation update: on the GPU path only levels over 4 blocks are written again, after the
     missing tiles, and keep drawing meanwhile (O5; it threw the whole ring away at ~4 s).
   - `GpuPace`: the reading's rise is the ring's cost only when GPU-bound (reading > 0.8 frame);
     otherwise it grows unless the frame is slow (REVIEW next step 1). Floors are the 2nd
     percentile, not the minimum (A11). For 10 s after a jump the ring may take frames to ~16 ms.
     Test `ring_pace_does_not_shrink_for_gpu_time_that_has_room`.
   Ring full after /tp: pack 18.5 s, no pack 19.5 s (was not full at 20 s). Pack worst 136 ms,
   1% low 9.7 (larger budget: 4-9k cells a frame). No pack the GPU reads 14-16 ms for ~2.8k
   cells: ~3.5 us a cell, the kernel is the limit (step 4).

4. Step 3, second part.
   - Tree boxes: faces turned away from the camera collapse in the vertex shader; areas drawn
     in grown order with per-area bounds, culled to the frustum on the CPU (one draw per run of
     visible areas); a fixed anchor (moved past 16k blocks) so a rebuild uploads only the bytes
     that changed (`Built::changed`, new areas append); runs held as `Arc` so the snapshot
     under the state lock is pointer copies (A4, O15, O16).
   - Vanilla's drawn bitmap: only columns in vanilla's view circle (`isInViewDistance`; the
     square's corners are meshed but not drawn), and (engine) a column counts only once none of
     its sections waits or meshes (`visit_rendered_chunk_columns`; `MeshStreamer::meshing_columns`,
     `DirtySections::has_column`).
   - Open: at (-330000, 70000) y 130, looking 46 degrees left of +z, a valley ~180 blocks out
     shows sky in every run (also at bcc16d7b). It is inside vanilla's circle and nothing is
     pending, but vanilla (also without DS) does not draw that side by 10 s: vanilla culls or
     delays columns it has meshed, which the bitmap cannot see. Next: find what the engine's
     `Resident::visible` / occlusion graph leaves out there, and expose that set instead.

5. Step 3, last part: on a dimension change the GPU rings are released before their next use
   (they drew the old dimension's terrain at the same coordinates, A8).
   Not done from step 3, on purpose for now: O14's bitset tiles (the far-gen hook is 0.4-0.8 ms
   a frame after the single `missing_tiles` scan), O19's index buffers (needs a cell-order
   storage buffer bound into the ring, water and pack-prelude pipelines; 25 MB of VRAM, no frame
   cost), O6 one dispatch per level.

6. Step 4, first part: cells of 2-8 blocks are point samples (no sub-sample phases). Levels of
   16+ blocks get a corner pass first: one dispatch writes the surface level at the cell corners
   into a scratch buffer (`Corners`, 2M floats, offsets 256-byte aligned), then the ring cell
   takes the majority of its 4 corners (ties keep the centre), so a cell no longer pays 4 FINDTOPs.
   Numbers (-40000,40000 y140, 20 s): ring full 11.3 s without the pack (was 17.1), 11.4 s with
   it (was 16.9); worst frame 103 / 150 ms, 1% low 25.4 / 14.3 fps. The worst frames sit in the
   first 10 s while the budget is 5-17k cells and GPU time 3-5 ms; frames after the fill are
   8 ms median, 54 ms worst.

7. Task step 1: post-/tp frame spikes under a shader pack. `crates/sunrise-client-render/src/gfx/draw_frame.rs`:
   a pack that draws its own sky takes the non-separate-sky path, whose `gpu_timer.begin` sat after
   the world and mod compute passes; `gpu_time_ns` read ~5 ms while the ring took 20-40 ms, so
   `GpuPace` raised the budget blind. The begin now runs before the frame-graph `BeforeWorld` slot
   (and any other world work), and the late begin is gone.
   Numbers (-40000,40000 y140, 20 s, same window as item 6). Pack: ring full 13.2 -> 16.4 s,
   worst frame 170.6 -> 50.3 ms, 1% low 13.3 -> 27.6 fps, 0.1% low 5.9 -> 19.9 fps, GPU reading
   during fill 5.7 ms -> 12-17 ms. No pack: ring full 12.3 -> 12.7 s, worst 84.6 -> 53.5 ms,
   1% low 25.4 -> 25.3 fps (unchanged path; run noise). `run/shots/2026-12-18/`: `base-s4-pack-before`,
   `s1-timer-pack`, `base-s4-before2`, `s1-timer-nopack`. A first no-pack run (`base-s4-before`)
   was polluted by a leftover process and is discarded.
   Still open in the 20 s trace: GpuPace's delayed readings still saw-tooth (pack worst 50 ms sits
   where the budget jumped to 7-13k cells for a few frames); see OPTIMIZATIONS.md 7.

## Half done (WIP commit, not built or run)

Step 4.1, the comparison harness. `crates/sunrise-world/src/worldgen/generator.rs`:
- `GeneratorWorker::exact_column(x, z, &mut Option<ProtoChunk>)`: the real column after carvers,
  read from `generate_proto` of its chunk (cached across calls in one chunk). Top = highest
  non-air, non-fluid block + 1; water = highest fluid above it; biome = `biome_id_at` at the top
  block (no zoom, unlike `surface_sample`, so expect some biome mismatches from that alone).
- Test `surface_sample_against_exact_columns` (`#[ignore = "daily"]`): 4 seeds x 12 chunks,
  prints mismatch counts (height, block at same height, water, biome, height-diff histogram).
- Neither has compiled yet: the first build was stopped when the session ended.

## Next

1. Build and run the harness:
   `SUNRISE_TEST_RESOURCES=C:/Users/Daniel/source/ds-review/.local/sunrise-client/26.3 cargo test --release -p sunrise-world --lib surface_sample_against_exact_columns -- --ignored --nocapture`
   (a release build of sunrise-world takes ~10 min). Fix compile errors (`chunk.terrain.min_y()`,
   `states.get(..).is_air()/has_fluid()` are the likely spots), record the numbers here, then
   amend the WIP commit into a real one.
2. Add the GPU side: compare the kernel's CPU mirror (`crates/sunrise-core/src/density/export_eval.rs`,
   `surface_level`) and `DS_FAR_GEN_VERIFY` (`far_gen_gpu.rs`) against `exact_column`; extend the
   verify report with the largest `final_density` error at lattice corners to set the ε of
   PLAN-exact-near-lod.md 5.3.
3. Then PLAN-exact-near-lod.md build order steps 2-10 (lattice pass with final_density, column
   pass, flag buffer + CPU fallback, surface rules, aquifer, carvers, freeze, tree ground), then
   steps 5-8 of the task (rule G trees, overscan, dither melt + pack patch, extras).
4. Deferred from step 3: O14 bitsets, O19 index buffers, O6. Open: the sky hole at (-330000,70000).
   Optional later: GpuPace delayed-feedback saw-tooth (OPTIMIZATIONS.md 7 / the 30-50 ms frames
   left in the first 10 s after a /tp; the blind timer is fixed, item 7 above).
