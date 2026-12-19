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

8. Exact near LOD, plan build order 1: the comparison harness.
   `crates/sunrise-world/src/worldgen/generator.rs`:
   - `GeneratorWorker::exact_column(x, z, stage, &mut ExactColumnCache)`: the real column after
     `ProtoStage::Surface` or `Carvers`, read from `generate_proto_stage` of its chunk (cached
     across calls in one chunk), walking down from the build limit. Top = highest non-air,
     non-fluid block + 1; water = highest fluid above it (reset across air gaps as `ColumnScan`
     does); biome = the far sample's zoomed lookup (`zoom.quart_at_block`) at the top block, from
     the neighbour chunk's `Biomes` stage when the quart lands outside.
   - Test `surface_sample_against_exact_columns` (`#[ignore = "daily"]`, needs
     `SUNRISE_TEST_RESOURCES`): 4 seeds x 12 chunks, scores `surface_sample` against Surface (its
     own error) and Carvers separately; block, water and biome count only where heights match.
   - Numbers (12,288 columns): carvers change the height of 472. vs Surface: height 147 (all -4
     or less: badlands pillars and icebergs, which `surface_sample` skips), block 0, water 0,
     biome 19. vs Carvers: height 619 (-4:147, 0:11669, +1:87, +2:60, +3:48, +4:277; the +
     side is the 472 carved columns), block 0, water 0, biome 19. The first baseline's water 311
     and biome 161 came from counting mismatched heights and the unzoomed stored-quart biome.
     Asserts pinned at these values.

9. Moved onto Sunrise dev build `dev-2026-12-02-814d486` (the newest `dev-*` tag and GitHub
   release on Dec 19; `origin/main` is further on). ds-blind's root snapshot (b37fb973) was cut
   from upstream `1427a62e9c` (Nov 28, rollup #269), so the merge (a91546a9) uses that commit as
   its base; `origin` is fetch-only in this checkout (push URL disabled).
   Upstream between the two, as it touches DS:
   - density, noise, export: no change. DS mod: no change.
   - worldgen (19 files): fluid tags resolved against the fluid registry (mod fluids too),
     `/place feature` loot seeds, mod holder-set kinds, a feature can read the world seed and
     dimension. Nothing on the noise/surface/carver path the far sampler or `exact_column` uses.
   - rendering (73 files in sunrise-client-render): memory and perf work (one `QuadShape` per
     baked face, clouds drop CPU vertices, idle mesher workers return buffers, hand depth-reset
     scissor), shader-pack terrain probe fixtures. No change to the mod frame graph or compute
     dispatch DS uses.
   - shaders: pack GLSL goes through the shader guard before naga; GLSL `&&`/`||`
     short-circuit with side effects; compute shaders using `subgroupBarrier()` are refused on
     adapters without `SUBGROUP_BARRIER` (DS's compute shaders use no subgroup barrier).
   - mod API / vocab: `LevelHost::dimension`, `PlayerRef::language`, holder-set kinds, block
     energy queries; removed `HookParts` string lookups and `java_math::mth_sin/mth_cos`. DS used
     none of the removed items (it built unchanged).
   Conflicts were overlaps with upstream PRs ds-blind already carried in an earlier form
   (subgroup barriers, backend checks): the merge commit lists each resolution.
   Check (Dec 19, no pack, (-40000, 40000) y 140, `run/shots/2026-12-19/`): the machine had an
   outside GPU load (51-68% busy before launch), so numbers are only an A/B against the
   pre-merge build (`bin-s1-timer`) run back to back, not comparable to item 7. Merged vs
   pre-merge, 10-20 s after the tp: worst 60.9 vs 66.1 ms, 1% low 19.5 vs 17.9, 0.1% low 16.4
   vs 15.1; 20-40 s: 1% low 22.5 vs 10.8, 0.1% low 14.5 vs 8.4; ring full at ~30 s vs not full
   at 60 s. One 650 ms frame 0.8 s after the tp on the merged build (pre-merge: 230 ms there).
   DS memory gauges equal (octree 46.2 MiB, kept 3.2, legacy 6.8). Terrain, water and the far
   ring draw correctly in the shots.
   The bench build does not build tests: the DS test mock `RecordingPass` lacked the dev
   build's new `WorldDrawContext::draw_text_mesh` (fixed; 312 DS tests pass).

10. `ds_far_gen.csh` against `export_eval.rs` (KERNEL-DEEPDIVE Pass 4 shader table):
    - Perlin X/Y blends and INTERP's X blend use the CPU's `a + t * (b - a)` (`lerp`), not
      `mix()` (1).
    - `pow`/`log` follow Rust's `powf`/`ln` for every input (`cpu_pow`, `cpu_ln`: negative base
      with an integer exponent, 0 with a non-positive exponent, x <= 0), for unary kinds 5-7 and
      POWER; `sqrt` of a negative is NaN (3).
    - Repeating gradients use Rust's `div_euclid`/`rem_euclid` for either sign of the period
      (the old fix-up was floor division, wrong when `to < from`); `rem_euclid` likewise (4).
    - An unknown op is NaN, as on the CPU; the export refuses a FINDTOP nested inside another's
      search (`FindTopSurfaceSampler::export`), which `run_dep` cannot run (5).
    - The climate height floors `level` as the rules do (was `int()`, toward zero) (9).
    - Export-time checks: a spline deeper than `MAX_SPLINE_DEPTH` (8, `spline_eval`'s stack)
      fails the export (6); `ensure_program` refuses a climate tree whose fan-out passes 6 or
      whose search stack passes 40 (`climate_tree_needs`; the test tree of 700 points needs 6
      and 18) (7).
    - Not done, (2) `precise`: the vendored naga 30.0.1 GLSL frontend has no `precise` keyword
      (the shader would be refused) and its SPIR-V writer never emits `NoContraction`, so the
      driver may still fuse multiply-adds. Needs naga support or a measured epsilon.
    - (8) biome zoom distances in f32 on the GPU: not changed (covered by the biome margin).
    - lod_ host items confirmed: the reset dispatches max(2 x section high-water, 4096) threads
      rounded up to 64 (`render_bridge.rs` near line 1554); each mod dispatch records its own
      wgpu compute pass (`gfx/mod_compute.rs`), so wgpu orders `lod_scan`'s `Ctrl` writes before
      their indirect use.
    - `DS_FAR_GEN_VERIFY` compares nothing today: only `far_ring::sample_tile` calls
      `compare`, and ring and tree tiles take the GPU readback path (`gpu_tiles=348`,
      `far_sampled=0`, `parity=` empty). Next 2 has to extend it before epsilon can be measured.
    Check (Dec 19, no pack, (-40000, 40000) y 140, idle machine, `shader-parity-nopoll`): GPU
    path on, all 12 levels full, ring missing 0 by 10-20 s; 10-60 s worst 25.0 ms, 1% low
    59-80 fps, 0.1% low 43-51 fps, median 7.1 ms. First 10 s worst 136.7 ms. A refill burst at
    20-40 s (missing up to 2,277) shows in the merged build too. A first build declared NaN/inf
    as `const` bitcasts, which naga cannot fold: the GPU path fell back (`far_gen=Auto(failed)`);
    they are functions now.

11. Step 2 sizing. Test `final_density_export_size` (`#[ignore = "daily"]`, dev profile, 4.6 s):
    today's exporter makes `final_density` 708 nodes in one set (16 outside `interpolated`,
    5 `INTERP`: the main body and noodle's four, 173 nodes per lattice-corner context), against
    the kernel's `v[256]`. Exported once at a lattice point the 5 inputs are about 173 nodes and
    fit. Step 2 planned on that split: PLAN-exact-near-lod.md 8.1.

12. Moved onto Sunrise `origin/main` (206002f7549, 818 commits past dev-2026-12-02; includes
    #8317, the core-triad refactor). Merge, not rebase; 32 conflicted files.
    - Upstream: the world and level state moved behind the turn (`lp: &ClientTurn` /
      `ServerTurn`, `game.at_ref(lp)`); `gfx/mod_pipelines.rs`, `src/mod_pipelines.rs` and
      `post.rs` were split into modules; density gained `fused_node` and
      `vertical_slice_inputs`; detached surfaces are batched (`detached_surfaces`,
      `Pipeline::surface_samples`); `Globals.ScreenSize` follows the world target (#7199, the
      same change ds-blind carried); exact entity handles (`EntityRef` incarnations,
      `PlayerRef` names a login, `PlayerBodyRef`).
    - DS migration (docs/modding/src/reference/migrating-entity-handles.md): one change, the
      player positions read `p.body(host)?.entity().position(host)` (was
      `EntityRef::from(p)`); a player without a body is skipped. Self-check: no
      `InTransaction`, no `PlayerRef::entity`, no stored `PlayerBodyRef` (DS keeps `PlayerRef`
      in `PLAYER_XZ`, refreshed every tick), no `.id()` as `u32`, no `iter_utf16`,
      `LevelWriteError`, riding or game-rule reads. Not run: `cargo sunrise-mod check`/`pin`
      (DS builds in-tree) and the respawn/death/dimension-change play-through.
    - Every other DS error on main was ds-blind engine API main lacks (column grids,
      `SurfaceProgram`, detached `generate_area`/`stand_in_trees`, stencil, pack preludes,
      `StorageBufferRef::copy_from`, `SectionSnapshot` bulk reads, `gpu_time_ns`), so the
      engine work was carried, not trimmed; only tests were trimmed.
    - How: `src/mod_pipelines.rs` and `native_custom_geometry.rs` took main and re-applied
      ds-blind's hunks by context. `gfx/mod_pipelines.rs` keeps ds-blind's single file and
      drops main's split (`bindings`, `build`, `oit`, `pack`, `prepare`, `targets`, `types`,
      `tests/part1-7`): main's only behavioural change there (48fbb1138a1) fixes bugs the
      split introduced, which the single file never had. Expect conflicts there on later
      upstream merges. `generator.rs` keeps both sides (`Biomes::Memo` and `Single`, both
      trait methods, `surface_level_grid`/`lod_grid` beside `surface_samples`).
      `native_detached_generation.rs` is ds-blind's API with main's production hunks
      patched in. ds-blind had already replaced `sample_surface_columns`/`TerrainColumn`
      with the grid calls, so main's tests use those.
      `visit_rendered_chunk_columns` now takes the turn (gameplay-routes.toml).
    - Tests dropped or not ported: main's `Pipelines::invalidate`, `PackGlslInput` and
      `program_mode` tests (APIs ds-blind replaced); ds-blind's own inline tests in
      `src/mod_pipelines.rs` and its extra asserts in `native_chunk_snapshot_server_tests`,
      `native_custom_geometry` (world-depth probes), `pack_generation_rebuild_tests` and
      `native_detached_generation` (InvalidPos grid cases). Restored main's test-only
      `Renderer::test_mark`.
    - Checks: workspace and the touched crates' tests compile; sunrise-core density 67 pass;
      DS lib 312 pass, 2 ignored; `surface_sample_against_exact_columns` unchanged (carved 472;
      Surface height 147; Carvers 619; state/water 0; biome 19); `final_density_export_size`
      unchanged ([708, 16, 173, 5]).
    - In game (`main-merge`, no pack, (-40000, 40000) y 140, idle machine, vs
      `shader-parity-nopoll`): GPU path on, far terrain to the horizon at 8 s. Ring fill 9.2 s
      (was 10.7); the refill burst near 32 s, 2,275 tiles, drained in 6.7 s (was 6.5).
      10-20 s worst 11.5 ms, 1% low 98.8, 0.1% low 91.1 fps (was 19.6 / 69.0 / 51.0); 40-60 s
      worst 16.0 / 104.0 / 79.1 (was 23.0 / 79.6 / 49.1). 20-40 s worst 43.2 ms, 0.1% low
      26.5 fps (was 25.0 / 44.2): the burst began with `g_ring_budget` at 15,151, the value
      the pacer froze at when the ring went idle (was 1,796), so its first frames took 35-43 ms
      of GPU. That is the GpuPace feedback item (Next 4), not the merge. Memory: kept 4.6 MiB
      (was 5.5), legacy 6.8 MiB, octree 46.1 MiB (same).
    - Shader pack (`main-merge-pack`, Fluxxy 1.0.0, same place): the pack loads (properties
      notes only), DS terrain draws under its sky, clouds and fog. Ring fill 10.8 s, refill
      burst near 31 s drained in 10.8 s; 0-10 s worst 286 ms (one frame at the /tp), 10-20 s
      worst 29.2 ms, 1% low 54.5, 0.1% low 36.8 fps; 20-60 s worst 30.0 ms, 0.1% low 36.8 fps.
      Item 7's pack run (Dec 18, 20 s): ring 16.4 s, worst 868 ms, 10-20 s 1% low 41.8 fps.
      The item 7 GPU timer begin (`draw_frame.rs`) survived the merge.

13. `DS_FAR_GEN_VERIFY` compares every GPU tile now. The check moved from
    `far_ring::sample_tile` into `far_gen_gpu::sample_tiles`, which all readback callers use
    (tree tiles, gen_worker grids, ring CPU path). The GPU-resident ring has no readback, so
    verify mode queues 8 ring tiles per level (`far_ring::verify_ring_tile`), sampled again
    once the ring is written, asked as urgent (non-urgent requests starve behind the ring's
    budget and time out into the CPU). Report per log2(step): samples / height misses over
    1 block / biome misses / max |dh| / mean |dh|; `verify_ring=<queued>/<taken>`.
    Run `verify-parity` (no pack, (-40000, 40000) y 140, 60 s): ring levels, steps 2-1024:
    32768 samples each, max |dh| 0.001-0.004 blocks, one 8-block outlier at step 16, biome
    misses 6-18 per level (0.02-0.05 %). Tree tiles: step 1, 966,656 samples, 3 over a block
    (max 18.2), 514 biome misses; step 4, 335,872, 22 over (max 15.8), 180 biome misses;
    mean |dh| <= 0.0005. So the kernel matches the CPU to f32 rounding, except rare columns
    where FINDTOP stops at another crossing (a sub-ulp density difference near a thin
    overhang or cave roof) and biome-boundary samples.
    Not measured yet: `final_density` error at lattice corners. Today's kernel outputs heights
    only, never densities. Step 2's lattice pass is the first to output them, and its VERIFY
    leg will measure that error and set epsilon (PLAN 8.1).

14. Step 2, CPU half (PLAN 8.1 items 1 and 4). `Exporter::begin_slots` / `take_slots`: in slot
    mode an `interpolated` node exports as `op::SLOT k` (13), the current block's interpolated
    value of slot k, and its input is kept; the caller exports the inputs as a second set
    evaluated on the lattice. `Tables::run_slots` and `Tables::two_set_value` (export_eval.rs)
    are the CPU twin: the lattice set at a slot's 8 cell corners (cached by corner, the lattice
    pass), blended X, Y, Z as `InterpolatedSampler::sample_value`, then the block set.
    Test `final_density_two_set_matches_sample_value` (`#[ignore = "daily"]`, release, 1.5 s):
    block set 16 nodes, lattice set 173, 5 slots all cell [4, 8, 4]; 1,232 positions off the
    lattice at 4 places from y -64 to 316: worst |diff| 2.0e-6, mean 5e-8, 0 sign flips (not
    bit-equal: `sample_value` blends its corner volume, the twin evaluates each corner alone).
    Column walk (first `d > 0` from the top, per block) against `exact_column(.., Noise ..)`
    over 3 chunks (768 columns): equal 768, no aquifer-barrier cases among them.
    The kernel (lattice and column passes, item 5 of 8.1) is next; the real chunk walk is
    `fill_cell` (Z, then X, then Y by repeated addition), which the shader should follow.

15. Step 2, GPU half, first cut (`DS_EXACT_TOPS=1`, off by default). `Exporter::exact_sets`
    exports a density as `ExactSets` (lattice set, slot roots, shared cell, block set, root);
    `SurfaceProgram::exact` carries `final_density`'s (mod-vocab exports `ExactSets` and the
    CPU evaluator as `SurfaceTables`; changes/surface-program-exact.toml). The CPU walk
    `Tables::exact_top` follows `fill_cell` (corners x + 2y + 4z, blend Z, X, then Y by
    repeated addition) from 32 blocks over the far surface, starting again from the top when
    ground fills the first cell. Daily test `exact_top_matches_the_noise_stage` (the GPU
    program's own tables, 12 chunks of seed 1234, 3,072 columns): equal 3,069, chunk higher
    3 (aquifer barriers: stone at `d <= 0`, step 5), restarted 0, nothing else.
    Kernel: `exact_top` / `exact_walk` in ds_far_gen.csh, line for line with it, for steps up
    to 8 blocks (point samples: tree tiles, ring levels 0-2); GenParams grows to 256 bytes
    (`exact_a`-`exact_d`); `op::SLOT` reads `slot_v`. The game's GLSL frontend refuses
    `precise`, so the driver may fuse the blends.
    Verify (`exact-verify`, (-40000, 40000), 90 s, any difference counts at steps <= 8):
    step 1 970,752 samples, 16 off by one block; step 2 24,576, 0; step 4 319,488, 8 off by
    one; step 8 12,288, 0. Biome misses rise to ~1% there because the CPU side still takes
    the biome at the far surface's height.
    Corner error (`DS_EXACT_TOPS=2`, debug: tiles carry slot 0's lattice value under each top,
    `verify_eps`): 638,976 corners, max |diff| 1.07e-4, mean 1.0e-6, 9,698 over 1e-5, values up
    to 1.0. So epsilon about 2e-4 for step 3 (the noise tests' tolerance too).
    Cost: GPU time a frame 17.8 ms median, 128 ms max, against 2.4 / 35 ms off; ring not full
    in 60 s against 12.9 s. Frame times in these runs were capped near 4 fps for both (another
    `sunrise-client` held the GPU, then the window was throttled), so only the GPU gauge and
    fill compare. Each point sample evaluates ~20 lattice corners alone; the shared lattice
    pass of PLAN 8.1 item 2 is what makes it affordable.

## Next

1. Exact near LOD, plan build order 2: exact tops work on the GPU (item 15) but cost ~7x the
   GPU time. Next: a shared lattice pass (one workgroup's samples share the corner rows of
   their 4-block lattice columns, in shared memory: 16x fewer at step 1), a tighter start
   than +32 (the restart keeps it right), the noodle toggle skip; then turn it on by default
   for steps <= 8 and take the biome at the exact top on the CPU side too. Then step 3
   (certification margins with epsilon 2e-4 from item 15, flag buffer, CPU fallback), and
   the rest of the plan in order.
2. Then steps 5-8 of the task (rule G trees, overscan, dither melt + pack patch, extras).
3. Deferred from step 3: O14 bitsets, O19 index buffers, O6. Open: the sky hole at (-330000,70000).
   Optional later: GpuPace delayed-feedback saw-tooth (OPTIMIZATIONS.md 7 / the 30-50 ms frames
   left in the first 10 s after a /tp; the blind timer is fixed, item 7 above).
