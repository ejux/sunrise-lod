# Distant Sunrises optimization log (branch `ds-perf`)

Decisions made without asking, and anything skipped. Newest last. Measurements are in
[ds-bench.md](ds-bench.md).

## Setup (2026-12-08/09)

- **Checkout.** Used the existing `C:\Users\Daniel\source\sunrise-lod` (PR #7186 head `f991388` is
  current: `gh pr view` reports the same head). Work is on the new local branch `ds-perf` at
  `f991388`; the earlier `lod-mod` branch (spike commits) is untouched. Never pushed.
- **Old far terrain.** Built from `a6b0aee30304` (the PR's "Old LOD" baseline) in a separate worktree,
  `C:\Users\Daniel\source\sunrise-oldlod`, with its own target folder (AGENTS.md: never share one
  between worktrees).
- **Build.** `cargo build --profile fast -p sunrise-official` (18 min cold, incremental after), then
  `cargo run -p xtask -- stage-builtins client target/fast` for the exported built-in packages. Every
  measured binary is copied to `run/ds-bench/bin-<label>/` so later builds can't overwrite it.
- **Machine.** Ryzen 9 5900HS, 16 GB, integrated Radeon (Vulkan, AMD driver 26.5.2). The window is
  1280x720 at 200 % display scale, so the game renders at 2560x1440. The PR's numbers are from an
  Intel LNL iGPU at an unstated resolution: compare rows here with each other, not with the PR's table.
- **Fluxy.** The pack picked in the Sunrise game folder is `fluxxy_shader-1.0.0-OPTIMIZED.zip`
  (the user's edited copy of `fluxxy_shader-1.0.0.zip`); the bench copies it into each run's own
  game folder and never edits it. It has `world0/dh_terrain`, `dh_water` and `dh_shadow`.

## Benchmark procedure decisions

- The PR's world (`bench-world-512-snap`) isn't available. Each run makes a fresh world, seed 1234,
  creative, RD 12, far terrain 128 chunks (DS default; old LOD `lodDistance:128`, not capped on this GPU).
- Route as in the PR: spawn fill, +2,000 blocks along +Z, back, 30 s hold. Speed 16 blocks/s (the
  game's own `--benchmark travel` speed; the PR doesn't state one), height y=160, pitch 0.
- Fill metric: far-terrain geometry resident on the GPU, polled every second (DS `arena_bytes` from
  `/ds status`, old LOD `status.lod.resident_quads`). `first`/`t50`/`t90` are against each run's own
  final value; settle = no growth for 30 s (cap 600 s). Queue idleness is not required: the old LOD
  keeps ~150 `pending_observations` forever.
- First batch stopped and discarded: `tp` doesn't enable creative flight, so the player fell into the
  sea during the fill (noticed by Daniel). The driver now holds the camera with a 1 s `fly` and
  records its position after the fill.

## Re-check of SDK-notes findings 7 and 8 in-tree

- F8: `DetachedChunkGenerator::sample_column_grid` exists in this tree (commit `2e3a8aa`); still only
  where a generator runs (singleplayer, LAN host).
- F7: in-tree, engine crates (terrain renderer, `depth_far`) are ordinary code. At RD 12 the far plane
  is 3,072 blocks, above DS's 2,048, so the bench needs no far-plane patch.

## PR regressions: what the later commits did (code read; numbers in ds-bench.md)

- `PIPELINE.lock()` contention: `dfa4f71` moved ingest, mip propagation, eviction and mesh dispatch to a
  single `ds-ingest` actor; no `PIPELINE` lock remains in the mod.
- Per-column biome `String`: `2e3a8aa`/`d866f7e` replaced `sample_surface_columns` with
  `sample_column_grid` (u32 palette indices, memoized biomes); ingest uses `u16` biome ids.
- `VOXY_MAX_SECTIONS` pre-allocation: `f991388` starts the arena at 16k sections / 16 MiB and grows it
  in place up to the old maximum.

## Questions answered alone

- Hook marker location: Daniel's instructions say `docs/DS_DONE.md`; the docs for this work live in
  the Sunrise checkout, while `$CLAUDE_PROJECT_DIR` is `dev/distant-sunrises`. The Stop hook accepts
  the marker in either `docs/`. The hook was registered in a `.claude/` folder that didn't exist when
  the session started, so it may only take effect after `/hooks` or a restart.
- Fill trace in the `.hzperf` capture: DS may depend only on `mod-api` (Sunrise-layer built-in), so it
  can't write engine trace spans. The planner trace goes to the log, `/ds fill-trace` and the bench
  record instead.

## Work queue (in lod-design.md order, adjusted to what DS already has)

DS is Voxy-style: GPU octree traversal with frustum and screen-size cut, compute command generation,
32³ greedy meshing from palette-packed sections, prefix-sum translucent sort. So the eight items
map to:

1. Count-driven indirect draws: **missing.** `voxy_cmdgen.csh` writes 7 commands per section id up to
   the id high-water every frame ("until count-driven draws are available (#5931)"); the draws walk
   all of them. Change written: compact visible buckets + `with_count_buffer` (render queue header
   words 1–2, `TransSortMeta.visible_count`), fallback kept where the adapter lacks count draws.
2. Clipmap planner: the desired list is rebuilt and sorted every 64 blocks and all fill cursors
   restart at 0. Measuring first (fill trace, commit `14585b0`): if the re-scan per reset is large,
   keep fill progress across moves, not just drop the sort (Daniel's note).
3. Two-phase Hi-Z: missing (traversal has frustum + screen-size only).
4. Near-to-far opaque order: missing; the render queue comes out coarse (far) first.
5. Uniform-section fast path: storage is 0 B per uniform section, but the mesher expands every
   section to 32,768 voxels and hashes a meta per voxel per face slice.
6. Incremental mips with early exit: to check in the ingest actor.
7. Bitmask greedy meshing with a dense block table: the mesher is scalar; first stage (palette meta
   table, all-air exit, slice skips over empty / fully occluded layers) written with a
   quad-for-quad equivalence test against the old mesher kept under `cfg(test)`.
8. Shadow traversal: the pack shadow pass reuses the camera-culled opaque commands, so terrain
   outside the camera frustum casts no shadow. Needed for Fluxy correctness as much as speed.

## Shadows under Fluxy (item 8)

- Fluxy's `shaders/lib/settings.glsl`: `shadowDistance = 112.0` (options up to 2048), one 2048² map,
  `shadow.culling = reversed`. No per-pack settings file in the game folder, so the defaults apply.
- DS terrain starts at the vanilla render distance (192 blocks at RD 12), so at Fluxy's default no LOD
  terrain lies in the shadow map, yet DS sends every camera-visible LOD quad through `dh_shadow`
  (it reuses the camera's opaque commands) only for all of them to be clipped. At larger shadow
  distances the reuse is wrong as well: LOD terrain behind the camera casts no shadow.
- Decision: a separate shadow traversal (the camera's LOD cut, culled by the pack's own shadow
  frustum, `ShaderPackShadowView` model-view x projection, side planes only) feeding its own compact
  commands. Cascades are not applicable under a pack: the pack owns its single shadow map. Without a
  pack DS draws no shadows at all, so there is nothing to cascade there either. Logged, not built.

## Baseline results and the flight P99 (2026-12-09)

- `base` (PR head) beats the old far terrain on frame P50 (-24 %), GPU P50 (-33 %), peak RSS (-1.05 GB)
  and t90 (161 s vs 290 s), but its out-flight P99 is 42.7 ms vs 16.1 ms: 215 frames over 30 ms vs 9.
  In those frames the GPU is idle (13.9 ms max) and CPU work is ~8 ms; the `prepare` phase averages
  24.6 ms. Server tick averages 40 ms vs 18 ms for the old LOD. So the frame waits on a lock.
- `trace` answers the fill-trace question: per planner reset the re-scan is small (4 rebuilds over the
  whole route, at most 4.5 ms of re-scan each). The cost is *between* resets: the open epoch evaluated
  2,394,182 already-covered leaves for 11.2 s of scan time while the cursor advanced only 132 times.
  An early leaf that stays in flight pins `sample_cursor`, and every pick re-walks every covered leaf
  behind it, inside `lock_current_world_generator(&rt.inner)`, the same lock `begin_render_frame`
  takes each frame. This is the PR's PIPELINE.lock() contention in a new place.
- Decision (the user's "keep fill progress across moves" request, widened): a covered-leaf memo per
  desired list, `CoveredMemo`, keyed on a process-wide coverage-loss count copied into each published
  `CoverageSnapshot`. Every site that can take coverage away (lost proof, replaced or evicted section,
  dropped terminal target, mip parent proof lost, build-height change) bumps the count, which drops the
  memo. On a planner rebuild the memo is carried to the new list by position, so only newly exposed
  leaves are evaluated. Tests: `covered_leaves_are_evaluated_once_until_coverage_is_lost`,
  `covered_leaves_survive_a_planner_rebuild`.
- Build note: the count-draw commit and the memo are measured as separate rows (`count`, `memo`).
- 01:25: a `cargo test` build (about 1 min of CPU) ran while the `count` bench was filling. If the
  `count` fill numbers are out of line with `base`, rerun `count`. Rule from here: no compiling while a
  bench runs.

## Covered-leaf memo: measured, reverted (2026-12-09)

- It removed 99.97 % of covered-leaf re-evaluations (2.39 M -> 699, 11.2 s -> 0.9 s of scan), but frame
  P99, the slow-frame count (214 vs 207 frames over 30 ms) and the 40 ms server tick did not change. So the
  scan under `rt.inner` was not what stalls frames. Reverted as new commits, per the rule; the commits stay
  in history if the scan ever matters (e.g. a slower CPU).
- Question I would have asked: keep a change that fixes a measured internal cost but not a table
  number? Choice: no. The user's rule is about "the numbers", and docs/ds-bench.md is where those live.
- The flight P99 cause is still open: the slow frames stall in `prepare`/`render` with low CPU and GPU
  time, and the server tick averages 40 ms against 18 ms on the old far terrain. Next step: profile it
  instead of guessing.
