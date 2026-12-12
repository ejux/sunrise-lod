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

## Flight P99, second pass (2026-12-09)

- A `.hzperf` timeline of the out-flight (`tools/ds_bench.py --profile`) shows the slow frames'
  time in `pr_frame` and `r_draw_lists` as `waited` (wall minus thread CPU), 26-28 ms per slow frame,
  with under 1 ms CPU. The server level tick (`level_overworld`, 44 ms) had ~20 ms in no engine span.
- New `/ds status` server-phase timers put that time in DS: premap of loaded chunks 7.7, legacy
  column scan 5.0, generated results 10.3 and `.dhoct` adoption 6.8 ms per tick (adoption peak 1.45 s).
- `srvfix` (afcf1a2 timers, f083959 premap dedup without per-quart Strings and palette-only disk
  remap) cut DS's server-thread cost from ~28 to ~11 ms per tick. But the engine's server tick stayed at
  ~39 ms and out-flight slow frames went *up* (367 vs 207) while the fill reached 17 % more geometry.
  So the frame stalls aren't DS's server-thread time either. Windows already runs the render and
  server threads above normal priority, which makes plain CPU starvation by DS workers unlikely too.
- Can't get waiting stacks: the sampler exists only on Linux (perf-platform.md). Open item: name the
  wait in `pr_frame` / `r_draw_lists` (an engine-side span split, or a Linux run). Not something I can
  fix on DS's side without knowing what it waits on.
- Question I'd have asked: keep `srvfix` when the table is mixed (hold P99 -31 %, out P99 +39 %, both
  inside run-to-run noise)? Choice: repeat both `count` and `srvfix` once (`*-r2`) and judge on the
  mean. The server-thread saving is real either way.
- The legacy column scan (`ingest_chunk_snapshots`, 3-5 ms per tick) feeds the public column API
  (`get_column_data`) and remote clients, so it stays. Moving it off the server thread is an open item.

## Near-to-far, uniform fast path, Hi-Z scoping (2026-12-09)

- Near-to-far opaque order: the traversal emits coarse (far) cut nodes early and fine (near) ones
  late, and compact command generation appends in about invocation order. `voxy_cmdgen.csh` now reads
  the render queue back to front in compact mode, with no sort. To be measured as its own row.
- Uniform-section fast path: storage already keeps uniform sections without an index array, and the
  palette mesher returns at once for all-air ones and skips every interior slice of a uniform solid
  one (each is behind a full occluder layer). Added: the mesher's per-layer tables are filled in O(1)
  for a uniform section instead of a 32,768-voxel walk; the oracle test gains uniform stone, water and
  leaves, alone and beside terrain. Measured together with the mesher (same function).
- Two-phase Hi-Z: the API allows it (compute passes take `after_stage` / `before_stage`, and
  `MainDepth` is readable), but it means splitting DS's opaque draw across two stages
  (`AfterOpaqueBlocks` / `AfterOpaqueFeatures`) with the pack-bound `dh_terrain` pipeline in both. That
  risks exactly the Fluxy failures on the checklist (vanishing far terrain, LOD over vanilla).
  Single-phase Hi-Z against last frame's depth is ruled out because it vanishes while moving.
  Question I'd have asked: build it blind? Choice: first measure the ceiling, DS's own share of GPU
  time and its overdraw (`profile --gpu=detail`: per-pass time, fragments per pixel); build only if
  DS overdraw is a meaningful share of a frame whose total GPU P50 is now 2.9-3.6 ms.

## srvfix decision (2026-12-09)

- Repeated `count` and `srvfix` once each. `srvfix` is consistently worse on out-flight P99 and fill
  t90 and better only on hold P99, so f083959 is reverted (9382150); the phase timers (afcf1a2) stay.
- Lead for the P99: the stalls grow with far-terrain arrival rate (more geometry per second, more slow
  frames). Candidates on the client side, where the frame waits: per-frame uploads into the GPU arena
  (`try_upload_pending` takes every pending section in one call, with no byte budget) and arena growth
  copies. Next diagnostic: a per-frame upload byte budget, measured.

## Upload budget and node tree (2026-12-09)

- Every upload makes the next flush rebuild the whole GPU node tree and rewrite the nodes buffer, a
  suspect for the flight stalls. Measured with client timers: 2.5 ms per tick on average, 6.1 ms max.
  Not the cause. A 1 MiB per-tick upload budget changed nothing measurable, so it was dropped.
- The flight P99 stays open, now narrowed to the engine side: DS's client work is ~3 ms per tick,
  its server work ~28 ms per tick but on the server thread, and making that faster made the stalls
  worse (more terrain per second). What the render thread waits on in `pr_frame` / `r_draw_lists`
  needs an engine-side look (a span split, or the Linux sampler). Out-flight P99 is 34-36 ms now
  against 42.7 ms for the PR head and 16.1 ms for the old far terrain.

## The refused cmdgen pipeline (2026-12-09, ~04:15)

- Found while wiring the shadow traversal: the game log of every run since `count` says "compute
  pipeline distantsunrises:voxy_cmdgen refused: storage buffer RenderQueue is declared read-only in the
  layout but without `readonly` in the shader", and `/ds status` shows `compute_dispatches=0`. The
  count-draw commit made the shader write the queue header but left the layout read-only. The
  binding test compared sizes and std140-ness only, not `readonly`.
- Fixed in 6949da5 (layout writable; the test now compares read_only with the shader's `readonly`
  and is proven to fail on the old layout).
- Consequence: every row from `count` to `budget` measured a far terrain without its GPU culling
  and command generation. They're marked invalid in ds-bench.md. Re-measuring on fixed builds:
  `fix` (HEAD), `fixnocount` (count draws off), `fixnon2f` (no back-to-front read), `fixsrv`
  (+ the reverted premap/remap commit, re-judged), and `fix-fluxy` / `shadow-fluxy` (Fluxy, without
  and with the shadow traversal).
- The memo stays reverted without re-measuring: it changed only the server-side scan (12x less),
  which the GPU path doesn't touch, and it moved no table number.
- Lesson for the rest of the night: after every build, check the run's log for "refused" and its
  status for compute_dispatches > 0 before trusting its numbers. ds_bench.py should do that itself.

## Re-made decisions (2026-12-09, ~05:15)

- Count-driven draws: kept (helps flight P50/P99 and GPU on the fixed build).
- Near-to-far: reverted; it doubled holding GPU time.
- Palette mesher: kept. It's what lets DS mesh the whole far terrain in the run at all (6x the
  sections of `base`), and the in-game oracle shows identical output.
- Mip early exit: kept without a separate A/B; it only skips rebuilding unchanged parents and is
  covered by its tests. (Decision: not worth a 17-minute run for a server-side no-op path.)
- The memo stays reverted (server-side only, measured before; unaffected by the pipeline bug).
- srvfix (premap String dedup + map_palette) is re-judged as `srv2`, on top of the revert.
- Comparing against `base` is unfair to the new builds (base draws ~1/6 of the terrain). For the
  final table I'll also say so, and compare frame time at equal terrain where I can.

- 05:55: `rev` confirms the revert. `srv2` (premap dedup on the fixed build) is worse again, so the
  PR's per-quart biome String allocations stay. Decision logged: a regression fix that measurably
  hurts frame time doesn't go in; the root cause (more ingest per second -> slower flight frames) is
  the open P99 item.

## Shadows and the mesher (2026-12-09, ~06:20)

- Shadow traversal (item 8) measured under Fluxy: no gain. Decision (would have asked): park it on
  a local branch `ds-shadow-traversal` instead of deleting it. A branch is easy to delete later; the
  work is then not lost.
- Fluxy frames are ~73 ms (67 ms GPU) with DS on. Running `nods-fluxy` (Fluxy, DS off) to see how
  much of that is DS.
- Bitmask greedy merge (item 7): same quads, 30% faster per section in the microbench. Committed
  1302d60; full bench `bitmask` running. The dense per-palette block table was already in the
  palette mesher (0ed9ebc), and so was the uniform-section fast path (item 5).

- 07:00 Judgement call (would have asked): `bitmask` is neutral in the table but cuts the mesher's
  CPU per section by 30% with identical output. "Keep only what measurably helps": the measured win
  is in mesh CPU time, not frame time. Kept, and flagged in DS_DONE as a one-commit revert (1302d60)
  if frame-time-only is the bar.

## Hi-Z ceiling (2026-12-09, ~08:20)

- Measured before building: 0.8 frag/px for the whole world pass without a pack, so overdraw is
  already near 1 and two-phase Hi-Z could save well under 1 ms there. Under Fluxy its ceiling is part
  of the 4.8 ms `dh_terrain` pass; the pack's composites (~19 ms of DS's extra cost) don't depend on
  overdraw. Hi-Z is effort L / risk high in lod-design.md.
- Decision: not built; recorded as "attempted to the ceiling measurement, not worth it". Daniel is
  awake now and can overrule.

- 08:30 Daniel wrote that he is awake; the Stop hook still says asleep. Asked whether to remove the hook; not touching it until he answers. Continuing the plan: Fluxy four-setup checks running.

## Move to the desktop PC (2026-12-09)

- **Machine.** i9-11900K (8C/16T), 32 GB, RTX 3070. Laptop numbers (Ryzen 9 5900HS, integrated
  Radeon) don't compare with this machine's; the baselines are re-run here and new rows are
  compared only with rows from this PC (`docs/ds-bench.md`, "Desktop PC").
- **Checkout.** This PC already had `C:\Users\Daniel\source\sunrise-lod` (shallow, with the PR head
  `f991388` and `a6b0aee30304` already present, on the earlier `lod-mod` branch, clean, with two
  worktrees). Reused it: fetched only `ds-perf` and `ds-shadow-traversal` from the bundle (both new
  names, so no existing branch was touched) and checked out `ds-perf` (609f791). `lod-mod` and the
  `p1/*` branches are untouched.
- Switching from `lod-mod` left the empty folder `extras/mods/sunrise-lod/tests`, which the
  `extras/mods/*` workspace glob read as a member without a manifest and every cargo command failed.
  Removed the empty folders (rmdir only; no files were in them).
- **Old far terrain.** Worktree `C:\Users\Daniel\source\sunrise-oldlod` on `a6b0aee30304`, own
  target folder (AGENTS.md).
- **Stop hook.** Restored to `C:\Users\Daniel\dev\distant-sunrises\.claude\` as the README says. It
  already does what Daniel asked on the move: exit 0 unless `.claude\away` exists, exit 0 when
  `stop_hook_active` is true, message says "away". Tested all three cases.
- **Fluxy.** `fluxxy_shader-1.0.0-OPTIMIZED.zip` was missing from the game's `shaderpacks` (only
  the unedited `fluxxy_shader-1.0.0.zip` was there), so it was copied in. The bench takes it with
  `--pack` from the shaderpacks folder.
- **Resources.** Reused the installed Sunrise dev build's prepared resources
  (`%APPDATA%\sunrise\launcher\versions\dev-2026-12-02-814d486\.local\sunrise-client\26.3`) with
  `--resources`; `sunrise-prepare --check` from this tree (ds-perf) accepts them. They're only read.
  The old `run\res-fresh` on this PC fails the check (no sounds). Every run still uses its own fresh
  game folder from the bench script, so the player's own game folder, worlds and settings are never
  touched by a run.
- **Builds.** ds-perf `sunrise-official` cold build 9.5 min here. The handoff's
  `-p sunrise-client --bin sunrise-ctl` is wrong for this tree: `sunrise-ctl` is in
  `sunrise-client-lib`. The a6b0 xtask has no `stage-builtins` (the old far terrain is engine code,
  nothing to stage), so `bin-oldlod` holds the exe only. `cargo test -p distantsunrises --lib`:
  208 passed, 1 ignored (same as the laptop). `cargo sunrise-mod` wasn't installed on this PC;
  installed from this checkout's `crates/cargo-sunrise-mod`.
- **Resolution.** The monitor is 1920x1080 at 100 % scale, so the bench's 1280x720 window renders
  at 1280x720 here (the laptop rendered 2560x1440 at 200 %). `old-lod-pc` and `head-pc` ran at
  720p. Daniel's call: keep those two as 720p rows (fine for the CPU-side flight stutter), and run
  every row from now on at **1920x1080 borderless fullscreen** (what he plays at), including a
  1080p `old-lod` re-run; all Fluxy and GPU measurements only at 1080p.
- `tools/ds_bench.py` and `tools/ds_fluxy.py` gained `--fullscreen` (the game's own `--fullscreen`:
  borderless on the primary monitor); `ds_fluxy.py` also `--resources`, `--width`, `--height`. Under
  `--fullscreen` the Fluxy resize step toggles F11 (windowed, then fullscreen again) instead of
  MoveWindow, which a borderless window ignores, and the record now keeps the renderer size before and
  after each resize.

## Flight P99, per frame (2026-12-09, desktop)

- Priority order from Daniel: 1080p baselines, then the flight P99 stutter, then the Fluxy GPU work.
  His plan: log per frame the arena growth events and bytes copied, upload bytes, meshes completed
  and the render thread's waits on locks or the queue, match them against the spike frames; if
  arena growth lines up, make growth copy-free (fixed-size chunks or one upfront allocation); then
  retry the biome String fix (f083959).
- `head-pc` (720p) repeats the laptop's picture: out-flight P99 14.6 vs 6.5 ms for the old LOD, max
  frame 220 ms. So the stutter isn't a laptop artefact.
- Code read before measuring. The laptop's `.hzperf` put the slow frames' wait in `pr_frame` and
  `r_draw_lists`. DS runs on the render thread inside exactly those two laps, and in both it takes
  `rt.inner` (`DhState`): `render_fog` and `submit_pack_uniforms` in `pr_frame`, and
  `begin_render_frame` (via `prepare_render_buffers`) in `r_draw_lists`. The server thread holds
  the same mutex through its ingest phases (`tick_server_dimension`, `sample_distant_sections` via
  `lock_current_world_generator`, `drain_gen_results`), which cost ~28 ms per tick on the laptop.
  That would explain "waiting, little CPU", and "faster ingest makes it worse" (more and longer
  holds while terrain arrives). Arena growth, by contrast, doubles each buffer (16 -> 32 -> 64 MiB
  in a run), so a run has a handful of growth events: it could make a few of the worst frames, not
  hundreds. Measuring both rather than assuming.
- Instrumentation (`src/frame_log.rs`, off unless `DS_FRAME_LOG` is set; `ds_bench.py --frame-log`):
  one CSV row per render-thread frame with the frame interval, camera, render-thread lock waits
  (`rt.inner` everywhere through a `TimedMutex` with `#[track_caller]` sites, plus `ARENA` and
  `PENDING_SECTIONS` where the render thread takes them), the longest `rt.inner` hold by any other
  thread with its site and thread name, arena growth events and bytes copied, uploaded sections and
  quad bytes, model/tint table bytes, node-tree/metadata flush bytes, and meshes completed.
  `tools/ds_frame_spikes.py` slices it by flight phase and compares spike frames with the rest.
- The render thread's GPU-queue waits (swapchain acquire, fences) are engine code and aren't in this
  log. If DS's own lock waits don't account for the spike frames, the next step is the engine side
  (with Daniel's go-ahead, as before).
- Frame log result (`framelog-1080`, details in ds-stutter.md): the spikes line up with `rt.inner`.
  Every hold over 2 ms (4,793, longest 42 ms) is `ingest_chunk_snapshots` on the server thread;
  render-thread waits are in `render_fog` and `begin_render_frame`, and in `client_tick_pre`, which
  runs on the render thread. Arena growth: no event during any flight, ruled out, so the copy-free
  arena work isn't needed. The audit (124 Haiku sweeps, 9 Sonnet analyses, my own checks) is in
  ds-stutter.md.
- Fix per Daniel: legacy ingest capped at 4 ms per tick, `rt.inner` per batch of ~1 ms, per-result
  holds in `drain_gen_results`, `PENDING_SECTIONS` guard out of the upload loop. `lockbudget-1080`:
  out-flight P99 14.78 -> 12.58 ms, fill unchanged. Kept.
- Daniel asked for the backlog's max length and whether it drains during the hold; that run didn't
  record it. Added `legacy_backlog` / `legacy_backlog_max` columns to the frame log. Per his rule,
  the extra run was skipped because the fill wasn't slower (t50 82.6 vs 80.4 s, t90 118.6 vs
  117.4 s); the counter is committed for later.
- Skipped by Daniel's call: the engine's `host.on` file read per hook call (ds-stutter.md #5).
- Not done (deferred, Daniel near his usage limit): the biome String fix retry (f083959), and the
  Fluxy GPU work.

## Chunk coverage, partial node upload, upload cap (2026-12-09, afternoon)

- Daniel asked for chunks loaded per second and chunks resident for both DS and the old LOD in one
  unit. Unit: chunk columns (16x16 blocks). Resident at any detail = union of the footprints
  (a coarse section and its children count once); at full detail = columns covered by 1-block-cell
  sections; loaded = columns newly at full detail, per second. DS: frame log columns, computed once
  a second off the render thread from the arena's resident sections. Old LOD: the same function
  over its drawn tiles in `status.lod` (local branch `oldlod-coverage` in `sunrise-oldlod`),
  polled by ds_bench.py at 1 Hz into chunks.csv.
- Uploads can't run per frame: the per-frame render hook has no buffer writes, so DS uploads in
  `client_tick_pre` (20 Hz, render thread). The "per-frame upload budget" became a 1.5 ms cap per
  upload pass.
- Partial node upload: the node table is kept across flushes with stable indices, and a flush
  writes only changed node runs. A randomized test checks it against the from-scratch build.
- A/B on one binary (env switches), `upoff` vs `upon`: out P99 13.71 vs 13.64 ms, back 8.14 vs
  7.98, hold 5.62 vs 5.54. Noise. Flush bytes fell ~98 % but flush time didn't (spike frames
  0.6-1.5 ms either way): the cost is the CPU walk (`resolved_children_of` over every resident
  section each flush), not the bytes. The cap never bound (longest pass 0.87 ms). **Reverted**
  (bde28f2, revert 09be478); the coverage and upload/flush timing columns stay.
- **Resolution slip:** those runs were 3840x2160, not 1080p. The display setup changed mid-day
  (Windows now reports a virtual 1280x720 `WinDisc` display; the game got 4K borderless). The A/B
  is still like-for-like; the rows are labelled 4K in ds-bench.md. 1080p rows need the monitor
  back as the primary display.
- What the new columns say about the remaining flight spikes (P99 frames, 4K): DS's upload pass
  explains ~1 %, its flush 4-12 %, render-thread lock waits 8-12 %. Roughly 75-85 % of the spike
  frames' excess is outside DS's measured code: next is the engine side of those frames
  (`flush_mod_storage`, the laps around DS's hooks).
- Legacy ingest backlog (Daniel's question): it hits the 512 cap during the fill and both flights
  (the budget is bypassed there, still in short batches), drains to 0 22 s into the fill and 11 s
  into the back-flight, ends the out-flight at ~505, and stays at 0 for the whole hold.
- Coverage findings: after the spawn fill DS covers about the same ground as the old LOD (55.8k vs
  54.9k chunk columns) and 4x the full-detail area. In flight it falls far behind: 4.3 columns/s
  newly at full detail on the way out against the old LOD's 56, and its covered ground halves at
  the far end (28.3k vs 55.0k) and is still ~30k after returning and holding 30 s.

## Fill recon (2026-12-09, evening)

- Daniel asked for recon only: why full detail fills 13x slower than the old LOD in flight, why
  half the ground is missing at the far end, and why it doesn't recover after waiting. Seven
  read-only subagents mapped the stages; count-only counters (`frame_log::Ctr`/`Gauge`) and one
  bench (`recon`) measured them. Result in docs/ds-fill-recon.md.
- Bottleneck: mesh dispatch, 16 sections per client tick (320/s), with an unbounded dirty queue
  of 8-18k sections, nearest-band/coarsest-first order and neighbour/ancestor re-mesh
  amplification. Supply into the octree is 138 chunks/s in flight, about 3x what's needed. Coarse
  generation also nearly stops in flight, because a paused detail-0 enqueue `break`s the dispatch
  loop. Non-recovery is the queue's backlog (50-60 s of work), not lost data.
- No fixes made; waiting for Daniel to pick.

## CPU preset, look-ahead, per-frame uploads (2026-12-09, evening)

- **rustfmt-only commit:** `fill_trace.rs` and `mesh.rs`. They were formatted as a side effect of
  running rustfmt on `lib.rs`.
- **CPU load preset: kept.** `thread_preset` sets workers, meshers, the ingest and upload
  budgets, below-normal worker priority and a Voxy-style throttle.
  - Aggressive fills less (8-15/s against 28): the single ingest actor saturates and starves
    mesh dispatch.
  - A deeper mesher queue was tried and reverted: it cost Balanced 1.6 ms of outbound P99.
- **Velocity look-ahead: reverted.** Fill went 28.2 -> 25.8/s, because the workers are
  saturated. Daniel: retry only once the surface sampler (plan step 3) frees generation capacity.
- **Per-frame uploads: kept.** P99 out 13.76, back 7.24 ms.
- **Daniel's plan for the next sessions:** step 0 a fair baseline, step 1 a code study and
  `docs/ds-model.md`, step 2 surface mode, step 3 a fast surface sampler, step 4 less RAM,
  step 5 parallelise, step 6 latency. The parked items are at the top of ds-handoff.md.
  sunrise-world changes for the surface sampler are approved; ask before any other engine
  change.

## Plan step 0: fair baseline (2026-12-09, night)

- **New metric, the same for both systems:** distinct chunk columns beyond the vanilla render
  distance ever drawn (any detail / full detail) per second, plus chunk-to-screen latency.
  - DS: `g_far_new_*` gauges and `ds-frames.latency.csv`.
  - Old LOD: `status.lod.far_new_*` and `latency_ms` (`sunrise-oldlod` branch `oldlod-coverage`,
    local commit).
- **Results:** DS at any detail is level with the old LOD (257-299 vs 232-282/s). At full detail
  the old LOD leads 36 vs 29/s, not the 56 vs 4 counted earlier, which included churn.
- **Gaps:** DS latency is 7x worse (p50 4-5 s vs 0.5-0.7 s), and P99 is 2x worse at 4K. DS RAM
  per column is a third of the old LOD's.
- **Fresh world:** read as a second, unvisited seed (4321), since every run already starts from a
  new world on seed 1234.
- Numbers are in ds-bench.md, "Step 0".

## Plan steps 2, 4, 5/6 partial (2026-12-10)

- **Surface stage:**
  - Benched first with no code (`--ds-setting distant_generation_stage=0`): latency 5.5 -> 1.5 s,
    full detail 28.5 -> 34.2/s.
  - Then made distance-based as Daniel asked. Its default (render distance + 4) gives back the
    latency gain.
- **Coarse jobs dominate generation time** (84 %), per the new counters.
- **Reverted:** mesh top-ups between ingest sub-batches (no change), loaded-chunk intake budget
  (the cap wasn't binding), per-chunk publishing (worse).
- **Kept:** legacy 2D store eviction. Its first version was a no-op because `dirty_save` is set on
  every write.
- **RAM gauges:** octree 156 MiB, kept 127 MiB, legacy 45 MiB, about 430 MiB unaccounted.
- **Run-to-run noise:** latency medians vary about 40 % between identical runs.
- **Daniel:** no more mass subagent spawning (it used 40 % of a usage window in seconds).

## 2026-12-10 — Stuck coarse cubes fixed (handoff)
- Symptom: giant translucent coarse cubes over vanilla terrain (pre-existing). New `/ds handoff`
  diagnostic lists coarse parents that can't hand off and why each child blocks.
- Spawn (315,175,767), RD 12: 34 blocked parents, stable for 17 min. After fix: 2 (bin-d0stack4).
- Fixes: (1) generated d0 columns now mark their column stack; full stacks promote complete from
  max(lo, DISTANT_SOLID_FLOOR) (marked after the column's writes); (2) GPU and diagnostic treat d0
  wholly below DISTANT_SOLID_FLOOR as never-generated; (3) propagate_dirty keeps sampled coarse
  columns (Direct proof or partial stack) instead of merging partial children over them; (4) mesh
  queue no longer drops proven-air positions, so the GPU gets their empty submission.
- With fixes 1-3 the count stayed at 34; adding fix 4 took it to 2. Not yet perf-benched.
- Remaining: dithered fade band 99..149 blocks (voxy_quads.fsh) and LOD over loaded chunks.

## 2026-12-10 — Review fixes + vanilla-chunk mask
- Flight-bench A/B on the handoff fix looked like a latency regression (out p50 6.5-8.3 s vs
  1.5 s), but the old build re-run today gave 9.6 s and 20.2 full/s: the 1.5 s run was an outlier.
  Latency on this machine varies ~5x between identical runs; it needs fixing before small A/Bs.
  Bisect runs (each fix switched off) were all inside that noise.
- Deferring d0 meshing until the stack completes: no measured gain, reverted.
- Applied Session B's review patch (b4471822cc on ds-research): eviction clears d0 stack bits and
  chunk owners of fully evicted stacks; chunk-ingested columns mark their d0 stack bits (mixed
  stacks complete); floor rule on both halves; mask capped by the loaded-chunk disc; mask maths
  relative to the camera section; at most 256 empty submissions per dispatch.
- LOD fragments inside vanilla's loaded chunk disc (less one chunk) are discarded in
  voxy_quads.fsh, so LOD no longer draws over vanilla (removes the dither speckle band).
- Spawn check (bin-review): 0 blocked parents; screenshot clean (no cubes, speckle or holes).

## 2026-12-10 — Status at handover
- Committed: 3f8dea60f9 (handoff fix + `/ds handoff`), 1e8695da92 (vanilla-chunk mask + Session
  B review fixes). Playable build: run/ds-bench/bin-mask. Spawn check: 0 blocked parents, clean
  screenshot. 223 tests pass. No uncommitted work; no processes left running.
- Open: flight check of the mask/handoff away from spawn; bench latency noise (~5x between
  identical runs) to fix before small A/Bs; slow dirty-queue drain while meshers idle; coarse
  generation cost (84% of gen time, step 3); per-hop latency stamps (step 6); ~430 MiB
  unaccounted RSS; Surface-Only Beyond default still undecided.

## 2026-12-10 — Bench made repeatable (Phase 1)
- Causes of the old ~5x latency swings, checked in code and data:
  - The 1.5 s "outlier" (`evict4k2`) ran at 1920x1080; every other run was 2560x1440.
  - Latency rows with no matched detail-0 upload fell back to "now" (sample time minus first
    availability): a lost match became a long latency.
  - The swings between same-resolution runs (out p50 5.4-10.6 s) are a state flip 30-60 s into
    the out-flight. In slow runs the ingest actor reaches mesh dispatch ~3 times/s (12 jobs each,
    the mesher cap) and the meshers idle; in fast runs 10-15 times/s.
  - Ruled out: DS region files surviving between runs (they live in the run folder, deleted each
    run); `gpu_arena` roots truncation (roots are one per 512-block column, cap >= nodes/2);
    `section_uploaded` (a byte counter, not a latency stamp).
- Measurement fixes: no "now" fallback (unmatched columns counted in `g_lat_unmatched`, 2-3 per
  run); generation data stamped available before the worker's throttle sleep; latency rows tagged
  `g` (DS-generated) or `v` (vanilla-loaded); a lean frame log (`DS_FRAME_LOG_EVERY_MS=250`, no
  lock timing), now the bench default (`--frame-log` gives per-frame rows); a fixed frame cap
  (`--max-fps`, default 144); the run's arguments in summary.json; `tools/ds_bench_spread.py`
  refuses runs with different arguments or renderer size.
- Determinism: eviction takes the farthest out-of-range sections first, ties by position (was hash
  order); kept bring-back breaks distance ties by position.
- New actor counters: wait time, waits with mesh work pending, and time on control commands,
  eviction, status publishing and in all.
- Result, 5 identical runs of `bin-m2` (seed 1234, RD 12, far 128, 2560x1440, cap 144):

  | run | out lat p50 ms | g p50 | v p50 | full/s | any/s | out P99 ms |
  |---|---|---|---|---|---|---|
  | m2r1 | 13252 | 12152 | 14870 | 15.4 | 272.9 | 19.9 |
  | m2r2 | 13576 | 13841 | 12920 | 16.3 | 274.7 | 19.9 |
  | m2r3 | 12462 | 12429 | 12511 | 15.2 | 272.0 | 18.0 |
  | m2r4 | 14419 | 16050 | 13769 | 15.8 | 257.7 | 18.8 |
  | m2r5 | 13933 | 13932 | 15448 | 15.2 | 271.5 | 18.1 |
  | median / spread | 13576 / 14% | 13841 / 28% | 13769 / 21% | 15.4 / 7% | 272.0 / 6% | 18.8 / 10% |

  Phase 2 keeps a change only if it beats this by more than the spread (latency 14%, full/s 7%).
- Every run now sits in the old "slow mode": the actor never waits during the out-flight (busy
  20 s of 20 s), of which control commands take 7-8 s and eviction 3 s. Levels are not comparable
  with earlier rows (cap, lean log, and the machine now runs on a virtual 1280x720 display).
- The fps cap didn't cause the slower fill: one uncapped run (`m1u1`) was no faster (11.5 full/s).
  The cap costs flight P99 (about 19 vs 14 ms uncapped).

## 2026-12-10 — Actor freed: save drain, to_rle, dispatch cadence (kept)
- Deep dive of the ingest actor with the new phase timers (`m2r1`, `m3r1`, out-flight, per 20 s):
  - Control commands 7-8 s; 99.6 % of it `DrainSavesBudget` (~19 ms per call, 20 calls/s).
    `drain_actor_saves` called `Mapper::mapping_of`, which ran `to_rle()` (clone, full compact
    with a hash lookup per voxel, run scan) only to read the palette, under the `MAPPER` lock the
    server thread's premap also takes.
  - Eviction ~3.3 s: ~180 sections/s, ~0.9 ms each, almost all `KeptSections::keep` -> `to_rle`.
    The scan of `sections` itself is small (~10k entries).
  - Status publish (the 50 ms coverage snapshot): 50-90 ms per 20 s. Left alone.
  - Mesh dispatch ran ~3 times/s, only when a request or refill was queued at the moment the
    saturated actor came round; meshers idle, dirty queue growing to 15k.
- Fixes:
  1. `OctreeSection::used_voxels` (one pass over the indices) for the save mapping, scanned
     before `MAPPER` is taken.
  2. `to_rle` in one pass, no copy: raw index -> first-appearance compact index, runs merged on
     the compact index. Identical output to the old encoder (`to_rle_reference`, randomized
     test). Speeds up eviction to the kept cache and the IO worker's save encoding.
  3. The actor dispatches with the last mesh request on every pass where sections wait and the
     meshers have free slots.
- One run (`f1r1`) against the m2 baseline (median of 5):

  | | m2 median | f1r1 |
  |---|---|---|
  | out latency p50 (all / g / v) ms | 13576 / 13841 / 13769 | 114 / 815 / 67 |
  | full detail far columns/s | 15.4 | 34.0 |
  | any detail far columns/s | 272.0 | 294.4 |
  | out P99 ms | 18.8 | 17.7 |
  | back P99 / hold P99 ms | 9.5-10.3 / 7.7 | 8.8 / 7.7 |
  | peak RSS MB | 2712-2727 | 2724 |

  Actor per 20 s of out-flight: saves 0.7 s, eviction 0.7 s, waiting 4-7 s (was never). Dirty
  queue stays under ~150 (was 6-15k); meshers busy 20-25 s of thread time per 20 s.
  Far beyond the 14 % spread, so kept on one run. `g_lat_unmatched` rose 3 -> 34 columns (of
  2,631 rows); worth a look in the play check.

## Coarse regeneration loop, bulk snapshot reads, write cache (kept)

Single 180 s fill runs (`--fill-cap 180`, seed 1234, RD 12, far 128), per phase.

- **Cause of repeated coarse jobs.** g1 counters: 1832 of 2041 coarse jobs in the fill, and
  100 % in the back and hold phases, regenerated a position already generated. A log of the first
  400 repeats (g3) showed every one with no stored section and all 4096 cells uncovered, while
  5499 of 5525 jobs completed. Eviction and the planner disagreed: `collect_leaf_nodes`
  (`lod.rs`) keeps a detail-d leaf while its *parent's* nearest edge is inside the split
  distance, so the leaf's far stacks reach up to a parent diagonal beyond it, but
  `evict_radii_from_active` evicted at `split·20/19 + 128`. Fix: margin = parent span · √2.
  Coarse jobs, fill/out/back/hold: g3 2145/1393/1401/492 → g4 211/364/35/0; repeats 1933 → 0.
  Gen workers busy in the fill 5.0 → 1.4. Live heap at the end 2057 → 2665 MB (more coarse
  sections stay resident); peak RSS 2731 → 2752 MB.
- **Hold-until-publish for `PENDING_DISTANT`** (release finished jobs only after the next
  coverage publish): no change in repeats (g2 1869/2079). Reverted; it forced a full coverage
  snapshot copy per distant batch.
- **Bulk section reads** (engine `SectionSnapshot::blocks_into`/`light_into`, commit 65f463cb80;
  DS `ChunkVoxelSource::section_bulk`): actor ingest per chunk, fill/out/back/hold,
  g1 2.04/2.97/2.18/1.93 ms → g2 0.88/1.34/0.77/0.60 ms.
- **`premap_chunk` from the section palette, `set_cached` (one palette intern per run of equal
  voxels), planner reads PENDING before STATUS**: g3 0.77/1.04/0.77/0.64 ms per chunk.
  g4 (all of the above + eviction fix): 0.73/1.06/0.58/0.48 ms.
- Bench summary g3 → g4: full sections/s 34.5 → 51.4, latency samples 2772 → 6441,
  latency p50 88 → 829 ms (g 174 → 843, v 59 → 326). The p50 rise comes with 2.3× more samples
  and has not been explained yet; next to check is whether the mesh/upload queue is now the limit
  with more resident coarse sections.

## Latency rise after the eviction fix explained; mesher queue 4 → 12 per thread (kept)

The g3 → g4 p50 rise (88 → 829 ms) was not a measurement effect: latency samples are only
detail-0 columns beyond the render distance (`frame_log.rs` coverage thread), coarse sections are
never sampled. With the generation workers no longer busy regenerating coarse terrain, they
produced far more detail-0 columns ahead of vanilla (out phase: generated samples 907 → 5920,
vanilla 1865 → 521). Mesh throughput stayed ~1000 meshes/s while the dirty queue grew (mean
59 → 359, max 678 → 1856). The meshers were not saturated (busy ~1.0 s/s) and pending averaged 4
of 12: dispatch only refills between actor iterations, and propagation (247 → 406 ms/s) made
iterations longer, so the meshers ran dry.

`MESH_JOBS_PER_THREAD` 4 → 12, g4 → g5 (single 180 s runs): latency p50 829 → 395 ms
(out/g p50 843 → 414, p90 1871 → 771; out/v p50 326 → 208); dirty queue mean 359 → 129;
meshes/s 997 → 1161; uploads/s 594 → 713; full/s 51.4 → 51.4; out P99 frame 17.0 → 16.1 ms.

## Mip downsample: no dense copies, uniform children in one step, memoized footprints (kept)

`downsample_2x2x2_onto` expanded every child into a 32,768-voxel Vec and ran `mip_voxels` plus a
palette intern for every parent voxel. Now: children are read through their packed indices, a
uniform child is mipped once and written with `fill_column`, a run of identical 2×2×2 footprints
reuses the last mip, and writes go through `set_cached`. Output is checked voxel-for-voxel against
the old function (`downsample_matches_the_reference`, 12 randomized cases incl. uniform, empty and
existing parents). g5 → g6 (single 180 s runs): actor propagate fill 111 → 72 ms/s, out
384 → 256 ms/s; latency p50 395 → 193 ms (g 414 → 209, v 208 → 80); dirty queue mean out
129 → 62; full/s 51.4 → 51.4; out P99 frame 16.1 → 15.1 ms.

## Eviction scan gated on camera movement (reverted)

Skip `take_evictable_out_of_range` while the camera moved < 16 blocks, radii unchanged, last scan
not capped, < 1 s since the last scan. g6 → g7 (single 180 s runs): actor evict fill 4.6 → 0.4
ms/s, out 29.8 → 21.6, hold 13.6 → 6.7; actor work out 584 → 584 ms/s (unchanged); latency p50
193 → 261 ms (g 209 → 280, v 80 → 74), full/s 51.4 → 51.0. Saves under 1 % of actor time and the
latency moved the wrong way (inside single-run noise, but not neutral evidence): reverted.

## Kept-cache trim only when due or over budget (kept, neutral)

`kept.trim()` ran after every non-empty eviction and scanned all kept entries; now only when the
60 s expiry is due or the cache is over budget. g6 → g8 (single 180 s runs): actor evict out
29.8 → 28.5 ms/s, hold 13.6 → 13.6; latency p50 193 → 221 ms (inside single-run spread; g7 also
landed at 261, so g6 looks like a low draw); full/s 51.4 → 51.1. Kept as neutral.

## Ocean holes from high up: vanilla mask limited to vanilla's 3D reach (kept)

Daniel's play test showed sky-coloured holes in the ocean when looking down from high up. Same on
the build before the eviction fix (g3), so not caused by it. The hole under the camera is the
LOD mask: `voxy_quads.fsh` discarded LOD over every loaded vanilla chunk (a 2D disc), but from
y=600 the sea is ~540 blocks below, past vanilla's render distance, so vanilla shows only fog and
LOD was hidden. Fix: discard only within `(mask_chunks + 1) * 16` blocks in 3D. Checked with
`tools/ds_shots.py` (`run/ds-shots/holes-fin` vs `holes-mask3d-b`): hole under the camera gone at
y=600, 1000, 2000.

Open: at y=2000 (not y=1000) a few sky rectangles remain beside the bay, over the generated
forest. Likely coarse parents (chosen by the traversal at that height) built while some
children were missing, so those octants stay empty. Not proven.

## Giant cubes during a fill: no over-coarse stand-ins (kept, 006d12dd7b)

`voxy_traversal.csh` drew a coarse parent whenever finer detail was wanted but missing. Now it
draws it only if its screen area is within 16x the subdivision threshold (about two levels too
coarse); otherwise the spot stays empty. 25 s fill shots (`run/ds-shots/early-before` vs
`early-nocubes`): the big blocky water slab near the vanilla edge is gone; the rest is the same.
Clouds are now off in `ds_shots.py` (Daniel: they read as holes from high up).

## Mesh queue top-down order (reverted)

Idea: floating cave walls early in a fill come from meshing low sections before the surface
above them. Sorted `Pipeline::queue` input highest-first. The 25 s shots were identical to
before (`early-topdown`), so it was not the cause. Reverted.

## Fluxxy LOD water missing from high up (first cause was wrong; see the fix below)

Reproduced with `ds_shots.py --pack fluxxy` (`run/ds-shots/water-fluxxy`): from y=300 and y=600
the ocean over the loaded vanilla area shows bare seabed; Daniel's 00.13.14 shot shows a
water disc near the player, then a ring of bare seabed, then LOD water.

Cause: Fluxxy `DH_translucent.fsh:488` zeroes LOD water alpha where `depthtex0 < 1.0`
(vanilla drew there, so vanilla water is expected to cover it). Fluxxy's vanilla water fades out
past `far` in 3D, but vanilla still draws the opaque seabed in every loaded column with no
vertical limit (`SectionOcclusionGraph.isInViewDistance`, matched by `in_view_distance`). So past
`far` in 3D neither water draws. Proof: a copy of Fluxxy without the `depthtex0` test
(`water-fluxA`) shows LOD water everywhere from y=300 and y=600.

Our engine matches vanilla, so Iris + DH + Fluxxy likely does the same. Fix options:
(a) engine: when DS and a shader pack are active, skip vanilla sections past the render distance
in 3D (LOD then draws seabed and water there); (b) leave it as pack behaviour. Not done: (a) is
an engine change beyond the approved ones.

## Trees: ring to render distance + 32, stand-in canopy past it (kept, bfce7f4c35, 1bbcc0e166)

Real trees come from Features-stage generation inside `surface_only_beyond` (auto was RD + 4,
which is why trees stopped right past vanilla). Auto is now RD + 32. Single 180 s fills
(`t0` vs `t32`): time to 90% 36.9 -> 49.1 s, out P99 16.9 -> 15.7 ms, peak RSS 2.82 -> 2.78 GB.
Past that, `canopy.rs` puts leaf crowns in forest biomes (biome table -> leaf block, spacing,
crown height); coarse columns use crown coverage as a probability. Cost: one hash per sampled
column. Visible in `run/ds-shots/canopy` (y=2000: forests read as forest, not flat grass).

## Far cap 2048 chunks (kept, no new detail levels)

Slider, config clamp and `/ds radius` now allow 2048 (the `/ds radius` clamp landed in
1bbcc0e166 by mistake, the rest in bfce7f4c35). No new octree levels: the lod planner already
goes to d6, and d4 sections carry the far ring. One 180 s fill at 2048 (`f2048b`) vs 128
(`f2048`, same build): live heap 2782 -> 3114 MB, commit 5251 -> 6082 MB, arena 69 -> 108 MB,
d4 sections 28 -> 3796 (still filling at the cap), t90 47 -> 76 s, out P99 19.0 -> 17.0 ms,
hold P99 7.7 -> 7.7 ms. Frame time is fine; memory +330 MB live / +830 MB committed.
(`peak_rss_mb` read 2.76 -> 5.58 GB, but it is noisy: an identical-state rerun read 4.2 GB.
Use the allocator's live heap / commit instead.) If that matters, the next step is octree d5/d6 roots
(MAX_OCTREE_DETAIL 4 -> 6; ~9 `[_; 5]` arrays, traversal iterations, mesh queue classes).
Note: `ds_bench.py --far` only applies to `--mode old`; DS needs
`--ds-setting render_distance_chunks=N`.

## Six code-read findings (from the older public repo) checked against ds-perf

1. Opacity by block-name string in the mip path: gone. `opacity_from_table` indexes a `Vec<u8>`
   by id (`pipeline.rs:261`); names are only read once at mapper insert. Skipped.
2. D0 ring never saved: does not hold. `propagate_dirty` returns every dirty position including
   d0 (`octree_ingest.rs:987`), and all of it goes to `unsaved` (`pipeline.rs:1268`). Skipped.
3. D5/D6 saved but not loaded: does not hold. `decode_section` accepts up to lod `MAX_DETAIL` (6),
   and `next_legacy_disk_load` requests details 0, 5, 6 (`lib.rs:1419`). Skipped.
4. Per-chunk lock + propagate: does not hold. The actor propagates once per burst per touched
   dimension (`pipeline.rs:1821`). Skipped.
5. Mesher: the meta lookup is already a `Vec` (`MetaTable`), no HashMap. The per-job section
   clone is the hand-off to the mesh thread (avoiding it needs `Arc` sections, not cheap).
   `is_empty` did walk all 32768 voxels: fixed (early exit), neutral in the bench, kept.
6. Generation before disk reload: does not hold for octree data. Generation only scans leaves
   the disk probe has passed (`octree_disk_cursor`), and pending loads count as in flight
   (`lib.rs:1529-1557`). Not checked: d5/d6 legacy leaves are gated by the octree cursor, not
   the legacy `disk_cursor`.

## Engine surface-sweep start (queued item): skipped, no longer pays

The idea: start the exact column sweep (`lod_grid`, `generator.rs:2572`) near the surface
instead of the top of the world. Exact sampling is only used for detail-0 columns past the
feature ring. Detail 0 reaches at most the detail-1 split: max(unit * 16 * base, (rd + 12) * 16)
= 384 blocks (medium) .. 704 blocks (extreme) = 24..44 chunks at RD 12, and never past
rd + 32 at any RD. The ring is now rd + 32 (bfce7f4c35), so those columns are generated as
real chunks and the exact sampler is not reached by default. Coarse columns use Approximate,
which already samples only a band around the surface (coarse 64-block pass). Worth revisiting
only if someone sets a small `surface_only_beyond` or the Surface generation stage.

## Fluxxy LOD water: real cause and engine fix (2026-12-11)

The entry above blamed vanilla seabed. Wrong: vanilla limits sections vertically to camera ±
render distance, so from y=300 it draws nothing near sea level. Debug copies of Fluxxy's
`DH_translucent.fsh` (`scratchpad/fluxdbg*.zip`, shots `run/ds-shots/water-fluxdbg*`) showed
`depthtex0 < 1.0` under every LOD water pixel, near and far, at a depth in front of the water.
Skipping DS's opaque draw left it; the depth came from DS's own water.

Cause: under a pack, the engine's native world pass drew every prepared mod draw, including
pipelines the pack binds itself (`dh_water`). So DS water drew twice: natively (writing world
depth, which the pack's world blit copies into `depthtex0`) and as `dh_water`, which then hid
itself at Fluxxy's `depthtex0 < 1.0` test. Fix (engine, `world_primitives.rs`):
`PreparedPass::World` now skips the pack-bound slots, as the pack pass already did. No
setting needed: without a pack the bound list is empty, so nothing changes. Shots
`water-flux1` (stock Fluxxy): LOD ocean with reflections from y=300 and y=600; near water fine.

## 2026-12-11 morning: items 4-6 and 2D canopy (benches paused by Daniel)

- **Parallel propagation (91d308c42d).** `propagate_dirty` was 43.9 s of 121.7 s actor work in
  the `isempty` bench (36%). Parents of a level are independent (read children + own old
  section; apply writes parents only), so plans run on up to 4 scoped threads, applied in order.
  Test `parallel_map_keeps_order`. Bench `prop` built, not run (benches paused).
- **Disk cache (2cbc40e754).** Already existed (`storage.rs`, `<world>/distant_sunrises/`). Bench
  runs use a fresh world, so they were cold anyway. Added `DS_CLEAR_DISK_CACHE=1`. Confirmed the
  d5/d6 gap: generation was gated only by the octree disk cursor, and queued `.dhreg` loads were
  not in flight, so a saved d5/d6 leaf could be generated again. Fixed + test.
- **2D canopy (f47be7bc27).** Answer to "does the canopy fill 2048 chunks": it did not. On medium
  quality d5 starts at 6,144 blocks (384 chunks) and d5/d6 are the 2D column store, which had no
  canopy. Now covered cells top out in leaves there too. Screenshot pending.
- **Biome reads (c3fc9dfae3).** `premap_chunk` on the server thread allocated + hashed a String
  per biome quart (1,536 per chunk). Deduped by key address; the actor's ingest caches by name
  address. No engine change needed (engine stores slots already).
- Fluxxy benches `pk-isempty`/`pk-flux1` never completed: my outer `timeout 900` killed them
  (fill under Fluxxy runs to the 600 s cap), leaving the game orphaned; I stopped it. Redo later
  with `--fill-cap 180` and no outer timeout.

## 2026-12-11 evening: takeover, far ring merged, frame pacing code

- Takeover state: ds-perf clean. Far ring (helper work) had uncommitted 2x2 sub-sampling, one
  failing and one non-compiling test (old tile layout): fixed, 245 tests pass, merged (6227633cd1).
- Far ring fill, CPU: coarse-first, workers = cores - 2. Fill after /tp 100000 (`ff-A3`):
  coarse levels 5-6 in about 4 s, levels 2-6 about 13 s, all 1,652 tiles about 32 s. First build
  showed sky holes (a coarse level was cut out where a finer, still empty level draws) and an
  empty zone inside the LOD reach (the ring faded out there): holes now need a complete finer
  level, and the ring draws everywhere under the LOD. Details in docs/ds-far-ring.md.
- Frame pacing (bc320cf3e3), not benched yet: `begin_render_frame`, `render_fog` and
  `submit_pack_uniforms` use `try_lock` on `rt.inner` and fall back to the last frame's params
  (skips counted as `render_lock_skips` in `/ds status`); the IO drain waits for the next frame.
  Per-frame section uploads: 16 sections, 1 ms budget (was 4 / 400 us).

## 2026-12-11 night: item 3 merged into ds-perf

Merged one at a time, `cargo test --profile fast -p distantsunrises --lib` after each: ds-auto-detail
(257 pass), ds-ingest-engine (260), ds-seam-edges (260), ds-area-trees (261; counter-array conflict in
frame_log.rs, both sets kept), ds-bluemap (280; conflicts in config.rs and octree_ingest.rs, both kept).
Per-branch notes are in docs/ds-auto-detail.md, ds-ingest-engine.md, ds-seam-edges.md, ds-area-trees.md,
ds-bluemap.md. Open items, none measured in game yet (no bench numbers on any branch):
- seam: translucent LOD now hides over the whole loaded disc (water seam improved in shots, a faint
  straight brightness step remains); stone at open section edges NOT fixed, needs a fill-time view.
- ingest: storage-id skip works with tests; the coarse-top height search gains only ~20% on narrow
  tiles (keep or drop is under Open in its doc).
- area trees: `generate_area` fixes trees missing at chunk borders (parity tests pass); DS switch has no
  in-game shots or bench yet.
- BlueMap: stand-in-server shots not taken (`tools/ds_bluemap_shots.py`, binary `bin-bm`).
## 2026-12-11 afternoon: sharper far ring and GPU far-ring generation (ds-far-ring)

Far ring looked blurry (smooth shaded heightfield with dithered tile edges). Rewrote it as
flat cells, own code only:

- **Cells as boxes (54098fd434).** `ds_far_ring.vsh` now draws each cell as a flat top plus two
  cliff walls (to +u and +v, taking the higher cell's colour), 0.4% outward push so ring cells
  never z-fight the real LOD, faces shaded 1.0 top / 0.8 z walls / 0.6 x walls, about 5% per-cell
  brightness grain fading from 2,000 to 20,000 blocks. `color_tile` picks the most common
  coloured sub-sample per cell (never averages colours), water is one flat layer at sea level.
  The fragment shader lost the dither and the cavity AO, and fog is off for the first 40% of the
  far range, then squared. The SSAO pass fades to 1.0 between 300 and 600 blocks.
- Shots (same spot, `ds_far_fill.py --y 300/1500 --shots 12,50`), before = `rbefore`, after =
  `rafter2`: `run/ds-shots/sh-rbefore-300`, `sh-rafter2-300`, `sh-rbefore-1500`, `sh-rafter2-1500`
  (not committed). At y=1500 the old ring is a blurred blob, the new one has crisp coastlines,
  per-cell colour and visible steps. Not done: per-cell LOD coverage mask / keep-parent-until-four
  children, steep-slope stone and badlands bands, compressed disk cache.

GPU generation (commits 8f2711d8a1, then the DS service):

- The router's preliminary surface (an interpolated find-top-surface over
  `initial_density_without_jaggedness`) and the six climate fields are flattened to a word table
  (`crates/sunrise-core/src/density/export.rs`, 26,665 words, 181 + 20 nodes, 7,594 biome
  entries) and evaluated by `ds_far_gen.csh` (GLSL 450 compute, one thread per sample).
  `export_eval.rs` is a CPU mirror with the same arithmetic. Noise coordinates are 16.48 fixed
  point so 30M-block coordinates stay exact. Bug found on the way: Perlin tables were deduped
  by pointer, not by content.
- Parity, mirror vs the CPU sampler (3,328 samples, 13 levels, 16-block lattice, band limit on
  levels 2+): 0 height differences, 1 biome difference. In game (`DS_FAR_GEN_VERIFY=1`, every GPU
  tile re-sampled on the CPU, 12.7M samples): heights off by more than 1 block in 0.0003% to
  0.006% of samples, biome id different in 0.05% (level 0, 1,201 of 2.3M) down to 0.01%.
- Fills at y=300 after `/tp`, 1,652 tiles, RTX 3070, `ds_far_fill.py` (levels 3+ present = coarse
  view):

  | path | coarse view | all tiles | 1% low | 0.1% low | p99 frame |
  |------|-------------|-----------|--------|----------|-----------|
  | CPU, 14 threads | 6.1 s | 30.3 s | 29 fps | 8 fps | 17.3 ms |
  | GPU (`g5-gpu`) | 3.0 s | 9.6 s | 25 fps | 7 fps | 20.0 ms |

  Lows are over the 30 s after the `/tp` (they include the chunk burst of the teleport, which is
  why both worst frames are 200-250 ms). GPU tiles are paced by frame time: the per-frame tile
  count (max 24) halves as soon as a frame is 25% + 1 ms longer than the quietest recent one.
  Only corner 0 of the interpolation lattice is evaluated (every ring sample is aligned),
  a 4x saving. First tries without pacing: 8 tiles/frame filled in 38 s under a concurrent
  build, 24 tiles/frame gave p99 40 ms before the corner trick.
- Left: coarse view is ~3 s, not 1 s (start two levels coarser and refine would get there);
  only the plain overworld multi-noise source exports (superflat, mod terrain, mod regions use
  the CPU path); GPU time per tile is not measured directly.
