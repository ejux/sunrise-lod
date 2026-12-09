# Distant Sunrises perf work: handoff (2026-12-09)

Branch `ds-perf` (local only, never pushed), from PR #7186 head `f991388`. Full numbers are in
`docs/ds-bench.md`, and every decision with its reasons is in `docs/ds-log.md`. This file is the
summary and the to-do list.

## Current state

- All 208 `distantsunrises` lib tests pass (1 ignored: the `mesher_timing` microbench).
- The Fluxy checks are **half done**. `nopack` and `fluxy` ran; `nodh` and `oit` were stopped before they ran.
  Nobody has looked at the screenshots yet.
- `lod-design.md` items: every one has been attempted or measured to its ceiling, except that Hi-Z was
  stopped at the ceiling measurement (see the table).
- `docs/DS_DONE.md` doesn't exist. The Stop hook (`.claude/hooks/keep_going.py`) keeps the session
  going until it does, and it still says "Daniel is asleep". Remove the hook or edit its message
  before working interactively.
- Local side branch `ds-shadow-traversal`: the parked shadow traversal (one commit on top of
  `3c2bb42`).

## Results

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

1. **Flight P99 stutter** (44 ms vs 16 ms on the old LOD).
   - What's known: the slow frames are *waiting* time in `pr_frame` / `r_draw_lists` on the render thread
     (26–28 ms wall, little CPU), and they scale with how fast far terrain arrives.
   - What's ruled out: DS's server work is on the server thread, and DS's client work is ~3 ms per tick
     (`c_upload` 0.3, `c_flush` 2.5, max 6.1). Faster ingest makes the stalls worse (`srvfix`, `srv2`).
   - Next: find what the render thread waits on. Split spans inside `pr_frame` / `r_draw_lists`
     (engine side: ask first, the SDK and engine crates are off limits), or profile on Linux, where the
     stack sampler exists, with `ds_bench.py --profile`. Suspects: the arena buffer growth or copies, the
     full node-tree rewrite after every upload (`nodes_dirty`), and GPU-queue waits behind uploads.
2. **Fluxy's ~19 ms.** DS adds ~25 ms of GPU under Fluxy. DS's own passes are ~6 ms (`dh_terrain` 4.8,
   `dh_shadow` 0.8, `dh_water` 0.5); the rest is Fluxy's composites (composite1 12.1, composite2 8.5,
   composite3 5.3 ms, …) doing more work where far terrain replaced sky.
   - Measure first: run `ds_bench.py --mode none --pack <fluxy> --gpu-detail` and compare composite
     times per pass against `gpud-fluxy`. Fluxy without DS hasn't been captured per pass yet.
   - Options on DS's side (never edit the pack): a shorter DS radius under packs; fill `dhFarPlane` /
     `dhRenderDistance` so the pack's raymarches end earlier; check whether `dh_shadow` should draw only
     the shadow box (the parked branch did, without gain).
3. **Finish the visual checks.**
   - Run `nodh` and `oit`.
   - Review the 10 screenshots of all four setups for seams, far terrain vanishing, LOD over vanilla,
     shadows and water, and after resize and F3+T.
   - Look into the two status oddities above.
   - Fix problems on DS's side.
4. Then write `docs/DS_DONE.md` (before/after table + open items) to release the Stop hook.
5. Housekeeping: the revert commits 83b313f, 58e3a27, 9382150 lack the Co-Authored-By trailer.

## How to run the tools

Prerequisites (Git Bash, from the repo root):

```sh
# game resources (private, never commit): needs a JDK and a Minecraft install
cargo run --release -p sunrise-prepare -- --output run/res-fresh
# the control client both scripts use (their default path is run/native-g0/sunrise-ctl.exe)
cargo build --profile fast -p sunrise-client --bin sunrise-ctl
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
