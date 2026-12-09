# Distant Sunrises perf work: handoff (updated 2026-12-09, desktop)

Branch `ds-perf` (local only, never pushed), from PR #7186 head `f991388`. Full numbers are in
`docs/ds-bench.md`, and every decision with its reasons is in `docs/ds-log.md`. This file is the
summary and the to-do list.

## Current state (desktop PC, 2026-12-09)

- Moved to the desktop (i9-11900K, 32 GB, RTX 3070, monitor 1920x1080). Laptop numbers don't
  compare with it; everything below the "Laptop" heading in ds-bench.md is laptop-only.
- All 210 `distantsunrises` lib tests pass (1 ignored: `mesher_timing`).
- Flight stutter: cause found and half fixed. The server thread held DS's `rt.inner` mutex for up to
  42 ms in `ingest_chunk_snapshots` while the render thread needed it every frame. Legacy ingest is
  now budgeted and locked per batch: out-flight P99 14.78 -> 12.58 ms at 1080p, fill unchanged. The
  old LOD is at 7.1 ms. Audit, evidence and verdicts: `docs/ds-stutter.md`.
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
| `lockbudget-1080` (**current HEAD**) | 0.0 / 83 / 119 / >600 s | 3.58 / 12.58 | 2.99 / 8.35 | 2.36 / 6.62 | 0.85 / 0.55 | 2,665 MB |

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

1. **Rest of the flight P99** (12.6 ms vs 7.1 ms for the old LOD at 1080p). Render-thread lock waits
   now explain only 14-16 % of the spike frames' excess. Spike frames carry 5-10x the upload bytes,
   so next: the client tick's upload and node-tree flush on the render thread (`try_upload_pending`,
   `GpuArena::flush` rebuilds and rewrites the whole node tree after any change). Budget the upload
   per frame or make the node-tree update incremental, measure with `--frame-log`.
   - Then check the backlog: `legacy_backlog` / `legacy_backlog_max` columns (max length, back to 0
     during the hold?). Not measured yet.
   - Remaining small holds: `propagate_up` under one hold (`lib.rs:836`, a few 2-5 ms holds).
   - Skipped for now (engine, Daniel's call): `host.on(MOD_ID)` reads the mods overrides file and
     re-resolves dependencies on every call (ds-stutter.md #5).
2. **Retry the biome String fix** (f083959, reverted twice because faster ingest made the flight
   worse). With ingest no longer holding `rt.inner` unbounded, it may now help; measure at 1080p.
3. **Fluxy's GPU cost**, at 1080p only: `ds_bench.py --mode none --pack <fluxy> --gpu-detail` vs DS
   on, composite times per pass. Options on DS's side as listed in ds-log.md.
4. **Finish the visual checks** at 1080p borderless (`ds_fluxy.py --fullscreen --width 1920
   --height 1080 --resources <dev res>`): `nodh`, `oit`, then review all screenshots; the two
   `/ds status` oddities (`drawn` unchanged by the flight; `drawn` > `arena_sections` after F3+T).
5. Then `docs/DS_DONE.md` (before/after table + open items).
6. Housekeeping: revert commits 83b313f, 58e3a27, 9382150 lack the Co-Authored-By trailer;
   `cargo fmt` differences in `fill_trace.rs`, `mesh.rs`, `octree_ingest.rs` from earlier commits;
   an `unused_assignments` warning in `mesh.rs:285` (bitmask mesher).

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
