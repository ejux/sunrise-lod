# Distant Sunrises benchmark (branch `ds-perf`)

PR #7186's route, one cold game per run: fresh world (seed 1234, creative), RD 12, far terrain 128
chunks, 1280x720 window at 200 % scale (2560x1440 rendered), Vulkan, Immediate present, no shader pack
unless the run says so. Spawn fill watched from y=160 in creative flight; flights at 16 blocks/s,
y=160, pitch 0 (+2,000 blocks along +Z, then back); hold 30 s. Fill counter: far-terrain geometry
resident on the GPU (DS `arena_bytes`, old LOD `resident_quads`), each run against its own final
value; settle = no growth for 30 s (cap 600 s). GPU P50 is Sunrise's GPU frame timer.

Machine: Ryzen 9 5900HS (8C/16T), 16 GB, integrated Radeon, AMD driver 26.5.2.
Driver: `tools/ds_bench.py`; table: `tools/ds_bench_table.py`; raw replies and summaries in
`run/ds-bench/<label>/` (not committed). Procedure and decisions: [ds-log.md](ds-log.md).

## Desktop PC (from 2026-12-09)

i9-11900K (8C/16T), 32 GB, RTX 3070 (NVIDIA 621.47), Vulkan, Immediate present, monitor 1920x1080 at
100 %. Same route, world, settings and scripts as below; only the window differs. Compare these rows
with each other only, never with the laptop's.

- **720p**: the bench's default 1280x720 window, rendered at 1280x720 (no display scaling here).
  Kept for the CPU-side flight stutter; not used for GPU or Fluxy numbers.
- **1080p**: 1920x1080 borderless fullscreen (`--fullscreen --width 1920 --height 1080`), what
  Daniel plays at. Every row from here on, and every GPU and Fluxy measurement, is 1080p.

Resources: the installed dev build's prepared folder (`--resources`, passes this tree's
`sunrise-prepare --check`).

| Run | Res | Spawn fill first / t50 / t90 / settle (s) | Out-flight frame P50 / P99 (ms) | Back-flight frame P50 / P99 (ms) | Hold frame P50 / P99 (ms) | GPU P50 out / hold (ms) | Peak RSS |
|---|---|---|---|---|---|---|---|
| `old-lod-pc` | 720p | 0.1 / 23 / 141 / 203 s | 2.79 / 6.49 | 2.22 / 5.96 | 0.96 / 2.15 | 0.64 / 0.43 | 4,091 MB |
| `head-pc` | 720p | 0.1 / 79 / 115 / >600 s | 3.61 / 14.56 | 2.97 / 9.08 | 2.39 / 6.27 | 0.65 / 0.57 | 2,683 MB |
| `old-lod-1080` | 1080p | 0.1 / 24 / 143 / 205 s | 2.97 / 7.11 | 2.33 / 6.45 | 1.01 / 2.44 | 0.70 / 0.54 | 4,039 MB |
| `head-1080` | 1080p | 0.1 / 82 / 118 / >600 s | 3.71 / 14.49 | 3.09 / 8.91 | 2.46 / 6.50 | 0.88 / 0.56 | 2,623 MB |
| `framelog-1080` | 1080p | 0.0 / 80 / 117 / >600 s | 3.58 / 14.78 | 3.02 / 8.88 | 2.44 / 6.14 | 0.84 / 0.63 | 2,647 MB |
| `lockbudget-1080` | 1080p | 0.0 / 83 / 119 / >600 s | 3.58 / 12.58 | 2.99 / 8.35 | 2.36 / 6.62 | 0.85 / 0.55 | 2,665 MB |
| `upoff-1080` (*4K*) | 3840x2160 | 0.2 / 78 / 117 / >600 s | 2.97 / 13.71 | 2.51 / 8.14 | 1.93 / 5.62 | 1.32 / 1.08 | 2,689 MB |
| `upon-1080` (*4K*) | 3840x2160 | 0.1 / 82 / 120 / >600 s | 2.99 / 13.64 | 2.50 / 7.98 | 1.91 / 5.54 | 1.32 / 1.09 | 2,678 MB |
| `oldcov-1080` (*4K*) | 3840x2160 | 0.1 / 24 / 132 / 194 s | 2.23 / 6.03 | 1.68 / 5.10 | 0.86 / 1.79 | 0.96 / 0.83 | 4,126 MB |

Rows:
- `old-lod-pc`: the old far terrain, `a6b0aee30304`.
- `head-pc`: ds-perf HEAD 609f791 (= the laptop's `bitmask` build plus docs).
- `old-lod-1080`, `head-1080`: the same two builds at 1080p borderless. 1080p barely moves either
  (GPU P50 +0.06-0.3 ms); the out-flight P99 gap stays 2x (14.5 vs 7.1 ms).
- `framelog-1080`: `head-1080` plus the per-frame diagnostic log (`DS_FRAME_LOG`, see
  ds-stutter.md). Within noise of `head-1080`, so the instrumentation is cheap enough to leave in.
- `lockbudget-1080`: `framelog-1080` + legacy column ingest capped at 4 ms per tick with `rt.inner`
  taken per batch of at most ~1 ms, one hold per gen result in `drain_gen_results`, and the
  `PENDING_SECTIONS` guard no longer held across the upload loop. **Kept**: out-flight P99 12.58 vs
  14.78 ms (-15 %), back-flight 8.35 vs 8.88; hold P99 6.62 vs 6.14 (noise). Fill unchanged: t50
  82.6 vs 80.4 s, t90 118.6 vs 117.4 s, final geometry 42.35 vs 42.49 MB. Out-flight max frame 55.6
  vs 49.4 ms (single frames). Longest `rt.inner` hold 5.6 ms (was 42 ms). Single runs.
- `upoff-1080`, `upon-1080`, `oldcov-1080`: **ran at 3840x2160, not 1080p**, despite the labels. Borderless
  fullscreen takes the primary display's size, and the display setup changed between 09:28 and
  12:51 (afterwards Windows reported only a virtual 1280x720 `WinDisc` display, while the game got
  4K). They compare with each other only. `upoff` and `upon` are one binary (09be478's parent)
  with the partial node-table upload and the 1.5 ms upload cap switched off (`--env
  DS_UPLOAD_BUDGET_US=0 --env DS_NODE_UPLOAD=full`) and on: no difference, reverted. `oldcov` is
  the old LOD plus the chunk coverage fields (branch `oldlod-coverage` in `sunrise-oldlod`).
- Chunk coverage (in chunk columns, 16x16 blocks; `summary.json` `chunks`; same definitions for
  both, except DS counts resident sections and the old LOD drawn tiles):

  | | DS (`upoff`) | Old LOD (`oldcov`) |
  |---|---|---|
  | Ground with far terrain after the spawn fill, any detail | 55,808 | 54,891 (peak 71,147) |
  | ... at full detail (1-block cells) | 2,680 | 619 |
  | Columns newly at full detail per second: spawn fill | 4.5 | 4.0 |
  | ... out-flight (16 blocks/s) | 4.3 | 56.2 |
  | ... back-flight | 31.2 | 56.2 |
  | Ground with far terrain at the end of the out-flight, any detail | 28,288 | 55,019 |
  | ... at full detail | 248 | 619 |

  DS's fill counts are over its 600 s fill (it never settles); the old LOD's over 224 s.
- `head-pc` vs `old-lod-pc` (720p): the laptop's picture holds on this machine. Out-flight P99 is
  2.2x the old LOD's (14.6 vs 6.5 ms, max frame 220 ms vs 20 ms); P50s are within ~1 ms; DS uses
  1.4 GB less memory and reaches t90 sooner, but still never settles within 600 s.

## Laptop results (Ryzen 9 5900HS, integrated Radeon)

### Results

| Run | Spawn fill first / t50 / t90 / settle (s) | Out-flight frame P50 / P99 (ms) | Back-flight frame P50 / P99 (ms) | Hold frame P50 / P99 (ms) | GPU P50 out / hold (ms) | Peak RSS |
|---|---|---|---|---|---|---|
| `old-lod` | 0.1 / 51 / 290 / 479 s | 9.44 / 16.06 | 11.87 / 21.34 | 9.02 / 12.21 | 7.56 / 7.35 | 5,560 MB |
| `base` | 0.2 / 79 / 161 / >600 s | 7.13 / 42.65 | 7.63 / 24.38 | 6.33 / 18.21 | 5.08 / 5.78 | 4,511 MB |
| `trace` | 0.2 / 79 / 227 / >600 s | 7.13 / 41.66 | 7.85 / 24.89 | 6.71 / 18.62 | 5.06 / 5.93 | 3,272 MB |
| ~~`count`~~ (invalid) | 0.2 / 72 / 184 / >600 s | 5.70 / 32.96 | 5.57 / 20.56 | 4.89 / 15.76 | 3.66 / 3.03 | 3,215 MB |
| ~~`memo`~~ (invalid) | 0.1 / 72 / 238 / >600 s | 5.92 / 37.36 | 5.67 / 23.67 | 4.73 / 15.98 | 3.64 / 2.87 | 3,210 MB |
| ~~`count-r2`~~ (invalid) | 0.3 / 66 / 230 / >600 s | 5.75 / 35.28 | 5.63 / 22.57 | 4.79 / 15.05 | 3.56 / 2.82 | 3,125 MB |
| ~~`srvfix`~~ (invalid) | 0.3 / 94 / 397 / >600 s | 6.22 / 45.69 | 5.96 / 22.65 | 4.60 / 10.89 | 3.62 / 2.87 | 3,169 MB |
| ~~`srvfix-r2`~~ (invalid) | 0.1 / 124 / 496 / >600 s | 6.13 / 45.83 | 6.03 / 22.99 | 4.83 / 11.72 | 3.66 / 2.88 | 3,107 MB |
| ~~`mesh`~~ (invalid) | 0.4 / 95 / 184 / >600 s | 5.77 / 35.71 | 5.50 / 19.91 | 4.22 / 12.64 | 3.70 / 2.84 | 3,234 MB |
| ~~`n2f`~~ (invalid) | 0.2 / 91 / 199 / >600 s | 5.67 / 35.94 | 5.54 / 24.61 | 4.38 / 12.89 | 3.49 / 2.69 | 3,167 MB |
| ~~`budget`~~ (invalid) | 0.1 / 98 / 193 / >600 s | 5.96 / 34.20 | 5.89 / 23.54 | 4.79 / 13.97 | 3.57 / 2.83 | 3,172 MB |
| `fix` | 0.3 / 96 / 192 / >600 s | 9.21 / 47.11 | 8.99 / 27.26 | 11.22 / 20.55 | 7.28 / 9.01 | 3,292 MB |
| `fixnocount` | 0.2 / 93 / 207 / >600 s | 10.07 / 50.47 | 9.84 / 28.20 | 7.17 / 19.07 | 8.34 / 5.97 | 3,247 MB |
| `fixnon2f` | 0.2 / 92 / 197 / >600 s | 8.93 / 44.50 | 8.40 / 26.99 | 6.23 / 15.45 | 6.96 / 4.87 | 3,225 MB |
| `rev` | 0.2 / 96 / 190 / >600 s | 8.75 / 44.59 | 8.08 / 25.71 | 5.91 / 16.07 | 6.98 / 4.74 | 3,230 MB |
| `srv2` | 0.2 / 92 / 212 / >600 s | 9.15 / 62.72 | 8.43 / 27.83 | 6.16 / 14.30 | 6.96 / 4.78 | 3,339 MB |
| `rev-fluxy` | 0.1 / 106 / 186 / >600 s | 72.90 / 124.93 | 76.96 / 102.83 | 74.11 / 82.66 | 67.33 / 69.53 | 4,532 MB |
| `shadow-fluxy` | 0.2 / 106 / 181 / >600 s | 76.47 / 129.46 | 77.56 / 103.26 | 73.08 / 86.27 | 70.18 / 68.73 | 4,553 MB |
| `bitmask` | 0.3 / 95 / 192 / >600 s | 8.81 / 44.28 | 8.20 / 25.53 | 6.60 / 16.34 | 7.00 / 4.98 | 3,158 MB |
| `nods-fluxy` | – / – / – / >600 s | 45.99 / 63.87 | 45.92 / 60.99 | 44.42 / 47.57 | 41.88 / 40.64 | 3,501 MB |

Rows:
- `old-lod`: the engine's former far terrain, `a6b0aee30304` (the PR's "Old LOD").
- `base`: PR #7186 head `f991388`, Distant Sunrises on.
- `count`: + count-driven indirect draws (569480e), kept.
- `memo`: `count` + covered-leaf memo (ea4bcc9, 46302b3), **reverted** (58e3a27, 83b313f).
- `count-r2`: `count` again (noise check).
- `srvfix`, `srvfix-r2`: + cheaper chunk premap and palette-only disk remap (f083959), **reverted** (9382150).
- `mesh`: `count` + palette mesher with uniform fast path (0ed9ebc) + mip early exit (06cdc58), kept.
- `n2f`: `mesh` + near-to-far compact opaque order (551604e), kept (marginal).
- `budget`: `n2f` + 1 MiB per-tick arena upload budget, **not kept** (never committed; its timers were).
- `trace`: `base` plus the fill-trace counters (14585b0); diagnostic, not an optimization.

**Rows marked invalid**: from `count` (569480e) to 6949da5 the game refused DS's command-generation
pipeline (the layout declared `RenderQueue` read-only, the shader writes it), so the GPU traversal and
command generation never ran (`compute_dispatches=0`) and the far terrain drew from stale or empty
command buffers. Their frame and GPU times don't measure the changes they name; the decisions taken
on them are re-made on the `fix*` rows below. The notes under each are kept for the record.

### Notes per row (laptop)

- `base` vs `old-lod`: frame P50 -24 %, GPU P50 -33 %, peak RSS -1.05 GB, t90 161 s vs 290 s, but
  out-flight P99 42.7 ms vs 16.1 ms (frame max 114 ms) and hold P99 18.2 ms vs 12.2 ms: the PR's 40 ms
  flight P99 is **not** fixed by the later commits. The fill reaches 90 % fast but never settles
  (geometry keeps growing slowly to the 600 s cap).
- `trace` vs `base`: frame and GPU times equal within noise, so the counters are free. Peak RSS
  differs by 1.2 GB between these two near-identical builds: RSS deltas below ~1.2 GB are noise on
  this machine. The trace found the P99 cause: see ds-log.md, "Baseline results and the flight P99".
- `count` vs `trace`: GPU P50 -28 % flying (5.06 -> 3.66 ms) and -49 % holding (5.93 -> 3.03 ms),
  frame P50 -20 %, every P99 lower. The draws stop walking 7 empty-or-not slots per section id up to the
  high-water mark. Fill t90 184 s vs 161-227 s across base/trace: noise (a test build overlapped
  this run's fill). Kept.
- `memo` vs `count`: covered-leaf evaluations 2,394,182 -> 699 and fill scan time 11.2 s -> 0.9 s,
  but no table number improves (out P99 37.4 vs 33.0 ms, server tick 40.1 vs 40.2 ms). Reverted by
  the "revert what doesn't improve the numbers" rule.
- `srvfix` vs `count` (two runs each): DS's server-thread cost fell from ~28 to ~11 ms per tick and the
  fill reached 15-20 % more geometry, but out-flight P99 rose to 45.7/45.8 ms (from 33.0/35.3) and t90
  to 397/496 s (from 184/230); only hold P99 improved (10.9/11.7 vs 15.8/15.1). Net worse: reverted.
  Faster ingest makes the flight worse, so the stalls scale with how much far terrain lands per second.
  Run-to-run noise on this machine: out P99 +-2 ms, t90 +-50 s, RSS +-1.2 GB.
- `mesh` vs `count`/`count-r2`: hold P99 12.6 vs 15.8/15.1 ms, back P99 19.9 vs 20.6/22.6 ms, out
  P99 and t90 unchanged; the mesher itself is 3.75x faster (2,002 -> 534 us per section, release
  microbench `mesher_timing`). Kept.
- `n2f` vs `mesh`: GPU P50 3.70 -> 3.49 ms flying and 2.84 -> 2.69 ms holding (-5 to -6 %, both
  phases, against +-0.1 ms GPU noise); frame P99s within noise (back P99 +4.7 ms, inside its swing
  between identical runs). Kept as a marginal GPU win.
- `budget` vs `n2f`: all within noise (out P99 34.2 vs 35.9, hold P99 14.0 vs 12.9, P50 +0.3 ms).
  Dropped. Its client timers show the arena upload at 0.3 ms and the node-tree/metadata flush at
  2.5 ms per tick (max 6.1 ms): not the flight stalls.

#### Re-measured on fixed builds (cmdgen pipeline running)

- `fix`: HEAD after 6949da5 (count draws, palette mesher, mip early exit, near-to-far).
- `fixnocount`: `fix` with count-driven draws forced off. Count draws **kept**: flight P50 9.21 vs
  10.07, out P99 47.1 vs 50.5, flight GPU 7.28 vs 8.34 ms.
- `fixnon2f`: `fix` without the back-to-front read. Near-to-far **reverted** (3c2bb42): holding
  11.22 ms P50 / 9.01 ms GPU with it, 6.23 / 4.87 without.
- Why every fixed row is slower than `base`: `base`'s per-voxel mesher finished only ~690 sections in
  the 10-minute run (8 MB of quads); from the palette mesher on, ~4,400 sections (42 MB) are meshed
  and drawn. The far terrain is ~6x more complete, so frame and GPU times measure more work. The
  `DS_MESH_ORACLE=1` in-game check (82a983c) found no mesh difference between the two meshers.
- `rev`: HEAD after the near-to-far revert (3c2bb42). Matches `fixnon2f` within noise.
- `srv2`: `rev` + the premap biome-String dedup and `map_palette` (f083959) re-applied. **Not kept**:
  out P99 62.7 vs 44.6 ms, P50s slightly worse. Faster server ingest still hurts flight, as before
  the pipeline fix. The per-quart biome String allocation stays (listed as open).
- `rev-fluxy`: `rev` under Fluxy (dh_ programs, 2048 shadow map over 112 blocks).
- `shadow-fluxy`: + the separate shadow traversal (DS's shadow casters culled to the pack's shadow
  box, own count-driven command buffer). **Not kept** (parked on local branch `ds-shadow-traversal`):
  flight P50 76.5 vs 72.9, GPU 70.2 vs 67.3 ms. Cascades don't apply: the pack owns its one map.
- `bitmask`: `rev` + bitmask greedy merge (1302d60). Table within noise of `rev` (the fill is no
  longer mesh-bound); mesh CPU per section 30% lower in `mesher_timing`, identical quads. Kept on
  that (see ds-log). Its GPU columns differ from `rev` by up to 0.24 ms with byte-identical geometry,
  so GPU noise here is more like +-0.3 ms than +-0.1.
- `nods-fluxy`: Fluxy with DS off (vanilla terrain only). GPU 41.9 ms P50 flying. DS under Fluxy
  (`rev-fluxy`) adds ~25 ms of GPU per frame, against ~2 ms without a pack. Being broken down per
  pass (`gpud-fluxy`).

#### GPU per pass (`gpud`, `gpud-fluxy`: `bitmask` build, gpu-passes detail, diagnostic only)

- No pack: world pass 2.11 ms (solid terrain 2.03), **0.8 fragments per pixel** over the whole world
  pass (vanilla + DS); the engine's own phase-2 pass 0.62 ms at 0.09 frag/px.
- Fluxy: DS's passes are `dh_terrain` 4.77 ms (p95 9.6), `dh_shadow` 0.80, `dh_water` 0.51, about
  6 ms. The rest of the ~25 ms that DS adds under Fluxy is in the pack's composite passes
  (composite1 12.1, composite2 8.5, composite3 5.3, ...), which do more work where far terrain now
  covers former sky. Not changeable from DS without drawing less terrain.

## Step 0: fair baseline, DS vs the old LOD (2026-12-09, night)

Same route as every bench: fly 2,000 blocks out at 16 blocks/s and back, then hold. Both seeds start a
new world. Seed 1234 is the usual route; 4321 is an unvisited one. DS is on Balanced (5 generation
workers, 3 meshers on 16 threads), commit `1621b2ab4e` plus this instrumentation. The old LOD is
`sunrise-oldlod` branch `oldlod-coverage` plus the same counters. All runs are at 4K, because the
display is stuck there.

How each number is measured, identically for both:
- **New far columns/s.** The rise per second of the number of distinct chunk columns beyond the
  vanilla render distance (Chebyshev, from the player) that were ever drawn at any detail, or at
  full detail. A column that is already counted doesn't count again, whatever its tiles do.
  - DS counts sections resident in the GPU arena (`g_far_new_*`, sampled at 4 Hz).
  - The old LOD counts tiles with their GPU job shown (`status.lod.far_new_*`, polled at 1 Hz).
- **Latency, chunk to screen.** For each column first drawn at full detail beyond the render
  distance: from its full-detail data reaching the far-terrain system to the first upload of its
  section (DS), or to its tile being shown (old LOD).
  - DS's "data" is a generated, saved or loaded chunk.
  - The old LOD's is a level-0 sample, an applied vanilla chunk or a kept tile coming back.
- **RAM per column.** Peak RSS minus the DS-off run on the same seed, divided by the most chunk
  columns resident at any detail.

| | DS 1234 | old 1234 | DS 4321 | old 4321 |
|---|---|---|---|---|
| New far columns/s, out, any detail | **257** | 232 | **299** | 282 |
| New far columns/s, out, full detail | 28.5 | **36.6** | 29.1 | **35.5** |
| New far columns/s, spawn fill, any / full | 91 / 3.4 | 330 / 2.4 | 90 / 3.1 | 332 / 1.8 |
| Latency, out, p50 / p90 / p99, s | 5.5 / 17.3 / 38.8 | **0.70 / 1.27 / 1.66** | 4.3 / 15.3 / 25.4 | **0.54 / 0.89** / 236 |
| Latency, spawn fill, p50 / p90, s | 0.16 / 4.7 | 0.15 / 0.55 | 0.16 / 12.8 | 0.41 / 0.64 |
| Peak RSS (DS off: 1,964 / 1,881 MB) | 2,696 MB | 4,084 MB | 2,669 MB | 3,982 MB |
| RAM per resident column (any detail) | **11.2 KB** (732 MB / 65.4k) | 31.7 KB (2,120 MB / 66.9k) | **12.2 KB** | 31.4 KB |
| Frame P99 out / back / hold, ms | 13.8 / 10.0 / 5.4 | **6.6 / 5.2 / 1.9** | 12.0 / 7.0 / 3.6 | **5.7 / 4.7 / 1.8** |
| (DS off: P99 out / back / hold, ms) | 2.0 / 1.6 / 1.2 | | 1.8 / 1.4 / 1.3 | |

What changes from the earlier comparison:
- **Earlier full-detail figures were mostly churn.** The old LOD's "56 full-detail columns/s"
  counted tiles flipping between level 0 and 1. Counted once per column it is 36/s, 1.25x DS's 29/s.
- **At any detail DS already fills as fast** (257-299 vs 232-282/s in flight). The old LOD fills
  the spawn area 3.6x faster (330 vs 90/s).
- **Latency is DS's biggest gap.** DS takes a median 4-5 s and a p90 of 15-17 s from chunk data to
  screen in flight; the old LOD takes 0.5-0.7 s. On the way back DS is still drawing columns whose
  data arrived during the outbound flight, with a p90 of over 120 s. It's a queue, not a cost. The
  old LOD's 236 s p99 on 4321 is a similar handful of stragglers.
- **DS uses a third of the RAM per column** (11-12 KB vs 31-32 KB).
- **DS's frame P99 is 2x the old LOD's** at 4K (12-14 vs 6-7 ms out). That's the bar for "no worse
  than now", and it's worth closing on its own.

Targets from Daniel's plan, against this baseline:
- **Fill:** at least 2x the old LOD in flight, i.e. above 70 new full-detail columns/s, and above
  460-560 per second at any detail.
- **RAM:** below 11 KB per column.
- **P99:** no worse than 13.8 / 12.0 ms out.
