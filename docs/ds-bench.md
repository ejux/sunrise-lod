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

## Results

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

## Notes per row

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

### Re-measured on fixed builds (cmdgen pipeline running)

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

### GPU per pass (`gpud`, `gpud-fluxy`: `bitmask` build, gpu-passes detail, diagnostic only)

- No pack: world pass 2.11 ms (solid terrain 2.03), **0.8 fragments per pixel** over the whole world
  pass (vanilla + DS); the engine's own phase-2 pass 0.62 ms at 0.09 frag/px.
- Fluxy: DS's passes are `dh_terrain` 4.77 ms (p95 9.6), `dh_shadow` 0.80, `dh_water` 0.51, about
  6 ms. The rest of the ~25 ms that DS adds under Fluxy is in the pack's composite passes
  (composite1 12.1, composite2 8.5, composite3 5.3, ...), which do more work where far terrain now
  covers former sky. Not changeable from DS without drawing less terrain.
