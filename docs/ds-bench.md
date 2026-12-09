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

Rows:
- `old-lod`: the engine's former far terrain, `a6b0aee30304` (the PR's "Old LOD").
- `base`: PR #7186 head `f991388`, Distant Sunrises on.
- `trace`: `base` plus the fill-trace counters (14585b0); diagnostic, not an optimization.

## Notes per row

- `base` vs `old-lod`: frame P50 -24 %, GPU P50 -33 %, peak RSS -1.05 GB, t90 161 s vs 290 s, but
  out-flight P99 42.7 ms vs 16.1 ms (frame max 114 ms) and hold P99 18.2 ms vs 12.2 ms: the PR's 40 ms
  flight P99 is **not** fixed by the later commits. The fill reaches 90 % fast but never settles
  (geometry keeps growing slowly to the 600 s cap).
- `trace` vs `base`: frame and GPU times equal within noise, so the counters are free. Peak RSS
  differs by 1.2 GB between these two near-identical builds: RSS deltas below ~1.2 GB are noise on
  this machine. The trace found the P99 cause: see ds-log.md, "Baseline results and the flight P99".
