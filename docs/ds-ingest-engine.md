# DS ingest: storage-id skip and Exact height search

## Storage-id skip (DS, octree_ingest.rs / pipeline.rs)
A loaded-chunk re-ingest compares each section's `SectionSnapshot::storage_id` with the previous snapshot of the
chunk (held in pipeline LOADED_PREV) and skips sections that are unchanged AND whose incoming open-sky mask equals
the last ingest's (open sky above a section decides the sky light of its air, so a roof change below-skips would be
stale). The memo (`LoadedMemo`: seq plus per-section open masks in/out) is dropped on evict, adopt, replace and
y-bounds change, and used only while the chunk is still owned by the Loaded source. Counters in frame_log.
Tests (octree_ingest): skip counts + parity with a full ingest, open-sky invalidation (roof removed: sections below are
rewritten though their storage is unchanged), mismatching base seq / shape change / missing ids rewrite everything.

## Exact height search (engine, sunrise-world generator.rs lod_grid)
Exact `lod_grid` (zoom cone, Extreme/High quality at low render distance, Surface stage) used to sweep the whole
noise height. For tiles narrower than 16 blocks it now samples a 64-block coarse lattice first and sweeps only up to
the highest coarse-solid sample + 2 coarse steps (or the picker's fluid bound + 64). Below stays full (caves kept).
Parity test `lod_grid_exact_top_search_matches_full_column` (ignored "daily", needs resources: set
`SUNRISE_TEST_RESOURCES`) compares against the full sweep on 4 seeds/widths: identical.
Measured (12x12 grid, one run, noisy): width 1 2.5 ms vs 3.1 ms; width 4 10.7 vs 12.9 ms; width 16 and 64 showed no gain
(coarse pass cost), so those keep the full sweep. Gain is about 20% on narrow tiles only.

## Open
- Thin features higher than 128 blocks above the highest coarse-solid sample would be missed in narrow Exact tiles
  (same caveat as Approximate); parity held on the 4 test cases. Decision for the user: keep, or revert for strict exactness.
- No in-game bench of the skip counters was run (no game run in this pass).
