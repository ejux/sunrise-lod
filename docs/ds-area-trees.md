# DS area trees: detail-0 tree chunks as one generate_area

## Design
- Engine: `DetachedChunkGenerator::generate_area(origin, size, stage)` (mod-vocab trait, gameplay native impl,
  `VanillaTerrain::detached_area` in sunrise-sim). It generates the area plus a 2-chunk ring of protos once, decorates the
  area chunks from their shared neighbourhood (the streamer's own steps), then finishes and lights. Every window chunk is
  generated once; the old `detached_chunk` path generated 9 protos per kept chunk and decorated only the centre of its 3x3,
  so trees whose trunk is in a neighbour chunk were missing at chunk borders.
- DS (gen_worker.rs): a detail-0 job reads saved chunks first, then generates the bounding rectangle of the unsaved ones with
  one `generate_area` call (`area_bounds`); saved chunks inside the rectangle keep their saved data. Counters
  `gen_area_chunks` / `gen_area_window` give chunks generated per kept chunk (frame_log). An Err falls back to column sampling.

## Parity (sunrise-sim `vanillagen/detached_area_tests.rs`, ignored "daily", set SUNRISE_TEST_RESOURCES)
Area 4x4 at chunk (-480,160), seed 12345 (a forest, found by scanning origins; origin 0,0 has no trees at borders).
- `detached_area_matches_the_streamer_steps_across_chunk_borders`: blocks, biomes and light of every area chunk equal the
  streamer's proto/decorate_with_outer/finish steps, at Features and Light stage. The per-chunk path misses 19 tree blocks
  in inner chunks and 20 in edge chunks that the area has.
- `detached_area_against_a_wider_streamer_window`: against a streamer that decorated 3 rings out first: 0 differing blocks.
- `detached_area_generates_each_window_chunk_once`: proto count = area + ring, once.
Fixed a bug in the reference helper (it consumed protos it still needed for neighbour light views).

## Tests
DS lib 246 pass; mod-vocab lib 605 pass; sunrise-sim detached_area 3 pass; gameplay native_detached 3 pass (ignored "daily", with resources).

## Open
- No in-game shots or fill-time bench with the switch (not run). Expected: fewer generated chunks per kept chunk
  (window (w+4)(h+4) vs 9 per chunk) but larger single jobs; check stutter on a bench before merging.
- The area's decorate order is the streamer's (x outer, z inner); a streamer that decorates a wider window first can still
  differ, here 0 blocks measured.
