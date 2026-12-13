# Distant Sunrises review (cleanroom, 2026-12-12)

Default mode: GPU-resident far ring (`octree_lod=false`), 12 levels, octree LOD inside vanilla's
loaded chunks. Measured with `tools/ds_far_fill.py --quick --frame-log --no-poll --shots 1,3
--watch 12` (seed 1234, /tp 100000 300 0). The summary leaves out frames inside a screenshot
(+0.2 s). Baseline: ring full 8.47 s, worst 173 ms, 1% low 31.3 fps, median 7.25 ms. Runs vary
by about ±10%.

Ranked by what the player sees or feels. Status: **fixed** (commit), **open**.

| # | Where | Problem | Cost | Fix | Check | Status |
|---|---|---|---|---|---|---|
| 1 | `shader_pack.rs:257` (pack prelude), `far_ring_gpu.rs:233` (ring pack floor) | Under a pack (Fluxxy) the sea inside vanilla's square goes dark and flat from high up. Fluxxy draws DH water with albedo 0 and alpha 1/255 plus reflections, so looking down you see the floor. The ring's floor is water colour ×0.5 at full sky; the LOD's floor is real sand/gravel at deep-water sky light. Debug colours: the LOD water does draw (forced to non-water it shows red); its `depthtex0` check is not the cause (with it removed, nothing changed). | OPEN issue 1 | Under packs, LOD faces below y 63 take the ring's floor colour and full sky. | `ds_shots --pack fluxxy --view 04-down-y600:600:80`: views-fluxxy (before), fluxxy-floor2 (after) | fixed 34dffdd |
| 2 | `ds_far_gen.csh:582` `ring_cell` | Canopy colour is the leaves' opaque-texel average (as bright as one leaf). Vanilla crowns read much darker (gaps, inner faces, AO). Under Fluxxy, forests came out lime like the grass next to them. | OPEN issues 2, 3 | Crowns ×0.60-0.76, varying per 4-block patch. | trees-fluxxy vs trees-dark-fluxxy, base vs standin `tp03000ms` | fixed 2c2d7f5 |
| 3 | `far_gen_gpu.rs:484` `GpuPace::next` | Grow ×1.25 / halve past the target, with GPU readings ~5 frames late: saw-toothed 1k-5k cells/frame (GPU 5-12 ms), averaging ~2.6k. | OPEN issue 4, GPU spikes | Damped proportional step: × sqrt(target share / ring share), clamped 0.5-1.25. Slow frames still halve. | ring full 8.47 → 6.88 s, worst 173 → 39 ms, 1% low 31.3 → 34.6 | fixed 37d153f |
| 4 | `far_ring_gpu.rs:25` | Ring stood in over vanilla's square for a guessed 6 s after a /tp: too long on a fast server, holes on a slow one. | holes / overdraw | Stand in until vanilla's disc is whole (`vanilla_loaded_radius_chunks`), then 1.5 s for meshing; capped at 30 s. | standin shots 1 s / 3 s: no gaps | fixed 6dee518 |
| 5 | `ds_far_gen.csh:339-380` FINDTOP, `:30` `float v[256]` | ~1 µs of GPU per ring cell. After a far /tp ~2.6k tiles (2.7M cells) are redone, so the fill is GPU-bound (hooks take 0.3 ms CPU median). The per-thread `v[256]` with dynamic indexing goes to scratch memory, and each FINDTOP step re-runs the density's whole dependency chain. | ring full ~7 s | Profile one dispatch. Candidates: a coarser first FINDTOP stride at spacing ≥ 4 then refine; biome at quart resolution shared by 4×4 cells on level 0-1; smaller `v` via node-index compaction. | ring_full_s and `g_gpu_us` per cell | open |
| 6 | `far_ring.rs:1153`, `:1173` | `missing_tiles` (sorts every level's missing tiles) runs twice per frame: once in `gpu_work_pending`, once in `take_gpu_jobs`. | ~0.1-0.3 ms render thread while filling | `take_gpu_jobs` returns whether work is left. | `hook_fargen_us` median | open |
| 7 | `far_ring.rs:995`, `:1714` `drawn_tiles` | HashSets of every level's tiles rebuilt each frame in `take_uploads`. | CPU per frame | Keep a per-level count/bitmap updated on tile write/clear. | `hook_fargen_us` | open |
| 8 | `pipeline.rs:3073` `client_tick`, `BAKES_PER_TICK` `:37` | Each new block state seen restarts a full atlas/model rebuild (4 MiB plus all model words) baked 64 per tick. After a /tp into new biomes this repeats. | `hook_tick_us` p99 4 ms, max 8 ms | Bake new states incrementally into the existing atlas; upload only the changed rows. | `hook_tick_us` p99 after tp | open |
| 9 | `lib.rs:512`, `:2680`, `:2708`, `:2741` | `DhConfig::read_from_host` is called several times per tick (parses host options). | small CPU | Read once per tick, pass it down. | — | open |
| 10 | `colors.rs:66` (`tint_source_for_block`), `canopy.rs` | Birch logs are white (texture average [216,215,210]) and pale_oak leaves are grey (as in vanilla). The near-LOD "white trees" in birch / pale-garden areas are vanilla colours, not a bug. pale_garden and grove have no stand-in canopy. | look | Add canopy kinds for pale_garden (pale_oak_leaves) and grove (spruce). | shots over those biomes | open |
| 11 | `ds_far_water.fsh:40` vs LOD water | No pack: a lighter band and a seam where the LOD's textured water meets the ring's flat water at vanilla's square edge (trees-corner shots). | look | Match the ring's water colour to the LOD water's mean (texture × tint × alpha), or fade over one chunk. | `09-corner-y160` | open |
| 12 | `mesh.rs` face light | Neighbours not yet written fall back to sky 15: section borders can show light seams until the neighbour arrives. | look | Remesh a border face when its neighbour lands (the dirty mark exists). | — | open |
| 13 | `tools/ds_far_fill.py` | Screenshots stall 70-280 ms. Worst frame and 1% low include them unless they're excluded. | measurement | Summary leaves out frames inside a screenshot (+0.2 s); ring-full comes from `g_ring_missing`. | — | fixed f2cfccb |

Not looked at in depth: octree selection (`lod_select.csh`, read: looks right), server-side
generation workers, shadow pass cost under packs.
