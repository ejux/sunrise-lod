# Clean-room rebuild progress

Branch `cleanroom`. Spec: `docs/cleanroom-spec.md`.

## Done
- `octree.rs`: `Face` (vanilla Direction order), `Voxel` (u64: light 0..8, biome 8..20, block 20..44;
  ids clamped), `OctreeSectionPos::key` (x/z 21-bit, y 8-bit, detail at bit 60), `mip_voxels`.
- `network.rs`: `pos_to_wire` / `pos_from_wire` (key + range check), `OCTREE_SYNC_VERSION` "2".
  `PROTOCOL_VERSION` stays 1: the kept test `request_roundtrips_*` pins the header bytes to protocol 1;
  the channel version bump refuses old peers.
- `mesh.rs`: `PackedQuad` (8 bytes), `MAX_QUAD_EXTENT` 16 (kept `y0_section_*` test expects 4 quads
  per face), `slice_voxel` / `tangent_extent`. Kept reference mesher had `*m = 0` / `key == 0` on a
  tuple (did not compile): changed to `Default::default()`.
- `bakery.rs`: 8×8 face texels sampled from projected quads, per-texel tint (alpha 254) for
  partially tinted faces, deduplicated models and atlas tiles; `ModelLookup` for plain fns (kept
  tests use them); `BakeRequest::mc_entity` is `Option<i32>` (kept call site).
- `pipeline.rs`: `model_words` (21 words: 3 per face + flags, mc_entity, constant tint).
- `gpu_arena.rs`: block allocator (64-quad blocks, best fit, coalescing), slots, owners table,
  per-node kinds (Descend / Refinable / Leaf / Hidden), records name own + ancestor nodes.
  A node resolves when out of bounds, empty, uploaded complete, or all children resolve.

- Shaders: `core/lod_quad{,_translucent}.vsh/.fsh` (bodies in `include/lod_quad_{blocks,geom,vert,frag}.glsl`;
  the geom include is define-free and shared with the pack prelude), `compute/lod_{reset,select,scan,scatter,place}.csh`
  (counting sort in 4096 distance buckets, ranked by slot within a bucket), `compute/lod_ssao.csh`,
  `core/lod_ssao_apply.vsh/.fsh`.
- `render_bridge.rs`: `quad_layout`, `quad_params_bytes` (144 B), `select_layout` / `select_params_bytes` (128 B),
  three quad pipelines (stencil from `LOD_STENCIL_MASK`), five compute pipelines, the `distantsunrises:octree`
  compute pass, opaque / translucent / pack-shadow indirect draws. `lod_scatter` / `lod_place` do not bind `Ctrl`
  (it is their indirect argument buffer); scan copies the item count to `Hist[8192]`.
- `shader_pack.rs`: `PACK_VERTEX_PRELUDE_BODY` (concat! of bindings + geom include + init fn).
- `cargo test --lib`: 278 pass, 2 ignored.

## In game (seed 1234, `tools/ds_far_fill.py --quick`, `tools/ds_shots.py`; resources from the local
Minecraft 26.3 install via `sunrise-prepare` into `.local/`, ctl built here)
- All octree pipelines compile; `/ds status` shows `compute_dispatches=6` (reset, select, scan, scatter,
  place, ssao), no refused pipelines, no shader errors in the log.
- Distant octree generation is off by design in the default mode: `octree_lod` defaults to false, so
  `DhConfig::with_lod_source` makes the GPU far ring the distant source and clears
  `distant_generation`. With `--ds-setting octree_lod=true` the octree generates and draws the middle
  distance with real geometry (checked in a shot). Default mode: octree only near loaded chunks.
- Far ring: `/ds status` counted coarse tiles under written finer tiles as missing (they are never
  sampled), so `far_tiles` stuck at 2754/2992; now counted as held, reads 2992/2992.
- Frames (quick runs, 1280x720, noisy run to run): DS off worst 178 ms / 1% low 22 fps; DS on worst
  219-287 ms / 1% low 14-18 fps after the tp; median 7.4 ms either way. The worst frames fall on the
  same moments with DS off (world start, the tp, ~4.5 s), so they are engine hitches. The far ring's
  GPU pacer started at 16k cells with readings ~5 frames late, giving 25k-cell 60-70 ms GPU frames at
  every fill start; it now starts at 2k. ds-perf's 83 ms / 26.8 fps can't be reproduced here (no
  ds-perf build in this worktree), so compare against DS-off runs.
- Visual fixes:
  - haze: far-ring fog no longer gated to the outer part of its ~100k-block range; `FOG_DENSITY`
    1/12000 for ring and LOD;
  - far ring is a smooth surface: top corners average the four cells' heights and same-kind colours,
    slope lighting against flat ground, rock on steep tops, walls only as skirts next to hidden cells
    (GPU median 2.5 -> 3.1 ms);
  - LOD vanilla mask keeps vertical reach (no chunk-stepped hole under a high camera);
  - LOD faces under the sea lose a sky level per block of water.
- Far ring look (after the user's Fluxxy test: smooth surface read as low-poly and blurry): back to one
  box per cell, heights in whole blocks, textured per block from a small texture of vanilla sprites
  (`far_ring_gpu::TEXTURE`, kind in sample flag bits 4..7 from the generator LUT's top byte); tops
  and leaves take texture detail over the cell colour, walls the side block's own colours; both fade
  to flat colour below a texel per pixel. Not textured under a shader pack yet (pack prelude path).
- Octree selection deviates from spec section 11's handoff rule: a leaf (child missing) refines near
  the camera like any node; gaps show the far ring (drawn under the LOD everywhere). Without this,
  partial coarse mips drew as 8-16 block boxes next to vanilla.
- Water (after the user's test: three water looks, dark square from above): far ring water is
  baked as vanilla shows it (water texture alpha 180/255 over a floor losing one sky level per
  block, vanilla's brightness curve; `ds_far_gen.csh` and `far_ring::color_sample`). Measured from
  400 up: loaded area (34,60,113) with the ring off, ring water (34,60,115). One water layer only:
  ring water tops touching `vanilla_far_blocks`' square sink 128 blocks (under any sea floor, so
  they still fill chunks whose floor is not drawn yet; dropping them showed the void), the octree's translucent pass drops
  water tops past it (QuadParams misc.w) when the GPU ring draws. A thin dark line remains at the
  boundary (the outer chunks' sea-floor sides). Under shader packs the pack shades vanilla water
  its own way; no match attempted.
- Far ring textures under shader packs: not possible through the pack API (fragment prelude can
  only discard; pack programs read one colour per vertex).
- Far ring terrain matches the real world (user: "fly to it and a different chunk loads").
  Measured with `DS_FAR_ACCURACY=1` (far_ring::report_accuracy: estimate vs `sample_column_grid`
  Exact, 32x32 blocks at 5 places to x=100k): vanilla's preliminary surface was 10-15 blocks
  under the real one everywhere (8-block snap, no jaggedness or 3D noise), drowning coastlines;
  GPU precision was not the cause (same error at 0,0 and 100k). Now the engine's
  `far_surface_sampler` (generator.rs) searches `<preset>/sloped_cheese` (the terrain density
  before caves, compiled from the registry beside the router's `final_density` reference) down
  from preliminary+48 on the 8-block lattice, refined to the zero crossing (FINDTOP word 6, in
  surface.rs, export_eval.rs and ds_far_gen.csh). Exporter gained smeared Perlin (legacy blended
  noise; ratio of Y scale to smear in f64 so whole fudge steps stay whole) and a structure-free
  beardifier (0). Result: mean -0.1..+0.1 (1.8 at spawn), mean |d| 0.5-0.7 (2.3 at spawn), biome
  96-100% (was 38% at 1000,1000). GPU vs CPU (`DS_FAR_GEN_VERIFY`, octree_lod tile path): 3-8 of
  ~1M heights per level off by more than a block. Program 234 nodes; shader `v[]` raised to 256
  and the mod refuses larger programs (CPU fallback). Frames no worse (worst 219 ms, 1% low
  16.7 fps after tp); ring full in <10 s. Dropped accuracy: cave mouths, overhangs, horizontal
  cell interpolation, the top slide above y ~240 (peaks there may stand slightly high). Shots:
  run/shots/2026-12-12/flyto-before-cr16, flyto-after-cr21 (`ds_shots --view name:y:pitch:dz`).
- OPEN (user, after playing cr34 under Fluxxy, screenshots in run/ds-play-cr10/screenshots
  21.39-21.48): "LOD quality significantly better while having better performance".
  1. Water disappears below you past a height. Seen under Fluxxy at 500-2000 up: inside
     vanilla's square the water below reads dark and flat, outside the ring's water is the
     pack's. Without a pack at 500 up the square is single water already (cr34-high), so the
     near water exists there. Ruled out: Fluxxy's DH overdraw discard (DH_translucent.fsh:305,
     spherical `length(playerPos) < far-64`, not hit 400+ blocks below). Tried making the
     ring's water skip vanilla's square only within vanilla's vertical reach (as the floor's
     over_vanilla): doubled the water without a pack (cr35, reverted). Next: check what draws
     the inside under a pack (LOD quads via dh_water? their dhMaterialId, model `dh_material`
     -> MATERIAL_SHIFT in pipeline.rs) and whether it is the pack's straight-down water look
     against the ring's grazing-angle reflections, or no water at all.
  2. Trees white/light. Seen as pale grey-leaved trees with white trunks in the near LOD (no
     pack, 21.48.37) and pale specks in the far forest under Fluxxy (21.42.29). Birch/spruce
     leaves have constant tints (colors.rs tint_source_for_block, BakedTint::Constant, model
     word 20) and pale oak leaves are grey in vanilla, so first find the biome/blocks there;
     unverified.
  3. LOD quality: hard to tell trees from ground. Far ring cells are one flat colour per
     sample with a canopy raise; next: per-cell variation or real tree silhouettes.
  4. Fill too slow: ring full in ~5.5-7.5 s after a tp (cr29); the user wants faster.
- Frame cost (user: better frames before the next test). Findings, all `ds_far_fill --quick`:
  - Screenshots in the run (`--shots 1,3`) are 70-150 ms frames by themselves and the run's end
    adds one: with them, worst frame and 1% low mostly measure the screenshots. Use `--shots ""`.
  - DS hook timings are now per frame in the frame log (`hook_prep_us`, `hook_graph_us`,
    `hook_fargen_us`, `hook_stage_us`, `hook_tick_us`).
  - far_gen_gpu built the whole climate tree every frame to get its length: 3.5 ms of render
    thread per frame while the ring filled. Cached: 0.5 ms.
  - Meshers and the ingest actor ran at normal priority (generation workers already ran below
    normal): their bursts after a /tp slowed the game's threads. Below normal now.
  - Shader packs: the GPU timer misses the ring's compute (read 3.7 ms while frames took 300+
    ms), so the ring's pace climbed to 262k cells a frame: 3.7 fps 1% low for 3 s after a tp
    under Fluxxy. The pace now backs off on a frame over 20 ms too. Fluxxy: worst 400 -> 56-84
    ms, 1% low 3.7 -> 21 fps, ring full in 5.5 s. Pack flat water x0.5 (x0.75 read too light).
  - No shots, no pack: DS on worst 83-96 ms, 1% low 34-41 fps, median 7.2-7.3 ms; DS off worst
    31-39 ms, 1% low 49-51 fps, median 7.1 ms. The remaining spikes are the engine's
    `poll_remote` (25-40 ms self time, no finer spans, also with DS off) plus DS's background
    work around 2.5-3.5 s after the tp. No CPU samples on Windows, so `poll_remote` is not
    split further. `ds_far_fill --pre-tp S` delays the tp so a `SUNRISE_PROFILE` capture
    covers it.
- Underwater visible on the far ring (user: wants the sea floor seen, no extra culling). Water
  samples keep the floor's height and kind and carry the water's own colour; the opaque pass
  draws the floor (kind texture colour, dimmed one sky level per block below 63, haze as at the
  surface), a translucent pass (`ds_far_water`, cell tops only: a third of the ring's vertices,
  TRANSLUCENT_STAGE, no shader pack) draws the surface at alpha 180/255, cut exactly where the
  LOD's own water starts. Shader packs keep flat water (water colour x 0.75). DS culls nothing
  below water (meshing hides only faces against full occluders; water never occludes). Frames:
  worst 89 ms, 1% low 24.9 fps after tp (cr21: 219 / 16.7), median +0.6 ms. Translucent blending
  here is not linear (50% red over black reads 0.635), so colours were matched by drawing the
  same water colour and alpha as the LOD quads, not by maths; from 400 up looking down the far
  water read ~20% bluer than the LOD's: fixed, see below.
- Far water square (from high up the ring's water bluer than the LOD's inside vanilla's
  square). Measured at the edge: ring (42,75,142), LOD (37,63,115). Opaque ring water alone
  (41,78,153), ring floor alone (14,14,15): one layer at 180/255 gives the LOD's (33,59,112)
  exactly, two layers the ring's (39,72,141) exactly. A per-level colour test showed levels 2
  and 3 both drawing water. Cause: between 0.6x and 1x of a level's switch-off altitude the
  next coarser level draws its whole window (no hole), so the ground has no gaps while the
  finer level switches off; for the translucent surface that is a second layer. The water
  pass now has its own hole (`LevelDraw::water_hole`: wherever the finer level is active).
  Also: a level's tile mask counted only its written tiles, not those its finer level covers
  (never generated), so the next coarser level drew over them too (`drawn_tiles`); and the
  far fog now starts at vanilla's square edge (vanilla's terrain has none: from high up the
  whole 400+ block ray was hazed). Edge now ring (33,58,111), LOD (33,59,112).
- Shader packs: the ring drew water through the pack's dh_terrain, so Fluxxy lit it as blue
  ground. The surface pass now binds dh_water (as the LOD's water quads), the terrain pass the
  floor under it.
- Grey cells on the sea: stony-shore biome cells (stone, as in vanilla), isolated at coarse spacing.
- Canopy commits (f25b680, d4a5a89, d070eaa) reverted: no visible difference, kept-code changes.
- `cargo sunrise-mod check` refuses the built-in manifest ("[native] and Rust source must be declared
  together"); the manifest is kept code, built-ins are staged by xtask.

## Next
- Water seam between octree LOD water (textured, lighter) and far-ring water (flat, darker): a
  straight square edge seen from high up; match the two colours.
- Light "curtains" of LOD water side faces at the vanilla mask edge (seen from y=90).
- The user wants the GPU (seed) path kept as the default and fast; do not switch to octree LOD.
- Opaque commands not near-to-far.
