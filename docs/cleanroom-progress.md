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
- The octree LOD only holds sections near loaded chunks (ingested vanilla chunks, then mipped);
  `gen_pool=0/100`, `gen_enq_*=0`: nothing generates distant octree sections, so beyond ~1000 blocks every
  visible thing is the far ring. A diagnostic build that drew every arena section (selection off) showed
  them all near the camera, so selection is not hiding coarse sections. After a /tp to x=100000 the octree
  refills over ~20 s as the server loads vanilla chunks there.
- Far ring stalls at 2754/2992 tiles (levels 3..11 each ~26/272 short) with or without the canopy commits.
- Frames (quick runs, 1280x720): worst 213-278 ms, 1% low 12-17 fps, median 7.4 ms (ds-perf: worst 83 ms,
  1% low 26.8 fps). Spikes coincide with far-ring cell uploads (`ring_cells`, GPU up to 73 ms) or carry no
  DS lock wait / upload / flush time; octree upload and flush stay under 1 ms. Not explained yet.
- Visual fixes: far-ring height fog no longer gated to the outer 40% of a ~100k-block range (there was
  no haze in view at all); `FOG_DENSITY` 1/45000 -> 1/12000, shared by the ring and the LOD quads.
  LOD faces under sea level fade into the biome water colour with depth.
- Canopy commits (f25b680, d4a5a89, d070eaa) reverted: no visible difference, kept-code changes.
- `cargo sunrise-mod check` refuses the built-in manifest ("[native] and Rust source must be declared
  together"); the manifest is kept code, built-ins are staged by xtask.

## Next
- Distant octree generation: find why the scheduler never enqueues generation (`pick_distant_target`,
  `gen_pool`), or confirm the far ring is meant to cover everything beyond loaded chunks.
- Remaining visual reports are mostly far-ring: ocean colour patches (per-cell biome colours, hard
  edges at biome borders), dark grey cells, blocky steps under the player (far-ring cells and the
  chunk-shaped vanilla mask edge next to vanilla water).
- Frame spikes: profile far-ring uploads vs octree work.
- Opaque commands not near-to-far; mask ignores vertical extent.
