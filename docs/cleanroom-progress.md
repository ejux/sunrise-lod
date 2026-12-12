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

## Next
- Not yet run in game at all: shader compile errors are likely (naga GLSL: bool arrays, const float arrays,
  nested #include). Launch, check the log for refused pipelines, `/ds status` compute_dispatches, screenshots
  ~1 s / ~3 s after /tp, frame log (worst frame, 1% lows).
- Missing tests: `quad_params_bytes` length vs `QuadParams` in `include/lod_quad_blocks.glsl`
  (via `glsl_buffer_min_sizes`); prelude block names/order vs `quad_layout()`; `model_words` tests
  (tile placement, fallback past `ATLAS_FACES`, flag decode).
- `cargo sunrise-mod check` not run yet (only `cargo check` / `cargo test --lib`).
- Opaque commands are not ordered near to far (spec "should").
- Mask ignores the vertical "only where vanilla can still show terrain" part.
