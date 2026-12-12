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

## Next
- Shaders: `lod_quad.vsh/.fsh`, `compute/lod_select.csh` (+ scan / scatter / place / pad),
  `lod_ssao.csh`, `core/lod_ssao_apply.vsh/.fsh`.
- `render_bridge.rs`: `quad_layout`, `quad_params_bytes`, pipelines, compute pass, draws.
- `shader_pack.rs`: `PACK_VERTEX_PRELUDE_BODY` (placeholder "TODO" now).
- In-game check: launch, /tp, screenshots, frame log.
