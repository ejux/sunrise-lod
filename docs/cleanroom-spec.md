# Distant Sunrises octree renderer: clean-room specification

This document is the only design input for rebuilding the parts of the Distant Sunrises (DS) octree
renderer that were removed from this branch. It says **what** each part must do: inputs, outputs, the
interfaces the rest of the mod calls, performance needs and how to test it. It does not say how. Data
layouts, bit packing, numeric thresholds, record sizes, buffer formats, shader algorithms and file
organisation inside each part are yours to design.

Rules for the build:

- Work only from this document, the kept code in this branch, the Sunrise mod API (`mod_api`) and
  vanilla Minecraft behaviour.
- Do not read the source of Distant Horizons (DH) or of any other Minecraft LOD renderer. Where DS
  must match DH behaviour (shader-pack material ids, the near-clip dither, wire slots), this document
  states the behaviour, or names the kept code that already implements it.
- Every performance number in this document is a target to verify by measurement on the rebuilt
  code, not a measured value. Where a target proves wrong, record the measurement and the reason in
  the commit message rather than silently changing the requirement.
- Where kept code calls a removed item, the call site is the contract: keep its name and signature
  exactly unless this document says otherwise. Every removal left a `// CLEANROOM:` comment that
  names the section of this document to read; `git grep CLEANROOM` lists them all.
- The mod runs entirely on Sunrise's general mod API (no `[native.*]` tables). All shaders are GLSL,
  under `extras/mods/distant-sunrises/assets/distantsunrises/shaders/{core,compute}/`.

Paths below are relative to `extras/mods/distant-sunrises/`.

---

## 1. What is missing

| Item | Where it lived | Section |
|---|---|---|
| `Voxel` value type | `src/octree.rs` | 3 |
| `Face` direction enum | `src/octree.rs` | 4 |
| `OctreeSectionPos::key`, `pos_to_wire`, `pos_from_wire` | `src/octree.rs`, `src/network.rs` | 5 |
| `mip_voxels` | `src/octree.rs` | 6 |
| The model bakery | `src/bakery.rs` (whole module) | 7 |
| `PackedQuad`, `MAX_QUAD_EXTENT`, `slice_voxel`, `tangent_extent` | `src/mesh.rs` | 8 |
| `model_words` | `src/pipeline.rs` | 9 |
| The section geometry arena (incl. `BuiltSection::from_mesh`, `test_node_tree`) | `src/gpu_arena.rs` (whole module) | 10 |
| GPU section selection, command generation, translucent ordering | `shaders/compute/` | 11 |
| Quad vertex and fragment shaders | `shaders/core/` | 12 |
| SSAO compute and composite shaders | `shaders/compute/`, `shaders/core/` | 13 |
| `PACK_VERTEX_PRELUDE_BODY` | `src/shader_pack.rs` | 14 |
| Octree draw bindings and passes | `src/render_bridge.rs` | 15 |

`src/lib.rs` still declares `pub mod bakery;` and `pub mod gpu_arena;`. The branch does not build
until these items exist.

## 2. How the pieces fit (kept code, for orientation)

1. **Ingest** (`octree_ingest.rs`, `pipeline.rs`): loaded chunks, saved chunks, distant generated
   terrain and network data become 32³ voxel sections (`OctreeSection`) at detail levels
   `0..=MAX_OCTREE_DETAIL`. Detail `d` uses voxels of `1 << d` blocks; a section at detail `d+1` covers
   2×2×2 sections at detail `d`. Coarser sections are produced by `downsample_2x2x2*`, which calls
   `mip_voxels` per voxel.
2. **Block ids** (`pipeline.rs`, `BlockIdMap` behind `MAPPER`): every block state seen gets a dense,
   session-local `u32` id (0 = air) and every biome a dense `u16` id. Names travel with saved and
   network data, so ids never need to match across sessions.
3. **Bakery** (section 7): on the client, every block state id is baked once into a model: six
   faces, each with a small square of colour texels plus properties. The bakery also answers
   per-block meshing questions (`ModelMeta`).
4. **Mesher** (`mesh.rs`, kept): turns one section plus its six neighbour border slices into opaque
   and translucent quad lists (`SectionQuads`) of `PackedQuad` (section 8).
5. **Arena** (section 10): stores every resident section's quads on the GPU, plus a hierarchy of
   resident sections the GPU walks each frame.
6. **Frame** (sections 11-15): compute passes pick which sections to draw at which detail and write
   indirect draw commands; indirect draws pull quads from the arena and shade them, either with the
   mod's own shaders or through a shader pack's `dh_terrain` / `dh_water` / `dh_shadow` programs.

---

## 3. `Voxel` (in `src/octree.rs`)

A small `Copy` value describing one voxel: block id, biome id, sky light and block light. Air is block
id 0 and still carries light.

Required API (all used by kept code):

```rust
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Voxel(/* private */);

impl Voxel {
    pub const AIR: Voxel;                  // block 0, biome 0, no light; equals Voxel::default()
    pub const MAX_BLOCK_ID: u32;           // largest storable block id
    pub const MAX_BIOME_ID: u16;           // largest storable biome id
    pub const fn new(block_id: u32, biome_id: u16, sky_light: u8, block_light: u8) -> Voxel;
    pub const fn air_with_light(sky_light: u8, block_light: u8) -> Voxel;
    pub const fn block_id(self) -> u32;
    pub const fn biome_id(self) -> u16;
    pub const fn light(self) -> u8;        // (block_light << 4) | sky_light
    pub const fn sky_light(self) -> u8;    // 0..=15
    pub const fn block_light(self) -> u8;  // 0..=15
    pub const fn is_air(self) -> bool;     // block_id() == 0
    pub const fn with_light_byte(self, light: u8) -> Voxel; // same block and biome, light byte replaced
    pub const fn to_bits(self) -> u64;     // lossless wire/hash form
    pub const fn from_bits(bits: u64) -> Voxel;
}
```

Behaviour:

- `new` never panics: ids above the maxima and light values above 15 are clamped or masked to a
  storable value (document which). `new(b, g, s, l).block_id() == b` etc. for all in-range input.
- The `light()` byte packing above is fixed: storage (`storage.rs`), the mesher and colour code rely on
  it.
- `from_bits(v.to_bits()) == v` for every voxel. `to_bits` is sent over the network
  (`network.rs`) and hashed (`pipeline.rs`), so it must be deterministic. `from_bits` must accept any
  `u64` without panicking (network input is untrusted); bits that do not belong to a field are
  ignored.
- `MAX_BLOCK_ID` must be large enough for every block state a heavily modded game registers
  (hundreds of thousands); `MAX_BIOME_ID` for every biome a modded game registers (at least
  several hundred). `storage.rs` refuses records with larger ids, so these values also bound what
  a save can hold.
- Size: sections keep palettes of voxels in memory and on the wire; keep the type at most a
  machine word.

Tests: round trip of every field at its extremes, `from_bits(to_bits())` identity, `AIR ==
default()`, `air_with_light(15, 0).is_air()`, clamping of out-of-range input. The kept `octree.rs`,
`storage.rs` and `network.rs` tests exercise it further.

## 4. `Face` (in `src/octree.rs`)

The six axis directions a voxel face can point.

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Face { NegY, PosY, NegZ, PosZ, NegX, PosX }   // choose the discriminants

impl Face {
    pub const ALL: [Face; 6];
    pub const fn id(self) -> u8;                     // == self as u8, in 0..6
    pub const fn from_id(id: u8) -> Option<Face>;    // None for id >= 6
    pub const fn world_axis(self) -> usize;          // 0 = X, 1 = Y, 2 = Z
    pub const fn is_positive(self) -> bool;          // PosX / PosY / PosZ
    pub const fn opposite(self) -> Face;
    pub const fn offset(self) -> (i32, i32, i32);    // unit step towards the neighbour
}
```

Contract:

- `face as usize == face.id() as usize` and `Face::ALL[i].id() == i` (kept code indexes 6-element
  arrays both ways, e.g. `NeighborBorders`, `ModelMeta` face masks, `Face::ALL[q.face() as usize]`).
- `Face::from_id(f.id()) == Some(f)` for all faces; `opposite` is an involution; `offset` of
  `opposite` is the negated offset; `world_axis` is the axis of the non-zero `offset` component.
- `NegY`/`PosY` are down/up, `NegZ`/`PosZ` north/south, `NegX`/`PosX` west/east (`pipeline::face_of`
  maps `mod_api::Direction` this way).
- The ids are also what `PackedQuad::face()` stores and what shaders receive, so pick an order that is
  convenient for your shaders.

Tests: the identities above for all six faces.

## 5. Section key and wire position

`OctreeSectionPos { detail: u8, x: i32, y: i32, z: i32 }` (kept) names a section; `x, y, z` are
section coordinates at that detail (`32 << detail` blocks per section edge).

### `OctreeSectionPos::key(self) -> u64` (in `src/octree.rs`)

A compact, deterministic 64-bit identity for a position. Distinct positions within the supported range
(below) must give distinct keys. Used as the on-the-wire position.

### `network.rs`: `pos_to_wire` / `pos_from_wire`

```rust
pub fn pos_to_wire(pos: OctreeSectionPos) -> Result<i64, SyncError>;
pub fn pos_from_wire(wire: i64) -> Result<OctreeSectionPos, SyncError>;
```

They fill the 64-bit section-position slot of the existing `octree_sync` request and data messages
(read `network.rs` for where `pos_to_wire` and `pos_from_wire` are called).

- Supported range, at every detail `0..=MAX_OCTREE_DETAIL`: every section that intersects the
  vanilla world border (±30,000,000 blocks horizontally) and the full vanilla build-height range
  (-2032..=2031 blocks vertically).
- `pos_to_wire` returns `Err(SyncError::BadPos)` for positions outside that range;
  `pos_from_wire(pos_to_wire(p)?) == Ok(p)` for every supported `p`.
- `pos_from_wire` validates untrusted input: a value that is not the encoding of a supported position
  (bad detail, unused bits set, out of range) is `Err(SyncError::BadPos)`. It must never panic.
- The wire format changes with this rebuild, so bump `octree_sync::PROTOCOL_VERSION` and
  `OCTREE_SYNC_VERSION` in `network.rs`. Peers on the old protocol must be refused by the existing
  version check, not misread.

Tests: round trip at the corners of the supported range for every detail (including negative
coordinates), rejection just outside each bound, rejection of a handful of malformed values, and
key uniqueness over a sampled neighbourhood of positions at mixed details.

## 6. Voxel downsampling rule: `mip_voxels` (in `src/octree.rs`)

```rust
pub fn mip_voxels(children: [Voxel; 8], opacity: &dyn Fn(u32) -> u8) -> Voxel;
```

Picks the voxel that represents a 2×2×2 cell of finer voxels in the coarser section.

- `children` holds the cell's eight voxels in the order the callers build it: read
  `downsample_2x2x2_onto` in `octree.rs` and the call in `octree_ingest.rs`, and match that order
  (each index encodes the child's x, y and z offset in the cell).
- `opacity(block_id)` is the caller's per-block light opacity, `0..=15`. A block with opacity `<= 1`
  counts as translucent (water, glass, leaves when configured so); anything higher is opaque. The
  pipeline gives translucent blocks 1 and others 15.

Required behaviour (the kept `downsample_*` tests and these cases must pass):

1. Look at the cell as four vertical 2-voxel columns. In each column the visible voxel is the upper one
   if it is not air, otherwise the lower one; a column of two air voxels is inactive.
2. If any column is active, decide opaque versus translucent by counting active columns: translucent
   wins only with a strict majority; a tie goes to opaque. So a 50/50 shoreline stays land, a puddle in
   one of four columns does not flood the cell, and shallow water over sand in all columns stays water.
3. Among the visible voxels of the winning class, return the most common block id. Ties must favour a
   voxel from the upper layer (surface wins over what lies below); resolve any remaining tie with a
   deterministic rule of your choice (never hash or iteration order). Return that child voxel
   unchanged (block, biome and light).
4. If every child is air, return air whose light stands for the children's light. Treat air with light
   byte 0 (never lit, e.g. unwritten) as open sky (sky 15, block 0), so mixing lit and unwritten air
   never darkens coarse terrain. The result must lie within the range of its (adjusted) children's
   levels for both sky and block light.

Cases to test: stone below water in different columns gives stone; a single upper log versus a
single lower stone gives log; upper-layer majority beats a single outlier; water alone gives water;
water directly above stone in one column gives water; four columns of water over sand give water; three
dry columns and one wet give land; two and two give land; three wet and one dry give water; all-air
light is within bounds and unwritten air reads as sky.

Performance: called once per coarse voxel during propagation (tens of thousands of times per section);
no allocation, no hashing.

## 7. Model bakery (`src/bakery.rs`)

Turns each block state into a compact model the mesher and shaders use. Runs on the client tick
(`pipeline.rs`, `bake_request` and `cm.models`), so it must stay cheap per state.

### Inputs (kept code builds these)

```rust
pub enum FluidKind { Water, Lava }

pub struct BakeQuad {               // one quad of the block's vanilla baked model
    pub positions: [[f32; 3]; 4],   // block-local, 0..1 (may exceed for overhanging models)
    pub uvs: [[f32; 2]; 4],         // UVs inside `sprite`, 0..1
    pub sprite: String,             // sprite name, resolvable through `SpriteSource`
    pub facing: Face,               // the quad's cull/facing direction
    pub tint_index: i32,            // vanilla tint index; < 0 = untinted
}

pub struct BakeRequest {
    pub block_id: u32,
    pub name: String,               // block state name, e.g. "minecraft:oak_leaves[persistent=false]"
    pub quads: Vec<BakeQuad>,       // empty for fluids and models without quads
    pub fluid: Option<FluidKind>,
    pub translucent: bool,          // default_translucent(name)
    pub mc_entity: i32,             // shader pack block.properties id (0 = unmapped)
    pub light_emission: u8,
}

pub trait SpriteSource { fn sprite_pixels(&self, sprite: &str) -> Result<SpritePixels, SpriteError>; }
pub struct SpritePixels { pub width: u32, pub height: u32, pub rgba: Vec<u8> }
pub enum SpriteError { NoSuchSprite /* add others if useful */ }
```

Check the exact field types against `pipeline::bake_request` and `AtlasSprites` and match them.

### Outputs

```rust
pub const FACE_GRID: usize;                 // texels per face side of a baked face (small, square)
pub const MODEL_TRANSLUCENT: u8;            // ModelMeta flag bits, one bit each:
pub const MODEL_FULLY_OPAQUE: u8;           //   (pick the integer type that ModelMeta.flags uses)
pub const MODEL_BIOME_COLOURED: u8;
pub const MODEL_FLUID: u8;
pub const MODEL_CULLS_SAME: u8;
pub const MODEL_CONTAINS_FLUID: u8;
pub const MODEL_PACK_SKIP_PLANT: u8;

pub struct BakedModelTable { /* ... */ }
impl BakedModelTable {
    pub fn clear(&mut self);
    pub fn bake(&mut self, request: &BakeRequest, sprites: &dyn SpriteSource);
    pub fn len(&self) -> usize;                       // number of distinct models
    pub fn model(&self, index: u32) -> Option<&BakedModel>;
    pub fn meta_for(&self, block_id: u32) -> ModelMeta; // EMPTY for air / unknown ids
}
pub struct BakedModel { /* your design; read only by pipeline::model_words */ }
pub enum BakedTint { None, Grass, Foliage, Water /* , Constant(..) if you need it */ }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelMeta {
    pub model_id: u32,        // model index used by quads and the model table; 0 = none
    pub flags: u8,            // MODEL_* bits
    pub face_exists: u8,      // bit Face::id() set: the model has geometry on that face
    pub face_occludes: u8,    // bit Face::id() set: that face fully hides the neighbour's face
    pub light_emission: u8,
}
impl ModelMeta {
    pub const EMPTY: ModelMeta;                  // air: no faces, no flags, model_id 0
    pub fn is_empty(&self) -> bool;              // no face exists (and not a fluid container)
    pub fn has_face(&self, face: Face) -> bool;
    pub fn face_occludes(&self, face: Face) -> bool;
    pub fn translucent(&self) -> bool;
    pub fn fluid(&self) -> bool;
    pub fn contains_fluid(&self) -> bool;
    pub fn culls_same(&self) -> bool;
    pub fn biome_coloured(&self) -> bool;
}
pub trait ModelLookup {
    fn meta(&self, block_id: u32) -> ModelMeta;
    fn water_model_id(&self) -> Option<u32>;     // model id of plain water, if baked
}

pub fn default_translucent(name: &str) -> bool;  // block state renders translucent by default
pub fn pack_rgba(rgba: [u8; 4]) -> u32;          // check the argument type at its call sites
pub struct BiomeTintTable { /* ... */ }
impl BiomeTintTable {
    // `names`: biome names in biome-id order; `water(name)` gives the biome's water colour if the
    // level knows it. Check the closure type at the call site in pipeline.rs.
    pub fn build(names: &[&str], water: impl Fn(&str) -> Option<u32>) -> Self;
    pub fn gpu_rows(&self) -> &[BiomeTintRow];   // one row per biome id, in id order
}
pub struct BiomeTintRow { pub grass: u32, pub foliage: u32, pub water: u32 } // packed RGBA colours
```

The mesh, pipeline and render-bridge tests construct `ModelMeta` with the five fields above and the
flag constants, so keep those names. Field widths are yours.

### What a baked model must capture

- For each of the six faces: the colour seen when looking at the block from that side, as a
  `FACE_GRID`×`FACE_GRID` texel square (sampled from the sprites through the model quads that face that
  way and lie on or near that side), and its average colour (used when the atlas is full and at
  distance).
- Per face: whether it exists, whether it fully covers the block side and sits flush with it so that it
  hides the neighbour's opposite face (`face_occludes`), whether it has see-through texels (cutout),
  which tint applies, and whether only part of the face is tinted (grass block sides: the tint applies
  to the grey part only).
- Per model: translucent, fully opaque (all six faces occlude), fluid (water, lava), contains a fluid
  (waterlogged plants such as kelp and seagrass, which the mesher pairs with a water face), culls
  identical neighbours (glass, water, leaves where vanilla does), biome coloured (grass, foliage,
  water tints), the shader-pack material id (`crate::colors::classify_dh_material(name)`, kept; its
  values are the `DH_BLOCK_*` constants in `colors.rs`), the shader-pack id `mc_entity`, light
  emission, and `MODEL_PACK_SKIP_PLANT` for non-colliding plants and decorations that DH-format shader
  packs must not draw (`crate::colors::is_skippable_for_lod(name)`, kept).
- Fluids have no quads in the request: synthesise their faces (water and lava colours, water tinted
  by biome).
- Identical models (same faces and properties) share one `model_id`; `meta_for` maps every block id
  to its model. `model_id` 0 is never a real model.
- Missing sprites must not fail the bake: fall back to a flat colour.

Tests: full cube (stone) gives six existing, occluding faces and `MODEL_FULLY_OPAQUE`; slab occludes
only its full side(s); leaves are biome coloured and do not occlude; glass culls same; water is fluid,
translucent, culls same, biome coloured; kelp contains fluid and has no `PosY` face; a grass block's
side reports a partial tint; two states with identical models share a `model_id`; `meta_for(0)` is
`EMPTY`; a missing sprite still bakes.

Performance: baking runs on the client thread a slice at a time; keep a single state under ~50 µs on a
typical model (target, to verify) and never allocate per texel per frame.

## 8. Quad record (in `src/mesh.rs`)

The mesher (kept) emits one `PackedQuad` per merged rectangle of identical visible faces. The arena
uploads quads as raw bytes; shaders and the shader-pack prelude decode them.

```rust
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PackedQuad(/* your layout */);

pub const MAX_QUAD_EXTENT: u8;   // longest side, in voxels, a quad may have (>= 2, <= 32)

impl PackedQuad {
    #[allow(clippy::too_many_arguments)]
    pub const fn new(x: u8, y: u8, z: u8, face: u8, w: u8, h: u8,
                     model_id: u32, biome_id: u16, sky_light: u8, block_light: u8) -> Self;
    pub const fn face(self) -> u8;      // Face::id()
    pub const fn width(self) -> u8;     // 1..=MAX_QUAD_EXTENT
    pub const fn height(self) -> u8;    // 1..=MAX_QUAD_EXTENT
    pub const fn x(self) -> u8;         // 0..=31
    pub const fn y(self) -> u8;
    pub const fn z(self) -> u8;
    pub const fn model_id(self) -> u32;
    pub const fn biome_id(self) -> u16;
    pub const fn light(self) -> u8;     // (block_light << 4) | sky_light
    pub const fn sky_light(self) -> u8;
    pub const fn block_light(self) -> u8;
    pub const fn is_empty(self) -> bool; // true for PackedQuad::default(), false for any real quad
}

/// Section-local voxel at in-slice coordinates (a, b) of slice `s` (s runs along the face normal).
pub fn slice_voxel(face: Face, s: usize, a: usize, b: usize) -> [usize; 3];
/// [x, y, z] extent of a quad `w` long on the slice's `a` axis and `h` long on its `b` axis
/// (0 on the normal axis).
pub fn tangent_extent(face: Face, w: usize, h: usize) -> [usize; 3];
```

Contract:

- `x, y, z` are the section-local coordinates (0..=31) of the quad's minimum voxel: the voxel that
  owns the face, not the face plane. The face lies on that voxel's `face` side.
- For each face choose which two world axes are its `a` (width) and `b` (height) axes; `slice_voxel`
  and `tangent_extent` must agree: the quad starting at `slice_voxel(face, s, a, b)` with size
  `(w, h)` covers exactly the voxels `slice_voxel(face, s, a + i, b + j)` for `i < w`, `j < h`, and its
  `[x, y, z]` extent is `tangent_extent(face, w, h)`. The slice coordinate `s` is the voxel coordinate
  on `face.world_axis()`. Shaders must use the same convention.
- `new` never panics: out-of-range positions, face ids, sizes, ids and light are clamped or masked
  (sizes to `1..=MAX_QUAD_EXTENT`).
- `model_id` must hold every id the bakery issues and `biome_id` every `Voxel` biome id. If your layout
  cannot, the bakery or mesher must refuse to emit rather than wrap silently.
- `width() * height()` must be correct for every quad (`SectionQuads::index_counts` and the coverage
  tests depend on it).
- Size is a performance decision: the arena budget is in bytes (section 10) and a typical
  far-terrain scene holds tens of millions of quads, so keep the record as small as your shaders
  allow.

Tests: round trip of every field at its extremes; clamping of bad input; `default().is_empty()`;
`slice_voxel`/`tangent_extent` consistency for all faces and all `(w, h)`; bytes produced by
`bytemuck::bytes_of` decode to the same fields in a GLSL-equivalent decoder you write in the test. The
kept mesh tests (`greedy_quads_cover_each_visible_face_exactly_once`,
`full_stone_section_is_six_faces_of_max_extent_quads_with_aabb`, the reference-mesher equivalence test,
and the rest) must pass unchanged.

## 9. Model table: `model_words` (in `src/pipeline.rs`)

```rust
fn model_words(index: usize, m: &BakedModel, atlas: &mut [u8]) -> [u32; MODEL_WORDS as usize];
```

`MODEL_WORDS` (from `gpu_arena`, type `u64`) is the number of `u32` words in one model's GPU record.
The client tick calls `model_words` for every model in index order, concatenates the records and hands
them, the biome tint rows and the atlas to `render_bridge::queue_model_tables`, which uploads them to
the arena (`write_models`, `write_biome_tints`) and the `ATLAS_TEXTURE` dynamic texture.

- `atlas` is RGBA8, `ATLAS_SIDE`×`ATLAS_SIDE` (kept constant, 1024). Paint model `index`'s six face
  texel squares into it when they fit (`ATLAS_FACES` faces in total, `TILE = FACE_GRID` texels per side);
  models past capacity draw with their per-face average colour.
- The record must give the quad shaders (section 12) and the pack prelude (section 14) everything they
  need per face and per model: where the face's texels are in the atlas (or that it has none), its
  average colour, cutout and partial-tint information, the tint kind (none, grass, foliage, water,
  constant colour), whether vanilla directional face shading applies, translucency, the shader-pack material id,
  the pack-skip-plant flag and `mc_entity`.
- The biome tint table is the flattened `BiomeTintTable::gpu_rows()` (grass, foliage, water per biome
  id) built in the same function.

Tests: a model that fits gets non-overlapping atlas tiles whose texels equal its baked texels; a model
past capacity gets the flat-colour fallback; flags decode back (write the decoder in the test).

## 10. Section geometry arena (`src/gpu_arena.rs`)

Owns the GPU buffers that hold every resident section's quads and per-section records, the model and
biome tables, the resident-section hierarchy the GPU walks, and whatever buffers the compute passes and
indirect draws use. One arena is shared by every dimension; only the active dimension is drawn.

### Types and functions the kept code calls

```rust
pub use crate::mesh::PackedQuad;   // kept code also names it through gpu_arena
pub const MODEL_WORDS: u64;

#[derive(Clone, Debug)]
pub struct BuiltSection {
    pub level: u8,            // detail
    pub pos: [i32; 3],        // section coordinates at `level`
    pub complete: bool,       // the source covers the whole section, regardless of quad count
    /* your fields: quads grouped however your passes need, bounds, counts */
}
impl BuiltSection {
    pub fn from_mesh(quads: &SectionQuads, complete: bool) -> BuiltSection;
    pub fn empty(pos: OctreeSectionPos, complete: bool) -> BuiltSection;
    pub fn is_empty(&self) -> bool;   // no quads
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaError {
    GeometryFull,             // no room for the section's quads
    SectionsFull,             // no free section slot
    NodesFull,                // the hierarchy does not fit
    EmptySection,             // upload_replace given an empty section
    UnknownSection(u32),
    Buffer(mod_api::BufferError),
}
impl From<mod_api::BufferError> for ArenaError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaConfig { /* capacities */ }
impl Default for ArenaConfig;                                   // compact start (target: about 20 MiB total)
impl ArenaConfig {
    pub fn grow_for_error(&mut self, err: &ArenaError) -> bool; // grow the capacity that ran out
    pub fn grow_models_for(&mut self, needed_models: u64) -> bool;
}

pub struct GpuArena { /* ... */ }
impl GpuArena {
    pub fn new(host: &mut dyn ClientHost, config: ArenaConfig) -> Result<Self, ArenaError>;
    pub fn release(self, host: &mut dyn ClientHost);
    pub fn config(&self) -> ArenaConfig;
    pub fn grow(&mut self, host: &mut dyn ClientHost, config: ArenaConfig) -> Result<(), ArenaError>;
    pub fn max_models(&self) -> u64;
    pub fn upload_replace(&mut self, host: &dyn ClientHost, old_id: Option<u32>,
                          section: &BuiltSection) -> Result<u32, ArenaError>;
    pub fn remove(&mut self, id: u32) -> Result<(), ArenaError>;
    pub fn flush(&mut self, host: &dyn ClientHost, dimension: Option<&str>,
                 y_bounds: Option<(i32, i32)>) -> Result<(), ArenaError>;
    pub fn write_models(&self, host: &mut dyn ClientHost, first_model: u32, words: &[u32]) -> Result<(), ArenaError>;
    pub fn write_biome_tints(&self, host: &mut dyn ClientHost, first: u32, words: &[u32]) -> Result<(), ArenaError>;
    pub fn section_high_water(&self) -> u32;
    pub fn live_sections(&self) -> usize;
    pub fn used_geometry_bytes(&self) -> u64;
    pub(crate) fn is_published(&self) -> bool;
    pub(crate) fn mark_empty(&mut self, dimension: String, pos: OctreeSectionPos);
    pub(crate) fn forget_empty(&mut self, dimension: &str, pos: OctreeSectionPos);
    pub(crate) fn clear_dimension_coverage(&mut self, dimension: Option<&str>);
    pub(crate) fn resident_columns(&self) -> Vec<(u8, i32, i32)>;
    pub(crate) fn handoff_blockers(&self, dimension: &str, y_bounds: Option<(i32, i32)>,
                                   cam: [f64; 3], radius: f64)
        -> Vec<(OctreeSectionPos, Vec<(OctreeSectionPos, bool)>)>;
}

#[cfg(test)]
pub(crate) fn test_node_tree(sections: &[BuiltSection], y_bounds: Option<(i32, i32)>) -> TestTree;
#[cfg(test)]
pub(crate) struct TestTree { /* ... */ }
#[cfg(test)]
impl TestTree { pub fn node(&self, pos: OctreeSectionPos) -> Option<&TestNode>; }
#[cfg(test)]
pub(crate) struct TestNode {
    pub has_section: bool,                 // the node draws its own section
    pub children: Vec<OctreeSectionPos>,   // child nodes present in the hierarchy
}
```

Match receiver mutability and host reference kinds to the call sites in `render_bridge.rs`
(`create_state`, `release_state`, `try_upload_pending`, `upload_frame_slice`, `publish_tables`,
`clear_dimension`, `clear_all_sections`, `arena_usage`, `handoff_blockers`). The draw code you write in
section 15 also needs read access to the buffer handles and counts; expose what it needs.

### Behaviour

- **Upload.** `upload_replace` stores a non-empty section's quads and per-section record and returns
  its slot id; when `old_id` is given that slot's previous data is freed (or reused). A section that
  cannot be stored (`GeometryFull`, `SectionsFull`) leaves the previous mesh drawn; render_bridge grows
  the arena with `grow` and retries. Empty sections are not uploaded: render_bridge calls `mark_empty`
  for a complete empty result and `forget_empty` when an earlier empty result no longer holds.
- **Sub-allocation.** Quads of many sections share one geometry buffer; freed space is reused.
  Fragmentation must not grow without bound over a long session (test with random replace/remove).
- **Growth.** `grow` enlarges capacities in place (copying existing contents with GPU buffer copies),
  keeping every live section id valid. When the device refuses the requested capacities, `new` falls
  back to smaller ones rather than failing. Growth continues on demand up to what the device allows, so the benchmark scene of section 16
  fits without refusals.
- **Hierarchy and handoff.** `flush` rebuilds what changed of the hierarchy of resident sections for
  `dimension` (sections of other dimensions are never drawn) and writes pending GPU data. A coarse
  section hands off to finer detail only when all eight of its children resolve: each child is either
  uploaded and `complete`, or recorded complete-empty with `mark_empty`. Otherwise the coarse section
  stays drawn and its children are not, so the view never shows holes or doubled terrain. Sections
  outside `y_bounds` (the dimension's build height, in blocks) are ignored. `handoff_blockers` reports,
  for uploaded sections at detail >= 1 within `radius` blocks (horizontal) of `cam`, each child that
  blocks the handoff and whether it is uploaded-but-incomplete (`true`) or missing (`false`), for `/ds
  handoff`.
- **Publishing.** GPU writes may fail one by one; `is_published()` is false until a whole flush has
  succeeded, and the frame code submits no compute or draws while it is false.
- **Tables.** `write_models` / `write_biome_tints` write table words at the given element offset;
  `max_models` is the model capacity (`grow_models_for` + `grow` enlarge it).
- **Bookkeeping.** `section_high_water` is one past the largest slot id in use (0 when empty);
  `live_sections` counts uploaded sections; `used_geometry_bytes` the quad bytes in use;
  `resident_columns` lists resident sections as `(detail, x, z)` for the frame log.
- `clear_dimension_coverage(Some(dim))` forgets empty-section records of `dim`; `None` forgets all.

### Tests

The pipeline tests that call `test_node_tree`
(`cache_only_reopen_hands_off_to_terrain_child_with_seven_air_siblings`,
`coarse_children_do_not_certify_stale_parent_bytes`,
`scheduler_completes_mixed_ring_despite_partial_or_full_legacy_row`) and the render-bridge arena tests
(`publish_tables_*`, `arena_loss_and_dimension_unload_*`, `clear_all_pending_and_ids_*`, ...) must pass.
Add: allocator tests (alloc, free, reuse, growth keeps ids and contents, exhaustion reports the right
error), a randomized replace/remove stress test checking no two live sections overlap, `grow_for_error`
growing only the exhausted capacity, and handoff tests for "all children complete", "one child
missing", "one child incomplete" and "children complete-empty".

Performance: an upload of one section is O(its quads) plus O(log n) bookkeeping; `flush` after k
changed sections touches O(k · depth) hierarchy entries, not the whole tree; per-frame uploads from
`prepare_draws` stay within the kept 1 ms budget (`FRAME_UPLOAD_BUDGET`; target, to verify).

## 11. GPU section selection, command generation and translucent ordering (compute shaders)

Each frame, before the opaque stage, compute passes decide what to draw and write indirect draw
commands. Shader files go under `shaders/compute/`; register them through `compute_pipelines()` in
`render_bridge.rs` (section 15). The kept SSAO pipeline is the pattern to follow.

### Selection

- Input: the arena's hierarchy and per-section records, the camera (view-projection, position split by
  `camera_split`), viewport size, the LOD render distance in blocks
  (`frame.config.render_distance_blocks()`), and the detail setting.
- Output: the list of sections to draw this frame.
- Rules: cull against the view frustum and the horizontal render distance. For each part of the world
  draw exactly one detail: the coarsest whose voxels still look small enough on screen from the camera
  (your metric; it must give finer detail near the camera and coarser far away, be stable as the camera
  moves and rotates, and scale with viewport resolution), subject to the handoff rule of section 10 (a
  node whose children are not all present draws itself). Never draw a parent and its child at the same
  time; never leave a hole where any resident detail exists.
- Every pass must work in skyless dimensions (the Nether) and when the camera is inside or above the
  terrain.

### Command generation

- One or more indirect draw commands per selected section, for the opaque stage and the translucent
  stage, in the format `mod_api::IndirectDraw` consumes, using the shared quad index mesh
  (`create_quad_mesh`, `MAX_QUADS_PER_COMMAND`).
- Any extra culling you add is optional and must never drop a visible face.
- Where the adapter supports GPU-written draw counts (`count_draws(host)`), write a compact command list
  and its count so the draw walks only visible commands; otherwise mark unused command slots so they
  draw nothing. Opaque commands should come out roughly near to far.

### Translucent ordering

- Translucent sections (water, glass, leaves when translucent) must draw back to front by section
  so classic blending looks right. `sort_translucent_commands(...)` (kept) says when ordering is needed
  (not on the order-independent-transparency route).
- Choose your own ordering method, as long as it is deterministic per frame
  and its cost does not depend on the section id high-water beyond a linear pass.

### Tests

The kept `compute_pipeline_buffer_min_binding_sizes_match_glsl` test checks every registered compute
pipeline against its shader's buffer blocks and `readonly` qualifiers; it must pass. Add CPU reference
implementations of your selection metric and ordering key with unit tests (finer near, coarser far,
handoff respected, no parent+child overlap, ordering monotone in distance).

Performance (target, to verify): all compute work for selection, commands and ordering together under 0.3 ms GPU time at
1080p with a 512-chunk LOD distance on a mid-range GPU; dispatch count independent of the number of
sections (indirect dispatches where needed). Measure with `tools/bench_far_terrain.py`.

## 12. Quad shading (`shaders/core/`)

One vertex and one fragment shader (both, or one source with defines) draw arena quads for the
opaque, translucent and pack-shadow pipelines (section 15). Pick new file names.

Vertex stage:
- Decode the quad (section 8) and its section record, place the four corners in camera-relative world
  space (camera split from `camera_split`), scaled by the section's detail.
- Water surfaces: a `PosY` water face sits slightly below the block top as vanilla water does; at
  detail >= 1 a water surface at sea level is lowered one more block so coarse oceans do not float
  above detail-0 water.

Fragment stage (all of these are existing DS behaviour that must be kept):
- Colour from the face's atlas tile, repeated across the quad's voxels, with filtering that keeps
  distant faces stable (a small software mip of the tile is fine); flat average colour when the model
  has no tile.
- Tints: grass, foliage and water from the biome tint table by the quad's biome id; constant tints;
  partially tinted faces tint only their grey texels, also at distance.
- Cutout texels are discarded; the opaque pass forces alpha 1; the translucent pass keeps alpha and
  discards fully transparent texels.
- Vanilla directional face shading when shading is enabled (`frame.config.shading_enabled`).
- Lighting from the live vanilla lightmap (`TextureSource::Lightmap`) at the quad's block/sky light, in
  the same gamma space as vanilla terrain.
- Never draw over loaded vanilla terrain: discard fragments inside the disc of loaded chunks given by
  `vanilla_mask_chunks` (kept helper), with translucent fragments using one extra chunk of margin (see
  `docs/ds-seam-edges.md`), and only where vanilla can still show terrain.
- Near-clip dither, so LOD terrain fades in beyond vanilla's terrain instead of starting at a hard
  edge. With `clip` from `vanilla_clip_dist` (kept; 0 disables it) and `d` the fragment's 3D distance
  from the camera: when `d >= 1.5 * clip` the fragment is drawn; otherwise compute a coverage that
  rises smoothly (smoothstep) from 0 at `clip` to 1 at `1.5 * clip`, and discard the fragment unless
  its coverage exceeds the threshold of a standard 4×4 ordered-dither (Bayer) matrix indexed by the
  fragment's screen pixel modulo 4. Fragments nearer than `clip` are always discarded.
- Fog: with the far ring off, fog from `fog_start` to `fog_end` (spherical or cylindrical per
  `frame.config.fog_spherical`) into `frame.fog_color`, with distant terrain softening towards the fog
  colour near the end; with the far ring on, the height fog of `far_fog.glsl` (kept) using
  `far_ring_gpu::fog_params`, drawing to the LOD's own reach.

Tests: the uniform block(s) must match their Rust writer byte for byte; add a test like the kept
`far_ring_uniforms_match_both_shader_blocks` (parse the GLSL block, compare sizes with
`glsl_buffer_min_sizes`).

## 13. SSAO shaders

The kept SSAO plumbing in `render_bridge.rs` (`ensure_ssao`, the `distantsunrises:ssao` pass in
`setup_compute`, the composite in `prepare_draws`) references two missing shader programs:

- Compute `SHADER_SSAO` (`distantsunrises:lod_ssao`, file `shaders/compute/lod_ssao.csh`): reads
  `WorldDepthTex` (opaque world depth), writes a half-resolution ambient-occlusion factor to the storage
  image `SsaoOut`. Uniform `SsaoParams` (32 bytes, std140) as written by `setup_compute`: projection
  `[0][0]`, `[1][1]` (absolute), near plane, vanilla clip distance, then SSAO size and window size as
  `ivec4`. Workgroup size must match `SSAO_WORKGROUP` (8×8). Only LOD pixels (beyond the clip distance)
  are darkened.
- Render `SHADER_SSAO_APPLY` (`distantsunrises:core/lod_ssao_apply`, `.vsh` + `.fsh`): a full-screen
  triangle drawn as `MeshDraw::indexed(0..3, 0)` over the quad mesh, sampling `SsaoTex` and multiplying
  the opaque LOD colour by it before translucent LODs.

Tests: covered by `compute_pipeline_buffer_min_binding_sizes_match_glsl` and the kept SSAO tests.

## 14. Shader-pack vertex prelude: `PACK_VERTEX_PRELUDE_BODY` (in `src/shader_pack.rs`)

`DhPackSlot::vertex_prelude()` prepends `const bool DS_TRANSLUCENT` and `const bool DS_SHADOW` to this
GLSL string and injects it ahead of the active pack's `dh_terrain`, `dh_water` or `dh_shadow` vertex
stage. `far_ring_gpu.rs` has a working prelude for the far ring; use it as the model for the
mechanics.

It must:
- declare the quad pipelines' set-1 bindings exactly as `quad_layout()` (section 15) defines them, plus
  `uniform mat4 dhProjection; uniform mat4 dhProjectionInverse;` and `int dhMaterialId;`;
- define `void sunrise_pack_vertex_init()` (the kept test checks for it), which decodes the current
  quad vertex like the quad vertex stage does and sets the compatibility inputs the pack reads:
  `gl_Vertex` (camera-relative world position), `gl_Normal` (face normal), `gl_Color` (face colour with
  tint and, when shading is on and the model allows it, vanilla face shading; alpha forced to 1 unless
  `DS_TRANSLUCENT`, where it is never fully zero), `gl_MultiTexCoord0` (UV at the face's atlas tile
  centre, or 0 without a tile), `gl_MultiTexCoord1` and `gl_MultiTexCoord2` (block and sky light as
  lightmap coordinates, as vanilla terrain passes them), `gl_TextureMatrix[1] = mat4(1.0)`, and
  `dhMaterialId` from the model's shader-pack material id;
- collapse `MODEL_PACK_SKIP_PLANT` models to a zero-area vertex;
- apply the same water-surface offsets as section 12;
- when `!DS_SHADOW`, set `gl_ProjectionMatrix = dhProjection`, `gl_ProjectionMatrixInverse =
  dhProjectionInverse` and `gl_ModelViewProjectionMatrix = dhProjection * gl_ModelViewMatrix`.

Tests: the kept `shader_pack.rs` tests; add one that compiles-in the prelude's binding names against
`quad_layout()` (same names and order).

## 15. Octree draw bindings and passes (in `src/render_bridge.rs`)

Restore, around the `// CLEANROOM:` markers:

- `quad_layout() -> mod_api::BindGroupLayout` (public): the set-1 layout shared by the quad pipelines
  and the pack prelude: a uniform block for per-frame quad parameters, read-only storage buffers for
  quads, section records, the model table and the biome tint table, and the `Lightmap` and
  `BlockAtlas` samplers.
- `quad_params_bytes(...) -> Vec<u8>` writing that uniform block with the kept `Std140` helper:
  view-projection, the camera split, near plane, the `fog_and_clip` values exactly as `prepare_draws`
  (kept) computes them (read its comments for their meaning with the far ring off and on), fog colour,
  the shading flag and `vanilla_mask_chunks`. Field order and packing are yours.
- In `register_pipelines`: three `RenderPipeline`s on your quad shader, ids `PIPELINE_OPAQUE`,
  `PIPELINE_TRANSLUCENT`, `PIPELINE_PACK_SHADOW` (kept constants). Opaque: depth test and write,
  `PipelineBlend::Opaque`, pack slot `DhPackSlot::Terrain`. Translucent: `PipelineBlend::Translucent`,
  depth test and depth write (as vanilla translucent terrain, so nearer water rejects farther water),
  pack slot `DhPackSlot::Water`. Pack shadow: opaque, no culling, pack slot `DhPackSlot::Shadow`,
  `.optional()`. Use the kept stencil and world-depth settings from `shader_pack.rs` (`StencilMask`).
- In `compute_pipelines()`: your section 11 pipelines (keep the SSAO pipeline and
  `far_gen_gpu::pipelines()`).
- In `setup_compute`: one compute pass described like the kept code expects
  (`ComputePassDescriptor::new(..).before_stage(OPAQUE_STAGE)`, no world-depth read) that runs
  selection, command generation and, when `sort_translucent_commands(..)`, translucent ordering. Add 1
  to `compute_dispatches` for each dispatch that succeeds; report failures with `report(..)`.
- In `prepare_draws`: build the quad parameters and bindings, then one `IndirectDraw` (with the quad
  mesh, and `with_count_buffer` where `count_draws(host)`) for the opaque pipeline at
  `opaque_stage(..)` and for the translucent pipeline at each of `translucent_stages(..)`; when the
  pack has a shadow pass and `pipeline_pack_bound` is true for the shadow pipeline, draw the opaque
  commands through it at the opaque stage. Push each prepared batch to `PREPARED`, count terrain draws
  in `prepared_terrain_draws`, and on `is_mesh_stale` clear `state.quad_mesh` (kept pattern).

Shader and pipeline ids already chosen in kept code: `distantsunrises:lod_*` (`SHADER_SSAO`,
`SHADER_SSAO_APPLY`, `PIPELINE_*`, `ATLAS_TEXTURE`). Name your new shaders `distantsunrises:lod_*` too.

Tests: the kept render-bridge tests; a byte-layout test for `quad_params_bytes` against the shader
block (section 12).

## 16. Acceptance

The rebuild is done when:

1. `cargo sunrise-mod check` and `cargo test` in `extras/mods/distant-sunrises` pass, with every kept
   test unchanged.
2. In game (single player and a dedicated server with a remote client): far terrain appears beyond
   vanilla distance in the overworld, Nether and End; trees keep trunks and canopy gaps; water over
   terrain is translucent; no LOD draws over loaded vanilla chunks; no holes or doubled terrain while
   flying (handoff); `/ds status` shows non-zero `compute_dispatches` and no refused pipelines in the
   log.
3. With a shader pack that has `dh_terrain` / `dh_water` / `dh_shadow` programs (e.g. Complementary): LOD terrain and water draw through the pack,
   shadows draw through `dh_shadow`.
4. `tools/bench_far_terrain.py` against the previous DS build (targets, to verify): client frame
   time P50 and P99 no worse than 5 %, GPU arena bytes per resident section no worse than 10 %, fill
   time no worse than 5 %.
5. No code, comment or shader in the rebuild is taken from DH or another LOD renderer.
