# Plan: dithered cross-fade for LOD transitions, and the white seam at vanilla's border

Goal: where real chunks meet the LOD there is no bright line, and a swap between LOD levels, or
between LOD and real terrain, melts over ~250 ms instead of popping. The method is a screen-door
dither (discard by a 4x4 ordered pattern against a per-section fade value), with both meshes drawn
during the fade, depth-tested and opaque. There is no alpha blending, so nothing changes in sorting
or the depth pre-pass.

All paths are under `extras/mods/distant-sunrises/` unless absolute. Line numbers are at `09ad44f9`.

---

## What exists today

The only fades are spatial or by distance. Nothing fades over time.

- **LOD quads, vanilla-border dither:** `assets/.../include/lod_quad_frag.glsl:15-19` (`BAYER4`)
  and `:54-60`. Over chunks vanilla draws, the LOD is discarded under `clip_dist` and dithered in
  over `clip_dist..1.5 clip_dist` (`render_bridge.rs:520-532` `vanilla_clip_dist`). It is static in
  space and doesn't move with time.
- **Derivatives before discard:** `lod_quad_frag.glsl:30-33` (REVIEW item 2). Any new discard must
  come after this.
- **Texture to flat colour by texel density:** `far_mix` in `lod_quad_frag.glsl:71` and
  `ds_far_ring.fsh:64-67`. This is a mip substitute, not a transition.
- **Far fog shared by the ring and the LOD:** `include/far_fog.glsl`. It starts at vanilla's square
  so the haze is continuous there.
- **Hard switches with no fade at all:**
  - octree section selection, `lod_select.csh:72-87` `selected()`;
  - section removal, `gpu_arena.rs:891` `remove`, and the free record in `write_pending`
    `:931-936`;
  - far-ring level holes, `far_ring_geom.glsl:208-209` `in_hole` with `far_finer_covers`;
  - a tile being written, which is valid the next draw;
  - stand-in under vanilla, `far_ring_geom.glsl:200-207`;
  - tree box rebuilds, `tree_lod.rs:845-953`, whose rough-to-exact regrowth changes boxes in place.

## Why the white ring/seam appears

There are two contributors. Both show the clear colour (sky or fog, near-white at the horizon)
through a gap that no mesh covers.

1. **The far ring is offset half a cell and is hidden by its cell centre.**
   - `ds_far_gen.csh:793-794` puts sample `i` of a level at block `x = i*s`, which is block
     `[x, x+1)` at level 0.
   - `far_ring_geom.glsl:191` draws the cell centred on `x`, covering `[x - s/2, x + s/2]`.
   - `far_ring_geom.glsl:195-207` hides the cell when the chunk under its centre is drawn by
     vanilla.
   - On the −x and −z side of every run of drawn chunks, the last kept cell ends at `16c - s/2`
     while vanilla's first block starts at `16c`. That leaves a slit s/2 wide: half a block at level
     0, 1-2 blocks where levels 1-2 meet vanilla at higher render distances.
   - On the +x and +z side the cells overlap vanilla instead, which is harmless because they sit 1
     block lower.
   - Vanilla culls its border faces, since the neighbour chunk is loaded and solid, and the ring
     sits 1 block down (`far_ring_geom.glsl:213`). So through the slit you see under the terrain to
     the sky.
   - This gives a thin bright line on two sides of the loaded area and around every undrawn chunk
     inside it. That matches "white at chunk borders".
2. **The square test against a disc.** `max(|centre|) < |FAR_BLEND.z|` treats vanilla's area as a
   square. Within 40 chunks the drawn-chunk bitmap corrects it. Past 40 chunks
   (`far_ring_geom.glsl:74`, `render_bridge.rs:98`) the bitmap reports "drawn", so in the corners
   between vanilla's disc and its square, at render distance > 40, nothing draws. This only shows on
   the GPU-resident path at very high render distances, where it looks like big wedge holes in the
   four diagonals.

The octree LOD path's own cut (`lod_quad_frag.glsl:42-53`) is per chunk at the fragment, so it is
exact and leaves no gap. It overlaps vanilla's outermost chunk ring (mask `rd - 1`), which can poke
coarse voxels through but does not show white.

---

## Step 1: close the seam (small, do first)

`far_ring_geom.glsl`, in `far_ring_vertex`:

- Replace the centre-only test at `:195-207` with a footprint test. Hide a cell only when its
  whole footprint is in drawn chunks inside the square:

  ```glsl
  vec2 lo = centre - 0.5 * spacing, hi = centre + 0.5 * spacing - 0.001;
  bool in_square = max(max(abs(lo.x), abs(hi.x)), max(abs(lo.y), abs(hi.y))) < abs(FAR_BLEND.z);
  bool drawn = far_vanilla_drawn(lo) && far_vanilla_drawn(hi)
            && far_vanilla_drawn(vec2(lo.x, hi.y)) && far_vanilla_drawn(vec2(hi.x, lo.y));
  ```

  Use `in_square && drawn` where `over_vanilla && vanilla_drawn` is used now. A cell that straddles
  the border stays drawn, 1 block under vanilla's surface, so vanilla covers its inner part and it
  fills the slit. Each wall is owned by its lower-index cell, which now stays drawn at the border,
  so the step walls on the −x and −z sides come back too.
- Make `far_vanilla_drawn` return `false` past the bitmap only when the chunk is outside
  vanilla's disc: `dot(c, c) > rd*rd`, where `rd = FAR_BLEND.z / 16`. That fixes contributor 2
  without a bigger bitmap.
- Do the same in `far_box_vertex` (`:120`), so trees don't stand in the slit.
- Water: `:224-226` uses `centre` too. Switch it to the footprint, or the sunk water and the
  surface will disagree by a cell.
- Cost: three more bitmap lookups per vertex. The lookup is a uniform read, so this is noise next
  to the storage fetches.
- Optional, cosmetic: align level-0 cells to blocks by drawing them at `x + 0.5`. Only do this if
  shots show the half-block shift elsewhere, for example rivers. Coarser levels average sub-samples
  centred on `x` (`ds_far_gen.csh:799`), so leave them alone.

**Quick check:** render distance 12, a sunny overworld at y ≈ 80. Look along the −x edge of the
loaded area (F3 facing west), then the −z edge, against the sky. Today there is a 1-pixel bright
line at block borders that crawls as you move. After the fix there should be none. Repeat at render
distance 48 looking diagonally for the corner wedges. `DS_RING_NO_BIOME=4` shows which level meets
vanilla.

---

## Step 2: section cross-fade on the octree path (main work)

### Data

- A new arena buffer `fades`, one `u32` per section slot:
  - bits 0-15: visibility `f` in 0..65535;
  - bit 16: target (1 = wanted);
  - bit 17: dying (see Removal).
- `gpu_arena.rs`, `create_buffers` `:719-738` and `ArenaConfig::bytes`: add it as buffer index 10,
  sized `sections * 4`, with `KEEP = true` so it is copied on grow and keeps its state, and
  `INDIRECT = false`. Add a `fades` field to `ArenaBuffers`.
- The new state must start at 0 (the slot will fade in). `upload_replace` `:862-889` writes the
  initial word with the record:
  - `0x1FFFF` (fully visible, wanted) when `old_id` is `Some` and the position is unchanged (a
    re-mesh of the same section must not flicker);
  - `0` for a section new at its position.

  This is one more 4-byte `write_range` next to the record's.

### Selection with time (`lod_select.csh`)

- `SelectParams` gains `vec4 fade`:
  - `x`: step per frame, `dt / T`;
  - `y`: 1 = fades on;
  - `z`, `w`: unused.
- `render_bridge.rs:157`: set `SELECT_PARAMS_BYTES` to 144. In `select_params_bytes` `:189-212`,
  append `[step, on, 0, 0]`. `dt` is the time since the last `setup_compute`. Clamp it to 100 ms so
  a hitch doesn't skip the fade.
- Every `.csh` declares the whole block (`lod_reset`, `lod_scan`, `lod_scatter`, `lod_place`,
  `lod_select`, and `lod_ssao` if it shares the declaration). Append the field in each.
- Add `layout(std430) buffer Fades { uint fades[]; };` to all five. `select_layout`
  (`render_bridge.rs:162-176`) gets `.entry(storage("Fades", false, 4))`, and the two `common`
  bindings in `setup_compute` (`:1520-1533`) bind `whole(b.fades, 10)`.
- `lod_select.csh` `main` (`:89-157`):

  ```glsl
  bool want = level != 7u && selected(r, pos, level) && length(...) <= cam_sub.w; // no frustum here
  uint fw = fades[s];
  bool dying = (fw & 0x20000u) != 0u;
  want = want && !dying;
  float f = float(fw & 0xFFFFu) / 65535.0;
  f = fade.y == 0.0 ? (want ? 1.0 : 0.0) : clamp(f + (want ? fade.x : -fade.x), 0.0, 1.0);
  fades[s] = uint(f * 65535.0 + 0.5) | (want ? 0x10000u : 0u) | (fw & 0x20000u);
  draw = f > 0.0 && <frustum test as now>;
  ```

  Keep the frustum out of `want`: turning away must not restart fades. The rest (commands,
  translucent items) is unchanged and keyed on `draw`.
- Why both meshes are drawn: at a switch the parent's `want` goes false and the children's goes
  true in the same frame, because both come from the same `refine()` of the same ancestor. The
  parent keeps `draw` while `f > 0`, so for `T` both draw. They start from 1 and 0 and move by the
  same step, so `f_parent = 1 - f_child` throughout.

### Dither (`lod_quad_*`)

- `include/lod_quad_blocks.glsl`: declare `Fades` as `ds_fades`.
- `quad_layout` (`render_bridge.rs:73-91`): add `.entry(storage("Fades", true, 4))`, and bind it in
  `prepare_draws` (`:1786-1794`).
- `include/lod_quad_geom.glsl` `lod_vertex` (`:58-97`): `v.fade = ds_fades.fades[slot];`.
  `lod_quad_vert.glsl`: add `layout(location = 5) flat out uint fade;`.
- `include/lod_quad_frag.glsl`, right after the derivative lines (`:32-33`) and before any other
  discard:

  ```glsl
  float f = float(fade & 0xFFFFu) / 65535.0;
  if (f < 1.0) {
      ivec2 px = ivec2(gl_FragCoord.xy) & 3;
      float b = (BAYER4[px.y * 4 + px.x] + 0.5) / 16.0;
      bool incoming = (fade & 0x10000u) != 0u;
      // In: pixels with b < f. Out: the complement, b >= 1 - f, i.e. b >= f_in.
      if (incoming ? b >= f : b < 1.0 - f) discard;
  }
  ```

  Using the same pattern with complementary thresholds means that where both meshes cover a pixel,
  exactly one of them draws it: no doubled pixels and no holes. Where only one covers (different
  silhouettes), the far ring behind shows through, speckled, for at most `T`.
- The vanilla-border dither (`:54-60`) uses the same `BAYER4`. When a section is in both bands,
  `incoming` with the same `b` makes the two tests intersect, which is the right result, so no
  change is needed.
- Translucent pass: the same code. Screen-door water doesn't need sorting.

### Removal (sections dropped, not replaced)

- `gpu_arena.rs` `remove` `:891-895`: when fades are on, don't free the slot at once. Set the dying
  bit, with a write of `fades[slot] | 0x20000`, and push `(slot, now + T + 1 frame)` to a new
  `dying: Vec<(u32, Instant)>`.
- `flush`/`write_pending` frees the expired entries as `remove` does today, through `pending_free`.
- If the same key is uploaded again before it expires, `upload_replace` reuses the dying slot
  through `place(old_id)`, clears the bit, and keeps `f`.
- Eviction under memory pressure (`NodesFull` and growth) should skip the wait.

### Shader packs and shadows

- The pack path's fragment shader is the pack's own. `shader_pack.rs` has a vertex prelude
  (`PACK_VERTEX_PRELUDE_BODY`, `:233`) but no fragment hook, so the dither can't run there. Under a
  pack, send `fade.y = 0` (instant, today's behaviour). Making it work under packs needs a fragment
  prelude in the engine, which is outside this plan.
- Shadow or depth-only passes that draw the arena: use the target, not `f`. In the vertex stage,
  collapse when `(fade & 0x10000) == 0 && f < 1`, i.e. draw only wanted sections into shadows, so
  shadows don't double during a fade.

### Cost

- **Compute:** one 4-byte load and store per slot per frame in `lod_select`. At 50k-200k slots that
  is 0.2-0.8 MB of traffic per frame, about 10 µs.
- **Memory:** 4 bytes per slot (4 MiB at the 1M-slot maximum).
- **Draw:** during a fade both meshes raster for `T`. In steady flight, switches stream past at the
  split distances, so expect 1-5% more LOD fragments. The opaque LOD shader already uses `discard`
  (REVIEW item 15), so no early-Z is lost.
- **CPU:** a few bytes of uploads, and the `dying` list.
- **`T`:** 250 ms default, behind `DS_FADE_MS` (0 = off) for testing.

**Quick check:**
- `DS_FADE_MS=2000`, octree mode (`octree_lod` on). Fly straight at 20-30 blocks/s across the
  detail split distance and watch a hill switch level. You should see a slow even speckle from
  coarse to fine, with no frame where the hill vanishes and no doubled bright pixels.
- With `DS_FADE_MS=250` it should read as a soft swap.
- `/tp` back and forth: sections that leave fade out rather than blink.
- Frame log: `GpuUs` within ~5% of `DS_FADE_MS=0`.

---

## Step 3: far-ring fades (GPU-resident path)

These swaps are per tile, not per section. Use the same dither in `ds_far_ring.fsh`, which already
discards, and a written-time per tile.

- **Data:** a storage buffer `FarAge`, `LEVELS x 32 x 32` `u16` (36 KiB): the frame number when a
  tile's job was dispatched.
  - `far_gen_gpu::setup` knows the jobs (`far_gen_gpu.rs:1063-1099`). Have the kernel itself write
    `frame` into `FarAge[level][tile]` from the job's first invocation. That needs one more binding
    on `ds_far_gen.csh` and the frame number in `GenParams`, which has 12 spare bytes at
    `gen_params` `:775`.
  - Alternatively, pass the list to `far_ring_gpu::prepare` and `write_range` it, a few bytes a frame.
- **Vertex** (`far_ring_geom.glsl`):
  - `fade_in = clamp((frame - age[level][tile(uv)]) / T_frames, 0, 1)` for the cell's own tile.
  - For a coarser level's cell under the finer level's window (`in_hole` region), use
    `fade_out = fade_in` of the finer tile it is under. Keep drawing it while `fade_out < 1`
    instead of hiding it (`in_hole` becomes `in_hole && fade_out >= 1`).
  - Output `flat float fade` and `flat uint incoming`.
- **Fragment** (`ds_far_ring.fsh:43`): the same complementary dither as step 2.
- This gives fill-in after a /tp (tiles melt in over the coarse level instead of snapping) and
  level hand-offs while climbing or descending.
- **Stand-in vs vanilla** (`far_ring_geom.glsl:200-207`): vanilla's own chunks can't be dithered
  from the mod, so the real-terrain side of that pop stays.
  - The ring is under vanilla (−1 or −4 blocks), so hiding it later costs nothing: keep the stand-in
    drawn for `T` after a chunk turns drawn, by carrying a per-chunk "drawn since" frame (an 81 x 81
    `u16` age map replacing the `vdrawn` bitmap, moved to a storage buffer; see GPU-AUDIT item 12).
  - That removes the one-frame hole when vanilla's mesh appears a frame after its "drawn" bit.
- **Octree LOD vs vanilla:** use the same chunk age map in `lod_quad_frag.glsl:48-53` to dither the
  LOD out over `T` after its chunk becomes drawn. Where the LOD voxels stood above the real ground,
  they then fade instead of vanishing.
- **Cost:** a 36 KiB buffer, one more storage fetch per ring vertex (the age), and during a fade
  both levels' cells for one tile. The kernel write is one `u16` per job.
- **Quick check:**
  - `/tp` 5,000 blocks with `DS_FADE_MS=2000` and `DS_RING_NO_BIOME=4`. The fine levels' hues
    should speckle in over the coarse ones tile by tile.
  - Fly up through a level's switch-off altitude: the hand-off should be a speckle, not a jump.

## Order and size

1. Step 1, the seam: about 30 lines of GLSL, under an hour with the in-game check.
2. Step 2, sections: 2 new bindings, a 16-byte param, about 40 lines of GLSL, and about 60 lines of
   Rust including the dying list. Tests:
   - a CPU reference for the fade step beside `wants_refine` (`gpu_arena.rs:1073`);
   - a test that `f_parent + f_child == 1` over a switch;
   - an update to the `SELECT_PARAMS_BYTES` assertion (`render_bridge.rs:2443`).
3. Step 3, the far ring: the largest step. Do it after GPU-AUDIT items 1 and 2, because the strip
   change turns strips into tiles, which then fade like any other tile.
