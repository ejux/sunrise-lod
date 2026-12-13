# Distant Sunrises review

Scope: `extras/mods/distant-sunrises` (Rust and shaders) and the engine code it calls.
Ranked by what the player sees or feels. Paths are relative to `extras/mods/distant-sunrises`.

## How the fixes were checked

- `cargo check -p distantsunrises --tests`: no errors. The five dead-code warnings below were already there.
- `cargo test -p distantsunrises --lib`: 284 passed before, 285 after (one new test). 2 ignored.
- The edited shaders were run through the engine's own translator (`sunrise_glsl::translate`, naga GLSL frontend, WGPU default limits) with the bindings the mod declares. Both programs translated. The scratch test was deleted afterwards.
- **No in-game checks were possible.** The snapshot has no prepared Minecraft resources (`--resources`), and the rules didn't allow fetching them from elsewhere on the machine. So nothing here was checked with screenshots or the frame log, and every "how to check" below still needs doing.
- Scratch release-build timings (since removed): `plan_desired_sections` + `with_previews` takes 107 µs at rd 128, 152 µs at rd 512 and 224 µs at rd 2048. Far-ring per-frame bookkeeping (item 7) takes 165 µs with 9 active levels.

## Fixed (committed)

### 1. Far ring and ring water rasterized every dropped cell, then discarded it per pixel
`assets/.../include/far_ring_geom.glsl:165`, `core/ds_far_ring.vsh`, `core/ds_far_water.vsh`

- **Problem:** Cells outside the level's band, inside the finer level's hole, or under vanilla terrain only got `keep = false`. They were still rasterized at full size and thrown away in the fragment shader. The water pass was worse: it drew every *land* cell of every level as a sea-level translucent quad and then discarded it. That is full-screen-scale overdraw per level, and `discard` also turns off early-Z.
- **Cost:** For each dropped cell, a full quad of fragment shading. For the water pass this is roughly the whole visible ring area per level. It is the largest GPU cost in the mod, and it gets worse looking toward the horizon.
- **Fix:** The vertex shader now collapses dropped quads to a degenerate point (`v.cull`). The water pass collapses anything that is not `keep && water`. Per-vertex `keep` still feeds the fragment discard, so partially kept quads look the same as before.
- **Check:** The frame log's `g_gpu_us` / GPU time should drop clearly, with the biggest change over land toward the horizon. Screenshots ~1 s and ~3 s after `/tp` should be identical to before.

### 2. Texture/flat-colour flicker in the LOD fade band
`assets/.../include/lod_quad_frag.glsl:24-26`

- **Problem:** `dFdx/dFdy(uv)` were evaluated after the per-pixel dither `discard`. Derivatives are undefined there, because the helper lanes are dead. As a result, the texels-per-pixel choice between texture and flat colour flickered across the fade band.
- **Fix:** The derivatives are now computed at the top of `main()`, before any discard.
- **Check:** Walk slowly with the LOD/vanilla boundary in view. The dither band should not shimmer between textured and flat.

### 3. Blank LOD for several frames when the node buffer filled
`src/render_bridge.rs:852` (`upload_frame_slice`), `src/gpu_arena.rs:855` (`node_room_for_one`)

- **Problem:** A frame-slice upload could add octree nodes past the node buffer's capacity. The flush then failed with `NodesFull` and set `published = false`, so all LOD draws were skipped until the next 20 Hz client tick grew the buffer. The whole LOD visibly blinked out.
- **Fix:** Before a frame-slice upload, check that one section's worst case (`MAX_OCTREE_DETAIL + 1` nodes) still fits. If it doesn't, the section goes back to the queue for the tick path, which grows the buffer first, just like `GeometryFull` and `SectionsFull`. A new test pins the worst-case node count.
- **Check:** Fly fast over a large new area with the frame log on. There should be no frames with zero LOD draws.

### 4. Client tick waited on the runtime lock four times per tick on the render thread
`src/lib.rs:2696` (`client_tick_body`)

- **Problem:** The render hooks use `try_lock` on purpose. The client tick, which also runs on the render thread, took blocking `rt.inner.lock()` four times and read `DhConfig` from the host twice. Each lock can wait behind a server-thread hold (legacy ingest batches of up to 1 ms, pick scans, and `storage::load_tree_upgrades` disk IO at `lib.rs:1468`).
- **Cost:** Up to about 4 × 1 ms in the worst case, on the tick frame.
- **Fix:** One read of `active_dimension` at the top, one main block that also produces the BlueMap inputs, and the config read once and reused. Behaviour is unchanged.
- **Check:** In the frame log, lock waits on tick frames should drop to two samples.

### 5. Far-ring level buffer leaked when an upload failed
`src/far_ring_gpu.rs:421`

- **Problem:** When `write_range` failed, the code dropped the handle (`rings[level] = None`) without releasing the buffer. The next upload then allocated another 511² × sample-size buffer.
- **Fix:** Release it first.
- **Note:** The level's earlier rows are still lost after that, and the new buffer only gets later rows. A failed write should also mark the whole level dirty. That is not done.

## Open, ranked

### 6. Far ring vertex load: about 3.1M vertex invocations per level, with no culling
`src/far_ring_gpu.rs:290` (`index_bytes`), `:386` (`prepare`)

- **Problem:** Each active level draws the full 510² cells × 3 quads (top plus two walls), with up to 9 or more levels, plus a tops-only water pass. Nothing is culled before the vertex shader, even though at most about a quarter of each ring is in view.
- **Cost:** Tens of millions of vertex invocations per frame. Fix 1 removed the fragment side of that load, but this vertex side remains.
- **Fix:** Order the index buffer by cell blocks (say 32×32) and issue one `draw_mesh` range per visible block, using a CPU frustum test on the block's bounds (the clipmap is toroidal, so wrap the block index). The alternative is a compute pass that compacts the visible blocks into an indirect buffer.
- **Check:** GPU time per frame should drop roughly with the visible fraction. Screenshots should be unchanged at the screen edges after fast turns.

### 7. Far-ring bookkeeping every frame on the render thread
`src/far_ring.rs:977` (`take_uploads`), `:776` (`drawn_tiles`), `:1098` (`missing_tiles`), `:1151` (`gpu_work_pending`)

- **Problem:** Every frame, the code rebuilds `HashSet`s of needed and drawn tiles for all 18 levels. It does this several times: `ready` (unused on the GPU-resident path), `drawn_tiles`, `gpu_complete`, and `missing_tiles` with a sort via `gpu_work_pending`.
- **Cost:** 165 µs measured with 9 levels in a release build, plus about 70 allocations.
- **Fix:** Skip `ready` when the ring is GPU-resident. Cache the rest behind a generation counter that changes when a centre moves or a tile lands.

### 8. Server thread waits on the ingest actor once per section
`src/pipeline.rs:3691` (`PipelineSource`)

- **Problem:** `octree_sync::server_tick` makes a synchronous round trip to the ingest actor for each section, with 25 ms wait loops.
- **Cost:** TPS drops on worlds that publish LODs to clients, which the player feels as rubber-banding.
- **Fix:** Send one batched request per tick, or read a snapshot the actor publishes.

### 9. Model atlas rebuild on the render thread
`src/pipeline.rs:3073` (`client_tick`)

- **Problem:** Each tick bakes up to 64 models. Whenever `models_dirty` is set, the code rebuilds a 4 MiB atlas vec plus every model's words and metadata, then queues a full 4 MiB texture upload. This repeats each time new block states appear, which happens often while exploring.
- **Cost:** Spikes on the tick frame of a few ms at worst.
- **Fix:** Append to the atlas and upload only the changed rectangles and the new model words.

### 10. Upload budgets add up on one frame
`src/render_bridge.rs:945` (`try_upload_pending`), `:852`

- **Problem:** The tick path uploads for up to 1 ms × `backlog_scale` (up to 4×), and the per-frame slice adds another 1 ms × scale. A tick frame with a large backlog can spend about 8 ms on uploads.
- **Fix:** Use one shared per-frame budget that the tick path draws from instead of adding to.
- **Check:** Look at the 1% lows in the frame log during a `/tp` into new terrain.

### 11. Far-ring uploads: up to 384 separate `write_range` calls per frame
`src/far_ring_gpu.rs:407`

- **Problem:** Each row is a separate 4 KiB write.
- **Fix:** Merge contiguous rows of the same level into one write.

### 12. Fog pops when the ring becomes resident; dry land below y=63 darkens
`assets/.../include/lod_quad_frag.glsl:92,102`

- **Problem:** The far-ring fog takes `misc.w` (the ring-water threshold, which is 0 while the ring isn't resident) as its "near" start. When the ring arrives, the fog start jumps. Separately, water depth is computed from a fixed sea level of 63, so dry land below y=63 (valleys, the badlands floor) gets water darkening.
- **Fix:** Pass a dedicated fog-start uniform, and gate the depth tint on the cell's water flag.

### 13. Transition hitches on remote level unload and logout
- **Problem:** `pipeline::clear_all` (a barrier) and `shutdown_and_join` run on the render thread.
- **Fix:** Retire the workers asynchronously and join them from a background thread.

### 14. Blocking locks left on render paths
`src/render_bridge.rs:2090` (`stats`, F3 screen), `:1992` (`begin_render_frame`, first frame only, when `LAST_PARAMS` is None)

- **Fix:** Use `try_lock` and fall back to the last value.

### 15. Minor
- `lod_reset.csh` clears `2*misc.x` translucent commands even when compaction is on. The cost is tiny.
- The opaque LOD shader uses `discard` for dither and cutout, so it gets no early-Z. That is inherent to the dither fade.
- `lod_ssao_apply` UVs are off by half a pixel on viewports with odd sizes.
- Shader-pack prelude: per-vertex `!keep` collapses wall quads whose corners disagree into slivers.
- Dead code reported by the compiler:
  - `far_gen_gpu.rs:76`: field `key` is never read
  - `gpu_arena.rs:606`: `Slot.complete` is never read
  - `mesh.rs:261`: the `rows` assignment is never read
  - `octree.rs:1427`: unused `SAND`
  - `pipeline.rs:14`: unused import `SectionQuads`

## Checked and found correct
- `lod_select` facing and visibility logic (face ids 0..5 = -Y,+Y,-Z,+Z,-X,+X)
- The items buffer size (3 × sections)
- Sort-key bit layout
- `gpu_arena` slot allocation and reuse
- Chain node lifetime

## Not reviewed (context ran out)
- `api.rs`, `bakery.rs`, `bluemap.rs`, `bluemap_feed.rs`, `canopy.rs`, `colors.rs`, `commands.rs`, `config.rs`, `dh_v2.rs`, `kept.rs`, `mesh.rs`, `mesh_queue.rs`, `network.rs`, `octree.rs`, `octree_ingest.rs`, `resource_colors.rs`, `shader_pack.rs`, `stage3_camera.rs`, `storage.rs`, `fill_trace.rs`
- Most of `far_gen_gpu.rs` (lines 1–640), `far_ring.rs`, `gen_worker.rs` and `lod.rs`
- The ingest actor loop (`pipeline.rs` ~1479–2192) and the mesh worker
- `ds_far_gen.csh`
