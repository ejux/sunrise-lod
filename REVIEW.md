# Distant Sunrises review

Scope: `extras/mods/distant-sunrises` (Rust and shaders) and the engine code it calls.
Ranked by what the player sees or feels. Paths are relative to `extras/mods/distant-sunrises`.

## How the fixes were checked

- `cargo check -p distantsunrises --tests`: no errors. The five dead-code warnings in item 15 were already there.
- `cargo test -p distantsunrises --lib`: 284 passed at the start of the first pass, 292 after the second (new tests are named under each fix). 2 ignored.
- Edited shaders were run through the engine's translator (`sunrise_mod_pipeline::translate`, which calls `sunrise_glsl::translate`, with backend checks on) using the bindings the mod declares, in a scratch test that was deleted afterwards. First pass: the far ring and water programs. Second pass: `lod_quad` and `lod_quad_translucent` after item 12. A deliberately broken member name made the check fail, so it does catch errors. The shader-pack prelude change (item 12) only goes through pack linking, which needs a pack, so it was checked by reading only.
- **No in-game checks were possible.** The snapshot has no prepared Minecraft resources (`--resources`), and the rules didn't allow fetching them from elsewhere on the machine. Every "check in game" below still needs doing. Judge by worst frame and 1% lows in the frame log, not average fps. Take screenshots about 1 s and 3 s after a `/tp`.
- Scratch release-build timings (first pass, since removed): `plan_desired_sections` + `with_previews` takes 107 µs at rd 128, 152 µs at rd 512 and 224 µs at rd 2048. Far-ring per-frame bookkeeping (item 7, before its fix) takes 165 µs with 9 active levels.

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
- **Note:** Fixed in the second pass (see item 11): a failed write now marks the whole level dirty.

### 6. Far ring vertex load: every cell of every level went through the vertex shader
`src/far_ring_gpu.rs` (`block_cells`, `visible_ranges`, `prepare`)

- **Problem:** Each active level drew all 511² cells × 3 quads (top plus two walls), up to 9 or more levels, plus a tops-only water pass. Nothing was culled before the vertex shader, though at most about a quarter of each ring is in view.
- **Fix:** The shared index buffer is now laid out in 32×32-cell blocks, each block's ring cells first and its always-hidden centre cells last. Each frame, every block's bounds (x/z from its cells plus the wall overhang, y from the sample encoding's whole range, minus the octree path's 1.5-spacing sink and the curvature drop at its far corner) is tested against the four side planes of the view frustum in f64. Visible blocks that are adjacent in the index buffer merge into one `draw_mesh` range, so a level costs about one draw per visible block row (16 at most), for the terrain and the water pass alike. No wrap is needed: the cells are window-relative (`uv`), and the toroidal slot wrap stays in the shader's fetch. A level whose finer level draws still skips the centre cells, now per block, and blocks wholly inside the centre drop out.
- **Tests:** `index_buffer_is_block_ordered_with_each_centre_last`, `culling_keeps_what_is_in_front_and_drops_what_is_behind`, `frustum_planes_match_render_bridge_convention`.
- **Check in game:** Frame log GPU time (`g_gpu_us`) should drop roughly with the visible fraction: compare looking at the horizon against before. Also compare worst frame and 1% lows over 30 s of flying with the far ring on. Screenshots ~1 s and ~3 s after `/tp` should match before. Turn fast (flick 180°) and screenshot the screen edges: there should be no missing ring cells at the borders. Check from high up (y 1000+) looking straight down, and with curvature on.

### 8. Server thread waited on the ingest actor twice per requested section
`src/network.rs` (`ServerSource::begin_section`, `ServerSyncRegistry::collect_answers`, `server_tick`), `src/pipeline.rs` (`ControlCmd::ServeSection`, `SERVED`)

- **Problem:** Every LOD request from a player blocked the server thread on two round trips to the ingest actor (timestamp, then DTO), each waiting until the actor came round, which takes up to one actor iteration (32 chunks plus propagation, often milliseconds).
- **Fix:** A source can now answer in the background. `handle` admits the request, posts one `ServeSection` command to the actor and returns at once. The actor checks the timestamp and builds the DTO, then pushes the answer to `SERVED`. The next `server_tick` hands the answers out: section data goes on the player's sender as before, and "not modified" replies go straight out. The limiter slot is held until the answer arrives. If the actor is dead the old synchronous path runs, and a dying actor answers every queued request with "not modified".
- **Test:** `a_background_source_answers_on_the_next_tick_without_blocking`.
- **Check in game:** On a dedicated or LAN server with a DS client joining, watch the server's TPS / MSPT while the client fills its LOD (fly fast). The server-side frame log should show no more ingest-wait time on the server thread. Answers come one server tick later, so the client's fill should not be noticeably slower.

### 9. Model atlas rebuilt and re-uploaded whole on every new block state
`src/pipeline.rs` (`client_tick`, `ClientModelState`), `src/render_bridge.rs` (`PendingTables::Append`, `queue_model_append`, `write_atlas`)

- **Problem:** Each time new block states were baked, the tick rebuilt a 4 MiB atlas vec and every model's words, then queued a full 4 MiB texture upload plus the whole model table.
- **Fix:** The atlas and words are kept in `ClientModelState`. Only models baked since the last upload are encoded, and they are queued as an append: their words at their model offset, the tint table, and only the atlas rows their tiles touched (`update_dynamic_texture_region`). A full upload still happens for a new arena, after a model reset (resource reload, `/ds remesh`), before the atlas exists, or when an earlier upload is still pending. A lost arena drops a pending append, and the replacement gets full tables.
- **Test:** `an_append_writes_its_models_at_their_offset_and_only_its_atlas_rows`.
- **Check in game:** Explore into new biomes (new block states) with the frame log on. Tick frames should no longer show multi-ms spikes when models arrive (`upload` time). New blocks should show correct textures right away. After F3+T, everything should still be textured.

### 10. Tick and frame-slice upload budgets added up on one frame
`src/render_bridge.rs` (`TICK_UPLOAD_US`, `frame_slice_budget`, `upload_frame_slice`)

- **Problem:** On a tick frame, the tick uploaded for up to its budget × backlog scale (up to 4×), and then the frame slice added another 1 ms × scale. That could be about 8 ms of uploads on one frame.
- **Fix:** The tick records its upload time, and the next frame slice only gets what is left of the shared budget (the CPU profile's budget × scale), never more than its old cap. Frames without a tick behave as before.
- **Test:** `the_frame_slice_gets_only_what_the_tick_left`.
- **Check in game:** `/tp` 20k blocks into new terrain with the frame log on. The worst frame and 1% lows over the next 10 s should improve, and every tick frame's upload time should stay under the single budget. The fill should take about as long as before.

### 12. LOD fog jumped when the ring became resident; dry land below y=63 darkened
`assets/.../include/lod_quad_frag.glsl`, `lod_quad_blocks.glsl`, `src/render_bridge.rs` (`quad_params_bytes`), `src/far_ring_gpu.rs` (`fog_near`), `src/shader_pack.rs` (pack prelude)

- **Problem:** The LOD quads' far-ring fog took `misc.w` (the ring-water threshold, 0 unless the ring is GPU-resident) as its start, while the ring itself starts its fog at vanilla's edge (`FarLevel.blend.z`). The two disagreed on the octree path, and the LOD's fog jumped when residency changed. The sea-floor darkening used a fixed sea level of 63, so dry valleys and badlands floors below 63 went dark. Under a shader pack the same test painted them sea-floor blue.
- **Fix:** `QuadParams` gained `far.x`, the far ring's own fog start for this frame (160 bytes now; the pack prelude declares it too). The depth tint, and the pack prelude's sea-floor colour, now apply only to faces without full sky light. Water columns store `15 − depth` sky light, and vanilla chunks carry real light, so sea floors still darken, while open-air land keeps sky 15.
- **Check in game:** Find a valley floor below y=63 (badlands, or a deep river valley) at LOD distance. It should be lit like the land around it, with and without a shader pack. Ocean floors should still darken with depth. With the far ring on, fly from the octree path to the GPU-resident path (or toggle the setting) and screenshot: the fog at the LOD/ring seam should not jump.

### 16. A failed far-ring GPU dispatch left holes that never filled (found in the second pass)
`src/far_ring.rs` (`forget_gpu_jobs`, `forget_jobs_in`), `src/far_gen_gpu.rs` (`unbuffered`)

- **Problem:** `take_gpu_jobs` marks tiles as written when it hands out jobs. When the compute pass was not added or the pipeline was missing, `forget_gpu_jobs` only removed the one tile at each job's `(i0, j0)` corner. A strip the moved window gained spans many tiles, so its cells were never redone, and an unrelated tile was redone instead. Jobs whose ring buffer couldn't be created were skipped silently but stayed marked written. The player saw ring cells keeping the old window's samples, which fail the tag check and draw as holes until the window jumps.
- **Fix:** Forget every tile a job's rectangle overlaps, and forget jobs that have no ring buffer.
- **Test:** `a_forgotten_strip_marks_every_tile_it_crosses_missing`.
- **Check in game:** Hard to trigger on purpose (it needs a failed dispatch). After the `DS_FAR_GEN` fallback or a device reset, fly 1000 blocks: the ring should have no permanent holes.

### 7. Far-ring bookkeeping every frame on the render thread
`src/far_ring.rs` (`State::generation`, `draw_cache`, `missing_cache`, `any_missing`, `take_uploads`, `take_gpu_jobs`)

- **Problem:** Every frame rebuilt hash sets of needed and drawn tiles for all levels (`ready`, unused on the GPU-resident path, plus `drawn_tiles` and `gpu_complete`). `missing_tiles` (allocate, then sort every missing tile of every level) ran twice per frame, in `gpu_work_pending` and again in `take_gpu_jobs`. That was 165 µs with 9 levels, plus about 70 allocations.
- **Fix:** A generation counter is bumped whenever tiles land or are forgotten, a window moves, a level's activity or holes change, or the levels reset. The per-level `(ready, finer tile bits, gpu complete)` triple and whether anything is missing are cached per generation. `ready` is no longer computed on the GPU-resident path. `take_gpu_jobs` only builds and sorts the missing list when something is missing and budget is left. On a still frame with a full ring, the cost is now a few comparisons.
- **Check in game:** Stand still with the ring complete, then fly. The frame log's render-thread time for the far ring (`prepare` and the ring gauges) should drop on still frames. `RingMissing` should read 0 once the ring is full. Screenshots after `/tp` should match before, with no holes where a finer level hands over.

### 11. Far-ring uploads: up to 384 separate `write_range` calls per frame
`src/far_ring_gpu.rs` (`merge_rows`, `prepare`)

- **Fix:** Runs of consecutive rows of one level go out as one write. Two more fixes ride along: a level whose buffer couldn't be created no longer loses the rows it took that frame, and a failed write marks the whole level dirty (`far_ring::mark_level_dirty`, item 5's note).
- **Test:** `consecutive_rows_of_a_level_merge_into_one_write`.
- **Check in game:** On the octree path (not GPU-resident), `/tp` and watch the worst frame while the ring uploads. There should be fewer, larger writes, and the ring should fill as before.

### 5 (note). A failed ring write now re-uploads the whole level
See item 11: the lost level's rows are all marked dirty, and nothing else of the level is written that frame.

### 14. Blocking lock on the F3 path
`src/render_bridge.rs` (`stats`)

- **Fix:** `stats()` uses `try_lock` and shows the last counts when the server holds `rt.inner`.
- **Left as is:** `begin_render_frame` still blocks once, on the very first frame (no `LAST_PARAMS` yet). A fallback there would draw that frame with a default config, which is worse than one wait at world start.
- **Check in game:** With F3 open during heavy ingest (fly fast on a busy server), the frame log's lock-wait samples on the render thread should no longer show `stats`.

### 13. Transition hitch on remote level unload and logout
`src/pipeline.rs` (`Pipeline::clear_all`)

- **Problem:** On a remote level unload or logout, the render thread waits on `pipeline::clear_all` (a barrier) and then `shutdown_and_join`. Inside the barrier the actor freed every store and kept section of the session, which can be hundreds of MB.
- **Fix:** The actor moves those maps to a short-lived `ds-retire` thread and frees them there, so the barrier ends once the actor's current slice is done. The joins stay synchronous: the actor and its queue are shared, so a still-running old actor would race the next session's.
- **Check in game:** After a long session on a server, disconnect (and change dimension on the server). The frame log's worst frame around the transition should drop.

### 18. Legacy remote provider: request plan rebuilt every tick under the runtime lock
`src/lib.rs` (`client_tick_body`, `PLAN`)

- **Fix:** The plan is cached per camera chunk, config and render distance. Within a chunk, the populated and requested checks still run every tick on the cached list.
- **Check in game:** On a server with a legacy LOD provider, tick frames' render-thread time should drop by about 0.1–0.2 ms while standing still.

## Open, ranked

### 17. Coverage snapshot copied from scratch up to 20 times a second
`src/pipeline.rs` (`publish_dim_status_delta` with `refresh_coverage`), `src/octree_ingest.rs` (`coverage_snapshot`)

- **Problem:** While ingest runs, the actor copies every complete section key and partial column stack into fresh hash maps every 50 ms. That is O(stored sections) per publish, and it slows ingest (and so fill speed). It is not on the render thread.
- **Next step:** Have `DimensionLodStore` keep the snapshot as an `Arc<CoverageSnapshot>` and update it in place (`Arc::make_mut`) where `complete_sections`, `partial_column_stacks` and `terminal_coarse_targets` change. `publish_dim_status_delta` then only clones the `Arc`. Check: the actor's `ActorPublishUs` counter in the frame log during a `/tp` fill.

### 15. Minor
- `lod_reset.csh` clears `2*misc.x` translucent commands even when compaction is on. The cost is tiny.
- The opaque LOD shader uses `discard` for dither and cutout, so it gets no early-Z. That is inherent to the dither fade.
- Shader-pack prelude: per-vertex `!keep` collapses wall quads whose corners disagree into slivers.
- The far-ring worker calls `needed_tiles(...).contains(..)` per finished tile (`far_ring.rs` `worker_loop`), which allocates the whole needed list for one membership test. That is on a worker, so it is cheap to leave.
- The far ring now issues up to about 16 draws per level and pass (one per visible block row, item 6). If the engine's per-draw cost ever shows up, merge rows whose gap is small.
- Dead code reported by the compiler:
  - `far_gen_gpu.rs:76`: field `key` is never read
  - `gpu_arena.rs:606`: `Slot.complete` is never read
  - `mesh.rs:261`: the `rows` assignment is never read
  - `octree.rs:1427`: unused `SAND`
  - `pipeline.rs:14`: unused import `SectionQuads`

## Checked and found correct
- `lod_ssao_apply` UVs: `gl_FragCoord / (2 × SSAO size)` maps full-resolution pixel `p` to SSAO texel `p / 2` exactly, odd viewports included. The first pass listed this as a bug; it isn't one.
- `lod_select` facing and visibility logic (face ids 0..5 = -Y,+Y,-Z,+Z,-X,+X)
- The items buffer size (3 × sections)
- Sort-key bit layout
- `gpu_arena` slot allocation and reuse
- Chain node lifetime

## Reviewed in the second pass
- `far_ring.rs`, `far_gen_gpu.rs` (job dispatch, readback, program upload), `ds_far_gen.csh` (ring cell encoding, tag/slot maths against `far_ring_geom.glsl`: consistent), the ingest actor loop (`pipeline.rs` ~1479–2192), the mesh worker, `client_tick_body` and `pipeline::client_tick`, `bluemap_feed::tick`, the octree-sync server path in `network.rs`, sky light of water columns in `octree_ingest.rs`.
- Found correct: ring sample tags and toroidal slots agree between the generator and the vertex shader; the mesh worker skips superseded jobs before meshing; the actor's control queue survives `ClearAll`, so a queued answer is never lost.
- `ds_far_gen.csh` keeps `float v[256]` per invocation (1 KiB of private memory, so it spills). That is inherent to the node-program interpreter and is paced by the GPU budget, so it is not listed as a bug.

## Not reviewed
Next step for a third pass: these files, then item 17.
- `api.rs`, `bakery.rs`, `bluemap.rs`, `canopy.rs`, `colors.rs`, `commands.rs`, `config.rs`, `dh_v2.rs`, `kept.rs`, `mesh.rs` (beyond the light fallback), `mesh_queue.rs`, `octree.rs` (beyond `mip_voxels`), most of `octree_ingest.rs`, `resource_colors.rs`, `storage.rs`, `fill_trace.rs`, `gen_worker.rs`, most of `lod.rs`. None of these runs on the render thread per frame, except through the paths reviewed above.
