# Plan: overscan (no unfilled LOD at the screen edges when turning)

Research only: no code was changed. Line numbers are from `801c1a1b`. `far_gen_gpu.rs` has
uncommitted edits from the other session; nothing here touches it.

## What I found

**Culling is not the cause.** Both draw paths cull every frame with the current frame's camera,
and conservatively, so nothing is missing for a frame when you turn:
- Far ring: `prepare` gets `CameraMatrices::from_camera(event.view.camera)`
  (`extras/mods/distant-sunrises/src/lib.rs:129/150`). It builds side planes with
  `frustum_planes` (`far_ring_gpu.rs:423-428`) and tests block bounds widened by the sink and
  curvature (`visible_ranges`, `far_ring_gpu.rs:380-415`, called at `750` and `778`).
- Octree LOD: the GPU `lod_select` pass gets the same frame's planes (`render_bridge.rs:179-185`,
  `1511-1520`; shader `assets/distantsunrises/shaders/compute/lod_select.csh:13,111`) and writes
  the indirect draws in the same frame, before the opaque stage (`render_bridge.rs:1535`).
  Detail is chosen by distance only (`refine`, `lod_select.csh:68`, `gpu_arena::wants_refine`).
- Nothing culls with an earlier frame's view (no occlusion or Hi-Z from the previous frame).

So a bigger render target or a wider culling frustum would cost GPU time and fix nothing.

**What does depend on the view direction is fill order.** Data for directions you are not
looking at is produced later, so turning during a backlog (after `/tp`, flying, or a fresh
start) shows holes or coarse LOD:

1. **The look cone**, `lib.rs:2772-2778`:
   `half = 0.9 * fov + 20°` (as a half-angle; `fov` is vanilla's vertical FOV), horizontal
   direction only, pitch ignored, aspect ratio guessed.
   At FOV 70 on 16:9 the real horizontal half-angle is 51°, so the cone (83°) already has ~30° of
   margin. On 32:9 it is about 15°. Turns larger than that during a backlog run into areas that
   were pushed back.
2. **Far-ring tiles**, `far_ring.rs:1229-1232`: any tile outside the cone (past the nearest
   two tiles) gets a hard **4x** distance penalty. The test uses the tile's **centre** only, so
   a tile whose edge is on screen but whose centre isn't is pushed back.
3. **Tree areas**, `tree_lod.rs:310-312`: same thing with a **3x** penalty, also centre-only.
   A 128-block area at 128 to 200 blocks spans 25 to 35° either side of its centre. That is about
   the margin, so areas at the screen edge are the first to show up late.
4. **The zoom cone** (spyglass, or FOV below ~47°), `lod.rs:705-731`: half-angle
   `fov * 0.8`, at least 12° (`lod.rs:726`), with yaw rounded to 5° buckets (`lod.rs:689, 722`).
   The rounding alone can put the cone up to 2.5° off. At spyglass FOV the screen's
   half-width (about 9°) plus 2.5° leaves about 0.5° of margin. When you turn while zoomed,
   sections at the edge sit at normal detail until the plan is rebuilt (`desired_cache_matches`,
   `lib.rs:1129`) and their detail-0 sections are generated.
5. The octree fill order (`fill_order_key`, `lod.rs:870-889`) is distance-only, like vanilla's
   own section compile order, so it has no directional bias. No change.

## Cheap version first (CPU only, no extra GPU work)

| # | Change | Where |
|---|---|---|
| 1 | Use the real horizontal half-angle: `atan(tan(vfov/2) * aspect)`. Aspect comes from `host.window_size()`, already read in this tick at `lib.rs:2712`. Add a margin `OVERSCAN_DEG = 25`. Widen by `1 / cos(pitch)`, capped at 180°, so steep up/down views count every direction | `lib.rs:2772-2778` |
| 2 | Turn lead: keep last tick's yaw in `DhState` (beside `st.camera`, `lib.rs:2755`). Get `rate = Δyaw / tick`, wrapped. Rotate the look direction by `rate * LEAD / 2` and widen `half` by `abs(rate) * LEAD / 2`, with `LEAD` = 10 ticks (0.5 s). The cone then runs ahead of the turn | `lib.rs:2755`, `2772-2778` |
| 3 | Test whole tiles, not their centres: subtract the tile's angular radius, `asin(min(1, half_diagonal / d))`, from its angle before comparing (as `ZoomCone::covers` already does with `atan(radius / dist)`, `lod.rs:756`). Pass the look as an angle (or keep the cosine and compare `acos`) | `far_ring.rs:1229-1232`, `tree_lod.rs:310-312` (radius `AREA_BLOCKS * √2 / 2`) |
| 4 | Graded penalty instead of a hard step: `factor = 1 + k * clamp((angle - half) / 60°, 0, 1)`, with k = 3 for tiles and 2 for trees. Just past the margin is barely delayed; behind you is still last | `far_ring.rs:1231-1232`, `tree_lod.rs:311-312` |
| 5 | Zoom cone: half-angle `fov * 0.8 + 2.5° + 5°` (bucket rounding plus margin). When rebuilding the plan, keep the old cone while the yaw stays inside it (hysteresis), so small turns don't replan | `lod.rs:726`; `lib.rs:1129-1147` (`desired_cache_matches`) |

Changes 1 to 4 only change the **order** of work already queued. Nothing more is generated or
drawn.

**Cost:** a few floating-point operations per tile in `missing_tiles` (already a full pass per
call) and per area in `next_area`. Well under 0.1 ms; GPU unchanged. The trade-off: the
wider "on screen" set takes longer to fill. With 25° of margin plus the lead, that is about 15 to
25% more on-screen area in the first wave after a `/tp`, so the view straight ahead fills
correspondingly later.

Change 5 costs more detail-0 sections, only while zoomed. The cone's area grows by the ratio of
the angles, about 1.6x at spyglass FOV (12° → ~19.5°). That's fine: it was 2.5° from the edge.

## If that's not enough (only then)

- **Wider culling frustum.** Only needed if a culling or selection step ever moves to an earlier
  frame (async readback). Build the planes from a projection with x and y scaled by
  `1 / (1 + m)` (`frustum_planes` in `far_ring_gpu.rs:423` and `render_bridge.rs:179`). It draws
  about `(1 + m)²` times the off-centre blocks. Today it would only add GPU work.
- **Bigger render target:** not needed; nothing is missing for a frame at draw time.

## Quick checks

1. **Unit tests** (mod crate, CPU only):
   - `far_ring` `missing_tiles`: a tile whose centre is 5° outside the cone but whose edge is
     inside should get factor 1.
   - `tree_lod::next_area`: with a yaw rate, an area just ahead of the turn should be picked
     before one at the same distance just behind it.
   - `ZoomCone`: a section 1° inside the screen edge after a 2° turn should still be covered
     (the case today's 12° cone misses at spyglass FOV).
2. **In game, backlog turn:** `/tp` 3000 blocks away, look north for 3 s, then turn 90° and 180°.
   Watch `/ds status` (`trees_missing=`, `tree_lod.rs:989`) and the frame log's `RingMissing`
   gauge (`far_ring.rs:1298`). Count the seconds until no holes are visible at the screen edge.
   Compare before and after with the same seed and the same `/tp`.
3. **Spyglass:** zoom on a distant ridge and pan slowly left and right. Before the change, the
   edge sections stay coarse for a moment after each 5° step; after it they shouldn't.
4. **Regression:** time to fill the view straight ahead after a `/tp` (same gauges) should get at
   most ~25% slower.
