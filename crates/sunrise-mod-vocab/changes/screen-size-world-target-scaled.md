Set `Globals.ScreenSize` by frame phase on both plain and shader-pack routes: the active world
target's dimensions throughout the world phase (including frame-graph offscreen and compute
passes) and the window dimensions during GUI/HUD. Fixes `gl_FragCoord.xy / ScreenSize` on plain
render-scaled frames and removes the pack-only `ScreenSize` patch. Note: resource-pack
`core/rendertype_lines` shaders (`core_lines.rs`) previously received the window size on scaled
plain frames and now receive the world target size (so at scale 0.5 a pack-drawn world line is
`LineWidth` world-target pixels wide, upscaling to 2x wider on screen without sub-pixel dropout;
built-in WGSL block outlines and hitboxes are unaffected).

Under render scaling, world-pass mod shaders and frame-graph offscreen/compute passes now see
the world target's pixel dimensions in `Globals.ScreenSize` on both plain and shader-pack routes
(so `gl_FragCoord.xy / ScreenSize` covers `[0, 1]` identically across scales and routes), while
GUI/HUD draws continue to see the window dimensions.
