# Distant Sunrises: implementation progress

Plan sources: OPTIMIZATIONS.md (O1..O21), GPU-AUDIT.md (A1..A12), PLAN-exact-near-lod.md,
PLAN-key-placement.md section 10, PLAN-overscan.md, PLAN-dither-transition.md, REVIEW.md.

Checks: `tools/ds_far_fill.py --quick --frame-log --no-poll` (the scratch wrapper passes
`--tp-x -40000 --tp-z 40000 --y 140`, shots 1/3/8 s), output in `run/shots/<date>/<run>/`.
Resources: `C:/Users/Daniel/source/ds-review/.local/sunrise-client/26.3`. Pack: fluxxy_shader-1.0.0.zip.
Build: `sh tools/ds_build_bench.sh <label>`. Numbers: frames from the /tp on (worst, 1% low fps,
median), ring full = last frame with `g_ring_missing > 0`.

## Baseline (bcc16d7b)

| run | ring full | worst | 1% low | median |
|---|---|---|---|---|
| pack, (20000, 0) y 300 | 10.4 s | 389 ms | 5.3 fps | 14.6 ms |
| no pack, (-40000, 40000) y 140 | 12.0 s | 77 ms | 26.9 fps | 8.9 ms |

## Done

1. White ring (step 1). `far_ring_geom.glsl`: cells of 1-8 blocks cover their sample's blocks
   (`far_align`, they sat half a cell towards -x/-z); hidden only when the whole footprint is in
   drawn chunks; GPU ring at the real height (was 1 block low; octree path keeps the block);
   walls at vanilla's edge and at a finer level's hole edge stay while the far cell draws (they
   belonged to the hidden cell, so the +x/+z edges showed sky); past the 81x81 bitmap vanilla's
   disc decides. No pack: ring full 12.0 s, worst 149 ms, 1% low 21 fps (noise vs baseline).
   Pack: 12.0 s, worst 249 ms, 1% low 8.2.

## Next

Step 2 (stutters), then the rest of the user's list in order.
