# DS water seam and open section edges

## Water seam (vanilla / LOD water)
Cause found by reading the code: the LOD fragment mask (`vanilla_mask_chunks`) is the loaded disc minus one margin
chunk, so LOD is drawn over vanilla's last chunk ring. For opaque terrain that is harmless; for translucent water both
layers blend there (water over water), a darker band at the seam.
Fix (quad fragment shader): translucent LOD fragments use mask + 1 chunk, i.e. they hide over the whole loaded disc. Opaque
LOD keeps the margin so no hole can open.
Shots (seed 1234, RD 12, ds_shots.py views 09/10), before vs after, paths under this worktree:
`run/ds-shots/before/shots/` and `run/ds-shots/after/shots/` (untracked). In 10-edge-y100 the stepped, contoured light
bands before become smooth curved bands after; the 09-sea-level shot is the same (no visible seam either way).
A faint straight brightness step remains across the water at about 1/3 screen height in both; it is not the vanilla
mask edge (it did not move) and is probably fog/water depth tint of the far LOD.

## Open section edges showing stone
Not fixed. Lead from the mesher (mesh.rs): detail-0 solid side faces into unloaded (None) neighbours and solid faces
into unwritten air (light 0) are emitted, so a section whose neighbour has not been written shows its stone cut face.
Neither view showed it after the spawn fill (fill done = neighbours written), so it is a transient while filling. A
fix (skirt faces with the column's surface model, in both meshers) needs a fill-time shot view to verify.
Decision needed from the user: whether the transient matters enough to risk holes (skipping those faces shows sky
through the edge instead of stone).

## Tests
`cargo test --profile fast -p distantsunrises --lib` unchanged (shader-only change). bench/stutter numbers not
measured (render-only change in one shader branch).
