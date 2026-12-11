# DS auto detail distances

## What
- Setting "Detail Distances" (Auto default, or Manual) and "Sharpness" (1-8 px, default 2).
- Auto: k = H / (2 tan(fov/2) * sharpness) blocks (385 at 1080p, 70 deg, 2 px). Level n splits to n-1 inside 2^n * k.
  Detail 1 never starts inside the vanilla floor (rd + 12 chunks); no ring passes the LOD render distance.
  Height/FOV changes under 5% are ignored; split hysteresis is 10%. Before a client frame reported the screen,
  and in Manual, the Horizontal Quality distances apply. Quality commands and presets switch to Manual.
- Surface-only ring (part C): `DhConfig::surface_only_beyond`. Auto with a screen = ceil(k/16) chunks, at least the
  vanilla distance; Auto without a screen = rd + 32; Manual = the setting, 0 = no full-detail ring.
- Coarse-first fill of detail-0 leaves (part B): leaves that want a full-detail stage are surface sampled first
  (TreePass::Deferred), kept in a per-dimension pending set (tree_upgrades.txt beside the regions), then re-requested
  at full detail in desired order using at most half the workers. This is the LOD fill only; the far ring (ds-far-ring)
  already fills coarse-first on its own.

## Tests
`cargo test --profile fast -p distantsunrises --lib`: 257 pass after merging ds-perf (bc320cf3e3).

## Open
- No screenshots/benchmarks taken for Auto vs Manual; the Auto sizes follow the formula only.
- FOV is read from the client option each tick; dynamic FOV effects (sprint, zoom) are under the 5% filter only if small.
