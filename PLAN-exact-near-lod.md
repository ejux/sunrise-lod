# Plan: exact near LOD (Distant Sunrises)

Research only: no code was changed, nothing was built or run. Every cost below is an estimate
from the code and says how to check it. Paths: `ds/` is `extras/mods/distant-sunrises/`,
`gen/` is `crates/sunrise-world/src/worldgen/`, `core/` is `crates/sunrise-core/src/`,
`csh` is `ds/assets/distantsunrises/shaders/compute/ds_far_gen.csh`. Context: `OPTIMIZATIONS.md`
(items cited as O1..O21) and `PLAN-key-placement.md` section 10 (rule G).

## 0. Summary

- Today every near level draws **`sloped_cheese`'s refined zero crossing**, a float about half a
  block from the real top, with heights (not densities) interpolated between lattice columns, no
  caves, no aquifer, no carvers, no structure beard, sea water at a fixed `y = 63`, and surface
  rules with hashed stand-ins for vanilla's random. Section 3 lists 27 differences.
- The real terrain's top is decided by **densities on the 4 x 8 x 4 noise lattice**, interpolated
  per block in a fixed order (`core/density/interpolation.rs:361-440`). Evaluating
  `final_density` on that same lattice, once per lattice column, and then running the real per-block
  interpolation reproduces the real top. That is fix O1 taken one step further: the lattice pass
  stores **density columns**, not heights.
- **Exact is cheaper than today.** Today each ring cell runs 5 surface evaluations of 4 corner
  searches (O1, O2). An exact cell is one point sample at the cell's lattice corner, and the corners
  are shared. Levels 0-3 (1 to 8 blocks, to ±2,040 blocks) go from about 6.9M corner-search units to
  about 1.3-1.9M, the whole fill from 12.8M to about 2.5-4.3M (with O2 for the far levels):
  roughly 2-3 s of GPU work against the 5 s target (section 6).
- The GPU cannot match the CPU's `f32` noise bit for bit at a reasonable cost (the CPU computes
  coordinates in `f64`, the GPU in 16.48 fixed point; GPU division is not correctly rounded). So
  exactness is **certified, not assumed**: every decision the GPU takes (solid or not, biome,
  aquifer, rule noise ranges) carries a margin. A column whose margin is under the GPU's error bound
  is flagged and recomputed on the CPU with the real samplers. The expected flag rate is 0.01-0.3%
  of columns (measure first, step 1).
- **Where exact ends:** levels 0-3 (spacing 1-8 blocks) and the tree ground. From 16 blocks
  (level 4) the far terrain takes over unchanged (majority of sub-samples, band limit; with O2).
- Water becomes exact per column (aquifer port), which needs a per-cell water surface in the ring
  sample (section 5.7). Carvers and structure beards are seed-only CPU inputs uploaded per tile.
- With exact ground, rule G's LOD trees equal the real trees by construction (section 7).

## 1. Definition of "exact"

A near-LOD sample at block column `(x, z)` is exact when it equals the real chunk's column **after
the Carvers stage plus `freeze_top_layer`** (`gen/generator.rs:3512-3516`: biomes, noise fill and
aquifers, surface rules with extensions, carvers):

- `top`: the highest non-air, non-fluid block's `y + 1` (`OCEAN_FLOOR_WG`),
- `block`: that block's state (and, for the tree ground, the 4 blocks under it),
- `water`: the highest fluid block's `y + 1` and kind (water, lava), if any lies above `top`,
- `biome`: the biome at the top block, and the blended tint the renderer gives it,
- `frost`: snow layer or ice from `freeze_top_layer`, vanilla's last decoration feature.

Trees come from rule G on this ground (section 7). Other decoration (grass, flowers, boulders,
disks, springs, icebergs, ice spikes, lava lakes, structures' blocks) is out of scope here: the
real chunk shows it and the LOD doesn't. Section 9 lists the ones that change `top` or `block`
and what each would cost.

At spacing `s > 1` a level is exact when each of its samples equals the real column **at the
sample's own position** (`x = i * s`). Samples of level `k` are a subset of level `k - 1`'s
(spacings are powers of two, windows nest), so a sample never moves or changes when a finer level
or the real chunk replaces it. The ground between samples can't be shown at that spacing; nothing
can make that block for block.

## 2. How the real game builds a column

1. **Biomes** (`ProtoStage::Biomes`): per quart, the six climate fields at the quart's block
   position, nearest parameter point (`gen/climate`). Blocks read biomes through the zoom
   (`BiomeZoom::quart_at_block`, the fiddled 3D Voronoi).
2. **Noise fill** (`gen/terrain.rs:772-940`, `fill_noise_inner`): `final_density.sample_volume`
   over the chunk at 1-block steps. `final_density` (prepared data,
   `worldgen/density_function/overworld/final_density.json`) is
   `add(min(squeeze(interpolated(mul(blend_density(slide(range_choice(sloped_cheese, ..,
   min(sloped_cheese, 5 * entrances), caves))), 0.64))), noodle), beardifier)`: the 0.64 is
   **inside** `interpolated`; squeeze, the min with noodle and the beardifier are **outside** it,
   per block. Everything inside `interpolated` is evaluated **only at the 4 x 8 x 4 lattice
   corners** and filled per block by `InterpolatedSampler::fill_cell`
   (`core/density/interpolation.rs:361-440`): lerp in Z, then X, then Y by **repeated addition**
   from the cell bottom (`value += increment`, whose rounding the code notes is observable); then
   squeeze, min with noodle, plus beardifier. All in `f32`. A block is solid iff its density is
   `> 0`.
3. **Aquifer** (`gen/aquifer/noise_based.rs:625-750`), for every block with density `<= 0`: above
   `skip_above_y` (from the highest 4-block-quantized preliminary surface over the chunk plus a
   9-block border, `:237-248`) the global fluid (water up to sea level 62, lava under -54); else the
   4 nearest of 12 randomized cell centres (16 x 12 x 16 grid), each cell's status from
   `compute_fluid` (`:482-533`: preliminary surface at 13 offsets, floodedness, spread and lava
   noises), and between unequal statuses a **barrier** (`:585-624`) that can turn the block solid.
   So inland valleys under sea level can be dry, ponds can sit above sea level, and barriers can raise
   the top.
4. **Surface** (`gen/material_stage.rs:442-610`): per column, the steepness gradient from the
   chunk's `WORLD_SURFACE_WG` heightmap, **clamped inside the chunk** (`:482-491`); surface depth
   from the surface noise and a positional random (`:787`); then a walk down the column with
   `stone_above`, `stone_below` (distance to the run's bottom), `water_height` (the fluid surface
   directly above), the minimum surface level (`floor(preliminary) + depth - 8`,
   `gen/material_condition.rs:245-259`), and the biome at each block. Plus the two **column
   extensions**: eroded badlands pillars (`:465`) and frozen-ocean icebergs (`:609`), which raise
   the top.
5. **Carvers** (`gen/carver.rs`, `gen/carver/generation.rs:157-196`, `gen/carving.rs:65-170`):
   cave, extra cave and canyon tunnels from every start chunk within 8 chunks. Their paths come from
   the seed alone; the carving asks the aquifer for each carved block (water, lava or air) and puts
   the biome's top material back on dirt that a carved grass block exposed.
6. **`freeze_top_layer`**: snow where the height-adjusted temperature (with the temperature noise
   above `sea + 17`) is under 0.15, ice on cold water sources.

## 3. How the LOD builds each near level today, and every difference

The default path (`octree_lod` off) is GPU-resident: `far_ring.rs` levels `k = 0..` at spacing
`2^k` blocks, window ±255 samples, each level's hole the next finer window (`ds/src/far_ring.rs:29-50`).
Samples come from `csh` ring jobs; trees grow on readback tiles (`ds/src/tree_lod.rs:421-520`).
The CPU paths are the fallback and the octree path: `surface_level_grid` (`gen/generator.rs:2717`,
the same far surface as the GPU), `lod_grid` (`:2852`, octree sections), `surface_sample`
(`:2633`) and the tree stand-in ground (`:3702-3836`).

| # | Difference | Where | Effect on the near levels |
|---|---|---|---|
| **Height** | | | |
| D1 | The surface is `sloped_cheese`'s zero crossing, not `final_density`'s: no cave entrances, noodles, slide or blend | `gen/generator.rs:3197-3225`, `:658` | cave mouths and noodle cuts at the surface are missing; top up to a block off elsewhere |
| D2 | The crossing is refined linearly to a float, not the real top block | `csh:376`, `core/density/surface.rs:40-63` | height off by a fraction to ~1 block (O-table: "about half a block low on average") |
| D3 | Heights are interpolated between the 4 lattice corners (`INTERP` of 4 `FINDTOP`s), not densities | `csh:337-343` (`o == 12`), `core/density/interpolation.rs:469-490` | wrong top between lattice columns, worst on slopes and cliffs (levels 0, 1, tree ground) |
| D4 | The corner-only path at spacing 4 and 8 floors the sub-samples to the lattice, biased -x/-z by half a cell | `ds/src/far_gen_gpu.rs:744-761`, `csh:800` | O "Correctness notes" |
| D5 | Each cell is the majority (water or land) of 4 sub-samples at ±s/4 plus the centre, at their mean height | `csh:796-847` | at levels 1-3 the cell isn't any real column; it shifts when the next level replaces it |
| D6 | The search starts at `preliminary + 48` and stops at the first crossing | `gen/generator.rs:3207-3225`, O8 | an overhang or terrain more than 48 above the estimate is missed |
| D7 | Height quantized to 1/8 block, float level | `csh:775` | harmless once heights are integers |
| D8 | No structure beard (villages, outposts flatten and raise ground) | the far program exports no beardifier; `OverworldGenerator::without_structures` in the tests | village areas a few blocks off |
| D9 | No carvers (ravines, carver caves opening at the surface) | nothing in the LOD | ravines missing; carved grass not restored |
| D10 | No column extensions (badlands pillars, frozen-ocean icebergs) | `gen/generator.rs:2696` (the shortcut comment); `csh` has none | pillars and iceberg tops missing |
| **Water** | | | |
| D11 | Water is `height < 63`, drawn flat at `y = 63` | `csh:531, 712, 731, 843`; `far_ring_geom.glsl:47-51`; `ds/src/far_ring.rs:52` | aquifer ponds above sea missing, dry valleys under sea flooded, lava under -54 missing |
| D12 | No aquifer barriers | — | barrier stone at the edge of ponds and seas missing |
| D13 | CPU `lod_grid` uses `DisabledAquifer` | `gen/generator.rs:2990` | same as D11-12 on the octree path |
| D14 | Tree ground: water fixed at `sea = 62`, three dirt under the top, no ponds | `gen/generator.rs:3786-3826` (`:3805`, `:3807`) | tree filters see the wrong water depth, soil and heightmaps |
| **Top block** | | | |
| D15 | Surface depth uses a hash, not vanilla's positional random | `csh:713` | `depth` off by one on some columns: dirt vs grass vs stone at rule edges |
| D16 | `vertical_gradient` uses a hash, not the positional random | `csh:651` | only where a gradient reaches the surface |
| D17 | `stone_below` is assumed large (64) | `csh:642` | thin shelves: sandstone vs sand and the like |
| D18 | Steepness from the lattice neighbours 4 blocks away, scaled, not the chunk-clamped `x ± 1`, `z ± 1` heightmap | `csh:859-861` vs `gen/material_stage.rs:482-491` | stone vs grass on mountain slopes (snowy slopes, jagged peaks) |
| D19 | `water_height` is sea level when under 63, else none | `csh:712` | wrong rule branch under ponds, and on dry ground below sea |
| D20 | The rules run at `floor(level)` of the float crossing, with the biome at `int(level)` | `csh:818, 821` | one block off when the crossing is off (D2) |
| D21 | `paint_column_spans` passes gradient (0, 0) on the CPU paths | `gen/generator.rs:1951` | no steep rules on the CPU paths |
| D22 | Ore veins in the surface walk (`veins_miss`) not modelled | `gen/material_stage.rs:559` | rare: a vein block exposed in a deep valley |
| D23 | `freeze_top_layer` temperature has no temperature noise above the snow line and no frozen-biome noise | `csh:598-606, 729-733` | snow line ragged in vanilla, straight in the LOD |
| **Biome and colour** | | | |
| D24 | Ring colour is block x biome from a table, no biome blend | `csh:735-779`, `ds/src/colors.rs` | tint steps at biome edges, where vanilla blends 5 x 5 |
| D25 | CPU `lod_grid` approximate: biome memo cells up to 16 blocks, coarse 64-block band search, Y lattice 16-32, material depth 2 | `gen/generator.rs:3024`, `:2932`, `:2915`, `:2912` | octree path only |
| D26 | Canopy stand-in tints and raises cells (`step > 4` tint; CPU raise on 32-128) | `csh:768`, `ds/src/far_ring.rs:63` | not terrain; levels 0-2 already skip it |
| **Precision** | | | |
| D27 | GPU noise is not bit-equal to the CPU: 16.48 fixed-point coordinates vs `f64`, non-correctly-rounded division in splines (`csh:211`), possible FMA contraction | `csh:94-104, 211-216`; `core/density/export_eval.rs` tests allow `2e-4` | a density near 0 can flip sign: rare wrong blocks even with every port right |

## 4. Where exact ends

| Level | Spacing | Window (blocks) | Replaced by real chunks? | Exact? |
|---|---|---|---|---|
| 0 | 1 | ±255 | yes, inside the view distance | **yes** |
| 1 | 2 | ±510 | yes at 16-32 chunk views | **yes** |
| 2 | 4 | ±1,020 | by level 1 when you walk | **yes** |
| 3 | 8 | ±2,040 | by level 2 | **yes** |
| 4+ | 16+ | ±4,080+ | by level 3 at ~2-4 km | no: far terrain |

Why stop after 8 blocks:

- Pops only show where something replaces a sample: real chunks (levels 0-1) and the next finer
  level. With nested exact samples, levels 0-3 never move a sample. The 3 → 4 border sits 2 km out.
- Point samples alias. A 6-12 block river falls between 16-block samples and flickers with the
  camera; that's why D5's majority rule exists. At 8 blocks most rivers are still caught.
- The per-sample extras (aquifer cells, carver lists, steep neighbours) grow with the area covered.
  At 16 blocks the window is 64k chunks of carver starts.
- Cost is not the limit: an exact sample costs about the same as a far sample after O2. If testing
  shows level 4 flickers no more than today, it can join later by moving one constant.

The far terrain (level 4 up) keeps `sloped_cheese`, the majority rule and the band limit, with O2.

## 5. The design

### 5.1 Lattice pass (exact heights: D1-D7)

For each ring job at levels 0-3 and each tree-ground tile, first dispatch over the **4-block lattice
columns** covering the job plus a 1-column border (plus 4 for aquifer offsets, 5.4):

1. Evaluate the 2D parts once (O1's scratch-buffer pattern).
2. Find a **sound upper bound** (D6): the highest lattice `y` where `final_density` can be `> 0`.
   `final_density <= squeeze(0.64 * slide(sloped_cheese)) + max(beard)`: the min with noodle only
   lowers it, squeeze keeps order, and the beardifier is added after both, so it must be bounded
   separately (0 with structures off; step 9 adds its maximum). `sloped_cheese` is the 2D
   depth/factor/jaggedness term plus `base_3d_noise`, whose maximum the interval code already gives
   (`core/density/interval.rs`). Open: `range_choice`'s in-range branch is
   `min(sloped_cheese, ..)`, but its out-of-range cave branch (where `sloped_cheese >= 1.5625`) is
   not obviously `<= sloped_cheese`; check it or bound it with its own interval before trusting
   the bound. So the bound is computed with no 3D noise; start at the highest
   lattice `y` where it is `> 0`. Usually a few cells above today's `preliminary + 48` start,
   sometimes below it (measure; O8 then becomes moot).
3. Step down the 8-block lattice evaluating the **interpolated node only**
   (`mul(blend_density(..), 0.64)`, not the whole `final_density` and not `sloped_cheese`) at
   lattice rows, until some block of the cell can be `> 0` after squeeze, min and beard, then
   **K = 6 more cells** (48 blocks). Store `top_cell` and the K + 1 corner values of that node.
   Interpolating whole `final_density` values would smear noodle, squeeze and beardifier across
   the cell, which vanilla does not do. Today's `INTERP` (`export_eval.rs` near line 349) snaps
   only X and Z, so the Y part must come from the column pass's `fill_cell` walk.
4. Also store the preliminary surface (`floor`, 4-block quantized as `noise_based.rs:297-305`
   reads it) for the aquifer and the minimum surface level.

Scratch: 4 + 7 x 4 bytes a lattice column, about 30 KB per 32 x 32-sample job at levels 2-3.

### 5.2 Column pass (D2-D5, D15-D21)

One thread per sample. For a sample at `(x, z)` in lattice cell `(cx, cz)`:

1. Start at `max(top_cell)` over the cell's 4 corners (no block above it can be solid: trilinear
   weights are convex, `fill_cell`'s rounding can't make a non-positive pair positive, and the
   lattice bound already includes `max(beard)`). Walk down block by block with **`fill_cell`'s
   exact arithmetic** on the stored interpolated-node corners: Z first, then X (`fill_cell`'s
   order; today's `INTERP` mixes X then Z, which rounds differently), then `low + increment`
   repeatedly from the cell bottom, `inverse` multipliers, no division, all `precise` (no
   contraction).
2. Per block: `d = min(squeeze(v), noodle) + beard`. Noodle is evaluated only inside its own
   height band (a bounds test skips it for most surface blocks); beard is 0 with structures off.
   The first `d > 0` is the top. If the walk leaves the K-cell window, flag the column (5.5).
3. Above the top, ask the aquifer (5.4) for each block up to the possible fluid level. Barrier
   solids raise the top.
4. Biome at the top block (zoom + climate; climate per quart is shared through a small per-job
   table). Surface rules at the top block with the real inputs: vanilla's positional random
   (Xoroshiro, integer only, D15-D16), `stone_below` from the walk (D17), `water_height` from 5.4
   (D19), steepness from the real `x ± 1`, `z ± 1` tops clamped to the chunk (D18), which at levels
   0-2 are neighbouring samples or columns of the same lattice cells, and at level 3 need up to 3
   extra lattice columns (only when a rule asks, as `csh:869-872` does now).
5. Extensions (D10): eroded badlands and frozen ocean, ported from `gen/material_stage.rs:465, 609`
   (2D noises, a few lines each).
6. Frost (D23): the height-adjusted temperature with vanilla's temperature noise (a fixed-seed 2D
   simplex) and the frozen-biome noises.
7. Levels 1-3 drop the sub-samples and the majority rule (D5): the sample is the column at
   `(i * s, j * s)`. That also removes D4.

Level 0 tiles and tree tiles read back 3 words a sample: `top`, `block | biome`, `water top | kind`.

### 5.3 Certification and the CPU fallback (D27)

Each decision keeps a margin, and the sample is flagged when a margin is under the bound for that
quantity:

| Decision | Margin |
|---|---|
| top block | `d(top) > ε` and `d(top + 1..start) < -ε` for every block the walk read |
| biome | each climate value farther than `δ` from its quantization edge, or the best fitness beats the second by more than the change `δ` can make |
| aquifer | `density + s * pressure`, the floodedness and spread thresholds, `abs(lava) > 0.3`: each `> ε_a` from its edge |
| rules | noise ranges, `depth`'s `int()`, band rounding, temperature vs 0.15 |

`ε` comes from measurement: extend `DS_FAR_GEN_VERIFY` (`ds/src/far_gen_gpu.rs:126-162`) to report
the largest `|gpu - cpu|` of `final_density` at lattice corners, per seed, and set `ε` to 4x the
worst seen across the seed set. The slope of `final_density` near the surface is about 0.05-0.1 per
block, so a flag rate of about `2ε / 0.07` columns: 0.03% at `ε = 1e-5`, 0.3% at `ε = 1e-4`.

Flagged samples go to an append buffer (atomic counter + `(level, i, j)`), read back each frame (a
few hundred bytes). A worker computes them with the real samplers (`exact_column`, 5.6) and writes
the result into the ring slot through the existing CPU sample upload (`Sample::gpu_words`). The
ring shows the GPU's value until then (it is right in most flagged cases anyway).

Bit-exact GPU noise (soft `f64` coordinates, correctly rounded division) is the alternative. It
would make the fallback almost unused but costs 2-4x on every noise layer and depends on the GLSL
compiler honouring `precise`. Not worth it unless the flag rate comes out high.

### 5.4 Aquifer port (D11-D13)

The aquifer runs only for the air blocks between the top and the highest fluid level the column's
cells allow (none above `skip_above_y` or above sea level when every cell is global).

- **Cell status pass**, per job: for every aquifer cell (16 x 12 x 16) whose centre can matter to
  the job's columns near their tops, `compute_fluid` (`noise_based.rs:482-533`) with the preliminary
  surface from 5.1's table. A few dozen to ~1,000 cells a job.
- In the column pass: `closest` (12 candidates, 4 nearest) and `resolve` (`:650-750`), the barrier
  noise only when `|q| <= 2`.
- `skip_above_y` is per **chunk** (`:237-248`), computed from the same preliminary table.
- The aquifer noises (barrier, floodedness, spread, lava) are ordinary density nodes: they export
  through the same `Exporter` as the surface program.

### 5.5 Carvers (D9)

Carver paths depend on the seed only. A CPU worker, per region of 8 x 8 chunks, runs every start
chunk's carvers (`gen/carver/generation.rs:32-56`) and keeps the spheres/ellipses that can reach
the surface (top of the sphere above the region's lowest preliminary surface minus the walk depth).
Cached in RAM per region, cheap enough not to need disk. Each job uploads the list that touches
it (usually 0-20 entries). In the column pass a carved block is air, water or lava by the aquifer at
density 0 (as `gen/carving.rs:139`), and the grass restore of `top_material_cell` runs on the
exposed dirt. A job waits for its region's list (it is ready long before the GPU reaches it).

### 5.6 Structure beards (D8)

Villages, outposts and trail ruins add the beardifier at lattice corners. The generator already
computes structure starts. A worker computes the starts that can touch the window (their placement
grids are coarse), and the job uploads piece boxes and junctions within 12 blocks. The lattice pass
adds the beard term at each corner. Until a region's starts are known its jobs near a candidate
start wait; elsewhere nothing changes. Cost: a few hundred starts for the window, assembled once.
This is the last port in the order: it touches few columns.

### 5.7 Ring sample with water (D11, D14)

Today a water cell stores the floor height and is drawn at `y = 63`. With exact water the surface
varies. Keep the 8-byte sample: for water cells, store the **water surface** in the height field
and pack the water tint as RGB565 plus an 8-bit **depth** to the floor in the colour word. The
water pass draws at the cell's height (`far_ring_geom.glsl:47-51` reads it instead of
`FAR_SEA_TOP`), the floor pass at `height - depth`. Lava is a land cell with the lava colour.

### 5.8 Biome blend (D24)

Real chunks tint grass, foliage and water by the average over the client's blend radius (default
5 x 5 columns). The column pass already has the biomes of its lattice cell's quarts. For level 0 the
neighbours are in the job (+2 border); for coarser levels the 5 x 5 around each sample costs 25
zoom lookups on the shared quart table. Swamp grass noise and dark-forest tint as vanilla.

### 5.9 `exact_column` on the CPU

The fallback and the test oracle. For `(x, z)`: `noise_column` (`gen/generator.rs:1561`, already
the real aquifer and the real interpolation), the steep neighbours from the same, the extensions,
carvers from the region cache, the surface walk (`build_surface_shared`), freeze. Its test is
"equals `generate_proto` (`gen/generator.rs:3514`) for every column of the chunk".

### 5.10 Reuse and caching

- **Real chunk data**: when a client chunk unloads, write its 256 columns (by
  `MOTION_BLOCKING_NO_LEAVES`, so tree LOD boxes don't double) into the level 0 ring and its
  every-other column into level 1. It is exact by definition, includes the player's edits, and costs
  no GPU generation. The CPU tile path already does this for the octree path
  (`ds/src/far_ring.rs:1636-1690`, `REAL_LOD_LEVELS`); the GPU path has no equivalent yet.
- **Disk cache**: exact samples depend only on the seed and generator version. Reading tiles back
  (8 KB each) and storing them per seed would make a /tp back to a visited place free. Not needed
  for the target; add it if returning to places matters.

## 6. Cost

Unit `U`: one corner `FINDTOP` over `sloped_cheese` (O's table: about 12.8M of them, about 9 s of
GPU work, so about 0.7 µs each). An exact lattice column is a search over `final_density`, which
also evaluates cave entrances and noodles near the surface: assume 1.5-2.5x the work per step and
about the same number of steps (5.1.2), so `E ≈ 1.5-3 U`. Per-column work (walk, rules, biome,
aquifer near water, blend) is assumed 0.1-0.3 U.

| Level | Samples | Lattice columns | Today (U) | After O1 (U) | Exact (U) |
|---|---|---|---|---|---|
| 0 | 261k | 16.6k | 1.0M | ~0.07M | 25-50k + 26-78k = **50-130k** |
| 1 | 196k | 49k | 3.9M | ~0.05M | 74-147k + 20-59k = **95-210k** |
| 2 | 196k | 196k | 1.0M | ~0.5M | 294-588k + 20-59k = **310-650k** |
| 3 | 196k | 196k | 1.0M | ~0.5M | 294-588k + 20-59k, steep neighbours up to +0.3M = **310-950k** |
| 0-3 | | | **6.9M** | **~1.1M** | **~0.8-1.9M** |
| 4-9 | | | 5.9M | | 1.2-2.4M (O2) |
| total | | | **12.8M** | | **~2.0-4.3M: 1.4-3.0 s** |

The steep neighbours at level 3 only run where a rule asks (mountain biomes); the upper figure
assumes it everywhere. Tree ground at 1-block spacing becomes nearly as cheap as today's 4-block
rough ground (lattice columns are the same; only the per-column part is per block), so
`EXACT = 320` (`ds/src/tree_lod.rs:42`) can grow to `REACH` and `ROUGH_STEP` can go.

CPU: carver lists for the ±2,040 window (~65k chunks, ~15% with a tunnel) about 0.2-0.5 s on one
core, cached per region and spread over the workers; structure starts a few hundred; the fallback
`exact_column` at ~0.2-1 ms each (a full `noise_column`) for 0.03-0.3% of ~850k samples, 250-2,500
columns: 0.05-2.5 s of one core, on workers, after the visible fill. The higher end means `ε` is too
loose: tighten the GPU path first.

Memory: lattice scratch ~1 MB per frame batch, aquifer cell table ~0.5 MB, flag buffer 64 KB,
carver/structure lists ~1 MB: under 5 MB VRAM and a few MB RAM. The ring keeps its size (5.7).

Frame time: each exact job becomes 2-3 dispatches (lattice, aquifer cells, columns), paced by
`GpuPace` (O7) in `U` units rather than cells. The flag readback and fallback uploads are tiny; the
fallback runs on workers. O6 (one dispatch per level) matters more with 3 passes a job.

Compiling the program to shader code (O12) is independent of exactness under 5.3 (it doesn't have
to be bit-equal, only inside `ε`), so it stays a later 3-10x speed item.

## 7. Trees: rule G

Rule G (`PLAN-key-placement.md` 10.4) decides each tree from "the seed and E's undecorated
terrain", in candidate mode with reads clamped to the chunk. The LOD runs the same function, so LOD
trees equal real trees exactly when the LOD's ground equals the real undecorated ground at the cells
the candidates read: top, top block and the blocks under it, water surface and depth, the two
`_WG` heightmaps, and no overhang in a crown.

- Today's stand-in ground (`gen/generator.rs:3786-3826`) is a float height, three dirt, water at
  62 (D14): not exact. Replace it with the level-0 readback of 5.2 (top, block, 4 blocks under,
  water top and kind) over the area plus a 1-chunk ring, as `WINDOW` (`ds/src/tree_lod.rs:33`)
  already asks.
- Chunks with a structure start or a carver opening in a tree's footprint still read real blocks
  that the stand-in builds from 5.5 and 5.6, so the same inputs serve both.
- The candidate list's earlier own-chunk features (lakes, rocks, disks, patches: key plan section 5)
  must run on the exact ground too. The disks also fix the sea floor's top block where they touch
  it (section 9).
- Rule G's outside test (step 4) needs only seed-derived positions: no extra ground.

So the order is: exact ground first (this plan, steps 1-6), then rule G in the generator, then the
LOD's stand-in reads the exact tiles. Each is testable alone (section 10).

## 8. Build order

| Step | What | Fixes | Gate |
|---|---|---|---|
| 1 | `exact_column` on the CPU + the comparison harness (10.1). Measure today's mismatch per category, and the GPU's `final_density` error at lattice corners (extend `DS_FAR_GEN_VERIFY`) to set `ε` | — | numbers in hand |
| 2 | Lattice pass with `final_density`, sound bound, column pass with `fill_cell`'s arithmetic, point samples at levels 1-3, integer tops. This is O1 with densities | D1-D7 | height mismatch = flagged only |
| 3 | Flag buffer + CPU fallback + certification margins | D27 | 0 unflagged mismatches |
| 4 | Surface rules exact: positional random, `stone_below`, steepness, water height, biome at the top block, extensions | D10, D15-D21 | top block = real |
| 5 | Aquifer port + ring water format | D11-D13 | water = real |
| 6 | Carver lists | D9 | ravines = real |
| 7 | Freeze with the temperature noise; biome blend | D23-D24 | frost and tint = real |
| 8 | Tree ground from the exact tiles; raise `EXACT` | D14 | with rule G: trees = real |
| 9 | Structure beards | D8 | village ground = real |
| 10 | Real-chunk overlay on the GPU path; disk cache (optional) | — | revisits free |

O3, O4, O10, O11 and O13-O15 stay independent and should land early, since they decide the fill's
worst frames whatever the terrain kernel is.

### 8.1 Step 2 in detail (measured Dec 19)

Probe `final_density_export_size` (generator.rs tests): today's exporter turns `final_density`,
in one set on the 8-block Y lattice, into **708 nodes**: 16 outside every `interpolated`, 5
`INTERP` nodes, and 173 nodes per lattice-corner context (692 = 4 x 173, the 4 X/Z corner copies
`with_corner` makes). The kernel holds `v[256]` a set, so the 4-corner `INTERP` export cannot
carry it. The 5 `interpolated` nodes are the main body (`mul(blend_density(..), 0.64)`) and
noodle's four (`overworld/caves/noodle`: toggle, thickness, ridge A, ridge B; same 4 x 8 x 4
cells). Noodle is `range_choice(toggle, -1e6, 0, 64, ..)`: 64, which leaves the `min` alone,
wherever its interpolated toggle is `< 0`. Its Y band is -60 to 320, so a height test skips
nothing at the surface; the toggle test is the skip.

Design, in the order to build it:

1. **Export: two sets.** Set L (lattice) holds the inputs of all 5 `interpolated` nodes evaluated
   at one lattice point (X, Z snapped with offset 0, Y on a lattice row): 5 roots, about 173 nodes
   after sharing, inside `v[256]`. Set B (per block) is the 16 outside nodes with each `INTERP`
   replaced by a new op that reads interpolated slot k (0-4) of the current block. A new exporter
   mode makes `InterpolatedSampler::export` emit that op and record its input as an L root,
   instead of the 4 corner copies. Fails the export as now when L passes 256.
2. **Lattice pass**, per 4-block lattice column of the job plus border: the sound bound (5.1,
   with `max(beard)` and the open `range_choice` check), then step down lattice rows evaluating
   set L, keeping 5 values a row for the top cell and K = 6 more: 5 x 7 x 4 B = 140 B a column.
   A row "can be solid" when the main body's corner value, squeezed and with `max(beard)`, is
   `> 0` at any of the cell's 4 corners (noodle only lowers).
3. **Column pass**, per sample: from `max(top_cell)` down, per block `fill_cell` (Z, then X,
   then Y by repeated addition) on slot 0; if the toggle slot interpolates `< 0`, noodle is 64
   and slots 2-4 are skipped; else interpolate them and run set B. First `d > 0` is the top.
4. **CPU twin first.** Add the same split to `export_eval.rs` and test it against
   `final_density.sample_value` per block over the harness's chunks (bit-equal on the CPU: same
   order of operations), and the CPU column walk against `exact_column(.., Noise ..)` heights
   before writing the shader.
5. Then the shader, with `DS_FAR_GEN_VERIFY` extended to the GPU readback tiles (today it
   compares nothing, PROGRESS item 10) to measure `ε` for step 3.

## 9. Not covered (decoration that changes the top)

| Feature | Changes | Cost to add |
|---|---|---|
| `disk_sand` / `disk_gravel` / `disk_clay` | sea and river floor top block | small: position from the chunk's placement random, radius test; needs the feature chain's random (as rule K/G) |
| ice spikes, icebergs, blue ice | height and block in two biomes | medium |
| lava lakes (surface), springs | rare | skip |
| boulders (`forest_rock`) | giant taiga top | small, through the rule G stand-in (key plan section 5) |
| grass, flowers, kelp, seagrass | plants, not the top block | out of scope |

## 10. Tests

### 10.1 Harness: LOD column = real column

A test in `gen/generator.rs`'s test module (prepared data, `#[ignore = "daily"]` as its neighbours
at `:4773-4834`):

- For seeds `{0, 1, 1234, -7, 2^40 + 3, ...}` (8 seeds) and a list of biome probes (ocean, deep
  ocean, river, beach, plains, desert, badlands, eroded badlands, jagged peaks, snowy slopes, frozen
  ocean, swamp, mangrove swamp, dark forest, jungle, taiga; found with `BiomeSearch`), generate the
  3 x 3 chunks around each probe with `generate_proto` and compare every column's `top`, `block`,
  `water`, `biome` (section 1) against `exact_column`: must be **equal, 0 mismatches**.
- Then against the GPU kernel's CPU mirror (`core/density/export_eval.rs`, kept line for line with
  `csh` as today) through the same comparison, counting flagged columns separately: **0 unflagged
  mismatches**, flagged rate reported. Run it at levels 0-3 spacing on aligned grids, and at 1-block
  spacing across chunk edges (the steepness clamp and `skip_above_y` are per chunk).
- With structures on: the same over 20 village starts (beard).
- Report per difference (D-number) before step 2 to see what each step buys.

### 10.2 On the GPU, in game

- `DS_FAR_GEN_VERIFY=1`: every GPU tile also sampled with `exact_column`; the parity report gains
  "unflagged mismatches" per level, which must stay 0, and the flag rate. Today's counter allows
  1 block (`ds/src/far_gen_gpu.rs:149`); the exact levels must count any difference.
- A /tp sweep over 50 seeds-positions with the frame log: fill time (`RingMissing` = 0), worst
  frame, 1% low, VRAM and RAM against today's run on the same positions.
- Screenshots at the view-distance edge while walking: no pop where chunks replace the LOD
  (debug: colour unflagged mismatches red, `ring.w` debug modes in `csh:887-896`).

### 10.3 Unit tests

- `fill_cell` mirror: the GLSL walk's CPU twin against `InterpolatedSampler::sample_volume` bit for
  bit (the existing `whole_cell_volumes_match_vanilla_bit_for_bit` pattern,
  `core/density/interpolation.rs:721`).
- Sound bound: over random columns, no `final_density > 0` above the bound.
- Positional random, aquifer `resolve`, carver sphere test: CPU mirror against the real code on
  random inputs.
- Nesting: a level-`k` sample equals the level-`k-1` sample at the same block, always.

## 11. Risks and open questions

- **`ε` is measured, not proven.** A GPU error above `ε` at an unflagged column is a silent wrong
  block. 10.1 and 10.2 must show 0 over many seeds before calling it exact; keep a safety factor.
- **`final_density` cost** near the surface is a guess (1.5-2.5x `sloped_cheese`). Measure it on
  the CPU first (`lod_grid_micro_benchmark`, `gen/generator.rs:4991`, run once, short).
- **The sound bound** may sit far above today's start in some terrain (high `base_3d_noise`
  maximum). If so, start at today's estimate and step up while `bound` says solid is possible.
- **K = 6** window cells may be too few under overhangs; flags catch it, the rate says whether to
  raise K.
- **`precise`**: check that the host's GLSL path (`crates/sunrise-client-render/src/core_shader.rs`)
  keeps it; the `fill_cell` walk needs it even with margins, since its rounding is the spec.
- **Point samples at 8 blocks** may show thin rivers broken where O-table's majority hid it. If so,
  exact can end at level 2 with no other change.

Not checked: the real cost ratio of `final_density` to `sloped_cheese`, the GPU's actual error,
how many columns aquifers and carvers touch, and whether `stone_below` and veins ever matter at
the top in practice. Step 1 measures all four before anything else is built.
