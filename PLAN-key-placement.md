# Plan: order-free feature placement with keys

Goal: a chunk's decoration gives the same blocks whatever order chunks decorate in, with no waiting
on neighbours and no extra rings of generated chunks. Distant Sunrises' stand-in trees
(`tree_lod.rs`) can then reproduce every real tree wherever the stand-in ground matches the real
ground.

Research only: no source was changed. Line numbers are from `54a0708e`. The collision numbers
come from a small model (`collide.py` in this session's scratchpad: square crowns, failure only
from shade, no terrain). They show sizes, not vanilla's exact counts. The harness in section 9
measures the real ones.

**Recommendation in one paragraph.** Exact "ascending key order" can't be had without extra
rings. If a feature's decision can see a lower-keyed neighbour's blocks, the chunk depends on a
chain of chunks with falling keys. With hashed keys that chain has no bound (section 3.1). The
rule that meets the constraints is **K**: *every chunk decides from the base terrain plus its own
writes, and writes from different chunks are merged per block in ascending key order.* Each chunk's
own decoration is then exactly what vanilla produces when that chunk decorates before all its
neighbours. Its blocks depend only on the seed and the base terrain of its 3 x 3 neighbourhood,
which the streamer already generates. The LOD needs **one run per chunk on the ground it already
fetches** (64 runs an area, as today). The cost is a bias: the shade a neighbour's crown casts no
longer kills a tree across a chunk edge. In the model that gives 5% more trees in forests and
12-15% more in dark forests and jungles, all within a few blocks of chunk edges. If that bias
shows, **K+S** (section 3.6) removes it to within 1% of exact key order, for +1 ring. Both beat
the 4-phase plan for the LOD: 64 or 164 runs an area against its 196, and no 3-chunk margin.

> **Superseded for trees by section 10.** Rule **G** keeps K for everything else, but trees
> (and huge mushrooms and fallen trees) still block each other across chunk edges. It is
> order-free and needs no extra rings and no waiting, and the LOD computes it exactly. Its density
> matches vanilla within the model's noise, and it never lets a crown stand over another tree's
> trunk. A perfect rule (every tree vanilla's rule would allow, from a bounded neighbourhood) is
> impossible. G drops about 1 tree in 1,600 instead (in the model; 10.5).

---

## 1. The vanilla math, as Sunrise implements it

### 1.1 Seeds and the random source

| Step | Code | Vanilla |
|---|---|---|
| One random a chunk: `WorldgenRandom` over `XoroshiroRandom` | `worldgen/decoration.rs:130` | `ChunkGenerator.applyBiomeDecoration`: `new WorldgenRandom(new XoroshiroRandom(RandomSupport.generateUniqueSeed()))`, reseeded at once |
| Decoration ("population") seed: `setSeed(worldSeed)`, `a = nextLong() \| 1`, `b = nextLong() \| 1`, `seed' = (blockX * a + blockZ * b) ^ worldSeed`, then `setSeed(seed')` | `decoration.rs:131`, `sunrise-core/src/random/worldgen.rs:60-70` | `WorldgenRandom.setDecorationSeed(level.getSeed(), minBlockX, minBlockZ)` (the old `setPopulationSeed`) |
| Per-feature salt: `setSeed(decorationSeed + index + 10000 * step)` before each placed feature | `decoration.rs:169`, `worldgen.rs:71-76` | `setFeatureSeed(decorationSeed, index, step)` |
| `index`: the feature's position in the step's list of **all** biomes' features, topologically sorted once for the generator (not the biome's own list) | `decoration.rs:52-65`, `feature_sort.rs` (`build_features_per_step`) | `FeatureSorter.buildFeaturesPerStep` |
| Which features run: every feature of every biome in the **3 x 3** chunks' biome palettes, in index order | `decoration.rs:140-166` | `applyBiomeDecoration`, `ChunkPos.rangeClosed(pos, 1)` |
| Structure pieces: before each step's features, `setFeatureSeed(decorationSeed, structureIndex, step)` | `generator_decoration.rs:483-511` (seed at `:487`) | same method |
| Draws: `WorldgenRandom.next(bits)` = `xoroshiro.nextLong() >>> (64 - bits)`. `nextInt(bound)` uses the legacy 31-bit algorithm on top. `nextFloat` = `next(24) / 2^24` | `worldgen.rs:19-23`, `53-58`, `109-124` | `WorldgenRandom.next` with a non-legacy source |
| Xoroshiro128++ seeding (`mixStafford13` of `seed ^ silver`, `+ golden`) | `sunrise-core/src/random.rs:274-281`, `311` | `XoroshiroRandomSource(long)` |
| Level random (`WorldGenRegion.getRandom`), positional on the centre chunk | `generator.rs:3458` (`region_random(center)`); used at `generator_decoration.rs:1273-1283` | `WorldGenRegion` constructor |

**All of this is a pure function of (world seed, chunk position, the biome palettes of the 3 x 3
chunks).** The biome palettes come from the biome stage, itself a pure function of the seed. Skipping
a feature never shifts another feature's stream: each one is reseeded.

### 1.2 The placement chain: lazy and sharing one random

`FeaturePlacer::place_control` (`placement/chain.rs:194-243`) runs modifier `i` on a position.
It pushes the outputs, in order, as pending work for modifier `i + 1`, and calls the feature for
each output of the last modifier (`:236-238`). **It uses the same random throughout**, so the
draws interleave like this:
`count draws → copy 1: in_square draws, filters, the tree's own draws → copy 2: in_square draws, …`.
This is vanilla's lazy `Stream.flatMap` in `PlacedFeature.placeWithContext`.

| Modifier | Code | Draws | Reads the world? |
|---|---|---|---|
| `count` (incl. `countExtra`'s weighted list), noise counts | `placement.rs:296-330`, `427-436` | 1 (or 0 for noise counts) | no |
| `in_square` | `placement.rs:475-479` | 2 (`nextInt(16)` x, z) | no |
| `rarity_filter` / `random_chance` | `placement.rs:490-499` | 1 float | no |
| `surface_water_depth_filter` | `placement.rs:420-426` | 0 | **yes**: `WORLD_SURFACE - OCEAN_FLOOR` at the column |
| `heightmap` | `placement.rs:402-407` | 0 | **yes**: the live heightmap (`generator_decoration.rs:1817-1832` → the region's heightmap, raised by every write: `terrain.rs:383-410`) |
| `biome` | `placement.rs:360-367` | 0 | biome at the position (pure) |
| `block_predicate_filter` (`would_survive` sapling, `matching_blocks`) | `placement.rs:368-372` | 0 | **yes**: blocks |
| `environment_scan`, `surface_relative_threshold_filter`, `count_on_every_layer` | `placement.rs:373-401`, `408-419`, `layer.rs` | 0 | **yes** |

A vanilla tree placed feature is `treePlacement(count or rarity)` = `[count, in_square,
surface_water_depth_filter(0), heightmap OCEAN_FLOOR, biome]` around a `random_selector` (one
`nextFloat` per entry until one is picked). Each entry is a `*_checked` tree with
`block_predicate_filter(would_survive(<sapling>))`.

**Pure from the seed**: the count, and the x, z of the **first** candidate. Every later candidate's
x, z depends on how many draws the earlier ones used. That depends on the world:
- a filter rejects the candidate (water, heightmap on top of leaves, no soil): **0** tree draws;
- `do_place` fails after its height draws (`tree.rs:620-650`): 2 to 4 draws;
- success: a shape's worth, plus the draws listed in 1.3 that depend on reads.

So one tree that fails or succeeds differently moves **every later tree of that feature in the
chunk**. That is the "a feature's trees share one random" note in `tree_lod.rs:9-11`.

### 1.3 How a tree places or fails (`worldgen/tree.rs`)

| Stage | Code | What it reads | Notes |
|---|---|---|---|
| Heights: `tree_height`, `foliage_height`, `foliage_radius`, root offset | `tree.rs:618-628` | nothing | pure draws |
| Build-height check | `tree.rs:629-637` | nothing | |
| Free space: for `y = 0..=height+1`, every cell within `minimum_size.size_at_height` (0 at the base, 1 to 2 above) must be `is_free` = air, `#replaceable_by_trees` (which includes `#leaves`) or `#logs`; vines too unless `ignore_vines` | `tree.rs:666-689`; `tree/trunk.rs:202-204`; `tree_blocks.rs:290-292` | blocks | **Other trees' logs and leaves don't block a trunk.** Solid blocks, non-replaceable plants (poppy, berry bush, pumpkin, mushroom) and vines do. Fancy oak clips to `min_clipped_height` instead of failing (`tree.rs:638-641`) |
| Roots (mangrove) | `tree.rs:296-380`, `642-647` | mud, water, air below | shape depends on the terrain |
| Logs: `place_log` sets the cell only if `valid_tree_pos` (air or `#replaceable_by_trees`, so over leaves, **not over another log**); a random trunk provider draws only when it places | `tree/trunk.rs:205-233` | the cell | |
| Below the trunk: dirt unless the native hook answers | `tree/trunk.rs:238-262` | the cell | |
| Leaves: `try_place_leaf` skips persistent leaves and non-`valid_tree_pos` cells; the provider draws **only if valid** (e.g. azalea's weighted leaves) | `tree.rs:692-708` | the cell | blob/bush corner draws happen for every cell (`tree/foliage.rs:173-174`) |
| Decorators run over the **placed** logs and leaves lists | `tree.rs:578-587`; `tree/decorator.rs` | `is_air` | trunk vine (`:217-234`) draws per log face; leave vine (`:236-253`) per leaf; cocoa (`:258-275`) draws the age only where the cell is air; attached-to-leaves (`:302-337`), attached-to-logs (`:341-355`), pale moss (`:383+`) and beehive shuffle the lists. **The draw count depends on how many leaves and logs were placed** |
| Leaf distances: a breadth-first pass over the tree's box sets `distance` on **any** leaves within 6 of this tree's logs, including another tree's | `tree.rs:747-806` | blocks | the result is `min(existing, own)`, overwritten when a later tree replaces the leaf |
| Shape updates at the box edge (ticks only) | `tree.rs:810-855` | blocks | |

### 1.4 What is pure and what depends on the neighbours

| Outcome | Pure? | Why |
|---|---|---|
| Seeds, feature list, salt, count, the first candidate's x, z | **pure** | 1.1, 1.2 |
| A candidate's y | **neighbour-dependent** | `OCEAN_FLOOR` counts leaves and logs (`blocksMotion`), so a neighbour's crown over the column lifts y onto the leaves |
| Sapling survival at y | **neighbour-dependent** | below is a leaf instead of grass, so the candidate fails (the main way vanilla thins forests) |
| Water-depth filter | mostly pure | neighbours rarely change water |
| Free space | **neighbour-dependent** only through non-tree blocks: a neighbour's flower, berry bush, pumpkin, mushroom, rock or vine in the trunk column | |
| Draw count of a successful tree | **neighbour-dependent** | validity-gated provider draws, and decorator lists shortened where a neighbour's log took the cell |
| Final block where two chunks' trees overlap | **order-dependent** | leaves over leaves: the later one wins (species, distance); log over leaf: always the log; log over log: the first one |
| Every later candidate of the feature in the chunk | **neighbour-dependent** | the shared stream (1.2) |

Writes reach one chunk past the centre (`FEATURES_WRITE_RADIUS = 1`, `generator_decoration.rs:60`;
zone at `:441`). Reads reach the 3 x 3 neighbourhood; reads further out (up to radius 8) return
*whatever is resident* (`generator_decoration.rs:927-934`, `958-978`, `1817-1832`). That is order
dependent too, and rare. Who decorates first today is set by the streamer's vanilla-like ranking
(`decoration_order.rs:1-31`, `blocked` at `:80-91`; `chunk_streamer.rs:2981-3034`). That ranking
depends on the player's path, teleports and the other players.

---

## 2. Collisions between chunks, and how often they happen

Model numbers are per chunk on a 48 x 48 torus. "Attempts" are the tree count draws; trees
spread uniformly; a crown is a square of radius R.

| Biome stand-in (attempts, R) | trees placed: vanilla order / **K** / exact key / **K+S** | two vanilla load orders disagree on (trees/chunk) | cross-chunk shade pairs | cross-chunk crown overlaps | crowns crossing an edge | exact-key cone: mean / p99 / max chunks |
|---|---|---|---|---|---|---|
| savanna (1, 2) | 1.08 / 1.09 / 1.08 / 1.08 | 0.01 | 0.01 | 0.05 | 43% | 1.0 / 2 / 2 |
| swamp (2, 3) | 1.86 / 1.92 / 1.86 / 1.85 | 0.07 | 0.07 | 0.45 | 61% | 1.1 / 2 / 3 |
| forest, taiga (10, 2) | 6.89 / 7.25 / 6.90 / 6.90 | 0.46 | 0.43 | 2.3 | 47% | 1.5 / 4 / 7 |
| dark forest (16, 3) | 6.37 / 7.31 / 6.36 / 6.34 | 1.67 | 1.44 | 7.3 | 67% | 2.9 / 11 / 21 |
| jungle (50, 2) | 14.4 / 16.1 / 14.4 / 14.3 | 3.6 | 2.9 | 13.2 | 52% | 4.9 / 19 / 28 |

The cases, and what vanilla and rule K do in each:

| # | Collision | How often | Vanilla (depends on order) | Rule K |
|---|---|---|---|---|
| 1 | **Tree in a neighbour's shade**: its origin column is under the other crown | table, "shade pairs" | the later tree fails (heightmap on the leaves, sapling can't survive) and every later candidate of its feature moves | both trees stand; the trunk goes up through the other crown |
| 2 | **Leaves over leaves** | table, "crown overlaps" (a few cells each) | the later species and distance win | the higher key's species wins; distance = min of both |
| 3 | **Log over leaves / leaves over log** | same pairs, fewer cells | the log always wins (already order-free) | same |
| 4 | **Log over log** (branches of fancy oak, mega jungle, dark oak, mangrove, cherry meeting) | rare: a few in 1000 chunks of dense forest | the first log stays | the higher-classed, then higher-keyed, log stays |
| 5 | **Stream shift** after 1 or a decorator's shorter list | every case of 1, and of 2/3 for trees with per-leaf decorators (swamp, jungle, mangrove, pale oak, cocoa, beehives) | whole-chunk differences: "two orders disagree" column | none: no chunk reads another chunk's writes |
| 6 | **Decorations on a neighbour's tree**: vines, cocoa, bee nests, pale moss, leaf litter, podzol | jungle and swamp: most chunks; elsewhere rare | placed only if the cell was still air | placed where the base was air; dropped where a lower-keyed write got there first; a later leaf replaces a vine (vines are `#replaceable_by_trees`) |
| 7 | **Trees vs plant patches** (`random_patch`, spread 7, crosses edges often): non-replaceable flowers, berry bushes, pumpkins, small mushrooms at a trunk cell | ~1 to 5% of edge trees in flower-rich biomes (estimate) | flower first: the tree fails (free-space check at the base cell). Tree first: the patch skips the cell | the tree stands and its log replaces the plant (fold table, class "plant") |
| 8 | **Trees vs lakes** (`lake_lava_surface`, rarity 200; its 16 x 16 box is offset by -8, so it always covers 2 to 4 chunks) | ~0.5% of chunks; a couple of trees per lake in forests | lake first: no tree. Tree first: the lake clears the logs and leaves a floating crown | the lake (step 1) goes first in the merge; the tree's logs fill back in where the lake left air and stop at lava, so the crown can float on its trunk over the lake. Close to vanilla's second outcome. Option V (3.6) removes it |
| 9 | **Trees vs disks** (sand, clay, gravel; under water only, radius up to 6, so they reach shores) | shores only, under 1% of tree chunks | disk first: the sapling fails on sand. Tree first: the disk turns the dirt under it to sand | the tree stands on sand (vanilla's second outcome) |
| 10 | **Trees vs rocks** (`forest_rock`, old-growth taiga, 2 a chunk, radius ~2) | a few % of those chunks | rock first: the tree fails. Tree first: the rock writes through the trunk | the rock goes first in the merge and the trunk cells inside it stay rock (vanilla's second outcome) |
| 11 | **Trees vs ores, geodes, dripstone, sculk, underground lakes** | essentially never at the surface. `ore_dirt` could make soil under exposed stone; extremely rare | | merged by key; no effect on trees |
| 12 | **Snow and ice** (`freeze_top_layer`, the last step) on a neighbour's crown | every snowy chunk with trees near an edge | snow on the neighbour's leaves only if that neighbour went first | deferred to Finish, reading the merged chunk: snow on every crown (3.4) |
| 13 | **Structure pieces** (own chunk only, `generator_decoration.rs:466-470`) vs a neighbour's trees | chunks with villages, outposts, etc. | a piece's foundation fill stops on the neighbour's leaves | the piece reads the base, then is merged by key |
| 14 | **Big features 2 chunks apart** (lakes, geodes, sculk, big ore blobs) | rare | in no fixed order (also with the phase plan) | merged by key, order-free |

Trees only reach their 8 neighbours: the farthest crown (cherry, mega jungle, fancy oak branches)
reaches about 7 blocks, and origins two chunks apart are at least 17 blocks apart.

---

## 3. The key rule

### 3.1 Why exact key order would need rings (or waiting)

Suppose a feature in chunk C may **read** what a lower-keyed feature of a neighbour N wrote, as
exact ascending order requires. Then C's result depends on N's final result. N's depends on its own
lower-keyed neighbours, and so on: on every chunk reachable along strictly falling keys through
chunks that really interact. That set is the **cone**. Computing a chunk needs the base terrain of
its whole cone's 3 x 3 neighbourhoods, so either those chunks are generated (extra rings) or the
chunk waits for them. With hashed keys the cone has no bound. The chance of a falling path of
length L is at most about 8^L / L!, and dense forests interact on most chunk edges. In the model
the cone averages 1.5 chunks in forests and 4.9 in jungles, and reaches 7, 21 and 28 chunks
inside one 48 x 48 sample. A periodic key bounds the cone; with 4 phases that is exactly
`PLAN-deterministic-placement.md`, with 13 chunks and +2 rings. **So "no extra rings and no
waiting" forces the decision of a feature to ignore other chunks' writes.** That is rule K.

### 3.2 Rule K

**Key** of every write: `κ = (step, chunkHash, featureIndex, seq)`, compared in that order.
- `step` first: all lakes, then all rocks, …, then all trees, across chunks. That extends vanilla's
  own within-chunk order.
- `chunkHash = mix64(worldSeed ^ x·0x9E3779B97F4A7C15 ^ z·0xC2B2AE3D27D4EB4F)`, ties broken by
  `(x, z)`. A hash rather than `(x, z)` keeps the merge from favouring one direction (one leaf
  species winning along every east edge).
- `featureIndex`: the step-local index (structures before features, as in `decoration.rs:153-175`).
- `seq`: the order of the write inside the run.

**Base** `B`: the world after noise, surface rules and carvers, before any decoration. It is a pure
function of the seed and is what the protos hold today until a neighbour writes into them.

**Run** `run(c)`: chunk c's decoration exactly as today, except:
1. **Private reads.** Every read (blocks, fluids, heightmaps, survival, tags) inside the 3 x 3
   sees `B` with c's own earlier writes on top. Reads past the 3 x 3 return the fixed
   "not generated" answer (air, `min_y`) instead of resident data.
2. **Journal, not world.** Each write is recorded as an op `(cell, new, observed, class, κ)`.
   `observed` is the private state it replaced. Block entities, post-process marks and scheduled
   ticks ride on the op of their cell. Several writes to one cell in a run collapse to the last
   one, keeping the class of the strongest.
3. `freeze_top_layer` (and the superflat fill layer, `generator_decoration.rs:541-559`) is **not**
   run here. It runs at Finish (3.4).

**Merge** at Finish of chunk C, which today already waits for C's 3 x 3 to be decorated
(`chunk_streamer.rs:2897-2925`). For each cell, take the ops of the ≤ 9 runs that wrote it, sort by
κ, and fold from `B(cell)`, applying op `o` to the current state `s` if:

| op class | applies when `s` is | why |
|---|---|---|
| `TreeLog` (trunk/branch from a tree feature) | `valid_tree_pos(s)`, or `s` was written by a `Plant` op | vanilla's `place_log`; and logs replace a neighbour's flower instead of leaving a gap in the trunk (case 7) |
| `TreeLeaf` | `valid_tree_pos(s)` and not persistent; if `s` is a leaf, `distance` = min of both | vanilla's `try_place_leaf`; distance as vanilla's `min(existing, own)` without the order dependence |
| `Plant` (patches, vines, decorators, snow-free ground cover) | `s == observed` | compare-and-set: it only ever filled the cell it saw |
| `Other` (lakes, disks, rocks, ores, springs, structure pieces, roots, below-trunk dirt) | `s == observed` | same: a write whose premise has changed is dropped |

Then: recompute C's heightmaps for the touched columns, apply the surviving ops' block entities,
marks and ticks, run the deferred top layer, and finish as today.

**What it means in words.** Each chunk decides as if it were decorated before all its neighbours
(exactly vanilla's result in that case). The writes then stack in ascending key order, with each
write re-checked by its own rule against what is under it.

### 3.3 Proof of order independence

*Assumptions* (where they fail: 3.4): `B` is a pure function of the seed. Features and placement
modifiers, including mods', use only their inputs (no global mutable state). Finish(C) happens only
after every chunk in C's 3 x 3 has decorated (true today: `chunk_streamer.rs:2908-2913`).

*Lemma 1 (a run is pure).* `run(c)` reads only: the seeds and feature list (1.1, pure), its own
random streams (reseeded per feature; the level random is seeded on c), and private reads (`B` and
its own writes). A chunk D is merged only at Finish(D), which needs every chunk of D's 3 x 3 to be
decorated. Every chunk D that c can read lies in c's 3 x 3, so c lies in D's, and D can't be
merged before c has run. So while c runs, every cell it reads still holds `B`. Reads further out
are constant. By induction over the run's writes, `J_c = run(c)` is a function of
`(seed, c, B on c's 3 x 3)` only.

*Lemma 2 (the merge is a function of the set).* For a cell p, the ops of the runs that wrote it
are the same set however the runs were scheduled (Lemma 1). κ is a total order with no ties (it
contains the chunk position and the write's sequence), so sorting gives one sequence, and the fold
of that sequence from `B(p)` is unique.

*Theorem.* For any two schedules that respect "Finish(C) after its 3 x 3 decorated", every finished
chunk has identical blocks, block entities, marks and ticks. Heightmaps are recomputed from the
blocks. The deferred top layer reads only C's merged columns and its own seed, so it agrees too. ∎

*Corollary (the LOD).* A stand-in that runs `run(c)` on the same `B` gets the same `J_c` and,
merged the same way, the same tree blocks, whichever chunks it runs and in whatever order.

### 3.4 Where it is not order-free, or not exact

| Where | Why | What to do |
|---|---|---|
| Next to chunks of an older world (a final neighbour, `is_full_chunk`, `generator_decoration.rs:1051`; `saves_beside_final`, `chunk_streamer.rs:3036-3050`) | writes into a final chunk are dropped, as vanilla's `ImposterProtoChunk` does | accepted: that seam was fixed by the old save |
| Protos saved under vanilla mode with neighbours' writes in them | their "base" already holds foreign writes | treat the saved blocks as base: still order-free afterwards, but different from a fresh keyed world along that seam |
| Mod features or placement modifiers with hidden state | breaks Lemma 1 | document: keyed worlds require pure features |
| Errors mid-run (work limit) | vanilla keeps partial writes | keep the partial journal; it is deterministic |
| Leaf `distance` near crowns that met | min of two private passes, not a full BFS over the merged blocks | deterministic; vanilla leaf ticks correct it in play, as they do after vanilla's own merges |
| **Exact ascending order with reads** | 3.1 | not achievable without rings; K is "exact ascending order of *writes*, decisions from base + own chunk" |

### 3.5 Can a chunk compute its neighbours' trees from the seed alone?

Not from the seed alone (1.2): only the first candidate's x, z is seed-only. Each later one needs
the earlier ones' outcomes, which need terrain. Under K a chunk never has to: it ignores its
neighbours' trees until the merge. Computing a neighbour's trees (K+S, the LOD) takes a full
private run of that neighbour on **its** 3 x 3 base. For trees, the base data that run reads is:

| Read | Data |
|---|---|
| filters | `OCEAN_FLOOR` and `WORLD_SURFACE` height per candidate column; the block under the origin (soil); biome |
| free space, logs, leaves | free / not-free for the cells of the trunk column (radius 0 to 2) and the crown, within ~7 blocks of the chunk. On terrain with no overhangs, "free iff y ≥ surface height" and the fluid level give this exactly |
| roots (mangrove), alter_ground and place-on-ground decorators | the blocks just under the surface (mud, water, dirt kind) |
| earlier features of the same chunk | their writes (3.7) |

So a **heightfield with the top block and fluid level** over the chunk and a ~7-block margin is
exact wherever the real terrain is a heightfield (no overhang or cave mouth inside a crown). That is
what the stand-in ground already is (`generator.rs:3780-3827`).

Tree shapes depend on terrain only through: y (heightmap); fancy oak's clipping
(`tree.rs:638-641`); mangrove roots; validity-gated provider draws (weighted leaf or log providers);
decorator lists and their `is_air` checks; podzol and ground cover under the tree. The rest is draws.

### 3.6 Options on top of K

- **K+S (shade pass, +1 ring).** Pass 1 is `run(c)` as above. Pass 2 re-runs a chunk with one more
  filter: a candidate fails, as vanilla's heightmap filter would (no tree draws), if its column is
  under a pass-1 crown of a lower-keyed neighbour. Only chunks with such a hit run again (about 35%
  in forests, most chunks in jungles). It is pure: pass 2 reads only pass-1 journals and `B`. In
  the model it matches exact key order to 0.1 to 1% of trees and matches vanilla's density.
  **Cost:** Finish(C) needs pass 1 over the 5 x 5, so protos over the 7 x 7: +1 proto ring and +1
  decorated ring (the phase plan needs +2 of each). That breaks the "no extra rings" constraint, so
  it is an option only.
- **K+V (lakes visible, no ring).** A surface or underground lake's box runs from its origin -8,
  so a lake from the +x, +z or +x+z neighbour that reaches C reads only C's 3 x 3. C can simulate
  those neighbours' step 0 and 1 features on `B` and see them privately. That removes case 8. Its
  stand-in must do the same. The gain is small (0.5% of chunks); do it after K if lakes show.

### 3.7 How far K is from vanilla

- Inside a chunk: identical (same seeds, same order, it sees its own writes).
- Across chunks, against vanilla's average over its own load orders: +0.4 trees a chunk in forests,
  +0.9 in dark forests and +1.7 in jungles (model). All of them stand within a crown radius of a
  chunk edge, under a neighbour's crown. That is about as large as the difference between two
  vanilla load orders (column 3), but always in the same direction.
- Cases 7 to 10 give one of vanilla's two outcomes, or something close. Snow (12) is better than
  vanilla's.

---

## 4. Real world: where it goes

Behind one setting stored with the world, `DecorationMode::{Vanilla, Keyed}`, default `Vanilla`.
It changes saved content, so a world never switches silently.

| Change | Where |
|---|---|
| `Keyed` mode, `chunk_hash`, `κ`, op classes, `fold` (pure, unit-testable) | new `crates/sunrise-world/src/worldgen/decoration_keyed.rs` beside `decoration_order.rs` |
| Record ops instead of keeping writes: in `set_block`, push `(cell, new, old, class, κ)` (the old state is what `set_block_worldgen` returns) | `generator_decoration.rs:1038-1075`; κ's step and index come from the `place` and `structures` callbacks (`:476-540`), which already know them |
| Class of an op: `TreeLog` or `TreeLeaf` from `Run::set`'s layer (`tree.rs:475-490`, `Layer::Trunk`/`Foliage`); `Plant` for patches, vines and decorators; `Other` for the rest | `tree.rs:475`, `tree/decorator.rs`, feature kinds in `feature.rs` |
| Roll back after the run: restore each recorded old state, newest first, and restore the 9 heightmaps from a snapshot taken when the region opened. The protos stay `B` | end of `decorate`, `generator_decoration.rs:586-592`, before the terrain moves back |
| Keep the journal, split by target chunk (`Arc`), on the centre proto; mark it decorated as today | `generator_decoration.rs:589-592`; `ProtoChunk` |
| Reads past the 3 x 3: return air / `min_y` in Keyed mode, not resident data | `generator_decoration.rs:927-934`, `958-978`, `1817-1832` |
| Skip `freeze_top_layer` and the fill layer in the run; run them at Finish | the `place` callback (`:513-540`, by feature name, like `grows_trees` at `:2360`); `:541-559` |
| Finish: gather the 3 x 3 journals' ops for C, fold, recompute heightmaps, apply block entities, marks and ticks, run the top layer | `chunk_streamer.rs:2913-2924` (pass the journals with `Job::Finish`); the finish job |
| No ranking in Keyed mode: `blocked` returns false, the queue key is distance only, `reassign` and `rank_or_append` do nothing | `decoration_order.rs:54-91`; `chunk_streamer.rs:351-369`, `3026-3034`, `2934-2946` |
| Margins unchanged | `chunk_streamer.rs:3933-3935` stays `(3, 2)` |
| Saves: a keyed proto holds `B` only. Don't save journals. On load, a keyed proto counts as undecorated and is decorated again (pure, so the same journal comes back) | `is_decorated` / the proto save path (`chunk_streamer.rs:97`, `144`, `1144`) |

Later, optional: a copy-on-write region instead of write-then-roll-back would let neighbouring
chunks decorate at the same time. Today regions that overlap take turns, and Keyed mode no longer
needs the ±2 ranking either way.

---

## 5. The LOD side

Today (`generator.rs:3702-3893`) the stand-in fills synthetic ground over the area plus a 1-chunk
ring (`PAD = 1`, `:3708`; columns at `:3780-3827`). It decorates the area's chunks one after
another on that shared grid, x-outer then z-inner (`:3837-3855`), so each chunk sees the trees of
the ones before it. It outputs every non-air block of the whole window (`:3860-3890`), ring
included. The mod asks for 8 x 8-chunk areas (`tree_lod.rs:30-33`, `grow` at `:421-576`) and draws
each area's runs.

Under K:

| Change | Where |
|---|---|
| Decorate each area chunk through the same journal and roll-back path, so the grid stays `B` and the loop order no longer matters | `generator.rs:3837-3855` (shares the code of section 4, so parity holds by construction) |
| Output the merge (3.2 fold) of the 64 journals over the window, tree states only, ring cells included as today. Ring chunks' own trees come from the neighbouring area, which draws them | `generator.rs:3860-3890` |
| Run the chunk's own features that come **before** its last tree feature and touch the surface: lakes, rocks, disks, flower, berry, pumpkin and mushroom patches, fallen trees. Leave out features whose every output is `#replaceable_by_trees` (grass, fern, tall grass, leaf litter) and the underground ones (placed by `height_range`). Their blocks aren't drawn, only felt | replace the `trees_only` test `generator_decoration.rs:518-520` / `grows_trees` `:2360` with a `stand_in_feature(id)` computed once from the plan's (step, index) and each placed feature's modifiers |
| Bump the cache: `CACHE_VERSION` 3 → 4 | `tree_lod.rs:48` |
| Window, `PAD`, ground tiles, rough areas: unchanged | `tree_lod.rs:33`, `355`, `436-443` |
| Seams between areas: both areas draw the cells where their crowns meet, as today. If that shows as flicker, either merge the two areas' runs for the shared band when both are built, or use the clipped variant below | `tree_lod.rs` build loop (`:843+`) |

**Clipped variant**: decorate area + ring (100 runs) on area + 2 rings of ground (12 x 12 chunks),
and keep only the area's own columns. Exact tiling with no double draws; +56% runs and +44% ground.

**K+S on the LOD**: pass 1 over area + ring (100 runs, 2 rings of ground), pass 2 for the area's
chunks that have a hit (≤ 64): up to 164 runs.

When the LOD equals the real trees (Corollary 3.3): in a Keyed world, at an exact area (1-block
ground), for every chunk whose 3 x 3 stand-in ground equals the real base at the cells its run reads
(heights, top block, fluid, no overhangs in a crown), with no surface structure in the chunk (the
stand-in has no structure starts), and outside the rare cases 8 to 10, where a neighbour's
non-tree write meets a tree cell. In a Vanilla world K is still the better stand-in: deterministic,
one run per chunk, and equal to the real chunk whenever that chunk happened to decorate first.

---

## 6. Costs

| | Today | **K** | K+S | Phase plan (4 phases) |
|---|---|---|---|---|
| Extra proto rings past the view distance | 0 | **0** | +1 | +2 |
| Extra decorated rings | 0 | **0** | +1 | +2 |
| Decoration CPU a real chunk | 1 | ~1.05 to 1.1 (journal and roll-back: one push and one restore per write; reads, which dominate, are unchanged) | up to 2 for chunks with a shade hit | 1 |
| Finish a real chunk | | + fold of the ops touching it (tens of thousands of ops at most; well under a millisecond) | same | |
| Memory | | journals of decorated-unfinished chunks: about 5 to 15 thousand ops a chunk (ores write most) at ~12 bytes packed, so 60 to 180 KB each. The ring holds ~100 chunks at render distance 12 and ~260 at 32: roughly 10 to 50 MB | ×2 rings | |
| Decoration ordering | ranked, ±2 waits | **none** (any chunk with its 3 x 3 protos) | none | phase waits |
| Stand-in runs an exact area | 64 | **64** (+ own pre-tree surface features: estimate +30 to 80% CPU in flower-rich biomes; measure with `STAND_NS`, `tree_lod.rs:511`) | ≤ 164 | 196 |
| Stand-in ground an area | 10 x 10 chunks | **10 x 10** | 12 x 12 | 14 x 14 (+3 margin) |
| Rough areas (past 320 blocks) | 64 | 64 | 64 (no pass 2) | 64 |

---

## 7. Against `PLAN-deterministic-placement.md`

| | Phase plan | K (recommended) |
|---|---|---|
| Semantics | vanilla reads (a chunk sees its lower-phase neighbours' writes); a fixed order | each chunk sees only base + itself; writes merged by key |
| Vanilla look | density as vanilla; result is one of vanilla's possible orders | +5 to 15% trees at chunk edges in dense forests (K+S removes it) |
| Order-free | for trees; distance-2 pairs (lakes, geodes) left open | everything, proven (3.3), including lakes and geodes |
| Waiting | yes: phases, with `failed` and the world border needing care against stalls | none |
| Rings | +2 proto, +2 decorated (about +27% proto at render distance 12) | none |
| LOD | 196 runs and a 3-chunk margin an exact area; must decorate in phase order | 64 runs, today's window; chunks independent, so they could be cached or computed per chunk |
| Implementation | streamer scheduling and margins; decorate code unchanged | decorate write path (journal and roll-back), fold at Finish; streamer simplified |
| Old worlds | neighbours of old chunks read what is there | old protos count as base; same seams |

**Recommend K**, behind `DecorationMode::Keyed`, with the deferred top layer. Measure the density
bias with harness check 9.4. If it is visible in jungles or dark forests, add K+S, which still costs
half the phase plan's rings. Keep the phase plan only if strict vanilla read semantics matter more
than the rings.

---

## 8. Risks

- **Vanilla parity.** Keyed mode departs from vanilla across chunk edges on purpose. Keep `Vanilla`
  the default and the parity tests and ledger as they are. Mark the ledger's decoration-order entry
  "vanilla mode only" (`tools/port_ledger.py`). Keyed is a world-creation option, which Distant
  Sunrises can recommend. It follows docs/design-system.md: off by default because it changes what
  vanilla would generate.
- **Old saves.** A world never changes mode. Protos saved under Vanilla mode are taken as base
  (3.4). Finished chunks are never touched again.
- **Structures.** Pieces read the base and merge by key; villages' feature-pool trees go through the
  same path. The stand-in has no structure starts, so its trees can stand inside villages (as
  today). Follow-up: skip stand-in trees in chunks whose structure references include a surface
  structure.
- **Merge rules hide surprises.** The `Other` compare-and-set drops a write whose premise changed.
  Check lake edges and spring water. A dropped fluid write must also drop its scheduled tick (ticks
  ride on the op).
- **Memory** of journals at high render distance (section 6). Pack the ops by section; drop a
  journal when its 3 x 3 have all finished or it unloads (it can be recomputed).
- **Mods.** Keyed worlds require pure features (Lemma 1). Say so in the rustdoc of the feature and
  placement hooks.
- **Multiplayer.** Better than today: nothing depends on where the players stand.

---

## 9. Test harness (quick first)

1. **Fold unit tests** (`decoration_keyed.rs`, no resources, milliseconds): random op sets on a few
   cells, folded in every permutation of arrival, give one result; table cases (leaf over leaf,
   log over leaf, leaf after log, plant then log, CAS misses).
2. **Two load orders, same blocks** (`sunrise-world`, `#[ignore]` "needs prepared data" with a row
   in `tools/ci/ignored-tests/`): generate base protos for a 12 x 12 window at a forest, a jungle,
   a dark forest and a snowy taiga seed position. Decorate the inner 10 x 10 in Keyed mode in order
   A (x-outer), order B (z-outer reversed) and order C (seeded shuffle). Finish the inner 8 x 8 in
   different orders. Assert every block, block entity, mark and tick of the inner 8 x 8 is equal.
   Run the same with `Vanilla` to show it differs (a negative control). Reuse the helpers of
   `stand_in_trees_stand_where_the_real_ones_do` (`generator.rs:4566-4640`).
3. **LOD vs real** (extend that test): real side in Keyed mode as in 2. Stand-in through
   `tree_blocks_area` on ground made **from the real base** (heights, top block and water taken
   from the real protos), so ground can't differ. Assert tree cells are identical, except chunks
   with structure references. Then run it on the GPU-style ground (`ground: None`) and report the
   shared-columns ratio. Anything left is ground mismatch, which the test prints per chunk.
4. **Density** (same test, printing only): trees a chunk in Keyed against Vanilla mode over
   ~200 chunks for each of forest, dark forest and jungle. That is the real version of the model's
   bias. Decide on K+S from it.
5. **In game, two paths** (as the phase plan's check 3): Keyed world, `/tp` straight to (5000, 5000)
   and save. Same seed again: `/tp` to (5400, 5000), fly back, save. Diff the chunks with
   `crates/sunrise-world/examples/probe/chunk_dump.rs`. They should be identical. Do the same across
   a save/quit in the middle (journals recomputed on load).
6. **In game, LOD swap:** Distant Sunrises in a Keyed world, look at a forest just past vanilla's
   edge, drop the render distance 12 → 8, then raise it again. Trees should not move
   (`/ds status`: `trees_missing=0` once grown).

---

## 10. Keeping vanilla's blocking: rule G

Follow-up research. The question: is there a rule that is fully order-free, lets the LOD predict
every tree exactly, and keeps vanilla's density and look, so that a neighbour's crown still blocks
a tree? Ideally with no extra rings and no waiting. Still research only. The model is
`sim2.py` to `sim6.py` in this session's scratchpad. It is more realistic than `collide.py`:

- one random stream per chunk with vanilla's draw order: the count; then per candidate x and z,
  the selector, the shade and soil check (no tree draws on failure), the height draws, the
  free-space test against terrain, and the crown's corner draws;
- square crowns of radius 2 to 4 with random corners, and 1 x 1 or 2 x 2 trunks;
- smooth flat or hilly ground.

It is still a model: blocking happens only when an origin column lies under a crown.

### 10.1 The budget

The streamer finishes chunks within 1 of the view distance, decorates within 2, and generates
protos within 3 (`chunk_streamer.rs:2908-2913`, `2981-2986`, `3933-3945`). So:

| When | What is guaranteed to exist |
|---|---|
| A chunk D decorates | the undecorated terrain of D's 3 x 3 |
| A chunk C finishes | the undecorated terrain of C's 5 x 5, and the decorations of C's 3 x 3 |

C's blocks come from the trees of the chunks in its 3 x 3. "No extra rings" therefore means: **a
tree's existence, position and shape must follow from the undecorated terrain within one chunk of
the tree's own chunk**, or from terrain 2 away that only the predictions of that chunk's own trees
read.

### 10.2 Why perfect is impossible

Three facts, each enough to rule out a perfect bounded rule:

- **(a) The shared stream.** A blocked candidate takes no tree draws (1.2), so one blocked tree
  moves every later tree of the feature in its chunk. The chunk's trees then depend on everything
  any of its trees read: its whole 3 x 3. Combined with blocking from a neighbour, which itself
  depends on its own 3 x 3, a chunk needs terrain 3 away.
- **(b) Any key order reaches 2 chunks.** Diagonal chunks touch. In any order, some chunk has a
  lower neighbour that has a lower neighbour 2 away from the first. (A checkerboard is the only
  way to avoid that along rows, and its diagonal neighbours then have to be ordered too.) Measured
  reach of a one-chunk change under exact key order (8 samples per cell; real worst cases are
  larger):

  | key | forest | dark forest | jungle |
  |---|---|---|---|
  | hash | 1 | 2 | 2 |
  | 2 x 2 tile (4 phases) | 1 | 2 | 1 |
  | 3 x 3 tile (9 phases) | 1 | 2 | 2 |
  | monotone (row-major) | 1 | 3 | 6 |
  | diagonal (x + z) | 1 | 3 | 5 |

  Add one for the reads and one for the writes: exact vanilla-read ordering needs at least +2
  rings, or waiting. That is the phase plan's cost.
- **(c) Blocking chains.** Even with fixed candidates, a line of trees in which each one stands
  under the previous one's crown can be any length in a dense forest. Whether the last one stands
  depends on the first, however far away. So no rule that looks at a bounded neighbourhood can
  equal "place them all in key order, each blocked by earlier crowns" everywhere. It must leave a
  gap, let a crown stand over a trunk, or change the blocking rule.

So the closest achievable rule removes (a) and (b) exactly and makes (c) as rare as possible,
always failing safe (a missing tree, never a wrong one).

### 10.3 What was tested

Model results: 5 seeds x flat and hilly for the means, 16 paired seeds for the decoupling test.
- *Over trunks*: live trees per chunk whose origin is under another chunk's live crown while their
  own crown covers that tree's origin. No vanilla order allows this.
- *Lattice*: spread of tree counts between position classes (chunk phase, or block cell colour).
  Vanilla's spiral or shuffled order gives 0.01 to 0.11.
- *Edge/centre*: tree density in a chunk's outer 3 columns over its centre. Vanilla: 0.98 to 1.03.

| Candidate | Rings / waiting | Over trunks a chunk (forest / dark / jungle) | Density vs vanilla (forest / dark / jungle) | Look | Real CPU | LOD work an area | Keep? |
|---|---|---|---|---|---|---|---|
| Exact order, hashed chunk keys | unbounded (10.2b) / waits | 0 | −0.4 / −0.2 / −0.4% | as vanilla | 1 | can't bound the margin | no: no bound |
| Exact order, 2 x 2 tiles (phase plan) | +2 / waits | 0 | −0.8 / +0.6 / −1.1% | **chunk checkerboard: 0.18 (taiga) to 0.32 (dark forest)** | 1 | 196 runs | no: pattern and rings |
| Exact order, monotone or diagonal keys | unbounded (6 measured) / waits | 0 | ±0.2% | trees favour one side of each chunk | 1 | can't bound | no |
| K (section 3) | 0 / none | 0.37 / 0.96 / 2.11 | **+4.6 / +16.0 / +15.4%** | edges 1.07 / 1.35 / 1.29 | 1.05 | 64 runs | no: density |
| K+S (3.6) | +1 / none | small | within 1% (collide.py) | ok | up to 2 | ≤ 164 runs, 12 x 12 ground | no: ring |
| Iterate K inside the 3 x 3 ("local key order": each chunk replays its lower-keyed neighbours in its own 3 x 3, then itself) | 0 / none | 0.007 / 0.049 / 0.115 | −0.4 / +0.1 / 0.0% | as vanilla | tree work x5 | 320 tree runs | no: crowns over trunks, cost |
| Two passes, first one reading its own chunk only ("P2") | 0 / none | 0.020 / 0.099 / 0.238 | −0.5 / −0.6 / −0.7% | as vanilla | tree work x2 | 164 | no: crowns over trunks |
| K, then veto foreign-blocked trees (stream kept) | 0 / none | 0 | −0.8 / **−4.8 / −6.0%** | ok | 1.1 | 64 + 36 lists | no: the vetoed tree's own victims stay dead |
| Priority from position (block cells in 4 colours) | 0 / none | 0 | +0 / +1.2 / +1.1% | **lattice 0.18 to 0.99** | 1.1 | as G | no: grid pattern, still gaps |
| **G** (fixed candidates, keyed blocking decided in each chunk's 3 x 3) | **0 / none** | **0 by construction** | **+0.1 / −0.2 / −0.3% (± 0.2 to 0.5)**, gaps −0.05 to −0.08% | **as vanilla**: edges 0.98 to 1.02, spacing as two vanilla orders differ | ~1.1 | 100 cheap candidate lists + today's 64 chunks of trees | **yes** |

G's priority was tried four ways. Chunk key, then stream order is closest to vanilla and is the
original key rule. A per-candidate hash is −1.0 to −1.4% in dense forests. Stream order, then
chunk key is −1.5 to −1.8%. Phase, then stream brings back the checkerboard.

### 10.4 Rule G

G changes only the tree family (biome tree features, huge mushrooms, fallen trees: `grows_trees`,
`generator_decoration.rs:2360`, plus fallen trees). Everything else stays rule K (3.2: private
reads, writes merged in key order).

1. **Fork the tree's random.** The placement chain keeps the shared stream. A tree placement's
   draws are `count` and `in_square`, which come before the filters, and the filters draw nothing
   (1.2). The feature called at a position, i.e. the `random_selector` and the tree it picks, gets
   its own `WorldgenRandom` seeded from `(decorationSeed, step, index, copy)`. `copy` is the
   position's number in the chain's output. Then **every candidate's position, kind and shape
   follows from the seed alone**. Only whether it passes the terrain needs the ground.
2. **Candidate list of a chunk E.** Run E's features up to its tree features, reading only E. A
   read outside E returns E's nearest column, which is what the model measured. Run the tree
   features in candidate mode: each position runs the filters (water depth, heightmap, biome,
   `would_survive`) on E's undecorated terrain plus E's own earlier features. It then runs a dry
   run of the tree (height draws, free-space test, shape) that writes nothing. Record the origin,
   κ and footprint of each candidate that passes. The footprint is the columns of the dry run's
   logs and leaves. The list depends on the seed and E's own terrain only, so it is computed once
   and kept on E's proto.
3. **Key.** `κ = (chunkHash(E), step, feature index, copy)`, the key of 3.2 with the trees in
   stream order inside a chunk.
4. **Status of D's candidates**, computed when D decorates. Walk the candidates of D's 3 x 3 in
   ascending κ. A candidate is **dead** if an earlier live candidate's footprint covers its origin
   column. It is **unknown** if an earlier unknown one does, or if a candidate outside the 3 x 3
   could. For that test, take the outside chunks' positions and footprints from the seed (step 1)
   and treat their terrain verdict as unknown. Otherwise it is **live**. Only live candidates grow.
5. **D's decoration.** The tree feature places D's live candidates in κ order, at their candidate
   origins, with their forked randoms, without running the filters again. Reads are private (3.2)
   and the merge is unchanged. The real 3 x 3 terrain can only stop blocks from being placed, never
   add any, so a placed tree covers no column outside its footprint.

### 10.5 Proof

- **G1.** E's candidate list, every footprint and κ are functions of the seed and E's undecorated
  terrain (steps 1 and 2).
- **G2.** Define the global greedy set `GG`: walk every candidate of the world in ascending κ and
  keep a candidate unless a kept one's footprint covers its origin. This is "placed in ascending key
  order, each blocked by earlier crowns", vanilla's rule in a fixed order. κ is well-founded: the
  hash is bounded and ties go by `(|x| + |z|, x, z)`, so `GG` is defined.
- **G3.** Within the window, a candidate marked live is in `GG` and one marked dead is not. By
  induction over κ: a live mark needs every earlier coverer in the window dead and none possible
  outside; a dead mark needs an earlier live coverer. Anything that depends on the outside is
  marked unknown.
- **Theorem.** The live set `A` is a subset of `GG`. So no live tree's origin is under an earlier
  live tree's crown: vanilla's blocking holds everywhere, across chunk edges too. A tree's status
  depends only on its chunk's 3 x 3 terrain, so with 3.3 the finished blocks are the same in every
  load order. The LOD running the same function on the same ground gets the same trees. ∎
- **Gaps.** The only difference from `GG` is `GG \ A`: trees whose status depends on a blocking
  chain that leaves the 3 x 3 (10.2c). In the model (`sim6.py`, 32 dense-forest worlds): **0 of
  58,415 live trees were outside `GG`, 37 trees of `GG` were left out (0.06%)**, and evaluating the
  chunks in a shuffled order changed nothing. By biome: 0 gaps in savanna, swamp, forest and taiga;
  0.002 to 0.004 a dark-forest chunk; 0.015 to 0.024 a jungle chunk, or 0.1 to 0.2% of jungle
  trees. Step 4's seed-only outside test should lower these further (not modelled).

### 10.6 How close to vanilla

- **Density.** Forking the stream doesn't move it. Paired test over 16 seeds, decoupled against
  vanilla: forest +0.08 ± 0.26%, taiga +0.33 ± 0.48%, dark forest −0.24 ± 0.35%, jungle
  −0.34 ± 0.18%. The window's gaps cost −0.05 to −0.08% on top.
- **Look.** Spacing between trees differs from vanilla by as much as two vanilla load orders differ
  from each other. Edge/centre density is 0.98 to 1.02 (K's is 1.07 to 1.35). There is no chunk or
  cell pattern.
- **Seed for seed**, positions are not vanilla's after a chunk's first candidate. That can't be
  avoided: keeping vanilla's shared stream is fact (a), which forces rings. Vanilla itself grows a
  different forest for each load order.
- **Terrain test from the own chunk only:** in the model, no verdict changes on flat ground, and 0.3%
  (jungle) to 1.5% (dark forest, 2 x 2 trunks) of candidates near steep chunk edges in hills. Such a
  tree's blocks inside the neighbour's slope are dropped by the merge, as vanilla drops leaves there.
- **Non-tree blockers across edges** (a neighbour's flower, rock or lake on a trunk cell) stay as in
  rule K (cases 7 to 10).

### 10.7 Costs

| | Real world, per chunk | LOD, per exact area |
|---|---|---|
| Extra rings / waiting | none / none (D needs only its 3 x 3 protos, as today) | none (ground: area + 1 ring, as today) |
| Candidate list | once per chunk: the shared draws, then per candidate a few column reads, the height draws and the free-space test on own data. Plus the chunk's own earlier surface features, own-chunk only | 100 lists (area and ring), each from that chunk's ground only, so cacheable per chunk and shared with neighbouring areas |
| Shapes | built for live candidates (and the few unknown ones that matter), cached with the list | as today: the live trees of 64 chunks |
| Status | greedy over the 3 x 3's candidates (up to ~500 in jungles): well under a millisecond | same, 64 times |
| Decoration | rule K's (+5 to 10% for the journal) | |
| Memory | a candidate list per proto (≤ ~55 entries) and the live footprints (30 to 60 columns each); K's journals | per-chunk candidate cache |

Against today, the extra CPU is the candidate lists and the own surface features before trees.
Both are small next to ores and noise; measure them with harness 9.2 and `STAND_NS`.

### 10.8 Where it goes

| Change | Where |
|---|---|
| Fork the random for tree-family roots: the closure passed to `place_with_biome_check` gets a fork keyed by a copy counter instead of the shared random | `generator_decoration.rs:525-533`; the copy count is known where the chain calls the feature, `placement/chain.rs:236-238` |
| Candidate mode: a `World` flag that clamps reads to the centre chunk and makes tree placement a dry run recording columns | `generator_decoration.rs` `read_block` `:950`, `read_fluid_state` `:958`, `scan_column` `:1013`, `height` `:1817`; `tree.rs:562` (`place_tree`) with a recording sink |
| Candidate list kept on the proto, computed on first use | `ProtoChunk` |
| Three-valued greedy | new `crates/sunrise-world/src/worldgen/tree_blocking.rs` (pure) |
| Place the live candidates, skipping the filters, in Keyed mode | the `place` callback, `generator_decoration.rs:513-540` |
| LOD: candidate lists for the window, statuses for the area, live trees placed | `generator.rs:3837-3855`; `tree_lod.rs:48` cache version bump |
| Streamer | as section 4: no ranking, no waiting |

### 10.9 Tests to add to section 9

1. `tree_blocking` unit tests: on random candidate fields (many seeds, dense and sparse), assert
   live ⊆ global greedy and no live origin under an earlier live crown. Shuffle the evaluation
   order and assert the same result. Report the gap rate.
2. Harness 9.2 (two load orders) and 9.3 (LOD against real on real ground) cover G unchanged:
   trees must match block for block.
3. Density (9.4): Keyed G against Vanilla mode over ~200 chunks per biome, within ±2%. Scan the
   real blocks for a trunk base with another chunk's crown above it while its own crown covers
   that tree's base: must be 0.

### 10.10 Recommendation

**Rule G**, in Keyed mode, with rule K for everything outside the tree family. It is the only
candidate that is order-free with no extra rings and no waiting, never lets a crown stand over
another tree's trunk, and keeps vanilla's density (within the model's noise) and texture. The LOD
computes it exactly from the ground it already fetches. A perfect rule (every tree that "place in
key order, blocked by earlier crowns" would grow) can't be computed from any bounded
neighbourhood (10.2c). G reaches that within about 0.1% of trees, and only by leaving a tree out,
never by adding one. Its cost is that a tree's position for a given seed no longer matches
vanilla's after each chunk's first candidate. Every rule that keeps vanilla's shared stream needs
extra rings (10.2a).
