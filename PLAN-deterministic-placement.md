# Plan: deterministic feature placement

Goal: real worldgen decorates chunks in an order that depends only on chunk coordinates, so
Distant Sunrises' stand-in trees (`tree_lod.rs`) can reproduce the real trees exactly where the
stand-in ground matches the real ground.

Research only: no code was changed. Line numbers are from `801c1a1b` (the other session may
shift them a little).

## What is order dependent today

**Not the seeds.** Each chunk is seeded the vanilla way, independently of every other chunk:
`set_decoration_seed(world_seed, chunk_x*16, chunk_z*16)` once per chunk
(`crates/sunrise-world/src/worldgen/decoration.rs:131`), then
`set_feature_seed(seed, index, step)` per placed feature
(`decoration.rs:169`), with structure pieces reseeded the same way per step
(`generator_decoration.rs:487`). The stand-in path reaches the same code
(`generator.rs:3838` calls `self.decorate`), so the seeds already match.

**The block state that features read.** A chunk's features write into its 3x3 neighbourhood
(`FEATURES_WRITE_RADIUS = 1`, `generator_decoration.rs:60`) and read it too. A tree's
free-space check, the ground it stands on, and how many random draws it uses therefore depend on
which neighbours were decorated first. Placement modifiers run lazily, as in vanilla, so one tree
that fails shifts every later tree of that feature in the chunk (the note at `tree_lod.rs:9-11`).
Two chunks interact if their 3x3 write zones overlap, which means up to 2 chunks apart.

**Who chooses that order.** The chunk streamer copies vanilla's player-ticket order:
- `crates/sunrise-world/src/worldgen/decoration_order.rs:1-31` is the design note (in vanilla
  itself, about 6% of overlapping pairs come out in a different order from run to run).
- `DecorationOrder::reassign` ranks chunks around the player's *current* centre
  (`decoration_order.rs:54-66`), called from `crates/sunrise-level/src/chunk_streamer.rs:2934-2946`
  whenever the centre or radius changes.
- Forced, extra and full-task areas are appended after the ranked chunks
  (`chunk_streamer.rs:2074-2080`, `2299-2300`, `2327`; `decoration_queue` at `351-369`).
- `blocked` (`decoration_order.rs:80-91`, used at `chunk_streamer.rs:3026`) only waits for
  lower-ranked neighbours that the streamer currently *wants* (`waits_for`,
  `chunk_streamer.rs:2989-3001`). At the edge of the loaded area a chunk is decorated before
  neighbours that load later. **That edge is exactly where LOD trees meet real ones.**

The result depends on where the player stood, the path they took, teleports, forceloads and
render distance. In multiplayer it also depends on the other players.

**The stand-in side** (`generator.rs:3702-3893`, `tree_blocks_area`):
- It decorates only the area's chunks, x-outer then z-inner (`generator.rs:3832-3855`).
- The one-chunk ground ring (`PAD = 1`, `3707`) is never decorated, so trees from ring chunks
  never block or spill into the area.
- It runs trees only (`trees_only`, `grows_trees` at `generator_decoration.rs:2360`). Other
  features use their own seeds, so skipping them doesn't shift any random stream. Only their
  blocks are missing.
- The mod asks for 8 x 8-chunk areas with that 1-chunk ground ring (`tree_lod.rs:30-33`,
  `grow` at `421-510`). `MAX_AREA_SIDE` is 16
  (`crates/sunrise-mod-vocab/src/world/detached_generator.rs:487`).

## Smallest design that works

### 1. A fixed order: 4 phases on a 2 x 2 tiling

`phase(x, z) = [0, 1, 3, 2][(x & 1) + 2 * (z & 1)]`, which gives (even, even) = 0,
(odd, even) = 1, (odd, odd) = 2, (even, odd) = 3.

Rule: **a chunk decorates only after every chunk next to it (Chebyshev distance 1) with a lower
phase has decorated.** Chunks of the same phase are never adjacent, so in any 3x3 there is
exactly one order. The result is then the same for every load order that keeps the rule, by
induction over decorated chunks.

How far the dependencies reach. I computed this exhaustively; the script is in this session's
scratchpad, `cone2.py`.
- With this permutation, a chunk's result depends on chunks at most **2** away (closure sizes
  1, 3, 7 and 13 by phase). Row-major phase numbering reaches 3.
- What it leaves open: two same-phase chunks exactly 2 apart both write into the chunk between
  them, in no fixed order. Their features only collide if both reach more than ~8 blocks into
  that middle chunk (lakes, geodes, large ore blobs, sculk patches). Trees reach 2 to 6 blocks
  past their chunk, so **for trees this order is exact**. Vanilla accepts the same kind of
  leftover.
- The fully strict alternative orders distance-2 pairs too and needs 9 phases on a 3 x 3 tiling.
  The best of all 9! numberings, `[[0,1,2],[7,6,3],[8,5,4]]` (indexed by `z%3`, `x%3`), still
  reaches **7** chunks (row-major reaches 16). That would need about 8 more rings of proto
  chunks generated past the view distance, roughly 2x the noise work at render distance 12.
  **Not recommended.** Note it as the upgrade path if exactness for lakes and geodes ever
  matters.

### 2. Real world (`sunrise-level` chunk streamer)

Put this behind one switch (`DecorationMode::{Vanilla, Fixed}`). Keep `Vanilla` as it is, so the
vanilla-parity tests and ledger stay valid.

| Change | Where |
|---|---|
| Add `pub fn phase(x, z) -> u8`, a `Fixed` mode, and `CLOSURE: [&[(i32,i32)]; 4]` (each phase's dependency offsets, at most 13, from the same search) | `crates/sunrise-world/src/worldgen/decoration_order.rs`, beside `blocked` (`80-91`) |
| `blocked` in Fixed mode: true if any of the 8 neighbours has a lower phase and is **not decorated, final, or failed**. It must not depend on whether the neighbour is currently wanted: that is the load-order leak | `decoration_order.rs:80-91`; call site `chunk_streamer.rs:3026-3034` |
| `decoration_queue` in Fixed mode: queue key = distance priority only, no ranks. `reassign` and `rank_or_append` become no-ops | `chunk_streamer.rs:351-369`, `2074-2080`, `2299-2300`, `2327`, `2934-2946` |
| `wants`: also want every chunk in the dependency set (`CLOSURE[phase]`) of a wanted chunk, so edge chunks can finish | `chunk_streamer.rs:2983-2987` |
| Proto margins +2: `margins(decorates)` from `(3, 2)` to `(5, 4)`; the retain range from 4 to 6 (`2975`, `5730`); the unload range from 3 to 5 (`3950`) | `chunk_streamer.rs:3933-3935`, `2975`, `3950`, `5730-5732` |
| Seeds and feature code | unchanged |

Cost: two more rings of proto (noise-stage) chunks, and two more decorated rings past the view
distance. That's about +27% proto generation at render distance 12 and +12% at 32, and nothing
once an area is loaded. Chunk generation stays parallel: no chunk waits on anything more than 1
away.

### 3. Stand-in side (engine `tree_blocks_area` and the mod)

| Change | Where |
|---|---|
| Decorate in phase order: for phase 0..4, every chunk of that phase (order inside a phase doesn't matter) | `crates/sunrise-world/src/worldgen/generator.rs:3832-3855` (today x-outer, z-inner) |
| Decorate a margin: the mod asks for the area **plus 3 chunks on every side**: `origin - 3`, `size = AREA + 6 = 14` (at most 16, so the API is unchanged). It then keeps only blocks in the 8 x 8 area's own columns. Why 3: a block in the area can be written by a chunk 1 outside it, and that chunk depends on chunks 2 further out | `extras/mods/distant-sunrises/src/tree_lod.rs:430-431` (`chunk`, `origin`), `WINDOW` at `33`, filter on `pos` in the loop at `527-549` |
| Margin only for exact areas: rough areas (past `EXACT = 320` blocks) keep margin 0, since their ground is interpolated anyway | `tree_lod.rs:355` (where `step` is chosen) |
| Bump the cache version: areas saved under the old order are wrong | `tree_lod.rs:46` `CACHE_VERSION` 3 → 4 |
| Ground tiles: already fetched from `origin` and `WINDOW` | `tree_lod.rs:436-443`, no other change |
| Backend size checks: `side = (size + 2) * 16`, which still holds for size 14 | `crates/sunrise-gameplay/src/game/modding/native_detached_generation.rs:411-420` |

With output clipped to each area's own columns, neighbouring areas tile exactly: no seam and no
duplicate boxes. Trees spilling in from outside come from the margin; trees spilling out are
drawn by the neighbouring area.

Cost: an exact area decorates 14² = 196 chunks instead of 64 (3x the stand-in CPU). Only areas
between vanilla's edge and 320 blocks are exact, about 16 areas at render distance 12, and they
are cached on disk. Rough areas cost the same as today.

## Risks

- **Seams between orders.** Chunks decorated before the switch keep their blocks. A new chunk
  next to an old one just reads what is there, so nothing breaks. It differs from the LOD only
  locally, and only in old worlds. Proto `decorated` flags are already saved (the streamer reads
  them through `is_decorated`), so the rule holds across restarts.
- **Final chunks from old saves** (`has_final && !saves_beside_final`, `chunk_streamer.rs:3044-3050`):
  counts as decorated for `blocked`. No change.
- **Structures.** Pieces are placed during each chunk's own decoration, clipped to that chunk
  (`generator_decoration.rs:470-506`). The fixed order makes trees vs. pieces deterministic.
  The stand-in still skips structures (`trees_only`), so LOD trees can stand inside villages.
  That isn't caused by ordering; a follow-up could drop stand-in trees in chunks with structure
  references.
- **Non-tree features.** Lakes, disks, boulders and ice spikes in a neighbour can change the
  ground under a real tree. The stand-in doesn't run them, so those trees can still differ
  (already true today). The order fix removes the load-order part only.
- **Vanilla parity.** Fixed mode departs on purpose from vanilla's own, path-dependent order.
  Keep `Vanilla` selectable. Mark the ledger entry for decoration order
  (`tools/port_ledger.py`) as "vanilla mode only". The tests in `decoration_order.rs:250-420`
  stay as they are for `Vanilla`.
- **Stalls.** If a lower-phase neighbour fails to generate, it is in `failed` and must count as
  done for `blocked`, or the chunk next to it waits forever. Same for chunks outside the world
  border.
- **Multiplayer.** This gets better: the order no longer depends on where several players stand.

## Checks (quick first)

1. **Unit test, no game, a few seconds** (`sunrise-world`): decorate a 10 x 10 chunk window
   twice in two different orders that both keep the rule (phase-major x-outer, and phase-major
   with z-outer reversed). Assert the inner 6 x 6 chunks' blocks are identical. Then show that
   the current x-outer order breaks it (the test fails on plain x-outer vs z-outer).
2. **Stand-in vs real** (existing ignored test `generator.rs:4569`,
   `stand_in_trees_stand_where_the_real_ones_do`): decorate the real side in phase order with a
   3-chunk margin instead of one 3x3 region per chunk. The shared-columns ratio should rise from
   today's ≥ 50% floor. Whatever remains is ground mismatch, not order. Run with
   `--ignored --nocapture`.
3. **In game, two paths:** make a world with Fixed on, `/tp` straight to (5000, 5000), save and
   quit. Make the same seed again, `/tp` to (5000 + 400, 5000), fly back to (5000, 5000), save.
   Dump the same chunks from both saves with `crates/sunrise-world/examples/probe/chunk_dump.rs`
   and diff them: they should be identical (with Vanilla mode they differ).
4. **In game, LOD swap:** with Distant Sunrises on, stand still and look at a forest just past
   vanilla's edge. Drop the render distance (e.g. 12 → 8) so real chunks give way to LOD trees,
   then raise it again. Trees should stay in place. `/ds status` shows `trees_missing=0` once the
   areas are grown.
