# Typed bulk block edits

Call `level.edit_blocks(host, &edit)` on an active or parked server `LevelRef`.
Use complete `BlockState` values in `BlockEdit.palette`. Construct them with
`BlockState::of(&host.block_states(), block, constraints)` (or change an existing state
with `with`). `filters` contains owned `StatePredicate` values. Use
`StatePredicate::block(block, constraints)` once the block registry has resolved. It checks
property names and values against the game's block definition, not a caller's metadata.
`StatePredicate::tag(tag, constraints)` retains arbitrary property requirements, including
for an empty tag. Both constructors reject duplicate properties.

A predicate requires block identity or tag membership and every supplied property.
Omitted properties are wildcards, never default-state requirements. An unknown or
missing property on a tag member never matches. Sparse, non-Cartesian state tables
are supported: a partial predicate does not need to form a complete state with defaults.

Construct predicates once and pass them directly. To inspect a predicate, use
`block_key()` or `tag_key()` and borrow `constraints()`. Predicates and edits are
native values, not Wire payloads.

Before any mutation, the game resolves palette states and filter names and checks
run indices; a refusal returns `BlockEditError` with nothing changed. `BlockRun.only` can refer to any existing filter at that index. NBT
is not representable. Unloaded chunks and out-of-height portions of runs are skipped.
Edits preserve strict block-entity behavior, drop no contents from replaced block
entities, notify no neighbors and send whole changed chunks with their resulting connection groups.
Inside a transaction in the edited level, the new states and entities are visible immediately.
Abort restores the original states, resident block entities and connection groups; only the
outermost commit in that level publishes the changed chunks. Without an open transaction in
the edited level, the edit commits immediately, even if another level has a transaction open.
When a bulk edit and a `LevelRef::set_block` write touch the same position, they replay in
call order. Only the ordinary write can spill contents or notify neighbors.

## Stream column heights and blocks

`LevelRef::visit_surface_heights(host, columns, heightmap, visit)` works on both sides
(active and parked server levels, and the client's open level). It streams each column's
loaded height (`Option<i32>`) in input order without loading chunks or enforcing a fixed
column-count cap, stopping early when `visit` returns `ControlFlow::Break(())`.

`LevelRef::visit_columns(host, columns, heightmap, (below, above), visit)` streams loaded
server columns one at a time as borrowed `ColumnSlice<'a>` views (or `None` where the chunk
is not loaded), with no column-count or total-block cap:

- `slice.base` is the column's height on `heightmap`.
- `slice.blocks` holds the complete `BlockState` values from `base - below` up to
  `base + above - 1`, bottom first (air outside the chunk's vertical range). `below + above`
  must lie in `1..=level_height` (`LevelHeightAccessor.getHeight`).
- `slice.water_color` carries the `0xRRGGBB` server-side biome JSON water colour
  (`BiomeSpecialEffects.waterColor`) at the column's top (`base - 1`). Colormap-derived
  grass and foliage tints are client-side only. See
  [Read blended biome tints on the client](biomes.md#read-blended-biome-tints-on-the-client)
  for `ClientHost::biome_tint(pos, resolver)` and the equivalent read inside a block tint callback.

## Query terrain before loading chunks

`LevelRef::detached_generator(host)` returns a thread-safe `DetachedChunkGenerator` bound to an
open server level's generator, without creating, holding, or loading chunks. Clone and move it
onto background worker threads to avoid blocking the server tick.

- `sample_column_grid(origin, step, side, quality)` samples an aligned `side × side` grid of
  vertical columns at `(origin[0] + dx * step, origin[1] + dz * step)` without loading chunks
  (a single column is `side = 1`), anchored on vanilla's `ChunkGenerator.getBaseColumn` and
  `getBaseHeight`:
  - `ColumnGrid` stores deduplicated `blocks()` (`&[BlockState]`) and `biomes()` (`&[BiomeKey]`)
    palettes and one flat span array across the mod-API boundary.
  - `column_spans(dx, dz)` returns non-air vertical runs `[y0, y1)` ordered bottom-to-top (air
    runs are omitted). `column_biome(dx, dz)` returns `Option<&BiomeKey>`, `column_surface_y(dx, dz)`
    returns vanilla `OCEAN_FLOOR` height, and `column_water_y(dx, dz)` returns fluid height above
    the surface (or `None` on dry land / void).
  - `ColumnGridQuality::Exact` matches undecorated `GenerationStage::Surface` columns without cave
    carving or local fluid aquifers (`Aquifer.createDisabled`: sea-level fluid is included, while
    underground and local aquifer water and lava pockets are not sampled). `ColumnGridQuality::Approximate`
    uses a 64-block coarse vertical band pass, shared 2D density planes, and a coarser vertical step
    at wide `step`, trading thin overhangs and floating islands for higher throughput.
  - Rejects `step <= 0`, `side == 0`, coordinate overflow, or out-of-bounds corners with
    `Err(GenerationError::InvalidPos)`. Custom generators without a noise column pipeline return
    `Err(GenerationError::Unavailable)`.
  - Features (trees, ores, lakes and decorations) and slope rules are not included.
- `generate_chunk(pos, stage)` generates a full in-memory `ChunkSnapshot` up to `GenerationStage`
  (`Biomes`, `Noise`, `Surface`, `Carvers`, `Features`, `Light`) without mutating live chunks or
  saves. `Biomes..=Carvers` match live worldgen bit-for-bit (`has_light() == false`); `Features`
  and `Light` decorate over a detached 3x3 scratch neighbourhood, and only `Light` runs the light
  engine (`has_light() == true`).
- Once the level closes, remaining handles return `Err(GenerationError::Unavailable)` and release
  their worker state immediately.

#### Upgrading one saved compound

When a mod imports a schematic, quest book or other saved data, pass the compound and the
`DataVersion` of its source to `host.upgrade_nbt(kind, data_version, nbt)`. This runs the game's
own data fixers through the current data version. The method is available on both sides and
needs no world. It does not stamp a `DataVersion` or run fixes for an enclosing chunk or file.

Choose an `NbtDataType` for what the compound represents: `ItemStack`, `BlockState`,
`BlockEntity`, `Entity` or `EntityTree`. For example, an importer can upgrade a saved stack
with `host.upgrade_nbt(NbtDataType::ItemStack, source_version, stack_nbt)?` before decoding it
with `ItemStack::from_nbt`. For entities, choose `EntityTree` if the root's riders or
passengers should also be upgraded; `Entity` does not fix the root's riding tree. Vanilla's
standalone entity and block-entity fixers can retain old root keys alongside the upgraded fields.

Unknown mod IDs are preserved, though generic format changes like the item-stack count and
components still apply. A well-formed compound from the current game version is unchanged.
Data older than the first schema is read with that schema, as in vanilla. Pass `-1` for
unversioned data.

`NbtUpgradeError` distinguishes a future source version, a malformed compound (for example,
one missing its `id`, called `Name` on block states before DataVersion 5006), and legacy
tables that a fix needed but could not read. `TooDeep` and `UpgradedTooDeep` distinguish
input and output past vanilla's NBT read depth. This counts the root at level zero and includes
wrapper compounds when a mixed list is encoded. The upgrade has no size or node cap.
