use crate::world::chunk_snapshot::ChunkSnapshot;
use crate::{BiomeKey, BlockState};
use std::fmt;
use std::sync::Arc;

/// Generation stage requested from [`DetachedChunkGenerator::generate_chunk`].
///
/// Follows vanilla 26.3's `net.minecraft.world.level.chunk.status.ChunkStatus` progression
/// (`BIOMES -> TERRAIN -> FEATURES -> INITIALIZE_LIGHT -> LIGHT -> SPAWN -> FULL`), exposing the
/// three sub-phases of `ChunkStatus.TERRAIN` ([`Self::Noise`], [`Self::Surface`], and
/// [`Self::Carvers`]) so callers can stop before surface painting or cave carving when they only
/// need coarse terrain.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, sunrise_mod_api_macros::Wire,
)]
#[non_exhaustive]
pub enum GenerationStage {
    /// `ChunkStatus.BIOMES`: biome layout only (3D quart biomes, no terrain blocks).
    /// Deterministic and bit-exact with live worldgen. `has_light() == false`.
    Biomes,
    /// First sub-phase of `ChunkStatus.TERRAIN`: noise terrain and aquifers (default
    /// stone/fluid/air; flat layers for superflat), before surface rules or carvers.
    /// Deterministic and bit-exact with live worldgen. `has_light() == false`.
    Noise,
    /// Second sub-phase of `ChunkStatus.TERRAIN`: noise plus surface rules (grass, sand, snow,
    /// badlands strata, bedrock), before cave/ravine carvers.
    /// Deterministic and bit-exact with live worldgen. `has_light() == false`.
    Surface,
    /// Complete `ChunkStatus.TERRAIN`: surface plus caves and ravines.
    /// Deterministic and bit-exact with live worldgen. `has_light() == false`.
    Carvers,
    /// `ChunkStatus.FEATURES`: decorated as vanilla would (trees, lakes, ores, structures) over a
    /// 3x3 detached scratch neighbourhood. Not guaranteed identical to the saved world (cross-chunk
    /// placements from neighbours' decoration passes and generation order are not replicated).
    /// `has_light() == false`.
    Features,
    /// `ChunkStatus.LIGHT`: [`Self::Features`] followed by the engine's real light engine over the
    /// detached 3x3 neighbourhood. Produces real sky and block light (`has_light() == true`). Not
    /// guaranteed identical to the saved world for the same reasons as [`Self::Features`].
    Light,
}

/// Why a detached generation or surface sample call failed.
// no wire: returned only to the caller of the in-process DetachedChunkGenerator.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GenerationError {
    /// Level closed, client side, or dimension has no detached generator.
    Unavailable,
    /// Out-of-bounds chunk or column coordinate (`!ChunkPos.isValid`).
    InvalidPos,
    /// Generator returned an error or panicked (contained; does not crash the server).
    Failed(String),
}

impl fmt::Display for GenerationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable => f.write_str("detached chunk generator is unavailable"),
            Self::InvalidPos => f.write_str("chunk or column position is out of bounds"),
            Self::Failed(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for GenerationError {}

/// Sampling fidelity for [`DetachedChunkGenerator::sample_column_grid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColumnGridQuality {
    /// Exact vanilla vertical density lattice (8-block Y step, 8-block surface-rule depth).
    /// Matches undecorated [`GenerationStage::Surface`] columns without cave carving or local
    /// fluid aquifers (`Aquifer.createDisabled` / `DisabledAquifer`: sea-level fluid is included,
    /// while underground and above-sea-level local aquifer water and lava pockets are not sampled).
    Exact,
    /// Coarse-band accelerated sampling using a 64-block vertical band pass, shared 2D density
    /// planes, a coarser vertical lattice at wide `step`, and 2-block surface-rule depth at
    /// `step >= 16`.
    ///
    /// **What it drops:** thin overhangs and floating islands that fall between coarse vertical
    /// lattice samples or outside the detected surface band.
    Approximate,
}

/// One vertical run `[y0, y1)` (half-open, exclusive upper bound) of a single block state in a
/// sampled column.
///
/// Air runs are omitted: gaps between spans and heights above the highest span are air.
// no wire: returned only by the in-process `DetachedChunkGenerator::sample_column_grid`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnSpan {
    /// Lowest block Y in this run (inclusive).
    pub y0: i32,
    /// One above the highest block Y in this run (exclusive, `y0 < y1`).
    pub y1: i32,
    /// Index into [`ColumnGrid::blocks`].
    pub block: u32,
}

/// Palette-indexed grid of `side * side` vertical terrain columns at
/// `(origin[0] + dx * step, origin[1] + dz * step)` in row-major (`dz * side + dx`) order,
/// anchored on vanilla's `ChunkGenerator.getBaseColumn` and `getBaseHeight`.
///
/// Vertical spans are stored in one flat slice indexed per column across the mod-API boundary,
/// with block states and biomes deduplicated into per-grid palettes. Air runs are omitted from
/// [`Self::column_spans`]; spans within each column are ordered bottom-to-top (`y0 < y1`,
/// non-overlapping).
// no wire: returned only by the in-process `DetachedChunkGenerator::sample_column_grid`.
// exhaustive: opaque grid value with private storage; constructed only by the engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnGrid {
    origin: [i32; 2],
    step: i32,
    side: usize,
    blocks: Vec<BlockState>,
    biomes: Vec<BiomeKey>,
    column_biomes: Vec<Option<u32>>,
    column_surface_y: Vec<Option<i32>>,
    column_water_y: Vec<Option<i32>>,
    span_offsets: Vec<u32>,
    spans: Vec<ColumnSpan>,
}

/// Engine-only constructor inputs for [`build_column_grid`].
// hidden: engine-only builder input; mods obtain grids from `DetachedChunkGenerator::sample_column_grid`.
#[doc(hidden)]
pub struct ColumnGridParts {
    pub origin: [i32; 2],
    pub step: i32,
    pub side: usize,
    pub blocks: Vec<BlockState>,
    pub biomes: Vec<BiomeKey>,
    pub column_biomes: Vec<Option<u32>>,
    pub column_surface_y: Vec<Option<i32>>,
    pub column_water_y: Vec<Option<i32>>,
    pub span_offsets: Vec<u32>,
    pub spans: Vec<ColumnSpan>,
}

/// Validate invariants and assemble a [`ColumnGrid`]. Engine-only (`mod_api::__private`).
// hidden: engine-only constructor; exposed solely under `mod_api::__private`.
#[doc(hidden)]
pub fn build_column_grid(parts: ColumnGridParts) -> Result<ColumnGrid, GenerationError> {
    let total = parts
        .side
        .checked_mul(parts.side)
        .ok_or(GenerationError::InvalidPos)?;
    if parts.step <= 0
        || parts.side == 0
        || parts.column_biomes.len() != total
        || parts.column_surface_y.len() != total
        || parts.column_water_y.len() != total
        || parts.span_offsets.len() != total + 1
    {
        return Err(GenerationError::Failed(
            "invalid column grid array lengths".to_owned(),
        ));
    }
    let span_len = parts.spans.len();
    let mut prev = 0usize;
    for &off in &parts.span_offsets {
        let off = off as usize;
        if off < prev || off > span_len {
            return Err(GenerationError::Failed(
                "invalid column grid span offsets".to_owned(),
            ));
        }
        prev = off;
    }
    let block_count = parts.blocks.len() as u32;
    if parts.spans.iter().any(|s| s.block >= block_count) {
        return Err(GenerationError::Failed(
            "column grid span block index out of range".to_owned(),
        ));
    }
    let biome_count = parts.biomes.len() as u32;
    if parts
        .column_biomes
        .iter()
        .flatten()
        .any(|&b| b >= biome_count)
    {
        return Err(GenerationError::Failed(
            "column grid biome index out of range".to_owned(),
        ));
    }
    Ok(ColumnGrid {
        origin: parts.origin,
        step: parts.step,
        side: parts.side,
        blocks: parts.blocks,
        biomes: parts.biomes,
        column_biomes: parts.column_biomes,
        column_surface_y: parts.column_surface_y,
        column_water_y: parts.column_water_y,
        span_offsets: parts.span_offsets,
        spans: parts.spans,
    })
}

impl ColumnGrid {
    /// World block `[x, z]` of column `(0, 0)`.
    pub fn origin(&self) -> [i32; 2] {
        self.origin
    }

    /// Block spacing between adjacent columns along X and Z.
    pub fn step(&self) -> i32 {
        self.step
    }

    /// Number of columns along each horizontal axis (`side * side` total).
    pub fn side(&self) -> usize {
        self.side
    }

    /// Deduplicated block-state palette referenced by [`ColumnSpan::block`].
    pub fn blocks(&self) -> &[BlockState] {
        &self.blocks
    }

    /// Deduplicated biome-key palette referenced by [`Self::column_biome_index`].
    pub fn biomes(&self) -> &[BiomeKey] {
        &self.biomes
    }

    fn index(&self, dx: usize, dz: usize) -> Option<usize> {
        (dx < self.side && dz < self.side).then(|| dz * self.side + dx)
    }

    /// Non-air vertical block spans at column `(dx, dz)`, ordered bottom-to-top.
    /// Returns an empty slice for void columns or out-of-range indices.
    pub fn column_spans(&self, dx: usize, dz: usize) -> &[ColumnSpan] {
        let Some(idx) = self.index(dx, dz) else {
            return &[];
        };
        let start = self.span_offsets[idx] as usize;
        let end = self.span_offsets[idx + 1] as usize;
        &self.spans[start..end]
    }

    /// Biome at column `(dx, dz)`, or `None` for void columns or out-of-range indices.
    pub fn column_biome(&self, dx: usize, dz: usize) -> Option<&BiomeKey> {
        let idx = self.column_biome_index(dx, dz)? as usize;
        self.biomes.get(idx)
    }

    /// Index into [`Self::biomes`] for column `(dx, dz)`, or `None` for void / out-of-range.
    pub fn column_biome_index(&self, dx: usize, dz: usize) -> Option<u32> {
        let idx = self.index(dx, dz)?;
        self.column_biomes[idx]
    }

    /// Vanilla `OCEAN_FLOOR` height (one above the highest solid non-fluid block) at `(dx, dz)`,
    /// matching `ChunkGenerator.getBaseHeight(..., Heightmap.Types.OCEAN_FLOOR_WG)`.
    pub fn column_surface_y(&self, dx: usize, dz: usize) -> Option<i32> {
        let idx = self.index(dx, dz)?;
        self.column_surface_y[idx]
    }

    /// One above the highest fluid block sitting above the solid surface at `(dx, dz)`, or `None`
    /// on dry land or void columns.
    pub fn column_water_y(&self, dx: usize, dz: usize) -> Option<i32> {
        let idx = self.index(dx, dz)?;
        self.column_water_y[idx]
    }
}

pub use sunrise_core::density::export::SurfaceProgram;
/// A [`SurfaceProgram`]'s `final_density` as two sets, for exact column tops (`SurfaceProgram::exact`).
pub use sunrise_core::density::export::ExactSets;
/// The CPU evaluator of a [`SurfaceProgram`]'s words, the reference a GPU kernel is checked against.
pub use sunrise_core::density::export_eval::Tables as SurfaceTables;
/// The surface rules a [`SurfaceProgram`] may carry (`SurfaceProgram::rules`).
pub use sunrise_core::density::export_rules::SurfaceRules;

/// A `side * side` grid of far-terrain surface estimates `step` blocks apart from `origin`, in
/// row-major (`dz * side + dx`) order, from [`DetachedChunkGenerator::sample_surface_grid`].
// no wire: returned only by the in-process `DetachedChunkGenerator::sample_surface_grid`.
// exhaustive: opaque grid value with private storage; constructed only by the engine.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceGrid {
    origin: [i32; 2],
    step: i32,
    side: usize,
    biomes: Vec<BiomeKey>,
    samples: Vec<Option<(f32, u32)>>,
}

/// Validate and assemble a [`SurfaceGrid`] from `(height, index into biomes)` samples.
/// Engine-only (`mod_api::__private`).
// hidden: engine-only constructor; exposed solely under `mod_api::__private`.
#[doc(hidden)]
pub fn build_surface_grid(
    origin: [i32; 2],
    step: i32,
    side: usize,
    biomes: Vec<BiomeKey>,
    samples: Vec<Option<(f32, u32)>>,
) -> Result<SurfaceGrid, GenerationError> {
    let total = side.checked_mul(side).ok_or(GenerationError::InvalidPos)?;
    if step <= 0 || side == 0 || samples.len() != total {
        return Err(GenerationError::Failed(
            "invalid surface grid dimensions".to_owned(),
        ));
    }
    if samples
        .iter()
        .flatten()
        .any(|&(_, b)| b as usize >= biomes.len())
    {
        return Err(GenerationError::Failed(
            "surface grid biome index out of range".to_owned(),
        ));
    }
    Ok(SurfaceGrid {
        origin,
        step,
        side,
        biomes,
        samples,
    })
}

impl SurfaceGrid {
    /// World block `[x, z]` of sample `(0, 0)`.
    pub fn origin(&self) -> [i32; 2] {
        self.origin
    }

    /// Block spacing between adjacent samples along X and Z.
    pub fn step(&self) -> i32 {
        self.step
    }

    /// Number of samples along each horizontal axis.
    pub fn side(&self) -> usize {
        self.side
    }

    /// Deduplicated biome palette referenced by [`Self::biome_index`].
    pub fn biomes(&self) -> &[BiomeKey] {
        &self.biomes
    }

    fn sample(&self, dx: usize, dz: usize) -> Option<(f32, u32)> {
        (dx < self.side && dz < self.side)
            .then(|| self.samples[dz * self.side + dx])
            .flatten()
    }

    /// Estimated surface height (blocks) at `(dx, dz)`: the noise router's `chunk_surface_level`
    /// (vanilla's preliminary surface), or `None` where sampling failed.
    pub fn height(&self, dx: usize, dz: usize) -> Option<f32> {
        self.sample(dx, dz).map(|(h, _)| h)
    }

    /// Index into [`Self::biomes`] of the noise biome at `(dx, dz)` and that height.
    pub fn biome_index(&self, dx: usize, dz: usize) -> Option<u32> {
        self.sample(dx, dz).map(|(_, b)| b)
    }

    /// Noise biome at `(dx, dz)` and that height.
    pub fn biome(&self, dx: usize, dz: usize) -> Option<&BiomeKey> {
        self.biomes.get(self.biome_index(dx, dz)? as usize)
    }
}

// hidden: engine-only backend trait; mods interact with `DetachedChunkGenerator`.
#[doc(hidden)]
pub trait DetachedGeneratorBackend: Send + Sync + 'static {
    fn generate_chunk(
        &self,
        pos: [i32; 2],
        stage: GenerationStage,
    ) -> Result<ChunkSnapshot, GenerationError>;

    fn generate_area(
        &self,
        origin: [i32; 2],
        size: [usize; 2],
        stage: GenerationStage,
    ) -> Result<Vec<ChunkSnapshot>, GenerationError>;

    fn sample_column_grid(
        &self,
        origin: [i32; 2],
        step: i32,
        side: usize,
        quality: ColumnGridQuality,
    ) -> Result<ColumnGrid, GenerationError>;

    fn sample_surface_grid(
        &self,
        origin: [i32; 2],
        step: i32,
        side: usize,
        band_limit: bool,
    ) -> Result<SurfaceGrid, GenerationError> {
        let _ = (origin, step, side, band_limit);
        Err(GenerationError::Unavailable)
    }

    fn gpu_surface_program(&self) -> Option<SurfaceProgram> {
        None
    }

    fn stand_in_trees(
        &self,
        origin: [i32; 2],
        size: [usize; 2],
        levels: &[f32],
        tops: &[Option<BlockState>],
        biomes: &[Option<&str>],
    ) -> Result<Vec<([i32; 3], BlockState)>, GenerationError> {
        let _ = (origin, size, levels, tops, biomes);
        Err(GenerationError::Unavailable)
    }
}

/// Thread-safe, read-only handle to a server level's world generator.
///
/// Obtained from [`crate::LevelRef::detached_generator`]. Safe to clone and invoke on background
/// worker threads (`Send + Sync + 'static`). Executes purely in memory without mutating the live
/// world, streaming tickets, or save directory. Once the level closes, every call returns
/// `Err(GenerationError::Unavailable)` and idle worker state is released immediately.
// no wire: in-process thread-safe handle to the level's world generator for worker threads.
// exhaustive: opaque handle with private backend field; constructed only by the engine.
#[derive(Clone)]
pub struct DetachedChunkGenerator {
    backend: Arc<dyn DetachedGeneratorBackend>,
}

impl DetachedChunkGenerator {
    // hidden: engine-only constructor; mods obtain generators from `LevelRef::detached_generator`.
    #[doc(hidden)]
    pub fn from_backend(backend: Arc<dyn DetachedGeneratorBackend>) -> Self {
        Self { backend }
    }

    /// Generates one chunk up to `stage` purely in memory on the caller's thread and returns it
    /// as an immutable [`ChunkSnapshot`].
    ///
    /// - Never adds the chunk to the live world or save directory.
    /// - Never fires chunk-load or chunk-save hooks.
    /// - Bit-exact with live worldgen for [`GenerationStage::Biomes`], [`GenerationStage::Noise`],
    ///   [`GenerationStage::Surface`], and [`GenerationStage::Carvers`].
    /// - [`GenerationStage::Features`] and [`GenerationStage::Light`] run decoration over a 3x3
    ///   detached scratch neighbourhood and are not guaranteed identical to the saved world.
    /// - Only [`GenerationStage::Light`] computes light (`has_light() == true`); earlier stages
    ///   never fabricate light (`has_light() == false`).
    /// - Returns `Err(GenerationError::Unavailable)` once the level closes.
    pub fn generate_chunk(
        &self,
        pos: [i32; 2],
        stage: GenerationStage,
    ) -> Result<ChunkSnapshot, GenerationError> {
        self.backend.generate_chunk(pos, stage)
    }

    /// Generates the `size[0] x size[1]` chunks from chunk `origin` up to `stage` purely in
    /// memory on the caller's thread and returns every one of them, row-major (z outer, x
    /// inner): chunk `(origin[0] + dx, origin[1] + dz)` is at index `dz * size[0] + dx`.
    ///
    /// The same guarantees as [`Self::generate_chunk`] apply, with one difference for
    /// [`GenerationStage::Features`] and [`GenerationStage::Light`]: the area is decorated
    /// together, as live worldgen decorates loaded chunks. Every chunk of the area and the ring
    /// around it is decorated with its own 3x3 neighbourhood, so each returned chunk carries its
    /// own features and the ones its eight neighbours place into it (a tree across a chunk
    /// border is whole, inside the area and at its edge), and the work around the area is shared:
    /// `(size[0] + 4) * (size[1] + 4)` chunks are generated to `Carvers` for
    /// `size[0] * size[1]` returned, against nine for each [`Self::generate_chunk`] call. The
    /// result is the live world's for the same decoration order (x outer, z inner over the area
    /// and its ring); decoration is order dependent, so it is not guaranteed identical to a saved
    /// world, which other chunks decorated first.
    ///
    /// - Each side of `size` must be `1..=`[`Self::MAX_AREA_SIDE`], and every chunk of the area
    ///   and its two-chunk margin must be valid, or `Err(GenerationError::InvalidPos)`.
    /// - Returns `Err(GenerationError::Unavailable)` once the level closes.
    pub fn generate_area(
        &self,
        origin: [i32; 2],
        size: [usize; 2],
        stage: GenerationStage,
    ) -> Result<Vec<ChunkSnapshot>, GenerationError> {
        self.backend.generate_area(origin, size, stage)
    }

    /// The largest side, in chunks, [`Self::generate_area`] accepts.
    pub const MAX_AREA_SIDE: usize = 16;

    /// Samples an aligned `side * side` grid of vertical terrain columns at
    /// `(origin[0] + dx * step, origin[1] + dz * step)` purely in memory on the caller's thread,
    /// without creating, holding, or loading chunks.
    ///
    /// Anchored on vanilla's `ChunkGenerator.getBaseColumn` and `getBaseHeight`. A single column
    /// query is `side = 1`.
    ///
    /// - Rejects `step <= 0`, `side == 0`, coordinate overflow, or out-of-bounds corners
    ///   (`!ChunkPos.isValid`) with `Err(GenerationError::InvalidPos)`.
    /// - Returns `Err(GenerationError::Unavailable)` once the level closes or for custom
    ///   generators without a noise column pipeline.
    pub fn sample_column_grid(
        &self,
        origin: [i32; 2],
        step: i32,
        side: usize,
        quality: ColumnGridQuality,
    ) -> Result<ColumnGrid, GenerationError> {
        self.backend.sample_column_grid(origin, step, side, quality)
    }

    /// Samples a `side * side` grid of surface estimates at
    /// `(origin[0] + dx * step, origin[1] + dz * step)`: the terrain surface (the top of the
    /// overworld's `sloped_cheese` density, searched down from vanilla's preliminary surface on
    /// its 8-block cell lattice and refined to the crossing inside the cell; the preliminary
    /// surface itself for generators without one) and the noise biome at that height, without
    /// caves, surface rules, aquifers or carvers. Far cheaper than [`Self::sample_column_grid`],
    /// for terrain seen from far away: about half a block from its exact surface, missing
    /// overhangs, cave mouths and the top slide above y ~240.
    ///
    /// With `band_limit`, noise detail finer than the grid can resolve (above `0.5 / step`
    /// cycles per block) is faded out rather than aliased, so coarse grids show the large-scale
    /// shape of the land. Not vanilla: only for far previews.
    ///
    /// - Rejects `step <= 0`, `side == 0` or coordinate overflow with
    ///   `Err(GenerationError::InvalidPos)`.
    /// - Returns `Err(GenerationError::Unavailable)` once the level closes or for generators
    ///   without a noise router.
    pub fn sample_surface_grid(
        &self,
        origin: [i32; 2],
        step: i32,
        side: usize,
        band_limit: bool,
    ) -> Result<SurfaceGrid, GenerationError> {
        self.backend
            .sample_surface_grid(origin, step, side, band_limit)
    }

    /// The tables a GPU kernel needs to compute [`Self::sample_surface_grid`] (the router's 2D
    /// surface level, its climate fields and the biome search), or `None` when this generator
    /// cannot be flattened (superflat, mod terrain, a biome source other than plain multi-noise,
    /// a density function the exporter lacks). Not vanilla: for far-terrain previews.
    pub fn gpu_surface_program(&self) -> Option<SurfaceProgram> {
        self.backend.gpu_surface_program()
    }

    /// The trees vanilla grows on the `size[0] x size[1]` chunks from chunk `origin`, on
    /// stand-in ground instead of generated terrain: each column of the area and the chunk ring
    /// around it (`(size + 2) * 16` columns a side, z outer, x inner, from block
    /// `(origin - 1) * 16`) is a surface at `levels` (rounded; `NaN`: no ground) topped with
    /// its block of `tops` (`None`: grass), with water up to sea level over it. Only the biome
    /// features that grow trees or huge mushrooms decorate it, with vanilla's seeds, placement
    /// and shapes; returns every block they left above that ground (logs, leaves, vines...),
    /// the area's own trees and their parts that reach into the ring. A tree stands where the
    /// live world grows it as far as `levels` match the real surface (give
    /// [`Self::sample_surface_grid`]'s, or the same from [`Self::gpu_surface_program`] on the
    /// GPU); far cheaper than [`Self::generate_area`] at `Features` (no noise fill, aquifers,
    /// carvers or other features). Not vanilla: for far-terrain previews.
    ///
    ///
    /// `biomes`, when not empty, is each window column's biome at its surface as
    /// [`Self::gpu_surface_program`]'s search gives it (through the block zoom); the chunks'
    /// biomes are then taken from it instead of generated, which is most of the cost otherwise.
    /// Unknown names count as none.
    ///
    /// - Each side of `size` must be `1..=`[`Self::MAX_AREA_SIDE`], `levels` and `tops` one
    ///   entry a window column and `biomes` that or empty, or `Err(GenerationError::InvalidPos)`.
    /// - Returns `Err(GenerationError::Unavailable)` once the level closes or for generators
    ///   without a noise router.
    pub fn stand_in_trees(
        &self,
        origin: [i32; 2],
        size: [usize; 2],
        levels: &[f32],
        tops: &[Option<BlockState>],
        biomes: &[Option<&str>],
    ) -> Result<Vec<([i32; 3], BlockState)>, GenerationError> {
        self.backend.stand_in_trees(origin, size, levels, tops, biomes)
    }
}

impl fmt::Debug for DetachedChunkGenerator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DetachedChunkGenerator")
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync + 'static>() {}

    #[test]
    fn detached_chunk_generator_is_send_sync() {
        assert_send_sync::<DetachedChunkGenerator>();
        assert_send_sync::<ColumnGrid>();
        assert_send_sync::<ColumnGridQuality>();
        assert_send_sync::<ColumnSpan>();
        assert_send_sync::<SurfaceGrid>();
        assert_send_sync::<GenerationStage>();
        assert_send_sync::<GenerationError>();
    }
}
