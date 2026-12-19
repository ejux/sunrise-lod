//! Detached off-world chunk generation (`DetachedChunkGenerator`, #5236).
//!
//! Hands mods a `Send + Sync + 'static` handle backed by the level's `VanillaTerrain` generator
//! and a bounded `GeneratorWorker` pool (`Mutex<Vec<GeneratorWorker>>`). Executes purely in
//! memory on the caller's thread without mutating `World`, `Streaming`, tickets, or `SaveDir`. On
//! level close or `DetachedGenerators` drop, the open flag flips to `false` and every pooled
//! worker is immediately dropped.
use crate::game::ServerGame;
use mod_api::__private::{
    ColumnGridParts, DetachedGeneratorBackend, build_column_grid, build_surface_grid,
};
use mod_api::{
    BiomeKey, BlockState, ChunkSnapshot, ColumnGrid, ColumnGridQuality, ColumnSpan,
    DetachedChunkGenerator, GenerationError, GenerationStage, LevelRef, SurfaceGrid,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use sunrise_gameplay_common::game::native_chunk_snapshot::EngineChunkSnapshot;
use sunrise_gameplay_common::game::native_level_refs_common::NativeLevelRefsCommonGameExt1 as _;
use sunrise_gameplay_common::game::{Dim, api_values};
use sunrise_gameplay_common::world_biomes;
use sunrise_level::assets::Properties;
use sunrise_level::biome::Biomes;
use sunrise_level::chunk::LevelShape;
use sunrise_level::chunk_streamer::chunk_pos_is_valid;
use sunrise_level::fast_hash::FxHashMap;
use sunrise_level::light::LightTables;
use sunrise_sim::vanillagen::VanillaTerrain;
use sunrise_world::worldgen::generator::GeneratorWorker;

/// Matches vanilla 26.3 `net.minecraft.util.Util.maxAllowedExecutorThreads()` (`Util.java:235-237`):
/// `(Runtime.getRuntime().availableProcessors() - 1)` clamped to `1..=255`.
fn max_pooled_workers() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(1).clamp(1, 255))
        .unwrap_or(1)
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "generator panicked".to_owned()
    }
}

/// Open detached chunk generators handed out by `LevelRef::detached_generator`, keyed by level.
/// Dropping `ServerGame` closes every remaining entry and releases its pooled `GeneratorWorker`s.
#[derive(Default)]
pub(in crate::game) struct DetachedGenerators(
    std::cell::RefCell<FxHashMap<Dim, Arc<DetachedGeneratorState>>>, // LOOKUP
);

impl DetachedGenerators {
    fn get_or_insert(&self, dim: Dim) -> Arc<DetachedGeneratorState> {
        self.0
            .borrow_mut()
            .entry(dim)
            .or_insert_with(|| Arc::new(DetachedGeneratorState::new()))
            .clone()
    }

    fn close_dim(&self, dim: Dim) {
        if let Some(state) = self.0.borrow_mut().remove(&dim) {
            state.close();
        }
    }

    fn close_all(&self) {
        for (_, state) in self.0.borrow_mut().drain() {
            // ORDER-FREE: each state closes independently
            state.close();
        }
    }
}

impl Drop for DetachedGenerators {
    fn drop(&mut self) {
        self.close_all();
    }
}

/// Shared lifecycle + bounded idle-worker pool for one dimension's detached generator handles.
pub(in crate::game) struct DetachedGeneratorState {
    open: AtomicBool,
    workers: Mutex<Vec<GeneratorWorker>>,
}

impl DetachedGeneratorState {
    fn new() -> Self {
        Self {
            open: AtomicBool::new(true),
            workers: Mutex::new(Vec::new()),
        }
    }

    fn is_open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }

    /// Flip the open flag and immediately drain all idle workers so closed levels keep zero state.
    pub(in crate::game) fn close(&self) {
        self.open.store(false, Ordering::Release);
        let drained = {
            let mut guard = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        drop(drained);
    }

    fn checkout(&self, terrain: &VanillaTerrain) -> GeneratorWorker {
        let reused = {
            let mut guard = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            guard.pop()
        };
        reused.unwrap_or_else(|| terrain.new_worker())
    }

    fn checkin(&self, mut worker: GeneratorWorker) {
        if !self.is_open() {
            return;
        }
        worker.release();
        let cap = max_pooled_workers();
        let mut guard = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        if !self.is_open() {
            return;
        }
        if guard.len() < cap {
            guard.push(worker);
        }
    }
}

struct EngineDetachedGenerator {
    terrain: Weak<VanillaTerrain>,
    state: Arc<DetachedGeneratorState>,
    shape: LevelShape,
    states: Arc<api_values::block_state::Index>,
    biomes: Arc<Biomes>,
    properties: Properties,
    light_tables: Arc<LightTables>,
}

impl EngineDetachedGenerator {
    fn active_terrain(&self) -> Result<Arc<VanillaTerrain>, GenerationError> {
        if !self.state.is_open() {
            return Err(GenerationError::Unavailable);
        }
        match self.terrain.upgrade() {
            Some(terrain) => Ok(terrain),
            None => {
                self.state.close();
                Err(GenerationError::Unavailable)
            }
        }
    }
}

impl DetachedGeneratorBackend for EngineDetachedGenerator {
    fn generate_chunk(
        &self,
        pos: [i32; 2],
        stage: GenerationStage,
    ) -> Result<ChunkSnapshot, GenerationError> {
        let terrain = self.active_terrain()?;
        if !chunk_pos_is_valid((pos[0], pos[1])) {
            return Err(GenerationError::InvalidPos);
        }
        let mut worker = self.state.checkout(&terrain);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            terrain.detached_chunk(
                &mut worker,
                pos,
                stage,
                &self.light_tables,
                self.shape.sky_light,
            )
        }));
        match outcome {
            Ok(Ok((chunk, has_light))) => {
                self.state.checkin(worker);
                if !self.state.is_open() {
                    return Err(GenerationError::Unavailable);
                }
                Ok(EngineChunkSnapshot::from_chunk(
                    &chunk,
                    self.shape,
                    self.states.clone(),
                    self.biomes.clone(),
                    self.properties.clone(),
                    has_light,
                ))
            }
            Ok(Err(message)) => {
                self.state.checkin(worker);
                Err(GenerationError::Failed(message))
            }
            Err(payload) => {
                // Do not return a worker that unwound mid-generation to the pool.
                drop(worker);
                Err(GenerationError::Failed(panic_message(payload)))
            }
        }
    }

    fn generate_area(
        &self,
        origin: [i32; 2],
        size: [usize; 2],
        stage: GenerationStage,
    ) -> Result<Vec<ChunkSnapshot>, GenerationError> {
        let terrain = self.active_terrain()?;
        if size
            .iter()
            .any(|&side| side == 0 || side > DetachedChunkGenerator::MAX_AREA_SIDE)
        {
            return Err(GenerationError::InvalidPos);
        }
        // The area and the two rings `VanillaTerrain::detached_area` generates around it.
        let [sx, sz] = size.map(|side| side as i32);
        let corners = [
            origin[0].checked_sub(2),
            origin[1].checked_sub(2),
            origin[0].checked_add(sx + 1),
            origin[1].checked_add(sz + 1),
        ];
        let [Some(x0), Some(z0), Some(x1), Some(z1)] = corners else {
            return Err(GenerationError::InvalidPos);
        };
        if [(x0, z0), (x1, z0), (x0, z1), (x1, z1)]
            .into_iter()
            .any(|corner| !chunk_pos_is_valid(corner))
        {
            return Err(GenerationError::InvalidPos);
        }
        let mut worker = self.state.checkout(&terrain);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            terrain.detached_area(
                &mut worker,
                origin,
                size,
                stage,
                &self.light_tables,
                self.shape.sky_light,
            )
        }));
        match outcome {
            Ok(Ok((chunks, has_light))) => {
                self.state.checkin(worker);
                if !self.state.is_open() {
                    return Err(GenerationError::Unavailable);
                }
                Ok(chunks
                    .iter()
                    .map(|chunk| {
                        EngineChunkSnapshot::from_chunk(
                            chunk,
                            self.shape,
                            self.states.clone(),
                            self.biomes.clone(),
                            self.properties.clone(),
                            has_light,
                        )
                    })
                    .collect())
            }
            Ok(Err(message)) => {
                self.state.checkin(worker);
                Err(GenerationError::Failed(message))
            }
            Err(payload) => {
                drop(worker);
                Err(GenerationError::Failed(panic_message(payload)))
            }
        }
    }

    fn sample_column_grid(
        &self,
        origin: [i32; 2],
        step: i32,
        side: usize,
        quality: ColumnGridQuality,
    ) -> Result<ColumnGrid, GenerationError> {
        let terrain = self.active_terrain()?;
        let total = checked_grid_total(origin, step, side)?;
        let approximate = matches!(quality, ColumnGridQuality::Approximate);
        let mut worker = self.state.checkout(&terrain);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Some(columns) = terrain
                .detached_column_grid(&mut worker, origin, step, side, approximate)
                .map_err(|e| GenerationError::Failed(e.to_string()))?
            else {
                return Err(GenerationError::Unavailable);
            };
            let mut block_map = std::collections::HashMap::<_, u32>::new();
            let mut blocks = Vec::<BlockState>::new();
            let mut biome_map = std::collections::HashMap::<u16, u32>::new();
            let mut biomes = Vec::<BiomeKey>::new();
            let mut column_biomes = Vec::with_capacity(total);
            let mut column_surface_y = Vec::with_capacity(total);
            let mut column_water_y = Vec::with_capacity(total);
            let mut span_offsets = Vec::with_capacity(total + 1);
            let mut spans = Vec::with_capacity(total * 4);
            span_offsets.push(0u32);

            for (surface, col_spans) in columns {
                if let Some(surface) = surface {
                    let biome_idx = match biome_map.get(&surface.biome) {
                        Some(&idx) => idx,
                        None => {
                            let name = self.biomes.name(surface.biome);
                            let key = BiomeKey::parse(name).map_err(|e| {
                                GenerationError::Failed(format!(
                                    "detached column biome `{name}`: {e}"
                                ))
                            })?;
                            let idx = biomes.len() as u32;
                            biomes.push(key);
                            biome_map.insert(surface.biome, idx);
                            idx
                        }
                    };
                    column_biomes.push(Some(biome_idx));
                    column_surface_y.push(Some(surface.height));
                    column_water_y.push(surface.water.map(|(h, _)| h));
                } else {
                    column_biomes.push(None);
                    column_surface_y.push(None);
                    column_water_y.push(None);
                }

                // `lod_grid` emits spans top-to-bottom; reverse into bottom-to-top order.
                for &(y0, y1, state_id) in col_spans.iter().rev() {
                    let block_idx = match block_map.get(&state_id) {
                        Some(&idx) => idx,
                        None => {
                            let state = self.states.to_api(state_id).map_err(|error| {
                                GenerationError::Failed(format!(
                                    "detached column block conversion: {error:?}"
                                ))
                            })?;
                            let idx = blocks.len() as u32;
                            blocks.push(state);
                            block_map.insert(state_id, idx);
                            idx
                        }
                    };
                    spans.push(ColumnSpan {
                        y0,
                        y1,
                        block: block_idx,
                    });
                }
                let offset = u32::try_from(spans.len()).map_err(|_| {
                    GenerationError::Failed("column grid span count exceeds u32::MAX".to_owned())
                })?;
                span_offsets.push(offset);
            }

            build_column_grid(ColumnGridParts {
                origin,
                step,
                side,
                blocks,
                biomes,
                column_biomes,
                column_surface_y,
                column_water_y,
                span_offsets,
                spans,
            })
        }));
        match outcome {
            Ok(Ok(grid)) => {
                self.state.checkin(worker);
                if !self.state.is_open() {
                    return Err(GenerationError::Unavailable);
                }
                Ok(grid)
            }
            Ok(Err(error)) => {
                self.state.checkin(worker);
                Err(error)
            }
            Err(payload) => {
                drop(worker);
                Err(GenerationError::Failed(panic_message(payload)))
            }
        }
    }

    fn stand_in_trees(
        &self,
        origin: [i32; 2],
        size: [usize; 2],
        levels: &[f32],
        tops: &[Option<BlockState>],
        biomes: &[Option<&str>],
    ) -> Result<Vec<([i32; 3], BlockState)>, GenerationError> {
        let terrain = self.active_terrain()?;
        let side = size.map(|s| (s + 2) * 16);
        if size
            .iter()
            .any(|&s| s == 0 || s > DetachedChunkGenerator::MAX_AREA_SIDE)
            || levels.len() != side[0] * side[1]
            || tops.len() != levels.len()
            || !(biomes.is_empty() || biomes.len() == levels.len())
            || side[0] != side[1]
        {
            return Err(GenerationError::InvalidPos);
        }
        let corners = [
            origin[0].checked_sub(1),
            origin[1].checked_sub(1),
            origin[0].checked_add(size[0] as i32),
            origin[1].checked_add(size[1] as i32),
        ];
        let [Some(x0), Some(z0), Some(x1), Some(z1)] = corners else {
            return Err(GenerationError::InvalidPos);
        };
        if !chunk_pos_is_valid((x0, z0)) || !chunk_pos_is_valid((x1, z1)) {
            return Err(GenerationError::InvalidPos);
        }
        let mut ids = std::collections::HashMap::new();
        let ground: Vec<Option<(f32, Option<_>, Option<_>)>> = levels
            .iter()
            .zip(tops)
            .enumerate()
            .map(|(i, (&level, top))| {
                let biome =
                    biomes.get(i).copied().flatten().and_then(|name| {
                        *ids.entry(name).or_insert_with(|| terrain.biome_id(name))
                    });
                level.is_finite().then(|| {
                    (
                        level,
                        top.and_then(|t| self.states.to_engine(t).ok()),
                        biome,
                    )
                })
            })
            .collect();
        let mut worker = self.state.checkout(&terrain);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            terrain.detached_trees(&mut worker, origin, size, &ground)
        }));
        match outcome {
            Ok(Ok(Some(blocks))) => {
                self.state.checkin(worker);
                if !self.state.is_open() {
                    return Err(GenerationError::Unavailable);
                }
                let mut out = Vec::with_capacity(blocks.len());
                let mut seen = std::collections::HashMap::new();
                for (pos, id) in blocks {
                    let state = match seen.get(&id) {
                        Some(&s) => s,
                        None => {
                            let s = self.states.to_api(id).map_err(|error| {
                                GenerationError::Failed(format!(
                                    "stand-in tree block conversion: {error:?}"
                                ))
                            })?;
                            seen.insert(id, s);
                            s
                        }
                    };
                    out.push((pos, state));
                }
                Ok(out)
            }
            Ok(Ok(None)) => {
                self.state.checkin(worker);
                Err(GenerationError::Unavailable)
            }
            Ok(Err(e)) => {
                self.state.checkin(worker);
                Err(GenerationError::Failed(e.to_string()))
            }
            Err(payload) => {
                drop(worker);
                Err(GenerationError::Failed(panic_message(payload)))
            }
        }
    }

    fn gpu_surface_program(&self) -> Option<mod_api::SurfaceProgram> {
        let terrain = self.active_terrain().ok()?;
        let mut worker = self.state.checkout(&terrain);
        let program = terrain.detached_surface_program(&mut worker);
        self.state.checkin(worker);
        program
    }

    fn sample_surface_grid(
        &self,
        origin: [i32; 2],
        step: i32,
        side: usize,
        band_limit: bool,
    ) -> Result<SurfaceGrid, GenerationError> {
        let terrain = self.active_terrain()?;
        checked_grid_total(origin, step, side)?;
        let mut worker = self.state.checkout(&terrain);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Some(samples) = terrain
                .detached_surface_grid(&mut worker, origin, step, side, band_limit)
                .map_err(|e| GenerationError::Failed(e.to_string()))?
            else {
                return Err(GenerationError::Unavailable);
            };
            let mut biome_map = std::collections::HashMap::<u16, u32>::new();
            let mut biomes = Vec::<BiomeKey>::new();
            let mut out = Vec::with_capacity(samples.len());
            for sample in samples {
                let Some((height, biome)) = sample else {
                    out.push(None);
                    continue;
                };
                let index = match biome_map.get(&biome) {
                    Some(&index) => index,
                    None => {
                        let name = self.biomes.name(biome);
                        let key = BiomeKey::parse(name).map_err(|e| {
                            GenerationError::Failed(format!("detached surface biome `{name}`: {e}"))
                        })?;
                        let index = biomes.len() as u32;
                        biomes.push(key);
                        biome_map.insert(biome, index);
                        index
                    }
                };
                out.push(Some((height, index)));
            }
            build_surface_grid(origin, step, side, biomes, out)
        }));
        match outcome {
            Ok(result) => {
                self.state.checkin(worker);
                if !self.state.is_open() {
                    return Err(GenerationError::Unavailable);
                }
                result
            }
            Err(payload) => {
                drop(worker);
                Err(GenerationError::Failed(panic_message(payload)))
            }
        }
    }
}

/// `side * side`, after checking that a grid `step` blocks apart from `origin` stays inside the
/// world's valid chunk range (`ChunkPos.isValid` at its four corners).
fn checked_grid_total(origin: [i32; 2], step: i32, side: usize) -> Result<usize, GenerationError> {
    if step <= 0 || side == 0 {
        return Err(GenerationError::InvalidPos);
    }
    let total = side.checked_mul(side).ok_or(GenerationError::InvalidPos)?;
    let span = i32::try_from(side - 1)
        .ok()
        .and_then(|s| s.checked_mul(step))
        .ok_or(GenerationError::InvalidPos)?;
    let (Some(max_x), Some(max_z)) = (origin[0].checked_add(span), origin[1].checked_add(span))
    else {
        return Err(GenerationError::InvalidPos);
    };
    for [cx, cz] in [
        [origin[0] >> 4, origin[1] >> 4],
        [max_x >> 4, origin[1] >> 4],
        [origin[0] >> 4, max_z >> 4],
        [max_x >> 4, max_z >> 4],
    ] {
        if !chunk_pos_is_valid((cx, cz)) {
            return Err(GenerationError::InvalidPos);
        }
    }
    Ok(total)
}

impl ServerGame<'_> {
    /// Server-side backend for `LevelRef::detached_generator`.
    pub(in crate::game) fn level_detached_generator(
        &self,
        lp: &crate::game::server_side::ServerTurn,
        level: LevelRef,
    ) -> Option<DetachedChunkGenerator> {
        if !self.common.is_logical_server() {
            return None;
        }
        let world = self.native_level_world(lp, level)?;
        let dim = Dim::from_key(level.dimension());
        let terrain = if dim == lp.common.lv.dim() {
            lp.common.lv.end.locator()
        } else {
            self.server
                .levels
                .0
                .home_of(level.dimension_id())
                .and_then(|l| l.common.end.locator())
        }?;
        let states = api_values::block_state::current().ok()?;
        let biomes = world_biomes!(self).clone();
        let properties = self.common.pack.assets.properties.clone();
        let light_tables = self.common.pack.chunk_context.light.clone();
        let shape = world.shape;
        let state = self.server.detached_generators.get_or_insert(dim);
        Some(DetachedChunkGenerator::from_backend(Arc::new(
            EngineDetachedGenerator {
                terrain: Arc::downgrade(&terrain),
                state,
                shape,
                states,
                biomes,
                properties,
                light_tables,
            },
        )))
    }

    /// Close all `DetachedChunkGenerator` handles for `dim` and drop their pooled workers.
    pub(in crate::game) fn close_detached_generators_for_dim(&mut self, dim: Dim) {
        self.server.detached_generators.close_dim(dim);
    }

    /// Close all `DetachedChunkGenerator` handles across every dimension and drop pooled workers.
    pub(in crate::game) fn close_all_detached_generators(&mut self) {
        self.server.detached_generators.close_all();
    }
}

#[cfg(test)]
pub(in crate::game) mod tests {
    use crate::game::native_entity_refs::tests::with_game;
    use crate::game::{ServerGame, server_side::ServerAtRef};
    use mod_api::{ColumnGridQuality, GenerationError, GenerationStage};
    use std::sync::Arc;
    use sunrise_core::position::ChunkPos;
    use sunrise_gameplay_common::game::native_entity_refs_common::NativeEntityRefsCommonGameExt1 as _;
    use sunrise_gameplay_common::game::{Dim, api_values};
    use sunrise_gameplay_common::world_biomes;
    use sunrise_sim::vanillagen::{TerrainResources, VanillaTerrain};
    use sunrise_world::worldgen::generator::FlatSettings;

    pub(in crate::game) fn make_flat_terrain(game: &ServerGame<'_>) -> Arc<VanillaTerrain> {
        let directory = game.common.options.resources.join("worldgen");
        Arc::new(
            VanillaTerrain::for_flat(
                TerrainResources {
                    data: Some(&game.common.pack.data_changes),
                    dir: &directory,
                    registry: game.common.pack.assets.registry,
                    biomes: world_biomes!(game),
                    item_data: &game.common.res.core.item_data,
                },
                &Default::default(),
                12345,
                &FlatSettings {
                    layers: vec![
                        ("minecraft:bedrock".into(), 1),
                        ("minecraft:dirt".into(), 2),
                        ("minecraft:grass_block".into(), 1),
                    ],
                    biome: "minecraft:plains".into(),
                    structure_overrides: Some(Vec::new()),
                    features: false,
                    lakes: false,
                },
                false,
            )
            .expect("flat terrain"),
        )
    }

    #[test]
    #[ignore = "daily"]
    fn detached_generator_stages_lighting_surface_columns_and_close_cleanup() {
        with_game(|game| {
            game.with_turn(|game, lp| {
                let level = game.level(lp, "minecraft:overworld").unwrap();
                // No generator installed yet -> returns None.
                lp.common.lv.end.set_locator(None);
                assert!(
                    level
                        .detached_generator(&ServerAtRef {
                            g: &*game,
                            lp: &*lp
                        })
                        .is_none()
                );

                let terrain = make_flat_terrain(game);
                lp.common.lv.end.set_locator(Some(terrain.clone()));
                let generator = level
                    .detached_generator(&ServerAtRef {
                        g: &*game,
                        lp: &*lp,
                    })
                    .expect("detached generator available");

                let before = (lp.common.lv.world.chunks.len(), lp.lv.streaming.pending());
                let bedrock_key = mod_api::__private::block_key("minecraft:bedrock").unwrap();
                let dirt_key = mod_api::__private::block_key("minecraft:dirt").unwrap();
                let grass_key = mod_api::__private::block_key("minecraft:grass_block").unwrap();

                // Run stages off-thread across worker threads.
                let worker_gen = generator.clone();
                let handle = std::thread::spawn(move || {
                    // 1. Biomes stage: biomes populated, blocks empty (all air), unlit.
                    let biomes_snap = worker_gen
                        .generate_chunk([4, -3], GenerationStage::Biomes)
                        .expect("biomes stage");
                    assert!(!biomes_snap.has_light());
                    let plains = mod_api::BiomeKey::parse("minecraft:plains").unwrap();
                    assert_eq!(biomes_snap.biome(0, 0, 0), Some(&plains));
                    assert!(biomes_snap.section(0).unwrap().is_empty());

                    // 2. Noise/Surface/Carvers/Features stages: layers present, unlit (no fake light).
                    for stage in [
                        GenerationStage::Noise,
                        GenerationStage::Surface,
                        GenerationStage::Carvers,
                        GenerationStage::Features,
                    ] {
                        let snap = worker_gen.generate_chunk([4, -3], stage).expect("stage ok");
                        assert!(!snap.has_light(), "{stage:?} must not fabricate light");
                        assert_eq!(snap.block_state(0, -64, 0).unwrap().block(), bedrock_key);
                        assert_eq!(snap.block_state(0, -63, 0).unwrap().block(), dirt_key);
                        assert_eq!(snap.block_state(0, -61, 0).unwrap().block(), grass_key);
                        assert_eq!(snap.biome(0, 0, 0), Some(&plains));
                    }

                    // 3. Light stage: runs Sunrise's real light engine -> has_light() == true and
                    // open sky above grass_block has full skylight 15.
                    let lit_snap = worker_gen
                        .generate_chunk([4, -3], GenerationStage::Light)
                        .expect("light stage");
                    assert!(lit_snap.has_light());
                    assert_eq!(lit_snap.light(0, -60, 0), Some((15, 0)));
                    assert_eq!(lit_snap.light(0, -64, 0), Some((0, 0)));

                    // 4. sample_column_grid off-thread (multi-column + single-column side=1).
                    let grid = worker_gen
                        .sample_column_grid([0, 0], 16, 3, ColumnGridQuality::Exact)
                        .expect("column grid ok");
                    assert_eq!(grid.origin(), [0, 0]);
                    assert_eq!(grid.step(), 16);
                    assert_eq!(grid.side(), 3);
                    for dz in 0..3 {
                        for dx in 0..3 {
                            assert_eq!(grid.column_surface_y(dx, dz), Some(-60));
                            assert_eq!(grid.column_water_y(dx, dz), None);
                            assert_eq!(grid.column_biome(dx, dz), Some(&plains));
                            let spans = grid.column_spans(dx, dz);
                            assert!(!spans.is_empty());
                            assert!(spans.windows(2).all(|w| w[0].y1 <= w[1].y0));
                            let top = spans.last().unwrap();
                            assert_eq!(top.y1, -60);
                            assert_eq!(grid.blocks()[top.block as usize].block(), grass_key);
                        }
                    }
                    let single = worker_gen
                        .sample_column_grid([100000, -100000], 1, 1, ColumnGridQuality::Approximate)
                        .expect("single column ok");
                    assert_eq!(single.column_surface_y(0, 0), Some(-60));
                    assert_eq!(single.column_biome(0, 0), Some(&plains));

                    // 5. Out-of-bounds coordinates return InvalidPos without panicking.
                    assert_eq!(
                        worker_gen
                            .generate_chunk([i32::MAX, 0], GenerationStage::Carvers)
                            .err(),
                        Some(GenerationError::InvalidPos)
                    );
                    assert_eq!(
                        worker_gen.sample_column_grid(
                            [i32::MAX, 0],
                            1,
                            1,
                            ColumnGridQuality::Exact
                        ),
                        Err(GenerationError::InvalidPos)
                    );
                });
                handle.join().expect("detached worker succeeded");

                // Purely in-memory: live World and Streaming were untouched.
                assert_eq!(
                    before,
                    (lp.common.lv.world.chunks.len(), lp.lv.streaming.pending())
                );

                // Closing the level immediately invalidates handles and drops all pooled workers.
                let dim = lp.common.lv.dim();
                game.close_detached_generators_for_dim(dim);
                assert_eq!(
                    generator
                        .generate_chunk([4, -3], GenerationStage::Biomes)
                        .err(),
                    Some(GenerationError::Unavailable)
                );
                assert_eq!(
                    generator.sample_column_grid([0, 0], 1, 1, ColumnGridQuality::Exact),
                    Err(GenerationError::Unavailable)
                );
            });
        });
    }

    #[test]
    #[ignore = "daily"]
    fn detached_carvers_matches_live_worldgen_bit_for_bit() {
        with_game(|game| {
            game.with_turn(|game, lp| {
                let directory = game.common.options.resources.join("worldgen");
                let terrain = Arc::new(
                    VanillaTerrain::for_world(
                        TerrainResources {
                            data: Some(&game.common.pack.data_changes),
                            dir: &directory,
                            registry: game.common.pack.assets.registry,
                            biomes: world_biomes!(game),
                            item_data: &game.common.res.core.item_data,
                        },
                        424242,
                        "minecraft:normal",
                        "minecraft:overworld",
                        false,
                    )
                    .expect("overworld terrain"),
                );
                lp.common.lv.end.set_locator(Some(terrain.clone()));
                let level = game.level(lp, "minecraft:overworld").unwrap();
                let generator = level
                    .detached_generator(&ServerAtRef {
                        g: &*game,
                        lp: &*lp,
                    })
                    .unwrap();

                // Compare detached Carvers snapshot against live GeneratorWorker::generate_proto
                // on the exact same seed & chunk coordinate.
                let pos = [3, -5];
                let detached = generator
                    .generate_chunk(pos, GenerationStage::Carvers)
                    .expect("detached carvers");
                assert!(!detached.has_light());

                let mut live_worker = terrain.new_worker();
                let live_proto = live_worker
                    .generate_proto(ChunkPos::new(pos[0], pos[1]))
                    .expect("live proto");
                let states = api_values::block_state::current().unwrap();
                let (bx, bz) = (pos[0] * 16, pos[1] * 16);
                for y in detached.min_y()..(detached.min_y() + detached.height()) {
                    for z in 0..16 {
                        for x in 0..16 {
                            let expected =
                                states.to_api(live_proto.block(bx + x, y, bz + z)).unwrap();
                            let actual = detached.block_state(x as u8, y, z as u8).unwrap();
                            assert_eq!(actual, expected, "block mismatch at local ({x}, {y}, {z})");
                        }
                    }
                }
            });
        });
    }

    #[test]
    #[ignore = "daily"]
    fn detached_generator_covers_overworld_noise_surface_features_light_nether_and_parked_level() {
        with_game(|game| {
            game.with_turn(|game, lp| {
                let directory = game.common.options.resources.join("worldgen");
                let overworld_terrain = Arc::new(
                    VanillaTerrain::for_world(
                        TerrainResources {
                            data: Some(&game.common.pack.data_changes),
                            dir: &directory,
                            registry: game.common.pack.assets.registry,
                            biomes: world_biomes!(game),
                            item_data: &game.common.res.core.item_data,
                        },
                        424242,
                        "minecraft:normal",
                        "minecraft:overworld",
                        false,
                    )
                    .expect("overworld terrain"),
                );
                lp.common
                    .lv
                    .end
                    .set_locator(Some(overworld_terrain.clone()));
                let overworld = game.level(lp, "minecraft:overworld").unwrap();
                let generator = overworld
                    .detached_generator(&ServerAtRef {
                        g: &*game,
                        lp: &*lp,
                    })
                    .expect("overworld detached generator");

                let pos = [3, -5];
                let stone_key = mod_api::__private::block_key("minecraft:stone").unwrap();
                let deepslate_key = mod_api::__private::block_key("minecraft:deepslate").unwrap();
                let bedrock_key = mod_api::__private::block_key("minecraft:bedrock").unwrap();
                let air_key = mod_api::__private::block_key("minecraft:air").unwrap();

                // 1. Non-superflat Overworld Biomes: all air, biomes present, unlit.
                let biomes_snap = generator
                    .generate_chunk(pos, GenerationStage::Biomes)
                    .expect("overworld biomes");
                assert!(!biomes_snap.has_light());
                assert_eq!(biomes_snap.min_y(), -64);
                assert_eq!(biomes_snap.section_count(), 24);
                assert!(biomes_snap.biome(0, 64, 0).is_some());
                assert_eq!(biomes_snap.block_state(0, -64, 0).unwrap().block(), air_key);

                // 2. Non-superflat Overworld Noise: stone/water/air generated, NO bedrock/surface yet
                // (bedrock is placed by surface rules, not noise).
                let noise_snap = generator
                    .generate_chunk(pos, GenerationStage::Noise)
                    .expect("overworld noise");
                assert!(!noise_snap.has_light());
                let bottom_noise = noise_snap.block_state(0, -64, 0).unwrap().block();
                assert_eq!(
                    bottom_noise, stone_key,
                    "Noise stage stops before surface rules paint bedrock/deepslate"
                );

                // 3. Non-superflat Overworld Surface: applies surface rules (bedrock at y=-64,
                // deepslate below y=0), and restores `worker.surface_rule` so a second Surface call
                // on the same pooled worker produces bit-identical output.
                let surface_1 = generator
                    .generate_chunk(pos, GenerationStage::Surface)
                    .expect("overworld surface #1");
                let surface_2 = generator
                    .generate_chunk(pos, GenerationStage::Surface)
                    .expect("overworld surface #2 (reused worker)");
                assert!(!surface_1.has_light());
                assert_eq!(
                    surface_1.block_state(0, -64, 0).unwrap().block(),
                    bedrock_key,
                    "Surface stage paints bedrock at y=-64"
                );
                assert!(
                    (0..16).any(|x| (0..16).any(|z| {
                        surface_1.block_state(x, -32, z).unwrap().block() == deepslate_key
                    })),
                    "Surface stage paints deepslate underground"
                );
                for y in -64..320 {
                    for z in 0..16u8 {
                        for x in 0..16u8 {
                            assert_eq!(
                                surface_1.block_state(x, y, z),
                                surface_2.block_state(x, y, z),
                                "reused worker surface_rule restoration mismatch at ({x}, {y}, {z})"
                            );
                        }
                    }
                }

                // 4. Non-superflat Overworld Features and Light stages.
                let features_snap = generator
                    .generate_chunk(pos, GenerationStage::Features)
                    .expect("overworld features");
                assert!(!features_snap.has_light());
                assert_eq!(
                    features_snap.block_state(0, -64, 0).unwrap().block(),
                    bedrock_key
                );

                let light_snap = generator
                    .generate_chunk(pos, GenerationStage::Light)
                    .expect("overworld light");
                assert!(light_snap.has_light());
                assert_eq!(
                    light_snap.light(8, 318, 8).map(|(sky, _)| sky),
                    Some(15),
                    "open sky at top of Overworld has skylight 15"
                );
                assert_eq!(
                    light_snap.light(8, -60, 8).map(|(sky, _)| sky),
                    Some(0),
                    "deep underground has skylight 0"
                );

                // 5. Nether parked level (`sky_light == false`, `LevelShape::NETHER` 0..256):
                // open Nether, attach its VanillaTerrain, park it behind Overworld, and obtain its
                // `DetachedChunkGenerator` via `levels.home_of(..)` and its locator.
                let nether_terrain = Arc::new(
                    VanillaTerrain::for_world(
                        TerrainResources {
                            data: Some(&game.common.pack.data_changes),
                            dir: &directory,
                            registry: game.common.pack.assets.registry,
                            biomes: world_biomes!(game),
                            item_data: &game.common.res.core.item_data,
                        },
                        424242,
                        "minecraft:normal",
                        "minecraft:the_nether",
                        false,
                    )
                    .expect("nether terrain"),
                );
                let back = lp.common.lv.dim();
                game.set_root_dim(lp, Dim::Nether).unwrap();
                lp.common.lv.end.set_locator(Some(nether_terrain));
                game.set_root_dim(lp, back).unwrap();
                assert_eq!(lp.common.lv.dim(), Dim::Overworld);

                let nether = game.level(lp, "minecraft:the_nether").unwrap();
                let nether_gen = nether
                    .detached_generator(&ServerAtRef {
                        g: &*game,
                        lp: &*lp,
                    })
                    .expect("parked Nether detached generator available");
                let nether_light = nether_gen
                    .generate_chunk([1, 1], GenerationStage::Light)
                    .expect("nether light stage");
                assert!(nether_light.has_light());
                assert_eq!(nether_light.min_y(), 0);
                assert_eq!(nether_light.height(), 256);
                assert_eq!(nether_light.section_count(), 16);
                assert_eq!(
                    nether_light.block_state(0, 0, 0).unwrap().block(),
                    bedrock_key,
                    "Nether floor bedrock at y=0"
                );
                assert_eq!(
                    nether_light.block_state(0, 127, 0).unwrap().block(),
                    bedrock_key,
                    "Nether roof bedrock at y=127"
                );
                // Nether has no sky light (`sky_light == false`), so even above the roof skylight is 0.
                assert_eq!(nether_light.light(8, 200, 8).map(|(sky, _)| sky), Some(0));

                game.close_detached_generators_for_dim(Dim::Nether);
                game.close_detached_generators_for_dim(Dim::Overworld);
            });
        });
    }
}
