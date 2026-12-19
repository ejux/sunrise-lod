//! Binds `sunrise_world`'s vanilla overworld generator (noise terrain,
//! aquifers, surface rules, carvers and placed features) to chunk streaming.
use crate::{
    biome::Biomes,
    chunk::{BIOME_STRATEGY, Chunk, ColumnLayout, Section, block_strategy},
    save::SavedProto,
};
use std::{path::Path, sync::Arc};
use sunrise_core::{
    paletted::PalettedContainer,
    position::ChunkPos,
    ticks::{ProtoChunkTicks, SavedTick, TickTypeId},
};
use sunrise_level::chunk_streamer::{ChunkGenerator, Proto};
use {
    sunrise_core::nbt::Tag,
    sunrise_world::{
        chunk::SectionColumnParts,
        heightmap::{HeightmapState, HeightmapType},
        item_defaults::ItemData,
        registry::{BlockRegistry, BlockStateId},
        worldgen::{
            biome_source::regions::RegionLayout,
            generator::{
                BiomeSourceData, DecorationDependencies, GenBlockStates, GeneratorData,
                GeneratorWorker, OverworldGenerator, ProtoChunk, SurfaceSample,
            },
            overrides::WorldgenOverrides,
            structure::legacy::PieceRandom,
            terrain::PreLightChunkStage,
        },
    },
};
mod structure_mobs;
pub use structure_mobs::GeneratedMob;
use structure_mobs::StructureMobFinalizer;

/// Read-only view of resident `Arc<Chunk>` columns in the `FEATURES`
/// `STRUCTURE_STARTS` dependency ring (Chebyshev distance `2..=8`).
struct OuterColumns<'a>(&'a [Arc<Chunk>]);

impl OuterColumns<'_> {
    fn chunk(&self, cx: i32, cz: i32) -> Option<&Chunk> {
        self.0
            .iter()
            .find(|c| c.x == cx && c.z == cz)
            .map(Arc::as_ref)
    }
}

impl DecorationDependencies for OuterColumns<'_> {
    fn resident_block(&self, [x, y, z]: [i32; 3]) -> Option<BlockStateId> {
        let chunk = self.chunk(x >> 4, z >> 4)?;
        Some(chunk.block(x, y, z))
    }
    fn resident_height(
        &self,
        kind: HeightmapType,
        x: i32,
        z: i32,
        build: (i32, i32),
        properties: &GenBlockStates,
    ) -> Option<i32> {
        let (min_y, max_y) = build;
        let chunk = self.chunk(x >> 4, z >> 4)?;
        let low = min_y.max(chunk.min_y());
        let high = max_y.min(chunk.max_y());
        for y in (low..high).rev() {
            let props = properties.get(chunk.block(x, y, z));
            if !props.is_air_block() && kind.is_opaque(props) {
                return Some(y + 1);
            }
        }
        Some(min_y)
    }
}

/// The decorated chunks of a detached area's window, read as resident columns in the `FEATURES`
/// `STRUCTURE_STARTS` dependency ring ([`VanillaTerrain::detached_area`]): the streamer's light
/// views of decorated proto chunks. Undecorated chunks, the region being decorated (taken out
/// of the window) and chunks outside it read as absent.
struct AreaDependencies<'a> {
    grid: &'a [Option<ProtoChunk>],
    decorated: &'a [bool],
    base: [i32; 2],
    size: (i32, i32),
}

impl AreaDependencies<'_> {
    fn chunk(&self, cx: i32, cz: i32) -> Option<&ProtoChunk> {
        let (dx, dz) = (cx.wrapping_sub(self.base[0]), cz.wrapping_sub(self.base[1]));
        if !(0..self.size.0).contains(&dx) || !(0..self.size.1).contains(&dz) {
            return None;
        }
        let i = (dz * self.size.0 + dx) as usize;
        if !self.decorated[i] {
            return None;
        }
        self.grid[i].as_ref()
    }
}

impl DecorationDependencies for AreaDependencies<'_> {
    fn resident_block(&self, [x, y, z]: [i32; 3]) -> Option<BlockStateId> {
        let chunk = self.chunk(x >> 4, z >> 4)?;
        // A light view holds air outside the proto chunk's generated range.
        let (lo, hi) = (
            chunk.terrain.min_y(),
            chunk.terrain.min_y() + chunk.terrain.height(),
        );
        Some(if (lo..hi).contains(&y) {
            chunk.block(x, y, z)
        } else {
            BlockStateId(0)
        })
    }
}

impl VanillaTerrain {
    fn decorate_region(
        &self,
        worker: &mut GeneratorWorker,
        region: &mut [Proto; 9],
        dependencies: Option<&dyn DecorationDependencies>,
    ) {
        let taken: Vec<Box<VanillaProto>> = region
            .iter_mut()
            .map(|p| {
                std::mem::replace(p, Box::new(()))
                    .downcast::<VanillaProto>()
                    .expect("vanilla proto")
            })
            .collect();
        let all_ready = taken.iter().all(|p| matches!(**p, VanillaProto::Ready(_)));
        if all_ready {
            let (chunks, saved_biomes): (Vec<ProtoChunk>, Vec<Option<SavedBiomeCells>>) = taken
                .into_iter()
                .map(|p| match *p {
                    VanillaProto::Ready(c) => (c.terrain_chunk, c.saved_biomes),
                    VanillaProto::Failed(..) => unreachable!(),
                })
                .unzip();
            let mut array: [ProtoChunk; 9] = match chunks.try_into() {
                Ok(a) => a,
                Err(_) => unreachable!(),
            };
            if let Err(e) = worker.decorate_with_dependencies(&mut array, dependencies) {
                log::warn!("Sunrise: decorating chunk failed: {e}");
            }
            for ((slot, chunk), saved_biomes) in region.iter_mut().zip(array).zip(saved_biomes) {
                *slot = Box::new(VanillaProto::Ready(Box::new(ResidentProto {
                    terrain_chunk: chunk,
                    saved_biomes,
                })));
            }
        } else {
            for (slot, p) in region.iter_mut().zip(taken) {
                *slot = p;
            }
        }
    }
}

/// The references a saved chunk keeps for its structure start: `(structure, chunk x, chunk z)`.
pub type SavedReferences = std::sync::Arc<dyn Fn(&str, i32, i32) -> i32 + Send + Sync>;

/// Borrowed generation inputs from the owner's published resource tables.
#[derive(Clone, Copy)]
pub struct TerrainResources<'a> {
    pub data: Option<&'a sunrise_assets::resource_source::ResourceSource>,
    pub dir: &'a Path,
    pub registry: &'static BlockRegistry,
    pub biomes: &'a Biomes,
    pub item_data: &'a Arc<ItemData>,
}

pub struct VanillaTerrain {
    generator: OverworldGenerator,
    /// Generator biome index -> client biome table index.
    biome_map: Vec<u16>,
    /// Loot tables for generated containers.
    structure_mobs: Arc<StructureMobFinalizer>,
    /// A worker for structure queries from the game thread.
    query: std::sync::Mutex<Option<GeneratorWorker>>,
    /// Block state id -> block index, the game's block tick type: worldgen
    /// schedules block ticks by default state id.
    tick_blocks: Vec<u32>,
    /// Block index -> default state id: `tick_blocks` the other way.
    tick_states: Vec<u32>,
    /// Block state id -> the block entity type of its block, if it has one.
    block_entity_types: Vec<Option<&'static str>>,
    /// The start chunks an exploration map pointed at, by structure name: a
    /// skip check reads the set by name, without a String per candidate.
    referenced: std::sync::Mutex<
        crate::fast_hash::FxHashMap<String, crate::fast_hash::FxHashSet<(i32, i32)>>, // LOOKUP
    >,
    reference_file: std::sync::Mutex<Option<std::path::PathBuf>>,
    saved_references: std::sync::Mutex<Option<SavedReferences>>,
    /// Each saved chunk's reference count as the skip check last read it, by
    /// structure name: a saved chunk's record does not change while the world
    /// is open, so the first map that searches past it is the last to read it
    /// (vanilla's `StructureCheck` keeps its answers for the session too).
    saved_checked: std::sync::Mutex<
        crate::fast_hash::FxHashMap<String, crate::fast_hash::FxHashMap<(i32, i32), i32>>, // LOOKUP
    >,
    /// When the last proto chunk was generated, in milliseconds since
    /// `created`: the ring search waits for a pause in generation.
    last_proto: std::sync::atomic::AtomicU64,
    created: std::time::Instant,
    /// A superflat generator (`FlatLevelSource`).
    flat: bool,
    /// A mod's chunk generator with vanilla stages: it has no vanilla noise surface.
    mod_terrain: bool,
}
/// A proto chunk, or the position of one whose generation failed.
enum VanillaProto {
    Ready(Box<ResidentProto>),
    Failed(i32, i32),
}
/// Generator terrain plus the resident biome cells read from disk. The cells use
/// the world's shared biome table, so even names absent from generator data survive.
struct ResidentProto {
    terrain_chunk: ProtoChunk,
    saved_biomes: Option<SavedBiomeCells>,
}
struct SavedBiomeCells {
    min_y: i32,
    sections: Vec<PalettedContainer>,
}
impl SavedBiomeCells {
    fn capture(column: &Chunk) -> Self {
        Self {
            min_y: column.min_y(),
            sections: column.sections.iter().map(|s| s.biomes.clone()).collect(),
        }
    }
    fn apply(&self, column: &mut Chunk) {
        for (index, biomes) in self.sections.iter().enumerate() {
            let y = self.min_y + index as i32 * 16;
            if let Some(target) = column.layout().section_index(y) {
                Arc::make_mut(&mut column.sections[target]).biomes = biomes.clone();
            }
        }
    }
}
impl std::ops::Deref for ResidentProto {
    type Target = ProtoChunk;
    fn deref(&self) -> &ProtoChunk {
        &self.terrain_chunk
    }
}
impl std::ops::DerefMut for ResidentProto {
    fn deref_mut(&mut self) -> &mut ProtoChunk {
        &mut self.terrain_chunk
    }
}
impl ResidentProto {
    fn column(&self, terrain: &VanillaTerrain) -> Chunk {
        let mut column = terrain.column(self);
        if let Some(saved) = &self.saved_biomes {
            saved.apply(&mut column);
        }
        column
    }
    /// [`column`](Self::column) moving the blocks out: the proto reads as air afterwards.
    fn into_column(mut self, terrain: &VanillaTerrain) -> Chunk {
        let mut column = terrain.build_column(&mut self.terrain_chunk);
        if let Some(saved) = &self.saved_biomes {
            saved.apply(&mut column);
        }
        column
    }
}
/// Where a column's blocks come from: copied from a proto, or moved out of it.
enum ProtoBlocks<'a> {
    Shared(&'a ProtoChunk),
    Adopted(&'a mut ProtoChunk),
}
impl ProtoBlocks<'_> {
    fn chunk(&self) -> &ProtoChunk {
        match self {
            Self::Shared(chunk) => chunk,
            Self::Adopted(chunk) => chunk,
        }
    }
    fn adopts(&self) -> bool {
        matches!(self, Self::Adopted(_))
    }
    fn parts(&mut self, base: i32) -> Option<SectionColumnParts> {
        match self {
            Self::Shared(chunk) => chunk.terrain.clone_section_column_parts(base),
            Self::Adopted(chunk) => chunk.terrain.take_section_column_parts(base),
        }
    }
}
/// A proto section's blocks as a column section's, or `None` when they must be unpacked.
fn blocks_from_parts(parts: SectionColumnParts) -> Option<PalettedContainer> {
    match parts {
        SectionColumnParts::Uniform(state) => Some(PalettedContainer::new(block_strategy(), state)),
        SectionColumnParts::List {
            palette,
            bits,
            words,
        } => PalettedContainer::from_list_words(block_strategy(), palette, bits, words),
        SectionColumnParts::Fallback => None,
    }
}
/// WorldGenRegion.setBlock gives every block with a block entity a new
/// one: the blocks nothing placed data for (a sculk patch's sensors) get
/// vanilla's defaults.
fn add_default_block_entities(kinds: &[Option<&str>], out: &mut Chunk, raw: &mut Vec<Tag>) {
    let kind = |v: u32| kinds.get(v as usize).copied().flatten();
    let mut states = [0u32; 4096];
    for (si, section) in out.sections.iter().enumerate() {
        if !section.blocks.maybe_has(|v| kind(v).is_some()) {
            continue;
        }
        section.unpack(&mut states);
        for (i, &v) in states.iter().enumerate() {
            let Some(id) = kind(v) else {
                continue;
            };
            let i = i as i32;
            let pos = [
                out.x * 16 + (i & 15),
                out.min_y() + si as i32 * 16 + (i >> 8),
                out.z * 16 + ((i >> 4) & 15),
            ];
            let at = |t: &Tag| {
                ["x", "y", "z"]
                    .iter()
                    .zip(pos)
                    .all(|(k, p)| t.get(k) == Some(&Tag::Int(p)))
            };
            if raw.iter().any(at) || out.block_entities.iter().any(|(p, _)| *p == pos.into()) {
                continue;
            }
            let tag = Tag::compound([
                ("id", Tag::String(id.into())),
                ("x", Tag::Int(pos[0])),
                ("y", Tag::Int(pos[1])),
                ("z", Tag::Int(pos[2])),
            ]);
            let tag = crate::block_entity_nbt::canonical(&tag).unwrap_or(tag);
            match crate::save::decode_block_entity(&tag) {
                Some(modelled) => out.block_entities.push(modelled),
                None => raw.push(tag),
            }
        }
    }
}

impl VanillaTerrain {
    /// Generated native entities use their declared type; undeclared signs
    /// keep their template's vanilla type and start with editable text.
    pub fn add_mod_signs(&mut self, facts: &crate::blocks::BlockFacts) {
        for (state, kind) in self.block_entity_types.iter_mut().enumerate() {
            let state = sunrise_world::registry::BlockStateId(state as u32);
            let block = facts.get(state);
            if let Some(declared) = crate::block_entity_types::type_for(&block.name) {
                *kind = Some(declared);
            } else if let Some(kind_id) = crate::lan::chunks::block_entity_type(&block.name) {
                *kind = Some(kind_id);
            } else if let Some(form) = block.sign_form() {
                *kind = Some(form.block_entity_type());
            }
        }
    }
    fn client_surface(&self, surface: SurfaceSample) -> crate::columns::Surface {
        crate::columns::Surface {
            height: surface.height,
            state: surface.state,
            water: surface.water,
            biome: self
                .biome_map
                .get(surface.biome.0 as usize)
                .copied()
                .unwrap_or(0),
        }
    }
    pub fn new(resources: TerrainResources<'_>, seed: i64) -> crate::Result<Self> {
        Self::for_dimension(resources, seed, "minecraft:overworld")
    }
    pub fn for_dimension(
        resources: TerrainResources<'_>,
        seed: i64,
        dimension: &str,
    ) -> crate::Result<Self> {
        Self::for_world(resources, seed, "minecraft:normal", dimension, true)
    }
    /// A dimension of a world preset (`worldgen/world_preset`) whose
    /// `generate_structures` is `structures` (`ChunkGenerator.createStructures`
    /// and `findNearestMapStructure` do nothing without).
    pub fn for_world(
        resources: TerrainResources<'_>,
        seed: i64,
        preset: &str,
        dimension: &str,
        structures: bool,
    ) -> crate::Result<Self> {
        let none = WorldgenOverrides::default();
        Self::for_world_with(resources, &none, seed, preset, dimension, structures)
    }
    /// `for_world` with the world's data packs over the bundle at `dir`
    /// (`datapack::worldgen_overrides`).
    pub fn for_world_with(
        resources: TerrainResources<'_>,
        overrides: &WorldgenOverrides,
        seed: i64,
        preset: &str,
        dimension: &str,
        structures: bool,
    ) -> crate::Result<Self> {
        Self::for_world_with_settings(
            resources, overrides, seed, preset, dimension, structures, None, None,
        )
    }
    /// `for_world_with` with the saved dimension's generator and type, below
    /// any dimension supplied by the world's data packs, and its saved biome region layout.
    pub fn for_world_with_settings(
        resources: TerrainResources<'_>,
        overrides: &WorldgenOverrides,
        seed: i64,
        preset: &str,
        dimension: &str,
        structures: bool,
        saved_stem: Option<&serde_json::Value>,
        regions: Option<Arc<RegionLayout>>,
    ) -> crate::Result<Self> {
        let data: Arc<GeneratorData> = shared_resource_data(resources, overrides)?;
        let generator = OverworldGenerator::for_world_with_settings(
            data, seed, preset, dimension, structures, saved_stem, regions,
        )?;
        Self::assemble(resources, generator, dimension)
    }
    /// A superflat overworld with the structures its settings allow
    /// (`FlatLevelSource`: its layers, `structure_overrides` and the fixed biome).
    pub fn for_flat(
        resources: TerrainResources<'_>,
        overrides: &WorldgenOverrides,
        seed: i64,
        flat: &sunrise_world::worldgen::generator::FlatSettings,
        structures: bool,
    ) -> crate::Result<Self> {
        Self::for_flat_level(
            resources,
            overrides,
            seed,
            flat,
            structures,
            "minecraft:overworld",
            None,
        )
    }

    /// `FlatLevelSource` for a resolved level stem: the layers start at this
    /// dimension's build minimum, and its structure references belong to it.
    pub fn for_flat_level(
        resources: TerrainResources<'_>,
        overrides: &WorldgenOverrides,
        seed: i64,
        flat: &sunrise_world::worldgen::generator::FlatSettings,
        structures: bool,
        dimension: &str,
        shape: Option<crate::chunk::LevelShape>,
    ) -> crate::Result<Self> {
        let data: Arc<GeneratorData> = shared_resource_data(resources, overrides)?;
        let generator = OverworldGenerator::flat(
            data,
            seed,
            flat,
            structures,
            shape.map(|s| (s.min_y, s.height)),
        )?
        .with_level_key(dimension);
        let mut terrain = Self::assemble(resources, generator, dimension)?;
        terrain.flat = true;
        Ok(terrain)
    }
    /// A level of a mod's chunk generator that asks for vanilla stages: its terrain, then the
    /// stages, over the noise settings and biome source of `stem` (the level's, as a pack or
    /// the save gives it). `structures` is the world's `generate_structures`.
    pub fn for_mod(
        resources: TerrainResources<'_>,
        data: Arc<GeneratorData>,
        seed: i64,
        dimension: &str,
        stem: &serde_json::Value,
        generator: Arc<dyn sunrise_world::worldgen::mod_generators::ModChunkGenerator>,
        source: Arc<sunrise_world::worldgen::biome_source::ResolvedBiomeSource>,
        structures: bool,
    ) -> crate::Result<Self> {
        let generator = OverworldGenerator::for_mod(
            data, seed, dimension, stem, generator, source, structures,
        )?;
        let mut terrain = Self::assemble(resources, generator, dimension)?;
        terrain.mod_terrain = true;
        Ok(terrain)
    }
    /// `ChunkGenerator.getSeaLevel`: the active generator's loaded setting.
    pub fn sea_level(&self) -> i32 {
        self.generator.sea_level()
    }
    /// Whether the terrain is the noise's: not a superflat world's layers or a mod's chunk
    /// generator's terrain, whose `spawnOriginalMobs` places nothing and whose far ring is not
    /// the noise's.
    pub fn noise_ground(&self) -> bool {
        !self.flat && !self.mod_terrain
    }
    /// `NoiseGeneratorSettings.disableMobGeneration`: whether the generator
    /// adds the creature packs of a freshly generated chunk. The End's preset
    /// is the one shipped setting that turns it on.
    pub fn disable_mob_generation(&self) -> bool {
        self.generator.disable_mob_generation()
    }
    /// The terrain around a generator, with the tables the client's chunks need.
    fn assemble(
        resources: TerrainResources<'_>,
        generator: OverworldGenerator,
        dimension: &str,
    ) -> crate::Result<Self> {
        let TerrainResources {
            data: _,
            dir,
            registry,
            biomes,
            item_data,
        } = resources;
        let biome_map = generator
            .data()
            .biome_names()
            .iter()
            .map(|name| biomes.id(name))
            .collect();
        if let Some((asked, kept)) = generator.noise_clamped() {
            log::warn!(
                "Sunrise: {dimension}'s noise settings reach y {}..{}, past its build height; \
                 only y {}..{} generates",
                asked.min_y,
                asked.min_y + asked.height,
                kept.min_y,
                kept.min_y + kept.height
            );
        }
        let unsupported = generator.unsupported_features();
        if !unsupported.is_empty() {
            log::warn!(
                "Sunrise: {} placed features cannot run and will be skipped",
                unsupported.len()
            );
            // Name them, so a pack's author can find what to fix; capped, so a broken pack can't flood the log.
            const NAMED: usize = 20;
            for (name, reason) in unsupported.iter().take(NAMED) {
                log::warn!("Sunrise:   {name}: {reason}");
            }
            if unsupported.len() > NAMED {
                log::warn!("Sunrise:   and {} more", unsupported.len() - NAMED);
            }
            if !dir.join("blocks/block-properties.nbt").exists() {
                log::warn!(
                    "Sunrise: the worldgen bundle lacks the block behavior exports (worldgen/blocks/*.nbt); \
                     prepare again (the launcher, or sunrise-prepare --prepare) to add them"
                );
            }
        }
        let mut tick_blocks = Vec::with_capacity(registry.len());
        let mut tick_states = Vec::new();
        let mut block_entity_types = Vec::with_capacity(registry.len());
        let mut last: Option<&str> = None;
        let mut index = 0u32;
        for id in 0..registry.len() {
            let name = registry
                .state(sunrise_world::registry::BlockStateId(id as u32))
                .map_or("", |s| s.name.as_str());
            if last.is_some_and(|l| l != name) {
                index += 1;
            }
            if last != Some(name) {
                tick_states.push(registry.default_state(name).map_or(id as u32, |s| s.0));
            }
            last = Some(name);
            tick_blocks.push(index);
            block_entity_types.push(crate::lan::chunks::block_entity_type(name));
        }
        Ok(Self {
            generator,
            biome_map,
            structure_mobs: Arc::new(StructureMobFinalizer::new(
                dir.parent().unwrap_or(dir).to_owned(),
                dimension,
                Arc::clone(item_data),
            )),
            query: std::sync::Mutex::new(None),
            tick_blocks,
            tick_states,
            block_entity_types,
            referenced: Default::default(),
            saved_checked: Default::default(),
            reference_file: Default::default(),
            saved_references: Default::default(),
            last_proto: std::sync::atomic::AtomicU64::new(0),
            created: std::time::Instant::now(),
            flat: false,
            mod_terrain: false,
        })
    }
    /// The column the dimension's chunks hold (its build range's).
    fn layout(&self) -> ColumnLayout {
        let (min_y, height) = self.generator.level();
        ColumnLayout::of_level(min_y, height)
    }
    /// The difficulty (0 peaceful to 3 hard) and overworld clock structure
    /// mobs are finalized with.
    pub fn set_spawn_conditions(&self, difficulty: u8, day_time: i64) {
        self.structure_mobs.set_conditions(difficulty, day_time);
    }
    #[cfg(any(test, feature = "test-support"))]
    pub fn spawn_conditions(&self) -> (u8, i64) {
        self.structure_mobs.conditions()
    }
    /// Publish this world's builtin generation to future structure finalizations and
    /// monster-room spawner draws.
    pub fn set_mob_maps(&self, snapshot: &Arc<crate::neoforge_mob_maps::NeoForgeMobMaps>) {
        self.structure_mobs.set_mob_maps(snapshot);
        self.generator
            .monster_room_mobs()
            .publish(snapshot.monster_room_mobs());
    }
    /// Publish this world's biome keys to the mod features its chunks decorate with
    /// (`FeatureContext::biome`), from the next decoration on.
    pub fn set_biome_keys(&self, keys: &Arc<mod_api::__private::BiomeKeys>) {
        self.generator.mod_biome_keys().publish(Arc::clone(keys));
    }
    /// Reads what generated mobs are finalized with on a thread of its own
    /// (`StructureMobFinalizer::load_behind`).
    pub fn load_structure_mobs_behind(&self) {
        self.structure_mobs.load_behind();
    }
    /// The random a chunk's generation steps draw from (`WorldGenRegion`).
    pub fn region_random(&self, cx: i32, cz: i32) -> Box<dyn PieceRandom> {
        self.generator.region_random(ChunkPos::new(cx, cz))
    }
    /// Finalize a chunk-generation candidate for admission.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_generated(
        &self,
        bodies: (
            crate::store::base::EntityBase,
            crate::store::cold::ColdBase,
            crate::mobs::Mob,
            crate::mobs::MobSyncedWork,
        ),
        biome: &str,
        random: &mut dyn PieceRandom,
        group: &mut Option<crate::mobs::finalize::Group>,
        prepare: impl FnOnce(
            &mut crate::store::base::EntityBase,
            &mut crate::store::cold::ColdBase,
            &mut crate::mobs::Mob,
            &mut crate::mobs::MobSyncedWork,
            crate::mobs::spawning::LocalDifficulty,
            &mut Option<crate::mobs::finalize::Group>,
        ) -> (
            crate::mobs::finalize::SpawnEvent,
            crate::mobs::spawning::LocalDifficulty,
        ),
    ) -> Option<Vec<GeneratedMob>> {
        self.structure_mobs
            .spawn_generated(bodies, biome, random, group, prepare)
    }
    /// Only the generated range of a proto chunk (the Nether is 0..256)
    /// is copied into a column.
    fn generated_range(chunk: &ProtoChunk, out: &Chunk) -> (i32, i32) {
        (
            chunk.terrain.min_y().max(out.min_y()),
            (chunk.terrain.min_y() + chunk.terrain.height()).min(out.max_y()),
        )
    }
    /// A proto chunk's blocks alone as a column: what a light job reads of
    /// its neighbours.
    fn block_column(&self, chunk: &ProtoChunk) -> Chunk {
        self.column_blocks(ProtoBlocks::Shared(chunk))
    }
    /// [`block_column`](Self::block_column) moving the proto's packed sections into the column: the proto's blocks read as air afterwards.
    fn build_block_column(&self, chunk: &mut ProtoChunk) -> Chunk {
        self.column_blocks(ProtoBlocks::Adopted(chunk))
    }
    fn column_blocks(&self, mut source: ProtoBlocks<'_>) -> Chunk {
        let pos = source.chunk().position();
        let mut out = Chunk::with_layout(pos.x, pos.z, self.layout());
        let (lo, hi) = Self::generated_range(source.chunk(), &out);
        let mut buffer: Option<Box<[u32; 4096]>> = None;
        for si in 0..out.sections.len() as i32 {
            let base = out.min_y() + si * 16;
            if base + 16 <= lo || base >= hi {
                continue;
            }
            if base >= lo && base + 16 <= hi {
                match source.parts(base) {
                    Some(SectionColumnParts::Uniform(0)) => continue,
                    Some(parts) => {
                        let list = matches!(parts, SectionColumnParts::List { .. });
                        if let Some(blocks) = blocks_from_parts(parts) {
                            Arc::make_mut(&mut out.sections[si as usize]).blocks = blocks;
                            continue;
                        }
                        assert!(
                            !(list && source.adopts()),
                            "a proto section's list palette is not a valid column palette"
                        );
                    }
                    None => {}
                }
            }
            let values = buffer.get_or_insert_with(|| Box::new([0u32; 4096]));
            if Self::section_values(source.chunk(), base, (lo, hi), values) {
                Arc::make_mut(&mut out.sections[si as usize]).blocks = Section::from_blocks(values);
            }
        }
        out
    }
    /// Reads a generated section's states into `values` (a whole one in one pass, a partly generated one block by block); whether any is not air.
    fn section_values(
        chunk: &ProtoChunk,
        base: i32,
        (lo, hi): (i32, i32),
        values: &mut [u32; 4096],
    ) -> bool {
        if base >= lo && base + 16 <= hi && chunk.terrain.section_states(base, values) {
            return values.iter().any(|&id| id != 0);
        }
        let pos = chunk.position();
        let (bx, bz) = (pos.x * 16, pos.z * 16);
        let mut any = false;
        values.fill(0);
        for y in base.max(lo)..(base + 16).min(hi) {
            for z in 0..16 {
                for x in 0..16 {
                    let id = chunk.block(bx + x, y, bz + z).0;
                    values[((y & 15) << 8 | z << 4 | x) as usize] = id;
                    any |= id != 0;
                }
            }
        }
        any
    }
    /// A proto chunk's blocks, biomes, scheduled ticks and post-processing
    /// marks as a column.
    fn column(&self, chunk: &ProtoChunk) -> Chunk {
        let out = self.block_column(chunk);
        self.column_extras(chunk, out)
    }
    /// [`column`](Self::column) moving the blocks out of `chunk`, which reads as air afterwards.
    fn build_column(&self, chunk: &mut ProtoChunk) -> Chunk {
        let out = self.build_block_column(chunk);
        self.column_extras(chunk, out)
    }
    fn column_extras(&self, chunk: &ProtoChunk, mut out: Chunk) -> Chunk {
        let pos = chunk.position();
        let (bx, bz) = (pos.x * 16, pos.z * 16);
        let (lo, hi) = Self::generated_range(chunk, &out);
        out.structure_refs = chunk
            .structures()
            .into_iter()
            .map(|(id, start, _, _)| (Arc::from(id), (start.x, start.z)))
            .collect();
        out.structure_starts = chunk.own_starts();
        // Ticks the features scheduled (leaves reshaped at a tree's edge,
        // fluids of lakes and springs) run once the chunk is live, as
        // LevelChunk takes over ProtoChunk's ticks.
        let block_ticks: Vec<_> = chunk
            .terrain
            .block_ticks()
            .pack(0)
            .iter()
            .filter_map(|t| {
                let kind = *self.tick_blocks.get(t.kind.0 as usize)?;
                Some(sunrise_core::ticks::SavedTick {
                    kind: sunrise_core::ticks::TickTypeId(kind),
                    ..*t
                })
            })
            .collect();
        let fluid_ticks = chunk.terrain.fluid_ticks().pack(0).to_vec();
        if !block_ticks.is_empty() || !fluid_ticks.is_empty() || !chunk.saved_root.is_empty() {
            let attachments = sunrise_mod_runtime::attachments::attachment_compound(
                chunk
                    .saved_root
                    .get(&sunrise_mod_runtime::attachments::ATTACHMENTS_KEY.into()),
            )
            .ok()
            .flatten()
            .map(|data| sunrise_mod_runtime::attachments::Attachments::from_nbt(data.clone()))
            .unwrap_or_default();
            out.saved = Some(Arc::new(crate::save::ChunkExtras {
                block_ticks,
                fluid_ticks,
                root: chunk.saved_root.clone(),
                attachments,
                ..Default::default()
            }));
        }
        let base_section = chunk.terrain.min_y() >> 4;
        for (i, marks) in chunk.terrain.postprocessing().iter().enumerate() {
            let sy = (base_section + i as i32) * 16;
            for &packed in marks {
                let p = i32::from(packed);
                let y = sy + ((p >> 4) & 15);
                if (lo..hi).contains(&y) {
                    out.postprocess
                        .push([bx + (p & 15), y, bz + ((p >> 8) & 15)]);
                }
            }
        }
        for si in 0..out.sections.len() as i32 {
            let mut cells = [0u32; 64];
            for (j, cell) in cells.iter_mut().enumerate() {
                let (qx, qz, qy) = (j as i32 & 3, (j as i32 >> 2) & 3, si * 4 + (j as i32 >> 4));
                let y = (out.min_y() + qy * 4).clamp(lo, hi - 1);
                let id = chunk.biome_id_at(bx + qx * 4, y, bz + qz * 4);
                *cell = u32::from(self.biome_map.get(id.0 as usize).copied().unwrap_or(0));
            }
            Arc::make_mut(&mut out.sections[si as usize]).biomes =
                PalettedContainer::from_values(BIOME_STRATEGY, &cells);
        }
        out
    }
    /// The structure starts owned by a chunk (cached by the generator).
    pub fn starts_at(
        &self,
        x: i32,
        z: i32,
    ) -> Vec<Arc<sunrise_world::worldgen::structure::start::StructureStart>> {
        let mut worker = self.query.lock().unwrap_or_else(|e| e.into_inner());
        let worker = worker.get_or_insert_with(|| self.generator.worker());
        worker.structure_starts(ChunkPos::new(x, z))
    }
    /// `/place structure`: `Structure.generate` for `structure` in chunk
    /// `(x, z)`, whatever the chunk's structure sets place there.
    pub fn structure_start(
        &self,
        structure: &str,
        x: i32,
        z: i32,
    ) -> Option<Arc<sunrise_world::worldgen::structure::start::StructureStart>> {
        let mut worker = self.query.lock().unwrap_or_else(|e| e.into_inner());
        let worker = worker.get_or_insert_with(|| self.generator.worker());
        worker.structure_start(structure, ChunkPos::new(x, z))
    }
    /// `/locate structure`: the nearest start of one of `names` within
    /// `radius` placement sectors of block `from`.
    pub fn locate(
        &self,
        names: &[String],
        from: [i32; 3],
        radius: i32,
    ) -> Option<(String, [i32; 3])> {
        self.generator.worker().locate(names, from, radius)
    }
    /// The chunks an older version saved, which new chunks blend with
    /// (`Blender.of`).
    pub fn set_old_world(&self, world: Arc<dyn sunrise_world::worldgen::blending::OldWorld>) {
        self.generator.set_old_world(world);
    }
    /// The generator's resources, for what reads saved chunks the way it does.
    pub fn generator_data(&self) -> &Arc<GeneratorData> {
        self.generator.data()
    }
    /// `NoiseBasedChunkGenerator.addDebugScreenInfo`: F3's `Density` line at
    /// the feet. It reads the samplers only, not the shared query worker, so
    /// a long `/locate biome` or `/place jigsaw` never holds it up.
    pub fn density_debug_line(&self, feet: [i32; 3]) -> Option<String> {
        self.generator.debug_density_line(feet)
    }
    /// `ChunkGenerator.findNearestMapStructure` for an exploration map: with
    /// `skip_known` (`skip_existing_chunks`) the nearest start no map pointed
    /// at yet, which then counts as pointed at (`StructureStart.addReference`,
    /// at most one: `getMaxReferences`).
    pub fn locate_for_map(
        &self,
        names: &[String],
        from: [i32; 3],
        radius: i32,
        skip_known: bool,
    ) -> Option<(String, [i32; 3])> {
        if !skip_known {
            return self.locate(names, from, radius);
        }
        let saved = self
            .saved_references
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        // The skip check locks per candidate: `locate_skipping` runs it here
        // on the calling thread, and a `dyn Fn` cannot carry a guard.
        let found =
            self.generator
                .worker()
                .locate_skipping(names, from, radius, &|name, chunk| {
                    // This session's references first: they grow as maps resolve.
                    if self
                        .referenced
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(name)
                        .is_some_and(|chunks| chunks.contains(&(chunk.x, chunk.z)))
                    {
                        return true;
                    }
                    let mut checked = self.saved_checked.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(count) = checked
                        .get(name)
                        .and_then(|chunks| chunks.get(&(chunk.x, chunk.z)))
                    {
                        return *count > 0;
                    }
                    let count = saved.as_ref().map_or(0, |f| f(name, chunk.x, chunk.z));
                    checked
                        .entry(name.to_owned())
                        .or_default()
                        .insert((chunk.x, chunk.z), count);
                    count > 0
                })?;
        self.referenced
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(found.0.clone())
            .or_default()
            .insert((found.1[0] >> 4, found.1[2] >> 4));
        self.save_references();
        Some(found)
    }
    /// Where the starts maps pointed at are kept, and the ones kept there:
    /// vanilla keeps the count in each start's chunk (`references`), which a
    /// start nobody visited has no file for.
    pub fn set_reference_file(&self, path: std::path::PathBuf) {
        let mut referenced = self.referenced.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(list) = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<Vec<(String, i32, i32)>>(&b).ok())
        {
            for (name, x, z) in list {
                referenced.entry(name).or_default().insert((x, z));
            }
        }
        *self
            .reference_file
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(path);
    }
    /// StructureCheck's `onStructureLoad` and `tryLoadFromStorage`: the
    /// references a chunk saved for its starts (a world saved by vanilla, or
    /// by an older run) count as known, besides the ones kept here.
    pub fn set_saved_references(&self, saved: SavedReferences) {
        *self
            .saved_references
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(saved);
    }
    fn save_references(&self) {
        let referenced = self.referenced.lock().unwrap_or_else(|e| e.into_inner());
        let guard = self
            .reference_file
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(path) = guard.as_ref() else { return };
        let mut list: Vec<(String, i32, i32)> = Vec::new();
        for (name, chunks) in referenced.iter() {
            // ORDER-FREE: list is sorted below
            list.extend(chunks.iter().map(|&(x, z)| (name.clone(), x, z)));
        }
        list.sort();
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        // Written beside the file and renamed over it: a crash half way must
        // not leave truncated JSON, which loads as no references at all.
        let tmp = path.with_extension("json.tmp");
        let saved = serde_json::to_vec(&list)
            .map_err(std::io::Error::from)
            .and_then(|b| std::fs::write(&tmp, b))
            .and_then(|()| std::fs::rename(&tmp, path));
        if let Err(e) = saved {
            log::warn!("Sunrise: could not save {}: {e}", path.display());
        }
    }
    /// `/locate biome`: `BiomeSource.findClosestBiome3d`.
    pub fn find_closest_biome(
        &self,
        search: &sunrise_world::worldgen::generator::BiomeSearch<'_>,
    ) -> Option<(String, [i32; 3])> {
        let mut worker = self.query.lock().unwrap_or_else(|e| e.into_inner());
        let worker = worker.get_or_insert_with(|| self.generator.worker());
        worker.find_closest_biome(search)
    }
    /// `BiomeSource.getNoiseBiome` at quart positions, for places that may not
    /// be generated yet (`MapItem.renderBiomePreviewMap`).
    pub fn noise_biomes(&self, quarts: &[[i32; 3]]) -> Vec<Option<String>> {
        let mut worker = self.query.lock().unwrap_or_else(|e| e.into_inner());
        let worker = worker.get_or_insert_with(|| self.generator.worker());
        worker.noise_biomes(quarts)
    }
    /// Create a fresh per-thread generator worker with structure-mob bindings.
    pub fn new_worker(&self) -> GeneratorWorker {
        <Self as ChunkGenerator>::worker(self)
    }
    /// Direct grid sampling of vertical terrain columns, without allocating chunks or carving.
    /// Returns `Ok(None)` for custom mod-terrain dimensions that do not use the noise pipeline.
    pub fn detached_column_grid(
        &self,
        worker: &mut GeneratorWorker,
        origin: [i32; 2],
        step: i32,
        side: usize,
        approximate: bool,
    ) -> std::result::Result<
        Option<
            Vec<(
                Option<crate::columns::Surface>,
                Vec<(i32, i32, BlockStateId)>,
            )>,
        >,
        sunrise_world::worldgen::generator::GeneratorError,
    > {
        if self.mod_terrain {
            return Ok(None);
        }
        let columns = worker.lod_grid(origin[0], origin[1], step, side, approximate)?;
        Ok(Some(
            columns
                .into_iter()
                .map(|(surface, spans)| (surface.map(|s| self.client_surface(s)), spans))
                .collect(),
        ))
    }
    /// The far-terrain sampler flattened for the GPU, `None` for mod terrain or when it cannot be.
    pub fn detached_surface_program(
        &self,
        worker: &mut GeneratorWorker,
    ) -> Option<sunrise_core::density::export::SurfaceProgram> {
        if self.mod_terrain {
            return None;
        }
        worker.gpu_surface_program()
    }
    /// Far-terrain surface estimates ([`GeneratorWorker::surface_level_grid`]) with client biome
    /// ids. Returns `Ok(None)` for custom mod-terrain dimensions that do not use the noise pipeline.
    #[allow(clippy::type_complexity)]
    pub fn detached_surface_grid(
        &self,
        worker: &mut GeneratorWorker,
        origin: [i32; 2],
        step: i32,
        side: usize,
        band_limit: bool,
    ) -> std::result::Result<
        Option<Vec<Option<(f32, u16)>>>,
        sunrise_world::worldgen::generator::GeneratorError,
    > {
        if self.mod_terrain {
            return Ok(None);
        }
        let samples = worker.surface_level_grid(origin, step, side, band_limit)?;
        Ok(Some(
            samples
                .into_iter()
                .map(|s| {
                    s.map(|(height, biome)| {
                        let id = self.biome_map.get(biome.0 as usize).copied().unwrap_or(0);
                        (height, id)
                    })
                })
                .collect(),
        ))
    }
    /// The generator's id of the biome `name` (`minecraft:plains`).
    pub fn biome_id(&self, name: &str) -> Option<sunrise_world::worldgen::biome::BiomeId> {
        self.generator.data().biome_id(name)
    }
    /// Vanilla's trees over the `size` chunks from `origin` on stand-in ground
    /// ([`GeneratorWorker::tree_blocks_area`]). Returns `Ok(None)` for custom mod-terrain
    /// dimensions that do not use the noise pipeline.
    #[allow(clippy::type_complexity)]
    pub fn detached_trees(
        &self,
        worker: &mut GeneratorWorker,
        origin: [i32; 2],
        size: [usize; 2],
        ground: &[Option<(
            f32,
            Option<BlockStateId>,
            Option<sunrise_world::worldgen::biome::BiomeId>,
        )>],
    ) -> std::result::Result<
        Option<Vec<([i32; 3], BlockStateId)>>,
        sunrise_world::worldgen::generator::GeneratorError,
    > {
        if self.mod_terrain {
            return Ok(None);
        }
        worker
            .tree_blocks_area(origin, size, Some(ground))
            .map(Some)
    }
    /// Batched [`Self::detached_surface`] sharing batch-local noise, aquifer, biome, and material setup across `columns`.
    pub fn detached_surfaces(
        &self,
        worker: &mut GeneratorWorker,
        columns: &[(i32, i32)],
    ) -> Vec<Option<crate::columns::Surface>> {
        if self.mod_terrain {
            return vec![None; columns.len()];
        }
        worker
            .surface_samples(columns)
            .into_iter()
            .map(|sample| sample.map(|surface| self.client_surface(surface)))
            .collect()
    }
    /// Generate one detached chunk purely in memory up to `stage` using a caller-owned worker,
    /// without touching `World`, `Streaming`, or `SaveDir`. Returns `(chunk, has_light)`.
    pub fn detached_chunk(
        &self,
        worker: &mut GeneratorWorker,
        pos: [i32; 2],
        stage: mod_api::GenerationStage,
        light_tables: &crate::light::LightTables,
        sky_light: bool,
    ) -> std::result::Result<(Chunk, bool), String> {
        use mod_api::GenerationStage;
        use sunrise_world::worldgen::generator::ProtoStage;

        let proto_stage = match stage {
            GenerationStage::Biomes => Some(ProtoStage::Biomes),
            GenerationStage::Noise => Some(ProtoStage::Noise),
            GenerationStage::Surface => Some(ProtoStage::Surface),
            GenerationStage::Carvers => Some(ProtoStage::Carvers),
            GenerationStage::Features | GenerationStage::Light => None,
            _ => return Err("unsupported generation stage".to_owned()),
        };
        if let Some(proto_stage) = proto_stage {
            let proto = worker
                .generate_proto_stage(ChunkPos::new(pos[0], pos[1]), proto_stage)
                .map_err(|e| e.to_string())?;
            return Ok((self.column(&proto), false));
        }

        // Features / Light: generate a 3x3 detached scratch neighbourhood and decorate center.
        let mut protos = Vec::with_capacity(9);
        for dz in -1..=1 {
            for dx in -1..=1 {
                let p = ChunkPos::new(pos[0].wrapping_add(dx), pos[1].wrapping_add(dz));
                protos.push(
                    worker
                        .generate_proto_stage(p, ProtoStage::Carvers)
                        .map_err(|e| e.to_string())?,
                );
            }
        }
        let mut region: [ProtoChunk; 9] = protos.try_into().map_err(|_| "3x3 region size")?;
        worker.decorate(&mut region).map_err(|e| e.to_string())?;

        if stage == GenerationStage::Features {
            return Ok((self.column(&region[4]), false));
        }

        // Light: run Sunrise's real light engine over the detached 3x3 neighbourhood.
        let mut center = self.column(&region[4]);
        let neighbors: [Option<Chunk>; 9] = std::array::from_fn(|i| {
            if i == 4 {
                None
            } else {
                Some(self.block_column(&region[i]))
            }
        });
        let grid: [[Option<&Chunk>; 3]; 3] = [
            [
                neighbors[0].as_ref(),
                neighbors[1].as_ref(),
                neighbors[2].as_ref(),
            ],
            [neighbors[3].as_ref(), Some(&center), neighbors[5].as_ref()],
            [
                neighbors[6].as_ref(),
                neighbors[7].as_ref(),
                neighbors[8].as_ref(),
            ],
        ];
        let lights = crate::light::light_chunk(&grid, light_tables, sky_light);
        crate::light::apply_lighting(&mut center, lights);
        center.lit = true;
        Ok((center, true))
    }
    /// Generate the `size[0] x size[1]` chunks from chunk `origin` purely in memory up to
    /// `stage`, with a caller-owned worker, and return every one of them: row-major, z outer and
    /// x inner, so chunk `(origin[0] + dx, origin[1] + dz)` is at `dz * size[0] + dx`. Returns
    /// `(chunks, has_light)`.
    ///
    /// Up to `Carvers` each chunk is generated once on its own. For `Features` and `Light` the
    /// area shares its neighbourhood, as the chunk streamer does: proto chunks for the area and
    /// two rings around it are generated once each, then every chunk of the area and the first
    /// ring is decorated with its own 3x3 region (x outer, z inner, `ChunkGenerationTask`'s
    /// order), so each kept chunk carries its own features and its eight neighbours' (a tree
    /// across a border, inside the area or at its edge, is whole). Decoration reads the other
    /// decorated chunks of the window as the resident `STRUCTURE_STARTS` dependency ring, as
    /// [`ChunkGenerator::decorate_with_outer`] does with the streamer's light views.
    /// `(size[0] + 4) * (size[1] + 4)` proto chunks and `(size[0] + 2) * (size[1] + 2)`
    /// decorations for `size[0] * size[1]` kept chunks, where [`Self::detached_chunk`] spends 9
    /// proto chunks and one decoration on each (and keeps only the centre's own features).
    ///
    /// `Light` lights each kept chunk against its eight decorated neighbours, as
    /// [`Self::detached_chunk`] does.
    pub fn detached_area(
        &self,
        worker: &mut GeneratorWorker,
        origin: [i32; 2],
        size: [usize; 2],
        stage: mod_api::GenerationStage,
        light_tables: &crate::light::LightTables,
        sky_light: bool,
    ) -> std::result::Result<(Vec<Chunk>, bool), String> {
        use mod_api::GenerationStage;
        use sunrise_world::worldgen::generator::ProtoStage;

        let [sx, sz] = size.map(|s| i32::try_from(s).unwrap_or(i32::MAX));
        if sx <= 0 || sz <= 0 || sx > 1 << 10 || sz > 1 << 10 {
            return Err("detached area size out of range".to_owned());
        }
        let proto_stage = match stage {
            GenerationStage::Biomes => Some(ProtoStage::Biomes),
            GenerationStage::Noise => Some(ProtoStage::Noise),
            GenerationStage::Surface => Some(ProtoStage::Surface),
            GenerationStage::Carvers => Some(ProtoStage::Carvers),
            GenerationStage::Features | GenerationStage::Light => None,
            _ => return Err("unsupported generation stage".to_owned()),
        };
        if let Some(proto_stage) = proto_stage {
            let mut out = Vec::with_capacity(size[0] * size[1]);
            for dz in 0..sz {
                for dx in 0..sx {
                    let p = ChunkPos::new(origin[0].wrapping_add(dx), origin[1].wrapping_add(dz));
                    let proto = worker
                        .generate_proto_stage(p, proto_stage)
                        .map_err(|e| e.to_string())?;
                    out.push(self.column(&proto));
                }
            }
            return Ok((out, false));
        }

        // The window: the area and two rings. Decorating the first ring needs its own 3x3.
        const PAD: i32 = 2;
        let (w, h) = (sx + 2 * PAD, sz + 2 * PAD);
        let base = [origin[0].wrapping_sub(PAD), origin[1].wrapping_sub(PAD)];
        let at = |dx: i32, dz: i32| (dz * w + dx) as usize;
        let mut grid: Vec<Option<ProtoChunk>> = Vec::with_capacity((w * h) as usize);
        for dz in 0..h {
            for dx in 0..w {
                let p = ChunkPos::new(base[0].wrapping_add(dx), base[1].wrapping_add(dz));
                grid.push(Some(
                    worker
                        .generate_proto_stage(p, ProtoStage::Carvers)
                        .map_err(|e| e.to_string())?,
                ));
            }
        }
        let mut decorated = vec![false; grid.len()];
        for dx in 1..w - 1 {
            for dz in 1..h - 1 {
                // Row-major (dz, dx) around the centre, as `GeneratorWorker::decorate` takes it.
                let keys: [usize; 9] =
                    std::array::from_fn(|i| at(dx + i as i32 % 3 - 1, dz + i as i32 / 3 - 1));
                let mut region: [ProtoChunk; 9] = std::array::from_fn(|i| {
                    grid[keys[i]]
                        .take()
                        .expect("each window chunk is in one region at a time")
                });
                let result = {
                    let outer = AreaDependencies {
                        grid: &grid,
                        decorated: &decorated,
                        base,
                        size: (w, h),
                    };
                    worker.decorate_with_dependencies(&mut region, Some(&outer))
                };
                for (key, chunk) in keys.into_iter().zip(region) {
                    grid[key] = Some(chunk);
                }
                result.map_err(|e| e.to_string())?;
                decorated[at(dx, dz)] = true;
            }
        }
        let proto = |dx: i32, dz: i32| grid[at(dx, dz)].as_ref().expect("back in the window");
        let mut out = Vec::with_capacity(size[0] * size[1]);
        for dz in PAD..PAD + sz {
            for dx in PAD..PAD + sx {
                out.push(self.column(proto(dx, dz)));
            }
        }
        if stage == GenerationStage::Features {
            return Ok((out, false));
        }

        // Light: each kept chunk against its eight decorated neighbours' blocks.
        let (vw, vh) = (sx + 2, sz + 2);
        let mut views: Vec<Option<Chunk>> = Vec::with_capacity((vw * vh) as usize);
        for dz in 0..vh {
            for dx in 0..vw {
                let kept = (1..=sx).contains(&dx) && (1..=sz).contains(&dz);
                views.push((!kept).then(|| self.block_column(proto(dx + 1, dz + 1))));
            }
        }
        // Lighting reads the kept chunks unlit, so light from copies of them.
        let unlit = out.clone();
        let view = |dx: i32, dz: i32| -> Option<&Chunk> {
            if (1..=sx).contains(&dx) && (1..=sz).contains(&dz) {
                unlit.get(((dz - 1) * sx + dx - 1) as usize)
            } else {
                views[(dz * vw + dx) as usize].as_ref()
            }
        };
        for (i, chunk) in out.iter_mut().enumerate() {
            let (cx, cz) = (i as i32 % sx + 1, i as i32 / sx + 1);
            let region: [[Option<&Chunk>; 3]; 3] = std::array::from_fn(|r| {
                std::array::from_fn(|c| view(cx + c as i32 - 1, cz + r as i32 - 1))
            });
            let lights = crate::light::light_chunk(&region, light_tables, sky_light);
            crate::light::apply_lighting(chunk, lights);
            chunk.lit = true;
        }
        Ok((out, true))
    }
    /// `/place jigsaw`: `JigsawPlacement.addPieces`.
    pub fn jigsaw_pieces(
        &self,
        query: &sunrise_world::worldgen::generator::JigsawQuery<'_>,
    ) -> Option<sunrise_world::worldgen::generator::JigsawPieces> {
        let mut worker = self.query.lock().unwrap_or_else(|e| e.into_inner());
        let worker = worker.get_or_insert_with(|| self.generator.worker());
        worker.jigsaw_pieces(query)
    }
    /// NoiseBasedChunkGenerator.getOrigin: where the world spawn search starts.
    pub fn origin(&self) -> crate::Result<ChunkPos> {
        Ok(self.generator.origin()?)
    }
    /// Concentric ring positions of a structure set (strongholds), searched
    /// for now if no chunk needed them yet.
    pub fn ring_positions(&self, set: &str) -> Option<Vec<ChunkPos>> {
        let mut worker = self.query.lock().unwrap_or_else(|e| e.into_inner());
        let worker = worker.get_or_insert_with(|| self.generator.worker());
        worker.ring_positions(set)
    }
    /// Searches the concentric rings on a thread of their own, as vanilla's
    /// background executor does, once generation pauses for two seconds
    /// (at the latest a minute after the world opens) and in the idle
    /// class: on a laptop's few cores, sharing them with the first chunks,
    /// which don't need the rings, made those 3 s slower. An eye of ender
    /// thrown later finds the rings ready, and a chunk or a query that
    /// needs them first shares the remaining searches with this thread.
    pub fn search_rings_behind(self: &Arc<Self>) {
        const QUIET: u64 = 2_000;
        const LATEST: u64 = 60_000;
        let terrain = Arc::downgrade(self);
        let spawned = std::thread::Builder::new()
            .stack_size(sunrise_threads::GAME_THREAD_STACK_BYTES)
            .name("Ring search".into())
            .spawn(move || {
                sunrise_threads::idle_current();
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    // The world closed: nothing to search for.
                    let Some(terrain) = terrain.upgrade() else {
                        return;
                    };
                    let now = terrain.elapsed_ms();
                    let last = terrain
                        .last_proto
                        .load(std::sync::atomic::Ordering::Relaxed);
                    if now >= LATEST || (last > 0 && now - last >= QUIET) {
                        let _ = terrain
                            .generator
                            .worker()
                            .ring_positions("minecraft:strongholds");
                        return;
                    }
                }
            });
        if let Err(e) = spawned {
            log::warn!("ring search thread: {e}");
        }
    }
    fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.created.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}
/// `overrides` with the content mods' biome modifiers over the packs' biomes
/// (`mod_content::biome_modifiers_over_packs`), for the worldgen bundle
/// `dir` of a content root, and those mods declared in code; `None` when its biomes stand as
/// they are.
pub fn biome_modifiers_over_packs(
    dir: &Path,
    overrides: &WorldgenOverrides,
) -> crate::Result<Option<WorldgenOverrides>> {
    let Some(root) = dir.parent() else {
        return Ok(None);
    };
    let declared: Vec<[String; 3]> = mod_api::__private::biome_modifier_declarations()
        .iter()
        .map(|d| [d.mod_id.clone(), d.file(), d.modifier.json()])
        .collect();
    crate::mod_content::biome_modifiers_over_packs(root, overrides, &declared)
}
/// A bundle directory, the data packs over it, and what loading them gave.
type SharedEntry = (std::path::PathBuf, WorldgenOverrides, Arc<GeneratorData>);
static SHARED_DATA: std::sync::Mutex<Vec<SharedEntry>> = std::sync::Mutex::new(Vec::new());
type SharedBiomeEntry = (std::path::PathBuf, WorldgenOverrides, Arc<BiomeSourceData>);
static SHARED_BIOME_DATA: std::sync::Mutex<Vec<SharedBiomeEntry>> =
    std::sync::Mutex::new(Vec::new());
/// Bundles with data packs kept besides the plain ones: a world's dimensions
/// share one, and returning to a world finds it.
const SHARED_WITH_PACKS: usize = 2;
/// Plain bundles kept across distinct registry lifetimes so test registries stay bounded.
const SHARED_PLAIN: usize = 2;
/// Let go of the bundles `shared_data` loaded: for a preload no world used
/// (game/world/world_loading.rs). A generator that holds one keeps it.
pub fn forget_shared_data() {
    SHARED_DATA
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    SHARED_BIOME_DATA
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}
/// The biome, biome-tag and preset tables at `dir` with `overrides`, loaded once without
/// terrain-stage inputs (`settings.json`, `noises.json`, `block_flags.json`, ...).
pub fn shared_biome_source_data(
    dir: &Path,
    overrides: &WorldgenOverrides,
) -> crate::Result<Arc<BiomeSourceData>> {
    let mut cache = SHARED_BIOME_DATA.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, data)) = cache
        .iter()
        .find(|(path, o, _)| path == dir && o == overrides)
    {
        return Ok(data.clone());
    }
    let data = BiomeSourceData::load_with(dir, overrides)?;
    for warning in data.warnings() {
        log::warn!("Sunrise: data pack worldgen: {warning}");
    }
    if !overrides.is_empty()
        && cache.iter().filter(|e| !e.1.is_empty()).count() >= SHARED_WITH_PACKS
    {
        let oldest = cache.iter().position(|e| !e.1.is_empty());
        cache.remove(oldest.expect("counted"));
    }
    cache.push((dir.to_owned(), overrides.clone(), data.clone()));
    Ok(data)
}
pub fn shared_resource_data(
    resources: TerrainResources<'_>,
    overrides: &WorldgenOverrides,
) -> crate::Result<Arc<GeneratorData>> {
    match resources.data {
        Some(source) => shared_data_from(resources.dir, overrides, resources.registry, source),
        None => shared_data_with(resources.dir, overrides, resources.registry),
    }
}
/// Shared worldgen tables with lazy passive structure templates below world packs.
pub fn shared_data_from(
    dir: &Path,
    overrides: &WorldgenOverrides,
    registry: &'static BlockRegistry,
    source: &sunrise_assets::resource_source::ResourceSource,
) -> crate::Result<Arc<GeneratorData>> {
    let mut resolved = overrides.clone();
    add_passive_structure_templates(&mut resolved, source);
    shared_data_with(dir, &resolved, registry)
}

/// Passive templates sit below selected packs; admission and generation use
/// the same template lookup when decoding configured features.
pub fn add_passive_structure_templates(
    overrides: &mut WorldgenOverrides,
    source: &sunrise_assets::resource_source::ResourceSource,
) {
    for name in source.list_under("data", &["structure"]) {
        if let Some((namespace, path)) = name
            .strip_prefix("data/")
            .and_then(|rest| rest.split_once("/structure/"))
            .and_then(|(ns, path)| Some((ns, path.strip_suffix(".nbt")?)))
        {
            let id = format!("{namespace}:{path}");
            if !overrides.templates().contains_key(&id) {
                overrides.set_template(
                    id,
                    sunrise_assets::resource_source::Resource::file(source.clone(), name),
                );
            }
        }
    }
}
/// The worldgen bundle at `dir`, loaded once and shared by every generator
/// and by live feature placement (sapling growth, bone meal).
pub fn shared_data(
    dir: &Path,
    registry: &'static BlockRegistry,
) -> crate::Result<Arc<GeneratorData>> {
    shared_data_with(dir, &WorldgenOverrides::default(), registry)
}
/// `shared_data` with a world's data packs over the bundle: loaded once for
/// each registry lifetime and set of packs' entries, the most recent few kept.
#[sunrise_mod_api_macros::replaceable]
pub fn shared_data_with(
    dir: &Path,
    overrides: &WorldgenOverrides,
    registry: &'static BlockRegistry,
) -> crate::Result<Arc<GeneratorData>> {
    let mut cache = SHARED_DATA.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, data)) = cache.iter().find(|(path, o, data)| {
        path == dir && o == overrides && std::ptr::eq(data.registry(), registry)
    }) {
        return Ok(data.clone());
    }
    let started = std::time::Instant::now();
    let modified = if overrides.has_admitted_biome_generation() {
        None
    } else {
        biome_modifiers_over_packs(dir, overrides)?
    };
    let data = GeneratorData::load_with(dir, registry, modified.as_ref().unwrap_or(overrides))?;
    log::info!("Sunrise: worldgen data loaded in {:?}", started.elapsed());
    for warning in data.warnings() {
        log::warn!("Sunrise: data pack worldgen: {warning}");
    }
    if !overrides.is_empty()
        && cache.iter().filter(|e| !e.1.is_empty()).count() >= SHARED_WITH_PACKS
    {
        let oldest = cache.iter().position(|e| !e.1.is_empty());
        cache.remove(oldest.expect("counted"));
    } else if overrides.is_empty()
        && cache.iter().filter(|e| e.1.is_empty()).count() >= SHARED_PLAIN
    {
        let oldest = cache.iter().position(|e| e.1.is_empty());
        cache.remove(oldest.expect("counted"));
    }
    cache.push((dir.to_owned(), overrides.clone(), data.clone()));
    Ok(data)
}
impl ChunkGenerator for VanillaTerrain {
    type Worker = GeneratorWorker;
    fn spawn_height(&self) -> i32 {
        self.generator.flat_spawn_height().unwrap_or(64)
    }
    fn set_saved_starts(
        &self,
        source: Arc<sunrise_world::worldgen::generator::SavedStructureStarts>,
    ) {
        self.generator.set_saved_starts(source);
    }
    fn worker(&self) -> GeneratorWorker {
        let mut worker = self.generator.worker();
        worker.set_structure_mobs(self.structure_mobs.clone());
        worker
    }
    fn idle(&self, worker: &mut GeneratorWorker) {
        worker.release();
    }
    fn all_idle(&self) {
        self.generator.release_caches();
    }
    /// The structure starts a saved chunk references, as vanilla reads them
    /// with the chunk: read from the owning chunk's save (or regenerated for
    /// unsupported pieces) here, on the loading worker, into the
    /// generator's cache, rather than on the game thread the first time
    /// spawning or a mob asks which structures hold a position (a village
    /// start took 70 to 110 ms there, one tick each, after a world loaded).
    fn prepare_loaded(&self, worker: &mut GeneratorWorker, chunk: &Chunk) {
        let mut starts: Vec<(i32, i32)> = chunk.structure_refs.iter().map(|(_, at)| *at).collect();
        starts.sort_unstable();
        starts.dedup();
        for (x, z) in starts {
            worker.structure_starts(ChunkPos::new(x, z));
        }
    }
    fn proto(
        &self,
        worker: &mut GeneratorWorker,
        x: i32,
        z: i32,
    ) -> std::result::Result<Proto, String> {
        self.last_proto.store(
            self.elapsed_ms().max(1),
            std::sync::atomic::Ordering::Relaxed,
        );
        Ok(match worker.generate_proto(ChunkPos::new(x, z)) {
            Ok(chunk) => Box::new(VanillaProto::Ready(Box::new(ResidentProto {
                terrain_chunk: chunk,
                saved_biomes: None,
            }))),
            Err(e) => {
                log::warn!("Sunrise: generating chunk {x} {z} failed: {e}");
                Box::new(VanillaProto::Failed(x, z))
            }
        })
    }
    fn decorates(&self) -> bool {
        true
    }
    fn decorates_beside_final(&self) -> bool {
        true
    }
    /// A final chunk's proto chunk: terrain generated again with the final
    /// chunk's blocks over it, so that features read and write it as they do
    /// the chunks around it (`ChunkAccess` of a full chunk in the region).
    fn proto_beside_final(&self, worker: &mut GeneratorWorker, snapshot: &Chunk) -> Option<Proto> {
        let mut proto = self.proto(worker, snapshot.x, snapshot.z).ok()?;
        self.restore_proto(
            &mut proto,
            SavedProto {
                column: snapshot.clone(),
                decorated: true,
                block_entities: Vec::new(),
                entities: Vec::new(),
            },
        );
        // ChunkStatusTasks.full / SerializableChunkData.read: a full chunk stands in
        // the region as ImposterProtoChunk(chunk, false).
        if let Some(VanillaProto::Ready(chunk)) = proto.downcast_mut::<VanillaProto>() {
            chunk.set_full();
        }
        Some(proto)
    }
    fn final_writes(&self, snapshot: &Chunk, proto: &Proto) -> Vec<([i32; 3], u32)> {
        let Some(VanillaProto::Ready(chunk)) = proto.downcast_ref::<VanillaProto>() else {
            return Vec::new();
        };
        let (bx, bz) = (snapshot.x * 16, snapshot.z * 16);
        let (lo, hi) = (
            chunk.terrain.min_y().max(snapshot.min_y()),
            (chunk.terrain.min_y() + chunk.terrain.height()).min(snapshot.max_y()),
        );
        let mut writes = Vec::new();
        for y in lo..hi {
            for z in 0..16 {
                for x in 0..16 {
                    let state = chunk.block(bx + x, y, bz + z).0;
                    if state != snapshot.get(x, y, z) {
                        writes.push(([bx + x, y, bz + z], state));
                    }
                }
            }
        }
        writes
    }
    fn final_block_entities(
        &self,
        entries: &[(&Proto, &[([i32; 3], u32)])],
    ) -> Vec<((i32, i32, i32), crate::chunk::block_entity::BlockEntity)> {
        if !entries.iter().any(|(proto, _)| {
            matches!(proto.downcast_ref::<VanillaProto>(), Some(VanillaProto::Ready(chunk)) if !chunk.block_entities.is_empty())
        }) {
            return Vec::new();
        }
        entries
            .iter()
            .flat_map(|(proto, writes)| {
                let Some(VanillaProto::Ready(chunk)) = proto.downcast_ref::<VanillaProto>() else {
                    return Vec::new();
                };
                let (made, _) = crate::structure_blocks::block_entities(chunk);
                made.into_iter()
                    .filter(|((x, y, z), _)| writes.iter().any(|(p, _)| *p == [*x, *y, *z]))
                    .collect()
            })
            .collect()
    }
    fn decorate(&self, worker: &mut GeneratorWorker, region: &mut [Proto; 9]) {
        self.decorate_region(worker, region, None);
    }
    fn decorate_with_outer(
        &self,
        worker: &mut GeneratorWorker,
        region: &mut [Proto; 9],
        outer: &[Arc<Chunk>],
    ) {
        if outer.is_empty() {
            self.decorate_region(worker, region, None);
        } else {
            let columns = OuterColumns(outer);
            self.decorate_region(worker, region, Some(&columns));
        }
    }
    fn is_decorated(&self, proto: &Proto) -> bool {
        matches!(proto.downcast_ref::<VanillaProto>(), Some(VanillaProto::Ready(c)) if c.is_decorated())
    }
    fn light_view(&self, proto: &Proto) -> Option<Chunk> {
        match proto.downcast_ref::<VanillaProto>() {
            Some(VanillaProto::Ready(chunk)) => Some(self.block_column(chunk)),
            _ => None,
        }
    }
    fn cache_census(&self) -> Vec<(&'static str, usize, Option<usize>)> {
        let c = self.generator.cache_census();
        vec![
            ("biome_chunks", c.biome_chunks, Some(c.biome_bytes)),
            ("carver_biomes", c.carver_entries, None),
            ("start_chunks", c.start_chunks, None),
            ("start_lists", c.start_lists, None),
        ]
    }
    fn proto_heap_bytes(&self, proto: &Proto) -> ([usize; 6], [usize; 16]) {
        match proto.downcast_ref::<VanillaProto>() {
            Some(VanillaProto::Ready(chunk)) => (chunk.heap_bytes(), chunk.terrain.storage_bits()),
            _ => ([0; 6], [0; 16]),
        }
    }
    fn non_air_sections(&self, proto: &Proto) -> Option<crate::section_mask::SectionMask> {
        let Some(VanillaProto::Ready(chunk)) = proto.downcast_ref::<VanillaProto>() else {
            return None;
        };
        // The proto's sections from its own minimum Y; the column's from the
        // layout's.
        let layout = self.layout();
        let below = (chunk.terrain.min_y() - layout.min_y()) >> 4;
        let mut mask = crate::section_mask::SectionMask::EMPTY;
        for i in chunk.terrain.filled_sections() {
            if let Ok(i) = usize::try_from(i as i32 + below)
                && i < layout.sections()
            {
                mask.insert(i);
            }
        }
        Some(mask)
    }
    fn saved_proto(&self, proto: &Proto) -> Option<SavedProto> {
        let Some(VanillaProto::Ready(chunk)) = proto.downcast_ref::<VanillaProto>() else {
            return None;
        };
        let block_entities = chunk
            .block_entities
            .iter()
            .map(|(pos, nbt)| {
                let mut nbt = nbt.clone();
                // Placed data can lack its type (a brushable block's loot table
                // alone); vanilla saves every pending block entity with its id,
                // and skips one without when the chunk finishes.
                if let Some(id) =
                    crate::lan::chunks::block_entity_type(chunk.block_name(pos[0], pos[1], pos[2]))
                {
                    nbt.insert("id".into(), Tag::String(id.into()));
                }
                for (key, v) in ["x", "y", "z"].into_iter().zip(pos) {
                    nbt.insert(key.into(), Tag::Int(*v));
                }
                Tag::Compound(nbt)
            })
            .collect();
        Some(SavedProto {
            column: chunk.column(self),
            decorated: chunk.is_decorated(),
            block_entities,
            entities: chunk.entities.iter().cloned().map(Tag::Compound).collect(),
        })
    }
    /// Restore saved blocks, biome cells and decoration state. Structure lookups
    /// use the current generator; completed Features decoration stays done.
    fn restore_proto(&self, proto: &mut Proto, saved: SavedProto) {
        let Some(VanillaProto::Ready(chunk)) = proto.downcast_mut::<VanillaProto>() else {
            return;
        };
        let column = &saved.column;
        chunk.saved_biomes = Some(SavedBiomeCells::capture(column));
        let (bx, bz) = (column.x * 16, column.z * 16);
        let (lo, hi) = (
            chunk.terrain.min_y().max(column.min_y()),
            (chunk.terrain.min_y() + chunk.terrain.height()).min(column.max_y()),
        );
        for y in lo..hi {
            for z in 0..16 {
                for x in 0..16 {
                    let state = column.block(x, y, z);
                    if chunk.block(bx + x, y, bz + z) != state {
                        let _ = chunk.terrain.set_block_raw(bx + x, y, bz + z, state);
                    }
                }
            }
        }
        if saved.decorated {
            chunk
                .terrain
                .set_generation_stage(PreLightChunkStage::Features);
            chunk.set_decorated();
        }
        // Heightmaps follow the blocks (ProtoChunk primes missing ones on read).
        let stage = chunk.terrain.generation_stage().heightmaps();
        let kinds: Vec<HeightmapType> = HeightmapType::ALL
            .into_iter()
            .filter(|&k| chunk.terrain.heightmap(k).is_some() || stage.contains(&k))
            .collect();
        let _ = chunk.terrain.prime_heightmaps(&kinds);
        let ticks = |ticks: &[SavedTick], kind: &dyn Fn(u32) -> Option<u32>| {
            ProtoChunkTicks::from_saved(ticks.iter().filter_map(|t| {
                Some(SavedTick {
                    kind: TickTypeId(kind(t.kind.0)?),
                    ..*t
                })
            }))
        };
        chunk.saved_root = column
            .saved
            .as_deref()
            .map_or_else(Default::default, |e| e.root.clone());
        if let Some(extras) = column.saved.as_deref() {
            *chunk.terrain.block_ticks_mut() = ticks(&extras.block_ticks, &|k| {
                self.tick_states.get(k as usize).copied()
            });
            *chunk.terrain.fluid_ticks_mut() = ticks(&extras.fluid_ticks, &Some);
        }
        chunk.terrain.clear_postprocessing();
        for &[x, y, z] in &column.postprocess {
            chunk.terrain.mark_postprocessing(x, y, z);
        }
        chunk.block_entities = saved
            .block_entities
            .into_iter()
            .filter_map(|tag| {
                let Tag::Compound(mut nbt) = tag else {
                    return None;
                };
                let mut coordinate = |key: &str| match nbt.remove(&key.into()) {
                    Some(Tag::Int(v)) => Some(v),
                    _ => None,
                };
                let pos = [coordinate("x")?, coordinate("y")?, coordinate("z")?];
                Some((pos, nbt))
            })
            .collect();
        chunk.entities = saved
            .entities
            .into_iter()
            .filter_map(|tag| match tag {
                Tag::Compound(nbt) => Some(nbt),
                _ => None,
            })
            .collect();
    }
    fn finish(&self, proto: Proto) -> Chunk {
        let proto = proto.downcast::<VanillaProto>().expect("vanilla proto");
        let mut chunk = match *proto {
            VanillaProto::Ready(c) => c,
            VanillaProto::Failed(x, z) => return Chunk::with_layout(x, z, self.layout()),
        };
        let crate::structure_blocks::Promoted {
            modelled,
            pending_loot,
            mut unmodelled,
        } = crate::structure_blocks::promote(&chunk.block_entities, |[x, y, z]| {
            chunk.block_name(x, y, z)
        });
        let entities = std::mem::take(&mut chunk.entities);
        let mut out = chunk.into_column(self);
        out.block_entities = modelled;
        add_default_block_entities(&self.block_entity_types, &mut out, &mut unmodelled);
        if !unmodelled.is_empty() || !pending_loot.is_empty() {
            let mut extras = out
                .saved
                .take()
                .map(Arc::unwrap_or_clone)
                .unwrap_or_default();
            extras.block_entities = unmodelled;
            extras.pending_loot = pending_loot;
            out.saved = Some(Arc::new(extras));
        }
        // Chest minecarts keep their loot table until first inventory access.
        out.entities = entities
            .into_iter()
            .map(sunrise_core::nbt::Tag::Compound)
            .collect();
        for s in &mut out.sections {
            Arc::make_mut(s).compact();
        }
        out.fresh = true;
        out
    }
}

#[cfg(test)]
mod default_block_entity_tests {
    use super::*;

    #[test]
    fn generated_blocks_get_their_block_entities() {
        let mut out = Chunk::empty(-2, 3);
        out.set(4, -40, 9, 7);
        out.set(5, -40, 9, 6);
        let mut kinds = vec![None; 8];
        kinds[6] = Some("minecraft:ender_chest");
        kinds[7] = Some("minecraft:sculk_sensor");
        let mut raw = vec![];
        add_default_block_entities(&kinds, &mut out, &mut raw);
        // Both are modelled now: an ender chest's `EnderChestBlock.newBlockEntity` is
        // an entity, so a generated one reads back like a placed chest.
        assert!(matches!(
            out.block_entities[..],
            [
                ((-28, -40, 57), crate::containers::BlockEntity::Sculk(_)),
                ((-27, -40, 57), crate::containers::BlockEntity::Chest(_))
            ]
        ));
        assert!(raw.is_empty());
        add_default_block_entities(&kinds, &mut out, &mut raw);
        assert_eq!(
            (out.block_entities.len(), raw.len()),
            (2, 0),
            "a placed block entity is kept, not doubled"
        );
    }
}

#[cfg(test)]
mod detached_area_tests;

#[cfg(test)]
mod column_adoption_tests {
    use super::*;

    fn states(distinct: u32) -> [u32; 4096] {
        std::array::from_fn(|i| (i as u32 * 7 + (i as u32 >> 5)) % distinct * 3 + 1)
    }

    fn list_parts(values: &[u32; 4096], bits: u8) -> SectionColumnParts {
        let mut palette: Vec<u32> = Vec::new();
        for &value in values.iter().rev() {
            if !palette.contains(&value) {
                palette.push(value);
            }
        }
        let per = 64 / usize::from(bits);
        let mut words = vec![0u64; 4096usize.div_ceil(per)];
        for (i, value) in values.iter().enumerate() {
            let id = palette.iter().position(|p| p == value).unwrap() as u64;
            words[i / per] |= id << (i % per * usize::from(bits));
        }
        SectionColumnParts::List {
            palette,
            bits,
            words,
        }
    }

    fn unpacked(blocks: &PalettedContainer) -> [u32; 4096] {
        let mut out = [0u32; 4096];
        blocks.unpack(&mut out);
        out
    }

    #[test]
    fn adopted_sections_hold_the_blocks_from_blocks_would() {
        for state in [0, 1, 9] {
            let adopted = blocks_from_parts(SectionColumnParts::Uniform(state)).unwrap();
            assert_eq!(unpacked(&adopted), [state; 4096], "uniform {state}");
        }
        for (distinct, bits) in [(2, 4), (16, 4), (17, 5), (100, 7), (256, 8)] {
            let values = states(distinct);
            let adopted = blocks_from_parts(list_parts(&values, bits)).unwrap();
            assert_eq!(
                unpacked(&adopted),
                values,
                "{distinct} states in {bits} bits"
            );
            assert_eq!(
                unpacked(&adopted),
                unpacked(&Section::from_blocks(&values)),
                "{distinct} states in {bits} bits"
            );
        }
    }

    #[test]
    fn sections_that_are_not_lists_are_unpacked() {
        assert!(blocks_from_parts(SectionColumnParts::Fallback).is_none());
    }

    #[test]
    fn a_list_that_does_not_fit_its_palette_is_refused_not_adopted() {
        let values = states(5);
        let SectionColumnParts::List { palette, words, .. } = list_parts(&values, 4) else {
            unreachable!()
        };
        let parts = SectionColumnParts::List {
            palette,
            bits: 9,
            words,
        };
        assert!(blocks_from_parts(parts).is_none());
    }
}

#[cfg(test)]
mod saved_biome_tests;
