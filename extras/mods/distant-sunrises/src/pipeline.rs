//! Live octree pipeline: ingest (G1) -> mip propagation -> bakery -> 32³ greedy mesh ->
//! `render_bridge` upload queue. The server thread ingests chunk snapshots and marks sections dirty;
//! the client tick bakes block models and meshes the dirty sections into the GPU arena. Single
//! player shares this state between both sides; a remote client fills the same store from
//! `network::octree_sync`.

use crate::bakery::{
    BakeQuad, BakeRequest, BakedModel, BakedModelTable, BakedTint, BiomeTintTable, FluidKind,
    MODEL_TRANSLUCENT, SpriteError, SpritePixels, SpriteSource, default_translucent, pack_rgba,
};
use crate::gen_worker::GenOutcome;
use crate::gpu_arena::{BuiltSection, MODEL_WORDS};
use crate::lod::SectionPos;
use crate::mesh::mesh_octree_section;
use crate::network::octree_sync::{ClientEvent, MappingEntry, OctreeSectionDto, ServerSource};
use crate::octree::Voxel;
use crate::octree::{Face, NeighborBorders, OctreeSection, OctreeSectionPos};
#[cfg(test)]
use crate::octree_ingest::ingest_chunk_snapshot;
use crate::octree_ingest::{CoverageSnapshot, OctreeIngestStore, ingest_saved_chunk};
use crate::render_bridge::{SectionKey, submit_built_section};
#[cfg(test)]
use crate::storage::OctreeLoaded;
use crate::storage::{DEFAULT_OCTREE_COMPRESSION, LodIoWorker, OctreeMapping};
use mod_api::{
    BlockKey, BlockState, ChunkSnapshot, ClientHost, ColumnGrid, Direction, Host, HostBlockStates,
    PlayerRef, ServerHost,
};
use std::collections::BTreeMap;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::{Duration, Instant};

/// Block models baked per client tick (each bake reads sprite pixels on the CPU).
const BAKES_PER_TICK: usize = 64;
/// Mesher jobs kept queued per mesher thread. Dispatch tops the queue up to this on every mesh
/// request and every completed job (docs/ds-fill-recon.md, fix 1), so threads never wait for the
/// next client tick. Dispatch only runs between ingest-actor iterations, so the queue must cover
/// a long iteration (propagation bursts) or the meshers sit idle while sections wait: at 4 per
/// thread the dirty backlog averaged 359 and chunk-to-screen p50 was 829 ms, at 12 it was 129
/// and 395 ms. With GPU grids an actor iteration runs ~40 ms (grids + propagation) and 12 left
/// the meshers mostly idle after a /tp (dirty backlog 20k at 6 s): 64.
const MESH_JOBS_PER_THREAD: usize = 64;

/// Mesher threads wanted by the CPU profile (0 = not set yet).
static WANTED_MESH_THREADS: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn set_wanted_mesh_threads(n: usize) {
    WANTED_MESH_THREADS.store(n, Ordering::Relaxed);
}

/// Mesher threads: `DS_MESH_THREADS` if set (for measuring), else the CPU profile's count, else
/// [`meshing_threads`]. Read once, when the mesher pool starts.
fn mesher_threads() -> usize {
    static N: LazyLock<usize> = LazyLock::new(|| {
        std::env::var("DS_MESH_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| (1..=16).contains(&n))
            .or_else(|| Some(WANTED_MESH_THREADS.load(Ordering::Relaxed)).filter(|&n| n > 0))
            .unwrap_or_else(|| meshing_threads(crate::gen_worker::logical_cpus()))
    });
    *N
}

/// Most empty submissions (meshless sections) one `dispatch_meshes` call pops; the rest wait in
/// the dirty queue for the next call.
const MAX_EMPTY_PER_DISPATCH: usize = 1024;

/// Backpressure cap on the background mesher queue.
fn max_pending_mesh_jobs() -> usize {
    (mesher_threads() * MESH_JOBS_PER_THREAD).max(8)
}

/// Octree voxel ids: `0` is air, `n` is `states[n - 1]`; biome ids index `biomes`.
#[derive(Default)]
pub struct BlockIdMap {
    states: Vec<BlockState>,
    names: Vec<String>,
    opacities: Vec<u8>,
    by_state: HashMap<BlockState, u32>,
    biomes: Vec<String>,
    by_biome: HashMap<String, u16>,
}

impl BlockIdMap {
    fn existing_block(&self, state: BlockState) -> Option<u32> {
        self.by_state.get(&state).copied()
    }

    fn insert_block(&mut self, state: BlockState, name: &str) -> u32 {
        if let Some(&id) = self.by_state.get(&state) {
            return id;
        }
        let id = if matches!(
            name,
            "minecraft:air" | "minecraft:cave_air" | "minecraft:void_air"
        ) {
            0
        } else {
            self.states.push(state);
            self.names.push(name.to_owned());
            self.opacities
                .push(if default_translucent(name) { 1 } else { 15 });
            self.states.len() as u32
        };
        self.by_state.insert(state, id);
        id
    }

    fn biome(&mut self, key: &str) -> u16 {
        if let Some(&id) = self.by_biome.get(key) {
            return id;
        }
        let id = self.biomes.len() as u16;
        self.biomes.push(key.to_owned());
        self.by_biome.insert(key.to_owned(), id);
        id
    }

    /// Names of the ids `section` uses, for a save or a network message.
    fn mapping_of(&self, section: &OctreeSection) -> (Vec<MappingEntry>, OctreeMapping) {
        self.mapping_of_voxels(&section.used_voxels())
    }

    /// Names for the block and biome ids of `voxels` (a section's [`OctreeSection::used_voxels`]).
    fn mapping_of_voxels(&self, voxels: &[Voxel]) -> (Vec<MappingEntry>, OctreeMapping) {
        let mut entries = Vec::new();
        let mut mapping = OctreeMapping::default();
        for &voxel in voxels {
            let (block, biome) = (voxel.block_id(), voxel.biome_id());
            if let Some(name) = block
                .checked_sub(1)
                .and_then(|i| self.names.get(i as usize))
                && mapping.blocks.insert(block, name.clone()).is_none()
            {
                entries.push(MappingEntry {
                    kind: 0,
                    id: block,
                    name: name.clone(),
                });
            }
            if let Some(name) = self.biomes.get(biome as usize)
                && mapping.biomes.insert(biome, name.clone()).is_none()
            {
                entries.push(MappingEntry {
                    kind: 1,
                    id: u32::from(biome),
                    name: name.clone(),
                });
            }
        }
        (entries, mapping)
    }

    fn opacities_snapshot(&self) -> Vec<u8> {
        self.opacities.clone()
    }
}

/// A coarse job's GPU surface samples as a column grid: per column a stone run up from
/// `DISTANT_SOLID_FLOOR`, the biome's usual top block (`far_ring::surface_block`) and sea water up
/// to y = 62. `None` when a block or biome does not resolve (the job then counts as failed and is
/// sampled again).
pub(crate) fn grid_from_gpu(host: &dyn Host, g: &crate::gen_worker::GpuGrid) -> Option<ColumnGrid> {
    grid_from_gpu_with(g, |name| {
        resolve_default_state(host, host.block_key(&format!("minecraft:{name}"))?)
    })
}

fn grid_from_gpu_with(
    g: &crate::gen_worker::GpuGrid,
    mut state: impl FnMut(&str) -> Option<BlockState>,
) -> Option<ColumnGrid> {
    use crate::far_ring::{SUB_SIDE, surface_block};
    let mut blocks = vec![state("stone")?, state("water")?];
    let mut block_names: Vec<String> = vec!["stone".into(), "water".into()];
    let biomes: Vec<mod_api::BiomeKey> = g
        .raw
        .palette
        .iter()
        .map(|b| mod_api::BiomeKey::parse(b).ok())
        .collect::<Option<_>>()?;
    let n = g.side * g.side;
    let (mut column_biomes, mut column_surface_y, mut column_water_y) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    let mut span_offsets = Vec::with_capacity(n + 1);
    let mut spans = Vec::with_capacity(n * 3);
    let floor = crate::octree_ingest::DISTANT_SOLID_FLOOR;
    // Stone only down to just below the lowest neighbouring top (a margin at the grid edge, where
    // the neighbours are another job's): what the sides can show. Solid stone from the floor was
    // most of the ingest and meshing work and never seen.
    let top_at = |dx: usize, dz: usize| {
        let h = g.raw.heights[dz * SUB_SIDE as usize + dx];
        h.is_finite().then(|| h.floor() as i32)
    };
    let low_at = |dx: usize, dz: usize, top: i32| {
        let edge = dx == 0 || dz == 0 || dx + 1 == g.side || dz + 1 == g.side;
        let mut low = if edge { top - 8 * g.step } else { top };
        for (nx, nz) in [
            (dx.wrapping_sub(1), dz),
            (dx + 1, dz),
            (dx, dz.wrapping_sub(1)),
            (dx, dz + 1),
        ] {
            if nx < g.side
                && nz < g.side
                && let Some(t) = top_at(nx, nz)
            {
                low = low.min(t);
            }
        }
        (low - 1).max(top.min(floor))
    };
    for dz in 0..g.side {
        for dx in 0..g.side {
            span_offsets.push(spans.len() as u32);
            let idx = dz * SUB_SIDE as usize + dx;
            let (h, b) = (g.raw.heights[idx], g.raw.biomes[idx]);
            if !h.is_finite() || b == u8::MAX {
                column_biomes.push(None);
                column_surface_y.push(None);
                column_water_y.push(None);
                continue;
            }
            let biome = &g.raw.palette[b as usize];
            let top = h.floor() as i32;
            // The surface rules' top block when the GPU gave one, else the biome's usual one.
            let rule_top = g.raw.top(b as usize);
            let water = (top < 62).then_some(63);
            // Ice: the top water block frozen (`freeze_top_layer`); the floor keeps its guess.
            let iced = water.is_some() && rule_top == "minecraft:ice";
            let name = rule_top
                .strip_prefix("minecraft:")
                .filter(|_| !iced)
                .unwrap_or_else(|| surface_block(biome, h));
            let mut index_of = |name: &str| -> Option<u32> {
                Some(match block_names.iter().position(|n| n == name) {
                    Some(i) => i as u32,
                    None => {
                        blocks.push(state(name)?);
                        block_names.push(name.to_owned());
                        (blocks.len() - 1) as u32
                    }
                })
            };
            let block = index_of(name)?;
            let ice = if iced { index_of("ice")? } else { 0 };
            let low = low_at(dx, dz, top);
            if low < top {
                spans.push(mod_api::ColumnSpan {
                    y0: low,
                    y1: top,
                    block: 0,
                });
            }
            spans.push(mod_api::ColumnSpan {
                y0: top,
                y1: top + 1,
                block,
            });
            if let Some(w) = water {
                spans.push(mod_api::ColumnSpan {
                    y0: top + 1,
                    y1: if iced { w - 1 } else { w },
                    block: 1,
                });
            }
            if iced {
                spans.push(mod_api::ColumnSpan {
                    y0: 62,
                    y1: 63,
                    block: ice,
                });
            }
            column_biomes.push(Some(u32::from(b)));
            column_surface_y.push(Some(top + 1));
            column_water_y.push(if iced { Some(62) } else { water });
        }
    }
    span_offsets.push(spans.len() as u32);
    mod_api::__private::build_column_grid(mod_api::__private::ColumnGridParts {
        origin: g.origin,
        step: g.step,
        side: g.side,
        blocks,
        biomes,
        column_biomes,
        column_surface_y,
        column_water_y,
        span_offsets,
        spans,
    })
    .ok()
}

/// Resolve `key`'s vanilla default state outside any `MAPPER` lock.
fn resolve_default_state(host: &dyn Host, key: BlockKey) -> Option<BlockState> {
    host.block_state_default(key).or_else(|| {
        host.block_states()
            .states_of(key)
            .and_then(|r| r.iter().next())
    })
}

/// Resolve `states` through `MAPPER`, calling `host` only for unknown states and never while
/// holding `MAPPER`'s lock.
fn resolve_states_via_mapper(
    host: &dyn Host,
    states: impl IntoIterator<Item = BlockState>,
) -> HashMap<BlockState, u32> {
    let mut resolved = HashMap::new();
    let mut missing = Vec::new();
    {
        let mapper = MAPPER.lock().unwrap_or_else(|e| e.into_inner());
        for state in states {
            if let Some(id) = mapper.existing_block(state) {
                resolved.insert(state, id);
            } else {
                missing.push(state);
            }
        }
    }
    if !missing.is_empty() {
        let named: Vec<(BlockState, String)> = missing
            .into_iter()
            .map(|state| {
                let name = state
                    .block()
                    .id(host)
                    .unwrap_or("minecraft:stone")
                    .to_owned();
                (state, name)
            })
            .collect();
        let mut mapper = MAPPER.lock().unwrap_or_else(|e| e.into_inner());
        for (state, name) in named {
            let id = mapper.insert_block(state, &name);
            resolved.insert(state, id);
        }
    }
    resolved
}

/// This session's block ids of `names` (each one's default state; 0: no such block) and biome
/// ids of `biomes`, for sections built outside a chunk or generator (`bluemap_feed`).
pub(crate) fn mapper_ids(host: &dyn Host, names: &[&str], biomes: &[&str]) -> (Vec<u32>, Vec<u16>) {
    let states: Vec<Option<BlockState>> = names
        .iter()
        .map(|name| {
            host.block_key(name)
                .and_then(|key| resolve_default_state(host, key))
        })
        .collect();
    let ids = resolve_states_via_mapper(host, states.iter().flatten().copied());
    let blocks = states
        .iter()
        .map(|s| s.and_then(|s| ids.get(&s).copied()).unwrap_or(0))
        .collect();
    let mut mapper = MAPPER.lock().unwrap_or_else(|e| e.into_inner());
    let biomes = biomes.iter().map(|b| mapper.biome(b)).collect();
    (blocks, biomes)
}

/// Hand BlueMap sections to the ingest actor, which stores each only where nothing else holds
/// its position, then meshes it like any other.
pub(crate) fn submit_bluemap_sections(dim: &str, sections: Vec<OctreeSection>) {
    if sections.is_empty() {
        return;
    }
    let epoch = current_epoch(dim);
    INGEST_ACTOR.with_queue(|q| {
        for section in sections {
            q.push_control(ControlCmd::BlueMapSection(SyncSectionReq {
                epoch,
                dim: dim.to_owned(),
                section,
            }));
        }
    });
}

/// Translate a section whose ids come from another mapping (a file, a server) into this session's
/// ids by name, without holding `MAPPER`'s lock across host calls or voxel remapping.
fn remap_section_via_mapper(
    host: &dyn Host,
    section: &OctreeSection,
    blocks: &BTreeMap<u32, String>,
    biomes: &BTreeMap<u16, String>,
) -> OctreeSection {
    let resolved_states: Vec<(u32, Option<BlockState>, &str)> = blocks
        .iter()
        .map(|(&old_id, name)| {
            let state = host
                .block_key(name)
                .and_then(|key| resolve_default_state(host, key));
            (old_id, state, name.as_str())
        })
        .collect();
    let (block_ids, biome_ids) = {
        let mut mapper = MAPPER.lock().unwrap_or_else(|e| e.into_inner());
        let mut block_ids = HashMap::with_capacity(resolved_states.len());
        for (old_id, state, name) in resolved_states {
            let id = state.map_or(0, |s| mapper.insert_block(s, name));
            block_ids.insert(old_id, id);
        }
        let mut biome_ids = HashMap::with_capacity(biomes.len());
        for (&old_id, name) in biomes {
            biome_ids.insert(old_id, mapper.biome(name));
        }
        (block_ids, biome_ids)
    };
    let dense: Vec<Voxel> = section
        .to_dense()
        .into_iter()
        .map(|v| {
            let block = match v.block_id() {
                0 => 0,
                id => block_ids.get(&id).copied().unwrap_or(0),
            };
            let biome = biome_ids.get(&v.biome_id()).copied().unwrap_or(0);
            if block == 0 {
                Voxel::air_with_light(v.sky_light(), v.block_light())
            } else {
                Voxel::new(block, biome, v.sky_light(), v.block_light())
            }
        })
        .collect();
    let mut out = OctreeSection::from_dense(section.pos, &dense);
    out.revision = section.revision;
    out
}

fn opacity_from_table(opacities: &[u8], id: u32) -> u8 {
    id.checked_sub(1)
        .and_then(|i| opacities.get(i as usize).copied())
        .unwrap_or(0)
}

/// Compact immutable snapshot of `ModelMeta` by block id, shared with the background mesher
/// thread so meshing never blocks the main render thread or holds `PIPELINE`.
#[derive(Default)]
struct MetaTable {
    metas: Vec<crate::bakery::ModelMeta>,
    water_model_id: Option<u32>,
}

impl crate::bakery::ModelLookup for MetaTable {
    fn meta(&self, block_id: u32) -> crate::bakery::ModelMeta {
        self.metas
            .get(block_id as usize)
            .copied()
            .unwrap_or(crate::bakery::ModelMeta::EMPTY)
    }

    fn water_model_id(&self) -> Option<u32> {
        self.water_model_id
    }
}

/// Meshing pool size matching the old engine LOD (`lod.rs:70`, `meshing_threads(cores)`): half
/// the cores minus the sampling share `(cores / 4).clamp(1, 8)` and one coordinator slot, clamped
/// to `1..=16` (1 thread on ≤ 8 cores, 3 on 16 cores). Accounted for inside `gen_worker`'s preset
/// budget so total far-terrain threads stay within half the cores at `Balanced`.
pub fn meshing_threads(cores: usize) -> usize {
    let sampling = (cores / 4).clamp(1, 8);
    (cores / 2).saturating_sub(sampling + 1).clamp(1, 16)
}

/// Priority for mesh dispatch and worker pop: nearest 64-block horizontal band first, then
/// coarsest detail level first within each band, then newer epoch first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MeshPriority {
    band: u32,
    detail: u8,
    epoch: u64,
}

impl MeshPriority {
    fn for_section(pos: OctreeSectionPos, camera: [f64; 3], epoch: u64) -> Self {
        let dist = crate::kept::horizontal_min_dist_sq(pos, camera[0], camera[2]).sqrt();
        let band = (dist / 64.0).floor().clamp(0.0, u32::MAX as f64) as u32;
        Self {
            band,
            detail: pos.detail,
            epoch,
        }
    }
}

impl Ord for MeshPriority {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Max-heap (`BinaryHeap`): smaller `band` is higher priority; within a band, larger
        // `detail` (coarser) is higher priority; then newer `epoch`.
        other
            .band
            .cmp(&self.band)
            .then_with(|| self.detail.cmp(&other.detail))
            .then_with(|| self.epoch.cmp(&other.epoch))
    }
}

impl PartialOrd for MeshPriority {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

struct MeshJob {
    dim_id: u32,
    dim: String,
    pos: OctreeSectionPos,
    epoch: u64,
    priority: MeshPriority,
    section: OctreeSection,
    complete: bool,
    borders: NeighborBorders,
    metas: Arc<MetaTable>,
}

impl PartialEq for MeshJob {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority
    }
}

impl Eq for MeshJob {}

impl Ord for MeshJob {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.priority.cmp(&other.priority)
    }
}

impl PartialOrd for MeshJob {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Default)]
struct DispatchedMeshes {
    empty_submissions: Vec<(SectionKey, BuiltSection)>,
    jobs: Vec<MeshJob>,
}

type MeshDone = (String, OctreeSectionPos, u64, BuiltSection);

impl MeshJob {
    fn build(self) -> MeshDone {
        let quads = mesh_octree_section(&self.section, &self.borders, &*self.metas);
        if mesh_oracle_on() {
            let reference = crate::mesh::mesh_octree_section_reference(
                &self.section,
                &self.borders,
                &*self.metas,
            );
            if reference.opaque != quads.opaque || reference.translucent != quads.translucent {
                log::warn!(
                    "ds-mesh-oracle mismatch at {:?}: opaque {} vs reference {}, translucent {} vs {}",
                    self.section.pos,
                    quads.opaque.len(),
                    reference.opaque.len(),
                    quads.translucent.len(),
                    reference.translucent.len(),
                );
            }
        }
        (
            self.dim,
            self.pos,
            self.epoch,
            BuiltSection::from_mesh(&quads, self.complete),
        )
    }
}

struct MeshWorker {
    queue: Arc<(
        Mutex<std::collections::BinaryHeap<MeshJob>>,
        std::sync::Condvar,
    )>,
    dim_ids: Mutex<HashMap<String, u32>>,
    /// Latest queued epoch per `(dim_id, pos)` so workers skip cancelled/superseded jobs before
    /// spending CPU meshing them, pruned on completion to keep memory bounded.
    latest_epoch: Arc<Mutex<HashMap<(u32, OctreeSectionPos), u64>>>,
    done: Arc<Mutex<Vec<MeshDone>>>,
    stop: Arc<std::sync::atomic::AtomicBool>,
}

impl MeshWorker {
    fn new() -> Self {
        let queue = Arc::new((
            Mutex::new(std::collections::BinaryHeap::<MeshJob>::new()),
            std::sync::Condvar::new(),
        ));
        let latest_epoch = Arc::new(Mutex::new(HashMap::<(u32, OctreeSectionPos), u64>::new()));
        let done = Arc::new(Mutex::new(Vec::<MeshDone>::new()));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let threads = mesher_threads();
        for idx in 0..threads {
            let q_bg = Arc::clone(&queue);
            let e_bg = Arc::clone(&latest_epoch);
            let d_bg = Arc::clone(&done);
            let s_bg = Arc::clone(&stop);
            let _ = std::thread::Builder::new()
                .name(format!("ds-mesher-{idx}"))
                .spawn(move || {
                    // Bursts after a /tp would otherwise slow the game's own threads.
                    crate::gen_worker::lower_current_thread_priority();
                    loop {
                        let job = {
                            let (lock, cv) = &*q_bg;
                            let mut q = lock.lock().unwrap();
                            while q.is_empty() && !s_bg.load(std::sync::atomic::Ordering::Acquire) {
                                q = cv.wait(q).unwrap();
                            }
                            if s_bg.load(std::sync::atomic::Ordering::Acquire) {
                                return;
                            }
                            q.pop().unwrap()
                        };
                        let key = (job.dim_id, job.pos);
                        let current = e_bg.lock().unwrap().get(&key).copied();
                        if current != Some(job.epoch) {
                            continue;
                        }
                        let epoch = job.epoch;
                        let built_at = Instant::now();
                        let done = job.build();
                        crate::frame_log::count(
                            crate::frame_log::Ctr::MesherBusyUs,
                            built_at.elapsed().as_micros() as u64,
                        );
                        {
                            let mut map = e_bg.lock().unwrap();
                            if map.get(&key) == Some(&epoch) {
                                map.remove(&key);
                            }
                        }
                        d_bg.lock().unwrap().push(done);
                        // Wake the actor to collect it and top the queue up.
                        INGEST_ACTOR.with_queue(|q| q.mesh_refill = true);
                    }
                });
        }
        Self {
            queue,
            dim_ids: Mutex::new(HashMap::new()),
            latest_epoch,
            done,
            stop,
        }
    }

    fn dim_id(&self, dim: &str) -> u32 {
        let mut ids = self.dim_ids.lock().unwrap();
        if let Some(&id) = ids.get(dim) {
            return id;
        }
        let next = ids.len() as u32;
        ids.insert(dim.to_owned(), next);
        next
    }

    fn pending_len(&self) -> usize {
        self.queue.0.lock().unwrap().len()
    }

    fn push(&self, mut job: MeshJob) {
        let dim_id = self.dim_id(&job.dim);
        job.dim_id = dim_id;
        self.latest_epoch
            .lock()
            .unwrap()
            .insert((dim_id, job.pos), job.epoch);
        let (lock, cv) = &*self.queue;
        lock.lock().unwrap().push(job);
        cv.notify_one();
    }

    fn clear_dim(&self, dim: &str) {
        if let Some(&dim_id) = self.dim_ids.lock().unwrap().get(dim) {
            self.latest_epoch
                .lock()
                .unwrap()
                .retain(|&(d, _), _| d != dim_id);
        }
        self.queue.0.lock().unwrap().retain(|j| j.dim != dim);
        self.done.lock().unwrap().retain(|(d, _, _, _)| d != dim);
    }

    fn clear_all(&self) {
        self.latest_epoch.lock().unwrap().clear();
        self.queue.0.lock().unwrap().clear();
        self.done.lock().unwrap().clear();
    }

    fn drain_done(&self) -> Vec<MeshDone> {
        std::mem::take(&mut *self.done.lock().unwrap())
    }
}

impl Drop for MeshWorker {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        self.queue.1.notify_all();
    }
}

static MESH_WORKER: LazyLock<MeshWorker> = LazyLock::new(MeshWorker::new);

#[derive(Default)]
struct Pipeline {
    stores: HashMap<String, OctreeIngestStore>,
    #[cfg(test)]
    mapper: BlockIdMap,
    meta_snapshot: Arc<MetaTable>,
    #[cfg(test)]
    baked: usize,
    #[cfg(test)]
    uploaded_biomes: Option<(String, usize)>,
    #[cfg(test)]
    models_dirty: bool,
    /// Sections waiting to mesh, per dimension (bucket queue, deduplicated).
    dirty: HashMap<String, crate::mesh_queue::MeshQueue>,
    /// Per section, a hash of each face's border layer as of its last `queue` (fix 2): a
    /// neighbour is re-meshed only when the face it touches changed.
    face_sigs: HashMap<String, HashMap<OctreeSectionPos, [u64; 6]>>,
    /// Latest eviction camera and per-detail eviction distances per dimension: a queued mesh
    /// entry beyond them has left the desired set and is dropped at pop.
    evict_limit: HashMap<String, ([f64; 3], [f64; 5])>,
    /// Sections dropped at pop for lying beyond `evict_limit`, until the next eviction request
    /// finds them back in range (queued again) or gone. The limit can be a request behind the
    /// camera (right after a `/tp`, sections of the new area meet the old camera's limit), and
    /// an unsaved section outlives it; dropped for good, either stayed unmeshed until written.
    parked: HashMap<String, HashSet<OctreeSectionPos>>,
    /// Monotonic epoch per `(dim, pos)` so stale off-thread mesh results are dropped before upload.
    next_epoch: u64,
    section_epoch: HashMap<(String, OctreeSectionPos), u64>,
    /// Sections meshed with border inputs, including empty results. Changes to adjacent
    /// sections can expose faces and invalidate a previously empty mesh.
    meshed: HashMap<String, HashSet<OctreeSectionPos>>,
    /// Sections changed since their last save.
    unsaved: HashMap<String, HashSet<OctreeSectionPos>>,
    #[cfg(test)]
    requested: HashMap<String, HashSet<OctreeSectionPos>>,
    /// Bounded RLE cache of sections evicted beyond render distance, restored coarsest-first.
    kept: HashMap<String, crate::kept::KeptSections>,
}

/// Short-locked palette table shared between server tick (new-entry inserts only) and client tick
/// (reading new entries to bake). Never held across octree ingest, propagation, or meshing.
static MAPPER: LazyLock<Mutex<BlockIdMap>> = LazyLock::new(Default::default);

/// Client-only model baking state. Touched exclusively on the client main thread (zero contention
/// with the server thread or ingest actor).
#[derive(Default)]
struct ClientModelState {
    models: BakedModelTable,
    meta_snapshot: Arc<MetaTable>,
    baked: usize,
    uploaded_biomes: Option<(String, usize)>,
    models_dirty: bool,
    /// The face atlas and model words of the first `encoded` models, kept so new models only
    /// append to them (`atlas` empty until the first encode).
    atlas: Vec<u8>,
    words: Vec<u32>,
    encoded: usize,
    /// The next table upload must be whole: a new arena, or nothing uploaded since a clear.
    full_upload: bool,
}

static CLIENT_MODELS: LazyLock<Mutex<ClientModelState>> = LazyLock::new(Default::default);

/// Compact per-dimension status snapshot published by the ingest actor after each batch so
/// `/ds status`, `client_tick`, and `pick_distant_target` never block on octree work.
#[derive(Clone, Default)]
struct DimStatus {
    by_detail: [usize; 5],
    kept: usize,
    y_bounds: Option<(i32, i32)>,
    coverage: Arc<CoverageSnapshot>,
    present_sections: Arc<HashSet<OctreeSectionPos>>,
}

static STATUS: LazyLock<Mutex<HashMap<String, DimStatus>>> = LazyLock::new(Default::default);

/// Disk-request deduplication set owned by the server tick (cleared on dimension/world unload and
/// on actor eviction) so `request_stored_sections_for_leaves` never blocks on the ingest actor.
static REQUESTED_DISK: LazyLock<Mutex<HashMap<String, HashSet<OctreeSectionPos>>>> =
    LazyLock::new(Default::default);

/// Ready-to-write octree sections produced by the ingest actor for `flush_saves` to hand to
/// `LodIoWorker` without blocking the server tick.
struct ReadySave {
    dim: String,
    section: OctreeSection,
    mapping: OctreeMapping,
    complete: bool,
}

static READY_SAVES: LazyLock<Mutex<VecDeque<ReadySave>>> = LazyLock::new(Default::default);
/// Distant targets already enqueued on `INGEST_ACTOR` whose coverage has not yet been published
/// into `STATUS`. `pick_distant_target` treats them as in-flight so it never schedules duplicates.
static PENDING_DISTANT: LazyLock<Mutex<HashMap<String, HashSet<SectionPos>>>> =
    LazyLock::new(Default::default);

static INGEST_QUEUE_DEPTH: AtomicUsize = AtomicUsize::new(0);
static INGEST_BUSY_PCT: AtomicU8 = AtomicU8::new(0);

/// Returns `(queued_commands, busy_percent_0_to_100)` for the background ingest actor.
pub fn ingest_actor_stats() -> (usize, u8) {
    (
        INGEST_QUEUE_DEPTH.load(Ordering::Relaxed),
        INGEST_BUSY_PCT.load(Ordering::Relaxed),
    )
}

/// Error returned by [`barrier`] and [`flush_saves`] when the background `ds-ingest` actor has
/// panicked. Once panicked, ingest stays off for the remainder of the process (restart required)
/// so the bug surfaces clearly rather than silently respawning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActorFailed;

/// Returns `true` if the background ingest actor panicked and stopped accepting work for the
/// remainder of this process (a game/server restart is required to re-enable ingest).
/// Items waiting for the ingest actor (chunks, distant grids, control).
pub fn ingest_backlog() -> usize {
    INGEST_QUEUE_DEPTH.load(Ordering::Relaxed)
}

pub fn ingest_actor_failed() -> bool {
    INGEST_ACTOR.is_dead()
}

/// World and per-dimension epochs bumped on `clear_all` / `clear_dimension`. Every queued item
/// carries the `(world, dim)` epoch captured at enqueue time so stale work across a world or
/// dimension reload is dropped by epoch mismatch rather than relying on arrival order.
#[derive(Default)]
struct EpochState {
    world: u64,
    dims: HashMap<String, u64>,
}

static EPOCHS: LazyLock<Mutex<EpochState>> = LazyLock::new(Default::default);

fn current_epoch(dim: &str) -> (u64, u64) {
    let g = EPOCHS.lock().unwrap_or_else(|e| e.into_inner());
    (g.world, g.dims.get(dim).copied().unwrap_or(0))
}

fn is_epoch_current(dim: &str, epoch: (u64, u64)) -> bool {
    let g = EPOCHS.lock().unwrap_or_else(|e| e.into_inner());
    g.world == epoch.0 && g.dims.get(dim).copied().unwrap_or(0) == epoch.1
}

fn bump_dim_epoch(dim: &str) -> (u64, u64) {
    let mut g = EPOCHS.lock().unwrap_or_else(|e| e.into_inner());
    let next = {
        let entry = g.dims.entry(dim.to_owned()).or_insert(0);
        *entry = entry.wrapping_add(1);
        *entry
    };
    (g.world, next)
}

fn bump_world_epoch() -> u64 {
    let mut g = EPOCHS.lock().unwrap_or_else(|e| e.into_inner());
    g.world = g.world.wrapping_add(1);
    g.dims.clear();
    g.world
}

#[derive(Clone)]
struct QueuedChunk {
    epoch: (u64, u64),
    dim: String,
    chunk: [i32; 2],
    snapshot: ChunkSnapshot,
    source: SnapshotSource,
    blocks: HashMap<BlockState, u32>,
    biomes: HashMap<String, u16>,
    /// Loaded chunks: this snapshot's number in `LOADED_PREV` (0 for other sources) and, for a
    /// re-ingest, the earlier snapshot's number with the sections changed since it.
    seq: u64,
    delta: Option<(u64, Vec<bool>)>,
}

struct QueuedDistant {
    epoch: (u64, u64),
    dim: String,
    pos: SectionPos,
    cells: Vec<(usize, usize)>,
    grid: Option<Arc<ColumnGrid>>,
    grid_cell_origin: (usize, usize),
    block_ids: Vec<u32>,
    biome_ids: Vec<u16>,
    /// Per grid biome: the stand-in canopy and its leaf block id (`canopy.rs`).
    canopy: Vec<Option<(crate::canopy::CanopyKind, u32)>>,
    water_block: u32,
    outcome: GenOutcome,
}

struct EvictReq {
    epoch: (u64, u64),
    cam: [f64; 3],
    /// Per-detail active radii `[d0..=d4]` (blocks) matching the quadtree split rings.
    active_radii: [f64; 5],
    rd_chunks: u32,
}

/// Eviction radius per detail: the planner keeps a detail-`d` leaf while its *parent's* nearest
/// edge is inside the split distance (`lod.rs` `collect_leaf_nodes`), so the leaf's far stacks
/// reach up to a parent diagonal beyond it. Evicting at the old `+ 128` margin dropped those
/// stacks while the leaf was still wanted, and the planner regenerated it in a loop (≈90 % of
/// coarse jobs, even with the camera still).
fn evict_radii_from_active(active_radii: [f64; 5]) -> [f64; 5] {
    let hyst = crate::lod::SPLIT_HYSTERESIS_NUM / crate::lod::SPLIT_HYSTERESIS_DEN;
    std::array::from_fn(|d| {
        let parent_span = f64::from((crate::lod::SECTION_SIZE as u32 * 2) << d);
        active_radii[d] * hyst + parent_span * std::f64::consts::SQRT_2
    })
}

#[derive(Clone)]
struct MeshDispatchReq {
    epoch: (u64, u64),
    camera: [f64; 3],
    meta_snapshot: Arc<MetaTable>,
}

struct SyncSectionReq {
    epoch: (u64, u64),
    dim: String,
    section: OctreeSection,
}

enum ControlCmd {
    ClearDim(String),
    ClearAll,
    /// A loaded chunk unloaded: drop its re-ingest memo.
    ForgetLoaded(String, [i32; 2]),
    SetYBounds(String, (i32, i32)),
    InvalidateCoarse(String, SectionPos),
    RequeueDim(String),
    ForgetGpuResidency(String),
    ResetArenaState,
    QueueAll,
    AdoptLoaded(Vec<((u64, u64), String, OctreeSection, bool)>),
    SyncSection(SyncSectionReq),
    /// A section drawn from a server's BlueMap: stored only where nothing else is
    /// (`OctreeIngestStore::put_bluemap_section`).
    BlueMapSection(SyncSectionReq),
    SyncLost(String, OctreeSectionPos),
    /// Non-blocking incremental save drain during ticks.
    DrainSavesBudget(usize),
    QueryTimestamp(
        String,
        OctreeSectionPos,
        Arc<(Mutex<Option<Option<i64>>>, Condvar)>,
    ),
    QueryDto(
        String,
        OctreeSectionPos,
        Arc<(Mutex<Option<Option<OctreeSectionDto>>>, Condvar)>,
    ),
    /// A player's section request, answered into [`SERVED`] without anyone waiting: the section
    /// if it is newer than the client's timestamp. `(dim, pos, client timestamp, token)`.
    ServeSection(String, OctreeSectionPos, Option<i64>, u64),
    /// `/ds handoff`: the actor-side state of each position.
    QueryStates(
        String,
        Vec<OctreeSectionPos>,
        Arc<(Mutex<Option<Vec<&'static str>>>, Condvar)>,
    ),
    #[cfg(test)]
    TestPanic,
}

/// Commands that must run only after queued work ahead of them has been processed.
/// `DrainSavesAll` and `Barrier` are stamped with `up_to_seq` so they complete as soon as all
/// items with `seq <= up_to_seq` finish, even if another thread keeps pushing newer work.
enum DrainCmd {
    DrainSavesAll {
        up_to_seq: u64,
    },
    Barrier {
        up_to_seq: u64,
        done: Arc<(Mutex<bool>, Condvar)>,
    },
    Shutdown,
}

fn source_rank(source: SnapshotSource) -> u8 {
    match source {
        SnapshotSource::Distant => 0,
        SnapshotSource::Saved => 1,
        SnapshotSource::Loaded => 2,
    }
}

/// Coalescing queue shared between server/client ticks (microsecond O(1) push) and the single-owner
/// background ingest actor. Newer writes for the same chunk or section replace earlier queued
/// ones in O(1); `Evict` records per-detail bounds in O(1) and filters lazily on pop; `ClearDim`
/// drops queued work for that dimension. `drain_control` (`DrainSavesAll`, `Barrier`, `Shutdown`)
/// is sequence-stamped so barriers are bounded to work queued before them.
#[derive(Default)]
struct IngestQueue {
    next_seq: u64,
    control: VecDeque<(u64, ControlCmd)>,
    drain_control: VecDeque<DrainCmd>,
    chunk_order: VecDeque<(String, [i32; 2])>,
    chunk_map: HashMap<(String, [i32; 2]), (u64, QueuedChunk)>,
    distant_order: VecDeque<(String, SectionPos)>,
    distant_map: HashMap<(String, SectionPos), (u64, QueuedDistant)>,
    evicts: HashMap<String, (u64, EvictReq)>,
    /// Active `(cam_x, cam_z, max_sq_by_detail)` eviction bounds per dim for O(1) lazy filtering
    /// of queued chunks and distant grids on pop (zero O(n) scans under the queue lock).
    evict_bounds: HashMap<String, (f64, f64, [f64; 5])>,
    mesh_dispatches: HashMap<String, MeshDispatchReq>,
    /// A mesher finished a job: collect it and top the mesher queue up from the last request.
    mesh_refill: bool,
}

impl IngestQueue {
    fn alloc_seq(&mut self) -> u64 {
        self.next_seq = self.next_seq.wrapping_add(1);
        self.next_seq
    }

    fn push_control(&mut self, cmd: ControlCmd) {
        let seq = self.alloc_seq();
        self.control.push_back((seq, cmd));
    }

    fn len(&self) -> usize {
        self.control.len()
            + self.drain_control.len()
            + self.chunk_map.len()
            + self.distant_map.len()
            + self.evicts.len()
            + self.mesh_dispatches.len()
            + usize::from(self.mesh_refill)
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn has_pending_work(&self) -> bool {
        !self.control.is_empty()
            || !self.chunk_map.is_empty()
            || !self.distant_map.is_empty()
            || !self.evicts.is_empty()
    }

    /// True if any control, chunk, distant, or evict item with `seq <= up_to_seq` is still queued.
    fn has_work_up_to(&self, up_to_seq: u64) -> bool {
        self.control.iter().any(|(s, _)| *s <= up_to_seq)
            || self.chunk_map.values().any(|(s, _)| *s <= up_to_seq)
            || self.distant_map.values().any(|(s, _)| *s <= up_to_seq)
            || self.evicts.values().any(|(s, _)| *s <= up_to_seq)
    }

    fn push_chunk(&mut self, item: QueuedChunk) {
        let seq = self.alloc_seq();
        let key = (item.dim.clone(), item.chunk);
        match self.chunk_map.entry(key.clone()) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                if item.epoch != e.get().1.epoch
                    || source_rank(item.source) >= source_rank(e.get().1.source)
                {
                    let mut item = item;
                    coalesce_loaded(&mut item, &e.get().1);
                    e.insert((seq, item));
                }
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert((seq, item));
                self.chunk_order.push_back(key);
            }
        }
    }

    fn push_distant(&mut self, item: QueuedDistant) {
        let seq = self.alloc_seq();
        let key = (item.dim.clone(), item.pos);
        if self.distant_map.insert(key.clone(), (seq, item)).is_none() {
            self.distant_order.push_back(key);
        }
    }

    fn pop_chunk(&mut self) -> Option<QueuedChunk> {
        while let Some(key) = self.chunk_order.pop_front() {
            if let Some((_, item)) = self.chunk_map.remove(&key) {
                if let Some(&(cx, cz, max_sq)) = self.evict_bounds.get(&item.dim) {
                    let bx = (item.chunk[0] * 16 + 8) as f64;
                    let bz = (item.chunk[1] * 16 + 8) as f64;
                    let dx = bx - cx;
                    let dz = bz - cz;
                    if dx * dx + dz * dz > max_sq[0] {
                        crate::frame_log::count(crate::frame_log::Ctr::OctDropped, 1);
                        continue;
                    }
                }
                return Some(item);
            }
        }
        None
    }

    /// Pop the next in-range distant grid, collecting any out-of-range items lazily dropped by
    /// `evict_bounds` into `dropped` so the caller clears `PENDING_DISTANT`.
    fn pop_distant(&mut self, dropped: &mut Vec<(String, SectionPos)>) -> Option<QueuedDistant> {
        while let Some(key) = self.distant_order.pop_front() {
            if let Some((_, item)) = self.distant_map.remove(&key) {
                if let Some(&(cx, cz, max_sq)) = self.evict_bounds.get(&item.dim) {
                    let (bx, bz) = item.pos.block_center();
                    let dx = bx - cx;
                    let dz = bz - cz;
                    if dx * dx + dz * dz > max_sq[(item.pos.detail as usize).min(4)] {
                        dropped.push((item.dim, item.pos));
                        continue;
                    }
                }
                return Some(item);
            }
        }
        None
    }

    /// Coalesce an eviction request for `dim` in O(1) under the queue lock. Out-of-range queued
    /// chunks and distant grids are lazily dropped on pop via `evict_bounds` (and dropped distant
    /// positions clear `PENDING_DISTANT` when popped by the actor).
    fn push_evict(&mut self, dim: String, req: EvictReq) {
        let seq = self.alloc_seq();
        let evict_dists = evict_radii_from_active(req.active_radii);
        let max_sq = evict_dists.map(|d| d * d);
        let (cx, cz) = (req.cam[0], req.cam[2]);
        self.evict_bounds.insert(dim.clone(), (cx, cz, max_sq));
        self.evicts.insert(dim, (seq, req));
    }

    fn push_clear_dim(&mut self, dim: String) {
        self.chunk_map.retain(|(d, _), _| d != &dim);
        self.distant_map.retain(|(d, _), _| d != &dim);
        self.evicts.remove(&dim);
        self.evict_bounds.remove(&dim);
        self.mesh_dispatches.remove(&dim);
        self.push_control(ControlCmd::ClearDim(dim));
    }

    fn push_clear_all(&mut self) {
        self.chunk_order.clear();
        self.chunk_map.clear();
        self.distant_order.clear();
        self.distant_map.clear();
        self.evicts.clear();
        self.evict_bounds.clear();
        self.mesh_dispatches.clear();
        self.push_control(ControlCmd::ClearAll);
    }

    /// Wake every waiter (`Barrier`, `QueryTimestamp`, `QueryDto`) when the actor exits
    /// unexpectedly so callers never hang on a dead thread.
    fn wake_all_waiters(&mut self) {
        for (_, cmd) in self.control.drain(..) {
            match cmd {
                ControlCmd::QueryTimestamp(_, _, reply) => {
                    let (lock, cv) = &*reply;
                    *lock.lock().unwrap_or_else(|e| e.into_inner()) = Some(None);
                    cv.notify_all();
                }
                ControlCmd::QueryDto(_, _, reply) => {
                    let (lock, cv) = &*reply;
                    *lock.lock().unwrap_or_else(|e| e.into_inner()) = Some(None);
                    cv.notify_all();
                }
                ControlCmd::QueryStates(_, _, reply) => {
                    let (lock, cv) = &*reply;
                    *lock.lock().unwrap_or_else(|e| e.into_inner()) = Some(Vec::new());
                    cv.notify_all();
                }
                ControlCmd::ServeSection(_, _, _, token) => {
                    SERVED.lock().unwrap_or_else(|e| e.into_inner()).push((token, None));
                }
                _ => {}
            }
        }
        for cmd in self.drain_control.drain(..) {
            if let DrainCmd::Barrier { done, .. } = cmd {
                let (lock, cv) = &*done;
                *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                cv.notify_all();
            }
        }
    }
}

struct IngestActor {
    queue: Arc<(Mutex<IngestQueue>, Condvar)>,
    dead: Arc<AtomicBool>,
    handle: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl IngestActor {
    fn new() -> Self {
        Self {
            queue: Arc::new((Mutex::new(IngestQueue::default()), Condvar::new())),
            dead: Arc::new(AtomicBool::new(false)),
            handle: Mutex::new(None),
        }
    }

    fn is_dead(&self) -> bool {
        self.dead.load(Ordering::Acquire)
    }

    /// Spawn the actor thread if not yet started. Returns `false` if the actor previously
    /// panicked (vanilla does not respawn failed workers: the failure stays surfaced).
    fn ensure_started(&self) -> bool {
        if self.is_dead() {
            return false;
        }
        let mut guard = self.handle.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = guard.as_ref() {
            if !h.is_finished() && !self.is_dead() {
                return true;
            }
            let finished = guard.take().unwrap();
            if finished.join().is_err() {
                self.dead.store(true, Ordering::Release);
            }
            return !self.is_dead();
        }
        let q = Arc::clone(&self.queue);
        let dead = Arc::clone(&self.dead);
        let handle = std::thread::Builder::new()
            .name("ds-ingest".into())
            .spawn(move || {
                crate::gen_worker::lower_current_thread_priority();
                ingest_actor_loop(q, dead)
            })
            .expect("spawn ds-ingest actor");
        *guard = Some(handle);
        true
    }

    fn with_queue<R: Default>(&self, f: impl FnOnce(&mut IngestQueue) -> R) -> R {
        if !self.ensure_started() {
            return R::default();
        }
        let (lock, cv) = &*self.queue;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        let res = f(&mut q);
        INGEST_QUEUE_DEPTH.store(q.len(), Ordering::Relaxed);
        cv.notify_one();
        res
    }

    /// Wait until all queued chunk, distant, and evict work with `seq <= barrier_seq` has
    /// completed, even if another thread continues pushing newer work. Returns `Err(ActorFailed)`
    /// if the actor thread has panicked (never hangs or reports false success).
    fn barrier(&self) -> Result<(), ActorFailed> {
        if self.is_dead() {
            return Err(ActorFailed);
        }
        {
            let guard = self.handle.lock().unwrap_or_else(|e| e.into_inner());
            let Some(h) = guard.as_ref() else {
                return Ok(());
            };
            if h.is_finished() {
                return if self.is_dead() {
                    Err(ActorFailed)
                } else {
                    Ok(())
                };
            }
        }
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        {
            let (lock, cv) = &*self.queue;
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            if self.is_dead() {
                return Err(ActorFailed);
            }
            let up_to_seq = q.next_seq;
            q.drain_control.push_back(DrainCmd::Barrier {
                up_to_seq,
                done: Arc::clone(&done),
            });
            INGEST_QUEUE_DEPTH.store(q.len(), Ordering::Relaxed);
            cv.notify_one();
        }
        let (lock, cv) = &*done;
        let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !*finished && !self.is_dead() {
            let (next, _) = cv
                .wait_timeout(finished, Duration::from_millis(25))
                .unwrap_or_else(|e| e.into_inner());
            finished = next;
        }
        if self.is_dead() {
            Err(ActorFailed)
        } else {
            Ok(())
        }
    }

    /// Drain all queued work and join the actor thread with no timeout (matching vanilla worker
    /// shutdown). Logs once if the actor thread exited via panic.
    fn shutdown_and_join(&self) {
        let handle = self.handle.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(handle) = handle else {
            return;
        };
        if !handle.is_finished() && !self.is_dead() {
            let (lock, cv) = &*self.queue;
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            q.drain_control.push_back(DrainCmd::Shutdown);
            INGEST_QUEUE_DEPTH.store(q.len(), Ordering::Relaxed);
            cv.notify_one();
        }
        if handle.join().is_err() {
            self.dead.store(true, Ordering::Release);
        }
        INGEST_QUEUE_DEPTH.store(0, Ordering::Relaxed);
        INGEST_BUSY_PCT.store(0, Ordering::Relaxed);
    }
}

static INGEST_ACTOR: LazyLock<IngestActor> = LazyLock::new(IngestActor::new);

/// Drain all pending ingest work queued before this call (used by world close / shutdown and
/// tests). Returns `Err(ActorFailed)` if the ingest actor panicked.
pub fn barrier() -> Result<(), ActorFailed> {
    INGEST_ACTOR.barrier()
}

/// Drain all pending ingest work and join the background ingest actor with no timeout.
pub fn shutdown_and_join() {
    INGEST_ACTOR.shutdown_and_join();
}

/// Incrementally update `STATUS[dim]` for `added` and `removed` positions. Rebuilds
/// `CoverageSnapshot` only when `refresh_coverage` is `true` (throttled per batch, always flushed
/// before a barrier) so bursts do not copy the coverage table on every batch.
fn publish_dim_status_delta(
    p: &mut Pipeline,
    dim: &str,
    added: &[OctreeSectionPos],
    removed: &[OctreeSectionPos],
    refresh_coverage: bool,
) {
    let Some(store) = p.stores.get_mut(dim) else {
        STATUS.lock().unwrap_or_else(|e| e.into_inner()).remove(dim);
        return;
    };
    let y_bounds = store.y_bounds();
    let coverage = refresh_coverage.then(|| store.coverage_snapshot());
    let kept = p.kept.get(dim).map_or(0, crate::kept::KeptSections::len);

    let mut map = STATUS.lock().unwrap_or_else(|e| e.into_inner());
    let entry = map.entry(dim.to_owned()).or_default();
    entry.kept = kept;
    entry.y_bounds = y_bounds;
    if let Some(cov) = coverage {
        entry.coverage = cov;
    }

    if !added.is_empty() || !removed.is_empty() {
        let mut need_mut = false;
        for &pos in added {
            if !entry.present_sections.contains(&pos) {
                need_mut = true;
                break;
            }
        }
        if !need_mut {
            for &pos in removed {
                if entry.present_sections.contains(&pos) {
                    need_mut = true;
                    break;
                }
            }
        }
        if need_mut {
            let present = Arc::make_mut(&mut entry.present_sections);
            for &pos in added {
                if present.insert(pos) {
                    entry.by_detail[(pos.detail as usize).min(4)] += 1;
                }
            }
            for &pos in removed {
                if present.remove(&pos) {
                    let slot = &mut entry.by_detail[(pos.detail as usize).min(4)];
                    *slot = slot.saturating_sub(1);
                }
            }
        }
    }
}

fn drain_actor_saves(p: &mut Pipeline, limit: usize) {
    let mut out = Vec::new();
    let mut queued = 0usize;
    for (dim, set) in p.unsaved.iter_mut() {
        let Some(store) = p.stores.get(dim) else {
            set.clear();
            continue;
        };
        while queued < limit {
            let Some(&pos) = set.iter().next() else { break };
            set.remove(&pos);
            let complete = store.is_section_complete(pos);
            let (section, mapping) = match store.section(pos) {
                Some(section) => {
                    // Scan the section before taking MAPPER: the server thread maps new chunks
                    // under the same lock.
                    let used = section.used_voxels();
                    let mapping = MAPPER
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .mapping_of_voxels(&used)
                        .1;
                    (section.clone(), mapping)
                }
                None if complete => (OctreeSection::new(pos), OctreeMapping::default()),
                None => continue,
            };
            out.push(ReadySave {
                dim: dim.clone(),
                section,
                mapping,
                complete,
            });
            queued += 1;
        }
        if queued >= limit {
            break;
        }
    }
    if !out.is_empty() {
        READY_SAVES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(out);
    }
}

/// Face signature of a section that isn't stored.
const ABSENT_FACE: u64 = u64::MAX;

/// Hash of each face's border layer: for `face`, the layer the neighbour across `face` reads
/// (`NeighborBorders::extract_slab(section, face.opposite())`). O(6 N^2).
fn face_signatures(section: &crate::octree::OctreeSection) -> [u64; 6] {
    let mut out = [0u64; 6];
    for face in Face::ALL {
        let slab = crate::octree::NeighborBorders::extract_slab(section, face.opposite());
        const K: u64 = 0x517c_c1b7_2722_0a95;
        // Four interleaved chains, so the multiplies overlap (signatures are only compared
        // with each other within a session).
        let mut lanes: [u64; 4] = [
            0xcbf2_9ce4_8422_2325,
            0x9e37_79b9_7f4a_7c15,
            0xc2b2_ae3d_27d4_eb4f,
            0x1656_67b1_9e37_79f9,
        ];
        for quad in slab.chunks_exact(4) {
            for (lane, v) in lanes.iter_mut().zip(quad) {
                *lane = (lane.rotate_left(5) ^ v.to_bits()).wrapping_mul(K);
            }
        }
        let h = lanes
            .iter()
            .fold(0u64, |h, &lane| (h.rotate_left(5) ^ lane).wrapping_mul(K));
        out[face as usize] = if h == ABSENT_FACE { h - 1 } else { h };
    }
    out
}

fn propagate_with_opacities(
    p: &mut Pipeline,
    dim: &str,
    opacities: &[u8],
) -> Vec<OctreeSectionPos> {
    let Some(store) = p.stores.get_mut(dim) else {
        return Vec::new();
    };
    let touched = store.propagate_dirty(&|id| opacity_from_table(opacities, id));
    p.unsaved
        .entry(dim.to_owned())
        .or_default()
        .extend(touched.iter().copied());
    p.queue(dim, touched.iter().copied());
    touched
}

/// Ensures that if the actor thread unwinds via a panic, `dead` is marked and every waiter in the
/// queue is woken so `barrier()` / `PipelineSource` never hang.
struct ActorExitGuard {
    queue: Arc<(Mutex<IngestQueue>, Condvar)>,
    dead: Arc<AtomicBool>,
    clean_shutdown: bool,
}

impl Drop for ActorExitGuard {
    fn drop(&mut self) {
        if !self.clean_shutdown {
            eprintln!("[distantsunrises] ds-ingest actor panicked; stopping ingest");
            self.dead.store(true, Ordering::Release);
            let (lock, _) = &*self.queue;
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            q.wake_all_waiters();
            INGEST_QUEUE_DEPTH.store(0, Ordering::Relaxed);
            INGEST_BUSY_PCT.store(0, Ordering::Relaxed);
        }
    }
}

fn ingest_actor_loop(queue: Arc<(Mutex<IngestQueue>, Condvar)>, dead: Arc<AtomicBool>) {
    const CHUNK_BURST: usize = 32;
    const DISTANT_BURST: usize = 16;
    const EVICT_PER_TICK: usize = 64;
    const BRING_BACK_PER_TICK: usize = 16;
    const BRING_BACK_BACKLOG_CAP: usize = 32;

    let mut exit_guard = ActorExitGuard {
        queue: Arc::clone(&queue),
        dead,
        clean_shutdown: false,
    };

    let mut p = Pipeline::default();
    let mut window_start = Instant::now();
    let mut busy_ns: u128 = 0;
    let mut coverage_dirty: HashSet<String> = HashSet::new();
    let mut last_coverage_publish = Instant::now();
    // The latest client mesh request, reused when a mesher finishes a job between requests.
    let mut last_mesh_req: Option<(String, MeshDispatchReq)> = None;
    const COVERAGE_PUBLISH_INTERVAL: Duration = Duration::from_millis(50);

    loop {
        // Whether sections wait to mesh while the meshers have free slots. Computed before the
        // queue lock so no new lock order is introduced. Such a pass dispatches with the last
        // request, so mesh throughput no longer depends on a request or a refill happening to be
        // queued when the actor comes round (busy runs dispatched ~3 times/s with meshers idle).
        let mesh_work_waiting = last_mesh_req.is_some()
            && p.dirty.values().any(|q| !q.is_empty())
            && MESH_WORKER.pending_len() < max_pending_mesh_jobs();
        // Pop one fair round-robin slice: immediate control first; then up to 1 evict, a burst of
        // chunks, a burst of distant grids, and 1 mesh dispatch (so evict/mesh never starve
        // ingest). `DrainCmd::Barrier` / `DrainSavesAll` fire as soon as all items with
        // `seq <= up_to_seq` have been processed, even while another thread keeps pushing.
        let (ctrl, evict, chunk_batch, distant_batch, dropped_distant, mesh_req, drain_cmd) = {
            let (lock, cv) = &*queue;
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            let mut counted_wait = false;
            while q.is_empty() {
                if !counted_wait {
                    counted_wait = true;
                    crate::frame_log::count(
                        crate::frame_log::Ctr::ActorWaitWithWork,
                        u64::from(mesh_work_waiting),
                    );
                }
                INGEST_QUEUE_DEPTH.store(0, Ordering::Relaxed);
                let elapsed = window_start.elapsed();
                if elapsed >= Duration::from_secs(1) {
                    let pct = ((busy_ns * 100) / elapsed.as_nanos().max(1)).min(100) as u8;
                    INGEST_BUSY_PCT.store(pct, Ordering::Relaxed);
                    window_start = Instant::now();
                    busy_ns = 0;
                }
                let wait_at = Instant::now();
                q = cv.wait(q).unwrap_or_else(|e| e.into_inner());
                crate::frame_log::count(
                    crate::frame_log::Ctr::ActorWaitUs,
                    wait_at.elapsed().as_micros() as u64,
                );
            }
            let ctrl = q.control.pop_front().map(|(_, c)| c);
            let evict = if ctrl.is_none() {
                q.evicts
                    .keys()
                    .next()
                    .cloned()
                    .and_then(|k| q.evicts.remove(&k).map(|(_, v)| (k, v)))
            } else {
                None
            };
            let mut chunks = Vec::new();
            if ctrl.is_none() {
                while chunks.len() < CHUNK_BURST {
                    let Some(c) = q.pop_chunk() else { break };
                    chunks.push(c);
                }
            }
            let mut distant = Vec::new();
            let mut dropped_distant = Vec::new();
            if ctrl.is_none() {
                while distant.len() < DISTANT_BURST {
                    let Some(d) = q.pop_distant(&mut dropped_distant) else {
                        break;
                    };
                    distant.push(d);
                }
            }
            let mesh_req = if ctrl.is_none() {
                q.mesh_dispatches
                    .keys()
                    .next()
                    .cloned()
                    .and_then(|k| q.mesh_dispatches.remove(&k).map(|v| (k, v)))
            } else {
                None
            };
            let mesh_req =
                if mesh_req.is_none() && ctrl.is_none() && (q.mesh_refill || mesh_work_waiting) {
                    last_mesh_req.clone()
                } else {
                    mesh_req
                };
            if ctrl.is_none() {
                q.mesh_refill = false;
            }
            let drain_ready = match q.drain_control.front() {
                Some(DrainCmd::DrainSavesAll { up_to_seq })
                | Some(DrainCmd::Barrier { up_to_seq, .. }) => !q.has_work_up_to(*up_to_seq),
                Some(DrainCmd::Shutdown) => {
                    ctrl.is_none()
                        && evict.is_none()
                        && chunks.is_empty()
                        && distant.is_empty()
                        && !q.has_pending_work()
                }
                None => false,
            };
            let drain_cmd = if drain_ready {
                q.drain_control.pop_front()
            } else {
                None
            };
            INGEST_QUEUE_DEPTH.store(q.len(), Ordering::Relaxed);
            (
                ctrl,
                evict,
                chunks,
                distant,
                dropped_distant,
                mesh_req,
                drain_cmd,
            )
        };

        let work_start = Instant::now();
        if !dropped_distant.is_empty() {
            crate::frame_log::count(
                crate::frame_log::Ctr::DistantDropped,
                dropped_distant.len() as u64,
            );
            let mut pending = PENDING_DISTANT.lock().unwrap_or_else(|e| e.into_inner());
            for (dim, pos) in dropped_distant {
                if let Some(set) = pending.get_mut(&dim) {
                    set.remove(&pos);
                }
            }
        }

        if let Some(cmd) = ctrl {
            use crate::frame_log::Ctr;
            crate::frame_log::count(Ctr::CtrlCmds, 1);
            let _ctrl_timer = PhaseTimer::new(match &cmd {
                ControlCmd::DrainSavesBudget(_) => Ctr::CtrlSavesUs,
                ControlCmd::AdoptLoaded(_) => Ctr::CtrlAdoptUs,
                ControlCmd::InvalidateCoarse(..) => Ctr::CtrlInvalidateUs,
                _ => Ctr::CtrlOtherUs,
            });
            match cmd {
                ControlCmd::ClearDim(dim) => {
                    p.clear_dimension(&dim);
                    MESH_WORKER.clear_dim(&dim);
                    coverage_dirty.remove(&dim);
                    STATUS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&dim);
                    REQUESTED_DISK
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&dim);
                    READY_SAVES
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .retain(|s| s.dim != dim);
                    PENDING_DISTANT
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&dim);
                }
                ControlCmd::ForgetLoaded(dim, chunk) => {
                    if let Some(store) = p.stores.get_mut(&dim) {
                        store.forget_loaded_chunk(chunk);
                    }
                }
                ControlCmd::ClearAll => {
                    p.clear_all();
                    MESH_WORKER.clear_all();
                    coverage_dirty.clear();
                    STATUS.lock().unwrap_or_else(|e| e.into_inner()).clear();
                    REQUESTED_DISK
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clear();
                    READY_SAVES
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clear();
                    PENDING_DISTANT
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clear();
                }
                ControlCmd::SetYBounds(dim, bounds) => {
                    let store = p.stores.entry(dim.clone()).or_default();
                    if store.y_bounds().is_none() {
                        store.set_y_bounds(bounds);
                        let opacities = MAPPER
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .opacities_snapshot();
                        let touched = propagate_with_opacities(&mut p, &dim, &opacities);
                        publish_dim_status_delta(&mut p, &dim, &touched, &[], false);
                        coverage_dirty.insert(dim);
                    }
                }
                ControlCmd::InvalidateCoarse(dim, pos) => {
                    if let Some(store) = p.stores.get_mut(&dim) {
                        store.invalidate_coarse_target(pos);
                        publish_dim_status_delta(&mut p, &dim, &[], &[], true);
                    }
                }
                ControlCmd::RequeueDim(dim) => {
                    p.requeue_dimension(&dim);
                }
                ControlCmd::ForgetGpuResidency(dim) => {
                    p.forget_gpu_residency(&dim);
                    MESH_WORKER.clear_dim(&dim);
                }
                ControlCmd::ResetArenaState => {
                    p.reset_arena_state();
                }
                ControlCmd::QueueAll => {
                    p.queue_all();
                }
                ControlCmd::AdoptLoaded(entries) => {
                    let mut added_by_dim: HashMap<String, Vec<OctreeSectionPos>> = HashMap::new();
                    for (epoch, dim, section, complete) in entries {
                        if !is_epoch_current(&dim, epoch) {
                            continue;
                        }
                        let pos = section.pos;
                        let store = p.stores.entry(dim.clone()).or_default();
                        if store.adopt_section(section, complete) {
                            crate::frame_log::count(crate::frame_log::Ctr::AdoptedDisk, 1);
                            p.queue(&dim, [pos]);
                            added_by_dim.entry(dim).or_default().push(pos);
                        }
                    }
                    for (dim, added) in added_by_dim {
                        publish_dim_status_delta(&mut p, &dim, &added, &[], false);
                        coverage_dirty.insert(dim);
                    }
                }
                ControlCmd::SyncSection(SyncSectionReq {
                    epoch,
                    dim,
                    section,
                }) => {
                    if is_epoch_current(&dim, epoch) {
                        let pos = section.pos;
                        p.stores
                            .entry(dim.clone())
                            .or_default()
                            .replace_section(section);
                        p.queue(&dim, [pos]);
                        publish_dim_status_delta(&mut p, &dim, &[pos], &[], false);
                        coverage_dirty.insert(dim);
                    }
                }
                ControlCmd::BlueMapSection(SyncSectionReq {
                    epoch,
                    dim,
                    section,
                }) => {
                    let pos = section.pos;
                    if is_epoch_current(&dim, epoch)
                        && p.stores
                            .entry(dim.clone())
                            .or_default()
                            .put_bluemap_section(section)
                    {
                        p.queue(&dim, [pos]);
                        publish_dim_status_delta(&mut p, &dim, &[pos], &[], false);
                        coverage_dirty.insert(dim);
                    }
                }
                ControlCmd::SyncLost(dim, pos) => {
                    if let Some(r) = REQUESTED_DISK
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_mut(&dim)
                    {
                        r.remove(&pos);
                    }
                }
                ControlCmd::DrainSavesBudget(limit) => {
                    drain_actor_saves(&mut p, limit);
                }
                ControlCmd::QueryTimestamp(dim, pos, reply) => {
                    let ans = p
                        .stores
                        .get(&dim)
                        .and_then(|s| s.section(pos))
                        .map(|s| s.revision as i64);
                    let (lock, cv) = &*reply;
                    *lock.lock().unwrap_or_else(|e| e.into_inner()) = Some(ans);
                    cv.notify_one();
                }
                ControlCmd::QueryStates(dim, positions, reply) => {
                    let store = p.stores.get(&dim);
                    let queue = p.dirty.get(&dim);
                    let meshed = p.meshed.get(&dim);
                    let ans = positions
                        .iter()
                        .map(|&pos| {
                            let Some(store) = store else {
                                return "no store";
                            };
                            match store.section(pos) {
                                None if store.is_section_complete(pos) => {
                                    "complete, not stored (proven air)"
                                }
                                None => "not stored",
                                Some(_) if !store.is_section_complete(pos) => {
                                    "stored, not complete"
                                }
                                Some(_) if queue.is_some_and(|q| q.contains(&pos)) => {
                                    "complete, waiting to mesh"
                                }
                                Some(sec) if sec.is_empty() => "complete, empty",
                                Some(_) if meshed.is_some_and(|m| m.contains(&pos)) => {
                                    "complete, meshed (upload pending?)"
                                }
                                Some(_) => "complete, not queued or meshed",
                            }
                        })
                        .collect();
                    let (lock, cv) = &*reply;
                    *lock.lock().unwrap_or_else(|e| e.into_inner()) = Some(ans);
                    cv.notify_one();
                }
                ControlCmd::ServeSection(dim, pos, client_timestamp, token) => {
                    let section = p.stores.get(&dim).and_then(|s| s.section(pos));
                    let timestamp = section.map(|s| s.revision as i64);
                    let ans = if crate::network::octree_sync::is_up_to_date(timestamp, client_timestamp)
                    {
                        None
                    } else {
                        section.and_then(section_dto)
                    };
                    SERVED.lock().unwrap_or_else(|e| e.into_inner()).push((token, ans));
                }
                ControlCmd::QueryDto(dim, pos, reply) => {
                    let ans = p
                        .stores
                        .get(&dim)
                        .and_then(|s| s.section(pos))
                        .and_then(section_dto);
                    let (lock, cv) = &*reply;
                    *lock.lock().unwrap_or_else(|e| e.into_inner()) = Some(ans);
                    cv.notify_one();
                }
                #[cfg(test)]
                ControlCmd::TestPanic => {
                    panic!("intentional test panic in ds-ingest");
                }
            }
        }

        let evict_at = Instant::now();
        crate::frame_log::count(
            crate::frame_log::Ctr::ActorCtrlUs,
            (evict_at - work_start).as_micros() as u64,
        );
        if let Some((dim, req)) = evict
            && is_epoch_current(&dim, req.epoch)
        {
            let evict_dists = evict_radii_from_active(req.active_radii);
            p.evict_limit.insert(dim.clone(), (req.cam, evict_dists));
            p.unpark(&dim, req.cam, evict_dists);
            let mut retire_gpu = Vec::new();
            let mut added_back = Vec::new();
            let evicted = if let Some(store) = p.stores.get_mut(&dim) {
                let unsaved = p.unsaved.get(&dim);
                store.take_evictable_out_of_range(
                    req.cam[0],
                    req.cam[2],
                    evict_dists,
                    EVICT_PER_TICK,
                    |pos| unsaved.is_some_and(|u| u.contains(&pos)),
                )
            } else {
                Vec::new()
            };
            for (section, _) in &evicted {
                crate::frame_log::count(
                    if section.pos.detail == 0 {
                        crate::frame_log::Ctr::EvictD0
                    } else {
                        crate::frame_log::Ctr::EvictCoarse
                    },
                    1,
                );
            }
            if !evicted.is_empty() {
                let kept = p.kept.entry(dim.clone()).or_default();
                kept.fit_to_render_distance(req.rd_chunks);
                // Encode into `KeptSections` (RLE) with NO `REQUESTED_DISK` lock held.
                for (section, complete) in evicted {
                    let pos = section.pos;
                    kept.keep(&section, complete);
                    if let Some(m) = p.meshed.get_mut(&dim) {
                        m.remove(&pos);
                    }
                    if let Some(s) = p.face_sigs.get_mut(&dim) {
                        s.remove(&pos);
                    }
                    p.next_epoch = p.next_epoch.wrapping_add(1);
                    p.section_epoch.insert((dim.clone(), pos), p.next_epoch);
                    retire_gpu.push(pos);
                }
                // A full trim scans every kept entry: only when expiry is due or over budget.
                if kept.trim_due() || kept.over_budget() {
                    kept.trim();
                }
                let mut req_guard = REQUESTED_DISK.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(req_set) = req_guard.get_mut(&dim) {
                    for &pos in &retire_gpu {
                        req_set.remove(&pos);
                    }
                }
            } else if let Some(kept) = p.kept.get_mut(&dim) {
                kept.fit_to_render_distance(req.rd_chunks);
                if kept.trim_due() {
                    kept.trim();
                }
            }

            let mesh_pending = MESH_WORKER.pending_len();
            let kept_len = p.kept.get(&dim).map_or(0, |k| k.len());
            crate::frame_log::gauge(crate::frame_log::Gauge::MeshPending, mesh_pending as u64);
            crate::frame_log::gauge(crate::frame_log::Gauge::KeptSections, kept_len as u64);
            crate::frame_log::gauge(
                crate::frame_log::Gauge::MeshDirty,
                p.dirty.values().map(|q| q.len()).sum::<usize>() as u64,
            );
            crate::frame_log::gauge(
                crate::frame_log::Gauge::IngestQueue,
                INGEST_QUEUE_DEPTH.load(Ordering::Relaxed) as u64,
            );
            if mesh_pending > BRING_BACK_BACKLOG_CAP && kept_len > 0 {
                crate::frame_log::count(crate::frame_log::Ctr::BringBackBlocked, 1);
            }
            if mesh_pending <= BRING_BACK_BACKLOG_CAP
                && let Some(kept) = p.kept.get_mut(&dim)
            {
                let returning = kept.take_coarsest_in_range(
                    req.cam[0],
                    req.cam[2],
                    req.active_radii,
                    BRING_BACK_PER_TICK,
                );
                if !returning.is_empty() {
                    let store = p.stores.entry(dim.clone()).or_default();
                    for (section, complete) in returning {
                        let pos = section.pos;
                        if store.adopt_section(section, complete) {
                            added_back.push(pos);
                        }
                    }
                    if !added_back.is_empty() {
                        crate::frame_log::count(
                            crate::frame_log::Ctr::BroughtBack,
                            added_back.len() as u64,
                        );
                        p.queue(&dim, added_back.iter().copied());
                    }
                }
            }
            for &pos in &retire_gpu {
                submit_built_section(
                    (dim.clone(), pos.detail, [pos.x, pos.y, pos.z]),
                    empty_section(pos, false),
                );
            }
            publish_dim_status_delta(&mut p, &dim, &added_back, &retire_gpu, false);
            if !added_back.is_empty() || !retire_gpu.is_empty() {
                coverage_dirty.insert(dim);
            }
        }

        crate::frame_log::count(
            crate::frame_log::Ctr::ActorEvictUs,
            evict_at.elapsed().as_micros() as u64,
        );
        crate::frame_log::count(crate::frame_log::Ctr::ActorIters, 1);
        if !chunk_batch.is_empty() {
            let phase_at = Instant::now();
            let opacities = MAPPER
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .opacities_snapshot();
            let mut touched_dims = HashSet::new();
            for item in chunk_batch {
                if !is_epoch_current(&item.dim, item.epoch) {
                    continue;
                }
                let store = p.stores.entry(item.dim.clone()).or_default();
                let mut block_fn =
                    |state: BlockState| item.blocks.get(&state).copied().unwrap_or(0);
                let mut biome_fn = |name: &str| item.biomes.get(name).copied().unwrap_or(0);
                let accepted = match item.source {
                    SnapshotSource::Loaded => {
                        let counts = crate::octree_ingest::ingest_loaded_chunk_reusing(
                            store,
                            item.chunk,
                            &item.snapshot,
                            crate::octree_ingest::LoadedReuse {
                                seq: item.seq,
                                base: item.delta.as_ref().map(|(b, c)| (*b, c.as_slice())),
                            },
                            &mut block_fn,
                            &mut biome_fn,
                        );
                        if let Some(counts) = counts {
                            use crate::frame_log::{Ctr, count};
                            count(Ctr::OctSectionsWritten, counts.written as u64);
                            count(Ctr::OctSectionsSkipped, counts.skipped as u64);
                        }
                        counts.is_some()
                    }
                    SnapshotSource::Saved => ingest_saved_chunk(
                        store,
                        item.chunk,
                        &item.snapshot,
                        &mut block_fn,
                        &mut biome_fn,
                    ),
                    SnapshotSource::Distant => crate::octree_ingest::ingest_chunk_culled(
                        store,
                        item.chunk,
                        &item.snapshot,
                        crate::octree_ingest::IngestSource::Distant,
                        item.dim != "minecraft:the_nether",
                        &mut block_fn,
                        &mut biome_fn,
                    ),
                };
                if accepted {
                    touched_dims.insert(item.dim);
                }
            }
            let prop_at = Instant::now();
            crate::frame_log::count(
                crate::frame_log::Ctr::ActorChunksUs,
                (prop_at - phase_at).as_micros() as u64,
            );
            for dim in touched_dims {
                let touched = propagate_with_opacities(&mut p, &dim, &opacities);
                publish_dim_status_delta(&mut p, &dim, &touched, &[], false);
                coverage_dirty.insert(dim);
            }
            crate::frame_log::count(
                crate::frame_log::Ctr::ActorPropagateUs,
                prop_at.elapsed().as_micros() as u64,
            );
        }

        if !distant_batch.is_empty() {
            let phase_at = Instant::now();
            let opacities = MAPPER
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .opacities_snapshot();
            let mut touched_dims = HashSet::new();
            let mut completed_positions: Vec<(String, SectionPos)> =
                Vec::with_capacity(distant_batch.len());
            for item in distant_batch {
                let dim = item.dim;
                let pos = item.pos;
                if is_epoch_current(&dim, item.epoch) {
                    let store = p.stores.entry(dim.clone()).or_default();
                    if let Some(grid) = item.grid.as_deref() {
                        store.ingest_column_grid(
                            pos,
                            &item.cells,
                            grid,
                            item.grid_cell_origin,
                            &item.block_ids,
                            &item.biome_ids,
                            &item.canopy,
                            item.water_block,
                            &|id| opacity_from_table(&opacities, id),
                        );
                        touched_dims.insert(dim.clone());
                    } else if pos.detail > 0 && item.outcome == GenOutcome::Complete {
                        crate::frame_log::count(crate::frame_log::Ctr::TerminalMarked, 1);
                        store.mark_coarse_target_unavailable(pos);
                        touched_dims.insert(dim.clone());
                    }
                }
                completed_positions.push((dim, pos));
            }
            let prop_at = Instant::now();
            crate::frame_log::count(
                crate::frame_log::Ctr::ActorGridsUs,
                (prop_at - phase_at).as_micros() as u64,
            );
            for dim in touched_dims {
                let touched = propagate_with_opacities(&mut p, &dim, &opacities);
                publish_dim_status_delta(&mut p, &dim, &touched, &[], false);
                coverage_dirty.insert(dim);
            }
            crate::frame_log::count(
                crate::frame_log::Ctr::ActorPropagateUs,
                prop_at.elapsed().as_micros() as u64,
            );
            if !completed_positions.is_empty() {
                let mut pending = PENDING_DISTANT.lock().unwrap_or_else(|e| e.into_inner());
                for (dim, pos) in completed_positions {
                    if let Some(set) = pending.get_mut(&dim) {
                        set.remove(&pos);
                    }
                }
            }
        }

        if let Some((dim, req)) = &mesh_req {
            last_mesh_req = Some((dim.clone(), req.clone()));
        }
        if let Some((dim, req)) = mesh_req
            && is_epoch_current(&dim, req.epoch)
        {
            let _mesh_timer = PhaseTimer::new(crate::frame_log::Ctr::ActorMeshUs);
            p.meta_snapshot = req.meta_snapshot;
            p.apply_mesh_completions(Some(&dim), MESH_WORKER.drain_done(), submit_built_section);
            let dispatched =
                p.dispatch_meshes_for_camera(&dim, MESH_WORKER.pending_len(), req.camera);
            for (key, built) in dispatched.empty_submissions {
                submit_built_section(key, built);
            }
            for job in dispatched.jobs {
                MESH_WORKER.push(job);
            }
        }

        let publish_at = Instant::now();
        let flush_coverage = !coverage_dirty.is_empty()
            && (drain_cmd.is_some()
                || last_coverage_publish.elapsed() >= COVERAGE_PUBLISH_INTERVAL);
        if flush_coverage {
            for dim in coverage_dirty.drain() {
                publish_dim_status_delta(&mut p, &dim, &[], &[], true);
            }
            last_coverage_publish = Instant::now();
        }

        crate::frame_log::count(
            crate::frame_log::Ctr::ActorPublishUs,
            publish_at.elapsed().as_micros() as u64,
        );
        if let Some(cmd) = drain_cmd {
            match cmd {
                DrainCmd::DrainSavesAll { .. } => {
                    drain_actor_saves(&mut p, usize::MAX);
                }
                DrainCmd::Barrier { done, .. } => {
                    let (lock, cv) = &*done;
                    *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    cv.notify_all();
                }
                DrainCmd::Shutdown => {
                    exit_guard.clean_shutdown = true;
                    return;
                }
            }
        }

        crate::frame_log::count(
            crate::frame_log::Ctr::ActorWorkUs,
            work_start.elapsed().as_micros() as u64,
        );
        busy_ns += work_start.elapsed().as_nanos();
        let elapsed = window_start.elapsed();
        if elapsed >= Duration::from_secs(1) {
            let pct = ((busy_ns * 100) / elapsed.as_nanos().max(1)).min(100) as u8;
            INGEST_BUSY_PCT.store(pct, Ordering::Relaxed);
            if crate::frame_log::enabled() {
                let (mut n, mut bytes, mut ys) = (0, 0, 0);
                for store in p.stores.values() {
                    let (a, b, c) = store.memory_stats();
                    (n, bytes, ys) = (n + a, bytes + b, ys + c);
                }
                use crate::frame_log::{Gauge, gauge};
                gauge(Gauge::OctSections, n as u64);
                gauge(Gauge::OctBytes, bytes as u64);
                gauge(Gauge::ColumnYs, ys as u64);
                gauge(
                    Gauge::KeptBytes,
                    p.kept.values().map(|k| k.bytes()).sum::<usize>() as u64,
                );
            }
            window_start = Instant::now();
            busy_ns = 0;
        }
    }
}

/// `item` replaces the queued `old` for the same chunk before the actor saw `old`. When `item` is
/// a loaded re-ingest relative to `old`, it becomes relative to what `old` was relative to (the
/// union of both change masks; a full ingest when `old` was one). Either way it takes `old`'s
/// resolved states and biomes, which cover the sections `item` did not resolve itself.
fn coalesce_loaded(item: &mut QueuedChunk, old: &QueuedChunk) {
    if item.source != SnapshotSource::Loaded || old.source != SnapshotSource::Loaded {
        return;
    }
    for (&state, &id) in &old.blocks {
        item.blocks.entry(state).or_insert(id);
    }
    for (name, &id) in &old.biomes {
        item.biomes.entry(name.clone()).or_insert(id);
    }
    if let Some((base, changed)) = item.delta.take()
        && base == old.seq
    {
        item.delta = old.delta.as_ref().map(|(old_base, old_changed)| {
            let union = changed
                .iter()
                .zip(old_changed)
                .map(|(&a, &b)| a || b)
                .collect();
            (*old_base, union)
        });
    }
}

/// The last snapshot ingested of each loaded chunk (server thread), its number, and the states
/// and biomes resolved for it. Held so the next snapshot's section `storage_id`s can be compared
/// against it (ids are only comparable while the older snapshot lives); holding it costs one
/// copy-on-write section copy per section edited before the next ingest. Dropped when the chunk
/// unloads ([`forget_loaded_chunk`]) or its dimension clears.
struct LoadedPrev {
    seq: u64,
    snapshot: ChunkSnapshot,
    blocks: HashMap<BlockState, u32>,
    biomes: HashMap<String, u16>,
}
static LOADED_PREV: LazyLock<Mutex<HashMap<(String, [i32; 2]), LoadedPrev>>> =
    LazyLock::new(Default::default);
static LOADED_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The loaded chunk `chunk` of `dim` unloaded: its next snapshot is ingested whole.
pub fn forget_loaded_chunk(dim: &str, chunk: [i32; 2]) {
    let removed = LOADED_PREV
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(dim.to_owned(), chunk))
        .is_some();
    if removed {
        INGEST_ACTOR
            .with_queue(|q| q.push_control(ControlCmd::ForgetLoaded(dim.to_owned(), chunk)));
    }
}

/// Resolve all unique `BlockState`s and `BiomeKey`s in `snapshot` into `MAPPER` without holding
/// any lock during the snapshot scan or across `ServerHost` calls.
fn premap_chunk(
    host: &dyn ServerHost,
    snapshot: &ChunkSnapshot,
) -> (HashMap<BlockState, u32>, HashMap<String, u16>) {
    premap_chunk_sections(host, snapshot, None)
}

/// [`premap_chunk`] over the sections `only` marks (all when `None`).
fn premap_chunk_sections(
    host: &dyn ServerHost,
    snapshot: &ChunkSnapshot,
    only: Option<&[bool]>,
) -> (HashMap<BlockState, u32>, HashMap<String, u16>) {
    let mut unique_states = HashSet::<BlockState>::new();
    // Keys are the snapshot's registry entries: a chunk has a handful, so compare addresses and
    // allocate each name once instead of once per quart.
    let mut unique_biomes: Vec<&mod_api::BiomeKey> = Vec::new();
    fn add<'a>(keys: &mut Vec<&'a mod_api::BiomeKey>, key: &'a mod_api::BiomeKey) {
        if !keys.iter().any(|k| std::ptr::eq(*k, key)) {
            keys.push(key);
        }
    }
    let mut ids = Box::new([0u16; 4096]);
    for s_idx in 0..snapshot.section_count() {
        if only.is_some_and(|only| !only.get(s_idx).copied().unwrap_or(true)) {
            continue;
        }
        let Some(sec) = snapshot.section(s_idx) else {
            continue;
        };
        if let Some(key) = sec.uniform_biome() {
            add(&mut unique_biomes, key);
        } else {
            for qy in 0..4u8 {
                for qz in 0..4u8 {
                    for qx in 0..4u8 {
                        if let Some(key) = sec.biome_quart(qx, qy, qz) {
                            add(&mut unique_biomes, key);
                        }
                    }
                }
            }
        }
        if sec.is_empty() {
            continue;
        }
        if let Some(state) = sec.uniform_block() {
            unique_states.insert(state);
        } else if let Some(palette) = sec.blocks_into(&mut ids) {
            // The section palette names every state present (possibly a few absent ones, which
            // only map unused ids): no per-block decode and hash.
            unique_states.extend(palette.into_iter().flatten());
        } else {
            for ly in 0..16u8 {
                for lz in 0..16u8 {
                    for lx in 0..16u8 {
                        if let Some(state) = sec.block_state(lx, ly, lz) {
                            unique_states.insert(state);
                        }
                    }
                }
            }
        }
    }
    let blocks = resolve_states_via_mapper(host, unique_states);
    let biomes = {
        let mut mapper = MAPPER.lock().unwrap_or_else(|e| e.into_inner());
        unique_biomes
            .into_iter()
            .map(|k| {
                let b = k.identifier().as_str().to_owned();
                let id = mapper.biome(&b);
                (b, id)
            })
            .collect()
    };
    (blocks, biomes)
}

impl Pipeline {
    fn clear_dimension(&mut self, dim: &str) {
        self.stores.remove(dim);
        self.forget_gpu_residency(dim);
        self.unsaved.remove(dim);
        #[cfg(test)]
        self.requested.remove(dim);
        self.kept.remove(dim);
    }

    fn forget_gpu_residency(&mut self, dim: &str) {
        self.dirty.remove(dim);
        self.face_sigs.remove(dim);
        self.evict_limit.remove(dim);
        self.parked.remove(dim);
        self.meshed.remove(dim);
        // Keep next_epoch so a job already popped by the worker cannot match on return.
        self.section_epoch.retain(|(d, _), _| d != dim);
    }

    fn clear_all(&mut self) {
        // A whole session's stores and kept sections can take a long while to free, and the
        // render thread waits on this (`clear_all`'s barrier on logout): free them elsewhere.
        let retired = (
            std::mem::take(&mut self.stores),
            std::mem::take(&mut self.kept),
            std::mem::take(&mut self.face_sigs),
            std::mem::take(&mut self.section_epoch),
            std::mem::take(&mut self.meshed),
            std::mem::take(&mut self.unsaved),
        );
        // If no thread can start, the failed spawn drops the closure and frees them here.
        let _ = std::thread::Builder::new()
            .name("ds-retire".into())
            .spawn(move || drop(retired));
        self.dirty.clear();
        self.parked.clear();
        #[cfg(test)]
        self.requested.clear();
        #[cfg(test)]
        {
            self.uploaded_biomes = None;
        }
        // Keep next_epoch so a mesh still in flight cannot match a reopened world's section.
    }

    #[cfg(test)]
    fn flush_saves(&mut self, io: &LodIoWorker, world_dir: &Path, limit: usize) -> usize {
        let mut queued = 0;
        for (dim, set) in self.unsaved.iter_mut() {
            let Some(store) = self.stores.get(dim) else {
                set.clear();
                continue;
            };
            while queued < limit {
                let Some(&pos) = set.iter().next() else { break };
                set.remove(&pos);
                let complete = store.is_section_complete(pos);
                let (section, mapping) = match store.section(pos) {
                    Some(section) => (section.clone(), self.mapper.mapping_of(section).1),
                    None if complete => (OctreeSection::new(pos), OctreeMapping::default()),
                    None => continue,
                };
                io.save_octree_section(
                    world_dir.to_owned(),
                    dim.clone(),
                    section,
                    mapping,
                    complete,
                );
                queued += 1;
            }
        }
        queued
    }

    /// Collect up to `budget` unrequested octree disk loads in desired-leaf order, probing
    /// missing leaves and their coarser ancestor chain through `MAX_OCTREE_DETAIL` so saved
    /// coarser sections survive movement or quality increases. Advance `cursor` only after
    /// every cell and ancestor probe of the current leaf is stored or requested.
    #[cfg(test)]
    fn collect_stored_requests_for_leaves(
        &mut self,
        dim: &str,
        leaves: &[SectionPos],
        cursor: &mut usize,
        budget: usize,
    ) -> Vec<OctreeSectionPos> {
        self.collect_stored_requests_for_leaves_filtered(dim, leaves, cursor, budget, |_| true)
    }

    #[cfg(test)]
    fn collect_stored_requests_for_leaves_filtered(
        &mut self,
        dim: &str,
        leaves: &[SectionPos],
        cursor: &mut usize,
        budget: usize,
        mut region_exists: impl FnMut(OctreeSectionPos) -> bool,
    ) -> Vec<OctreeSectionPos> {
        if budget == 0 || *cursor >= leaves.len() {
            return Vec::new();
        }
        const Y_SECTIONS: std::ops::RangeInclusive<i32> = -2..=9;
        let requested = self.requested.entry(dim.to_owned()).or_default();
        let store = self.stores.get(dim);
        let mut out = Vec::new();
        while let Some(leaf) = leaves.get(*cursor) {
            let level = leaf.detail.min(crate::octree::MAX_OCTREE_DETAIL);
            let span = 2i32 << (leaf.detail - level);
            let (sx0, sz0) = (leaf.x * span, leaf.z * span);
            for sx in sx0..sx0 + span {
                for sz in sz0..sz0 + span {
                    for sy in (Y_SECTIONS.start() >> level)..=(Y_SECTIONS.end() >> level) {
                        let mut cur = Some(OctreeSectionPos::new(level, sx, sy, sz));
                        while let Some(candidate) = cur {
                            if store.is_some_and(|s| {
                                s.section(candidate).is_some() || s.is_section_complete(candidate)
                            }) {
                                break;
                            }
                            if !requested.contains(&candidate) {
                                if !region_exists(candidate) {
                                    requested.insert(candidate);
                                    cur = candidate.parent();
                                    continue;
                                }
                                if out.len() >= budget {
                                    return out;
                                }
                                requested.insert(candidate);
                                out.push(candidate);
                            }
                            cur = candidate.parent();
                        }
                    }
                }
            }
            *cursor += 1;
        }
        out
    }

    #[cfg(test)]
    fn adopt_loaded_entries(
        &mut self,
        loaded: Vec<OctreeLoaded>,
        is_loaded: impl Fn(&str) -> bool,
        mut remap: impl FnMut(&mut BlockIdMap, &OctreeSection, &OctreeMapping) -> OctreeSection,
    ) {
        for l in loaded {
            if !is_loaded(&l.dimension) {
                continue;
            }
            let section = remap(&mut self.mapper, &l.section, &l.mapping);
            let pos = section.pos;
            let store = self.stores.entry(l.dimension.clone()).or_default();
            if store.adopt_section(section, l.complete) {
                self.queue(&l.dimension, [pos]);
            }
        }
    }

    fn requeue_dimension(&mut self, dim: &str) -> usize {
        let Some(positions) = self
            .stores
            .get(dim)
            .map(OctreeIngestStore::section_positions)
        else {
            return 0;
        };
        let count = positions.len();
        self.queue(dim, positions);
        count
    }

    /// Queues every stored section of every dimension; returns how many.
    fn queue_all(&mut self) -> usize {
        let dims: Vec<String> = self.stores.keys().cloned().collect();
        dims.into_iter()
            .map(|dim| self.requeue_dimension(&dim))
            .sum()
    }

    /// The GPU arena is gone, so nothing counts as uploaded: drop residency and pre-reset worker
    /// epochs (their results are discarded), then mesh every stored section again.
    fn reset_arena_state(&mut self) -> usize {
        self.meshed.clear();
        self.section_epoch.clear();
        self.dirty.clear();
        #[cfg(test)]
        {
            self.models_dirty = true;
            self.uploaded_biomes = None;
        }
        self.queue_all()
    }

    fn queue(&mut self, dim: &str, positions: impl IntoIterator<Item = OctreeSectionPos>) {
        let meshed = self.meshed.get(dim);
        let store = self.stores.get(dim);
        let sigs = self.face_sigs.entry(dim.to_owned()).or_default();
        let queue = self.dirty.entry(dim.to_owned()).or_default();
        for pos in positions {
            queue.push(pos);
            // Re-mesh a same-detail neighbour only when the border layer it reads changed, so
            // touching walls are culled or exposed without re-meshing unchanged neighbours.
            let new = store
                .and_then(|s| s.section(pos))
                .map_or([ABSENT_FACE; 6], face_signatures);
            let old = if new == [ABSENT_FACE; 6] {
                sigs.remove(&pos)
            } else {
                sigs.insert(pos, new)
            }
            .unwrap_or([ABSENT_FACE; 6]);
            if let Some(live) = meshed {
                for face in Face::ALL {
                    let nb = pos.neighbor(face);
                    if !live.contains(&nb) {
                        continue;
                    }
                    if new[face as usize] == old[face as usize] {
                        crate::frame_log::count(crate::frame_log::Ctr::NeighbourSkipped, 1);
                        continue;
                    }
                    queue.push(nb);
                }
            }
        }
    }

    /// Queues the parked sections of `dim` that are back within `dists` of `cam` again, and
    /// forgets those that left the store. The rest stay parked: eviction takes them (and
    /// bring-back queues them on return), or a later request finds them in range.
    fn unpark(&mut self, dim: &str, cam: [f64; 3], dists: [f64; 5]) {
        let Some(parked) = self.parked.get_mut(dim) else {
            return;
        };
        let store = self.stores.get(dim);
        let queue = self.dirty.entry(dim.to_owned()).or_default();
        parked.retain(|&pos| {
            let held = store.is_some_and(|s| s.section(pos).is_some() || s.is_section_complete(pos));
            if !held {
                return false;
            }
            let r = dists[pos.detail.min(4) as usize];
            if crate::kept::horizontal_min_dist_sq(pos, cam[0], cam[2]) <= r * r {
                queue.push(pos);
                return false;
            }
            true
        });
    }

    #[cfg(test)]
    fn dispatch_meshes(&mut self, dim: &str, pending: usize) -> DispatchedMeshes {
        self.dispatch_meshes_for_camera(dim, pending, [0.0, 64.0, 0.0])
    }

    fn dispatch_meshes_for_camera(
        &mut self,
        dim: &str,
        pending: usize,
        camera: [f64; 3],
    ) -> DispatchedMeshes {
        let mut dispatched = DispatchedMeshes::default();
        let metas = Arc::clone(&self.meta_snapshot);
        // Top the mesher queue up to its cap: O(free slots), plus amortised O(1) re-keys.
        let free = max_pending_mesh_jobs().saturating_sub(pending);
        if let Some(queue) = self.dirty.get_mut(dim) {
            queue.set_camera(camera);
        }
        let mut dropped = 0usize;
        // Lazy cancel, O(1) per entry at pop: drop a section that is gone from the store and
        // from the GPU (nothing to mesh or retire), or that lies beyond its detail's eviction
        // distance (eviction retires it anyway).
        let limit = self.evict_limit.get(dim).copied();
        let mut parked = Vec::new();
        // Empty submissions (proven air, retirements) cost no mesher slot, so they are capped
        // separately: a promoted column stack or a full re-queue can hold tens of thousands.
        while dispatched.jobs.len() < free
            && dispatched.empty_submissions.len() < MAX_EMPTY_PER_DISPATCH
        {
            let (stores, meshed) = (&self.stores, &self.meshed);
            let keep = |pos: OctreeSectionPos| {
                let store = stores.get(dim);
                let stored = store.is_some_and(|s| s.section(pos).is_some());
                // Proven air still needs its empty submission: the GPU only hands a parent off
                // once every child is uploaded or known empty.
                let proven_air = !stored && store.is_some_and(|s| s.is_section_complete(pos));
                if !stored && !proven_air {
                    return meshed.get(dim).is_some_and(|m| m.contains(&pos));
                }
                let in_range = limit.is_none_or(|(cam, dists)| {
                    let r = dists[pos.detail.min(4) as usize];
                    crate::kept::horizontal_min_dist_sq(pos, cam[0], cam[2]) <= r * r
                });
                if !in_range {
                    parked.push(pos);
                }
                in_range
            };
            let Some(pos) = self
                .dirty
                .get_mut(dim)
                .and_then(|q| q.pop(keep, &mut dropped))
            else {
                break;
            };
            let Some(store) = self.stores.get(dim) else {
                continue;
            };
            let complete = store.is_section_complete(pos);
            let Some(terrain) = store.section(pos).filter(|s| !s.is_empty()) else {
                self.section_epoch.remove(&(dim.to_owned(), pos));
                if let Some(live) = self.meshed.get_mut(dim) {
                    live.remove(&pos);
                }
                let key = (dim.to_owned(), pos.detail, [pos.x, pos.y, pos.z]);
                // Incomplete air withdraws any previous empty proof for this position.
                dispatched
                    .empty_submissions
                    .push((key, empty_section(pos, complete)));
                continue;
            };
            let neighbors: [Option<&OctreeSection>; 6] =
                Face::ALL.map(|face| store.section(pos.neighbor(face)));
            let borders = NeighborBorders::from_neighbors(neighbors);
            let section = terrain.clone();
            self.next_epoch = self.next_epoch.wrapping_add(1);
            let epoch = self.next_epoch;
            self.section_epoch.insert((dim.to_owned(), pos), epoch);
            let priority = MeshPriority::for_section(pos, camera, epoch);
            dispatched.jobs.push(MeshJob {
                dim_id: 0,
                dim: dim.to_owned(),
                pos,
                epoch,
                priority,
                section,
                complete,
                borders,
                metas: Arc::clone(&metas),
            });
        }
        if !parked.is_empty() {
            self.parked.entry(dim.to_owned()).or_default().extend(parked);
        }
        crate::frame_log::count(crate::frame_log::Ctr::MeshCancelled, dropped as u64);
        crate::frame_log::count(crate::frame_log::Ctr::MeshDispatchCalls, 1);
        crate::frame_log::count(
            crate::frame_log::Ctr::MeshJobsDispatched,
            dispatched.jobs.len() as u64,
        );
        crate::frame_log::count(
            crate::frame_log::Ctr::MeshEmptyPops,
            dispatched.empty_submissions.len() as u64,
        );
        dispatched
    }

    fn apply_mesh_completions(
        &mut self,
        active_dim: Option<&str>,
        completions: Vec<MeshDone>,
        mut submit: impl FnMut(crate::render_bridge::SectionKey, BuiltSection),
    ) {
        for (done_dim, pos, epoch, built) in completions {
            if self.section_epoch.get(&(done_dim.clone(), pos)).copied() != Some(epoch) {
                continue;
            }
            if active_dim != Some(done_dim.as_str()) {
                self.section_epoch.remove(&(done_dim, pos));
                continue;
            }
            let empty = built.is_empty();
            let key = (done_dim.clone(), pos.detail, [pos.x, pos.y, pos.z]);
            submit(key, built);
            if empty {
                self.section_epoch.remove(&(done_dim.clone(), pos));
            }
            self.meshed.entry(done_dim).or_default().insert(pos);
        }
    }
}

/// Which source a snapshot came from: G1 (live chunk), G3 (saved Anvil chunk), or G4 (detached
/// full-chunk generation with trees/features).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotSource {
    Loaded,
    Saved,
    Distant,
}

/// Enqueue one chunk snapshot for `dim`'s octree store on the background ingest actor. Block states
/// and biomes are resolved against the short-locked `MAPPER` here so the actor never touches
/// `ServerHost`, and the server tick never blocks on octree writes or mip propagation.
fn count_octree_chunks(source: SnapshotSource, n: u64) {
    use crate::frame_log::{Ctr, count};
    count(
        match source {
            SnapshotSource::Loaded => Ctr::OctLoaded,
            SnapshotSource::Saved => Ctr::OctSaved,
            SnapshotSource::Distant => Ctr::OctGenerated,
        },
        n,
    );
}

pub fn ingest_chunk(
    host: &dyn ServerHost,
    dim: &str,
    chunk: [i32; 2],
    snapshot: &ChunkSnapshot,
    source: SnapshotSource,
) -> bool {
    let epoch = current_epoch(dim);
    count_octree_chunks(source, 1);
    let (blocks, biomes, seq, delta) = if source == SnapshotSource::Loaded {
        premap_loaded(host, dim, chunk, snapshot)
    } else {
        let (blocks, biomes) = premap_chunk(host, snapshot);
        (blocks, biomes, 0, None)
    };
    let item = QueuedChunk {
        epoch,
        dim: dim.to_owned(),
        chunk,
        snapshot: snapshot.clone(),
        source,
        blocks,
        biomes,
        seq,
        delta,
    };
    INGEST_ACTOR.with_queue(|q| q.push_chunk(item));
    true
}

/// Resolves a loaded chunk's states and biomes, only for the sections changed since its last
/// snapshot when there is one (the rest come from that snapshot's), and records this snapshot
/// as the chunk's last. Returns the maps, this snapshot's number and the change mask.
#[allow(clippy::type_complexity)]
fn premap_loaded(
    host: &dyn ServerHost,
    dim: &str,
    chunk: [i32; 2],
    snapshot: &ChunkSnapshot,
) -> (
    HashMap<BlockState, u32>,
    HashMap<String, u16>,
    u64,
    Option<(u64, Vec<bool>)>,
) {
    let key = (dim.to_owned(), chunk);
    let prev = LOADED_PREV
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
    let seq = LOADED_SEQ.fetch_add(1, Ordering::Relaxed);
    let delta = prev.as_ref().and_then(|prev| {
        crate::octree_ingest::changed_sections(&prev.snapshot, snapshot)
            .map(|changed| (prev.seq, changed))
    });
    let (mut blocks, mut biomes) =
        premap_chunk_sections(host, snapshot, delta.as_ref().map(|(_, c)| c.as_slice()));
    if delta.is_some()
        && let Some(prev) = prev
    {
        crate::frame_log::count(crate::frame_log::Ctr::OctLoadedRepeat, 1);
        // Unchanged sections hold the states the previous snapshot resolved.
        for (state, id) in prev.blocks {
            blocks.entry(state).or_insert(id);
        }
        for (name, id) in prev.biomes {
            biomes.entry(name).or_insert(id);
        }
    }
    LOADED_PREV
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            key,
            LoadedPrev {
                seq,
                snapshot: snapshot.clone(),
                blocks: blocks.clone(),
                biomes: biomes.clone(),
            },
        );
    (blocks, biomes, seq, delta)
}

/// Enqueue several chunk snapshots (one finished distant job) onto the background ingest actor
/// under a single queue lock. Coalesces newer snapshots for the same chunk.
pub fn ingest_chunks_batch(
    host: &dyn ServerHost,
    dim: &str,
    chunks: &[([i32; 2], &ChunkSnapshot)],
    source: SnapshotSource,
) -> usize {
    if chunks.is_empty() {
        return 0;
    }
    count_octree_chunks(source, chunks.len() as u64);
    let epoch = current_epoch(dim);
    let items: Vec<QueuedChunk> = chunks
        .iter()
        .map(|&(chunk, snapshot)| {
            let (blocks, biomes) = premap_chunk(host, snapshot);
            QueuedChunk {
                epoch,
                dim: dim.to_owned(),
                chunk,
                snapshot: snapshot.clone(),
                source,
                blocks,
                biomes,
                seq: 0,
                delta: None,
            }
        })
        .collect();
    let count = items.len();
    INGEST_ACTOR.with_queue(|q| {
        for item in items {
            q.push_chunk(item);
        }
    });
    count
}

/// Drops every section, queued ingest work, and unsaved batch of `dim` (level unload) and bumps
/// its dimension epoch so any stale work still in flight is discarded.
pub fn clear_dimension(dim: &str) {
    bump_dim_epoch(dim);
    LOADED_PREV
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|(d, _), _| d != dim);
    INGEST_ACTOR.with_queue(|q| q.push_clear_dim(dim.to_owned()));
    STATUS.lock().unwrap_or_else(|e| e.into_inner()).remove(dim);
    REQUESTED_DISK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(dim);
    READY_SAVES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|s| s.dim != dim);
    PENDING_DISTANT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(dim);
    MESH_WORKER.clear_dim(dim);
}

/// Retires a departing client's meshes while keeping the integrated server's octree and disk state.
pub fn forget_gpu_residency(dim: &str) {
    INGEST_ACTOR.with_queue(|q| {
        q.mesh_dispatches.remove(dim);
        q.push_control(ControlCmd::ForgetGpuResidency(dim.to_owned()));
    });
    MESH_WORKER.clear_dim(dim);
}

/// Queues the entering dimension's retained sections for upload; returns the known section count
/// from the last published status snapshot.
pub fn requeue_dimension(dim: &str) -> usize {
    INGEST_ACTOR.with_queue(|q| q.push_control(ControlCmd::RequeueDim(dim.to_owned())));
    STATUS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(dim)
        .map_or(0, |s| s.present_sections.len())
}

/// Drops the closed world's sections, player positions and queued mesh work, bumping the world
/// epoch and waiting for the ingest actor to process the clear barrier before returning.
pub fn clear_all() {
    bump_world_epoch();
    LOADED_PREV
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    INGEST_ACTOR.with_queue(IngestQueue::push_clear_all);
    let _ = INGEST_ACTOR.barrier();
    MESH_WORKER.clear_all();
    CLIENT_MODELS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .uploaded_biomes = None;
    PLAYER_XZ.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// A resource reload, shader-pack change or `/ds remesh` invalidates every baked model: bake them
/// all again and mesh everything once the models exist. Returns the known section count across all
/// dimensions.
pub fn invalidate_models() -> usize {
    {
        let mut cm = CLIENT_MODELS.lock().unwrap_or_else(|e| e.into_inner());
        cm.models.clear();
        cm.baked = 0;
        cm.models_dirty = true;
        cm.encoded = 0;
        cm.words.clear();
        cm.atlas.clear();
        cm.full_upload = true;
    }
    INGEST_ACTOR.with_queue(|q| q.push_control(ControlCmd::QueueAll));
    STATUS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .map(|s| s.present_sections.len())
        .sum()
}

/// The GPU arena was lost and its sections are gone: forget what was uploaded and mesh every
/// stored section again. Returns the known section count across all dimensions.
pub(crate) fn reset_arena_state() -> usize {
    {
        let mut cm = CLIENT_MODELS.lock().unwrap_or_else(|e| e.into_inner());
        cm.models_dirty = true;
        cm.full_upload = true;
        cm.uploaded_biomes = None;
    }
    INGEST_ACTOR.with_queue(|q| q.push_control(ControlCmd::ResetArenaState));
    STATUS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .map(|s| s.present_sections.len())
        .sum()
}

/// A new arena has empty model, tint and atlas tables: send them again without re-baking.
pub(crate) fn mark_models_dirty() {
    let mut cm = CLIENT_MODELS.lock().unwrap_or_else(|e| e.into_inner());
    cm.models_dirty = true;
    cm.full_upload = true;
}

const fn face_of(direction: Direction) -> Face {
    match direction {
        Direction::Down => Face::NegY,
        Direction::Up => Face::PosY,
        Direction::North => Face::NegZ,
        Direction::South => Face::PosZ,
        Direction::West => Face::NegX,
        Direction::East => Face::PosX,
    }
}

/// `RenderAssets::atlas_sprite_pixels` behind the bakery's by-name sprite lookup.
struct AtlasSprites<'a> {
    host: &'a dyn ClientHost,
}

impl SpriteSource for AtlasSprites<'_> {
    fn sprite_pixels(&self, sprite: &str) -> Result<SpritePixels, SpriteError> {
        let sprite_ref = self
            .host
            .texture_sprites(&[sprite])
            .pop()
            .flatten()
            .ok_or(SpriteError::NoSuchSprite)?;
        let pixels = self
            .host
            .render_assets()
            .atlas_sprite_pixels(sprite_ref)
            .map_err(|_| SpriteError::NoSuchSprite)?;
        Ok(SpritePixels {
            width: pixels.width,
            height: pixels.height,
            rgba: pixels.rgba,
        })
    }
}

fn bake_request(
    host: &dyn ClientHost,
    block_id: u32,
    name: &str,
    state: BlockState,
) -> BakeRequest {
    let assets = host.render_assets();
    let fluid = match name {
        "minecraft:water" => Some(FluidKind::Water),
        "minecraft:lava" => Some(FluidKind::Lava),
        _ => None,
    };
    let mut quads = Vec::new();
    let mut light_emission = 0;
    if fluid.is_none()
        && let Some(key) = assets
            .block_state_models(state)
            .ok()
            .and_then(|keys| keys.iter().next())
        && let Ok(view) = assets.baked_model(key)
    {
        for q in view.quads() {
            light_emission = light_emission.max(q.light_emission);
            quads.push(BakeQuad {
                positions: *q.positions,
                uvs: *q.uvs,
                sprite: q.sprite.to_owned(),
                facing: face_of(q.facing),
                tint_index: q.tint_index,
            });
        }
    }
    BakeRequest {
        block_id,
        name: name.to_owned(),
        quads,
        fluid,
        translucent: default_translucent(name),
        mc_entity: assets.shader_pack_block_id(state),
        light_emission,
    }
}

/// Side of the baked face atlas: one 1024² dynamic texture (the mod's whole 4 MiB budget).
pub const ATLAS_SIDE: usize = 1024;
/// Texels per face side (`bakery::FACE_GRID`).
const TILE: usize = crate::bakery::FACE_GRID;
/// Faces the atlas holds; later models draw with the flat per-face colour (tile size 0).
const ATLAS_FACES: usize = (ATLAS_SIDE / TILE) * (ATLAS_SIDE / TILE);

/// Model record bits (`MODEL_WORDS` words: three per face, then flags, `mc_entity`, constant
/// tint). Read by `lod_quad.vsh` / `.fsh` and the pack prelude.
pub(crate) mod model_bits {
    /// Face word 0: atlas tile (`NO_TILE` = flat colour) and flags.
    pub const NO_TILE: u32 = 0xFFFF;
    pub const FACE_EXISTS: u32 = 1 << 16;
    pub const FACE_CUTOUT: u32 = 1 << 17;
    pub const FACE_PARTIAL_TINT: u32 = 1 << 18;
    pub const TINT_SHIFT: u32 = 19;
    /// Model flags word.
    pub const TRANSLUCENT: u32 = 1 << 0;
    pub const PACK_SKIP_PLANT: u32 = 1 << 1;
    pub const SHADE: u32 = 1 << 2;
    pub const WATER: u32 = 1 << 3;
    pub const MATERIAL_SHIFT: u32 = 8;
    pub const EMISSION_SHIFT: u32 = 16;
}

/// One model's GPU record; paints its face tiles into `atlas` where they fit (tiles past
/// `ATLAS_FACES` fall back to the face's average colour). Faces with equal texels share a tile.
fn model_words(_index: usize, m: &BakedModel, atlas: &mut [u8]) -> [u32; MODEL_WORDS as usize] {
    use model_bits::*;
    let mut w = [0u32; MODEL_WORDS as usize];
    let per_row = ATLAS_SIDE / TILE;
    let mut constant = 0;
    for (i, f) in m.faces.iter().enumerate() {
        let tile = f.tile.filter(|&t| (t as usize) < ATLAS_FACES);
        if let Some(t) = tile {
            let (tx, ty) = ((t as usize % per_row) * TILE, (t as usize / per_row) * TILE);
            for (k, texel) in f.texels.iter().enumerate() {
                let at = ((ty + k / TILE) * ATLAS_SIDE + tx + k % TILE) * 4;
                atlas[at..at + 4].copy_from_slice(&texel.to_le_bytes());
            }
        }
        if let BakedTint::Constant(c) = f.tint {
            constant = pack_rgba([c[0], c[1], c[2], 255]);
        }
        w[i * 3] = tile.unwrap_or(NO_TILE)
            | if f.exists { FACE_EXISTS } else { 0 }
            | if f.cutout { FACE_CUTOUT } else { 0 }
            | if f.partial_tint { FACE_PARTIAL_TINT } else { 0 }
            | (f.tint.kind() << TINT_SHIFT);
        w[i * 3 + 1] = pack_rgba(f.average);
        let t = f.tinted_average;
        w[i * 3 + 2] = pack_rgba([t[0], t[1], t[2], f.tinted_share]);
    }
    let water = m.flags & crate::bakery::MODEL_FLUID != 0 && m.faces[1].tint == BakedTint::Water;
    w[18] = if m.flags & MODEL_TRANSLUCENT != 0 { TRANSLUCENT } else { 0 }
        | if m.flags & crate::bakery::MODEL_PACK_SKIP_PLANT != 0 { PACK_SKIP_PLANT } else { 0 }
        | if m.shade { SHADE } else { 0 }
        | if water { WATER } else { 0 }
        | (u32::from(m.dh_material) << MATERIAL_SHIFT)
        | (u32::from(m.light_emission.min(15)) << EMISSION_SHIFT);
    w[19] = m.mc_entity as u32;
    w[20] = constant;
    w
}

/// Client tick: bake pending block models, upload the model and biome tables when they grew, then
/// ask the background ingest actor to mesh dirty sections of the active level into the GPU arena
/// queue. Never blocks on octree ingest or mip propagation.
pub fn client_tick(host: &mut dyn ClientHost, active_dim: Option<&str>) {
    let Some(dim) = active_dim else {
        crate::render_bridge::upload_pending(host, None, None);
        return;
    };

    let mut y_bounds = STATUS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(dim)
        .and_then(|s| s.y_bounds);
    if y_bounds.is_none()
        && let Some((min_y, height)) = host.level(dim).and_then(|level| level.height(host))
    {
        let bounds = (min_y, min_y + height);
        y_bounds = Some(bounds);
        INGEST_ACTOR.with_queue(|q| {
            q.push_control(ControlCmd::SetYBounds(dim.to_owned(), bounds));
        });
    }

    let mut cm = CLIENT_MODELS.lock().unwrap_or_else(|e| e.into_inner());
    let (to_bake, total_states, biome_count) = {
        let mapper = MAPPER.lock().unwrap_or_else(|e| e.into_inner());
        let total = mapper.states.len();
        let end = (cm.baked + BAKES_PER_TICK).min(total);
        let slice: Vec<(u32, BlockState, String)> = (cm.baked..end)
            .map(|idx| {
                (
                    idx as u32 + 1,
                    mapper.states[idx],
                    mapper.names[idx].clone(),
                )
            })
            .collect();
        (slice, total, mapper.biomes.len())
    };

    if !to_bake.is_empty() {
        let sprites = AtlasSprites { host };
        for (id, state, name) in to_bake {
            let request = bake_request(host, id, &name, state);
            cm.models.bake(&request, &sprites);
            cm.baked += 1;
            cm.models_dirty = true;
        }
    }

    let tint_words_for = |host: &dyn ClientHost, biomes: &[String]| -> Vec<u32> {
        let level = host.level(dim);
        let names: Vec<&str> = biomes.iter().map(String::as_str).collect();
        BiomeTintTable::build(&names, |b| {
            level.and_then(|lv| lv.biome_effects(host, b).map(|e| e.water))
        })
        .gpu_rows()
        .iter()
        .flat_map(|t| [t.grass, t.foliage, t.water])
        .collect()
    };

    let biome_key = (dim.to_owned(), biome_count);
    if cm.models_dirty && cm.baked == total_states {
        cm.models_dirty = false;
        cm.uploaded_biomes = Some(biome_key);
        let (biomes, water_idx) = {
            let mapper = MAPPER.lock().unwrap_or_else(|e| e.into_inner());
            let water_idx = mapper.names.iter().position(|n| n == "minecraft:water");
            (mapper.biomes.clone(), water_idx)
        };
        // Encode only the models baked since the last upload, appending to the kept atlas and
        // words: a new block state no longer rebuilds and re-sends the whole 4 MiB atlas.
        let cm = &mut *cm;
        if cm.encoded > cm.models.len() || cm.atlas.is_empty() {
            cm.encoded = 0;
            cm.words.clear();
            cm.atlas = vec![0u8; ATLAS_SIDE * ATLAS_SIDE * 4];
            cm.full_upload = true;
        }
        let first_model = (cm.words.len() / MODEL_WORDS as usize) as u32;
        let mut rows: Option<(usize, usize)> = None;
        for i in cm.encoded..cm.models.len() {
            let Some(m) = cm.models.model(i as u32) else {
                continue;
            };
            for t in m.faces.iter().filter_map(|f| f.tile) {
                if (t as usize) < ATLAS_FACES {
                    let y = (t as usize / (ATLAS_SIDE / TILE)) * TILE;
                    rows = Some(rows.map_or((y, y + TILE), |(a, b)| (a.min(y), b.max(y + TILE))));
                }
            }
            let w = model_words(i, m, &mut cm.atlas);
            cm.words.extend_from_slice(&w);
        }
        cm.encoded = cm.models.len();
        let tint_words = tint_words_for(host, &biomes);
        let mut metas = Vec::with_capacity(total_states + 1);
        for id in 0..=total_states {
            metas.push(cm.models.meta_for(id as u32));
        }
        let water_model_id = water_idx
            .map(|i| cm.models.meta_for((i + 1) as u32).model_id)
            .filter(|&id| id != 0);
        cm.meta_snapshot = Arc::new(MetaTable {
            metas,
            water_model_id,
        });
        let row_bytes = ATLAS_SIDE * 4;
        let appended = !cm.full_upload
            && crate::render_bridge::queue_model_append(
                first_model,
                cm.words[first_model as usize * MODEL_WORDS as usize..].to_vec(),
                tint_words.clone(),
                rows.map(|(y0, y1)| (y0 as u32, cm.atlas[y0 * row_bytes..y1 * row_bytes].to_vec())),
            );
        if !appended {
            cm.full_upload = false;
            crate::render_bridge::queue_model_tables(cm.words.clone(), tint_words, cm.atlas.clone());
        }
    } else if cm.uploaded_biomes.as_ref() != Some(&biome_key) && cm.baked == total_states {
        cm.uploaded_biomes = Some(biome_key);
        let biomes = MAPPER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .biomes
            .clone();
        let tint_words = tint_words_for(host, &biomes);
        crate::render_bridge::queue_biome_tints(tint_words);
    }

    if cm.baked == total_states {
        let camera = host.camera().map_or([0.0, 64.0, 0.0], |c| c.position);
        let meta_snapshot = Arc::clone(&cm.meta_snapshot);
        let epoch = current_epoch(dim);
        INGEST_ACTOR.with_queue(|q| {
            q.mesh_dispatches.insert(
                dim.to_owned(),
                MeshDispatchReq {
                    epoch,
                    camera,
                    meta_snapshot,
                },
            );
        });
    }
    drop(cm);
    crate::render_bridge::upload_pending(host, active_dim, y_bounds);
}

/// Per-detail live section counts (`[d0, d1, d2, d3, d4]`) and kept-cache section count for `dim`,
/// read from the last published actor snapshot without blocking on ingest work.
pub fn detail_section_counts(dim: &str) -> Option<([usize; 5], usize)> {
    let map = STATUS.lock().unwrap_or_else(|e| e.into_inner());
    let (by_detail, kept) = map.get(dim).map_or(([0; 5], 0), |s| (s.by_detail, s.kept));
    Some((by_detail, kept))
}

/// Ask the background ingest actor to evict clean out-of-range sections beyond each detail
/// level's active ring (`active_radii[detail] * 20/19 + 128`) into `KeptSections` and restore
/// in-range kept sections coarsest-first. Out-of-range queued chunks and distant grids are lazily
/// dropped on pop in O(1) (clearing `PENDING_DISTANT` for dropped distant items).
pub fn maintain_kept_and_bring_back(
    dim: &str,
    cam: [f64; 3],
    active_radii: [f64; 5],
    rd_chunks: u32,
) {
    let epoch = current_epoch(dim);
    INGEST_ACTOR.with_queue(|q| {
        q.push_evict(
            dim.to_owned(),
            EvictReq {
                epoch,
                cam,
                active_radii,
                rd_chunks,
            },
        );
    });
}

fn empty_section(pos: OctreeSectionPos, complete: bool) -> BuiltSection {
    BuiltSection::empty(pos, complete)
}

/// Whether a finished job leaves more schedulable work at its target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DistantCoverage {
    Complete,
    /// At least one column has no surface sample or usable authoritative reduction.
    Unavailable,
    Incomplete,
}

/// `DS_MESH_ORACLE=1`: run the reference mesher beside the palette mesher on every section.
fn mesh_oracle_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DS_MESH_ORACLE").is_some())
}

pub(crate) fn pick_distant_target(
    dim: &str,
    cache: &mut crate::render_bridge::DesiredCache,
    legacy: &crate::lod::DimensionLodStore,
    custom: Option<(
        &Arc<dyn crate::api::LodWorldGenerator>,
        std::ops::RangeInclusive<u8>,
    )>,
    in_flight: &HashSet<SectionPos>,
    disk_probed_limit: usize,
) -> Option<(SectionPos, crate::DistantTarget)> {
    // PENDING before STATUS: the actor publishes coverage, then releases pending, so a target
    // missing from this pending read is already in the coverage read after it.
    let pending: Option<HashSet<SectionPos>> = PENDING_DISTANT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(dim)
        .filter(|s| !s.is_empty())
        .map(|s| in_flight.union(s).copied().collect());
    let coverage = STATUS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(dim)
        .map(|s| Arc::clone(&s.coverage));
    let effective_in_flight = pending.as_ref().unwrap_or(in_flight);
    crate::pick_distant_target_within(
        cache,
        legacy,
        custom,
        effective_in_flight,
        coverage.as_deref(),
        disk_probed_limit,
    )
}

pub(crate) fn invalidate_coarse_target(dim: &str, pos: SectionPos) {
    INGEST_ACTOR.with_queue(|q| {
        q.push_control(ControlCmd::InvalidateCoarse(dim.to_owned(), pos));
    });
}

pub(crate) fn set_y_bounds(dim: &str, bounds: (i32, i32)) {
    INGEST_ACTOR.with_queue(|q| {
        q.push_control(ControlCmd::SetYBounds(dim.to_owned(), bounds));
    });
}

/// G4: enqueue the palette-indexed [`ColumnGrid`] of one finished distant-generation job onto the
/// background ingest actor. Translates the grid's deduplicated palettes once under `MAPPER` so the
/// actor never touches `ServerHost`. Returns `(coverage, non_void_columns_written)`.
pub(crate) fn ingest_distant(
    host: &dyn ServerHost,
    dim: &str,
    pos: SectionPos,
    cells: &[(usize, usize)],
    grid: Option<Arc<ColumnGrid>>,
    grid_cell_origin: (usize, usize),
    outcome: GenOutcome,
) -> (DistantCoverage, usize) {
    let epoch = current_epoch(dim);
    let Some(grid) = grid else {
        if pos.detail > 0 && outcome == GenOutcome::Complete {
            PENDING_DISTANT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry(dim.to_owned())
                .or_default()
                .insert(pos);
            INGEST_ACTOR.with_queue(|q| {
                q.push_distant(QueuedDistant {
                    epoch,
                    dim: dim.to_owned(),
                    pos,
                    cells: Vec::new(),
                    grid: None,
                    grid_cell_origin,
                    block_ids: Vec::new(),
                    biome_ids: Vec::new(),
                    canopy: Vec::new(),
                    water_block: 0,
                    outcome,
                });
            });
            return (DistantCoverage::Unavailable, 0);
        }
        let cov = if pos.detail == 0 {
            DistantCoverage::Complete
        } else {
            DistantCoverage::Incomplete
        };
        return (cov, 0);
    };

    // Resolve default states against `ServerHost` outside `MAPPER`'s lock, then insert under it.
    let water_state = host
        .block_key("minecraft:water")
        .and_then(|key| resolve_default_state(host, key));
    let palette_states: Vec<Option<BlockState>> = grid
        .blocks()
        .iter()
        .map(|state| resolve_default_state(host, state.block()))
        .collect();
    let canopy_kinds: Vec<Option<crate::canopy::CanopyKind>> = grid
        .biomes()
        .iter()
        .map(|key| crate::canopy::canopy_for_biome(key.identifier().as_str()))
        .collect();
    let leaf_states: HashMap<&'static str, BlockState> = canopy_kinds
        .iter()
        .flatten()
        .filter_map(|k| {
            let key = host.block_key(&format!("minecraft:{}", k.leaves))?;
            Some((k.leaves, resolve_default_state(host, key)?))
        })
        .collect();
    let unique_states: HashSet<BlockState> = water_state
        .into_iter()
        .chain(palette_states.iter().copied().flatten())
        .chain(leaf_states.values().copied())
        .collect();
    let state_ids = resolve_states_via_mapper(host, unique_states);
    let water_block = water_state
        .and_then(|s| state_ids.get(&s).copied())
        .unwrap_or(0);
    let block_ids: Vec<u32> = palette_states
        .into_iter()
        .map(|s| s.and_then(|st| state_ids.get(&st).copied()).unwrap_or(0))
        .collect();
    let canopy: Vec<Option<(crate::canopy::CanopyKind, u32)>> = canopy_kinds
        .into_iter()
        .map(|k| {
            let k = k?;
            let id = state_ids.get(leaf_states.get(k.leaves)?).copied()?;
            Some((k, id))
        })
        .collect();
    let biome_ids: Vec<u16> = {
        let mut mapper = MAPPER.lock().unwrap_or_else(|e| e.into_inner());
        grid.biomes()
            .iter()
            .map(|key| mapper.biome(key.identifier().as_str()))
            .collect()
    };

    let need_bounds = STATUS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(dim)
        .is_none_or(|s| s.y_bounds.is_none());
    if need_bounds
        && let Some((min_y, height)) = host.level(dim).and_then(|level| level.height(host))
    {
        set_y_bounds(dim, (min_y, min_y + height));
    }

    let written = cells.len();
    PENDING_DISTANT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(dim.to_owned())
        .or_default()
        .insert(pos);
    INGEST_ACTOR.with_queue(|q| {
        q.push_distant(QueuedDistant {
            epoch,
            dim: dim.to_owned(),
            pos,
            cells: cells.to_vec(),
            grid: Some(grid),
            grid_cell_origin,
            block_ids,
            biome_ids,
            canopy,
            water_block,
            outcome,
        });
    });

    let cov = if outcome == GenOutcome::Complete {
        DistantCoverage::Complete
    } else {
        DistantCoverage::Incomplete
    };
    (cov, written)
}

/// Hand up to `limit` changed sections of every dimension to the I/O worker (it coalesces newer
/// saves of one section). During ticks (`limit < usize::MAX`) this never blocks on the ingest
/// actor; at shutdown (`limit == usize::MAX`) it queues `DrainSavesAll` behind all pending work
/// and waits on a sequence-stamped barrier so every dirty section is written. Returns
/// `Err(ActorFailed)` if the ingest actor panicked so world close can log what could not be saved.
pub fn flush_saves(io: &LodIoWorker, world_dir: &Path, limit: usize) -> Result<usize, ActorFailed> {
    flush_saves_on(&INGEST_ACTOR, io, world_dir, limit)
}

fn flush_saves_on(
    actor: &IngestActor,
    io: &LodIoWorker,
    world_dir: &Path,
    limit: usize,
) -> Result<usize, ActorFailed> {
    if actor.is_dead() {
        return Err(ActorFailed);
    }
    if limit == 0 {
        return Ok(0);
    }
    if limit == usize::MAX {
        actor.with_queue(|q| {
            let up_to_seq = q.next_seq;
            q.drain_control
                .push_back(DrainCmd::DrainSavesAll { up_to_seq });
        });
        actor.barrier()?;
    } else {
        actor.with_queue(|q| q.push_control(ControlCmd::DrainSavesBudget(limit)));
    }
    let batch: Vec<ReadySave> = {
        let mut ready = READY_SAVES.lock().unwrap_or_else(|e| e.into_inner());
        let n = ready.len().min(limit);
        ready.drain(..n).collect()
    };
    let queued = batch.len();
    for item in batch {
        io.save_octree_section(
            world_dir.to_owned(),
            item.dim,
            item.section,
            item.mapping,
            item.complete,
        );
    }
    Ok(queued)
}

/// Ask disk for stored octree sections covering the desired leaves across the full configured
/// render distance, paced by `cursor` and bounded by `budget`.
pub fn request_stored_sections_for_leaves(
    io: &LodIoWorker,
    world_dir: &Path,
    dim: &str,
    leaves: &[SectionPos],
    cursor: &mut usize,
    budget: usize,
) -> usize {
    if budget == 0 || *cursor >= leaves.len() {
        return 0;
    }
    const Y_SECTIONS: std::ops::RangeInclusive<i32> = -2..=9;
    let present = STATUS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(dim)
        .map(|s| Arc::clone(&s.present_sections));
    let mut region_exists_cache: HashMap<std::path::PathBuf, bool> = HashMap::new();
    let mut positions = Vec::new();
    {
        let mut req_map = REQUESTED_DISK.lock().unwrap_or_else(|e| e.into_inner());
        let requested = req_map.entry(dim.to_owned()).or_default();
        let mut resident_leaves = 0u64;
        while let Some(leaf) = leaves.get(*cursor) {
            // Every candidate of the leaf already present: a re-scan of resident data.
            let mut resident = true;
            let level = leaf.detail.min(crate::octree::MAX_OCTREE_DETAIL);
            let span = 2i32 << (leaf.detail - level);
            let (sx0, sz0) = (leaf.x * span, leaf.z * span);
            for sx in sx0..sx0 + span {
                for sz in sz0..sz0 + span {
                    for sy in (Y_SECTIONS.start() >> level)..=(Y_SECTIONS.end() >> level) {
                        let mut cur = Some(OctreeSectionPos::new(level, sx, sy, sz));
                        while let Some(candidate) = cur {
                            if present.as_deref().is_some_and(|p| p.contains(&candidate)) {
                                break;
                            }
                            resident = false;
                            if !requested.contains(&candidate) {
                                let path =
                                    crate::storage::octree_region_path(world_dir, dim, candidate);
                                let exists = *region_exists_cache
                                    .entry(path)
                                    .or_insert_with_key(|p| p.exists());
                                if !exists {
                                    requested.insert(candidate);
                                    cur = candidate.parent();
                                    continue;
                                }
                                if positions.len() >= budget {
                                    drop(req_map);
                                    crate::fill_trace::record_disk_resident(resident_leaves);
                                    let count = positions.len();
                                    for pos in positions {
                                        io.load_octree_section(
                                            world_dir.to_owned(),
                                            dim.to_owned(),
                                            pos,
                                        );
                                    }
                                    return count;
                                }
                                requested.insert(candidate);
                                positions.push(candidate);
                            }
                            cur = candidate.parent();
                        }
                    }
                }
            }
            resident_leaves += u64::from(resident);
            *cursor += 1;
        }
        crate::fill_trace::record_disk_resident(resident_leaves);
    }
    let count = positions.len();
    for pos in positions {
        io.load_octree_section(world_dir.to_owned(), dim.to_owned(), pos);
    }
    count
}

/// Adopt sections the I/O worker finished loading, translating their ids to this session's
/// without holding `MAPPER`'s lock across host calls, then handing them to the ingest actor.
pub fn adopt_loaded(host: &dyn ServerHost, io: &LodIoWorker) {
    let loaded = io.drain_octree_responses();
    if loaded.is_empty() {
        return;
    }
    let mut entries = Vec::with_capacity(loaded.len());
    for l in loaded {
        if host.level(&l.dimension).is_none() {
            continue;
        }
        let epoch = current_epoch(&l.dimension);
        let section =
            remap_section_via_mapper(host, &l.section, &l.mapping.blocks, &l.mapping.biomes);
        entries.push((epoch, l.dimension, section, l.complete));
    }
    if !entries.is_empty() {
        INGEST_ACTOR.with_queue(|q| q.push_control(ControlCmd::AdoptLoaded(entries)));
    }
}

/// Client side of `octree_sync`: adopt what the server sent and ask for sections around `center`
/// that the store lacks (at most `budget` new requests; a cached timestamp is not tracked).
pub fn client_sync(
    host: &mut dyn ClientHost,
    dim: &str,
    center: [f64; 3],
    radius: i32,
    budget: usize,
) {
    let events = crate::network::octree_sync::drain_client_events();
    let mut cmds = Vec::new();
    for event in events {
        let (level, section, mapping) = match event {
            ClientEvent::Section {
                level,
                section,
                mapping,
            }
            | ClientEvent::PartialUpdate {
                level,
                section,
                mapping,
            } => (level, section, mapping),
            ClientEvent::Lost { level, pos } | ClientEvent::Failed { level, pos, .. } => {
                cmds.push(ControlCmd::SyncLost(level, pos));
                continue;
            }
            ClientEvent::Config(_) | ClientEvent::UpToDate { .. } => continue,
        };
        let blocks = mapping
            .iter()
            .filter(|e| e.kind == 0)
            .map(|e| (e.id, e.name.clone()))
            .collect();
        let biomes = mapping
            .iter()
            .filter(|e| e.kind == 1)
            .map(|e| (e.id as u16, e.name.clone()))
            .collect();
        let epoch = current_epoch(&level);
        let section = remap_section_via_mapper(host, &section, &blocks, &biomes);
        cmds.push(ControlCmd::SyncSection(SyncSectionReq {
            epoch,
            dim: level,
            section,
        }));
    }
    if !cmds.is_empty() {
        INGEST_ACTOR.with_queue(|q| {
            for cmd in cmds {
                q.push_control(cmd);
            }
        });
    }

    let present = STATUS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(dim)
        .map(|s| Arc::clone(&s.present_sections));
    let mut want = Vec::new();
    {
        let mut req_map = REQUESTED_DISK.lock().unwrap_or_else(|e| e.into_inner());
        let requested = req_map.entry(dim.to_owned()).or_default();
        let edge = crate::octree::SECTION_EDGE as f64;
        let (cx, cz) = (
            (center[0] / edge).floor() as i32,
            (center[2] / edge).floor() as i32,
        );
        'scan: for sx in cx - radius..=cx + radius {
            for sz in cz - radius..=cz + radius {
                for sy in -2..=9 {
                    let pos = OctreeSectionPos::new(0, sx, sy, sz);
                    if present.as_deref().is_some_and(|p| p.contains(&pos))
                        || !requested.insert(pos)
                    {
                        continue;
                    }
                    want.push(pos);
                    if want.len() >= budget {
                        break 'scan;
                    }
                }
            }
        }
    }
    for pos in want {
        crate::network::octree_sync::client_send_request(host, dim, pos, None);
    }
}

static PLAYER_XZ: Mutex<Vec<(PlayerRef, (i32, i32))>> = Mutex::new(Vec::new());

/// Block `(x, z)` of every player, as last recorded by the server tick.
pub fn player_positions_xz() -> Vec<(i32, i32)> {
    PLAYER_XZ
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(_, xz)| *xz)
        .collect()
}

/// The server tick records where each player is, for the sync distance checks.
pub fn set_player_positions(positions: Vec<(PlayerRef, (i32, i32))>) {
    *PLAYER_XZ.lock().unwrap_or_else(|e| e.into_inner()) = positions;
}

/// What `octree_sync` serves from: the pipeline's own sections, named by block and biome.
struct PipelineSource;

/// Answers to [`ControlCmd::ServeSection`], `(token, section if newer)`, taken by the server tick.
static SERVED: Mutex<Vec<(u64, Option<OctreeSectionDto>)>> = Mutex::new(Vec::new());

/// The wire form of a stored section.
fn section_dto(sec: &OctreeSection) -> Option<OctreeSectionDto> {
    let (entries, _) = MAPPER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .mapping_of(sec);
    OctreeSectionDto::from_section(sec, &entries, DEFAULT_OCTREE_COMPRESSION, 0).ok()
}

impl ServerSource<PlayerRef> for PipelineSource {
    fn section_timestamp(&self, level: &str, pos: OctreeSectionPos) -> Option<i64> {
        let reply = Arc::new((Mutex::new(None), Condvar::new()));
        INGEST_ACTOR.with_queue(|q| {
            q.push_control(ControlCmd::QueryTimestamp(
                level.to_owned(),
                pos,
                Arc::clone(&reply),
            ));
        });
        let (lock, cv) = &*reply;
        let mut ans = lock.lock().unwrap_or_else(|e| e.into_inner());
        while ans.is_none() && !INGEST_ACTOR.is_dead() {
            let (next, _) = cv
                .wait_timeout(ans, Duration::from_millis(25))
                .unwrap_or_else(|e| e.into_inner());
            ans = next;
        }
        ans.take().flatten()
    }

    fn section_dto(&self, level: &str, pos: OctreeSectionPos) -> Option<OctreeSectionDto> {
        let reply = Arc::new((Mutex::new(None), Condvar::new()));
        INGEST_ACTOR.with_queue(|q| {
            q.push_control(ControlCmd::QueryDto(
                level.to_owned(),
                pos,
                Arc::clone(&reply),
            ));
        });
        let (lock, cv) = &*reply;
        let mut ans = lock.lock().unwrap_or_else(|e| e.into_inner());
        while ans.is_none() && !INGEST_ACTOR.is_dead() {
            let (next, _) = cv
                .wait_timeout(ans, Duration::from_millis(25))
                .unwrap_or_else(|e| e.into_inner());
            ans = next;
        }
        ans.take().flatten()
    }

    fn begin_section(
        &self,
        level: &str,
        pos: OctreeSectionPos,
        client_timestamp: Option<i64>,
        token: u64,
    ) -> bool {
        if INGEST_ACTOR.is_dead() {
            return false;
        }
        INGEST_ACTOR.with_queue(|q| {
            q.push_control(ControlCmd::ServeSection(
                level.to_owned(),
                pos,
                client_timestamp,
                token,
            ));
        });
        true
    }

    fn take_answers(&self) -> Vec<(u64, Option<OctreeSectionDto>)> {
        std::mem::take(&mut *SERVED.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn player_block_xz(&self, player: PlayerRef) -> Option<(i32, i32)> {
        PLAYER_XZ
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(p, _)| *p == player)
            .map(|(_, xz)| *xz)
    }
}

/// Serve octree sections to connected players (call once when the server starts).
pub fn install_sync_source() {
    crate::network::octree_sync::install_server_source(Arc::new(PipelineSource));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_words_place_tiles_and_decode_flags() {
        use crate::bakery::{BakedFace, MODEL_PACK_SKIP_PLANT};
        use model_bits::*;
        let mut atlas = vec![0u8; ATLAS_SIDE * ATLAS_SIDE * 4];
        let mut m = BakedModel {
            flags: MODEL_TRANSLUCENT | MODEL_PACK_SKIP_PLANT,
            shade: true,
            dh_material: 12,
            mc_entity: 77,
            light_emission: 9,
            ..BakedModel::default()
        };
        let face = |tile: Option<u32>, texel: u32| BakedFace {
            exists: true,
            cutout: true,
            tile,
            texels: [texel; 64],
            average: [10, 20, 30, 255],
            ..BakedFace::default()
        };
        // Tile 129: second row, second column; past ATLAS_FACES: flat colour.
        m.faces[0] = face(Some(129), 0x1122_3344);
        m.faces[1] = face(Some(ATLAS_FACES as u32), 0x5566_7788);
        m.faces[2].tint = BakedTint::Constant([1, 2, 3]);
        let w = model_words(0, &m, &mut atlas);
        assert_eq!(w[0] & 0xFFFF, 129);
        assert_eq!(w[0] & (FACE_EXISTS | FACE_CUTOUT), FACE_EXISTS | FACE_CUTOUT);
        assert_eq!(w[1], pack_rgba([10, 20, 30, 255]));
        assert_eq!(w[3] & 0xFFFF, NO_TILE, "a tile past the atlas falls back to flat colour");
        assert_eq!((w[6] >> TINT_SHIFT) & 7, BakedTint::Constant([0; 3]).kind());
        assert_eq!(w[20], pack_rgba([1, 2, 3, 255]));
        let at = |x: usize, y: usize| {
            let i = (y * ATLAS_SIDE + x) * 4;
            u32::from_le_bytes(atlas[i..i + 4].try_into().unwrap())
        };
        // Tile 129 covers texels (8..16, 8..16) and nothing else was painted.
        assert_eq!((at(8, 8), at(15, 15)), (0x1122_3344, 0x1122_3344));
        assert_eq!((at(7, 8), at(16, 8), at(8, 16)), (0, 0, 0));
        assert_eq!(atlas.chunks(4).filter(|t| t != &[0; 4]).count(), 64);
        let flags = w[18];
        assert_ne!(flags & TRANSLUCENT, 0);
        assert_ne!(flags & PACK_SKIP_PLANT, 0);
        assert_ne!(flags & SHADE, 0);
        assert_eq!(flags & WATER, 0);
        assert_eq!((flags >> MATERIAL_SHIFT) & 0xFF, 12);
        assert_eq!((flags >> EMISSION_SHIFT) & 0xF, 9);
        assert_eq!(w[19], 77);
    }

    #[test]
    fn gpu_samples_become_a_column_grid() {
        let mut raw = crate::far_ring::RawTile::empty();
        raw.put(0, 70.6, "minecraft:plains");
        raw.put(1, 40.2, "minecraft:ocean");
        let g = crate::gen_worker::GpuGrid {
            origin: [8, 8],
            step: 16,
            side: 2,
            raw,
        };
        let mut host = mod_api::testing::FakeHost::new();
        let grid = grid_from_gpu_with(&g, |name| {
            Some(host.registries.block_state(&format!("minecraft:{name}")))
        })
        .expect("grid");
        assert_eq!(grid.column_surface_y(0, 0), Some(71));
        assert_eq!(grid.column_water_y(0, 0), None);
        assert_eq!(grid.column_surface_y(1, 0), Some(41));
        assert_eq!(grid.column_water_y(1, 0), Some(63));
        assert_eq!(
            grid.column_spans(1, 0).last().map(|s| (s.y0, s.y1)),
            Some((41, 63))
        );
        assert_eq!(grid.column_surface_y(0, 1), None);
        assert!(grid.column_spans(0, 1).is_empty());
    }
    /// Actor cost of one GPU grid per level (`cargo test --release -p distantsunrises --lib
    /// gpu_grid_ingest_timing -- --ignored --nocapture`): half land at y 70, half ocean floor 30.
    #[test]
    #[ignore]
    fn gpu_grid_ingest_timing() {
        let mut host = mod_api::testing::FakeHost::new();
        for level in [0u8, 1, 2] {
            let mut store = crate::octree_ingest::OctreeIngestStore::default();
            store.set_y_bounds((-64, 320));
            let mut total = std::time::Duration::ZERO;
            let n = 16;
            for k in 0..n {
                let mut raw = crate::far_ring::RawTile::empty();
                for i in 0..64 * 64 {
                    let land = (i % 64) < 32;
                    raw.put(
                        i,
                        if land { 70.3 } else { 30.2 },
                        if land {
                            "minecraft:plains"
                        } else {
                            "minecraft:deep_ocean"
                        },
                    );
                }
                let step = 1 << level;
                let pos = SectionPos::new(level, k, 0);
                let (ox, oz) = pos.block_origin();
                let g = crate::gen_worker::GpuGrid {
                    origin: [ox + step / 2, oz + step / 2],
                    step,
                    side: 64,
                    raw,
                };
                let grid = grid_from_gpu_with(&g, |name| {
                    Some(host.registries.block_state(&format!("minecraft:{name}")))
                })
                .expect("grid");
                let block_ids: Vec<u32> = (1..=grid.blocks().len() as u32).collect();
                let biome_ids: Vec<u16> = (0..grid.biomes().len() as u16).collect();
                let canopy = vec![None; grid.biomes().len()];
                let cells: Vec<(usize, usize)> =
                    (0..64).flat_map(|z| (0..64).map(move |x| (x, z))).collect();
                let t = std::time::Instant::now();
                store.ingest_column_grid(
                    pos,
                    &cells,
                    &grid,
                    (0, 0),
                    &block_ids,
                    &biome_ids,
                    &canopy,
                    2,
                    &|id| if id == 2 { 1 } else { 15 },
                );
                total += t.elapsed();
            }
            eprintln!("level {level}: {:?} per grid", total / n as u32);
        }
    }

    /// An all-deep-ocean GPU grid must mesh into a visible sea surface at every level.
    #[test]
    fn deep_ocean_gpu_grid_meshes_a_sea_surface() {
        use crate::bakery::{
            MODEL_BIOME_COLOURED, MODEL_CULLS_SAME, MODEL_FLUID, MODEL_FULLY_OPAQUE,
            MODEL_TRANSLUCENT, ModelLookup, ModelMeta,
        };
        use crate::octree::{Face, NeighborBorders};
        struct M;
        impl ModelLookup for M {
            fn meta(&self, id: u32) -> ModelMeta {
                match id {
                    2 => ModelMeta {
                        model_id: 2,
                        flags: MODEL_TRANSLUCENT
                            | MODEL_FLUID
                            | MODEL_CULLS_SAME
                            | MODEL_BIOME_COLOURED,
                        face_exists: 0x3F,
                        face_occludes: 0,
                        light_emission: 0,
                    },
                    0 => ModelMeta::EMPTY,
                    _ => ModelMeta {
                        model_id: id,
                        flags: MODEL_FULLY_OPAQUE,
                        face_exists: 0x3F,
                        face_occludes: 0x3F,
                        light_emission: 0,
                    },
                }
            }
            fn water_model_id(&self) -> Option<u32> {
                Some(2)
            }
        }
        let mut host = mod_api::testing::FakeHost::new();
        for level in [0u8, 1, 2] {
            let mut store = crate::octree_ingest::OctreeIngestStore::default();
            store.set_y_bounds((-64, 320));
            let mut raw = crate::far_ring::RawTile::empty();
            for i in 0..64 * 64 {
                raw.put(i, 30.4, "minecraft:deep_ocean");
            }
            let step = 1 << level;
            let pos = SectionPos::new(level, 3, 0);
            let (ox, oz) = pos.block_origin();
            let g = crate::gen_worker::GpuGrid {
                origin: [ox + step / 2, oz + step / 2],
                step,
                side: 64,
                raw,
            };
            let grid = grid_from_gpu_with(&g, |name| {
                Some(host.registries.block_state(&format!("minecraft:{name}")))
            })
            .expect("grid");
            let block_ids: Vec<u32> = (1..=grid.blocks().len() as u32).collect();
            let biome_ids: Vec<u16> = (0..grid.biomes().len() as u16).collect();
            let canopy = vec![None; grid.biomes().len()];
            let cells: Vec<(usize, usize)> =
                (0..64).flat_map(|z| (0..64).map(move |x| (x, z))).collect();
            store.ingest_column_grid(
                pos,
                &cells,
                &grid,
                (0, 0),
                &block_ids,
                &biome_ids,
                &canopy,
                2,
                &|id| if id == 2 { 1 } else { 15 },
            );
            let (mut opaque, mut translucent, mut up) = (0, 0, 0);
            for p in store.section_positions() {
                let Some(s) = store.section(p).filter(|s| !s.is_empty()) else {
                    continue;
                };
                let borders = NeighborBorders::from_neighbors(
                    Face::ALL.map(|face| store.section(p.neighbor(face))),
                );
                let q = crate::mesh::mesh_octree_section(s, &borders, &M);
                opaque += q.opaque.len();
                translucent += q.translucent.len();
                up += q
                    .translucent
                    .iter()
                    .filter(|q| q.face() == Face::PosY.id())
                    .count();
            }
            eprintln!(
                "level {level}: opaque {opaque} translucent {translucent} water-top {up} sections {}",
                store.section_positions().len()
            );
            assert!(up > 0, "level {level}: no sea surface");
        }
    }

    use crate::config::DhConfig;
    use crate::gpu_arena::test_node_tree;
    use crate::lod::{DimensionLodStore, SECTION_SIZE};
    use crate::octree::MAX_OCTREE_DETAIL;
    use crate::octree_ingest::{ChunkVoxelSource, IngestSource};

    struct FixtureChunk {
        sections: usize,
        bottom_block: u32,
        edit_at_origin: Option<u32>,
    }

    impl ChunkVoxelSource for FixtureChunk {
        type Block = u32;

        fn min_y(&self) -> i32 {
            0
        }
        fn section_count(&self) -> usize {
            self.sections
        }
        fn section_uniform_block(&self, index: usize) -> Option<u32> {
            match index {
                0 if self.edit_at_origin.is_some() => None,
                0 => Some(self.bottom_block),
                _ => Some(0),
            }
        }
        fn block(&self, x: usize, y: i32, z: usize) -> Option<u32> {
            Some(if (x, y, z) == (0, 0, 0) {
                self.edit_at_origin.unwrap_or(self.bottom_block)
            } else {
                self.bottom_block
            })
        }
        fn biome(&self, _: usize, _: i32, _: usize) -> Option<&str> {
            None
        }
        fn light(&self, _: usize, _: i32, _: usize) -> (u8, u8) {
            (15, 0)
        }
    }

    fn coarse_job_grid(leaf: SectionPos) -> ColumnGrid {
        let (x, z) = leaf.block_origin();
        let step = leaf.cell_size();
        let total = SECTION_SIZE * SECTION_SIZE;
        mod_api::__private::build_column_grid(mod_api::__private::ColumnGridParts {
            origin: [x, z],
            step,
            side: SECTION_SIZE,
            blocks: vec![
                mod_api::testing::FakeHost::new()
                    .registries
                    .block_state("minecraft:air");
                4
            ],
            biomes: vec![mod_api::BiomeKey::parse("minecraft:plains").unwrap()],
            column_biomes: vec![Some(0); total],
            column_surface_y: vec![Some(7); total],
            column_water_y: vec![None; total],
            span_offsets: (0..=total).map(|i| i as u32).collect(),
            spans: vec![
                mod_api::ColumnSpan {
                    y0: 0,
                    y1: 7,
                    block: 1,
                };
                total
            ],
        })
        .unwrap()
    }

    fn all_section_cells() -> Vec<(usize, usize)> {
        (0..SECTION_SIZE)
            .flat_map(|cz| (0..SECTION_SIZE).map(move |cx| (cx, cz)))
            .collect()
    }

    fn ingest_test_coarse_grid(
        p: &mut Pipeline,
        dim: &str,
        pos: SectionPos,
        cells: &[(usize, usize)],
        grid: Option<&ColumnGrid>,
        outcome: GenOutcome,
    ) -> DistantCoverage {
        let Some(grid) = grid else {
            if pos.detail > 0 && outcome == GenOutcome::Complete {
                p.stores
                    .entry(dim.to_owned())
                    .or_default()
                    .mark_coarse_target_unavailable(pos);
                return DistantCoverage::Unavailable;
            }
            return DistantCoverage::Incomplete;
        };
        let store = p.stores.entry(dim.to_owned()).or_default();
        store.ingest_column_grid(
            pos,
            cells,
            grid,
            (0, 0),
            &[0, 1, 2, 3],
            &[0],
            &[],
            0,
            &|_| 15,
        );
        let complete = store.coarse_coverage(pos) == [[u64::MAX; 16]; 4];
        {
            let op = p.mapper.opacities_snapshot();
            propagate_with_opacities(p, dim, &op);
        }
        if complete {
            DistantCoverage::Complete
        } else {
            DistantCoverage::Incomplete
        }
    }

    #[test]
    fn neighbour_is_requeued_only_when_the_shared_border_changes() {
        let dim = "test:nb";
        let pos = OctreeSectionPos::new(0, 0, 0, 0);
        let east = pos.neighbor(Face::PosX);
        let mut section = OctreeSection::new(pos);
        section.set(5, 5, 5, Voxel::new(1, 0, 15, 0)); // interior: no border changes
        let mut store = OctreeIngestStore::default();
        assert!(store.adopt_section(section.clone(), true));
        let mut p = Pipeline::default();
        p.stores.insert(dim.into(), store);
        p.meshed.insert(dim.into(), HashSet::from([east]));
        // First queue: every face goes from absent to present, so the neighbour re-meshes.
        p.queue(dim, [pos]);
        assert!(p.dirty[dim].contains(&east));
        p.dirty.clear();
        // Queued again with the same border: the neighbour is left alone.
        p.queue(dim, [pos]);
        assert!(!p.dirty[dim].contains(&east));
        // A voxel on the +X border layer changes what `east` reads.
        let mut edited = section;
        edited.set(31, 5, 5, Voxel::new(1, 0, 15, 0));
        p.stores
            .get_mut(dim)
            .unwrap()
            .sections_mut_for_test()
            .insert(pos, edited);
        p.dirty.clear();
        p.queue(dim, [pos]);
        assert!(p.dirty[dim].contains(&east));
    }

    #[test]
    fn leaf_disk_reload_covers_full_render_distance_with_cursor_and_backpressure() {
        let dim = "minecraft:overworld";
        let mut leaves =
            DimensionLodStore::desired_sections_coarse_to_fine(0.0, 0.0, DhConfig::default());
        leaves.extend([SectionPos::new(5, -3, 2), SectionPos::new(6, 3, -3)]);
        let mut p = Pipeline::default();
        let mut cursor = 0;
        assert!(
            p.collect_stored_requests_for_leaves(dim, &leaves, &mut cursor, 0)
                .is_empty()
        );
        assert_eq!(cursor, 0);
        assert!(p.requested.is_empty());

        let mut expected = HashSet::new();
        for &leaf in &leaves {
            let (x, z) = leaf.block_origin();
            let width = leaf.block_span();
            for detail in leaf.detail.min(MAX_OCTREE_DETAIL)..=MAX_OCTREE_DETAIL {
                let edge = OctreeSectionPos::new(detail, 0, 0, 0).block_span();
                for sx in x.div_euclid(edge)..=(x + width - 1).div_euclid(edge) {
                    for sz in z.div_euclid(edge)..=(z + width - 1).div_euclid(edge) {
                        for sy in (-64i32).div_euclid(edge)..=319i32.div_euclid(edge) {
                            expected.insert(OctreeSectionPos::new(detail, sx, sy, sz));
                        }
                    }
                }
            }
        }
        let mut seen = HashSet::new();
        while cursor < leaves.len() {
            let previous = cursor;
            let batch = p.collect_stored_requests_for_leaves(dim, &leaves, &mut cursor, 20);
            assert!(batch.len() <= 20);
            assert!(cursor > previous || !batch.is_empty());
            if seen.is_empty() {
                let (x, z) = leaves[0].block_origin();
                assert_eq!(batch.len(), 20);
                assert_eq!(batch[0], OctreeSectionPos::new(0, x / 32, -2, z / 32));
                assert_eq!(cursor, 0, "the first leaf is still being drained");
            }
            for pos in batch {
                assert!(seen.insert(pos), "duplicate request for {pos:?}");
            }
        }
        assert_eq!(cursor, leaves.len());
        assert!(
            seen.iter()
                .any(|p| p.detail == 0 && p.x.abs().max(p.z.abs()) > 8)
        );
        assert_eq!(seen, expected);

        // Isolate one fine cell's chain: every other fine cell of this leaf is resident.
        let leaf = [SectionPos::new(0, 0, 0)];
        let fine = OctreeSectionPos::new(0, 0, -2, 0);
        for (resident, want) in [(fine, vec![]), (fine.parent().unwrap(), vec![fine])] {
            let mut p = Pipeline::default();
            let store = p.stores.entry(dim.to_owned()).or_default();
            for &pos in &expected {
                if pos.detail == 0
                    && (0..2).contains(&pos.x)
                    && (0..2).contains(&pos.z)
                    && pos != fine
                {
                    store.adopt_section(OctreeSection::new(pos), true);
                }
            }
            store.adopt_section(OctreeSection::new(resident), true);
            let mut cursor = 0;
            assert_eq!(
                p.collect_stored_requests_for_leaves(dim, &leaf, &mut cursor, 20),
                want
            );
            assert_eq!(cursor, leaf.len());
        }
    }

    #[test]
    fn leaf_disk_reload_recovers_saved_coarse_d1_section_under_high_quality_d0_leaves() {
        use crate::storage::{RegionCache, fresh_tmp_dir};

        let cfg = DhConfig::default();
        let (x, z) = (384, 0);
        let desired = |config| DimensionLodStore::desired_sections_coarse_to_fine(0.0, 0.0, config);
        assert!(desired(cfg).contains(&SectionPos::from_block(1, x, z)));
        let leaves = desired(DhConfig {
            horizontal_quality: 2,
            ..cfg
        });
        assert!(leaves.contains(&SectionPos::from_block(0, x, z)));

        let dim = "minecraft:overworld";
        let dir = fresh_tmp_dir("reload-coarse-section");
        let saved = OctreeSectionPos::new(1, 6, 1, 0);
        let voxel = Voxel::new(1, 0, 15, 0);
        let section = OctreeSection::filled(saved, voxel);
        RegionCache::default()
            .save_octree_section(
                &dir,
                dim,
                &section,
                &OctreeMapping::default(),
                true,
                DEFAULT_OCTREE_COMPRESSION,
            )
            .unwrap();
        let mut p = Pipeline::default();
        let mut cache = RegionCache::default();
        let mut cursor = 0;
        let found: Vec<_> = p
            .collect_stored_requests_for_leaves(dim, &leaves, &mut cursor, usize::MAX)
            .into_iter()
            .filter_map(|pos| cache.load_octree_section(&dir, dim, pos))
            .map(|(section, _, _)| (section.pos, section.get(0, 0, 0)))
            .collect();
        drop(cache);
        std::fs::remove_dir_all(dir).unwrap();
        assert_eq!(cursor, leaves.len());
        assert_eq!(found, [(saved, voxel)]);
    }

    #[test]
    fn flush_saves_before_clear_dimension_persists_dirty_octree_section() {
        use crate::storage::{RegionCache, fresh_tmp_dir};

        let dir = fresh_tmp_dir("unload-flush");
        let io = LodIoWorker::spawn();
        let mut p = Pipeline::default();
        let pos = OctreeSectionPos::new(0, 1, 2, 3);
        let voxel = Voxel::new(1, 0, 15, 0);
        let mut section = OctreeSection::new(pos);
        section.set(0, 0, 0, voxel);
        let (saved, discarded) = ("test:saved", "test:discarded");
        for dim in [saved, discarded] {
            let store = p.stores.entry(dim.into()).or_default();
            store.adopt_section(section.clone(), dim == saved);
            p.unsaved.insert(dim.into(), HashSet::from([pos]));
        }
        p.clear_dimension(discarded);
        let queued = p.flush_saves(&io, &dir, usize::MAX);
        p.clear_dimension(saved);
        io.flush();
        drop(io);
        let [kept, lost] = [saved, discarded]
            .map(|dim| RegionCache::default().load_octree_section(&dir, dim, pos));
        std::fs::remove_dir_all(dir).unwrap();
        assert_eq!(queued, 1);
        let (kept, _, complete) = kept.unwrap();
        assert_eq!(kept.get(0, 0, 0), voxel);
        assert!(complete);
        assert!(lost.is_none());
    }

    #[test]
    fn flush_saves_replaces_complete_terrain_with_partially_sampled_air() {
        use crate::storage::{RegionCache, fresh_tmp_dir};

        let dim = "test:partial-air";
        let pos = OctreeSectionPos::new(0, 0, 0, 0);
        let dir = fresh_tmp_dir("partial-air-overwrite");
        let mut cache = RegionCache::default();
        cache
            .save_octree_section(
                &dir,
                dim,
                &mesh_fixture(pos),
                &OctreeMapping::default(),
                true,
                DEFAULT_OCTREE_COMPRESSION,
            )
            .unwrap();
        let (old, _, complete) = cache.load_octree_section(&dir, dim, pos).unwrap();
        drop(cache);
        let mut p = Pipeline::default();
        let store = p.stores.entry(dim.into()).or_default();
        assert!(store.adopt_section(old.clone(), complete));
        assert!(store.is_section_complete(pos));
        store.replace_section(old); // An unproven server copy supersedes the proof on disk.
        assert!(crate::octree_ingest::ingest_chunk_snapshot(
            store,
            [0, 0],
            &FixtureChunk {
                sections: 1,
                bottom_block: 0,
                edit_at_origin: None,
            },
            &mut |b| b,
            &mut |_| 0,
        ));
        let air = Voxel::air_with_light(15, 0);
        assert!(store.section(pos).unwrap().is_empty());
        assert_eq!(store.section(pos).unwrap().get(3, 3, 3), air);
        assert!(!store.is_section_complete(pos));
        {
            let op = p.mapper.opacities_snapshot();
            propagate_with_opacities(&mut p, dim, &op);
        }
        let io = LodIoWorker::spawn();
        assert!(p.flush_saves(&io, &dir, usize::MAX) > 0);
        io.flush();
        drop(io);
        let (saved, _, complete) = RegionCache::default()
            .load_octree_section(&dir, dim, pos)
            .unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        let mut reopened = OctreeIngestStore::new();
        assert!(reopened.adopt_section(saved, complete));
        assert!(reopened.section(pos).unwrap().is_empty());
        assert_eq!(reopened.section(pos).unwrap().get(3, 3, 3), air);
        assert!(!reopened.is_section_complete(pos));
    }

    #[test]
    fn reingesting_one_loaded_chunk_keeps_complete_tile_for_save_and_handoff() {
        use crate::storage::{RegionCache, fresh_tmp_dir};

        let dim = "test:complete-chunk-reingest";
        let pos = OctreeSectionPos::new(0, 0, 0, 0);
        let mut p = Pipeline::default();
        let ingest = |p: &mut Pipeline, chunk, bottom_block, edit_at_origin| {
            assert!(ingest_chunk_snapshot(
                p.stores.entry(dim.into()).or_default(),
                chunk,
                &FixtureChunk {
                    sections: 2,
                    bottom_block,
                    edit_at_origin,
                },
                &mut |b| b,
                &mut |_| 0,
            ));
        };
        for chunk in [[0, 0], [1, 0], [0, 1], [1, 1]] {
            ingest(&mut p, chunk, 1, None);
        }
        assert!(p.stores[dim].is_section_complete(pos));
        {
            let op = p.mapper.opacities_snapshot();
            propagate_with_opacities(&mut p, dim, &op);
        }
        let before = p.stores[dim].section(pos).unwrap().revision;
        p.unsaved.get_mut(dim).unwrap().clear();
        drain_fixture_meshes(&mut p, dim);

        ingest(&mut p, [0, 0], 1, None);
        assert!(p.stores[dim].is_section_complete(pos));
        assert_eq!(p.stores[dim].section(pos).unwrap().revision, before);
        {
            let op = p.mapper.opacities_snapshot();
            propagate_with_opacities(&mut p, dim, &op);
        }
        assert!(p.unsaved[dim].is_empty());

        for (bottom_block, edit, expected) in [(1, Some(2), 2), (0, None, 0)] {
            ingest(&mut p, [0, 0], bottom_block, edit);
            let store = &p.stores[dim];
            assert!(store.is_section_complete(pos));
            assert_eq!(store.voxel_at(0, 0, 0).block_id(), expected);
            assert_eq!(store.voxel_at(1, 0, 0).block_id(), bottom_block);
            for (x, z) in [(16, 0), (0, 16), (16, 16)] {
                assert_eq!(store.voxel_at(x, 0, z).block_id(), 1);
            }
            {
                let op = p.mapper.opacities_snapshot();
                propagate_with_opacities(&mut p, dim, &op);
            }
            let meshes = drain_fixture_meshes(&mut p, dim);
            let leaf = meshes
                .iter()
                .find(|m| m.level == 0 && m.pos == [0; 3])
                .unwrap();
            assert!(leaf.complete && !leaf.is_empty());
        }

        let dir = fresh_tmp_dir("complete-chunk-reingest");
        let io = LodIoWorker::spawn();
        assert!(p.flush_saves(&io, &dir, usize::MAX) > 0);
        io.flush();
        drop(io);
        let (saved, _, complete) = RegionCache::default()
            .load_octree_section(&dir, dim, pos)
            .unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        assert!(complete);
        assert_eq!(
            saved.to_dense(),
            p.stores[dim].section(pos).unwrap().to_dense()
        );
    }

    fn mesh_fixture(pos: OctreeSectionPos) -> OctreeSection {
        let mut terrain = OctreeSection::new(pos);
        terrain.set(3, 3, 3, Voxel::new(1, 0, 15, 0));
        terrain
    }

    fn drain_fixture_meshes(p: &mut Pipeline, dim: &str) -> Vec<BuiltSection> {
        use crate::bakery::ModelMeta;
        p.meta_snapshot = Arc::new(MetaTable {
            water_model_id: None,
            metas: vec![
                ModelMeta::EMPTY,
                ModelMeta {
                    model_id: 1,
                    face_exists: 0x3f,
                    face_occludes: 0x3f,
                    ..ModelMeta::EMPTY
                },
                ModelMeta {
                    model_id: 2,
                    face_exists: 0x3f,
                    face_occludes: 0x3f,
                    ..ModelMeta::EMPTY
                },
            ],
        });
        let mut submitted = Vec::new();
        while !p.dirty[dim].is_empty() {
            let dispatched = p.dispatch_meshes(dim, 0);
            submitted.extend(
                dispatched
                    .empty_submissions
                    .into_iter()
                    .map(|(_, built)| built),
            );
            let done = dispatched.jobs.into_iter().map(MeshJob::build).collect();
            p.apply_mesh_completions(Some(dim), done, |_, built| submitted.push(built));
        }
        submitted
    }

    #[test]
    fn cache_only_reopen_hands_off_to_terrain_child_with_seven_air_siblings() {
        use crate::storage::{RegionCache, fresh_tmp_dir};

        let dim = "test:cache-only";
        let parent = OctreeSectionPos::new(1, 0, 0, 0);
        let kids = parent.children().unwrap();
        let terrain = kids[0];
        let positions = [parent].into_iter().chain(kids);
        let dir = fresh_tmp_dir("cache-only-handoff");

        // Represent air replacing a previous nonempty slot as well as new empty records.
        RegionCache::default()
            .save_octree_section(
                &dir,
                dim,
                &mesh_fixture(kids[7]),
                &OctreeMapping::default(),
                true,
                DEFAULT_OCTREE_COMPRESSION,
            )
            .unwrap();
        let mut p = Pipeline::default();
        let store = p.stores.entry(dim.into()).or_default();
        for pos in positions.clone() {
            let section = if pos == parent || pos == terrain {
                mesh_fixture(pos)
            } else {
                OctreeSection::new(pos)
            };
            assert!(store.adopt_section(section, true));
        }
        p.unsaved.insert(dim.into(), positions.clone().collect());
        {
            let io = LodIoWorker::spawn();
            assert_eq!(p.flush_saves(&io, &dir, usize::MAX), 9);
            io.flush();
        }

        let mut reopened = Pipeline::default();
        let io = LodIoWorker::spawn();
        for pos in positions {
            io.load_octree_section(dir.clone(), dim.into(), pos);
        }
        io.flush();
        let loaded = io.drain_octree_responses();
        drop(io);
        std::fs::remove_dir_all(dir).unwrap();
        assert_eq!(loaded.len(), 9);
        let overwritten = loaded.iter().find(|l| l.section.pos == kids[7]).unwrap();
        assert!(overwritten.complete && overwritten.section.is_empty());
        reopened.adopt_loaded_entries(loaded, |_| true, |_, section, _| section.clone());
        assert_eq!(reopened.dirty[dim].len(), 9);
        let sections = drain_fixture_meshes(&mut reopened, dim);
        assert_eq!(
            sections
                .iter()
                .filter(|s| s.is_empty() && s.complete)
                .count(),
            7
        );
        let tree = test_node_tree(&sections, None);
        let root = OctreeSectionPos::new(1, 0, 0, 0);
        let leaf = OctreeSectionPos::new(0, 0, 0, 0);
        let node = tree.node(root).unwrap();
        assert!(node.has_section);
        assert_eq!(node.children, vec![leaf]);
        assert!(tree.node(leaf).unwrap().has_section);
    }

    #[test]
    fn coarse_children_do_not_certify_stale_parent_bytes() {
        use crate::storage::{RegionCache, fresh_tmp_dir};

        let dim = "test:stale-parent";
        let bounds = (0, 192);
        let parent = OctreeSectionPos::new(2, 0, 0, 0);
        let upper_air = OctreeSectionPos::new(1, 0, 2, 0);
        let mut p = Pipeline::default();
        let store = p.stores.entry(dim.into()).or_default();
        assert!(crate::octree_ingest::ingest_chunk(
            store,
            [0, 0],
            &FixtureChunk {
                sections: 12,
                bottom_block: 1,
                edit_at_origin: None,
            },
            IngestSource::Distant,
            &mut |b| b,
            &mut |_| 0,
        ));
        {
            let op = p.mapper.opacities_snapshot();
            propagate_with_opacities(&mut p, dim, &op);
        }
        assert!(p.unsaved[dim].contains(&parent));
        assert!(p.dirty[dim].contains(&parent));
        let earlier = p.stores[dim].section(parent).unwrap().clone();
        assert!(!earlier.is_empty());
        assert!(!p.stores[dim].is_section_complete(parent));

        let target = SectionPos::from_block(1, 0, 0);
        let store = p.stores.get_mut(dim).unwrap();
        let grid = coarse_job_grid(target);
        store.ingest_column_grid(
            target,
            &all_section_cells(),
            &grid,
            (0, 0),
            &[0, 1, 2, 3],
            &[0],
            &[],
            0,
            &|_| 15,
        );
        assert_eq!(store.y_bounds(), Some(bounds));
        for child in parent.children().unwrap() {
            assert!(store.is_section_complete(child));
        }
        assert!(store.section(upper_air).is_none());
        assert!(store.is_section_complete(upper_air));
        assert!(!store.is_section_complete(parent));
        assert_eq!(store.section(parent).unwrap().revision, earlier.revision);
        {
            let op = p.mapper.opacities_snapshot();
            propagate_with_opacities(&mut p, dim, &op);
        }

        let dir = fresh_tmp_dir("stale-parent");
        let io = LodIoWorker::spawn();
        p.flush_saves(&io, &dir, usize::MAX);
        io.flush();
        drop(io);
        let mut cache = RegionCache::default();
        let (saved, _, complete) = cache.load_octree_section(&dir, dim, parent).unwrap();
        assert_eq!(saved.to_dense(), earlier.to_dense());
        assert!(!complete);
        let (air, _, complete) = cache.load_octree_section(&dir, dim, upper_air).unwrap();
        assert!(air.is_empty() && complete);
        drop(cache);
        std::fs::remove_dir_all(dir).unwrap();

        let sections = drain_fixture_meshes(&mut p, dim);
        let stale = sections
            .iter()
            .find(|s| s.level == 2 && s.pos == [0; 3])
            .unwrap();
        assert!(!stale.is_empty() && !stale.complete);
        let tree = test_node_tree(&sections, Some(bounds));
        let node = tree.node(parent).unwrap();
        assert!(node.has_section);
        assert_eq!(node.children.len(), 4);
    }

    fn adopted_d1_leaf(dim: &str, target: SectionPos) -> Pipeline {
        let mut p = Pipeline::default();
        let store = p.stores.entry(dim.to_owned()).or_default();
        store.set_y_bounds((0, 64));
        for dz in 0..2 {
            for dx in 0..2 {
                let pos = OctreeSectionPos::new(1, target.x * 2 + dx, 0, target.z * 2 + dz);
                assert!(store.adopt_section(mesh_fixture(pos), true));
            }
        }
        assert_eq!(p.stores[dim].coarse_coverage(target), [[u64::MAX; 16]; 4]);
        p
    }

    fn single_distant_target(target: SectionPos) -> crate::DesiredCache {
        crate::DesiredCache {
            center: [0; 2],
            config: DhConfig::default(),
            vanilla_rd_chunks: 0,
            zoom: None,
            split: HashSet::new(),
            list: Arc::from([target]),
            disk_cursor: 0,
            octree_disk_cursor: 0,
            sample_cursor: 0,
            coarse: Default::default(),
        }
    }

    #[test]
    fn scheduler_skips_a_complete_d1_octree_without_a_legacy_row() {
        let dim = "test:invalidated-legacy";
        let target = SectionPos::from_block(1, 384, 0);
        let mut p = adopted_d1_leaf(dim, target);
        let legacy = DimensionLodStore::default();
        let pos = OctreeSectionPos::new(1, 6, 0, 0);
        let before = p.stores[dim].section(pos).unwrap().to_dense();
        assert!(
            crate::pick_distant_target(
                &mut single_distant_target(target),
                &legacy,
                None,
                &HashSet::new(),
                p.stores.get(dim),
            )
            .is_none()
        );

        // A job dispatched before disk adoption must not overwrite the now-complete octree.
        let grid = coarse_job_grid(target);
        assert_eq!(
            ingest_test_coarse_grid(
                &mut p,
                dim,
                target,
                &all_section_cells(),
                Some(&grid),
                GenOutcome::Complete
            ),
            DistantCoverage::Complete
        );
        assert_eq!(p.stores[dim].section(pos).unwrap().to_dense(), before);
        assert!(legacy.sections.is_empty());
    }

    #[test]
    fn scheduler_checks_only_the_legacy_row_for_a_builtin_d5_target() {
        use crate::DistantTarget;
        use crate::lod::{LodColumn, SECTION_CELLS, SOURCE_DISTANT_SURFACE};

        let target = SectionPos::from_block(5, 6144, 0);
        let mut legacy = DimensionLodStore::default();
        let pick = |legacy: &DimensionLodStore| {
            crate::pick_distant_target(
                &mut single_distant_target(target),
                legacy,
                None,
                &HashSet::new(),
                None::<&OctreeIngestStore>,
            )
        };
        let Some((pos, DistantTarget::Builtin(cells))) = pick(&legacy) else {
            panic!("expected a D5 legacy row to be sampled");
        };
        assert_eq!(pos, target);
        assert_eq!(cells.len(), SECTION_CELLS);
        for (i, &cell) in cells.iter().enumerate() {
            assert_eq!(cell, (i % SECTION_SIZE, i / SECTION_SIZE));
        }
        legacy.legacy_terminal_targets.insert(target);
        assert!(pick(&legacy).is_none());
        assert!(legacy.legacy_terminal_targets.remove(&target));

        let row = legacy.get_or_create_mut(target);
        let column = LodColumn {
            solid_top_y: 12,
            solid_bottom_y: 0,
            source: SOURCE_DISTANT_SURFACE,
            ..LodColumn::EMPTY
        };
        for (cx, cz) in cells {
            assert!(row.set_cell(cx, cz, column));
        }
        assert!(pick(&legacy).is_none());
    }

    #[test]
    fn scheduler_checks_only_the_legacy_row_for_an_eligible_custom_generator() {
        use crate::lod::{LodColumn, SOURCE_DISTANT_SURFACE};
        use crate::{
            DistantTarget,
            api::{LodGenOutput, LodGenRequest, LodWorldGenerator},
        };

        struct D1Generator;
        impl LodWorldGenerator for D1Generator {
            fn detail_range(&self) -> std::ops::RangeInclusive<u8> {
                1..=1
            }

            fn generate(&self, _: &LodGenRequest, _: &mut dyn FnMut(LodGenOutput)) {}
        }

        let dim = "test:custom-generator";
        let target = SectionPos::from_block(1, 384, 0);
        let p = adopted_d1_leaf(dim, target);
        let mut state = crate::DhState::default();
        state
            .world_generators
            .insert(dim.into(), Arc::new(D1Generator));
        let generator = &state.world_generators[dim];
        let custom = || Some((generator, generator.detail_range()));
        let mut cache = single_distant_target(target);
        let mut legacy = DimensionLodStore::default();
        let Some((pos, DistantTarget::Custom(selected))) = crate::pick_distant_target(
            &mut cache,
            &legacy,
            custom(),
            &HashSet::new(),
            p.stores.get(dim),
        ) else {
            panic!("octree coverage must not satisfy the registered generator");
        };
        assert_eq!(pos, target);
        assert!(Arc::ptr_eq(&selected, generator));

        let row = legacy.get_or_create_mut(target);
        let column = LodColumn {
            solid_top_y: 12,
            solid_bottom_y: 0,
            source: SOURCE_DISTANT_SURFACE,
            ..LodColumn::EMPTY
        };
        for cz in 0..SECTION_SIZE {
            for cx in 0..SECTION_SIZE {
                assert!(row.set_cell(cx, cz, column));
            }
        }
        assert!(
            crate::pick_distant_target(
                &mut cache,
                &legacy,
                custom(),
                &HashSet::new(),
                None::<&OctreeIngestStore>,
            )
            .is_none()
        );
    }

    #[test]
    fn scheduler_completes_mixed_ring_despite_partial_or_full_legacy_row() {
        use crate::lod::{LodColumn, SOURCE_DISTANT_SURFACE};

        let dim = "test:mixed-ring";
        let bounds = (0, 64);
        let parent = OctreeSectionPos::new(3, 1, 0, 0);
        let [fine, coarse, ..] = parent.children().unwrap();
        let target = SectionPos::from_block(1, 384, 0);
        let cached_cell = target.local_cell(400, 0);

        for full_legacy_row in [false, true] {
            let mut state = crate::DhState::default();
            let cache = crate::ensure_desired_cache(
                &mut state,
                (dim.into(), 0),
                [0.0, 64.0, 0.0],
                DhConfig::default(),
            );
            let leaves = &cache.list;
            cache.sample_cursor = leaves.iter().position(|&pos| pos == target).unwrap();

            let mut legacy = DimensionLodStore::default();
            let row = legacy.get_or_create_mut(target);
            let legacy_voxel = LodColumn {
                solid_top_y: 12,
                solid_bottom_y: 0,
                source: SOURCE_DISTANT_SURFACE,
                ..LodColumn::EMPTY
            };
            for z in 0..SECTION_SIZE {
                for x in 0..SECTION_SIZE {
                    if full_legacy_row || (x, z) == cached_cell {
                        assert!(row.set_cell(x, z, legacy_voxel));
                    }
                }
            }
            assert_eq!(row.get(cached_cell.0, cached_cell.1), legacy_voxel);
            assert_eq!(
                row.populated as usize,
                if full_legacy_row { 4096 } else { 1 }
            );

            let mut p = Pipeline::default();
            let store = p.stores.entry(dim.into()).or_default();
            assert!(store.adopt_section(mesh_fixture(parent), true));
            for sibling in &parent.children().unwrap()[2..4] {
                assert!(store.adopt_section(OctreeSection::new(*sibling), true));
            }
            // Populate the fine leaves chosen by the scheduler, not D1 stand-ins. Only one
            // contains terrain; the air leaves still prove their part of the branch.
            for x in [256, 320] {
                for z in [0, 64] {
                    let leaf = SectionPos::from_block(0, x, z);
                    assert!(leaves.contains(&leaf));
                    for dx in 0..2 {
                        for dz in 0..2 {
                            for sy in 0..2 {
                                let pos = OctreeSectionPos::new(0, x / 32 + dx, sy, z / 32 + dz);
                                let section = if (x, z, dx, dz, sy) == (256, 0, 0, 0, 0) {
                                    mesh_fixture(pos)
                                } else {
                                    OctreeSection::new(pos)
                                };
                                assert!(store.adopt_section(section, true));
                            }
                        }
                    }
                }
            }
            assert!(crate::octree_ingest::ingest_chunk_snapshot(
                store,
                [24, 0],
                &FixtureChunk {
                    sections: 4,
                    bottom_block: 2,
                    edit_at_origin: None,
                },
                &mut |b| b,
                &mut |_| 0,
            ));
            assert_eq!(store.y_bounds(), Some(bounds));
            {
                let op = p.mapper.opacities_snapshot();
                propagate_with_opacities(&mut p, dim, &op);
            }
            let overlap = coarse.children().unwrap()[0];
            let at_live = |store: &OctreeIngestStore| store.section(overlap).unwrap().get(0, 0, 0);
            let live_voxel = at_live(&p.stores[dim]);
            assert_eq!(live_voxel.block_id(), 2);
            p.requeue_dimension(dim);
            let tree = test_node_tree(&drain_fixture_meshes(&mut p, dim), Some(bounds));
            let node = tree.node(parent).unwrap();
            assert!(node.has_section);
            assert!(node.children.is_empty());

            let (pos, crate::DistantTarget::Builtin(cells)) = crate::pick_distant_target(
                cache,
                &legacy,
                None,
                &HashSet::new(),
                p.stores.get(dim),
            )
            .unwrap() else {
                panic!("expected a built-in job");
            };
            assert_eq!(pos, target);
            assert_eq!(cells.len(), SECTION_SIZE * SECTION_SIZE);
            assert!(cells.contains(&cached_cell));

            // Deliver the whole scheduled job normally; loaded terrain cells are resolved from D0.
            let grid = coarse_job_grid(pos);
            let coverage = ingest_test_coarse_grid(
                &mut p,
                dim,
                pos,
                &cells,
                Some(&grid),
                GenOutcome::Complete,
            );
            assert_eq!(coverage, DistantCoverage::Complete);
            let store = &p.stores[dim];
            assert_eq!(store.voxel_at(384, 0, 0).block_id(), 2, "authoritative D0");
            assert_eq!(at_live(store), live_voxel, "authoritative D1 reduction");
            assert_eq!(
                store.section(overlap).unwrap().get(8, 3, 0).block_id(),
                1,
                "existing legacy cell did not suppress sampling"
            );
            assert_eq!(store.coarse_coverage(pos), [[u64::MAX; 16]; 4]);
            for child in &coarse.children().unwrap()[..4] {
                assert!(
                    store.is_section_complete(*child),
                    "all 1024 columns at {child:?}"
                );
            }

            p.requeue_dimension(dim);
            let tree = test_node_tree(&drain_fixture_meshes(&mut p, dim), Some(bounds));
            let node = tree.node(parent).unwrap();
            assert!(node.has_section);
            assert_eq!(node.children.len(), 2);
            assert!(node.children.contains(&fine) && node.children.contains(&coarse));
            let fine_branch = tree.node(fine).unwrap();
            assert!(!fine_branch.has_section);
            assert!(!fine_branch.children.is_empty());
            assert!(!tree.node(fine_branch.children[0]).unwrap().children.is_empty());
            assert!(!tree.node(coarse).unwrap().children.is_empty());
            assert!(tree.node(overlap).unwrap().has_section);
        }
    }

    #[test]
    fn incomplete_coarse_jobs_retry_missing_cells_but_no_surface_is_terminal() {
        let dim = "test:no-surface";
        let target = SectionPos::from_block(1, 384, 0);
        let overlap = OctreeSectionPos::new(1, 6, 0, 0);
        let cached = Voxel::new(2, 0, 15, 0);
        let mut p = Pipeline::default();
        let store = p.stores.entry(dim.into()).or_default();
        store.set_y_bounds((0, 64));
        assert!(store.adopt_section(OctreeSection::filled(overlap, cached), false));

        let mut state = crate::DhState::default();
        let cache = crate::ensure_desired_cache(
            &mut state,
            (dim.into(), 0),
            [0.0, 64.0, 0.0],
            DhConfig::default(),
        );
        cache.sample_cursor = cache.list.iter().position(|&pos| pos == target).unwrap();
        let legacy = DimensionLodStore::default();
        assert!(
            crate::pick_distant_target(
                &mut single_distant_target(target),
                &legacy,
                None,
                &HashSet::from([target]),
                p.stores.get(dim),
            )
            .is_none()
        );
        let pick = |cache: &mut crate::DesiredCache, p: &Pipeline| {
            crate::pick_distant_target(cache, &legacy, None, &HashSet::new(), p.stores.get(dim))
        };

        let (pos, crate::DistantTarget::Builtin(cells)) = pick(cache, &p).unwrap() else {
            panic!("expected a built-in job");
        };
        assert_eq!(pos, target);
        let grid = coarse_job_grid(pos);
        for outcome in [GenOutcome::Error, GenOutcome::Cancelled] {
            assert_eq!(
                ingest_test_coarse_grid(&mut p, dim, pos, &cells, None, outcome),
                DistantCoverage::Incomplete
            );
            assert_eq!(p.stores[dim].coarse_cells_needed(pos), cells);
        }
        assert_eq!(
            ingest_test_coarse_grid(
                &mut p,
                dim,
                pos,
                &cells[..1],
                Some(&grid),
                GenOutcome::Error
            ),
            DistantCoverage::Incomplete
        );
        let (retry, crate::DistantTarget::Builtin(remaining)) = pick(cache, &p).unwrap() else {
            panic!("expected a built-in retry");
        };
        assert_eq!(retry, target);
        assert_eq!(remaining.as_slice(), &cells[1..]);
        let coverage =
            ingest_test_coarse_grid(&mut p, dim, retry, &remaining, None, GenOutcome::Complete);
        assert_eq!(coverage, DistantCoverage::Unavailable);
        let store = p.stores.get_mut(dim).unwrap();
        assert_eq!(store.section(overlap).unwrap().get(8, 3, 0), cached);
        assert!(!store.is_section_complete(overlap));
        assert!(store.coarse_cells_needed(retry).is_empty());
        assert!(store.invalidate_coarse_target(retry));
        assert_eq!(store.coarse_cells_needed(retry), remaining);
        assert_eq!(store.section(overlap).unwrap().get(8, 3, 0), cached);
        store.mark_coarse_target_unavailable(retry);
        p.clear_dimension(dim);
        assert!(!p.stores.contains_key(dim));
        assert_eq!(
            pick(&mut single_distant_target(retry), &p).map(|(pos, _)| pos),
            Some(retry)
        );
    }

    #[test]
    fn clear_all_retires_all_world_maps_and_keeps_process_state() {
        let mut p = Pipeline {
            next_epoch: 7,
            baked: 2,
            models_dirty: true,
            ..Default::default()
        };
        let pos = OctreeSectionPos::new(0, 1, 2, 3);
        for dim in ["test:a", "test:b"] {
            p.stores.insert(dim.into(), OctreeIngestStore::default());
            p.queue(dim, [pos]);
            p.section_epoch.insert((dim.into(), pos), 7);
            p.meshed.insert(dim.into(), HashSet::from([pos]));
            p.unsaved.insert(dim.into(), HashSet::from([pos]));
            p.requested.insert(dim.into(), HashSet::from([pos]));
        }
        p.clear_all();
        assert!(p.stores.is_empty());
        assert!(p.dirty.is_empty());
        assert!(p.section_epoch.is_empty());
        assert!(p.meshed.is_empty());
        assert!(p.unsaved.is_empty());
        assert!(p.requested.is_empty());
        assert_eq!((p.next_epoch, p.baked, p.models_dirty), (7, 2, true));
    }

    #[test]
    fn adopt_loaded_entries_drops_unloaded_dimension_without_recreating_store() {
        let (unloaded, loaded) = ("test:unloaded", "test:loaded");
        let pos = OctreeSectionPos::new(0, 1, 2, 3);
        let entries = [unloaded, loaded].map(|dim| OctreeLoaded {
            dimension: dim.into(),
            section: OctreeSection::new(pos),
            mapping: OctreeMapping::default(),
            complete: dim == unloaded,
        });
        let mut p = Pipeline::default();
        let mut remaps = 0;
        p.adopt_loaded_entries(
            entries.into(),
            |dim| dim == loaded,
            |_, section, _| {
                remaps += 1;
                section.clone()
            },
        );
        assert_eq!(remaps, 1);
        assert!(!p.stores.contains_key(unloaded));
        assert!(!p.dirty.contains_key(unloaded));

        assert!(p.stores[loaded].section(pos).is_some());
        assert!(!p.stores[loaded].is_section_complete(pos));
        assert_eq!(p.dirty[loaded].positions(), HashSet::from([pos]));
    }

    #[test]
    fn a_section_dropped_beyond_a_stale_eviction_limit_is_meshed_once_back_in_range() {
        let dim = "minecraft:overworld";
        // Near (0, 0), where the camera went; the last eviction request still has it far away.
        let pos = OctreeSectionPos::new(0, 0, 2, 0);
        let gone = OctreeSectionPos::new(0, 5, 2, 0);
        let mut p = Pipeline::default();
        let store = p.stores.entry(dim.to_owned()).or_default();
        for at in [pos, gone] {
            store.adopt_section(OctreeSection::filled(at, Voxel::new(1, 0, 15, 0)), true);
        }
        p.evict_limit
            .insert(dim.to_owned(), ([1.0e6, 64.0, 1.0e6], [500.0; 5]));
        p.queue(dim, [pos, gone]);
        let first = p.dispatch_meshes(dim, 0);
        assert!(first.jobs.is_empty() && first.empty_submissions.is_empty());
        assert_eq!(p.parked[dim], HashSet::from([pos, gone]));
        // The next eviction request has the camera at the new area; one parked section left.
        p.stores.get_mut(dim).unwrap().sections_mut_for_test().remove(&gone);
        p.unpark(dim, [0.0, 64.0, 0.0], [500.0; 5]);
        assert!(p.parked[dim].is_empty());
        p.evict_limit
            .insert(dim.to_owned(), ([0.0, 64.0, 0.0], [500.0; 5]));
        let jobs: Vec<_> = p.dispatch_meshes(dim, 0).jobs.iter().map(|j| j.pos).collect();
        assert_eq!(jobs, vec![pos]);
    }

    #[test]
    fn forget_gpu_residency_and_requeue_dimension_preserve_store_and_requeue() {
        let (overworld, nether) = ("minecraft:overworld", "minecraft:the_nether");
        let parent = OctreeSectionPos::new(1, 0, 2, 0);
        let child = parent.children().unwrap()[0];
        let nether_pos = OctreeSectionPos::new(0, 1, 2, 3);
        let missing = OctreeSectionPos::new(0, 6, 7, 8);
        let voxel = Voxel::new(1, 0, 15, 0);
        let mut p = Pipeline {
            next_epoch: 10,
            ..Default::default()
        };
        for (dim, positions, live, epoch) in [
            (overworld, &[child, parent][..], child, 9),
            (nether, &[nether_pos][..], nether_pos, 10),
        ] {
            let store = p.stores.entry(dim.to_owned()).or_default();
            for &pos in positions {
                store.adopt_section(OctreeSection::filled(pos, voxel), true);
            }
            p.queue(dim, positions.iter().copied());
            p.unsaved
                .insert(dim.to_owned(), positions.iter().copied().collect());
            p.requested.insert(dim.to_owned(), HashSet::from([missing]));
            p.meshed.insert(dim.to_owned(), HashSet::from([live]));
            p.section_epoch.insert((dim.to_owned(), live), epoch);
        }

        p.forget_gpu_residency(overworld);

        assert!(!p.dirty.contains_key(overworld));

        assert!(!p.meshed.contains_key(overworld));
        assert_eq!(
            p.section_epoch,
            HashMap::from([((nether.to_owned(), nether_pos), 10)])
        );
        assert_eq!(p.next_epoch, 10);
        for (dim, expected) in [
            (overworld, HashSet::from([child, parent])),
            (nether, HashSet::from([nether_pos])),
        ] {
            let store = &p.stores[dim];
            assert_eq!(
                store
                    .section_positions()
                    .into_iter()
                    .collect::<HashSet<_>>(),
                expected
            );
            for &pos in &expected {
                assert_eq!(store.section(pos).unwrap().get(0, 0, 0), voxel);
            }
            assert_eq!(p.unsaved[dim], expected);
            assert_eq!(p.requested[dim], HashSet::from([missing]));
        }
        assert_eq!(p.dirty[nether].positions(), HashSet::from([nether_pos]));

        assert_eq!(p.meshed[nether], HashSet::from([nether_pos]));

        assert_eq!(p.requeue_dimension(overworld), 2);
        assert_eq!(p.dirty[overworld].len(), 2);
        assert_eq!(
            p.dirty[overworld].positions(),
            HashSet::from([child, parent])
        );

        assert!(!p.meshed.contains_key(overworld));
        assert_eq!(p.requeue_dimension("minecraft:the_end"), 0);
    }

    fn nonempty_mesh_done(dim: &str, pos: OctreeSectionPos, epoch: u64) -> MeshDone {
        let mut built = empty_section(pos, false);
        built.quads.push(crate::gpu_arena::PackedQuad::default());
        built.counts[0] = 1;
        (dim.to_owned(), pos, epoch, built)
    }

    #[test]
    fn apply_mesh_completions_keeps_parent_and_child_without_requeue() {
        let overworld = "minecraft:overworld";
        let parent = OctreeSectionPos::new(1, 0, 2, 0);
        let child = parent.children().unwrap()[0];
        let key = |pos: OctreeSectionPos| (overworld.to_owned(), pos.detail, [pos.x, pos.y, pos.z]);
        let voxel = Voxel::new(1, 0, 15, 0);

        for separate_ticks in [true, false] {
            let mut p = Pipeline {
                next_epoch: 2,
                section_epoch: HashMap::from([
                    ((overworld.to_owned(), child), 1),
                    ((overworld.to_owned(), parent), 2),
                ]),
                ..Pipeline::default()
            };
            let store = p.stores.entry(overworld.to_owned()).or_default();
            for pos in [child, parent] {
                assert!(store.adopt_section(OctreeSection::filled(pos, voxel), true));
            }
            let child_done = nonempty_mesh_done(overworld, child, 1);
            let parent_done = nonempty_mesh_done(overworld, parent, 2);
            let mut submitted = Vec::new();
            if separate_ticks {
                p.apply_mesh_completions(Some(overworld), vec![child_done], |key, _| {
                    submitted.push(key)
                });
                assert_eq!(submitted, [key(child)]);
                assert_eq!(p.meshed[overworld], HashSet::from([child]));
                assert!(p.dirty.is_empty());
                assert!(p.dirty.values().all(|q| q.is_empty()));

                p.apply_mesh_completions(Some(overworld), vec![parent_done], |key, _| {
                    submitted.push(key)
                });
            } else {
                p.apply_mesh_completions(
                    Some(overworld),
                    vec![child_done, parent_done],
                    |key, _| submitted.push(key),
                );
            }
            assert_eq!(submitted, [key(child), key(parent)]);
            assert_eq!(p.meshed[overworld], HashSet::from([child, parent]));
            assert!(p.dirty.is_empty());
            assert!(p.dirty.values().all(|q| q.is_empty()));
        }
    }

    #[test]
    fn apply_mesh_completions_drops_inactive_dimension_and_no_active_level() {
        let (overworld, nether, end) = (
            "minecraft:overworld",
            "minecraft:the_nether",
            "minecraft:the_end",
        );
        let [pos_ow, pos_ne, pos_end, pos_stale] =
            [1, 2, 3, 4].map(|x| OctreeSectionPos::new(0, x, 0, 0));
        let mut p = Pipeline {
            section_epoch: HashMap::from([
                ((overworld.to_owned(), pos_ow), 1),
                ((nether.to_owned(), pos_ne), 2),
                ((end.to_owned(), pos_end), 3),
                ((nether.to_owned(), pos_stale), 9),
            ]),
            ..Default::default()
        };
        let mut submitted = Vec::new();
        p.apply_mesh_completions(
            Some(nether),
            vec![
                nonempty_mesh_done(overworld, pos_ow, 1),
                nonempty_mesh_done(nether, pos_ne, 2),
                nonempty_mesh_done(nether, pos_stale, 8),
            ],
            |key, _| submitted.push(key),
        );
        assert_eq!(
            submitted,
            [(
                nether.to_owned(),
                pos_ne.detail,
                [pos_ne.x, pos_ne.y, pos_ne.z]
            )]
        );
        let meshed = HashMap::from([(nether.to_owned(), HashSet::from([pos_ne]))]);
        assert_eq!(p.meshed, meshed);
        assert!(
            !p.section_epoch
                .contains_key(&(overworld.to_owned(), pos_ow))
        );
        assert_eq!(p.section_epoch.get(&(nether.to_owned(), pos_ne)), Some(&2));
        assert_eq!(
            p.section_epoch.get(&(nether.to_owned(), pos_stale)),
            Some(&9)
        );

        p.apply_mesh_completions(None, vec![nonempty_mesh_done(end, pos_end, 3)], |key, _| {
            submitted.push(key)
        });
        assert_eq!(submitted.len(), 1);
        assert_eq!(p.meshed, meshed);
        assert!(!p.section_epoch.contains_key(&(end.to_owned(), pos_end)));
    }

    #[test]
    fn arena_reset_clears_meshed_and_epochs_before_requeuing() {
        let dim = "minecraft:overworld";
        let parent_pos = OctreeSectionPos::new(1, 0, 2, 0);
        let child_pos = parent_pos.children().unwrap()[0];
        let mut store = OctreeIngestStore::new();
        for pos in [child_pos, parent_pos] {
            let mut section = OctreeSection::new(pos);
            section.set(0, 0, 0, Voxel::new(1, 0, 15, 0));
            store.adopt_section(section, true);
        }
        let mut p = Pipeline::default();
        p.stores.insert(dim.to_owned(), store);
        p.meshed
            .entry(dim.to_owned())
            .or_default()
            .insert(child_pos);
        p.section_epoch.insert((dim.to_owned(), parent_pos), 7);
        p.dirty.entry(dim.to_owned()).or_default().push(child_pos);

        assert_eq!(p.reset_arena_state(), 2);

        assert!(p.meshed.is_empty());
        assert!(p.section_epoch.is_empty());
        assert!(p.models_dirty);
        let queued = &p.dirty[dim];
        assert!(queued.contains(&child_pos) && queued.contains(&parent_pos));
        assert_eq!(p.dirty[dim].len(), 2);
    }

    #[test]
    fn reopened_world_loads_stored_dhoct_without_scheduling_generation() {
        let dim = "minecraft:overworld";
        let dir = std::env::temp_dir().join(format!(
            "ds-reopen-dhoct-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let d0_leaf = SectionPos::new(0, 0, 0);
        let d1_leaf = SectionPos::from_block(1, 384, 0);
        let y_bounds: (i32, i32) = (-64, 320);

        // Session 1: write complete detail-0 and detail-1 `.dhoct` stacks to disk and flush.
        {
            let io = LodIoWorker::spawn();
            let mapping = OctreeMapping {
                blocks: std::collections::BTreeMap::from([(1u32, "minecraft:stone".to_owned())]),
                biomes: std::collections::BTreeMap::from([(0u16, "minecraft:plains".to_owned())]),
            };
            let stone = Voxel::new(1, 0, 15, 0);
            for leaf in [d0_leaf, d1_leaf] {
                let level = leaf.detail;
                let span = (crate::octree::SECTION_EDGE as i32) << level;
                let y_lo = y_bounds.0.div_euclid(span);
                let y_hi = (y_bounds.1 - 1).div_euclid(span);
                for qz in 0..2 {
                    for qx in 0..2 {
                        for sy in y_lo..=y_hi {
                            let pos =
                                OctreeSectionPos::new(level, leaf.x * 2 + qx, sy, leaf.z * 2 + qz);
                            let sec = OctreeSection::filled(pos, stone);
                            io.save_octree_section(
                                dir.clone(),
                                dim.to_owned(),
                                sec,
                                mapping.clone(),
                                true,
                            );
                        }
                    }
                }
            }
            io.flush();
        }

        // Session 2 (reopened world): empty `Pipeline` + fresh `LodIoWorker`, reload from disk.
        let mut p = Pipeline::default();
        p.stores
            .entry(dim.to_owned())
            .or_default()
            .set_y_bounds(y_bounds);
        let io = LodIoWorker::spawn();
        let mut cache = crate::DesiredCache {
            center: [0, 0],
            config: DhConfig::default(),
            vanilla_rd_chunks: 8,
            zoom: None,
            split: HashSet::new(),
            list: Arc::from([d0_leaf, d1_leaf]),
            disk_cursor: 0,
            octree_disk_cursor: 0,
            sample_cursor: 0,
            coarse: Default::default(),
        };
        let legacy = DimensionLodStore::default();

        // Before disk probing advances `octree_disk_cursor`, nothing is scheduled for generation.
        let disk_limit = cache.octree_disk_cursor;
        assert!(
            crate::pick_distant_target_within(
                &mut cache,
                &legacy,
                None,
                &HashSet::new(),
                p.stores.get(dim),
                disk_limit,
            )
            .is_none()
        );

        let mut cursor = 0;
        let requested = p.collect_stored_requests_for_leaves(dim, &cache.list, &mut cursor, 512);
        assert!(!requested.is_empty());
        cache.octree_disk_cursor = cursor;
        for pos in requested {
            io.load_octree_section(dir.clone(), dim.to_owned(), pos);
        }
        io.flush();
        let loaded = io.drain_octree_responses();
        assert!(!loaded.is_empty());
        p.adopt_loaded_entries(loaded, |d| d == dim, |_, sec, _| sec.clone());

        // After `.dhoct` adoption, both detail-0 and detail-1 leaves are complete: ZERO generation
        // jobs are scheduled.
        let disk_limit = cache.octree_disk_cursor;
        assert!(
            crate::pick_distant_target_within(
                &mut cache,
                &legacy,
                None,
                &HashSet::new(),
                p.stores.get(dim),
                disk_limit,
            )
            .is_none(),
            "reopened world must not schedule generation for sections already stored in .dhoct"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_dhoct_region_skips_io_queue_and_advances_cursor_immediately() {
        let dim = "minecraft:overworld";
        let mut p = Pipeline::default();
        let leaves = [
            SectionPos::new(0, 10, 10),
            SectionPos::new(0, 11, 10),
            SectionPos::new(1, 6, 6),
        ];
        let mut cursor = 0;
        let queued =
            p.collect_stored_requests_for_leaves_filtered(dim, &leaves, &mut cursor, 16, |_| false);
        assert!(
            queued.is_empty(),
            "missing .dhoct regions must not enqueue disk loads"
        );
        assert_eq!(
            cursor,
            leaves.len(),
            "missing .dhoct regions must advance cursor immediately so generation starts at once"
        );
    }

    #[test]
    fn mesh_priority_orders_nearest_band_then_coarsest_and_sizes_pool() {
        assert_eq!(meshing_threads(4), 1);
        assert_eq!(meshing_threads(8), 1);
        assert_eq!(meshing_threads(16), 3);

        let cam = [0.0, 64.0, 0.0];
        let near_d0 = MeshPriority::for_section(OctreeSectionPos::new(0, 0, 2, 0), cam, 1);
        let near_d2 = MeshPriority::for_section(OctreeSectionPos::new(2, 0, 0, 0), cam, 1);
        let far_d4 = MeshPriority::for_section(OctreeSectionPos::new(4, 2, 0, 0), cam, 1);
        // Same distance band (band 0): coarsest (d2) outranks finest (d0).
        assert!(near_d2 > near_d0);
        // Closer band (band 0) outranks far band even when far is coarser (d4).
        assert!(near_d0 > far_d4);
    }

    fn dummy_distant(dim: &str, pos: SectionPos, outcome: GenOutcome) -> QueuedDistant {
        QueuedDistant {
            epoch: current_epoch(dim),
            dim: dim.to_owned(),
            pos,
            cells: Vec::new(),
            grid: None,
            grid_cell_origin: (0, 0),
            block_ids: Vec::new(),
            biome_ids: Vec::new(),
            canopy: Vec::new(),
            water_block: 0,
            outcome,
        }
    }

    #[test]
    fn ingest_queue_coalesces_distant_and_cancels_out_of_range_on_evict() {
        let mut q = IngestQueue::default();
        let near = SectionPos::new(0, 1, 0);
        let far = SectionPos::new(0, 100, 0);
        q.push_distant(dummy_distant(
            "minecraft:overworld",
            near,
            GenOutcome::Error,
        ));
        q.push_distant(dummy_distant(
            "minecraft:overworld",
            near,
            GenOutcome::Complete,
        ));
        q.push_distant(dummy_distant(
            "minecraft:overworld",
            far,
            GenOutcome::Complete,
        ));
        q.push_distant(dummy_distant(
            "minecraft:the_nether",
            far,
            GenOutcome::Complete,
        ));
        // Coalesced the two `near` entries into one with the newer outcome.
        assert_eq!(q.distant_map.len(), 3);
        assert_eq!(
            q.distant_map[&("minecraft:overworld".to_owned(), near)]
                .1
                .outcome,
            GenOutcome::Complete
        );

        // Evict overworld beyond 512 blocks: O(1) under lock, lazily drops `far` in overworld on
        // pop (collecting it in `dropped` so the actor clears `PENDING_DISTANT`) and keeps `near`
        // and nether.
        q.push_evict(
            "minecraft:overworld".into(),
            EvictReq {
                epoch: current_epoch("minecraft:overworld"),
                cam: [0.0, 64.0, 0.0],
                active_radii: [512.0; 5],
                rd_chunks: 32,
            },
        );
        let mut dropped = Vec::new();
        let mut kept = Vec::new();
        while let Some(item) = q.pop_distant(&mut dropped) {
            kept.push((item.dim, item.pos));
        }
        assert_eq!(dropped, vec![("minecraft:overworld".to_owned(), far)]);
        assert_eq!(
            kept,
            vec![
                ("minecraft:overworld".to_owned(), near),
                ("minecraft:the_nether".to_owned(), far),
            ]
        );
    }

    #[test]
    fn ingest_queue_clear_dim_drops_only_target_dimension() {
        let mut q = IngestQueue::default();
        q.push_distant(dummy_distant(
            "minecraft:overworld",
            SectionPos::new(1, 0, 0),
            GenOutcome::Complete,
        ));
        q.push_distant(dummy_distant(
            "minecraft:the_nether",
            SectionPos::new(1, 0, 0),
            GenOutcome::Complete,
        ));
        q.push_evict(
            "minecraft:overworld".into(),
            EvictReq {
                epoch: current_epoch("minecraft:overworld"),
                cam: [0.0, 64.0, 0.0],
                active_radii: [512.0; 5],
                rd_chunks: 32,
            },
        );
        q.push_clear_dim("minecraft:overworld".into());
        assert_eq!(q.distant_map.len(), 1);
        assert!(
            q.distant_map
                .contains_key(&("minecraft:the_nether".into(), SectionPos::new(1, 0, 0)))
        );
        assert!(!q.evicts.contains_key("minecraft:overworld"));
        assert!(!q.evict_bounds.contains_key("minecraft:overworld"));
        assert!(matches!(
            q.control.back(),
            Some((_, ControlCmd::ClearDim(d))) if d == "minecraft:overworld"
        ));
    }

    #[test]
    fn ingest_actor_drains_on_barrier_and_updates_status_snapshot() {
        let dim = "test:actor-status";
        clear_dimension(dim);
        set_y_bounds(dim, (-64, 320));
        let epoch = current_epoch(dim);
        let mut section = OctreeSection::new(OctreeSectionPos::new(0, 0, 0, 0));
        section.set(0, 0, 0, Voxel::new(1, 0, 15, 0));
        INGEST_ACTOR.with_queue(|q| {
            q.push_control(ControlCmd::AdoptLoaded(vec![(
                epoch,
                dim.to_owned(),
                section,
                true,
            )]));
        });
        barrier().expect("actor healthy");
        let (by_detail, kept) = detail_section_counts(dim).expect("status available");
        assert_eq!(by_detail[0], 1);
        assert_eq!(kept, 0);
        clear_dimension(dim);
        barrier().expect("actor healthy");
        let (by_detail_after, _) = detail_section_counts(dim).expect("status available");
        assert_eq!(by_detail_after[0], 0);
    }

    #[test]
    fn ingest_actor_panic_unblocks_barrier_and_stays_failed() {
        let actor = IngestActor::new();
        actor.with_queue(|q| q.push_control(ControlCmd::TestPanic));
        // Barrier must return Err(ActorFailed) promptly if the actor panics before reaching it.
        assert!(
            actor.barrier().is_err(),
            "barrier must report Err(ActorFailed) after actor panic"
        );
        assert!(actor.is_dead(), "panic must mark the actor failed");
        assert!(
            actor.barrier().is_err(),
            "subsequent barriers on failed actor must return Err"
        );
        // A failed actor must not silently respawn; subsequent sends are no-ops.
        assert!(!actor.ensure_started(), "failed actor must not respawn");
        actor.shutdown_and_join();
        assert!(
            actor.is_dead(),
            "failed state must remain visible after join"
        );
    }

    #[test]
    fn flush_saves_reports_err_when_actor_failed() {
        let actor = IngestActor::new();
        let io = LodIoWorker::spawn();
        actor.with_queue(|q| q.push_control(ControlCmd::TestPanic));
        assert!(actor.barrier().is_err());
        let res = flush_saves_on(&actor, &io, Path::new("."), usize::MAX);
        assert!(
            res.is_err(),
            "flush_saves must report Err(ActorFailed) so world close logs lost dirty sections"
        );
        actor.shutdown_and_join();
    }

    #[test]
    fn ingest_actor_shutdown_drains_queued_work_before_joining() {
        let dim = "test:actor-shutdown-drain";
        clear_dimension(dim);
        barrier().expect("global actor healthy");
        let actor = IngestActor::new();
        let epoch = current_epoch(dim);
        let mut section = OctreeSection::new(OctreeSectionPos::new(0, 0, 0, 0));
        section.set(0, 0, 0, Voxel::new(1, 0, 15, 0));
        actor.with_queue(|q| {
            q.push_control(ControlCmd::AdoptLoaded(vec![(
                epoch,
                dim.to_owned(),
                section,
                true,
            )]));
        });
        actor.shutdown_and_join();
        assert!(!actor.is_dead(), "clean shutdown must not mark actor dead");
        let (by_detail, _) = detail_section_counts(dim).expect("status published");
        assert_eq!(
            by_detail[0], 1,
            "shutdown_and_join must drain queued work before exiting"
        );
        clear_dimension(dim);
        barrier().expect("global actor healthy");
    }

    #[test]
    fn ingest_barrier_completes_while_producer_keeps_pushing() {
        use std::sync::atomic::AtomicBool;
        let actor = IngestActor::new();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        // Warm up the actor so `barrier()` actually enqueues a `DrainCmd::Barrier`.
        actor.with_queue(|q| {
            q.push_evict(
                "test:barrier-bounded".into(),
                EvictReq {
                    epoch: (0, 0),
                    cam: [0.0, 64.0, 0.0],
                    active_radii: [128.0; 5],
                    rd_chunks: 8,
                },
            );
        });
        let producer = std::thread::spawn({
            // Keep pushing newer evict requests on another thread while `barrier()` waits.
            let queue = Arc::clone(&actor.queue);
            move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    {
                        let (lock, cv) = &*queue;
                        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                        q.push_evict(
                            "test:barrier-bounded".into(),
                            EvictReq {
                                epoch: (0, 0),
                                cam: [0.0, 64.0, 0.0],
                                active_radii: [128.0; 5],
                                rd_chunks: 8,
                            },
                        );
                        cv.notify_one();
                    }
                    std::thread::yield_now();
                }
            }
        });
        let res = actor.barrier();
        stop.store(true, Ordering::Relaxed);
        producer.join().unwrap();
        assert!(
            res.is_ok(),
            "sequence-stamped barrier must complete even while another thread keeps pushing"
        );
        actor.shutdown_and_join();
    }

    #[test]
    fn ingest_evict_clears_pending_distant_so_leaf_can_reschedule() {
        let dim = "test:evict-pending-distant";
        clear_dimension(dim);
        barrier().expect("actor healthy");
        let far = SectionPos::new(1, 80, 0);
        let mut q = IngestQueue::default();
        q.push_distant(dummy_distant(dim, far, GenOutcome::Complete));
        PENDING_DISTANT
            .lock()
            .unwrap()
            .entry(dim.to_owned())
            .or_default()
            .insert(far);

        q.push_evict(
            dim.to_owned(),
            EvictReq {
                epoch: current_epoch(dim),
                cam: [0.0, 64.0, 0.0],
                active_radii: [512.0; 5],
                rd_chunks: 32,
            },
        );
        let mut dropped = Vec::new();
        assert!(q.pop_distant(&mut dropped).is_none());
        {
            let mut pending = PENDING_DISTANT.lock().unwrap();
            for (d, pos) in dropped {
                if let Some(set) = pending.get_mut(&d) {
                    set.remove(&pos);
                }
            }
        }
        assert!(
            !PENDING_DISTANT
                .lock()
                .unwrap()
                .get(dim)
                .is_some_and(|s| s.contains(&far)),
            "evicting a queued distant leaf must clear PENDING_DISTANT so it can reschedule"
        );
        // Verify `pick_distant_target` can pick `far` again.
        let mut cache = single_distant_target(far);
        let legacy = DimensionLodStore::default();
        let picked = pick_distant_target(dim, &mut cache, &legacy, None, &HashSet::new(), 1);
        assert_eq!(picked.map(|(p, _)| p), Some(far));
        clear_dimension(dim);
    }

    #[test]
    fn ingest_barrier_drains_queued_work_before_drain_saves() {
        let dim = "test:barrier-drain-order";
        clear_dimension(dim);
        barrier().expect("actor healthy");
        let epoch = current_epoch(dim);
        let target = SectionPos::new(1, 0, 0);
        let grid = Arc::new(coarse_job_grid(target));
        // Enqueue a distant grid, then immediately queue `DrainSavesAll` + `barrier()`.
        // `DrainSavesAll` must run AFTER the distant grid is ingested and propagated.
        INGEST_ACTOR.with_queue(|q| {
            q.push_distant(QueuedDistant {
                epoch,
                dim: dim.to_owned(),
                pos: target,
                cells: vec![(0, 0)],
                grid: Some(grid),
                grid_cell_origin: (0, 0),
                block_ids: vec![1],
                biome_ids: vec![0],
                canopy: Vec::new(),
                water_block: 0,
                outcome: GenOutcome::Complete,
            });
            let up_to_seq = q.next_seq;
            q.drain_control
                .push_back(DrainCmd::DrainSavesAll { up_to_seq });
        });
        barrier().expect("actor healthy");
        let saved_for_dim: usize = {
            let mut ready = READY_SAVES.lock().unwrap();
            let mut count = 0;
            ready.retain(|s| {
                if s.dim == dim {
                    count += 1;
                    false
                } else {
                    true
                }
            });
            count
        };
        assert!(
            saved_for_dim > 0,
            "DrainSavesAll + barrier must process queued distant work before draining saves"
        );
        clear_dimension(dim);
        barrier().expect("actor healthy");
    }

    #[test]
    fn clear_dim_drops_ready_saves_and_bumps_epoch_to_drop_stale_work() {
        let dim_a = "test:clear-dim-a";
        let dim_b = "test:clear-dim-b";
        clear_dimension(dim_a);
        clear_dimension(dim_b);
        barrier().expect("actor healthy");

        let stale_epoch = current_epoch(dim_a);
        {
            let mut ready = READY_SAVES.lock().unwrap();
            ready.push_back(ReadySave {
                dim: dim_a.to_owned(),
                section: OctreeSection::new(OctreeSectionPos::new(0, 0, 0, 0)),
                mapping: OctreeMapping::default(),
                complete: true,
            });
            ready.push_back(ReadySave {
                dim: dim_b.to_owned(),
                section: OctreeSection::new(OctreeSectionPos::new(0, 0, 0, 0)),
                mapping: OctreeMapping::default(),
                complete: true,
            });
        }

        clear_dimension(dim_a);
        barrier().expect("actor healthy");
        {
            let ready = READY_SAVES.lock().unwrap();
            assert!(
                !ready.iter().any(|s| s.dim == dim_a),
                "ClearDim must drop dim_a entries from READY_SAVES"
            );
            assert!(
                ready.iter().any(|s| s.dim == dim_b),
                "ClearDim must preserve other dimensions in READY_SAVES"
            );
        }

        // Enqueue a stale AdoptLoaded carrying `stale_epoch`: actor must drop it.
        let mut section = OctreeSection::new(OctreeSectionPos::new(0, 0, 0, 0));
        section.set(0, 0, 0, Voxel::new(1, 0, 15, 0));
        INGEST_ACTOR.with_queue(|q| {
            q.push_control(ControlCmd::AdoptLoaded(vec![(
                stale_epoch,
                dim_a.to_owned(),
                section,
                true,
            )]));
        });
        barrier().expect("actor healthy");
        let (by_detail, _) = detail_section_counts(dim_a).expect("status available");
        assert_eq!(
            by_detail[0], 0,
            "stale epoch work must be dropped after ClearDim"
        );
        clear_dimension(dim_b);
        barrier().expect("actor healthy");
    }
}

/// Adds the time until it's dropped to a frame-log counter.
struct PhaseTimer(crate::frame_log::Ctr, Instant);

impl PhaseTimer {
    fn new(ctr: crate::frame_log::Ctr) -> Self {
        Self(ctr, Instant::now())
    }
}

impl Drop for PhaseTimer {
    fn drop(&mut self) {
        crate::frame_log::count(self.0, self.1.elapsed().as_micros() as u64);
    }
}

/// `/ds handoff`: the ingest actor's view of each section (stored, complete, queued, meshed).
pub(crate) fn section_states(dim: &str, positions: Vec<OctreeSectionPos>) -> Vec<&'static str> {
    let reply = Arc::new((Mutex::new(None), Condvar::new()));
    INGEST_ACTOR.with_queue(|q| {
        q.push_control(ControlCmd::QueryStates(
            dim.to_owned(),
            positions,
            Arc::clone(&reply),
        ));
    });
    let (lock, cv) = &*reply;
    let mut ans = lock.lock().unwrap_or_else(|e| e.into_inner());
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while ans.is_none() && !INGEST_ACTOR.is_dead() && std::time::Instant::now() < deadline {
        let (next, _) = cv
            .wait_timeout(ans, Duration::from_millis(25))
            .unwrap_or_else(|e| e.into_inner());
        ans = next;
    }
    ans.take().unwrap_or_default()
}
