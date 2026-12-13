//! Ingestion of server-side terrain sources into 32³ [`OctreeSection`]s.
//!
//! Sources, in priority order (a lower source never overwrites a higher one in the same chunk):
//! - G1 [`IngestSource::Loaded`]: a loaded chunk's `ChunkSnapshot` (full 3D),
//! - G3 [`IngestSource::Saved`]: a saved Anvil chunk read through `SavedChunkReader`, which hands
//!   back the same `ChunkSnapshot` type and therefore takes the same section path,
//! - G4 [`IngestSource::Distant`]: `DetachedChunkGenerator::sample_column_grid` vertical spans and
//!   water columns for terrain nobody has visited.
//!
//! Layout:
//! - Octree sections are 32³ (`octree::SECTION_EDGE`), so a 64-column data source maps onto 2×2
//!   sections horizontally and the 16×16×16 vanilla chunk sections used here nest exactly 2×2×2
//!   inside one.
//! - Parents are rebuilt from their children by [`downsample_2x2x2`], which
//!   [`OctreeIngestStore::propagate_dirty`] runs up to `MAX_OCTREE_DETAIL`.
//! - Lower-detail data never replaces real data: the source priority keeps that guarantee for
//!   chunk-level provenance.
//!
//! Empty (uniform-air) vanilla sections are skipped in O(1) through
//! [`ChunkVoxelSource::section_uniform_block`]; the target region is only cleared when a section
//! already exists there (a block broken since the last ingest must not leave stale voxels).

use crate::lod::{SECTION_SIZE, SectionPos};
use crate::octree::{
    MAX_OCTREE_DETAIL, OctreeSection, OctreeSectionPos, SECTION_EDGE, Voxel, child_index,
    downsample_2x2x2_onto, mip_voxels,
};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::Hash;
use std::sync::Arc;

/// Edge length of a vanilla chunk section in blocks.
const VANILLA_SECTION: usize = 16;
/// Vanilla biome storage is a 4×4×4 quart grid per section.
const QUART: usize = 4;
/// World-Y floor down to which G4 surface columns fill solid subsurface rock so steep mountains
/// never leave hollow sky gaps underneath and coarse LODs never hang stalactites below `y = 0`
/// (`vy = 0` at every octree detail level; greedy meshing culls all interior faces).
pub const DISTANT_SOLID_FLOOR: i32 = 0;

/// Where a chunk's voxels came from. The derived order is the priority order: `Loaded` wins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IngestSource {
    /// G4 `DetachedChunkGenerator` surface columns.
    Distant = 1,
    /// G3 `SavedChunkReader` Anvil chunk.
    Saved = 2,
    /// G1 live `ChunkSnapshot`.
    Loaded = 3,
}

/// Read access to one chunk's voxels. Implemented for `mod_api::ChunkSnapshot` below and by test
/// doubles. `y` is an absolute world Y; `lx`/`lz` are chunk-local `0..16`.
pub trait ChunkVoxelSource {
    /// Opaque block handle resolved to a block id by the caller's closure.
    type Block: Copy + Eq + Hash;

    fn min_y(&self) -> i32;
    /// Number of 16-tall vanilla sections starting at `min_y`.
    fn section_count(&self) -> usize;
    /// `Some(block)` when section `index` is a single uniform block (air included).
    fn section_uniform_block(&self, index: usize) -> Option<Self::Block>;
    fn block(&self, lx: usize, y: i32, lz: usize) -> Option<Self::Block>;
    fn biome(&self, lx: usize, y: i32, lz: usize) -> Option<&str>;
    /// `(sky, block)` light at the position.
    fn light(&self, lx: usize, y: i32, lz: usize) -> (u8, u8);
    /// Section `index` in bulk: fills `ids` (palette indices) and `light` (`sky << 4 | block`),
    /// both indexed `(ly << 8) | (lz << 4) | lx`, and returns the palette (`None` = no block).
    /// `None` when the source has no bulk form; the caller then reads voxel by voxel.
    fn section_bulk(
        &self,
        _index: usize,
        _ids: &mut [u16; 4096],
        _light: &mut [u8; 4096],
    ) -> Option<Vec<Option<Self::Block>>> {
        None
    }
    /// Whether the source carries real light (`false`: every light read is a stand-in).
    fn has_light(&self) -> bool {
        true
    }
    /// Identity of section `index`'s storage, or `None` when the source cannot tell. Only
    /// comparable between two snapshots of one chunk while the older one is still held
    /// ([`mod_api::SectionSnapshot::storage_id`]).
    fn section_storage_id(&self, _index: usize) -> Option<usize> {
        None
    }
}

/// Which sections of `next` may differ from `prev`, two snapshots of the same loaded chunk with
/// `prev` held since it was taken. `None` when the chunk's shape or light flag changed (everything
/// may differ). A section with no storage id counts as changed.
pub fn changed_sections<S: ChunkVoxelSource>(prev: &S, next: &S) -> Option<Vec<bool>> {
    if prev.min_y() != next.min_y()
        || prev.section_count() != next.section_count()
        || prev.has_light() != next.has_light()
    {
        return None;
    }
    Some(
        (0..next.section_count())
            .map(
                |i| match (prev.section_storage_id(i), next.section_storage_id(i)) {
                    (Some(a), Some(b)) => a != b,
                    _ => true,
                },
            )
            .collect(),
    )
}

/// One column run of a grid's writes: voxels `ly0..ly1` of column `(lx, lz)` of a section.
#[derive(Clone, Copy)]
struct ColumnFill {
    pos: OctreeSectionPos,
    lx: u8,
    lz: u8,
    ly0: u8,
    ly1: u8,
    voxel: Voxel,
}

impl ColumnFill {
    fn new(
        pos: OctreeSectionPos,
        (lx, lz): (usize, usize),
        ly0: usize,
        ly1: usize,
        voxel: Voxel,
    ) -> Self {
        // All within one section edge (32).
        Self {
            pos,
            lx: lx as u8,
            lz: lz as u8,
            ly0: ly0 as u8,
            ly1: ly1 as u8,
            voxel,
        }
    }
}

/// A loaded-chunk re-ingest that may skip sections: `seq` names this snapshot, and `base` (when
/// given) is the earlier snapshot `changed` is relative to (see [`changed_sections`]). Sections
/// are only skipped when the store still holds what `base`'s ingest wrote.
#[derive(Clone, Copy, Debug)]
pub struct LoadedReuse<'a> {
    pub seq: u64,
    pub base: Option<(u64, &'a [bool])>,
}

/// Sections written and skipped by one chunk ingest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IngestCounts {
    pub written: usize,
    pub skipped: usize,
}

/// What the store wrote for a loaded chunk's last ingest: the snapshot's `seq` and, per vanilla
/// section, the open-sky columns going in and out (top-down), as 256-bit masks. A section can
/// be skipped only when its storage and its incoming open-sky mask are both unchanged.
struct LoadedMemo {
    seq: u64,
    open: Vec<([u64; 4], [u64; 4])>,
}

fn open_bits(open: &[bool; VANILLA_SECTION * VANILLA_SECTION]) -> [u64; 4] {
    let mut bits = [0u64; 4];
    for (i, &o) in open.iter().enumerate() {
        bits[i / 64] |= u64::from(o) << (i % 64);
    }
    bits
}

fn open_from_bits(bits: [u64; 4]) -> [bool; VANILLA_SECTION * VANILLA_SECTION] {
    std::array::from_fn(|i| bits[i / 64] & (1 << (i % 64)) != 0)
}

// NOTE: the section accessors used here (`section_count`, `section`, `SectionSnapshot::is_empty`
// and `uniform_block`) follow the names in the G1 task brief; the SDK source was not available
// in the authoring box, so they are unverified. Per-voxel access uses the signatures already used
// in `lib.rs::sample_loaded_chunks`.
impl ChunkVoxelSource for mod_api::ChunkSnapshot {
    type Block = mod_api::BlockState;

    fn min_y(&self) -> i32 {
        mod_api::ChunkSnapshot::min_y(self)
    }

    fn section_count(&self) -> usize {
        mod_api::ChunkSnapshot::section_count(self)
    }

    fn section_uniform_block(&self, index: usize) -> Option<Self::Block> {
        self.section(index)
            .and_then(|section| section.uniform_block())
    }

    fn block(&self, lx: usize, y: i32, lz: usize) -> Option<Self::Block> {
        self.block_state(lx as u8, y, lz as u8)
    }

    fn biome(&self, lx: usize, y: i32, lz: usize) -> Option<&str> {
        mod_api::ChunkSnapshot::biome(self, lx as u8, y, lz as u8).map(|k| k.identifier().as_str())
    }

    fn light(&self, lx: usize, y: i32, lz: usize) -> (u8, u8) {
        if self.has_light() {
            mod_api::ChunkSnapshot::light(self, lx as u8, y, lz as u8).unwrap_or((15, 0))
        } else {
            (15, 0)
        }
    }

    fn has_light(&self) -> bool {
        mod_api::ChunkSnapshot::has_light(self)
    }

    fn section_storage_id(&self, index: usize) -> Option<usize> {
        self.section(index)?.storage_id()
    }

    fn section_bulk(
        &self,
        index: usize,
        ids: &mut [u16; 4096],
        light: &mut [u8; 4096],
    ) -> Option<Vec<Option<Self::Block>>> {
        let section = self.section(index)?;
        let palette = section.blocks_into(ids)?;
        if !self.has_light() {
            light.fill(0xF0);
        } else if !section.light_into(light) {
            return None;
        }
        Some(palette)
    }
}

/// Whether the entire section lies outside the dimension's half-open block-Y range.
pub fn is_out_of_build_height(pos: OctreeSectionPos, bounds: (i32, i32)) -> bool {
    let size = (SECTION_EDGE as i64) << pos.detail;
    outside_y_bounds(i64::from(pos.y) * size, size, bounds)
}

fn outside_y_bounds(y0: i64, size: i64, (min_y, max_y): (i32, i32)) -> bool {
    y0 + size <= i64::from(min_y) || y0 >= i64::from(max_y)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompleteKind {
    Direct,
    Mip,
}

/// Octree sections, chunk provenance and the dirty set awaiting mip propagation.
#[derive(Default)]
pub struct OctreeIngestStore {
    sections: crate::octree::PosMap<OctreeSection>,
    chunk_sources: HashMap<[i32; 2], IngestSource>,
    /// Sampled 16³ slabs per detail-0 section, in octant order (`child_index`).
    covered_subchunks: HashMap<OctreeSectionPos, u8>,
    y_bounds: Option<(i32, i32)>,
    complete_sections: Logged<crate::octree::PosMap<CompleteKind>, OctreeSectionPos>,
    /// Coarse jobs track x-fastest resolved columns, independently of 3D slab coverage.
    partial_column_stacks: Logged<HashMap<(u8, i32, i32), Box<[u64; 16]>>, (u8, i32, i32)>,
    /// Session-only scheduling state, never persisted to disk. Cleared by
    /// `invalidate_coarse_target` and by dimension clear/unload.
    terminal_coarse_targets: Logged<HashSet<SectionPos>, SectionPos>,
    /// The published coverage snapshot, the one before it and what changed between them.
    coverage_cache: CoverageCache,
    /// Section Ys holding G4 voxels per block column, so a re-sample can clear its old column.
    /// Inclusive `[min_sy, max_sy]` section-Y span last written by distant detail-0 sampling per
    /// world `(bx, bz)` column, stored inline without per-column heap allocation.
    distant_column_ys: HashMap<(i32, i32), (i16, i16)>,
    dirty: crate::octree::PosSet,
    /// Last loaded-chunk ingest per chunk, for skipping unchanged sections on a re-ingest.
    /// Dropped whenever something else may have changed what that ingest wrote.
    loaded_memos: HashMap<[i32; 2], LoadedMemo>,
    /// Sections drawn from a server's BlueMap (`put_bluemap_section`): the lowest source. Any
    /// other write takes the position over and drops the mark.
    bluemap: crate::octree::PosSet,
    /// What the last eviction scan found, so a request scans the store only when that can
    /// have changed ([`Self::take_evictable_out_of_range`]).
    evict_scan: EvictScan,
}

/// The last full eviction scan: candidates still to hand out, and when a new scan is due.
#[derive(Default)]
struct EvictScan {
    /// Candidates of the last scan, nearest first (handed out from the back), re-checked
    /// against the current request when taken.
    queue: Vec<OctreeSectionPos>,
    /// Camera and radii of the last scan, and when it ran.
    at: Option<(f64, f64, [f64; 5], std::time::Instant)>,
    /// How far the camera can move before a section of the last scan crosses its radius.
    margin: f64,
    /// Section count after the last scan, less the sections evicted since: a larger count means
    /// new positions to check.
    len: usize,
    /// The last scan passed over out-of-range sections that were unsaved or excluded.
    blocked: bool,
}

impl EvictScan {
    /// Every section stays where the last scan put it (`horizontal_min_dist` moves at most as
    /// far as the camera does), unless new ones came in or the radii changed. Sections passed
    /// over as unsaved are retried once a second.
    fn still_valid(&self, cam_x: f64, cam_z: f64, dists: [f64; 5], len: usize) -> bool {
        let Some((x, z, d, at)) = self.at else {
            return false;
        };
        let moved = ((cam_x - x).powi(2) + (cam_z - z).powi(2)).sqrt();
        d == dists
            && len <= self.len
            && moved < self.margin
            && !(self.blocked && at.elapsed() >= std::time::Duration::from_secs(1))
    }
}

pub(crate) fn coarse_cell_covered(coverage: &[[u64; 16]; 4], x: usize, z: usize) -> bool {
    let stack = x / SECTION_EDGE + 2 * (z / SECTION_EDGE);
    let bit = x % SECTION_EDGE + (z % SECTION_EDGE) * SECTION_EDGE;
    coverage[stack][bit / 64] & (1 << (bit % 64)) != 0
}

/// Most keys a [`Logged`] map remembers between two snapshots; past it the next snapshot is
/// rebuilt from scratch, which then costs no more than replaying the log.
const COVERAGE_LOG_CAP: usize = 1 << 16;

/// A coverage map of [`OctreeIngestStore`] that remembers the keys written since the last
/// [`OctreeIngestStore::coverage_snapshot`], so a snapshot is patched rather than copied whole.
/// Reads go through `Deref`; every write goes through [`Logged::write`].
pub(crate) struct Logged<M, K> {
    map: M,
    log: Vec<K>,
    overflow: bool,
}

impl<M: Default, K> Default for Logged<M, K> {
    fn default() -> Self {
        Self {
            map: M::default(),
            log: Vec::new(),
            overflow: false,
        }
    }
}

impl<M, K> std::ops::Deref for Logged<M, K> {
    type Target = M;
    fn deref(&self) -> &M {
        &self.map
    }
}

impl<M, K: PartialEq> Logged<M, K> {
    /// The map, to change the entry at `key` (and nothing else). A key written again straight
    /// after itself is logged once (a chunk's 256 columns all mark one stack).
    fn write(&mut self, key: K) -> &mut M {
        if !self.overflow && self.log.last() != Some(&key) {
            if self.log.len() >= COVERAGE_LOG_CAP {
                self.overflow = true;
                self.log = Vec::new();
            } else {
                self.log.push(key);
            }
        }
        &mut self.map
    }

    /// The keys written since the last call, or `None` when too many were.
    fn take_log(&mut self) -> Option<Vec<K>> {
        let log = std::mem::take(&mut self.log);
        (!std::mem::take(&mut self.overflow)).then_some(log)
    }
}

/// Keys of the three coverage maps written between two snapshots (`None`: too many).
#[derive(Default)]
struct CoverageKeys {
    complete: Option<Vec<OctreeSectionPos>>,
    stacks: Option<Vec<(u8, i32, i32)>>,
    terminal: Option<Vec<SectionPos>>,
}

/// The published snapshot and the spare (published before it), which the next refresh patches
/// with `prev` and the keys written since. Readers hold a snapshot only for one target pick, so
/// the spare is normally free to change in place.
#[derive(Default)]
struct CoverageCache {
    published: Option<Arc<CoverageSnapshot>>,
    spare: Option<Arc<CoverageSnapshot>>,
    /// Keys written between the spare and the published snapshot.
    prev: CoverageKeys,
}

/// Compact snapshot of [`OctreeIngestStore`] coverage metadata, published by the background ingest
/// actor so `pick_distant_target` on the server tick never blocks on octree writes or propagation.
#[derive(Clone, Default, Debug, PartialEq)]
pub(crate) struct CoverageSnapshot {
    y_bounds: Option<(i32, i32)>,
    complete_sections: HashSet<OctreeSectionPos>,
    partial_column_stacks: HashMap<(u8, i32, i32), [u64; 16]>,
    terminal_coarse_targets: HashSet<SectionPos>,
}

impl CoverageSnapshot {
    pub(crate) fn coarse_coverage(&self, pos: SectionPos) -> [[u64; 16]; 4] {
        let detail = pos.detail;
        let span = (SECTION_EDGE as i32) << detail;
        let ox = pos.x * 2;
        let oz = pos.z * 2;
        std::array::from_fn(|quadrant| {
            let x = ox + (quadrant & 1) as i32;
            let z = oz + (quadrant >> 1) as i32;
            if self.y_bounds.is_some_and(|(lo, hi)| {
                let eff_lo = if detail == 0 {
                    lo.max(DISTANT_SOLID_FLOOR)
                } else {
                    lo
                };
                (eff_lo.div_euclid(span)..=(hi - 1).div_euclid(span)).all(|y| {
                    self.complete_sections
                        .contains(&OctreeSectionPos::new(detail, x, y, z))
                })
            }) {
                [u64::MAX; 16]
            } else {
                self.partial_column_stacks
                    .get(&(detail, x, z))
                    .copied()
                    .unwrap_or([0; 16])
            }
        })
    }

    pub(crate) fn coarse_cells_needed(&self, pos: SectionPos) -> Vec<(usize, usize)> {
        if self.terminal_coarse_targets.contains(&pos) {
            return Vec::new();
        }
        let coverage = self.coarse_coverage(pos);
        if coverage == [[u64::MAX; 16]; 4] {
            return Vec::new();
        }
        (0..SECTION_SIZE)
            .flat_map(|z| (0..SECTION_SIZE).map(move |x| (x, z)))
            .filter(|&(x, z)| !coarse_cell_covered(&coverage, x, z))
            .collect()
    }
}

/// Read-only view of octree coarse-cell coverage for target selection.
pub(crate) trait CoverageSource {
    fn coarse_cells_needed(&self, pos: SectionPos) -> Vec<(usize, usize)>;
}

impl CoverageSource for OctreeIngestStore {
    fn coarse_cells_needed(&self, pos: SectionPos) -> Vec<(usize, usize)> {
        OctreeIngestStore::coarse_cells_needed(self, pos)
    }
}

impl CoverageSource for CoverageSnapshot {
    fn coarse_cells_needed(&self, pos: SectionPos) -> Vec<(usize, usize)> {
        CoverageSnapshot::coarse_cells_needed(self, pos)
    }
}

impl OctreeIngestStore {
    /// `(sections, approximate heap bytes, distant_column_ys entries)` for the RAM gauges.
    pub(crate) fn memory_stats(&self) -> (usize, usize, usize) {
        let bytes: usize = self
            .sections
            .values()
            .map(|s| s.index_heap_bytes() + s.palette_len() * 8 + 64)
            .sum();
        let map_entry = std::mem::size_of::<(OctreeSectionPos, OctreeSection)>() + 8;
        (
            self.sections.len(),
            bytes + self.sections.len() * map_entry,
            self.distant_column_ys.len(),
        )
    }

    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    pub(crate) fn sections_mut_for_test(&mut self) -> &mut crate::octree::PosMap<OctreeSection> {
        &mut self.sections
    }

    pub fn section(&self, pos: OctreeSectionPos) -> Option<&OctreeSection> {
        self.sections.get(&pos)
    }

    /// Set the dimension's build height as a half-open range in world blocks.
    pub fn set_y_bounds(&mut self, bounds: (i32, i32)) {
        if self.y_bounds.replace(bounds) == Some(bounds) {
            return;
        }
        self.loaded_memos.clear();
        let finished: Vec<_> = self
            .partial_column_stacks
            .iter()
            .filter(|(_, words)| words.iter().all(|&word| word == u64::MAX))
            .map(|(&stack, _)| stack)
            .collect();
        for stack in finished {
            self.promote_column_stack(stack);
        }
    }

    fn promote_column_stack(&mut self, stack @ (detail, x, z): (u8, i32, i32)) {
        let mut promote = |pos| {
            self.complete_sections.write(pos).insert(pos, CompleteKind::Direct);
            self.dirty.insert(pos);
        };
        if let Some((lo, hi)) = self.y_bounds {
            // Detail-0 rows below the floor are culled solid ground, not proven air.
            let lo = if detail == 0 {
                lo.max(DISTANT_SOLID_FLOOR)
            } else {
                lo
            };
            let span = (SECTION_EDGE as i32) << detail;
            for y in lo.div_euclid(span)..=(hi - 1).div_euclid(span) {
                promote(OctreeSectionPos::new(detail, x, y, z));
            }
            self.partial_column_stacks.write(stack).remove(&stack);
        } else {
            for &pos in self.sections.keys() {
                if (pos.detail, pos.x, pos.z) == stack {
                    promote(pos);
                }
            }
        }
    }

    pub fn y_bounds(&self) -> Option<(i32, i32)> {
        self.y_bounds
    }

    /// Removes `pos`'s proof. Logged only when there was one: most writes land on sections
    /// without a proof, and logging each would overflow the coverage log during a fill.
    fn take_proof(&mut self, pos: OctreeSectionPos) -> Option<CompleteKind> {
        if !self.complete_sections.contains_key(&pos) {
            return None;
        }
        self.complete_sections.write(pos).remove(&pos)
    }

    /// Removes a column stack's partial coverage, logged only when it had some.
    fn forget_column_stack(&mut self, stack: (u8, i32, i32)) {
        if self.partial_column_stacks.contains_key(&stack) {
            self.partial_column_stacks.write(stack).remove(&stack);
        }
    }

    /// Whether this section's own bytes are complete, independent of descendant residency.
    pub fn is_section_complete(&self, pos: OctreeSectionPos) -> bool {
        self.complete_sections.contains_key(&pos)
    }

    fn out_of_build_height_subchunk_mask(&self, pos: OctreeSectionPos) -> u8 {
        let Some(bounds) = self.y_bounds else {
            return 0;
        };
        let y0 = i64::from(pos.y) * SECTION_EDGE as i64;
        let size = VANILLA_SECTION as i64;
        (u8::from(outside_y_bounds(y0, size, bounds)) * 0x0f)
            | (u8::from(outside_y_bounds(y0 + size, size, bounds)) * 0xf0)
    }

    /// Stored sections and meshless proven air, for a full re-mesh.
    pub fn section_positions(&self) -> Vec<OctreeSectionPos> {
        self.sections
            .keys()
            .chain(
                self.complete_sections
                    .keys()
                    .filter(|pos| !self.sections.contains_key(pos)),
            )
            .copied()
            .collect()
    }

    pub fn source_of(&self, chunk: [i32; 2]) -> Option<IngestSource> {
        self.chunk_sources.get(&chunk).copied()
    }

    pub fn dirty_count(&self) -> usize {
        self.dirty.len()
    }

    /// World voxel at detail 0 (air when the section is absent).
    pub fn voxel_at(&self, x: i32, y: i32, z: i32) -> Voxel {
        let edge = SECTION_EDGE as i32;
        let pos = OctreeSectionPos::new(
            0,
            x.div_euclid(edge),
            y.div_euclid(edge),
            z.div_euclid(edge),
        );
        self.sections.get(&pos).map_or(Voxel::AIR, |s| {
            s.get(
                x.rem_euclid(edge) as usize,
                y.rem_euclid(edge) as usize,
                z.rem_euclid(edge) as usize,
            )
        })
    }

    /// `true` (and records provenance) when `src` may write into `chunk`.
    fn accept(&mut self, chunk: [i32; 2], src: IngestSource) -> bool {
        match self.chunk_sources.get(&chunk) {
            Some(&existing) if existing > src => false,
            _ => {
                self.chunk_sources.insert(chunk, src);
                true
            }
        }
    }

    fn write(
        &mut self,
        pos: OctreeSectionPos,
        preserve_complete: bool,
        f: impl FnOnce(&mut OctreeSection),
    ) {
        // Real data starts from nothing, not from BlueMap's voxels.
        if self.bluemap.remove(&pos) {
            self.sections.remove(&pos);
        }
        let lost_proof = !preserve_complete && self.take_proof(pos).is_some();
        let section = self
            .sections
            .entry(pos)
            .or_insert_with(|| OctreeSection::new(pos));
        let before = section.revision;
        f(section);
        if section.revision != before || lost_proof {
            self.dirty.insert(pos);
        }
    }

    /// Insert a disk record when nothing newer holds its position.
    /// Not marked dirty: the caller queues it for meshing.
    pub fn adopt_section(&mut self, section: OctreeSection, complete: bool) -> bool {
        let pos = section.pos;
        // A saved record is real data: it takes a BlueMap position over.
        if (self.sections.contains_key(&pos) && !self.bluemap.contains(&pos))
            || self.complete_sections.contains_key(&pos)
            || (pos.detail >= 1
                && self
                    .partial_column_stacks
                    .get(&(pos.detail, pos.x, pos.z))
                    .is_some_and(|words| words.iter().all(|&word| word == u64::MAX)))
        {
            return false;
        }
        if complete {
            self.complete_sections.write(pos).insert(pos, CompleteKind::Direct);
        }
        self.forget_loaded_in(pos);
        self.bluemap.remove(&pos);
        self.sections.insert(pos, section);
        true
    }

    /// Drops the loaded-chunk memo of `chunk` (it unloaded): its next ingest writes every section.
    pub fn forget_loaded_chunk(&mut self, chunk: [i32; 2]) {
        self.loaded_memos.remove(&chunk);
    }

    /// Drops the loaded-chunk memos of the four chunks under a detail-0 section whose content
    /// changed by other means than their own ingest.
    fn forget_loaded_in(&mut self, pos: OctreeSectionPos) {
        if pos.detail == 0 && !self.loaded_memos.is_empty() {
            for (cx, cz) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                self.loaded_memos.remove(&[pos.x * 2 + cx, pos.z * 2 + cz]);
            }
        }
    }

    /// Replace a section with a newer copy from the server, which carries no coverage proof.
    /// Not marked dirty: the caller queues it for meshing.
    pub fn replace_section(&mut self, section: OctreeSection) {
        let pos = section.pos;
        self.bluemap.remove(&pos);
        self.take_proof(pos);
        self.covered_subchunks.remove(&pos);
        self.forget_column_stack((pos.detail, pos.x, pos.z));
        self.forget_loaded_in(pos);
        self.sections.insert(pos, section);
    }

    /// Insert a section drawn from a server's BlueMap where nothing else holds its position (or
    /// an older BlueMap section does): real, generated, saved or synced data always wins, and
    /// takes the position over when it comes (`write`, `replace_section`, propagation). Never
    /// marked dirty, so never saved: the caller queues it for meshing. `false`: not taken.
    pub fn put_bluemap_section(&mut self, section: OctreeSection) -> bool {
        let pos = section.pos;
        let ours = self.bluemap.contains(&pos);
        if !ours && (self.sections.contains_key(&pos) || self.complete_sections.contains_key(&pos))
        {
            return false;
        }
        self.bluemap.insert(pos);
        self.sections.insert(pos, section);
        true
    }

    /// Whether `pos` holds BlueMap data (`put_bluemap_section`).
    pub fn is_bluemap(&self, pos: OctreeSectionPos) -> bool {
        self.bluemap.contains(&pos)
    }

    /// Remove up to `limit` clean (already saved / non-dirty) sections whose horizontal distance
    /// from `(cam_x, cam_z)` exceeds their detail level's eviction radius `evict_dists[detail]`
    /// and that are not excluded by `skip`, so the caller can move them into `KeptSections` and
    /// free their GPU arena slots.
    ///
    /// For evicted detail-0 sections, shrinks or removes `distant_column_ys` ONLY for columns
    /// inside the actually evicted sections (never touching straddling, dirty/unsaved, or
    /// still-resident sections).
    pub fn take_evictable_out_of_range(
        &mut self,
        cam_x: f64,
        cam_z: f64,
        evict_dists: [f64; 5],
        limit: usize,
        mut skip: impl FnMut(OctreeSectionPos) -> bool,
    ) -> Vec<(OctreeSection, bool)> {
        if limit == 0 || self.sections.is_empty() {
            return Vec::new();
        }
        let max_sq = evict_dists.map(|d| d * d);
        let evictable = |store: &Self, pos: OctreeSectionPos, d_sq: f64| {
            d_sq > max_sq[(pos.detail as usize).min(4)] && !store.dirty.contains(&pos)
        };
        // The scan visits every stored section: run it only when its result can have changed,
        // and hand out what it found over the following requests.
        let rescan = self.evict_scan.queue.is_empty()
            && !self
                .evict_scan
                .still_valid(cam_x, cam_z, evict_dists, self.sections.len());
        if rescan {
            let mut margin = f64::INFINITY;
            let mut blocked = false;
            // Farthest first, ties by position: the same sections leave in every run (map order
            // is per process), and the ones the camera is least likely to come back to go first.
            let mut candidates: Vec<(f64, OctreeSectionPos)> = Vec::new();
            for &pos in self.sections.keys() {
                let d_sq = crate::kept::horizontal_min_dist_sq(pos, cam_x, cam_z);
                let r = evict_dists[(pos.detail as usize).min(4)];
                if d_sq <= r * r {
                    margin = margin.min(r - d_sq.sqrt());
                } else if evictable(self, pos, d_sq) && !skip(pos) {
                    candidates.push((d_sq, pos));
                } else {
                    blocked = true;
                }
            }
            // Nearest first, so the farthest come off the back.
            candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
            self.evict_scan = EvictScan {
                queue: candidates.into_iter().map(|(_, p)| p).collect(),
                at: Some((cam_x, cam_z, evict_dists, std::time::Instant::now())),
                margin,
                len: self.sections.len(),
                blocked,
            };
        }
        let mut candidates = Vec::new();
        while candidates.len() < limit {
            let Some(pos) = self.evict_scan.queue.pop() else {
                break;
            };
            // Re-checked for this request: the camera may have moved, and the section may have
            // gone, been rewritten or be unsaved since the scan.
            let d_sq = crate::kept::horizontal_min_dist_sq(pos, cam_x, cam_z);
            if self.sections.contains_key(&pos) && evictable(self, pos, d_sq) && !skip(pos) {
                candidates.push(pos);
            } else {
                // Left for a later scan, which runs once the queue is empty.
                self.evict_scan.blocked = true;
            }
        }
        let mut evicted_d0: Vec<OctreeSectionPos> = Vec::new();
        let mut out = Vec::with_capacity(candidates.len());
        for pos in candidates {
            let complete = self.take_proof(pos).is_some();
            self.covered_subchunks.remove(&pos);
            // Column bits are shared by every row of the stack: once a row is gone they no longer
            // prove its columns, and a later promotion would mark the evicted row as air.
            self.forget_column_stack((pos.detail, pos.x, pos.z));
            if pos.detail == 0 {
                evicted_d0.push(pos);
            }
            self.forget_loaded_in(pos);
            self.bluemap.remove(&pos);
            if let Some(section) = self.sections.remove(&pos) {
                out.push((section, complete));
            }
        }
        // Removals lower the count the next request compares against; arrivals don't.
        self.evict_scan.len = self.evict_scan.len.saturating_sub(out.len());
        // A d0 stack with no row left loses its chunk owners: a stale Loaded/Saved owner would
        // refuse the columns' re-generation and re-ingest, and mark them known with no data.
        let gone_stacks: BTreeSet<(i32, i32)> = evicted_d0
            .iter()
            .map(|p| (p.x, p.z))
            .filter(|&(x, z)| !self.has_d0_row(x, z))
            .collect();
        for (x, z) in gone_stacks {
            for (cx, cz) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                self.chunk_sources.remove(&[x * 2 + cx, z * 2 + cz]);
            }
        }
        if !evicted_d0.is_empty() && !self.distant_column_ys.is_empty() {
            let edge = SECTION_EDGE as i32;
            for pos in evicted_d0 {
                let sy = pos.y.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
                let x0 = pos.x * edge;
                let z0 = pos.z * edge;
                for bz in z0..z0 + edge {
                    for bx in x0..x0 + edge {
                        if let std::collections::hash_map::Entry::Occupied(mut e) =
                            self.distant_column_ys.entry((bx, bz))
                        {
                            let (lo, hi) = *e.get();
                            if sy <= lo && sy >= hi {
                                e.remove();
                            } else if sy == lo {
                                e.insert((lo + 1, hi));
                            } else if sy == hi {
                                e.insert((lo, hi - 1));
                            }
                        }
                    }
                }
            }
        }
        out
    }

    pub(crate) fn mark_coarse_target_unavailable(&mut self, pos: SectionPos) {
        self.terminal_coarse_targets.write(pos).insert(pos);
    }

    pub(crate) fn invalidate_coarse_target(&mut self, pos: SectionPos) -> bool {
        self.terminal_coarse_targets.write(pos).remove(&pos)
    }

    /// Column coverage of the four horizontal octree stacks under one scheduler leaf,
    /// in x-fastest order. A full-height set of proven rows also covers the stack.
    /// For detail 0, distant generation culls underground subchunks below `DISTANT_SOLID_FLOOR`
    /// (and `.dhoct` never saves empty culled underground sections), so checking from
    /// `lo.max(DISTANT_SOLID_FLOOR)` covers both freshly generated and reopened detail-0 stacks.
    pub(crate) fn coarse_coverage(&self, pos: SectionPos) -> [[u64; 16]; 4] {
        let detail = pos.detail;
        let span = (SECTION_EDGE as i32) << detail;
        std::array::from_fn(|i| {
            let x = pos.x * 2 + (i % 2) as i32;
            let z = pos.z * 2 + (i / 2) as i32;
            if self.y_bounds.is_some_and(|(lo, hi)| {
                let eff_lo = if detail == 0 {
                    lo.max(DISTANT_SOLID_FLOOR)
                } else {
                    lo
                };
                (eff_lo.div_euclid(span)..=(hi - 1).div_euclid(span))
                    .all(|y| self.is_section_complete(OctreeSectionPos::new(detail, x, y, z)))
            }) {
                [u64::MAX; 16]
            } else {
                self.partial_column_stacks
                    .get(&(detail, x, z))
                    .map_or([0; 16], |words| **words)
            }
        })
    }

    pub(crate) fn coarse_cells_needed(&self, pos: SectionPos) -> Vec<(usize, usize)> {
        if self.terminal_coarse_targets.contains(&pos) {
            return Vec::new();
        }
        let coverage = self.coarse_coverage(pos);
        if coverage == [[u64::MAX; 16]; 4] {
            return Vec::new();
        }
        (0..SECTION_SIZE)
            .flat_map(|z| (0..SECTION_SIZE).map(move |x| (x, z)))
            .filter(|&(x, z)| !coarse_cell_covered(&coverage, x, z))
            .collect()
    }

    /// Compact, shared snapshot of coverage metadata for non-blocking target selection on the
    /// server tick while the ingest actor owns the 32³ section store. Patches the spare snapshot
    /// with the keys written since it was current when nobody holds it any more, and copies the
    /// maps whole otherwise.
    pub(crate) fn coverage_snapshot(&mut self) -> Arc<CoverageSnapshot> {
        let cur = CoverageKeys {
            complete: self.complete_sections.take_log(),
            stacks: self.partial_column_stacks.take_log(),
            terminal: self.terminal_coarse_targets.take_log(),
        };
        let cache = &mut self.coverage_cache;
        let mut next = cache.spare.take();
        let patched = match (next.as_mut().and_then(Arc::get_mut), &cache.prev, &cur) {
            (
                Some(snap),
                CoverageKeys {
                    complete: Some(c0),
                    stacks: Some(s0),
                    terminal: Some(t0),
                },
                CoverageKeys {
                    complete: Some(c1),
                    stacks: Some(s1),
                    terminal: Some(t1),
                },
            ) => {
                snap.y_bounds = self.y_bounds;
                for k in c0.iter().chain(c1) {
                    if self.complete_sections.contains_key(k) {
                        snap.complete_sections.insert(*k);
                    } else {
                        snap.complete_sections.remove(k);
                    }
                }
                for k in s0.iter().chain(s1) {
                    match self.partial_column_stacks.get(k) {
                        Some(words) => snap.partial_column_stacks.insert(*k, **words),
                        None => snap.partial_column_stacks.remove(k),
                    };
                }
                for k in t0.iter().chain(t1) {
                    if self.terminal_coarse_targets.contains(k) {
                        snap.terminal_coarse_targets.insert(*k);
                    } else {
                        snap.terminal_coarse_targets.remove(k);
                    }
                }
                true
            }
            _ => false,
        };
        let next = match next {
            Some(snap) if patched => snap,
            _ => Arc::new(self.full_coverage_snapshot()),
        };
        let cache = &mut self.coverage_cache;
        cache.spare = cache.published.replace(Arc::clone(&next));
        cache.prev = cur;
        next
    }

    /// The coverage maps copied whole ([`Self::coverage_snapshot`]'s fallback).
    fn full_coverage_snapshot(&self) -> CoverageSnapshot {
        CoverageSnapshot {
            y_bounds: self.y_bounds,
            complete_sections: self.complete_sections.keys().copied().collect(),
            partial_column_stacks: self
                .partial_column_stacks
                .iter()
                .map(|(&k, v)| (k, **v))
                .collect(),
            terminal_coarse_targets: (*self.terminal_coarse_targets).clone(),
        }
    }
    /// G4: ingest a palette-indexed [`mod_api::ColumnGrid`] directly into `pos.detail` octree
    /// sections. Block and biome palettes are translated once by the caller (`O(palette)`), and
    /// full vertical spans are written from the grid's flat span buffer. Returns the number of
    /// non-void columns written.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ingest_column_grid(
        &mut self,
        pos: SectionPos,
        cells: &[(usize, usize)],
        grid: &mod_api::ColumnGrid,
        grid_cell_origin: (usize, usize),
        block_ids: &[u32],
        biome_ids: &[u16],
        canopy: &[Option<(crate::canopy::CanopyKind, u32)>],
        water_block: u32,
        opacity: &dyn Fn(u32) -> u8,
    ) -> usize {
        let level = pos.detail;
        // Stand-in leaves over a land column of a forest biome: `(leaf id, [y0, y1))` in blocks.
        let canopy_at = |dx: usize, dz: usize, bx: i32, bz: i32, step: i32, top: Option<i32>| {
            let top = top?;
            if grid.column_water_y(dx, dz).is_some_and(|w| w >= top) {
                return None;
            }
            let (kind, leaf) = canopy
                .get(grid.column_biome_index(dx, dz)? as usize)
                .copied()??;
            Some((leaf, crate::canopy::canopy_run(kind, bx, bz, step, top)?))
        };
        let edge = SECTION_EDGE as i32;
        let origin = pos.block_origin();
        let step = pos.cell_size();
        let mut written = 0usize;
        // The grid's column runs, written to each section once at the end ([`Self::apply_fills`]):
        // a grid touches a handful of sections thousands of times, and each `write` costs four
        // map lookups. The columns are marked known after them, as each was after its own writes.
        let mut fills: Vec<ColumnFill> = Vec::new();
        let mut known: Vec<(u8, i32, i32, usize, usize)> = Vec::new();

        if level == 0 {
            for &(cx, cz) in cells {
                let bx = origin.0 + cx as i32;
                let bz = origin.1 + cz as i32;
                let (sx, sz) = (bx.div_euclid(edge), bz.div_euclid(edge));
                let (lx, lz) = (bx.rem_euclid(edge) as usize, bz.rem_euclid(edge) as usize);
                if !self.accept([bx >> 4, bz >> 4], IngestSource::Distant) {
                    // A loaded/saved owner holds the whole column: it is known.
                    known.push((0, sx, sz, lx, lz));
                    continue;
                }
                let (Some(dx), Some(dz)) = (
                    cx.checked_sub(grid_cell_origin.0),
                    cz.checked_sub(grid_cell_origin.1),
                ) else {
                    continue;
                };
                let spans = grid.column_spans(dx, dz);
                if let Some((lo_sy, hi_sy)) = self.distant_column_ys.remove(&(bx, bz)) {
                    for sy in i32::from(lo_sy)..=i32::from(hi_sy) {
                        fills.push(ColumnFill::new(
                            OctreeSectionPos::new(0, sx, sy, sz),
                            (lx, lz),
                            0,
                            SECTION_EDGE,
                            Voxel::AIR,
                        ));
                    }
                }
                // The column is generated top to bottom: once every column of the d0 stack is,
                // the stack is complete (unwritten sections are proven air), so coarse parents
                // can hand off to it. Marked after the column's writes, which strip proofs.
                if spans.is_empty() {
                    known.push((0, sx, sz, lx, lz));
                    continue;
                }
                let biome = grid
                    .column_biome_index(dx, dz)
                    .and_then(|i| biome_ids.get(i as usize).copied())
                    .unwrap_or(0);
                let water_y = grid.column_water_y(dx, dz);
                let surface_y = grid.column_surface_y(dx, dz);
                let floor_y = surface_y
                    .map(|h| (h - 1).min(DISTANT_SOLID_FLOOR))
                    .unwrap_or(DISTANT_SOLID_FLOOR);
                let mut min_y = i32::MAX;
                let mut max_y = i32::MIN;
                let mut fill_d0 = |y0: i32, y1: i32, voxel: Voxel| {
                    if y0 >= y1 {
                        return;
                    }
                    for sy in y0.div_euclid(edge)..=(y1 - 1).div_euclid(edge) {
                        let sec_y0 = sy * edge;
                        let ly0 = (y0 - sec_y0).max(0) as usize;
                        let ly1 = (y1 - sec_y0).min(edge) as usize;
                        fills.push(ColumnFill::new(
                            OctreeSectionPos::new(0, sx, sy, sz),
                            (lx, lz),
                            ly0,
                            ly1,
                            voxel,
                        ));
                    }
                };
                for span in spans {
                    let id = block_ids.get(span.block as usize).copied().unwrap_or(0);
                    if id == 0 {
                        continue;
                    }
                    let y0 = span.y0.max(floor_y);
                    let y1 = span.y1;
                    if y0 >= y1 {
                        continue;
                    }
                    min_y = min_y.min(y0);
                    max_y = max_y.max(y1);
                    if id == water_block
                        && let Some(wy) = water_y
                    {
                        // One sky light for the whole run, the one at its bottom: only the
                        // seabed's faces read it, and one fill beats one write per voxel.
                        let depth = (wy - 1 - y0).clamp(0, 15) as u8;
                        fill_d0(y0, y1, Voxel::new(id, biome, 15 - depth, 0));
                    } else {
                        fill_d0(y0, y1, Voxel::new(id, biome, 15, 0));
                    }
                }
                let top = spans.last().map(|s| s.y1).filter(|_| min_y <= max_y);
                if let Some((leaf, (y0, y1))) = canopy_at(dx, dz, bx, bz, 1, top) {
                    fill_d0(y0, y1, Voxel::new(leaf, biome, 15, 0));
                    max_y = max_y.max(y1);
                }
                if min_y > max_y {
                    known.push((0, sx, sz, lx, lz));
                    continue;
                }
                let sky_top = max_y + edge;
                fill_d0(max_y, sky_top, Voxel::air_with_light(15, 0));
                let lo_sy = min_y
                    .div_euclid(edge)
                    .clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                    as i16;
                let hi_sy = (sky_top - 1)
                    .div_euclid(edge)
                    .clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                    as i16;
                self.distant_column_ys.insert((bx, bz), (lo_sy, hi_sy));
                known.push((0, sx, sz, lx, lz));
                written += 1;
            }
            self.apply_fills(&mut fills, &known);
            return written;
        }

        // Coarse detail (`level >= 1`).
        let coverage = (level <= MAX_OCTREE_DETAIL).then(|| self.coarse_coverage(pos));
        let bounds = self
            .y_bounds
            .map(|(lo, hi)| (lo >> level, (hi - 1) >> level));
        let mut observed = HashMap::<(i32, i32), (i32, i32)>::new();
        if bounds.is_none() {
            for p in self.sections.keys().filter(|p| p.detail == level) {
                let lo = p.y * edge;
                let hi = lo + edge - 1;
                let span = observed.entry((p.x, p.z)).or_insert((lo, hi));
                *span = (span.0.min(lo), span.1.max(hi));
            }
        }

        for &(cx, cz) in cells {
            let bx = origin.0 + cx as i32 * step;
            let bz = origin.1 + cz as i32 * step;
            let owned = matches!(
                self.source_of([bx >> 4, bz >> 4]),
                Some(IngestSource::Loaded | IngestSource::Saved)
            );
            if !owned
                && let Some(bits) = coverage.as_ref()
                && crate::octree_ingest::coarse_cell_covered(bits, cx, cz)
            {
                continue;
            }
            let (vx, vz) = (bx >> level, bz >> level);
            let (sx, sz) = (vx.div_euclid(edge), vz.div_euclid(edge));
            let (lx, lz) = (vx.rem_euclid(edge) as usize, vz.rem_euclid(edge) as usize);

            if owned {
                if level > MAX_OCTREE_DETAIL {
                    continue;
                }
                let Some((lo, hi)) = bounds else { continue };
                let (source_x, source_z) = (bx.div_euclid(edge), bz.div_euclid(edge));
                let x = bx.rem_euclid(edge) as usize >> level;
                let z = bz.rem_euclid(edge) as usize >> level;
                for sy in lo.div_euclid(edge)..=hi.div_euclid(edge) {
                    let sec_pos = OctreeSectionPos::new(level, sx, sy, sz);
                    let base = sy * edge;
                    let first = lo.max(base);
                    let last = hi.min(base + edge - 1);
                    let mut voxels = [Voxel::AIR; SECTION_EDGE];
                    let start = (first - base) as usize;
                    let end = (last - base) as usize + 1;
                    for (y, voxel) in (first..=last).zip(&mut voxels[start..end]) {
                        let by = y << level;
                        let source =
                            OctreeSectionPos::new(0, source_x, by.div_euclid(edge), source_z);
                        if let Some(section) = self.section(source) {
                            *voxel = Self::mip_voxel(
                                section,
                                level,
                                x,
                                by.rem_euclid(edge) as usize >> level,
                                z,
                                opacity,
                            );
                        }
                    }
                    if self.sections.contains_key(&sec_pos)
                        || voxels[start..end].iter().any(|&v| v != Voxel::AIR)
                    {
                        self.write(sec_pos, false, |s| {
                            for (ly, &voxel) in (start..end).zip(&voxels[start..end]) {
                                s.set(lx, ly, lz, voxel);
                            }
                        });
                    }
                }
            } else {
                let (Some(dx), Some(dz)) = (
                    cx.checked_sub(grid_cell_origin.0),
                    cz.checked_sub(grid_cell_origin.1),
                ) else {
                    continue;
                };
                let spans = grid.column_spans(dx, dz);
                let biome = grid
                    .column_biome_index(dx, dz)
                    .and_then(|i| biome_ids.get(i as usize).copied())
                    .unwrap_or(0);
                let water_top = grid.column_water_y(dx, dz).map(|w| (w - 1) >> level);
                let top_vy = spans.last().map(|s| (s.y1 - 1) >> level).or(water_top);
                let bottom_vy = spans.first().map(|s| s.y0 >> level);
                let (lo, hi) = bounds.unwrap_or_else(|| {
                    let b = bottom_vy.unwrap_or(0);
                    let t = top_vy.unwrap_or(0) + edge;
                    let lo = b.div_euclid(edge) * edge;
                    let hi = t.div_euclid(edge) * edge + edge - 1;
                    let span = observed.entry((sx, sz)).or_insert((lo, hi));
                    *span = (span.0.min(lo), span.1.max(hi));
                    *span
                });
                let sections = &self.sections;
                let mut fill_span = |y0: i32, y1: i32, voxel: Voxel| {
                    let (y0, y1) = (y0.max(lo), y1.min(hi + 1));
                    if y0 >= y1 {
                        return;
                    }
                    for sy in y0.div_euclid(edge)..=(y1 - 1).div_euclid(edge) {
                        let sec_pos = OctreeSectionPos::new(level, sx, sy, sz);
                        // Air into a section not stored changes nothing (one this grid creates
                        // holds air in this column already).
                        if voxel == Voxel::AIR && !sections.contains_key(&sec_pos) {
                            continue;
                        }
                        let sec_y0 = sy * edge;
                        let ly0 = (y0 - sec_y0).max(0) as usize;
                        let ly1 = (y1 - sec_y0).min(edge) as usize;
                        fills.push(ColumnFill::new(sec_pos, (lx, lz), ly0, ly1, voxel));
                    }
                };
                if spans.is_empty() {
                    fill_span(lo, hi + 1, Voxel::AIR);
                } else {
                    let mut cursor = lo;
                    for span in spans {
                        let id = block_ids.get(span.block as usize).copied().unwrap_or(0);
                        if id == 0 {
                            continue;
                        }
                        let vy0 = span.y0 >> level;
                        let vy1 = ((span.y1 - 1) >> level) + 1;
                        if vy0 > cursor {
                            fill_span(cursor, vy0, Voxel::AIR);
                        }
                        if id == water_block
                            && let Some(wt) = water_top
                        {
                            // One sky light per run, as at detail 0.
                            let from = vy0.max(lo);
                            let sky = 15 - (wt - from).clamp(0, 15) as u8;
                            fill_span(from, vy1, Voxel::new(id, biome, sky, 0));
                        } else {
                            fill_span(vy0, vy1, Voxel::new(id, biome, 15, 0));
                        }
                        cursor = cursor.max(vy1);
                    }
                    let top = spans.last().map(|s| s.y1);
                    if let Some((leaf, (y0, y1))) = canopy_at(dx, dz, bx, bz, step, top) {
                        let (vy0, vy1) = (y0 >> level, ((y1 - 1) >> level) + 1);
                        let vy0 = vy0.max(cursor);
                        if vy0 < vy1 {
                            fill_span(cursor, vy0, Voxel::air_with_light(15, 0));
                            fill_span(vy0, vy1, Voxel::new(leaf, biome, 15, 0));
                            cursor = vy1;
                        }
                    }
                    let sky_top = cursor + edge;
                    fill_span(cursor, sky_top, Voxel::air_with_light(15, 0));
                    fill_span(sky_top, hi + 1, Voxel::AIR);
                    written += 1;
                }
            }

            if level <= MAX_OCTREE_DETAIL {
                known.push((level, sx, sz, lx, lz));
            }
        }
        self.apply_fills(&mut fills, &known);

        written
    }

    /// Writes a grid's buffered column runs, each section once with its runs in the order they
    /// were made, then marks its columns known.
    fn apply_fills(&mut self, fills: &mut [ColumnFill], known: &[(u8, i32, i32, usize, usize)]) {
        // Grouped by section in arrival order (a column's air before its blocks); a grid touches
        // few sections, so a linear search from the last one used finds each.
        let mut groups: Vec<(OctreeSectionPos, Vec<u32>)> = Vec::new();
        let mut at = 0usize;
        for (i, f) in fills.iter().enumerate() {
            if groups.get(at).is_none_or(|g| g.0 != f.pos) {
                at = match groups.iter().position(|g| g.0 == f.pos) {
                    Some(g) => g,
                    None => {
                        groups.push((f.pos, Vec::new()));
                        groups.len() - 1
                    }
                };
            }
            groups[at].1.push(i as u32);
        }
        for (pos, members) in groups {
            self.write(pos, false, |s| {
                s.fill_columns(members.iter().map(|&i| {
                    let f = &fills[i as usize];
                    (
                        usize::from(f.lx),
                        usize::from(f.lz),
                        usize::from(f.ly0),
                        usize::from(f.ly1),
                        f.voxel,
                    )
                }));
            });
        }
        for &(level, sx, sz, lx, lz) in known {
            self.mark_column_known(level, sx, sz, lx, lz);
        }
    }

    /// Whether any detail-0 section of the `(x, z)` column stack is still stored.
    fn has_d0_row(&self, x: i32, z: i32) -> bool {
        match self.y_bounds {
            Some((lo, hi)) => {
                let edge = SECTION_EDGE as i32;
                (lo.div_euclid(edge)..=(hi - 1).div_euclid(edge)).any(|y| {
                    self.sections
                        .contains_key(&OctreeSectionPos::new(0, x, y, z))
                })
            }
            None => self
                .sections
                .keys()
                .any(|p| p.detail == 0 && p.x == x && p.z == z),
        }
    }

    /// Whether every detail-0 row of a column stack, from the distant floor up, is complete.
    fn d0_stack_complete(&self, x: i32, z: i32) -> bool {
        let Some((lo, hi)) = self.y_bounds else {
            return false;
        };
        let edge = SECTION_EDGE as i32;
        (lo.max(DISTANT_SOLID_FLOOR).div_euclid(edge)..=(hi - 1).div_euclid(edge)).all(|y| {
            self.complete_sections
                .contains_key(&OctreeSectionPos::new(0, x, y, z))
        })
    }

    /// Record one fully known column of a column stack; promote the stack when all are known.
    fn mark_column_known(&mut self, level: u8, sx: i32, sz: i32, lx: usize, lz: usize) {
        let stack = (level, sx, sz);
        let bit = lx + lz * SECTION_EDGE;
        let known = |words: &[u64; 16]| words[bit / 64] & (1 << (bit % 64)) != 0;
        // A column already known changes nothing, so it is not logged.
        if !self.partial_column_stacks.get(&stack).is_some_and(|w| known(w)) {
            let words = self.partial_column_stacks.write(stack).entry(stack).or_default();
            words[bit / 64] |= 1 << (bit % 64);
        }
        if self
            .partial_column_stacks
            .get(&stack)
            .is_some_and(|words| words.iter().all(|&word| word == u64::MAX))
        {
            self.promote_column_stack(stack);
        }
    }

    /// Reduce an aligned footprint of authoritative D0 voxels with the regular mip rule.
    fn mip_voxel(
        section: &OctreeSection,
        detail: u8,
        x: usize,
        y: usize,
        z: usize,
        opacity: &dyn Fn(u32) -> u8,
    ) -> Voxel {
        if detail == 0 {
            return section.get(x, y, z);
        }
        mip_voxels(
            std::array::from_fn(|i| {
                Self::mip_voxel(
                    section,
                    detail - 1,
                    x * 2 + (i >> 2),
                    y * 2 + ((i >> 1) & 1),
                    z * 2 + (i & 1),
                    opacity,
                )
            }),
            opacity,
        )
    }

    /// Rebuild ancestors of dirty detail-0 sections, and return every touched position once.
    /// Direct coarse samples are already at the target detail: do not create new coarse-only
    /// fallback meshes above them, which could hide them while unrelated octants are missing.
    ///
    /// Early exit: a parent whose rebuilt voxels and completeness proof are both unchanged is
    /// neither touched (remeshed) nor propagated further, so a block change that doesn't alter a
    /// mip stops at the first level it doesn't alter.
    pub fn propagate_dirty(
        &mut self,
        opacity: &(dyn Fn(u32) -> u8 + Sync),
    ) -> Vec<OctreeSectionPos> {
        let mut touched: BTreeSet<_> = self.dirty.drain().collect();
        let mut dirty: BTreeSet<_> = touched.iter().copied().filter(|p| p.detail == 0).collect();
        for _ in 1..=MAX_OCTREE_DETAIL {
            if dirty.is_empty() {
                break;
            }
            let parents: Vec<_> = dirty
                .iter()
                .filter_map(|pos| pos.parent())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            // A level's parents read only their children and their own old section, and the
            // apply step writes only parents: plan them in parallel, apply in the old order.
            let plans = {
                let this = &*self;
                let dirty = &dirty;
                let plan = |parent: &OctreeSectionPos| this.plan_parent(*parent, dirty, opacity);
                parallel_map(&parents, plan)
            };
            let mut updated = BTreeSet::new();
            for plan in plans.into_iter().flatten() {
                let parent = plan.parent;
                let was_complete = self.complete_sections.get(&parent).copied();
                if let Some(merged) = plan.merged {
                    self.bluemap.remove(&parent);
                    self.sections.insert(parent, merged);
                }
                if plan.overwrites_sampled_columns {
                    // A partial child can replace sampled columns with unknown voxels.
                    self.forget_column_stack((parent.detail, parent.x, parent.z));
                }
                // Retained direct octants do not acquire a new mip proof.
                if plan.mip_proof {
                    self.complete_sections.write(parent).insert(parent, CompleteKind::Mip);
                } else if !plan.preserve {
                    self.take_proof(parent);
                }
                if plan.content_changed
                    || self.complete_sections.get(&parent).copied() != was_complete
                {
                    updated.insert(parent);
                }
            }
            touched.extend(updated.iter().copied());
            dirty = updated;
        }
        touched.into_iter().collect()
    }

    /// The read-only half of one parent's rebuild in [`Self::propagate_dirty`]; `None` when no
    /// complete dirty child can replace a preserved parent's sampled bytes.
    fn plan_parent(
        &self,
        parent: OctreeSectionPos,
        dirty: &BTreeSet<OctreeSectionPos>,
        opacity: &(dyn Fn(u32) -> u8 + Sync),
    ) -> Option<ParentPlan> {
        // Sampled coarse columns (a Direct proof, or a stack still being sampled) are only
        // replaced by complete children: merging a partial child would wipe the sampled
        // columns' proof, and the parent could then never hand off to its children.
        let preserve = self.complete_sections.get(&parent) == Some(&CompleteKind::Direct)
            || self
                .partial_column_stacks
                .contains_key(&(parent.detail, parent.x, parent.z));
        let children = parent.children().unwrap();
        let outside = children.map(|child| {
            self.y_bounds
                .is_some_and(|b| is_out_of_build_height(child, b))
        });
        let complete: [bool; 8] =
            std::array::from_fn(|i| outside[i] || self.is_section_complete(children[i]));
        let use_child: [bool; 8] = std::array::from_fn(|i| {
            !outside[i] && (!preserve || (dirty.contains(&children[i]) && complete[i]))
        });
        if preserve && !use_child.into_iter().any(|use_it| use_it) {
            return None;
        }
        let rebuild_all = (0..8).all(|i| outside[i] || (use_child[i] && complete[i]));
        let mut plan = ParentPlan {
            parent,
            preserve,
            merged: None,
            // Touched as before unless the rebuild below proves an existing section unchanged.
            content_changed: true,
            overwrites_sampled_columns: false,
            mip_proof: rebuild_all && !outside.iter().all(|&o| o),
        };
        let existing = self.sections.get(&parent);
        let air = existing.map(|_| OctreeSection::new(parent));
        let refs = std::array::from_fn(|i| {
            if use_child[i] {
                self.sections
                    .get(&children[i])
                    .or(air.as_ref().filter(|_| complete[i]))
            } else if outside[i] && (!preserve || rebuild_all) {
                air.as_ref()
            } else {
                None
            }
        });
        if refs.iter().any(Option::is_some) {
            plan.overwrites_sampled_columns = refs
                .iter()
                .zip(complete)
                .any(|(child, complete)| child.is_some() && !complete);
            let merged = downsample_2x2x2_onto(parent, existing, &refs, opacity);
            // Only an existing section rebuilt identical is skipped: a first build is
            // always touched (its mesh and the arena's empty-region marks follow from it).
            plan.content_changed = existing.is_none_or(|e| !e.same_voxels(&merged));
            // An identical rebuild keeps the stored section and its revision (the
            // revision is also the section's sync timestamp for remote clients).
            if plan.content_changed && (!merged.is_empty() || existing.is_some()) {
                plan.merged = Some(merged);
            }
        }
        Some(plan)
    }
}

/// One parent's rebuild, planned by [`OctreeIngestStore::plan_parent`] and applied in order.
struct ParentPlan {
    parent: OctreeSectionPos,
    preserve: bool,
    merged: Option<OctreeSection>,
    content_changed: bool,
    overwrites_sampled_columns: bool,
    mip_proof: bool,
}

/// `items.iter().map(f)`, split across up to 4 scoped threads when there are enough items to
/// pay for them (a level of a burst usually has tens to hundreds of parents).
fn parallel_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    const MIN_PER_THREAD: usize = 8;
    let threads = (items.len() / MIN_PER_THREAD).clamp(1, 4);
    if threads == 1 {
        return items.iter().map(f).collect();
    }
    let chunk = items.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let f = &f;
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|part| scope.spawn(move || part.iter().map(f).collect::<Vec<_>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("propagate worker"))
            .collect()
    })
}

/// Ingest one chunk (G1 when `src == Loaded`, G3 when `Saved`) at chunk coordinate `chunk`.
/// Returns `false` without writing when a higher-priority source already owns the chunk.
///
/// `block_id` maps a block handle to its block id (`0` = air), `biome_id` maps a biome
/// identifier. Every 16³ vanilla section lands in exactly one 32³ octree section.
pub fn ingest_chunk<S: ChunkVoxelSource>(
    store: &mut OctreeIngestStore,
    chunk: [i32; 2],
    snap: &S,
    src: IngestSource,
    block_id: &mut dyn FnMut(S::Block) -> u32,
    biome_id: &mut dyn FnMut(&str) -> u16,
) -> bool {
    ingest_chunk_culled(store, chunk, snap, src, false, block_id, biome_id)
}

/// Like [`ingest_chunk`], but skips vanilla sections wholly below [`DISTANT_SOLID_FLOOR`]
/// when `cull_distant_underground` is true. Voxels in the remaining sections are ingested normally.
pub fn ingest_chunk_culled<S: ChunkVoxelSource>(
    store: &mut OctreeIngestStore,
    chunk: [i32; 2],
    snap: &S,
    src: IngestSource,
    cull_distant_underground: bool,
    block_id: &mut dyn FnMut(S::Block) -> u32,
    biome_id: &mut dyn FnMut(&str) -> u16,
) -> bool {
    ingest_chunk_inner(
        store,
        chunk,
        snap,
        src,
        cull_distant_underground,
        None,
        block_id,
        biome_id,
    )
    .is_some()
}

/// G1 re-ingest of a loaded chunk that skips the sections `reuse` proves unchanged since the
/// chunk's last ingest (same storage, same open sky coming in from above), when the store still
/// holds what that ingest wrote. Records this ingest for the next one. `None` when refused.
pub fn ingest_loaded_chunk_reusing<S: ChunkVoxelSource>(
    store: &mut OctreeIngestStore,
    chunk: [i32; 2],
    snap: &S,
    reuse: LoadedReuse<'_>,
    block_id: &mut dyn FnMut(S::Block) -> u32,
    biome_id: &mut dyn FnMut(&str) -> u16,
) -> Option<IngestCounts> {
    ingest_chunk_inner(
        store,
        chunk,
        snap,
        IngestSource::Loaded,
        false,
        Some(reuse),
        block_id,
        biome_id,
    )
}

#[allow(clippy::too_many_arguments)]
fn ingest_chunk_inner<S: ChunkVoxelSource>(
    store: &mut OctreeIngestStore,
    chunk: [i32; 2],
    snap: &S,
    src: IngestSource,
    cull_distant_underground: bool,
    reuse: Option<LoadedReuse<'_>>,
    block_id: &mut dyn FnMut(S::Block) -> u32,
    biome_id: &mut dyn FnMut(&str) -> u16,
) -> Option<IngestCounts> {
    let count = snap.section_count();
    // The memo describes what this chunk's last loaded ingest wrote; it holds only while that
    // ingest still owns the chunk and nothing else has written there since (see its removals).
    let owned_by_loaded = store.chunk_sources.get(&chunk) == Some(&IngestSource::Loaded);
    if count == 0 || !store.accept(chunk, src) {
        return None;
    }
    let min_y = snap.min_y();
    // Clears every memo when the build height changes.
    store.set_y_bounds((min_y, min_y + (count * VANILLA_SECTION) as i32));
    let memo = store.loaded_memos.remove(&chunk);
    let prior = match (reuse, memo) {
        (
            Some(LoadedReuse {
                base: Some((base, changed)),
                ..
            }),
            Some(memo),
        ) if owned_by_loaded
            && memo.seq == base
            && changed.len() == count
            && memo.open.len() == count =>
        {
            Some((changed, memo.open))
        }
        _ => None,
    };
    let mut counts = IngestCounts::default();
    let mut open_record: Vec<([u64; 4], [u64; 4])> = if reuse.is_some() {
        vec![([0; 4], [0; 4]); count]
    } else {
        Vec::new()
    };
    let edge = SECTION_EDGE as i32;
    let (ox, oz) = (chunk[0] * 16, chunk[1] * 16);
    let (sx, sz) = (ox.div_euclid(edge), oz.div_euclid(edge));
    let (off_x, off_z) = (ox.rem_euclid(edge) as usize, oz.rem_euclid(edge) as usize);

    // Top-down: air above a column's highest block sees the open sky, whatever lighting says (a
    // chunk that is not lit yet reads 0, which draws every face beside it black).
    let mut open = [true; VANILLA_SECTION * VANILLA_SECTION];
    let mut bulk_ids = [0u16; 4096];
    let mut bulk_light = [0u8; 4096];
    let mut seen_biomes: Vec<(*const str, u16)> = Vec::new();
    for index in (0..count).rev() {
        let y0 = min_y + (index * VANILLA_SECTION) as i32;
        if src == IngestSource::Distant
            && cull_distant_underground
            && y0 + VANILLA_SECTION as i32 <= DISTANT_SOLID_FLOOR
        {
            continue;
        }
        let pos = OctreeSectionPos::new(0, sx, y0.div_euclid(edge), sz);
        let off_y = y0.rem_euclid(edge) as usize;
        // Replacing a whole slab preserves the existing proof for the other seven slabs.
        let preserve_complete = store.complete_sections.get(&pos) == Some(&CompleteKind::Direct);
        let newly_complete = if preserve_complete {
            false
        } else {
            let bit = 1u8 << child_index(off_x >> 4, off_y >> 4, off_z >> 4);
            let outside = store.out_of_build_height_subchunk_mask(pos);
            let covered = store.covered_subchunks.entry(pos).or_default();
            *covered |= bit;
            (*covered | outside) == u8::MAX
        };

        let open_in = if reuse.is_some() {
            open_bits(&open)
        } else {
            [0; 4]
        };
        let skip_to = prior.as_ref().and_then(|(changed, memo_open)| {
            let (memo_in, memo_out) = memo_open[index];
            (!changed[index] && memo_in == open_in && store.sections.contains_key(&pos))
                .then_some(memo_out)
        });
        if let Some(open_out) = skip_to {
            // Same voxels as last time: only the write's proof bookkeeping is left.
            if !preserve_complete && store.take_proof(pos).is_some() {
                store.dirty.insert(pos);
            }
            open = open_from_bits(open_out);
            counts.skipped += 1;
        } else {
            counts.written += 1;
            write_vanilla_section(
                store,
                snap,
                index,
                pos,
                [off_x, off_y, off_z],
                y0,
                preserve_complete,
                &mut open,
                &mut seen_biomes,
                &mut bulk_ids,
                &mut bulk_light,
                block_id,
                biome_id,
            );
        }
        if reuse.is_some() {
            open_record[index] = (open_in, open_bits(&open));
        }
        if newly_complete {
            store.covered_subchunks.remove(&pos);
            store.complete_sections.write(pos).insert(pos, CompleteKind::Direct);
            store.dirty.insert(pos);
        } else if !preserve_complete && store.take_proof(pos).is_some() {
            // Sampled air may take the no-write path but still replaces part of the proof.
            store.dirty.insert(pos);
        }
    }
    if let Some(reuse) = reuse {
        store.loaded_memos.insert(
            chunk,
            LoadedMemo {
                seq: reuse.seq,
                open: open_record,
            },
        );
    }
    // Every column of the chunk is now known, so a stack that mixes chunk-ingested and sampled
    // columns can complete (`ingest_column_grid` marks the sampled ones). After the writes, which
    // strip proofs; skipped for a stack that is already complete (a live chunk re-ingest).
    if store.partial_column_stacks.contains_key(&(0, sx, sz)) || !store.d0_stack_complete(sx, sz) {
        for lz in 0..VANILLA_SECTION {
            for lx in 0..VANILLA_SECTION {
                store.mark_column_known(0, sx, sz, off_x + lx, off_z + lz);
            }
        }
    }
    Some(counts)
}

/// Writes vanilla section `index` of `snap` into the 16³ slab at `off` of octree section `pos`,
/// top-down, updating the open-sky columns `open`.
#[allow(clippy::too_many_arguments)]
fn write_vanilla_section<S: ChunkVoxelSource>(
    store: &mut OctreeIngestStore,
    snap: &S,
    index: usize,
    pos: OctreeSectionPos,
    [off_x, off_y, off_z]: [usize; 3],
    y0: i32,
    preserve_complete: bool,
    open: &mut [bool; VANILLA_SECTION * VANILLA_SECTION],
    seen_biomes: &mut Vec<(*const str, u16)>,
    bulk_ids: &mut [u16; 4096],
    bulk_light: &mut [u8; 4096],
    block_id: &mut dyn FnMut(S::Block) -> u32,
    biome_id: &mut dyn FnMut(&str) -> u16,
) {
    {
        let uniform = snap.section_uniform_block(index);
        let uniform_id = uniform.map(&mut *block_id);
        if uniform_id == Some(0) {
            // Uniform air: nothing to write; clear only where earlier data exists.
            let sky_open = open.iter().all(|&o| o);
            if sky_open || store.sections.contains_key(&pos) {
                let air = if sky_open {
                    Voxel::air_with_light(15, 0)
                } else {
                    Voxel::AIR
                };
                store.write(pos, preserve_complete, |s| {
                    let mut last = (air, u16::MAX);
                    for ly in 0..VANILLA_SECTION {
                        for lz in 0..VANILLA_SECTION {
                            for lx in 0..VANILLA_SECTION {
                                s.set_cached(off_x + lx, off_y + ly, off_z + lz, air, &mut last);
                            }
                        }
                    }
                });
            }
        } else {
            let mut biomes = [0u16; QUART * QUART * QUART];
            for qy in 0..QUART {
                for qz in 0..QUART {
                    for qx in 0..QUART {
                        biomes[(qy * QUART + qz) * QUART + qx] = snap
                            .biome(qx * 4, y0 + (qy * 4) as i32, qz * 4)
                            .map_or(0, |name| {
                                // Names are the snapshot's registry strings: match by address
                                // before hashing (a chunk has a handful of biomes).
                                match seen_biomes.iter().find(|(p, _)| std::ptr::eq(*p, name)) {
                                    Some(&(_, id)) => id,
                                    None => {
                                        let id = biome_id(name);
                                        seen_biomes.push((name as *const str, id));
                                        id
                                    }
                                }
                            });
                    }
                }
            }

            // Bulk form when the source has one: the palette is mapped to octree ids once, and
            // the loop below reads plain arrays instead of two lookups per voxel.
            let bulk = snap
                .section_bulk(index, bulk_ids, bulk_light)
                .map(|palette| {
                    palette
                        .into_iter()
                        .map(|b| b.map_or(0, &mut *block_id))
                        .collect::<Vec<u32>>()
                });
            store.write(pos, preserve_complete, |s| {
                let mut last = (Voxel::AIR, u16::MAX);
                for ly in (0..VANILLA_SECTION).rev() {
                    let y = y0 + ly as i32;
                    for lz in 0..VANILLA_SECTION {
                        for lx in 0..VANILLA_SECTION {
                            let i = (ly << 8) | (lz << 4) | lx;
                            let (id, (mut sky, blk)) = match &bulk {
                                Some(ids) => (
                                    uniform_id.unwrap_or(ids[bulk_ids[i] as usize]),
                                    (bulk_light[i] >> 4, bulk_light[i] & 15),
                                ),
                                None => (
                                    match uniform_id {
                                        Some(id) => id,
                                        None => snap.block(lx, y, lz).map_or(0, &mut *block_id),
                                    },
                                    snap.light(lx, y, lz),
                                ),
                            };
                            let column_open = &mut open[lz * VANILLA_SECTION + lx];
                            if id == 0 {
                                if *column_open {
                                    sky = 15;
                                }
                            } else {
                                *column_open = false;
                            }
                            let voxel = if id == 0 {
                                Voxel::air_with_light(sky, blk)
                            } else {
                                let biome =
                                    biomes[(((ly >> 2) * QUART) + (lz >> 2)) * QUART + (lx >> 2)];
                                Voxel::new(id, biome, sky, blk)
                            };
                            s.set_cached(off_x + lx, off_y + ly, off_z + lz, voxel, &mut last);
                        }
                    }
                }
            });
        }
    }
}

/// G1: ingest a loaded chunk's `ChunkSnapshot`.
pub fn ingest_chunk_snapshot<S: ChunkVoxelSource>(
    store: &mut OctreeIngestStore,
    chunk: [i32; 2],
    snap: &S,
    block_id: &mut dyn FnMut(S::Block) -> u32,
    biome_id: &mut dyn FnMut(&str) -> u16,
) -> bool {
    ingest_chunk(store, chunk, snap, IngestSource::Loaded, block_id, biome_id)
}

/// G3: ingest a saved Anvil chunk read through `SavedChunkReader` (also a `ChunkSnapshot`).
pub fn ingest_saved_chunk<S: ChunkVoxelSource>(
    store: &mut OctreeIngestStore,
    chunk: [i32; 2],
    snap: &S,
    block_id: &mut dyn FnMut(S::Block) -> u32,
    biome_id: &mut dyn FnMut(&str) -> u16,
) -> bool {
    ingest_chunk(store, chunk, snap, IngestSource::Saved, block_id, biome_id)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_patched_coverage_snapshot_matches_a_full_copy() {
        use super::*;
        let mut seed = 0x0dd5_eed5_u64;
        let mut next = move |n: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        let mut store = OctreeIngestStore::default();
        store.set_y_bounds((-64, 320));
        let mut held = Vec::new();
        for round in 0..40 {
            let writes = if round == 20 { COVERAGE_LOG_CAP + 10 } else { next(300) as usize };
            for _ in 0..writes {
                let (x, z) = (next(20) as i32, next(20) as i32);
                let d = next(3) as u8;
                match next(6) {
                    0 | 1 => {
                        let k = OctreeSectionPos::new(d, x, next(4) as i32, z);
                        store.complete_sections.write(k).insert(k, CompleteKind::Direct);
                    }
                    2 => {
                        let k = OctreeSectionPos::new(d, x, next(4) as i32, z);
                        store.complete_sections.write(k).remove(&k);
                    }
                    3 => {
                        let k = (d, x, z);
                        store.partial_column_stacks.write(k).entry(k).or_default()[next(16) as usize] |=
                            1 << next(64);
                    }
                    4 => {
                        let k = (d, x, z);
                        store.partial_column_stacks.write(k).remove(&k);
                    }
                    _ => {
                        let k = SectionPos::new(d, x, z);
                        if next(2) == 0 {
                            store.terminal_coarse_targets.write(k).insert(k);
                        } else {
                            store.terminal_coarse_targets.write(k).remove(&k);
                        }
                    }
                }
            }
            let snap = store.coverage_snapshot();
            assert_eq!(*snap, store.full_coverage_snapshot(), "round {round}");
            // A reader still holding a snapshot forces the copy path for the round after next.
            if round % 7 == 3 {
                held.push(snap);
            }
        }
        // With no reader holding it, the snapshot before last is patched in place, not copied.
        let a = Arc::as_ptr(&store.coverage_snapshot());
        let _ = store.coverage_snapshot();
        let k = SectionPos::new(0, 99, 99);
        store.terminal_coarse_targets.write(k).insert(k);
        let c = store.coverage_snapshot();
        assert_eq!(Arc::as_ptr(&c), a);
        assert!(c.terminal_coarse_targets.contains(&k));
        drop(held);
    }

    use super::*;
    use std::cell::Cell;

    /// BlueMap fills only empty positions, refreshes its own, and any real write, saved record or
    /// synced section takes the position over, starting from nothing.
    #[test]
    fn bluemap_sections_fill_gaps_and_give_way_to_real_data() {
        let bluemap = |pos: OctreeSectionPos, id: u32| {
            let mut s = OctreeSection::new(pos);
            s.set(1, 1, 1, Voxel::new(id, 0, 15, 0));
            s.set(2, 2, 2, Voxel::new(id, 0, 15, 0));
            s
        };
        let mut store = OctreeIngestStore::default();
        let a = OctreeSectionPos::new(2, 0, 0, 0);
        assert!(store.put_bluemap_section(bluemap(a, 7)));
        assert!(store.is_bluemap(a));
        assert!(
            store.put_bluemap_section(bluemap(a, 8)),
            "a newer tile refreshes its own"
        );
        assert_eq!(store.section(a).unwrap().get(1, 1, 1).block_id(), 8);
        // Real voxels arrive: BlueMap's are gone, and it can't come back.
        store.write(a, false, |s| {
            s.set(1, 1, 1, Voxel::new(3, 0, 15, 0));
        });
        assert!(!store.is_bluemap(a));
        assert_eq!(store.section(a).unwrap().get(1, 1, 1).block_id(), 3);
        assert!(store.section(a).unwrap().get(2, 2, 2).is_air());
        assert!(!store.put_bluemap_section(bluemap(a, 9)));
        assert_eq!(store.section(a).unwrap().get(1, 1, 1).block_id(), 3);
        // A saved record and a synced section win too.
        let b = OctreeSectionPos::new(3, 1, 0, 0);
        assert!(store.put_bluemap_section(bluemap(b, 7)));
        assert!(store.adopt_section(OctreeSection::new(b), false));
        assert!(!store.is_bluemap(b) && !store.put_bluemap_section(bluemap(b, 7)));
        let c = OctreeSectionPos::new(3, 2, 0, 0);
        assert!(store.put_bluemap_section(bluemap(c, 7)));
        store.replace_section(OctreeSection::new(c));
        assert!(!store.put_bluemap_section(bluemap(c, 7)));
        // BlueMap sections are never marked dirty, so never saved.
        let mut fresh = OctreeIngestStore::default();
        assert!(fresh.put_bluemap_section(bluemap(a, 7)));
        assert!(fresh.dirty.is_empty());
    }

    #[test]
    fn parallel_map_keeps_order() {
        for n in [0usize, 1, 15, 16, 33, 100, 1000] {
            let items: Vec<usize> = (0..n).collect();
            assert_eq!(
                parallel_map(&items, |x| x * 3),
                items.iter().map(|x| x * 3).collect::<Vec<_>>()
            );
        }
    }

    const STONE: u32 = 1;
    const LOG: u32 = 2;
    const LEAVES: u32 = 3;
    const WATER: u32 = 4;
    const DIRT: u32 = 5;

    /// A chunk backed by a sparse map (defaults to y 0..64).
    struct MockChunk {
        min_y: i32,
        section_count: usize,
        blocks: HashMap<(usize, i32, usize), u32>,
        block_calls: Cell<usize>,
    }

    impl MockChunk {
        fn new() -> Self {
            Self {
                min_y: 0,
                section_count: 4,
                blocks: HashMap::new(),
                block_calls: Cell::new(0),
            }
        }
        fn put(&mut self, x: usize, y: i32, z: usize, b: u32) {
            self.blocks.insert((x, y, z), b);
        }
    }

    impl ChunkVoxelSource for MockChunk {
        type Block = u32;
        fn min_y(&self) -> i32 {
            self.min_y
        }
        fn section_count(&self) -> usize {
            self.section_count
        }
        fn section_uniform_block(&self, index: usize) -> Option<u32> {
            let lo = self.min_y + index as i32 * 16;
            let hi = lo + 16;
            let any = self.blocks.keys().any(|&(_, y, _)| y >= lo && y < hi);
            if any { None } else { Some(0) }
        }
        fn block(&self, lx: usize, y: i32, lz: usize) -> Option<u32> {
            self.block_calls.set(self.block_calls.get() + 1);
            self.blocks.get(&(lx, y, lz)).copied()
        }
        fn biome(&self, _: usize, _: i32, _: usize) -> Option<&str> {
            Some("minecraft:plains")
        }
        fn light(&self, _: usize, _: i32, _: usize) -> (u8, u8) {
            (15, 0)
        }
    }

    fn ingest(
        store: &mut OctreeIngestStore,
        chunk: [i32; 2],
        c: &MockChunk,
        src: IngestSource,
    ) -> bool {
        ingest_chunk(store, chunk, c, src, &mut |b| b, &mut |_| 7)
    }

    /// A [`MockChunk`] with position-dependent light that also answers the bulk path, from the
    /// same data. `bulk: false` leaves the bulk path out, as test doubles do.
    struct LitChunk {
        inner: MockChunk,
        bulk: bool,
    }

    impl LitChunk {
        fn lit(lx: usize, y: i32, lz: usize) -> (u8, u8) {
            (
                ((lx + lz) % 16) as u8,
                (y.rem_euclid(16) as u8) ^ (lx as u8 & 7),
            )
        }
    }

    impl ChunkVoxelSource for LitChunk {
        type Block = u32;
        fn min_y(&self) -> i32 {
            self.inner.min_y()
        }
        fn section_count(&self) -> usize {
            self.inner.section_count()
        }
        fn section_uniform_block(&self, index: usize) -> Option<u32> {
            self.inner.section_uniform_block(index)
        }
        fn block(&self, lx: usize, y: i32, lz: usize) -> Option<u32> {
            self.inner.block(lx, y, lz)
        }
        fn biome(&self, lx: usize, y: i32, lz: usize) -> Option<&str> {
            self.inner.biome(lx, y, lz)
        }
        fn light(&self, lx: usize, y: i32, lz: usize) -> (u8, u8) {
            Self::lit(lx, y, lz)
        }
        fn section_bulk(
            &self,
            index: usize,
            ids: &mut [u16; 4096],
            light: &mut [u8; 4096],
        ) -> Option<Vec<Option<u32>>> {
            if !self.bulk {
                return None;
            }
            let y0 = self.inner.min_y + index as i32 * 16;
            let mut palette = Vec::new();
            for i in 0..4096usize {
                let (lx, ly, lz) = (i & 15, (i >> 8) as i32, (i >> 4) & 15);
                let b = self.inner.blocks.get(&(lx, y0 + ly, lz)).copied();
                let at = palette.iter().position(|p| *p == b).unwrap_or_else(|| {
                    palette.push(b);
                    palette.len() - 1
                });
                ids[i] = at as u16;
                let (sky, blk) = Self::lit(lx, y0 + ly, lz);
                light[i] = (sky << 4) | blk;
            }
            Some(palette)
        }
    }

    /// A [`MockChunk`] whose sections carry storage ids and whose light is 0 (so open-sky
    /// columns, which read 15, are visible in the output).
    struct IdChunk {
        inner: MockChunk,
        ids: Vec<usize>,
    }

    impl ChunkVoxelSource for IdChunk {
        type Block = u32;
        fn min_y(&self) -> i32 {
            self.inner.min_y()
        }
        fn section_count(&self) -> usize {
            self.inner.section_count()
        }
        fn section_uniform_block(&self, index: usize) -> Option<u32> {
            self.inner.section_uniform_block(index)
        }
        fn block(&self, lx: usize, y: i32, lz: usize) -> Option<u32> {
            self.inner.block(lx, y, lz)
        }
        fn biome(&self, lx: usize, y: i32, lz: usize) -> Option<&str> {
            self.inner.biome(lx, y, lz)
        }
        fn light(&self, _: usize, _: i32, _: usize) -> (u8, u8) {
            (0, 0)
        }
        fn section_storage_id(&self, index: usize) -> Option<usize> {
            self.ids.get(index).copied()
        }
    }

    fn terrain_chunk() -> IdChunk {
        let mut c = MockChunk::new();
        for x in 0..16 {
            for z in 0..16 {
                for y in 0..20 {
                    c.put(x, y, z, if y == 19 { DIRT } else { STONE });
                }
            }
        }
        // A leaf roof in the top section covers part of the columns.
        for x in 0..8 {
            for z in 0..16 {
                c.put(x, 50, z, LEAVES);
            }
        }
        IdChunk {
            inner: c,
            ids: vec![10, 11, 12, 13],
        }
    }

    fn reuse_ingest(
        store: &mut OctreeIngestStore,
        c: &IdChunk,
        seq: u64,
        base: Option<(u64, &[bool])>,
    ) -> IngestCounts {
        ingest_loaded_chunk_reusing(
            store,
            [0, 0],
            c,
            LoadedReuse { seq, base },
            &mut |b| b,
            &mut |_| 7,
        )
        .expect("accepted")
    }

    fn same_voxels(a: &OctreeIngestStore, b: &OctreeIngestStore) {
        for x in 0..16 {
            for y in 0..64 {
                for z in 0..16 {
                    assert_eq!(a.voxel_at(x, y, z), b.voxel_at(x, y, z), "{x} {y} {z}");
                }
            }
        }
    }

    #[test]
    fn reingest_skips_unchanged_sections_and_matches_a_full_ingest() {
        let first = terrain_chunk();
        let mut reused = OctreeIngestStore::new();
        let c = reuse_ingest(&mut reused, &first, 1, None);
        assert_eq!((c.written, c.skipped), (4, 0));

        // Same storage everywhere: nothing is rewritten.
        let changed = changed_sections(&first, &first).unwrap();
        assert_eq!(changed, vec![false; 4]);
        let c = reuse_ingest(&mut reused, &first, 2, Some((1, &changed)));
        assert_eq!((c.written, c.skipped), (0, 4));

        // Edit one block in section 1 (the column was already closed by terrain below): only it rewrites.
        let mut next = terrain_chunk();
        next.inner.put(12, 25, 3, STONE);
        next.ids[1] = 99;
        let changed = changed_sections(&first, &next).unwrap();
        assert_eq!(changed, vec![false, true, false, false]);
        let c = reuse_ingest(&mut reused, &next, 3, Some((2, &changed)));
        assert_eq!((c.written, c.skipped), (1, 3), "only the edited section");
        let mut scratch = OctreeIngestStore::new();
        reuse_ingest(&mut scratch, &next, 1, None);
        same_voxels(&reused, &scratch);
    }

    #[test]
    fn reingest_rewrites_sections_whose_open_sky_changed() {
        let first = terrain_chunk();
        let mut reused = OctreeIngestStore::new();
        reuse_ingest(&mut reused, &first, 1, None);
        // The roof goes: only the top section's storage changes, but every section below sees
        // different open sky above its columns and must not be skipped as stale.
        let mut next = terrain_chunk();
        for x in 0..8 {
            for z in 0..16 {
                next.inner.blocks.remove(&(x, 50, z));
            }
        }
        next.ids[3] = 77;
        let changed = changed_sections(&first, &next).unwrap();
        assert_eq!(changed, vec![false, false, false, true]);
        let c = reuse_ingest(&mut reused, &next, 2, Some((1, &changed)));
        assert!(c.written >= 3, "{c:?}");
        let mut scratch = OctreeIngestStore::new();
        reuse_ingest(&mut scratch, &next, 1, None);
        same_voxels(&reused, &scratch);
    }

    #[test]
    fn reingest_without_a_matching_base_or_after_another_writer_rewrites_everything() {
        let c0 = terrain_chunk();
        let none = vec![false; 4];
        let mut store = OctreeIngestStore::new();
        reuse_ingest(&mut store, &c0, 1, None);
        // The base names a snapshot the store never ingested.
        let c = reuse_ingest(&mut store, &c0, 5, Some((4, &none)));
        assert_eq!(c.skipped, 0);
        // A changed shape or light flag gives no change list at all.
        let mut tall = terrain_chunk();
        tall.inner.section_count = 3;
        assert!(changed_sections(&c0, &tall).is_none());
        // A section with no storage id counts as changed.
        let mut no_ids = terrain_chunk();
        no_ids.ids.clear();
        assert_eq!(changed_sections(&c0, &no_ids).unwrap(), vec![true; 4]);
        // A loaded ingest without reuse info leaves no memo for the next one to trust.
        reuse_ingest(&mut store, &c0, 6, None);
        let c = reuse_ingest(&mut store, &c0, 7, Some((5, &none)));
        assert_eq!(c.skipped, 0);
    }

    #[test]
    fn bulk_section_reads_ingest_the_same_voxels() {
        let mut c = MockChunk::new();
        for x in 0..16 {
            for z in 0..16 {
                let top = 20 + ((x * 3 + z * 5) % 23) as i32;
                for y in 0..top {
                    c.put(x, y, z, if y + 1 == top { DIRT } else { STONE });
                }
                if (x + z) % 7 == 0 {
                    c.put(x, top + 2, z, LEAVES);
                }
            }
        }
        let mut a = OctreeIngestStore::new();
        let mut b = OctreeIngestStore::new();
        let per_voxel = LitChunk {
            inner: c,
            bulk: false,
        };
        assert!(ingest_chunk(
            &mut a,
            [1, 2],
            &per_voxel,
            IngestSource::Loaded,
            &mut |b| b,
            &mut |_| 7
        ));
        let bulk = LitChunk {
            inner: per_voxel.inner,
            bulk: true,
        };
        assert!(ingest_chunk(
            &mut b,
            [1, 2],
            &bulk,
            IngestSource::Loaded,
            &mut |b| b,
            &mut |_| 7
        ));
        let keys: Vec<_> = a.sections.keys().copied().collect();
        assert!(!keys.is_empty());
        assert_eq!(keys.len(), b.sections.len());
        for pos in keys {
            assert!(
                a.section(pos).unwrap().same_voxels(b.section(pos).unwrap()),
                "{pos:?}"
            );
        }
    }

    /// Build a `side = 1` [`mod_api::ColumnGrid`] for a single column with solid rock `[0, height)`,
    /// surface `block` at `[height, height + 1)`, and optional water `[height + 1, water + 1)`.
    /// Palette indices mirror the block IDs directly so `block_ids = [0, 1, 2, 3, 4, 5]` maps 1:1.
    fn single_col_grid(
        x: i32,
        z: i32,
        step: i32,
        height: i32,
        water: Option<i32>,
        block: u32,
    ) -> mod_api::ColumnGrid {
        let mut spans = Vec::new();
        let bottom = height.min(DISTANT_SOLID_FLOOR);
        if bottom < height {
            spans.push(mod_api::ColumnSpan {
                y0: bottom,
                y1: height,
                block: STONE,
            });
        }
        spans.push(mod_api::ColumnSpan {
            y0: height,
            y1: height + 1,
            block,
        });
        if let Some(w) = water.filter(|&w| w > height) {
            spans.push(mod_api::ColumnSpan {
                y0: height + 1,
                y1: w + 1,
                block: WATER,
            });
        }
        let span_len = spans.len() as u32;
        mod_api::__private::build_column_grid(mod_api::__private::ColumnGridParts {
            origin: [x, z],
            step,
            side: 1,
            blocks: vec![
                mod_api::testing::FakeHost::new()
                    .registries
                    .block_state("minecraft:air");
                8
            ],
            biomes: vec![mod_api::BiomeKey::parse("minecraft:plains").unwrap()],
            column_biomes: vec![Some(0)],
            column_surface_y: vec![Some(height + 1)],
            column_water_y: vec![water.filter(|&w| w > height).map(|w| w + 1)],
            span_offsets: vec![0, span_len],
            spans,
        })
        .unwrap()
    }

    const TEST_BLOCKS: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

    fn ingest_single_col(
        store: &mut OctreeIngestStore,
        detail: u8,
        x: i32,
        z: i32,
        height: i32,
        water: Option<i32>,
        block: u32,
        biome: u16,
    ) -> usize {
        let pos = SectionPos::from_block(detail, x, z);
        let cell = pos.local_cell(x, z);
        let grid = single_col_grid(x, z, pos.cell_size(), height, water, block);
        store.ingest_column_grid(
            pos,
            &[cell],
            &grid,
            cell,
            &TEST_BLOCKS,
            &[biome],
            &[],
            WATER,
            &|_| 15,
        )
    }

    #[test]
    fn canopy_air_gap_and_ground_survive() {
        let mut c = MockChunk::new();
        for y in 0..40 {
            for x in 0..16 {
                for z in 0..16 {
                    c.put(x, y, z, STONE);
                }
            }
        }
        for y in 40..44 {
            c.put(8, y, 8, LOG);
        }
        for y in 46..49 {
            for x in 6..=10 {
                for z in 6..=10 {
                    c.put(x, y, z, LEAVES);
                }
            }
        }
        let mut store = OctreeIngestStore::new();
        assert!(ingest(&mut store, [0, 0], &c, IngestSource::Loaded));

        assert_eq!(store.voxel_at(8, 10, 8).block_id(), STONE);
        assert_eq!(store.voxel_at(8, 41, 8).block_id(), LOG);
        // Air gap between trunk top and canopy, away from the trunk column.
        assert!(store.voxel_at(6, 44, 8).is_air());
        assert!(store.voxel_at(6, 45, 8).is_air());
        assert_eq!(store.voxel_at(6, 47, 8).block_id(), LEAVES);
        // Air above the canopy carries sky light.
        assert_eq!(store.voxel_at(8, 55, 8).sky_light(), 15);
        // Biome comes from the quart grid.
        assert_eq!(store.voxel_at(8, 10, 8).biome_id(), 7);
        // Chunk (0,0) occupies the +x/+z corner half of octree section (0, y, 0).
        assert!(store.section(OctreeSectionPos::new(0, 0, 0, 0)).is_some());
        assert!(store.section(OctreeSectionPos::new(0, 0, 1, 0)).is_some());
    }

    #[test]
    fn negative_chunk_maps_to_floor_section() {
        let mut c = MockChunk::new();
        c.put(3, 5, 4, STONE);
        let mut store = OctreeIngestStore::new();
        assert!(ingest(&mut store, [-1, -1], &c, IngestSource::Loaded));
        assert_eq!(store.voxel_at(-16 + 3, 5, -16 + 4).block_id(), STONE);
        assert!(store.section(OctreeSectionPos::new(0, -1, 0, -1)).is_some());
    }

    #[test]
    fn uniform_air_sections_are_skipped_in_o1() {
        let mut c = MockChunk::new();
        c.put(1, 50, 1, STONE); // only section 3 has data
        let mut store = OctreeIngestStore::new();
        ingest(&mut store, [0, 0], &c, IngestSource::Loaded);
        // One non-empty section scanned; the three air sections cost no per-voxel calls.
        assert_eq!(c.block_calls.get(), VANILLA_SECTION.pow(3));
        assert!(store.section(OctreeSectionPos::new(0, 0, 0, 0)).is_none());
        assert!(store.section(OctreeSectionPos::new(0, 0, 1, 0)).is_some());

        // A later all-air snapshot clears the stale voxel.
        let empty = MockChunk::new();
        ingest(&mut store, [0, 0], &empty, IngestSource::Loaded);
        assert!(store.voxel_at(1, 50, 1).is_air());
        assert_eq!(empty.block_calls.get(), 0);
    }

    #[test]
    fn eviction_hands_out_one_scan_farthest_first_and_rescans_when_it_can_differ() {
        let mut store = OctreeIngestStore::new();
        let put = |store: &mut OctreeIngestStore, x: i32| {
            let pos = OctreeSectionPos::new(0, x, 0, 0);
            store
                .sections_mut_for_test()
                .insert(pos, OctreeSection::new(pos));
        };
        for x in 0..10 {
            put(&mut store, x);
        }
        let take = |store: &mut OctreeIngestStore, cam: f64, limit| -> Vec<i32> {
            store
                .take_evictable_out_of_range(cam, 0.0, [100.0; 5], limit, |_| false)
                .into_iter()
                .map(|(s, _)| s.pos.x)
                .collect()
        };
        // Sections 4..10 lie beyond 100 blocks of x = 0: farthest first, over several requests.
        assert_eq!(take(&mut store, 0.0, 2), vec![9, 8]);
        assert_eq!(take(&mut store, 0.0, 2), vec![7, 6]);
        // A section that arrives is found once the scan's own candidates are handed out.
        put(&mut store, 20);
        assert_eq!(take(&mut store, 0.0, 2), vec![5, 4]);
        assert_eq!(take(&mut store, 0.0, 2), vec![20]);
        assert!(take(&mut store, 0.0, 2).is_empty());
        // A small move can't put section 3 (96..128, 96 blocks away) past its radius...
        assert!(take(&mut store, -3.0, 2).is_empty());
        // ...a larger one does.
        assert_eq!(take(&mut store, -40.0, 8), vec![3, 2]);
        // A candidate that came back in range is not evicted.
        for x in 10..12 {
            put(&mut store, x);
        }
        store.evict_scan.queue.clear();
        store.evict_scan.at = None;
        assert_eq!(take(&mut store, -40.0, 1), vec![11]);
        assert!(take(&mut store, 300.0, 8).is_empty());
        // The next request scans from the new camera.
        assert_eq!(take(&mut store, 300.0, 8), vec![0, 1]);
    }

    #[test]
    fn a_chunk_ingest_logs_only_the_coverage_it_changes() {
        let mut store = OctreeIngestStore::new();
        let mut c = MockChunk::new();
        c.put(3, 5, 4, STONE);
        assert!(ingest(&mut store, [0, 0], &c, IngestSource::Loaded));
        // No section had a proof to lose, and the chunk's 256 columns mark one stack.
        assert!(store.complete_sections.log.is_empty());
        assert_eq!(store.partial_column_stacks.log, vec![(0, 0, 0)]);
        store.coverage_snapshot();
        // Its columns are known already: a re-ingest changes no coverage and logs nothing.
        assert!(ingest(&mut store, [0, 0], &c, IngestSource::Loaded));
        assert!(store.complete_sections.log.is_empty());
        assert!(store.partial_column_stacks.log.is_empty());
    }

    #[test]
    fn section_coverage_requires_all_four_chunks_or_adoption() {
        let mut store = OctreeIngestStore::new();
        let pos = OctreeSectionPos::new(0, -1, 0, -1);
        let air = MockChunk::new();
        assert!(ingest(&mut store, [-2, -2], &air, IngestSource::Loaded));
        assert!(store.section(pos).unwrap().is_empty());
        assert!(!store.is_section_complete(pos));

        // One distant column cannot vouch for the rest of its chunk.
        ingest_single_col(&mut store, 0, -1, -1, 0, None, STONE, 0);
        for chunk in [[-2, -1], [-1, -2]] {
            assert!(ingest(&mut store, chunk, &air, IngestSource::Loaded));
            assert!(!store.is_section_complete(pos));
        }
        assert!(ingest(&mut store, [-1, -1], &air, IngestSource::Loaded));
        assert!(store.is_section_complete(pos));
        assert!(!store.covered_subchunks.contains_key(&pos));
        assert!(!store.is_section_complete(pos.parent().unwrap()));

        let parent = pos.parent().unwrap();
        for child in parent.children().unwrap() {
            if !store.is_section_complete(child) {
                assert!(store.adopt_section(OctreeSection::new(child), true));
            }
        }
        assert!(!store.is_section_complete(parent));
        assert!(store.propagate_dirty(&|_| 15).contains(&parent));
        assert!(store.is_section_complete(parent));
        store.replace_section(OctreeSection::new(parent));
        assert!(!store.is_section_complete(parent));
    }

    #[test]
    fn persisted_coverage_survives_decode_and_adoption() {
        use crate::storage::{
            DEFAULT_OCTREE_COMPRESSION, OctreeMapping, decode_octree_section, encode_octree_section,
        };

        let pos = OctreeSectionPos::new(0, 0, 0, 0);
        let mut snap = MockChunk::new();
        snap.put(0, 0, 0, STONE);
        let mut source = OctreeIngestStore::new();
        for (chunks, expected_complete) in [
            (&[[0, 0]][..], false),
            (&[[1, 0], [0, 1], [1, 1]][..], true),
        ] {
            for &chunk in chunks {
                assert!(ingest(&mut source, chunk, &snap, IngestSource::Loaded));
            }
            let section = source.section(pos).unwrap();
            assert!(!section.is_empty());
            assert_eq!(source.is_section_complete(pos), expected_complete);
            let record = encode_octree_section(
                section,
                &OctreeMapping::default(),
                source.is_section_complete(pos),
                DEFAULT_OCTREE_COMPRESSION,
            )
            .unwrap();
            let (decoded, _, complete) = decode_octree_section(&record).unwrap();
            assert_eq!(decoded.to_dense(), section.to_dense());
            let mut reopened = OctreeIngestStore::new();
            assert!(reopened.adopt_section(decoded, complete));
            assert_eq!(reopened.is_section_complete(pos), expected_complete);
        }
    }

    #[test]
    fn adopted_parent_keeps_cached_octant_until_its_child_is_complete() {
        use crate::storage::{
            DEFAULT_OCTREE_COMPRESSION, OctreeMapping, decode_octree_section, encode_octree_section,
        };

        let parent = OctreeSectionPos::new(1, 0, 0, 0);
        let child = parent.children().unwrap()[0];
        let cached = OctreeSection::filled(parent, Voxel::new(STONE, 7, 15, 0));
        let mapping = OctreeMapping::default();
        let record =
            encode_octree_section(&cached, &mapping, true, DEFAULT_OCTREE_COMPRESSION).unwrap();
        let (section, _, complete) = decode_octree_section(&record).unwrap();
        let mut store = OctreeIngestStore::new();
        assert!(store.adopt_section(section, complete));
        assert_eq!(
            store.complete_sections.get(&parent),
            Some(&CompleteKind::Direct)
        );

        let air = MockChunk::new();
        assert!(ingest(&mut store, [0, 0], &air, IngestSource::Loaded));
        assert!(!store.is_section_complete(child));
        assert!(!store.propagate_dirty(&|_| 15).contains(&parent));
        let kept = store.section(parent).unwrap();
        assert_eq!(kept.revision, cached.revision);
        assert_eq!(kept.to_dense(), cached.to_dense());
        assert!(store.is_section_complete(parent));

        for chunk in [[1, 0], [0, 1]] {
            assert!(ingest(&mut store, chunk, &air, IngestSource::Loaded));
        }
        let mut terrain = MockChunk::new();
        terrain.put(0, 0, 0, DIRT);
        assert!(ingest(&mut store, [1, 1], &terrain, IngestSource::Loaded));
        assert!(store.is_section_complete(child));
        assert!(store.propagate_dirty(&|_| 15).contains(&parent));
        let merged = store.section(parent).unwrap();
        assert!(merged.get(0, 0, 0).is_air());
        assert_eq!(merged.get(8, 0, 8).block_id(), DIRT);
        for (x, z) in [(16, 0), (0, 16), (16, 16)] {
            assert_eq!(merged.get(x, 0, z), cached.get(x, 0, z));
        }
        let record = encode_octree_section(
            merged,
            &mapping,
            store.is_section_complete(parent),
            DEFAULT_OCTREE_COMPRESSION,
        )
        .unwrap();
        let (saved, _, complete) = decode_octree_section(&record).unwrap();
        assert!(complete);
        assert_eq!(saved.to_dense(), merged.to_dense());
    }

    #[test]
    fn all_children_outside_build_height_do_not_complete_mip() {
        let parent = OctreeSectionPos::new(1, 0, 1, 0);
        let children = parent.children().unwrap();
        let bounds = (0, 64);
        let mut store = OctreeIngestStore::new();
        store.set_y_bounds(bounds);
        assert!(
            children
                .iter()
                .all(|&child| is_out_of_build_height(child, bounds))
        );
        store.dirty.extend(children);
        assert!(store.propagate_dirty(&|_| 15).contains(&parent));
        assert_eq!(store.complete_sections.get(&parent), None);
    }

    #[test]
    fn mip_parent_rebuilds_as_soon_as_a_child_becomes_incomplete() {
        let parent = OctreeSectionPos::new(1, 0, 0, 0);
        let kids = parent.children().unwrap();
        let rock = Voxel::new(STONE, 7, 15, 0);
        let mut store = OctreeIngestStore::new();
        for pos in kids {
            assert!(store.adopt_section(OctreeSection::filled(pos, rock), true));
        }
        store.dirty.insert(kids[0]);
        assert!(store.propagate_dirty(&|_| 15).contains(&parent));
        assert_eq!(
            store.complete_sections.get(&parent),
            Some(&CompleteKind::Mip)
        );
        assert_eq!(store.section(parent).unwrap().get(0, 0, 0), rock);

        store.replace_section(OctreeSection::new(kids[0]));
        // Network replacement does not queue mip propagation itself.
        store.dirty.insert(kids[0]);
        assert!(!store.is_section_complete(kids[0]));
        assert!(store.propagate_dirty(&|_| 15).contains(&parent));
        assert!(!store.is_section_complete(parent));
        assert!(store.section(parent).unwrap().get(0, 0, 0).is_air());
        assert_eq!(store.section(parent).unwrap().get(16, 0, 0), rock);
    }

    #[test]
    fn partial_direct_writes_invalidate_the_cached_proof() {
        let pos = OctreeSectionPos::new(0, 0, 0, 0);
        let cached = OctreeSection::filled(pos, Voxel::new(STONE, 7, 15, 0));
        let mut store = OctreeIngestStore::new();
        assert!(store.adopt_section(cached, true));
        assert_eq!(ingest_single_col(&mut store, 0, 0, 0, 5, None, DIRT, 7), 1);
        assert!(!store.is_section_complete(pos));

        let coarse = pos.parent().unwrap();
        assert!(store.adopt_section(
            OctreeSection::filled(coarse, Voxel::new(STONE, 7, 15, 0)),
            true
        ));
        ingest_single_col(&mut store, 1, 0, 0, 5, None, DIRT, 7);
        assert!(!store.is_section_complete(coarse));
    }

    #[test]
    fn coarse_column_keeps_water_when_floor_and_surface_share_a_voxel() {
        let mut store = OctreeIngestStore::new();
        let level = 4;
        assert_eq!(
            ingest_single_col(&mut store, level, 0, 0, 52, Some(62), DIRT, 7),
            1
        );
        let section = store
            .section(OctreeSectionPos::new(level, 0, 0, 0))
            .unwrap();
        assert_eq!(section.get(0, 2, 0), Voxel::new(STONE, 7, 15, 0));
        assert_eq!(section.get(0, 3, 0), Voxel::new(WATER, 7, 15, 0));
        assert_eq!(section.get(0, 4, 0), Voxel::air_with_light(15, 0));
    }

    #[test]
    fn coarse_column_uses_saved_snapshot_under_a_retained_octant() {
        let mut store = OctreeIngestStore::new();
        let pos = OctreeSectionPos::new(1, 0, 0, 0);
        assert!(store.adopt_section(
            OctreeSection::filled(pos, Voxel::new(STONE, 0, 15, 0)),
            true,
        ));
        let mut saved = MockChunk::new();
        saved.put(0, 0, 0, LOG);
        assert!(ingest(&mut store, [0, 0], &saved, IngestSource::Saved));
        assert!(!store.propagate_dirty(&|_| 15).contains(&pos));
        assert_eq!(store.section(pos).unwrap().get(0, 0, 0).block_id(), STONE);

        ingest_single_col(&mut store, 1, 0, 0, 8, None, DIRT, 0);
        let merged = store.section(pos).unwrap();
        assert_eq!(merged.get(0, 0, 0).block_id(), LOG);
        assert!(merged.get(0, 1, 0).is_air());
        assert_eq!(merged.get(1, 0, 0).block_id(), STONE);
        assert!(!store.is_section_complete(pos));
    }

    #[test]
    fn adopted_coarse_stack_only_covers_cells_when_every_in_bounds_row_is_proven() {
        let mut store = OctreeIngestStore::new();
        let leaf = crate::lod::SectionPos::new(1, -1, 0);
        store.set_y_bounds((-64, 64));
        for (y, expected) in [(-1, [0; 16]), (0, [u64::MAX; 16])] {
            let pos = OctreeSectionPos::new(1, -2, y, 0);
            assert!(store.adopt_section(OctreeSection::new(pos), true));
            assert_eq!(
                store.coarse_coverage(leaf),
                [expected, [0; 16], [0; 16], [0; 16]]
            );
        }
    }

    #[test]
    fn coarse_stack_counts_distinct_columns_and_uses_actual_build_height() {
        let pos = OctreeSectionPos::new(1, -1, 0, -1);
        let upper_air = OctreeSectionPos::new(1, -1, 4, -1);
        let stack = (pos.detail, pos.x, pos.z);
        let leaf = SectionPos::new(1, -1, -1);
        let cells: Vec<(usize, usize)> = (32..64)
            .flat_map(|cz| (32..64).map(move |cx| (cx, cz)))
            .collect();
        let grid = mod_api::__private::build_column_grid(mod_api::__private::ColumnGridParts {
            origin: [-64, -64],
            step: 2,
            side: 32,
            blocks: vec![
                mod_api::testing::FakeHost::new()
                    .registries
                    .block_state("minecraft:air");
                8
            ],
            biomes: vec![mod_api::BiomeKey::parse("minecraft:plains").unwrap()],
            column_biomes: vec![Some(0); 32 * 32],
            column_surface_y: vec![Some(5); 32 * 32],
            column_water_y: vec![None; 32 * 32],
            span_offsets: (0..=32 * 32).map(|i| i as u32).collect(),
            spans: vec![
                mod_api::ColumnSpan {
                    y0: 0,
                    y1: 5,
                    block: STONE,
                };
                32 * 32
            ],
        })
        .unwrap();
        let mut store = OctreeIngestStore::new();
        let ingest_slice = |store: &mut OctreeIngestStore, slice: &[(usize, usize)]| {
            store.ingest_column_grid(
                leaf,
                slice,
                &grid,
                (32, 32),
                &TEST_BLOCKS,
                &[0],
                &[],
                WATER,
                &|_| 15,
            );
        };
        ingest_slice(&mut store, &cells[..1023]);
        ingest_slice(&mut store, &cells[..1]);
        assert!(store.partial_column_stacks.contains_key(&stack));
        assert!(!store.is_section_complete(pos));
        ingest_slice(&mut store, &cells[1023..]);
        assert_eq!(
            store.partial_column_stacks.get(&stack).map(|words| **words),
            Some([u64::MAX; 16])
        );
        assert_eq!(
            store.complete_sections.get(&pos),
            Some(&CompleteKind::Direct)
        );
        assert!(!store.is_section_complete(upper_air));
        assert!(!store.adopt_section(OctreeSection::new(pos), true));
        assert!(!store.adopt_section(OctreeSection::new(upper_air), false));
        assert!(!store.propagate_dirty(&|_| 15).contains(&upper_air));

        store.set_y_bounds((-64, 320));
        assert!(!store.partial_column_stacks.contains_key(&stack));
        for y in -1..=4 {
            let row = OctreeSectionPos::new(1, -1, y, -1);
            assert_eq!(
                store.complete_sections.get(&row),
                Some(&CompleteKind::Direct)
            );
            assert!(store.dirty.contains(&row));
            assert!(!store.adopt_section(OctreeSection::new(row), true));
        }
        assert!(store.adopt_section(
            OctreeSection::new(OctreeSectionPos::new(1, -1, 5, -1)),
            true
        ));
        assert!(store.is_section_complete(upper_air));
        assert!(store.section(upper_air).is_none());
        assert!(store.propagate_dirty(&|_| 15).contains(&upper_air));
        assert!(store.section_positions().contains(&upper_air));
    }

    #[test]
    fn skipped_g4_slabs_do_not_complete_underground_sections() {
        let mut snap = MockChunk::new();
        snap.min_y = -64;
        snap.section_count = 24;
        snap.put(0, -32, 0, STONE);
        let pos = OctreeSectionPos::new(0, 0, -1, 0);
        let mut store = OctreeIngestStore::new();
        assert!(ingest(&mut store, [0, 0], &snap, IngestSource::Loaded));
        let neighbors = [[1, 0], [0, 1], [1, 1]];
        for chunk in neighbors {
            assert!(ingest_chunk_culled(
                &mut store,
                chunk,
                &snap,
                IngestSource::Distant,
                true,
                &mut |b| b,
                &mut |_| 0,
            ));
        }
        assert_eq!(store.y_bounds(), Some((-64, 320)));
        assert!(store.is_section_complete(OctreeSectionPos::new(0, 0, 0, 0)));
        assert!(!store.is_section_complete(pos));
        for chunk in neighbors {
            assert!(ingest(&mut store, chunk, &snap, IngestSource::Loaded));
        }
        assert!(store.is_section_complete(pos));
    }

    #[test]
    fn sampled_air_without_voxel_writes_completes_a_boundary_leaf() {
        let mut snap = MockChunk::new();
        snap.min_y = 16;
        snap.section_count = 2;
        snap.put(0, 32, 0, STONE); // air in the lower slab takes the no-write path
        let pos = OctreeSectionPos::new(0, 0, 0, 0);
        let mut store = OctreeIngestStore::new();
        for chunk in [[0, 0], [1, 0], [0, 1], [1, 1]] {
            assert!(ingest(&mut store, chunk, &snap, IngestSource::Loaded));
        }
        assert!(store.section(pos).is_none());
        assert!(store.is_section_complete(pos));
        assert!(!store.adopt_section(OctreeSection::new(pos), false));
        assert!(store.propagate_dirty(&|_| 15).contains(&pos));
        assert!(store.section_positions().contains(&pos));

        assert!(ingest(&mut store, [0, 0], &snap, IngestSource::Loaded));
        assert!(store.section(pos).is_none());
        assert!(store.is_section_complete(pos));
        assert!(!store.covered_subchunks.contains_key(&pos));
        assert!(store.propagate_dirty(&|_| 15).is_empty());
    }

    #[test]
    fn g1_beats_g3_beats_g4() {
        let mut g1 = MockChunk::new();
        g1.put(2, 10, 2, LOG);
        let mut g3 = MockChunk::new();
        g3.put(2, 10, 2, DIRT);
        let run_g4 =
            |store: &mut OctreeIngestStore| ingest_single_col(store, 0, 2, 2, 10, None, STONE, 7);

        // G4 then G3 then G1: each higher source replaces the lower.
        let mut store = OctreeIngestStore::new();
        assert_eq!(run_g4(&mut store), 1);
        assert_eq!(store.voxel_at(2, 10, 2).block_id(), STONE);
        assert!(ingest(&mut store, [0, 0], &g3, IngestSource::Saved));
        assert_eq!(store.voxel_at(2, 10, 2).block_id(), DIRT);
        assert!(ingest(&mut store, [0, 0], &g1, IngestSource::Loaded));
        assert_eq!(store.voxel_at(2, 10, 2).block_id(), LOG);

        // Lower sources arriving afterwards are refused.
        assert_eq!(run_g4(&mut store), 0);
        assert!(!ingest(&mut store, [0, 0], &g3, IngestSource::Saved));
        assert_eq!(store.voxel_at(2, 10, 2).block_id(), LOG);
        assert_eq!(store.source_of([0, 0]), Some(IngestSource::Loaded));

        // G3 first, then G4 is refused.
        let mut store = OctreeIngestStore::new();
        ingest(&mut store, [0, 0], &g3, IngestSource::Saved);
        assert_eq!(run_g4(&mut store), 0);
        assert_eq!(store.voxel_at(2, 10, 2).block_id(), DIRT);
    }

    #[test]
    fn distant_column_has_water_over_terrain_and_resample_replaces() {
        let mut store = OctreeIngestStore::new();
        ingest_single_col(&mut store, 0, 40, 5, 20, Some(24), DIRT, 3);
        assert_eq!(store.voxel_at(40, 20, 5).block_id(), DIRT);
        // Solids carry the surface's sky light: a face beside a leaf or grass voxel reads it.
        assert_eq!(store.voxel_at(40, 20, 5).sky_light(), 15);
        assert_eq!(store.voxel_at(40, 0, 5).block_id(), STONE);
        assert!(store.voxel_at(40, -1, 5).is_air());
        assert_eq!(store.voxel_at(40, 24, 5).block_id(), WATER);
        // The whole run carries the light at its bottom (what the seabed reads).
        assert_eq!(store.voxel_at(40, 24, 5).sky_light(), 12);
        assert_eq!(store.voxel_at(40, 21, 5).sky_light(), 12);
        assert_eq!(store.voxel_at(40, 25, 5).sky_light(), 15);

        // Terrain re-sampled lower and dry: old water and stone are gone.
        ingest_single_col(&mut store, 0, 40, 5, 18, None, STONE, 3);
        assert_eq!(store.voxel_at(40, 18, 5).block_id(), STONE);
        assert!(store.voxel_at(40, 20, 5).is_air());
        assert!(store.voxel_at(40, 24, 5).is_air());
    }

    #[test]
    fn ingest_column_grid_writes_multispans_for_detail0_and_coarse() {
        // Column with an air overhang gap `[10, 20)` between stone `[0, 10)` and dirt `[20, 24)`.
        let spans = vec![
            mod_api::ColumnSpan {
                y0: 0,
                y1: 10,
                block: STONE,
            },
            mod_api::ColumnSpan {
                y0: 20,
                y1: 24,
                block: DIRT,
            },
        ];
        let grid_d0 = mod_api::__private::build_column_grid(mod_api::__private::ColumnGridParts {
            origin: [4, 6],
            step: 1,
            side: 1,
            blocks: vec![
                mod_api::testing::FakeHost::new()
                    .registries
                    .block_state("minecraft:air");
                8
            ],
            biomes: vec![mod_api::BiomeKey::parse("minecraft:plains").unwrap()],
            column_biomes: vec![Some(0)],
            column_surface_y: vec![Some(24)],
            column_water_y: vec![None],
            span_offsets: vec![0, 2],
            spans: spans.clone(),
        })
        .unwrap();
        let mut store = OctreeIngestStore::new();
        assert_eq!(
            store.ingest_column_grid(
                SectionPos::new(0, 0, 0),
                &[(4, 6)],
                &grid_d0,
                (4, 6),
                &TEST_BLOCKS,
                &[5],
                &[],
                WATER,
                &|_| 15,
            ),
            1
        );
        assert_eq!(store.voxel_at(4, 9, 6).block_id(), STONE);
        assert!(store.voxel_at(4, 15, 6).is_air(), "overhang air gap kept");
        assert_eq!(store.voxel_at(4, 22, 6).block_id(), DIRT);
        assert_eq!(store.voxel_at(4, 22, 6).biome_id(), 5);

        // Coarse detail 1: `[0, 10)` -> vy 0..5, air gap `vy 5..10`, dirt `[20, 24)` -> vy 10..12.
        let grid_d1 = mod_api::__private::build_column_grid(mod_api::__private::ColumnGridParts {
            origin: [0, 0],
            step: 2,
            side: 1,
            blocks: vec![
                mod_api::testing::FakeHost::new()
                    .registries
                    .block_state("minecraft:air");
                8
            ],
            biomes: vec![mod_api::BiomeKey::parse("minecraft:plains").unwrap()],
            column_biomes: vec![Some(0)],
            column_surface_y: vec![Some(24)],
            column_water_y: vec![None],
            span_offsets: vec![0, 2],
            spans,
        })
        .unwrap();
        assert_eq!(
            store.ingest_column_grid(
                SectionPos::new(1, 0, 0),
                &[(0, 0)],
                &grid_d1,
                (0, 0),
                &TEST_BLOCKS,
                &[5],
                &[],
                WATER,
                &|_| 15,
            ),
            1
        );
        let sec = store.section(OctreeSectionPos::new(1, 0, 0, 0)).unwrap();
        assert_eq!(sec.get(0, 4, 0).block_id(), STONE);
        assert!(sec.get(0, 7, 0).is_air(), "coarse overhang air gap kept");
        assert_eq!(sec.get(0, 11, 0).block_id(), DIRT);
    }

    #[test]
    fn batched_ingest_propagates_once_without_duplicate_ancestors() {
        let mut c = MockChunk::new();
        c.put(1, 1, 1, STONE);
        let mut store = OctreeIngestStore::new();
        // Chunks 0 and 2 land in sibling sections (x = 0 and x = 1) that share every ancestor.
        assert!(ingest(&mut store, [0, 0], &c, IngestSource::Loaded));
        assert!(ingest(&mut store, [2, 0], &c, IngestSource::Loaded));
        let touched = store.propagate_dirty(&|_| 15);
        assert_eq!(store.dirty_count(), 0);
        let unique: HashSet<_> = touched.iter().copied().collect();
        assert_eq!(unique.len(), touched.len(), "one propagation, no repeats");
        assert!(touched.iter().filter(|p| p.detail == 0).count() >= 2);
        for detail in 1..=MAX_OCTREE_DETAIL {
            assert_eq!(
                touched.iter().filter(|p| p.detail == detail).count(),
                1,
                "sibling sections share one ancestor at detail {detail}"
            );
        }
        // A second propagation has nothing left to do.
        assert!(store.propagate_dirty(&|_| 15).is_empty());
    }

    #[test]
    fn an_unchanged_child_rebuilds_no_ancestor() {
        let mut c = MockChunk::new();
        c.put(1, 1, 1, STONE);
        let mut store = OctreeIngestStore::new();
        ingest(&mut store, [0, 0], &c, IngestSource::Loaded);
        let touched = store.propagate_dirty(&|_| 15);
        let child = *touched
            .iter()
            .find(|p| p.detail == 0)
            .expect("a detail-0 section");
        let parent = child.parent().unwrap();
        let revision = store.section(parent).unwrap().revision;
        // Marked dirty again without a voxel changing: the parents' mips are the same.
        store.dirty.insert(child);
        let again = store.propagate_dirty(&|_| 15);
        assert_eq!(again, vec![child]);
        assert_eq!(store.section(parent).unwrap().revision, revision);
    }

    #[test]
    fn dirty_sections_propagate_to_every_parent_level() {
        let mut c = MockChunk::new();
        c.put(1, 1, 1, STONE);
        let mut store = OctreeIngestStore::new();
        ingest(&mut store, [0, 0], &c, IngestSource::Loaded);
        assert!(store.dirty_count() > 0);
        let touched = store.propagate_dirty(&|_| 15);
        assert_eq!(store.dirty_count(), 0);
        for detail in 1..=MAX_OCTREE_DETAIL {
            assert!(
                touched.iter().any(|p| p.detail == detail),
                "no parent at detail {detail}"
            );
        }
        let top = store
            .section(OctreeSectionPos::new(MAX_OCTREE_DETAIL, 0, 0, 0))
            .expect("top-level parent");
        assert!(!top.is_empty());
    }

    #[test]
    fn evict_prunes_only_actually_evicted_detail0_columns_and_preserves_skipped() {
        let mut store = OctreeIngestStore::new();
        // Place two distant detail-0 columns far from origin: one in section (0, 20, 0, 0)
        // (evictable) and one in section (0, 21, 0, 0) (skipped/unsaved).
        let grid = mod_api::__private::build_column_grid(mod_api::__private::ColumnGridParts {
            origin: [0, 0],
            step: 1,
            side: 1,
            blocks: vec![
                mod_api::testing::FakeHost::new()
                    .registries
                    .block_state("minecraft:air"),
            ],
            biomes: vec![],
            spans: vec![mod_api::ColumnSpan {
                y0: 0,
                y1: 16,
                block: 0,
            }],
            span_offsets: vec![0, 1],
            column_biomes: vec![None],
            column_surface_y: vec![Some(16)],
            column_water_y: vec![None],
        })
        .expect("valid test grid");

        // Section (0, 10, 0) covers blocks x = [640, 704): cell (0,0) -> (640, 0) in sec (0, 20, 0, 0),
        // cell (32,0) -> (672, 0) in sec (0, 21, 0, 0).
        let leaf = SectionPos::new(0, 10, 0);
        store.ingest_column_grid(
            leaf,
            &[(0, 0)],
            &grid,
            (0, 0),
            &[STONE],
            &[],
            &[],
            WATER,
            &|_| 15,
        );
        store.ingest_column_grid(
            leaf,
            &[(32, 0)],
            &grid,
            (32, 0),
            &[STONE],
            &[],
            &[],
            WATER,
            &|_| 15,
        );
        let _ = store.propagate_dirty(&|_| 15);
        assert!(store.distant_column_ys.contains_key(&(640, 0)));
        assert!(store.distant_column_ys.contains_key(&(672, 0)));

        // Evict sections beyond 500 blocks, but skip section (0, 21, *, 0) as unsaved.
        let evicted = store.take_evictable_out_of_range(0.0, 0.0, [500.0; 5], 64, |pos| {
            pos.detail == 0 && pos.x == 21
        });
        assert!(!evicted.is_empty());
        assert!(
            !store.distant_column_ys.contains_key(&(640, 0)),
            "evicted detail-0 section must prune its distant_column_ys"
        );
        assert!(
            store.distant_column_ys.contains_key(&(672, 0)),
            "skipped/unsaved detail-0 section must keep its distant_column_ys intact"
        );
    }

    /// Distant d0 grid for the 32x32 column stack (0, 0): stone from y 0 to 5 in every column.
    fn d0_stack_grid() -> mod_api::ColumnGrid {
        mod_api::__private::build_column_grid(mod_api::__private::ColumnGridParts {
            origin: [0, 0],
            step: 1,
            side: 32,
            blocks: vec![
                mod_api::testing::FakeHost::new()
                    .registries
                    .block_state("minecraft:air");
                8
            ],
            biomes: vec![mod_api::BiomeKey::parse("minecraft:plains").unwrap()],
            column_biomes: vec![Some(0); 32 * 32],
            column_surface_y: vec![Some(5); 32 * 32],
            column_water_y: vec![None; 32 * 32],
            span_offsets: (0..=32 * 32).map(|i| i as u32).collect(),
            spans: vec![
                mod_api::ColumnSpan {
                    y0: 0,
                    y1: 5,
                    block: STONE,
                };
                32 * 32
            ],
        })
        .unwrap()
    }

    fn ingest_d0_cells(store: &mut OctreeIngestStore, cells: &[(usize, usize)]) {
        let grid = d0_stack_grid();
        store.ingest_column_grid(
            SectionPos::new(0, 0, 0),
            cells,
            &grid,
            (0, 0),
            &TEST_BLOCKS,
            &[0],
            &[],
            WATER,
            &|_| 15,
        );
    }

    fn d0_stack_cells() -> Vec<(usize, usize)> {
        (0..32).flat_map(|z| (0..32).map(move |x| (x, z))).collect()
    }

    #[test]
    fn d0_stack_promotes_rows_from_the_floor_up_only() {
        let mut store = OctreeIngestStore::new();
        store.set_y_bounds((-64, 320));
        let cells = d0_stack_cells();
        ingest_d0_cells(&mut store, &cells[..1023]);
        assert!(store.partial_column_stacks.contains_key(&(0, 0, 0)));
        assert!(!store.is_section_complete(OctreeSectionPos::new(0, 0, 0, 0)));
        ingest_d0_cells(&mut store, &cells[1023..]);
        assert!(!store.partial_column_stacks.contains_key(&(0, 0, 0)));
        for y in 0..=9 {
            assert!(
                store.is_section_complete(OctreeSectionPos::new(0, 0, y, 0)),
                "row {y}"
            );
        }
        // Below the distant floor the ground is culled, not proven air.
        for y in [-2, -1] {
            assert!(
                !store.is_section_complete(OctreeSectionPos::new(0, 0, y, 0)),
                "row {y}"
            );
        }
        // The final column's writes happen before promotion, so its proof survives.
        assert!(store.section(OctreeSectionPos::new(0, 0, 0, 0)).is_some());
    }

    #[test]
    fn evicting_a_partial_d0_stack_forgets_its_columns_and_chunk_owners() {
        let mut store = OctreeIngestStore::new();
        store.set_y_bounds((-64, 320));
        let cells = d0_stack_cells();
        ingest_d0_cells(&mut store, &cells[..1023]);
        store.propagate_dirty(&|_| 15);
        assert_eq!(store.source_of([0, 0]), Some(IngestSource::Distant));
        let evicted =
            store.take_evictable_out_of_range(1.0e6, 1.0e6, [0.0; 5], usize::MAX, |_| false);
        assert!(evicted.iter().any(|(s, _)| s.pos.detail == 0));
        assert!(!store.partial_column_stacks.contains_key(&(0, 0, 0)));
        for chunk in [[0, 0], [1, 0], [0, 1], [1, 1]] {
            assert_eq!(store.source_of(chunk), None, "{chunk:?}");
        }
        // Every column is requested again, so no evicted column can be promoted as air.
        assert_eq!(store.coarse_coverage(SectionPos::new(0, 0, 0))[0], [0; 16]);
    }

    #[test]
    fn a_stack_mixing_chunk_and_sampled_columns_completes() {
        let mut store = OctreeIngestStore::new();
        let mut chunk = MockChunk::new();
        chunk.min_y = -64;
        chunk.section_count = 24;
        chunk.put(0, 3, 0, STONE);
        assert!(ingest(&mut store, [0, 0], &chunk, IngestSource::Saved));
        assert_eq!(
            store
                .partial_column_stacks
                .get(&(0, 0, 0))
                .map(|w| w.iter().map(|x| x.count_ones()).sum::<u32>()),
            Some(256)
        );
        let sampled: Vec<_> = d0_stack_cells()
            .into_iter()
            .filter(|&(x, z)| x >= 16 || z >= 16)
            .collect();
        ingest_d0_cells(&mut store, &sampled);
        assert!(!store.partial_column_stacks.contains_key(&(0, 0, 0)));
        for y in 0..=9 {
            assert!(
                store.is_section_complete(OctreeSectionPos::new(0, 0, y, 0)),
                "row {y}"
            );
        }
        // The leaf's other three stacks are untouched; this one needs nothing more.
        assert_eq!(
            store.coarse_cells_needed(SectionPos::new(0, 0, 0)).len(),
            3 * 1024
        );
    }
}
