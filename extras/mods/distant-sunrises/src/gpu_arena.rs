//! Section geometry arena: every resident section's quads and per-section record on the GPU, the
//! model and biome tables, the per-node handoff state the selection pass reads, and the per-frame
//! buffers of the compute passes and indirect draws (`render_bridge`, `shaders/compute/lod_*`).
//!
//! GPU layout (all little-endian `u32` words):
//! - `quads`: [`PackedQuad`]s, allocated in blocks of [`BLOCK_QUADS`]; `owners[block]` is the
//!   section slot owning a block, so the vertex stage finds a quad's section from its index.
//! - `sections`: [`SECTION_WORDS`] per slot (see [`section_record`]).
//! - `nodes`: one word per hierarchy node, its [`NodeKind`]. A section record names its own node
//!   and its ancestors' nodes, so the selection pass walks the hierarchy upwards from each section
//!   in O(depth) without a tree in GPU memory, and a change touches only the nodes it affects.
//!
//! Handoff: a node "refines" (draws its children instead of itself) only when it is
//! [`NodeKind::Refinable`] (its own section is uploaded and all eight children resolve) and the
//! selection metric asks for finer detail there. An absent node always defers to its children; a
//! [`NodeKind::Leaf`] node always draws itself and hides everything below it.

use crate::mesh::SectionQuads;
use crate::octree::{MAX_OCTREE_DETAIL, OctreeSectionPos, PosMap, PosSet};
use mod_api::{BufferError, ClientHost, StorageBufferDescriptor, StorageBufferRef};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub use crate::mesh::PackedQuad;

/// `u32` words of one model's record (`pipeline::model_words`): three per face, then flags,
/// `mc_entity` and the constant tint.
pub const MODEL_WORDS: u64 = 21;
/// `u32` words of one section record.
pub const SECTION_WORDS: u64 = 15;
/// Quads per allocation block (one `owners` entry each).
pub const BLOCK_QUADS: u32 = 64;
const QUAD_BYTES: u64 = std::mem::size_of::<PackedQuad>() as u64;
/// Indirect command slots per section: one per opaque face direction, two translucent (a bucket
/// past `MAX_QUADS_PER_COMMAND` quads takes the second).
pub const OPAQUE_COMMANDS: u64 = 6;
pub const TRANSLUCENT_COMMANDS: u64 = 2;
/// Bytes of one indexed indirect command.
pub const COMMAND_BYTES: u64 = mod_api::INDIRECT_INDEXED_DRAW_SIZE;
/// Distance buckets of the translucent back-to-front sort.
pub const SORT_BUCKETS: u32 = 4096;
/// The frame control block: draw counts and dispatch arguments (`lod_select.csh`).
pub const CTRL_BYTES: u64 = 64;
/// Biome tint rows the table holds (one per possible biome id).
const TINT_ROWS: u64 = crate::octree::Voxel::MAX_BIOME_ID as u64 + 1;
/// Most section slots (translucent sort items hold a slot in 20 bits).
pub const MAX_SECTIONS: u32 = 1 << 20;
/// Record level value of a free slot.
pub const FREE_LEVEL: u32 = 7;
/// Node index meaning "no node" (past the top of the hierarchy).
pub const NO_NODE: u32 = u32::MAX;

/// What the selection pass may do at a hierarchy node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum NodeKind {
    /// No section here, or an incomplete one whose children cover it: always defer to the
    /// children.
    Descend = 0,
    /// Section uploaded and every child resolves: refine when the metric asks for it.
    Refinable = 1,
    /// Section uploaded, some child unresolved (or detail 0): always draw this one.
    Leaf = 2,
    /// Outside the dimension's build height: nothing here or below is drawn.
    Hidden = 3,
}

#[derive(Clone, Debug)]
pub struct BuiltSection {
    pub level: u8,
    pub pos: [i32; 3],
    pub complete: bool,
    /// Opaque quads grouped by face (`Face::id()` order), then the translucent quads.
    pub quads: Vec<PackedQuad>,
    /// Opaque quads per face id, then the translucent count.
    pub counts: [u32; 7],
    /// Section-local voxel bounds of the quads.
    pub aabb_min: [u8; 3],
    pub aabb_max: [u8; 3],
}

impl BuiltSection {
    pub fn from_mesh(quads: &SectionQuads, complete: bool) -> BuiltSection {
        let mut opaque = quads.opaque.clone();
        // The mesher emits faces in order; keep that, but never trust it blindly.
        if !opaque.is_sorted_by_key(|q| q.face()) {
            opaque.sort_by_key(|q| q.face());
        }
        let mut counts = [0u32; 7];
        for q in &opaque {
            counts[usize::from(q.face().min(5))] += 1;
        }
        counts[6] = quads.translucent.len() as u32;
        opaque.extend_from_slice(&quads.translucent);
        let (aabb_min, aabb_max) = if quads.is_empty() || quads.aabb_max == [0; 3] {
            ([0; 3], [32; 3])
        } else {
            (quads.aabb_min, quads.aabb_max)
        };
        BuiltSection {
            level: quads.pos.detail,
            pos: [quads.pos.x, quads.pos.y, quads.pos.z],
            complete,
            quads: opaque,
            counts,
            aabb_min,
            aabb_max,
        }
    }

    pub fn empty(pos: OctreeSectionPos, complete: bool) -> BuiltSection {
        BuiltSection {
            level: pos.detail,
            pos: [pos.x, pos.y, pos.z],
            complete,
            quads: Vec::new(),
            counts: [0; 7],
            aabb_min: [0; 3],
            aabb_max: [0; 3],
        }
    }

    pub fn is_empty(&self) -> bool {
        self.quads.is_empty()
    }

    pub fn octree_pos(&self) -> OctreeSectionPos {
        OctreeSectionPos::new(self.level, self.pos[0], self.pos[1], self.pos[2])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaError {
    GeometryFull,
    SectionsFull,
    NodesFull,
    EmptySection,
    UnknownSection(u32),
    Buffer(mod_api::BufferError),
}

impl From<mod_api::BufferError> for ArenaError {
    fn from(e: mod_api::BufferError) -> Self {
        ArenaError::Buffer(e)
    }
}

/// Capacities, in elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaConfig {
    pub geometry_quads: u64,
    pub sections: u32,
    pub nodes: u32,
    pub models: u32,
}

impl Default for ArenaConfig {
    /// About 20 MiB: 16 MiB of quads, the rest records, nodes, commands and tables.
    fn default() -> Self {
        Self {
            geometry_quads: 1 << 21,
            sections: 8192,
            nodes: 16384,
            models: 4096,
        }
    }
}

const MIN_CONFIG: ArenaConfig = ArenaConfig {
    geometry_quads: 1 << 16,
    sections: 1024,
    nodes: 2048,
    models: 1024,
};

impl ArenaConfig {
    /// Doubles the capacity `err` ran out of; false for errors growth cannot fix.
    pub fn grow_for_error(&mut self, err: &ArenaError) -> bool {
        match err {
            ArenaError::GeometryFull => self.geometry_quads *= 2,
            // Sort items carry the slot in 20 bits (`lod_select.csh`).
            ArenaError::SectionsFull if self.sections < MAX_SECTIONS => {
                self.sections = (self.sections * 2).min(MAX_SECTIONS)
            }
            ArenaError::NodesFull => self.nodes = self.nodes.saturating_mul(2),
            _ => return false,
        }
        true
    }

    pub fn grow_models_for(&mut self, needed_models: u64) -> bool {
        if needed_models <= u64::from(self.models) {
            return false;
        }
        let next = needed_models.next_power_of_two().min(u64::from(u32::MAX));
        self.models = next as u32;
        true
    }

    fn halved(self) -> Option<Self> {
        let next = Self {
            geometry_quads: (self.geometry_quads / 2).max(MIN_CONFIG.geometry_quads),
            sections: (self.sections / 2).max(MIN_CONFIG.sections),
            nodes: (self.nodes / 2).max(MIN_CONFIG.nodes),
            models: (self.models / 2).max(MIN_CONFIG.models),
        };
        (next != self).then_some(next)
    }

    fn bytes(self) -> [u64; BUFS] {
        let blocks = self.geometry_quads.div_ceil(u64::from(BLOCK_QUADS));
        let s = u64::from(self.sections);
        [
            self.geometry_quads * QUAD_BYTES,
            blocks * 4,
            s * SECTION_WORDS * 4,
            u64::from(self.nodes) * 4,
            u64::from(self.models) * MODEL_WORDS * 4,
            TINT_ROWS * 12,
            s * (OPAQUE_COMMANDS + TRANSLUCENT_COMMANDS) * COMMAND_BYTES,
            CTRL_BYTES,
            u64::from(SORT_BUCKETS) * 2 * 4 + 16,
            s * 3 * 4,
        ]
    }

    /// Total GPU bytes.
    pub fn total_bytes(self) -> u64 {
        self.bytes().iter().sum()
    }
}

const BUFS: usize = 10;
/// Buffers whose contents survive growth (copied); the rest are rewritten every frame.
const KEEP: [bool; BUFS] = [true, true, true, true, true, true, false, false, false, false];
const INDIRECT: [bool; BUFS] = [false, false, false, false, false, false, true, true, false, false];

/// The arena's GPU buffers, for the frame code.
#[derive(Clone, Copy, Debug)]
pub struct ArenaBuffers {
    pub quads: StorageBufferRef,
    pub owners: StorageBufferRef,
    pub sections: StorageBufferRef,
    pub nodes: StorageBufferRef,
    pub models: StorageBufferRef,
    pub tints: StorageBufferRef,
    /// Indirect commands: opaque `[0, sections * 6)`, then translucent.
    pub commands: StorageBufferRef,
    /// Control block (indirect): counts and dispatch arguments.
    pub ctrl: StorageBufferRef,
    /// Sort histogram: bucket offsets, then bucket cursors, then the item count.
    pub hist: StorageBufferRef,
    /// Sort items: `(bucket, slot)` pairs, then the sorted slots.
    pub items: StorageBufferRef,
    /// Byte sizes, in the order above.
    pub sizes: [u64; BUFS],
}

impl ArenaBuffers {
    fn all(&self) -> [StorageBufferRef; BUFS] {
        [
            self.quads,
            self.owners,
            self.sections,
            self.nodes,
            self.models,
            self.tints,
            self.commands,
            self.ctrl,
            self.hist,
            self.items,
        ]
    }

    fn from_all(b: [StorageBufferRef; BUFS], sizes: [u64; BUFS]) -> Self {
        Self {
            quads: b[0],
            owners: b[1],
            sections: b[2],
            nodes: b[3],
            models: b[4],
            tints: b[5],
            commands: b[6],
            ctrl: b[7],
            hist: b[8],
            items: b[9],
            sizes,
        }
    }
}

// ------------------------------------------------------------------------------------ allocator

/// Best-fit free-range allocator over blocks, with coalescing: O(log n) per call.
#[derive(Clone, Debug, Default)]
struct BlockAllocator {
    capacity: u32,
    by_start: BTreeMap<u32, u32>,
    by_len: BTreeSet<(u32, u32)>,
}

impl BlockAllocator {
    fn new(capacity: u32) -> Self {
        let mut a = Self::default();
        a.grow(capacity);
        a
    }

    fn insert(&mut self, start: u32, len: u32) {
        self.by_start.insert(start, len);
        self.by_len.insert((len, start));
    }

    fn take(&mut self, start: u32, len: u32) {
        self.by_start.remove(&start);
        self.by_len.remove(&(len, start));
    }

    fn alloc(&mut self, len: u32) -> Option<u32> {
        let &(flen, start) = self.by_len.range((len, 0)..).next()?;
        self.take(start, flen);
        if flen > len {
            self.insert(start + len, flen - len);
        }
        Some(start)
    }

    fn free(&mut self, mut start: u32, mut len: u32) {
        if let Some((&ps, &pl)) = self.by_start.range(..start).next_back()
            && ps + pl == start
        {
            self.take(ps, pl);
            start = ps;
            len += pl;
        }
        if let Some(&nl) = self.by_start.get(&(start + len)) {
            self.take(start + len, nl);
            len += nl;
        }
        self.insert(start, len);
    }

    fn grow(&mut self, capacity: u32) {
        if capacity > self.capacity {
            let old = self.capacity;
            self.capacity = capacity;
            self.free(old, capacity - old);
        }
    }

    fn free_blocks(&self) -> u64 {
        self.by_start.values().map(|&l| u64::from(l)).sum()
    }

    fn largest_free(&self) -> u32 {
        self.by_len.iter().next_back().map_or(0, |&(l, _)| l)
    }
}

// ------------------------------------------------------------------------------------ hierarchy

#[derive(Clone, Copy, Debug)]
struct Node {
    index: u32,
    /// Uploaded sections at this node or below.
    refs: u32,
    /// Kind last handed to the GPU (`None`: never written).
    kind: Option<NodeKind>,
}

/// Resident sections of the active dimension, recorded empties, and the nodes above them.
#[derive(Default)]
struct Hierarchy {
    /// Uploaded section per position: `(slot, complete)`.
    sections: PosMap<(u32, bool)>,
    empties: HashMap<String, PosSet>,
    nodes: PosMap<Node>,
    free_nodes: Vec<u32>,
    next_node: u32,
    dirty: PosSet,
    dim: Option<String>,
    y_bounds: Option<(i32, i32)>,
}

fn ancestors(pos: OctreeSectionPos) -> impl Iterator<Item = OctreeSectionPos> {
    std::iter::successors(pos.parent(), |p| p.parent())
}

impl Hierarchy {
    fn node_count(&self) -> u32 {
        self.next_node
    }

    /// Node indices of `pos` and its ancestors, nearest first; [`NO_NODE`] past the top.
    fn chain(&self, pos: OctreeSectionPos) -> [u32; 5] {
        let mut out = [NO_NODE; 5];
        for (i, p) in std::iter::once(pos).chain(ancestors(pos)).enumerate().take(5) {
            out[i] = self.nodes.get(&p).map_or(NO_NODE, |n| n.index);
        }
        out
    }

    fn add_section(&mut self, pos: OctreeSectionPos, slot: u32, complete: bool) {
        if let Some((old, _)) = self.sections.get(&pos).copied() {
            self.remove_section(pos, old);
        }
        self.sections.insert(pos, (slot, complete));
        for p in std::iter::once(pos).chain(ancestors(pos)) {
            let node = self.nodes.entry(p).or_insert_with(|| {
                let index = self.free_nodes.pop().unwrap_or_else(|| {
                    self.next_node += 1;
                    self.next_node - 1
                });
                Node {
                    index,
                    refs: 0,
                    kind: None,
                }
            });
            node.refs += 1;
            if node.kind.is_none() {
                self.dirty.insert(p);
            }
        }
        self.touch(pos);
    }

    /// Forgets the section at `pos` if it is `slot`.
    fn remove_section(&mut self, pos: OctreeSectionPos, slot: u32) {
        if self.sections.get(&pos).is_none_or(|&(s, _)| s != slot) {
            return;
        }
        self.sections.remove(&pos);
        for p in std::iter::once(pos).chain(ancestors(pos)) {
            if let Some(node) = self.nodes.get_mut(&p) {
                node.refs -= 1;
                if node.refs == 0 {
                    self.free_nodes.push(node.index);
                    self.nodes.remove(&p);
                    self.dirty.remove(&p);
                }
            }
        }
        self.touch(pos);
    }

    /// `pos` changed: its own kind may change, and so may the kind of each ancestor up to the
    /// first uploaded one (an absent node resolves through its children).
    fn touch(&mut self, pos: OctreeSectionPos) {
        if self.nodes.contains_key(&pos) {
            self.dirty.insert(pos);
        }
        for p in ancestors(pos) {
            if self.nodes.contains_key(&p) {
                self.dirty.insert(p);
            }
            if self.sections.contains_key(&p) {
                break;
            }
        }
    }

    fn mark_empty(&mut self, dimension: String, pos: OctreeSectionPos) {
        let active = self.dim.as_deref() == Some(dimension.as_str());
        if self.empties.entry(dimension).or_default().insert(pos) && active {
            self.touch(pos);
        }
    }

    fn forget_empty(&mut self, dimension: &str, pos: OctreeSectionPos) {
        if self.empties.get_mut(dimension).is_some_and(|e| e.remove(&pos))
            && self.dim.as_deref() == Some(dimension)
        {
            self.touch(pos);
        }
    }

    fn clear_coverage(&mut self, dimension: Option<&str>) {
        match dimension {
            Some(d) => {
                self.empties.remove(d);
            }
            None => self.empties.clear(),
        }
        self.dirty.extend(self.nodes.keys().copied());
    }

    fn set_view(&mut self, dimension: Option<&str>, y_bounds: Option<(i32, i32)>) {
        if self.dim.as_deref() != dimension || self.y_bounds != y_bounds {
            self.dim = dimension.map(str::to_owned);
            self.y_bounds = y_bounds;
            self.dirty.extend(self.nodes.keys().copied());
        }
    }

    fn in_bounds(&self, pos: OctreeSectionPos) -> bool {
        self.y_bounds.is_none_or(|(lo, hi)| {
            let y0 = i64::from(pos.y) * i64::from(pos.block_span());
            y0 < i64::from(hi) && y0 + i64::from(pos.block_span()) > i64::from(lo)
        })
    }

    /// Whether `pos` is covered: outside the build height, recorded empty, uploaded and
    /// complete, or absent with every child covered.
    fn resolved(&self, pos: OctreeSectionPos, memo: &mut PosMap<bool>) -> bool {
        if let Some(&r) = memo.get(&pos) {
            return r;
        }
        let empties = self.dim.as_ref().and_then(|d| self.empties.get(d));
        let r = !self.in_bounds(pos)
            || empties.is_some_and(|e| e.contains(&pos))
            || self.sections.get(&pos).is_some_and(|&(_, complete)| complete)
            || pos
                .children()
                .is_some_and(|kids| kids.iter().all(|&c| self.resolved(c, memo)));
        memo.insert(pos, r);
        r
    }

    /// Why each child of `pos` blocks its handoff: `true` uploaded but incomplete, `false`
    /// missing.
    fn child_blockers(&self, pos: OctreeSectionPos, memo: &mut PosMap<bool>) -> Vec<(OctreeSectionPos, bool)> {
        pos.children()
            .into_iter()
            .flatten()
            .filter(|&c| !self.resolved(c, memo))
            .map(|c| (c, self.sections.contains_key(&c)))
            .collect()
    }

    fn kind(&self, pos: OctreeSectionPos, memo: &mut PosMap<bool>) -> NodeKind {
        if !self.in_bounds(pos) {
            NodeKind::Hidden
        } else if !self.sections.contains_key(&pos) {
            NodeKind::Descend
        } else if pos.detail == 0 || !self.child_blockers(pos, memo).is_empty() {
            NodeKind::Leaf
        } else if self.sections[&pos].1 {
            NodeKind::Refinable
        } else {
            // Incomplete, but finer detail covers it all: never show its holes.
            NodeKind::Descend
        }
    }

    /// Recomputes dirty nodes; returns `(node index, kind)` of those that changed.
    fn recompute(&mut self) -> Vec<(u32, NodeKind)> {
        let dirty = std::mem::take(&mut self.dirty);
        let mut out = Vec::new();
        let mut memo = PosMap::default();
        for pos in dirty {
            let kind = self.kind(pos, &mut memo);
            if let Some(node) = self.nodes.get_mut(&pos)
                && node.kind != Some(kind)
            {
                node.kind = Some(kind);
                out.push((node.index, kind));
            }
        }
        out.sort_unstable_by_key(|&(i, _)| i);
        out
    }
}

// ------------------------------------------------------------------------------------ records

/// One section record: `x, y, z`; `level | aabb_min << 8` (6 bits per axis); `aabb_max`; first
/// quad; own node and up to four ancestor nodes; opaque counts per face (16 bits each, two per
/// word); translucent count.
pub fn section_record(section: &BuiltSection, first_quad: u32, chain: [u32; 5]) -> [u32; 15] {
    let aabb = |v: [u8; 3]| {
        u32::from(v[0].min(32)) | (u32::from(v[1].min(32)) << 6) | (u32::from(v[2].min(32)) << 12)
    };
    let c = section.counts.map(|c| c.min(0xFFFF));
    [
        section.pos[0] as u32,
        section.pos[1] as u32,
        section.pos[2] as u32,
        u32::from(section.level) | (aabb(section.aabb_min) << 8),
        aabb(section.aabb_max),
        first_quad,
        chain[0],
        chain[1],
        chain[2],
        chain[3],
        chain[4],
        c[0] | (c[1] << 16),
        c[2] | (c[3] << 16),
        c[4] | (c[5] << 16),
        section.counts[6],
    ]
}

const FREE_RECORD: [u32; 15] = {
    let mut r = [0u32; 15];
    r[3] = FREE_LEVEL;
    r
};

fn words(w: &[u32]) -> &[u8] {
    bytemuck::cast_slice(w)
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    pos: OctreeSectionPos,
    complete: bool,
    first_block: u32,
    blocks: u32,
    quads: u32,
}

/// Slots, geometry blocks and the hierarchy: everything but the GPU buffers.
struct ArenaCore {
    alloc: BlockAllocator,
    slots: Vec<Option<Slot>>,
    free_slots: BTreeSet<u32>,
    max_sections: u32,
    live: usize,
    used_quads: u64,
    tree: Hierarchy,
}

impl ArenaCore {
    fn new(config: ArenaConfig) -> Self {
        Self {
            alloc: BlockAllocator::new(blocks_for(config.geometry_quads)),
            slots: Vec::new(),
            free_slots: BTreeSet::new(),
            max_sections: config.sections,
            live: 0,
            used_quads: 0,
            tree: Hierarchy::default(),
        }
    }

    fn grow(&mut self, config: ArenaConfig) {
        self.alloc.grow(blocks_for(config.geometry_quads));
        self.max_sections = self.max_sections.max(config.sections);
    }

    /// Reserves a slot and blocks for `section`, replacing `old`; returns `(slot, first block)`.
    fn place(&mut self, old: Option<u32>, section: &BuiltSection) -> Result<(u32, u32), ArenaError> {
        if section.is_empty() {
            return Err(ArenaError::EmptySection);
        }
        if let Some(o) = old
            && self.slots.get(o as usize).is_none_or(Option::is_none)
        {
            return Err(ArenaError::UnknownSection(o));
        }
        let blocks = blocks_for(section.quads.len() as u64);
        let slot = match old {
            Some(o) => o,
            None => match self.free_slots.first().copied() {
                Some(s) => s,
                None if (self.slots.len() as u32) < self.max_sections => self.slots.len() as u32,
                None => return Err(ArenaError::SectionsFull),
            },
        };
        let first = self.alloc.alloc(blocks).ok_or(ArenaError::GeometryFull)?;
        if let Some(o) = old {
            self.release(o);
        }
        self.free_slots.remove(&slot);
        if slot as usize >= self.slots.len() {
            self.slots.resize(slot as usize + 1, None);
        }
        let pos = section.octree_pos();
        self.slots[slot as usize] = Some(Slot {
            pos,
            complete: section.complete,
            first_block: first,
            blocks,
            quads: section.quads.len() as u32,
        });
        self.live += 1;
        self.used_quads += section.quads.len() as u64;
        self.tree.add_section(pos, slot, section.complete);
        Ok((slot, first))
    }

    /// Frees `slot`'s blocks and hierarchy entry; the slot id becomes reusable.
    fn release(&mut self, slot: u32) -> Option<Slot> {
        let s = self.slots.get_mut(slot as usize)?.take()?;
        self.alloc.free(s.first_block, s.blocks);
        self.live -= 1;
        self.used_quads -= u64::from(s.quads);
        self.tree.remove_section(s.pos, slot);
        self.free_slots.insert(slot);
        while self.slots.last().is_some_and(Option::is_none) {
            self.slots.pop();
            self.free_slots.remove(&(self.slots.len() as u32));
        }
        Some(s)
    }

    fn high_water(&self) -> u32 {
        self.slots.len() as u32
    }
}

fn blocks_for(quads: u64) -> u32 {
    quads.div_ceil(u64::from(BLOCK_QUADS)).min(u64::from(u32::MAX)) as u32
}

// ------------------------------------------------------------------------------------ arena

pub struct GpuArena {
    config: ArenaConfig,
    bufs: ArenaBuffers,
    core: ArenaCore,
    /// Slots freed since the last flush whose GPU records still describe the old section.
    pending_free: BTreeSet<u32>,
    /// Node kinds not yet written (`index -> kind`).
    pending_nodes: BTreeMap<u32, NodeKind>,
    published: bool,
}

fn create_buffers(host: &dyn ClientHost, config: ArenaConfig) -> Result<ArenaBuffers, ArenaError> {
    let sizes = config.bytes();
    let mut made: Vec<StorageBufferRef> = Vec::with_capacity(BUFS);
    for i in 0..BUFS {
        let mut desc = StorageBufferDescriptor::new(sizes[i]).indirect(INDIRECT[i]);
        if KEEP[i] {
            desc = desc.copy_src();
        }
        match host.create_storage_buffer(&desc) {
            Ok(b) => made.push(b),
            Err(e) => {
                for b in made {
                    let _ = b.release(host);
                }
                return Err(e.into());
            }
        }
    }
    let all: [StorageBufferRef; BUFS] = made.try_into().expect("BUFS buffers");
    Ok(ArenaBuffers::from_all(all, sizes))
}

impl GpuArena {
    pub fn new(host: &mut dyn ClientHost, config: ArenaConfig) -> Result<Self, ArenaError> {
        let mut config = config;
        let bufs = loop {
            match create_buffers(&*host, config) {
                Ok(b) => break b,
                // Only a size refusal is worth retrying smaller.
                Err(
                    e @ ArenaError::Buffer(
                        BufferError::ExceedsDeviceLimit
                        | BufferError::ExceedsBindingLimit
                        | BufferError::OutOfRange,
                    ),
                ) => match config.halved() {
                    Some(c) => config = c,
                    None => return Err(e),
                },
                Err(e) => return Err(e),
            }
        };
        let arena = Self {
            config,
            bufs,
            core: ArenaCore::new(config),
            pending_free: BTreeSet::new(),
            pending_nodes: BTreeMap::new(),
            published: false,
        };
        // Every record starts free: the selection pass reads slots up to the high-water only, but
        // zeroed control words keep the first frame's draws empty.
        arena.bufs.ctrl.write_range(&*host, 0, &[0; CTRL_BYTES as usize])?;
        Ok(arena)
    }

    pub fn release(self, host: &mut dyn ClientHost) {
        for b in self.bufs.all() {
            let _ = b.release(&*host);
        }
    }

    pub fn config(&self) -> ArenaConfig {
        self.config
    }

    pub(crate) fn buffers(&self) -> &ArenaBuffers {
        &self.bufs
    }

    /// Enlarges every buffer `config` makes bigger, copying the kept contents on the GPU; ids,
    /// quad offsets and node indices stay valid.
    pub fn grow(&mut self, host: &mut dyn ClientHost, config: ArenaConfig) -> Result<(), ArenaError> {
        let config = ArenaConfig {
            geometry_quads: config.geometry_quads.max(self.config.geometry_quads),
            sections: config.sections.max(self.config.sections),
            nodes: config.nodes.max(self.config.nodes),
            models: config.models.max(self.config.models),
        };
        if config == self.config {
            return Ok(());
        }
        let limits = host.render_capabilities().limits;
        let sizes = config.bytes();
        if sizes.iter().any(|&s| s > limits.max_storage_buffer_binding_size.max(1)) {
            return Err(ArenaError::Buffer(BufferError::ExceedsBindingLimit));
        }
        let old = self.bufs.all();
        let mut next = old;
        let mut made = Vec::new();
        let mut result = Ok(());
        for i in 0..BUFS {
            if sizes[i] == self.bufs.sizes[i] {
                continue;
            }
            let mut desc = StorageBufferDescriptor::new(sizes[i]).indirect(INDIRECT[i]);
            if KEEP[i] {
                desc = desc.copy_src();
            }
            let step = host.create_storage_buffer(&desc).and_then(|b| {
                made.push(b);
                if KEEP[i] {
                    b.copy_from(&*host, old[i], 0, 0, self.bufs.sizes[i])?;
                }
                Ok(b)
            });
            match step {
                Ok(b) => next[i] = b,
                Err(e) => {
                    result = Err(ArenaError::from(e));
                    break;
                }
            }
        }
        if let Err(e) = result {
            for b in made {
                let _ = b.release(&*host);
            }
            return Err(e);
        }
        for i in 0..BUFS {
            if next[i] != old[i] {
                let _ = old[i].release(&*host);
            }
        }
        self.bufs = ArenaBuffers::from_all(next, sizes);
        self.config = config;
        self.core.grow(config);
        // New node and record space holds garbage until written: rewrite on the next flush.
        self.published = false;
        Ok(())
    }

    /// Whether one more upload surely fits the node buffer: a section adds at most its own node
    /// and its ancestors'. Callers that cannot grow the arena stop before `flush` hits
    /// `NodesFull` (which unpublishes the arena: nothing drawn until it grows).
    pub fn node_room_for_one(&self) -> bool {
        self.core.tree.node_count() + u32::from(MAX_OCTREE_DETAIL) + 1 <= self.config.nodes
    }

    pub fn max_models(&self) -> u64 {
        u64::from(self.config.models)
    }

    pub fn upload_replace(
        &mut self,
        host: &dyn ClientHost,
        old_id: Option<u32>,
        section: &BuiltSection,
    ) -> Result<u32, ArenaError> {
        let (slot, first) = self.core.place(old_id, section)?;
        self.pending_free.remove(&slot);
        let first_quad = first * BLOCK_QUADS;
        let chain = self.core.tree.chain(section.octree_pos());
        let record = section_record(section, first_quad, chain);
        let owners = vec![slot; blocks_for(section.quads.len() as u64) as usize];
        let written = self
            .bufs
            .quads
            .write_range(host, u64::from(first_quad) * QUAD_BYTES, bytemuck::cast_slice(&section.quads))
            .and_then(|()| self.bufs.owners.write_range(host, u64::from(first) * 4, words(&owners)))
            .and_then(|()| {
                self.bufs
                    .sections
                    .write_range(host, u64::from(slot) * SECTION_WORDS * 4, words(&record))
            });
        if let Err(e) = written {
            // The slot now holds nothing drawable: free it and refuse.
            self.core.release(slot);
            self.pending_free.insert(slot);
            self.published = false;
            return Err(e.into());
        }
        Ok(slot)
    }

    pub fn remove(&mut self, id: u32) -> Result<(), ArenaError> {
        self.core.release(id).ok_or(ArenaError::UnknownSection(id))?;
        self.pending_free.insert(id);
        Ok(())
    }

    pub fn flush(
        &mut self,
        host: &dyn ClientHost,
        dimension: Option<&str>,
        y_bounds: Option<(i32, i32)>,
    ) -> Result<(), ArenaError> {
        if !self.published {
            // After growth or a failed write every node is rewritten.
            for node in self.core.tree.nodes.values_mut() {
                node.kind = None;
            }
            let all: Vec<_> = self.core.tree.nodes.keys().copied().collect();
            self.core.tree.dirty.extend(all);
        }
        self.core.tree.set_view(dimension, y_bounds);
        for (index, kind) in self.core.tree.recompute() {
            self.pending_nodes.insert(index, kind);
        }
        if self.core.tree.node_count() > self.config.nodes {
            self.published = false;
            return Err(ArenaError::NodesFull);
        }
        let result = self.write_pending(host);
        self.published = result.is_ok();
        result
    }

    fn write_pending(&mut self, host: &dyn ClientHost) -> Result<(), ArenaError> {
        let high = self.core.high_water();
        // Freed slots at or past the high-water are never read.
        let frees: Vec<u32> = self.pending_free.iter().copied().filter(|&s| s < high).collect();
        for s in frees {
            self.bufs
                .sections
                .write_range(host, u64::from(s) * SECTION_WORDS * 4, words(&FREE_RECORD))?;
            self.pending_free.remove(&s);
        }
        self.pending_free.clear();
        // Contiguous runs of node indices in one write each.
        let pending: Vec<(u32, NodeKind)> = self.pending_nodes.iter().map(|(&i, &k)| (i, k)).collect();
        let mut i = 0;
        while i < pending.len() {
            let start = pending[i].0;
            let mut run = vec![pending[i].1 as u32];
            while i + run.len() < pending.len() && pending[i + run.len()].0 == start + run.len() as u32 {
                run.push(pending[i + run.len()].1 as u32);
            }
            self.bufs.nodes.write_range(host, u64::from(start) * 4, words(&run))?;
            for k in 0..run.len() as u32 {
                self.pending_nodes.remove(&(start + k));
            }
            i += run.len();
        }
        Ok(())
    }

    pub fn write_models(
        &self,
        host: &mut dyn ClientHost,
        first_model: u32,
        words_in: &[u32],
    ) -> Result<(), ArenaError> {
        if words_in.is_empty() {
            return Ok(());
        }
        Ok(self.bufs.models.write_range(
            &*host,
            u64::from(first_model) * MODEL_WORDS * 4,
            words(words_in),
        )?)
    }

    pub fn write_biome_tints(
        &self,
        host: &mut dyn ClientHost,
        first: u32,
        words_in: &[u32],
    ) -> Result<(), ArenaError> {
        if words_in.is_empty() {
            return Ok(());
        }
        Ok(self
            .bufs
            .tints
            .write_range(&*host, u64::from(first) * 12, words(words_in))?)
    }

    pub fn section_high_water(&self) -> u32 {
        self.core.high_water()
    }

    pub fn live_sections(&self) -> usize {
        self.core.live
    }

    pub fn used_geometry_bytes(&self) -> u64 {
        self.core.used_quads * QUAD_BYTES
    }

    pub(crate) fn is_published(&self) -> bool {
        self.published
    }

    pub(crate) fn mark_empty(&mut self, dimension: String, pos: OctreeSectionPos) {
        self.core.tree.mark_empty(dimension, pos);
    }

    pub(crate) fn forget_empty(&mut self, dimension: &str, pos: OctreeSectionPos) {
        self.core.tree.forget_empty(dimension, pos);
    }

    pub(crate) fn clear_dimension_coverage(&mut self, dimension: Option<&str>) {
        self.core.tree.clear_coverage(dimension);
    }

    pub(crate) fn resident_columns(&self) -> Vec<(u8, i32, i32)> {
        let mut v: Vec<_> = self
            .core
            .slots
            .iter()
            .flatten()
            .map(|s| (s.pos.detail, s.pos.x, s.pos.z))
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    pub(crate) fn handoff_blockers(
        &self,
        dimension: &str,
        y_bounds: Option<(i32, i32)>,
        cam: [f64; 3],
        radius: f64,
    ) -> Vec<(OctreeSectionPos, Vec<(OctreeSectionPos, bool)>)> {
        let tree = &self.core.tree;
        if tree.dim.as_deref() != Some(dimension) {
            return Vec::new();
        }
        let view = Hierarchy {
            y_bounds: y_bounds.or(tree.y_bounds),
            ..Hierarchy::default()
        };
        let mut memo = PosMap::default();
        let mut out: Vec<_> = tree
            .sections
            .keys()
            .filter(|p| p.detail >= 1 && view.in_bounds(**p))
            .filter(|p| horizontal_distance(**p, cam) <= radius)
            .filter_map(|&p| {
                let b = tree.child_blockers(p, &mut memo);
                (!b.is_empty()).then_some((p, b))
            })
            .collect();
        out.sort_unstable_by_key(|(p, _)| *p);
        out
    }
}

fn horizontal_distance(pos: OctreeSectionPos, cam: [f64; 3]) -> f64 {
    let o = pos.block_origin();
    let span = f64::from(pos.block_span());
    let axis = |c: f64, lo: i32| (f64::from(lo) - c).max(c - (f64::from(lo) + span)).max(0.0);
    let (dx, dz) = (axis(cam[0], o[0]), axis(cam[2], o[2]));
    (dx * dx + dz * dz).sqrt()
}

// ------------------------------------------------------------------------------------ selection

/// CPU reference of the selection metric in `lod_select.csh`: whether the node at `pos` wants
/// its children's finer detail, from its box's distance to the camera and the split distance of
/// its detail (`split[d - 1]`, `DhConfig::detail_split_distance_blocks_with_vanilla`).
pub fn wants_refine(pos: OctreeSectionPos, cam: [f64; 3], split: [f32; 4]) -> bool {
    if pos.detail == 0 {
        return false;
    }
    let o = pos.block_origin();
    let span = f64::from(pos.block_span());
    let d2: f64 = (0..3)
        .map(|i| {
            let lo = f64::from(o[i]);
            let d = (lo - cam[i]).max(cam[i] - (lo + span)).max(0.0);
            d * d
        })
        .sum();
    let s = f64::from(split[usize::from(pos.detail.min(4)) - 1]);
    d2 < s * s
}

/// CPU reference of the per-section draw decision: drawn when every ancestor refines (absent
/// ancestors always do) and the section itself does not. A leaf (some child missing) refines
/// too where the metric asks for finer detail: its children draw where they exist and the far
/// ring shows through the rest, instead of the leaf's coarse voxels right by the camera.
pub fn section_drawn(
    pos: OctreeSectionPos,
    kind_of: &dyn Fn(OctreeSectionPos) -> NodeKind,
    cam: [f64; 3],
    split: [f32; 4],
) -> bool {
    for a in ancestors(pos) {
        match kind_of(a) {
            NodeKind::Hidden => return false,
            NodeKind::Leaf | NodeKind::Refinable if !wants_refine(a, cam, split) => return false,
            _ => {}
        }
    }
    match kind_of(pos) {
        NodeKind::Hidden => false,
        NodeKind::Refinable | NodeKind::Leaf => !wants_refine(pos, cam, split),
        NodeKind::Descend => true,
    }
}

/// CPU reference of the translucent sort key: bucket of the distance from the camera to the
/// section's box, far sections first (smaller key).
pub fn translucent_sort_key(dist_blocks: f32) -> u32 {
    let b = (dist_blocks.max(0.0) / 4.0) as u32;
    (SORT_BUCKETS - 1) - b.min(SORT_BUCKETS - 1)
}

#[cfg(test)]
pub(crate) struct TestTree {
    tree: Hierarchy,
    nodes: PosMap<TestNode>,
}

#[cfg(test)]
pub(crate) struct TestNode {
    pub has_section: bool,
    pub children: Vec<OctreeSectionPos>,
}

#[cfg(test)]
impl TestTree {
    pub fn node(&self, pos: OctreeSectionPos) -> Option<&TestNode> {
        self.nodes.get(&pos)
    }

    pub fn kind(&self, pos: OctreeSectionPos) -> NodeKind {
        self.tree.kind(pos, &mut PosMap::default())
    }
}

/// The hierarchy `flush` would build from these sections, in upload order (a later build of a
/// position replaces the earlier one; an empty build retires it and, when complete, records it
/// empty).
#[cfg(test)]
pub(crate) fn test_node_tree(sections: &[BuiltSection], y_bounds: Option<(i32, i32)>) -> TestTree {
    let mut tree = Hierarchy::default();
    tree.set_view(Some("test"), y_bounds);
    let mut slots: PosMap<u32> = PosMap::default();
    for (i, s) in sections.iter().enumerate() {
        let pos = s.octree_pos();
        if !tree.in_bounds(pos) {
            continue;
        }
        if let Some(old) = slots.remove(&pos) {
            tree.remove_section(pos, old);
        }
        if s.is_empty() {
            if s.complete {
                tree.mark_empty("test".into(), pos);
            } else {
                tree.forget_empty("test", pos);
            }
        } else {
            tree.forget_empty("test", pos);
            tree.add_section(pos, i as u32, s.complete);
            slots.insert(pos, i as u32);
        }
    }
    tree.recompute();
    let mut memo = PosMap::default();
    let nodes = tree
        .nodes
        .keys()
        .map(|&pos| {
            // Only a node that hands off (or has nothing of its own) reaches its children.
            let reaches = matches!(tree.kind(pos, &mut memo), NodeKind::Refinable | NodeKind::Descend);
            let children = pos
                .children()
                .into_iter()
                .flatten()
                .filter(|c| reaches && tree.nodes.contains_key(c))
                .collect();
            (
                pos,
                TestNode {
                    has_section: tree.sections.contains_key(&pos),
                    children,
                },
            )
        })
        .collect();
    TestTree { tree, nodes }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn built(pos: OctreeSectionPos, quads: usize, complete: bool) -> BuiltSection {
        let mut s = BuiltSection::empty(pos, complete);
        s.quads = vec![PackedQuad::new(0, 0, 0, 0, 1, 1, 1, 0, 15, 0); quads];
        s.counts[0] = quads as u32;
        s
    }

    fn core(geometry: u64, sections: u32) -> ArenaCore {
        ArenaCore::new(ArenaConfig {
            geometry_quads: geometry,
            sections,
            nodes: 64,
            models: 16,
        })
    }

    #[test]
    fn allocator_allocs_frees_coalesces_and_grows() {
        let mut a = BlockAllocator::new(10);
        let x = a.alloc(4).unwrap();
        let y = a.alloc(4).unwrap();
        assert_ne!(x, y);
        assert_eq!(a.alloc(4), None);
        a.free(x, 4);
        assert_eq!(a.alloc(3), Some(x)); // reuse
        a.free(x, 3);
        a.free(y, 4);
        assert_eq!(a.by_start.len(), 1, "coalesced back into one range");
        assert_eq!(a.largest_free(), 10);
        a.alloc(10).unwrap();
        a.grow(16);
        assert_eq!(a.alloc(6), Some(10));
    }

    #[test]
    fn exhaustion_reports_the_capacity_that_ran_out() {
        let mut c = core(u64::from(BLOCK_QUADS) * 4, 2);
        let p = |x| OctreeSectionPos::new(0, x, 0, 0);
        assert_eq!(c.place(None, &BuiltSection::empty(p(0), true)), Err(ArenaError::EmptySection));
        assert!(c.place(None, &built(p(0), 64, true)).is_ok());
        assert_eq!(c.place(None, &built(p(1), 64 * 4, true)), Err(ArenaError::GeometryFull));
        assert!(c.place(None, &built(p(1), 64, true)).is_ok());
        assert_eq!(c.place(None, &built(p(2), 1, true)), Err(ArenaError::SectionsFull));
        assert_eq!(c.place(Some(9), &built(p(2), 1, true)), Err(ArenaError::UnknownSection(9)));
        let mut cfg = ArenaConfig::default();
        let before = cfg;
        assert!(cfg.grow_for_error(&ArenaError::SectionsFull));
        assert_eq!((cfg.sections, cfg.geometry_quads, cfg.nodes), (before.sections * 2, before.geometry_quads, before.nodes));
        assert!(cfg.grow_for_error(&ArenaError::GeometryFull));
        assert_eq!(cfg.geometry_quads, before.geometry_quads * 2);
        assert!(cfg.grow_for_error(&ArenaError::NodesFull));
        assert_eq!(cfg.nodes, before.nodes * 2);
        assert!(!cfg.grow_for_error(&ArenaError::EmptySection));
        assert!(cfg.grow_models_for(5000) && cfg.models >= 5000);
        assert!(!cfg.grow_models_for(10));
    }

    #[test]
    fn one_section_adds_at_most_the_nodes_node_room_for_one_reserves() {
        let mut c = core(u64::from(BLOCK_QUADS) * 4, 4);
        c.place(None, &built(OctreeSectionPos::new(0, -3, 1, 7), 1, true)).unwrap();
        assert_eq!(c.tree.node_count(), u32::from(MAX_OCTREE_DETAIL) + 1);
    }

    #[test]
    fn default_config_is_about_twenty_mib() {
        let mib = ArenaConfig::default().total_bytes() as f64 / (1 << 20) as f64;
        assert!((18.0..=22.0).contains(&mib), "{mib} MiB");
    }

    #[test]
    fn growth_keeps_ids_and_offsets() {
        let mut c = core(u64::from(BLOCK_QUADS) * 2, 1);
        let p = |x| OctreeSectionPos::new(0, x, 0, 0);
        let (a, fa) = c.place(None, &built(p(0), 100, true)).unwrap();
        assert_eq!(c.place(None, &built(p(1), 10, true)), Err(ArenaError::SectionsFull));
        c.grow(ArenaConfig {
            geometry_quads: u64::from(BLOCK_QUADS) * 8,
            sections: 4,
            nodes: 64,
            models: 16,
        });
        let (b, fb) = c.place(None, &built(p(1), 300, true)).unwrap();
        let s = c.slots[a as usize].unwrap();
        assert_eq!((s.first_block, s.pos), (fa, p(0)));
        assert!(fb >= 2 && b != a);
    }

    #[test]
    fn replace_keeps_old_on_failure_and_reuses_the_slot() {
        let mut c = core(u64::from(BLOCK_QUADS) * 3, 4);
        let p = OctreeSectionPos::new(0, 0, 0, 0);
        let (a, _) = c.place(None, &built(p, 64 * 2, true)).unwrap();
        // Two more blocks do not fit while the old two are held.
        assert_eq!(c.place(Some(a), &built(p, 64 * 2, true)), Err(ArenaError::GeometryFull));
        assert_eq!(c.slots[a as usize].unwrap().quads, 128);
        let (b, _) = c.place(Some(a), &built(p, 64, true)).unwrap();
        assert_eq!(a, b);
        assert_eq!((c.live, c.used_quads), (1, 64));
    }

    #[test]
    fn random_replace_and_remove_never_overlap_and_do_not_fragment() {
        let mut c = core(u64::from(BLOCK_QUADS) * 4096, 4096);
        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut next = move |n: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        let mut live: Vec<(OctreeSectionPos, u32)> = Vec::new();
        for step in 0..20_000 {
            let r = next(10);
            if r < 2 && !live.is_empty() {
                let (_, id) = live.swap_remove(next(live.len() as u64) as usize);
                c.release(id).unwrap();
            } else if r < 6 && !live.is_empty() {
                let i = next(live.len() as u64) as usize;
                let (pos, id) = live[i];
                if let Ok((n, _)) = c.place(Some(id), &built(pos, 1 + next(3000) as usize, true)) {
                    live[i] = (pos, n);
                }
            } else if live.len() < 1500 {
                let pos = OctreeSectionPos::new(0, step, 0, 0);
                if let Ok((n, _)) = c.place(None, &built(pos, 1 + next(3000) as usize, true)) {
                    live.push((pos, n));
                }
            }
            if step % 997 == 0 {
                let mut ranges: Vec<(u32, u32)> =
                    c.slots.iter().flatten().map(|s| (s.first_block, s.blocks)).collect();
                ranges.sort_unstable();
                for w in ranges.windows(2) {
                    assert!(w[0].0 + w[0].1 <= w[1].0, "overlap at step {step}");
                }
                let used: u64 = ranges.iter().map(|r| u64::from(r.1)).sum();
                assert_eq!(used + c.alloc.free_blocks(), u64::from(c.alloc.capacity));
                assert_eq!(c.live, live.len());
            }
        }
        // Freeing everything coalesces back into one range.
        for (_, id) in live {
            c.release(id).unwrap();
        }
        assert_eq!(c.alloc.by_start.len(), 1);
        assert_eq!((c.high_water(), c.live), (0, 0));
    }

    fn kids(p: OctreeSectionPos) -> [OctreeSectionPos; 8] {
        p.children().unwrap()
    }

    #[test]
    fn handoff_needs_every_child_resolved() {
        let parent = OctreeSectionPos::new(1, 0, 0, 0);
        let mut all: Vec<BuiltSection> = vec![built(parent, 1, true)];
        all.extend(kids(parent).map(|k| built(k, 1, true)));
        let t = test_node_tree(&all, None);
        assert_eq!(t.kind(parent), NodeKind::Refinable, "all children complete");

        let t = test_node_tree(&all[..8], None);
        assert_eq!(t.kind(parent), NodeKind::Leaf, "one child missing");

        let mut incomplete = all.clone();
        incomplete[3].complete = false;
        let t = test_node_tree(&incomplete, None);
        assert_eq!(t.kind(parent), NodeKind::Leaf, "one child incomplete");

        let mut empties = vec![built(parent, 1, true), built(kids(parent)[0], 1, true)];
        empties.extend(kids(parent)[1..].iter().map(|&k| BuiltSection::empty(k, true)));
        let t = test_node_tree(&empties, None);
        assert_eq!(t.kind(parent), NodeKind::Refinable, "children complete-empty");
        assert_eq!(t.node(parent).unwrap().children, vec![kids(parent)[0]]);

        // Children above the build height count as resolved; the ones inside must still be there.
        let top = OctreeSectionPos::new(1, 0, 1, 0);
        let mut low = vec![built(top, 1, true)];
        low.extend(kids(top)[..4].iter().map(|&k| built(k, 1, true)));
        let t = test_node_tree(&low, Some((0, 96)));
        assert_eq!(t.kind(top), NodeKind::Refinable);
        assert!(test_node_tree(&low, Some((0, 128))).kind(top) == NodeKind::Leaf);
        assert!(test_node_tree(&low, Some((200, 300))).node(top).is_none());
    }

    #[test]
    fn selection_is_finer_near_and_coarser_far_and_never_overlaps() {
        let split = [128.0, 256.0, 512.0, 1024.0];
        let root = OctreeSectionPos::new(4, 0, 0, 0);
        // A full hierarchy: every node uploaded and complete.
        let mut all = Vec::new();
        let mut stack = vec![root];
        while let Some(p) = stack.pop() {
            all.push(p);
            if p.detail > 0 {
                stack.extend(kids(p));
            }
        }
        let sections: Vec<BuiltSection> = all.iter().map(|&p| built(p, 1, true)).collect();
        let t = test_node_tree(&sections, None);
        let kind = |p| t.kind(p);
        let cam = [5.0, 5.0, 5.0];
        let drawn: Vec<_> = all.iter().copied().filter(|&p| section_drawn(p, &kind, cam, split)).collect();
        // The camera's own column draws detail 0; far corners stay coarse.
        assert!(drawn.contains(&OctreeSectionPos::new(0, 0, 0, 0)));
        assert!(drawn.iter().any(|p| p.detail >= 2));
        // Every drawn box is disjoint and together they tile the root exactly once.
        let volume: i64 = drawn.iter().map(|p| i64::from(p.block_span()).pow(3)).sum();
        assert_eq!(volume, i64::from(root.block_span()).pow(3));
        for &a in &drawn {
            for p in ancestors(a) {
                assert!(!drawn.contains(&p), "{a:?} drawn with its ancestor {p:?}");
            }
        }
        // Remove one fine child by the camera: its parent (a leaf now) still refines there, so
        // the siblings draw and the far ring shows through the missing one; never the parent
        // together with a child.
        let missing = OctreeSectionPos::new(0, 0, 0, 0);
        let partial: Vec<BuiltSection> =
            all.iter().filter(|&&p| p != missing).map(|&p| built(p, 1, true)).collect();
        let t = test_node_tree(&partial, None);
        let kind = |p| t.kind(p);
        let drawn: Vec<_> = all.iter().copied().filter(|&p| section_drawn(p, &kind, cam, split)).collect();
        let parent = missing.parent().unwrap();
        assert!(!drawn.contains(&parent));
        assert!(kids(parent).iter().filter(|&&k| k != missing).all(|k| drawn.contains(k)));
        // Far from the camera, where the metric keeps the parent, a missing child makes it draw.
        let far_cam = [5000.0, 5.0, 5000.0];
        let far: Vec<_> = all.iter().copied().filter(|&p| section_drawn(p, &kind, far_cam, split)).collect();
        assert!(!kids(parent).iter().any(|k| far.contains(k)));
    }

    #[test]
    fn refine_metric_is_monotone_in_distance_and_detail() {
        let split = [100.0, 200.0, 400.0, 800.0];
        let near = OctreeSectionPos::new(2, 0, 0, 0);
        let far = OctreeSectionPos::new(2, 10, 0, 0);
        assert!(wants_refine(near, [10.0, 10.0, 10.0], split));
        assert!(!wants_refine(far, [10.0, 10.0, 10.0], split));
        assert!(!wants_refine(OctreeSectionPos::new(0, 0, 0, 0), [0.0; 3], split));
        // A child never wants refinement where its parent does not.
        for x in -20..20 {
            let cam = [f64::from(x) * 37.0, 70.0, 11.0];
            for p in [OctreeSectionPos::new(3, 1, 0, 0), OctreeSectionPos::new(4, -1, 0, 0)] {
                if !wants_refine(p, cam, split) {
                    assert!(kids(p).iter().all(|&k| !wants_refine(k, cam, split)));
                }
            }
        }
    }

    #[test]
    fn translucent_key_orders_far_before_near() {
        let mut last = 0;
        for d in (0..20_000).step_by(7) {
            let k = translucent_sort_key(d as f32);
            assert!(k <= last || d == 0, "{d}");
            last = k;
        }
        assert!(translucent_sort_key(10.0) > translucent_sort_key(500.0));
        assert_eq!(translucent_sort_key(1e9), 0);
    }

    #[test]
    fn record_packs_counts_and_bounds() {
        let mut s = built(OctreeSectionPos::new(3, -5, 2, 7), 10, true);
        s.counts = [1, 2, 3, 4, 5, 6, 70_000];
        s.aabb_min = [1, 2, 3];
        s.aabb_max = [32, 31, 30];
        let r = section_record(&s, 640, [1, 2, 3, NO_NODE, NO_NODE]);
        assert_eq!(r[0] as i32, -5);
        assert_eq!(r[3] & 0xFF, 3);
        assert_eq!((r[3] >> 8) & 63, 1);
        assert_eq!((r[4] >> 12) & 63, 30);
        assert_eq!((r[5], r[6], r[9]), (640, 1, NO_NODE));
        assert_eq!((r[11] & 0xFFFF, r[13] >> 16, r[14]), (1, 6, 70_000));
    }

    #[test]
    fn from_mesh_groups_opaque_quads_by_face() {
        let mut q = SectionQuads::default();
        q.opaque = vec![
            PackedQuad::new(0, 0, 0, 3, 1, 1, 1, 0, 0, 0),
            PackedQuad::new(1, 0, 0, 0, 1, 1, 1, 0, 0, 0),
            PackedQuad::new(2, 0, 0, 3, 1, 1, 1, 0, 0, 0),
        ];
        q.translucent = vec![PackedQuad::new(3, 0, 0, 1, 1, 1, 2, 0, 0, 0)];
        let b = BuiltSection::from_mesh(&q, true);
        assert_eq!(b.counts, [1, 0, 0, 2, 0, 0, 1]);
        assert_eq!(b.quads.iter().map(|q| q.face()).collect::<Vec<_>>(), [0, 3, 3, 1]);
        assert_eq!(b.quads[1].x(), 0, "stable within a face");
    }
}
