//! Voxy-style 32³ voxel octree sections for Distant Sunrises.
//!
//! Replaces the single-heightmap `LodColumn` pillar assumption with true 3D voxel sections so
//! tree canopies keep their air gaps and trunks, and overhangs, arches, bridges, caves and water
//! over underwater terrain survive at every detail level.
//!
//! Upstream anchors (`/box/shared/references/voxy`, `me.cortex.voxy.common.world`):
//! - `WorldSection`: a 32×32×32 region (`SECTION_VOLUME = 32*32*32`), data index
//!   `(y << 10) | (z << 5) | x`.
//! - `WorldEngine.MAX_LOD_LAYER = 4` (detail levels `0..=4`) and `getWorldSectionId`
//!   (`lvl << 60 | (y & 0xFF) << 52 | (z & 0xFFFFFF) << 28 | (x & 0xFFFFFF) << 4`).
//! - `other.Mapper`: a voxel is one `long`: block id in 20 bits at bit 27, biome id in 9 bits at
//!   bit 47, light byte in 8 bits at bit 56 (`block_light << 4 | sky_light`). Block id 0 is air.
//! - `other.Mipper.mip` + `voxelization.WorldVoxilizedSectionMipper`: each parent voxel is chosen
//!   from its 2×2×2 children by highest block-state opacity (leaves count as 15), ties going to the
//!   child with the highest `x<<2 | y<<1 | z`; all-air children average their light.
//! - `client.core.rendering.building.RenderDataFactory`: the six neighbour face slices
//!   (`neighboringFaces`) used to cull faces across section borders.

use crate::lod::{EMPTY_Y, LodColumn, LodSection, MAX_DETAIL as LOD_MAX_DETAIL, SECTION_SIZE};
use std::collections::HashMap;

/// Voxels along one edge of a section (`WorldSection`: 32).
pub const SECTION_EDGE: usize = 32;
/// Voxels per section (`WorldSection.SECTION_VOLUME`).
pub const SECTION_VOLUME: usize = SECTION_EDGE * SECTION_EDGE * SECTION_EDGE;
/// Highest octree detail level (`WorldEngine.MAX_LOD_LAYER`).
pub const MAX_OCTREE_DETAIL: u8 = 4;

/// Mapper bit layout (`Mapper.getBlockId/getBiomeId/getLightId`).
const BLOCK_SHIFT: u32 = 27;
const BLOCK_MASK: u64 = (1 << 20) - 1;
const BIOME_SHIFT: u32 = 47;
const BIOME_MASK: u64 = 0x1FF;
const LIGHT_SHIFT: u32 = 56;

/// Linear voxel index inside a section: `(y << 10) | (z << 5) | x`.
#[inline]
pub const fn voxel_index(x: usize, y: usize, z: usize) -> usize {
    (y << 10) | (z << 5) | x
}

/// Face direction ids follow Voxy's `face = (axis << 1) | side` with axis `0=Y, 1=Z, 2=X` and
/// side `1` positive (`RenderDataFactory.Mesher.emitQuad`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Face {
    NegY = 0,
    PosY = 1,
    NegZ = 2,
    PosZ = 3,
    NegX = 4,
    PosX = 5,
}

impl Face {
    pub const ALL: [Face; 6] = [
        Face::NegY,
        Face::PosY,
        Face::NegZ,
        Face::PosZ,
        Face::NegX,
        Face::PosX,
    ];

    #[inline]
    pub const fn id(self) -> u8 {
        self as u8
    }

    pub const fn from_id(id: u8) -> Option<Face> {
        match id {
            0 => Some(Face::NegY),
            1 => Some(Face::PosY),
            2 => Some(Face::NegZ),
            3 => Some(Face::PosZ),
            4 => Some(Face::NegX),
            5 => Some(Face::PosX),
            _ => None,
        }
    }

    /// Axis index: `0 = Y`, `1 = Z`, `2 = X`.
    #[inline]
    pub const fn axis(self) -> u8 {
        (self as u8) >> 1
    }

    /// World axis index the face is perpendicular to: `0 = X`, `1 = Y`, `2 = Z`.
    #[inline]
    pub const fn world_axis(self) -> usize {
        match self.axis() {
            0 => 1,
            1 => 2,
            _ => 0,
        }
    }

    #[inline]
    pub const fn is_positive(self) -> bool {
        (self as u8) & 1 == 1
    }

    #[inline]
    pub const fn opposite(self) -> Face {
        match self {
            Face::NegY => Face::PosY,
            Face::PosY => Face::NegY,
            Face::NegZ => Face::PosZ,
            Face::PosZ => Face::NegZ,
            Face::NegX => Face::PosX,
            Face::PosX => Face::NegX,
        }
    }

    /// Unit block offset `(dx, dy, dz)` of the neighbour this face looks at.
    #[inline]
    pub const fn offset(self) -> (i32, i32, i32) {
        match self {
            Face::NegY => (0, -1, 0),
            Face::PosY => (0, 1, 0),
            Face::NegZ => (0, 0, -1),
            Face::PosZ => (0, 0, 1),
            Face::NegX => (-1, 0, 0),
            Face::PosX => (1, 0, 0),
        }
    }
}

/// One voxel (`Mapper` long layout): block id (20 bits), biome id (9 bits), light byte
/// (`block_light << 4 | sky_light`). Block id `0` is air; air still carries light.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Voxel(pub u64);

impl Voxel {
    pub const AIR: Voxel = Voxel(0);

    /// Build a voxel; out-of-range ids and light are masked to the Mapper field widths.
    #[inline]
    pub const fn new(block_id: u32, biome_id: u16, sky_light: u8, block_light: u8) -> Voxel {
        let light = (((block_light & 0xF) as u64) << 4) | ((sky_light & 0xF) as u64);
        Voxel(
            ((block_id as u64 & BLOCK_MASK) << BLOCK_SHIFT)
                | ((biome_id as u64 & BIOME_MASK) << BIOME_SHIFT)
                | (light << LIGHT_SHIFT),
        )
    }

    /// Air carrying only light (`Mapper.airWithLight`).
    #[inline]
    pub const fn air_with_light(sky_light: u8, block_light: u8) -> Voxel {
        Voxel::new(0, 0, sky_light, block_light)
    }

    #[inline]
    pub const fn block_id(self) -> u32 {
        ((self.0 >> BLOCK_SHIFT) & BLOCK_MASK) as u32
    }

    #[inline]
    pub const fn biome_id(self) -> u16 {
        ((self.0 >> BIOME_SHIFT) & BIOME_MASK) as u16
    }

    /// Raw light byte (`Mapper.getLightId`): `block_light << 4 | sky_light`.
    #[inline]
    pub const fn light(self) -> u8 {
        (self.0 >> LIGHT_SHIFT) as u8
    }

    #[inline]
    pub const fn sky_light(self) -> u8 {
        self.light() & 0xF
    }

    #[inline]
    pub const fn block_light(self) -> u8 {
        self.light() >> 4
    }

    #[inline]
    pub const fn is_air(self) -> bool {
        self.block_id() == 0
    }

    #[inline]
    pub const fn with_light_byte(self, light: u8) -> Voxel {
        Voxel((self.0 & !(0xFFu64 << LIGHT_SHIFT)) | ((light as u64) << LIGHT_SHIFT))
    }
}

/// Section position: `detail` 0 = 1 block per voxel, each level doubles the voxel size. `x`, `y`,
/// `z` are section coordinates at that detail (`32 << detail` blocks per section).
/// FxHash-style hasher for small integer keys: the ingest store does several map operations per
/// voxel column write, where SipHash was a large share of the cost.
#[derive(Default, Clone, Copy)]
pub struct PosHasher(u64);

impl std::hash::Hasher for PosHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u8(&mut self, n: u8) {
        self.write_u64(u64::from(n));
    }
    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }
    fn write_i32(&mut self, n: i32) {
        self.write_u64(n as u32 as u64);
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

pub type PosBuild = std::hash::BuildHasherDefault<PosHasher>;
pub type PosMap<V> = std::collections::HashMap<OctreeSectionPos, V, PosBuild>;
pub type PosSet = std::collections::HashSet<OctreeSectionPos, PosBuild>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OctreeSectionPos {
    pub detail: u8,
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl OctreeSectionPos {
    pub const fn new(detail: u8, x: i32, y: i32, z: i32) -> Self {
        Self { detail, x, y, z }
    }

    /// Edge length of one voxel in blocks (`1 << detail`).
    pub const fn voxel_size(self) -> i32 {
        1 << self.detail
    }

    /// Edge length of the section in blocks (`32 << detail`).
    pub const fn block_span(self) -> i32 {
        (SECTION_EDGE as i32) << self.detail
    }

    /// World block of the section's minimum corner.
    pub const fn block_origin(self) -> [i32; 3] {
        let s = self.block_span();
        [self.x * s, self.y * s, self.z * s]
    }

    /// Parent at `detail + 1` (`None` past `MAX_OCTREE_DETAIL`).
    pub const fn parent(self) -> Option<Self> {
        if self.detail >= MAX_OCTREE_DETAIL {
            None
        } else {
            Some(Self::new(
                self.detail + 1,
                self.x >> 1,
                self.y >> 1,
                self.z >> 1,
            ))
        }
    }

    /// Eight children at `detail - 1`, indexed `cx | cz << 1 | cy << 2` (`child_index`).
    pub const fn children(self) -> Option<[Self; 8]> {
        if self.detail == 0 {
            return None;
        }
        let d = self.detail - 1;
        let (bx, by, bz) = (self.x << 1, self.y << 1, self.z << 1);
        Some([
            Self::new(d, bx, by, bz),
            Self::new(d, bx + 1, by, bz),
            Self::new(d, bx, by, bz + 1),
            Self::new(d, bx + 1, by, bz + 1),
            Self::new(d, bx, by + 1, bz),
            Self::new(d, bx + 1, by + 1, bz),
            Self::new(d, bx, by + 1, bz + 1),
            Self::new(d, bx + 1, by + 1, bz + 1),
        ])
    }

    /// Neighbour section across `face`.
    pub const fn neighbor(self, face: Face) -> Self {
        let (dx, dy, dz) = face.offset();
        Self::new(self.detail, self.x + dx, self.y + dy, self.z + dz)
    }

    /// Voxy's packed section id (`WorldEngine.getWorldSectionId`).
    pub const fn key(self) -> u64 {
        ((self.detail as u64 & 0xF) << 60)
            | ((self.y as u64 & 0xFF) << 52)
            | ((self.z as u64 & 0xFF_FFFF) << 28)
            | ((self.x as u64 & 0xFF_FFFF) << 4)
    }
}

/// Child slot of a parent section: `cx | cz << 1 | cy << 2`.
#[inline]
pub const fn child_index(cx: usize, cy: usize, cz: usize) -> usize {
    cx | (cz << 1) | (cy << 2)
}

/// Why compressed section data was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OctreeError {
    /// A run names a palette entry that does not exist.
    PaletteIndexOutOfRange,
    /// The runs do not cover exactly `SECTION_VOLUME` voxels.
    BadRunTotal,
    /// The palette is empty.
    EmptyPalette,
}

/// One run of identical voxels in x-fastest linear order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub palette_index: u16,
    /// 1..=32768 voxels.
    pub length: u16,
}

/// Compact run-length-encoded form of a section for storage and network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RleSection {
    pub pos: OctreeSectionPos,
    pub palette: Vec<Voxel>,
    pub runs: Vec<Run>,
}

/// Power-of-two bit-packed palette indices (`1`, `2`, `4`, `8`, or `16` bits per entry) over
/// `SECTION_VOLUME` (32,768) voxels. Entries never straddle a `u64` word boundary, so indexing is
/// pure bit-shifts and masks.
#[derive(Clone, Debug)]
struct PackedIndices {
    /// `log2(bits_per_entry)` in `0..=4` (1, 2, 4, 8, or 16 bits per entry).
    log2_bits: u8,
    words: Vec<u64>,
}

impl PackedIndices {
    /// Smallest `log2_bits` (`0..=4`) that can represent every index in `0..palette_len`.
    #[inline]
    fn log2_bits_for_palette(palette_len: usize) -> u8 {
        match palette_len {
            0..=2 => 0,    // 1 bit  ->  4 KiB
            3..=4 => 1,    // 2 bits ->  8 KiB
            5..=16 => 2,   // 4 bits -> 16 KiB
            17..=256 => 3, // 8 bits -> 32 KiB
            _ => 4,        // 16 bits -> 64 KiB
        }
    }

    #[inline]
    fn word_count(log2_bits: u8) -> usize {
        SECTION_VOLUME >> (6 - log2_bits)
    }

    fn zeros(log2_bits: u8) -> Self {
        Self {
            log2_bits,
            words: vec![0u64; Self::word_count(log2_bits)],
        }
    }

    #[inline]
    fn max_index(&self) -> u16 {
        let bits = 1u32 << self.log2_bits;
        ((1u32 << bits) - 1) as u16
    }

    #[inline]
    fn get(&self, idx: usize) -> u16 {
        let per_word_shift = 6 - self.log2_bits;
        let word = self.words[idx >> per_word_shift];
        let slot = idx & ((1usize << per_word_shift) - 1);
        let shift = slot << self.log2_bits;
        let mask = (1u64 << (1u32 << self.log2_bits)) - 1;
        ((word >> shift) & mask) as u16
    }

    #[inline]
    fn set(&mut self, idx: usize, val: u16) {
        if val > self.max_index() {
            let needed = Self::log2_bits_for_palette(val as usize + 1);
            self.widen_to(needed);
        }
        let per_word_shift = 6 - self.log2_bits;
        let slot = idx & ((1usize << per_word_shift) - 1);
        let shift = slot << self.log2_bits;
        let mask = (1u64 << (1u32 << self.log2_bits)) - 1;
        let w = &mut self.words[idx >> per_word_shift];
        *w = (*w & !(mask << shift)) | ((val as u64 & mask) << shift);
    }

    fn widen_to(&mut self, new_log2_bits: u8) {
        debug_assert!(new_log2_bits > self.log2_bits && new_log2_bits <= 4);
        let mut next = Self::zeros(new_log2_bits);
        for i in 0..SECTION_VOLUME {
            let v = self.get(i);
            if v != 0 {
                next.set(i, v);
            }
        }
        *self = next;
    }

    fn heap_bytes(&self) -> usize {
        self.words.capacity() * std::mem::size_of::<u64>()
    }
}

/// Palette size threshold above which `OctreeSection` switches from linear palette scan to a
/// `HashMap` lookup. Keeping `lookup` empty for small palettes saves ~1 KiB per section.
const LOOKUP_HASH_THRESHOLD: usize = 16;

/// A 32×32×32 paletted voxel section. Storage is `Uniform` (one palette entry, no index array)
/// until a second distinct voxel is written, then a power-of-two bit-packed `u64` array
/// (4/8/16/32/64 KiB depending on palette size).
#[derive(Clone, Debug)]
pub struct OctreeSection {
    pub pos: OctreeSectionPos,
    palette: Vec<Voxel>,
    /// Empty while `palette.len() <= LOOKUP_HASH_THRESHOLD` (linear scan over `palette`).
    lookup: HashMap<Voxel, u16>,
    /// `None` = every voxel is `palette[0]`.
    indices: Option<PackedIndices>,
    pub revision: u64,
}

impl OctreeSection {
    /// An all-air section.
    pub fn new(pos: OctreeSectionPos) -> Self {
        Self::filled(pos, Voxel::AIR)
    }

    /// A section where every voxel is `voxel`.
    pub fn filled(pos: OctreeSectionPos, voxel: Voxel) -> Self {
        Self {
            pos,
            palette: vec![voxel],
            lookup: HashMap::new(),
            indices: None,
            revision: 0,
        }
    }

    #[inline]
    fn in_range(x: usize, y: usize, z: usize) -> bool {
        x < SECTION_EDGE && y < SECTION_EDGE && z < SECTION_EDGE
    }

    /// Voxel at local `(x, y, z)`; out-of-range coordinates read as air.
    pub fn get(&self, x: usize, y: usize, z: usize) -> Voxel {
        if !Self::in_range(x, y, z) {
            return Voxel::AIR;
        }
        self.get_linear(voxel_index(x, y, z))
    }

    #[inline]
    fn get_linear(&self, idx: usize) -> Voxel {
        match &self.indices {
            None => self.palette[0],
            Some(ix) => self.palette[ix.get(idx) as usize],
        }
    }

    fn intern_voxel(&mut self, voxel: Voxel) -> u16 {
        if self.lookup.is_empty() {
            if let Some(pos) = self.palette.iter().position(|&v| v == voxel) {
                return pos as u16;
            }
        } else if let Some(&p) = self.lookup.get(&voxel) {
            return p;
        }
        // Overwrites leave unused entries behind; compacting at one section's volume
        // keeps the palette within the u16 index (at most 32768 live entries).
        if self.palette.len() > SECTION_VOLUME {
            self.compact();
            if self.lookup.is_empty() {
                if let Some(pos) = self.palette.iter().position(|&v| v == voxel) {
                    return pos as u16;
                }
            } else if let Some(&p) = self.lookup.get(&voxel) {
                return p;
            }
        }
        let p = self.palette.len() as u16;
        self.palette.push(voxel);
        if !self.lookup.is_empty() {
            self.lookup.insert(voxel, p);
        } else if self.palette.len() > LOOKUP_HASH_THRESHOLD {
            self.lookup = self
                .palette
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, i as u16))
                .collect();
        }
        p
    }

    /// Write a voxel. Returns `false` (and changes nothing) for out-of-range coordinates or an
    /// unchanged voxel.
    pub fn set(&mut self, x: usize, y: usize, z: usize, voxel: Voxel) -> bool {
        if !Self::in_range(x, y, z) {
            return false;
        }
        let idx = voxel_index(x, y, z);
        if self.get_linear(idx) == voxel {
            return false;
        }
        let pi = self.intern_voxel(voxel);
        let init_log2 = PackedIndices::log2_bits_for_palette(self.palette.len());
        let ix = self
            .indices
            .get_or_insert_with(|| PackedIndices::zeros(init_log2));
        ix.set(idx, pi);
        self.revision += 1;
        true
    }

    /// [`Self::set`] for bulk writers: `last` remembers the previous voxel's palette index, so a run
    /// of equal voxels interns once. The cached index is checked against the palette before use,
    /// so a compaction between calls cannot make it stale. Same result and return as `set`.
    #[inline]
    pub fn set_cached(
        &mut self,
        x: usize,
        y: usize,
        z: usize,
        voxel: Voxel,
        last: &mut (Voxel, u16),
    ) -> bool {
        if !Self::in_range(x, y, z) {
            return false;
        }
        let pi = if last.0 == voxel && self.palette.get(last.1 as usize) == Some(&voxel) {
            last.1
        } else {
            if self.get_linear(voxel_index(x, y, z)) == voxel {
                return false;
            }
            let pi = self.intern_voxel(voxel);
            *last = (voxel, pi);
            pi
        };
        let idx = voxel_index(x, y, z);
        if self.indices.is_none() && self.palette[pi as usize] == self.palette[0] {
            return false;
        }
        let init_log2 = PackedIndices::log2_bits_for_palette(self.palette.len());
        let ix = self
            .indices
            .get_or_insert_with(|| PackedIndices::zeros(init_log2));
        if ix.get(idx) == pi || self.palette[ix.get(idx) as usize] == voxel {
            return false;
        }
        ix.set(idx, pi);
        self.revision += 1;
        true
    }

    /// Fill the vertical span `y0..y1` (local, clamped to the section) of column `(x, z)` with one
    /// palette lookup instead of per-voxel `set` overhead.
    pub fn fill_column(&mut self, x: usize, z: usize, y0: usize, y1: usize, voxel: Voxel) {
        let end = y1.min(SECTION_EDGE);
        if x >= SECTION_EDGE || z >= SECTION_EDGE || y0 >= end {
            return;
        }
        if self.indices.is_none() && self.palette[0] == voxel {
            return;
        }
        let pi = self.intern_voxel(voxel);
        let init_log2 = PackedIndices::log2_bits_for_palette(self.palette.len());
        let ix = self
            .indices
            .get_or_insert_with(|| PackedIndices::zeros(init_log2));
        let mut changed = false;
        for y in y0..end {
            let idx = voxel_index(x, y, z);
            if ix.get(idx) != pi {
                ix.set(idx, pi);
                changed = true;
            }
        }
        if changed {
            self.revision += 1;
        }
    }

    /// Approximate heap bytes owned by this section's voxel index array (0 for uniform sections).
    pub fn index_heap_bytes(&self) -> usize {
        self.indices.as_ref().map_or(0, PackedIndices::heap_bytes)
    }

    /// All 32,768 voxels in linear (`voxel_index`) order.
    pub fn to_dense(&self) -> Vec<Voxel> {
        match &self.indices {
            None => vec![self.palette[0]; SECTION_VOLUME],
            Some(ix) => (0..SECTION_VOLUME)
                .map(|i| self.palette[ix.get(i) as usize])
                .collect(),
        }
    }

    /// Whether both sections hold the same voxel at every position (positions and revisions
    /// aside; palettes may differ in order or hold unused entries).
    pub fn same_voxels(&self, other: &OctreeSection) -> bool {
        match (&self.indices, &other.indices) {
            (None, None) => self.palette[0] == other.palette[0],
            _ => (0..SECTION_VOLUME).all(|i| self.get_linear(i) == other.get_linear(i)),
        }
    }

    /// The palette, and each voxel's index into it in linear (`voxel_index`) order; `None` when
    /// every voxel is `palette[0]`. Lets a reader look a palette entry's properties up once
    /// instead of once per voxel.
    pub fn palette_indices(&self) -> (&[Voxel], Option<Vec<u16>>) {
        let indices = self
            .indices
            .as_ref()
            .map(|ix| (0..SECTION_VOLUME).map(|i| ix.get(i)).collect());
        (&self.palette, indices)
    }

    /// Build from 32,768 voxels in linear order (extra voxels ignored, missing ones air).
    pub fn from_dense(pos: OctreeSectionPos, voxels: &[Voxel]) -> Self {
        let mut s = Self::new(pos);
        for (i, &v) in voxels.iter().take(SECTION_VOLUME).enumerate() {
            if v != Voxel::AIR || s.indices.is_some() {
                let (x, y, z) = (i & 31, i >> 10, (i >> 5) & 31);
                s.set(x, y, z, v);
            }
        }
        s.revision = 0;
        s
    }

    /// Number of non-air voxels.
    pub fn non_air_count(&self) -> usize {
        match &self.indices {
            None => {
                if self.palette[0].is_air() {
                    0
                } else {
                    SECTION_VOLUME
                }
            }
            Some(ix) => (0..SECTION_VOLUME)
                .filter(|&i| !self.palette[ix.get(i) as usize].is_air())
                .count(),
        }
    }

    /// `true` when every voxel is air (light may still differ).
    pub fn is_empty(&self) -> bool {
        // Stops at the first non-air voxel; `non_air_count` walks all 32768.
        match &self.indices {
            None => self.palette[0].is_air(),
            Some(ix) => {
                !self.palette.iter().any(|v| !v.is_air())
                    || (0..SECTION_VOLUME).all(|i| self.palette[ix.get(i) as usize].is_air())
            }
        }
    }

    pub fn palette_len(&self) -> usize {
        self.palette.len()
    }

    /// Drop unused palette entries and collapse to uniform or narrower packed storage when
    /// possible.
    pub fn compact(&mut self) {
        let dense = self.to_dense();
        let mut palette: Vec<Voxel> = Vec::new();
        let mut lookup: HashMap<Voxel, u16> = HashMap::new();
        let mut raw = Vec::with_capacity(SECTION_VOLUME);
        for v in dense {
            let p = *lookup.entry(v).or_insert_with(|| {
                palette.push(v);
                (palette.len() - 1) as u16
            });
            raw.push(p);
        }
        self.indices = if palette.len() == 1 {
            None
        } else {
            let mut packed =
                PackedIndices::zeros(PackedIndices::log2_bits_for_palette(palette.len()));
            for (i, &p) in raw.iter().enumerate() {
                if p != 0 {
                    packed.set(i, p);
                }
            }
            Some(packed)
        };
        if palette.len() <= LOOKUP_HASH_THRESHOLD {
            lookup.clear();
            lookup.shrink_to_fit();
        }
        self.palette = palette;
        self.lookup = lookup;
    }

    /// Run-length encode (after compaction of the palette).
    /// The distinct voxels the section uses, in palette order: the palette less any entry no
    /// voxel points at any more. One pass over the indices, no copy (unlike [`Self::to_rle`]).
    pub fn used_voxels(&self) -> Vec<Voxel> {
        let Some(ix) = &self.indices else {
            return vec![self.palette[0]];
        };
        let mut used = vec![false; self.palette.len()];
        let mut left = self.palette.len();
        for idx in 0..SECTION_VOLUME {
            let i = ix.get(idx) as usize;
            if let Some(u) = used.get_mut(i)
                && !*u
            {
                *u = true;
                left -= 1;
                if left == 0 {
                    break;
                }
            }
        }
        self.palette
            .iter()
            .zip(used)
            .filter_map(|(&v, u)| u.then_some(v))
            .collect()
    }

    /// Run-length form: the palette holds each used voxel once, in order of first appearance,
    /// and runs merge equal voxels. One pass over the indices, no copy of the section; the same
    /// output as compacting a copy and encoding it ([`Self::to_rle_reference`] in tests).
    pub fn to_rle(&self) -> RleSection {
        let Some(ix) = &self.indices else {
            return RleSection {
                pos: self.pos,
                palette: vec![self.palette[0]],
                runs: vec![Run {
                    palette_index: 0,
                    length: SECTION_VOLUME as u16,
                }],
            };
        };
        // Raw palette index -> compact index, filled on first sight; duplicate palette voxels
        // share one compact index.
        let mut remap = vec![u16::MAX; self.palette.len()];
        let mut first_seen: HashMap<Voxel, u16> = HashMap::new();
        let mut palette: Vec<Voxel> = Vec::new();
        let mut runs: Vec<Run> = Vec::new();
        let (mut prev_raw, mut cur, mut len) = (u16::MAX, u16::MAX, 0u32);
        for idx in 0..SECTION_VOLUME {
            let raw = ix.get(idx);
            if raw == prev_raw {
                len += 1;
                continue;
            }
            prev_raw = raw;
            let slot = &mut remap[raw as usize];
            if *slot == u16::MAX {
                let v = self.palette[raw as usize];
                *slot = *first_seen.entry(v).or_insert_with(|| {
                    palette.push(v);
                    (palette.len() - 1) as u16
                });
            }
            let c = *slot;
            if c == cur {
                len += 1;
            } else {
                if len > 0 {
                    runs.push(Run {
                        palette_index: cur,
                        length: len as u16,
                    });
                }
                cur = c;
                len = 1;
            }
        }
        runs.push(Run {
            palette_index: cur,
            length: len as u16,
        });
        if palette.len() == 1 {
            runs = vec![Run {
                palette_index: 0,
                length: SECTION_VOLUME as u16,
            }];
        }
        RleSection {
            pos: self.pos,
            palette,
            runs,
        }
    }

    /// The original [`Self::to_rle`] (clone, compact, encode), kept as the tests' reference.
    #[cfg(test)]
    pub(crate) fn to_rle_reference(&self) -> RleSection {
        let mut c = self.clone();
        c.compact();
        let mut runs: Vec<Run> = Vec::new();
        match &c.indices {
            None => runs.push(Run {
                palette_index: 0,
                length: SECTION_VOLUME as u16,
            }),
            Some(ix) => {
                let mut cur = ix.get(0);
                let mut len: u32 = 1;
                for idx in 1..SECTION_VOLUME {
                    let i = ix.get(idx);
                    if i == cur {
                        len += 1;
                    } else {
                        runs.push(Run {
                            palette_index: cur,
                            length: len as u16,
                        });
                        cur = i;
                        len = 1;
                    }
                }
                runs.push(Run {
                    palette_index: cur,
                    length: len as u16,
                });
            }
        }
        RleSection {
            pos: c.pos,
            palette: c.palette,
            runs,
        }
    }

    /// Decode a run-length section; malformed data is an `Err`, never a panic.
    pub fn from_rle(rle: &RleSection) -> Result<Self, OctreeError> {
        if rle.palette.is_empty() {
            return Err(OctreeError::EmptyPalette);
        }
        let total: usize = rle.runs.iter().map(|r| r.length as usize).sum();
        if total != SECTION_VOLUME {
            return Err(OctreeError::BadRunTotal);
        }
        if rle
            .runs
            .iter()
            .any(|r| r.palette_index as usize >= rle.palette.len())
        {
            return Err(OctreeError::PaletteIndexOutOfRange);
        }
        let mut packed =
            PackedIndices::zeros(PackedIndices::log2_bits_for_palette(rle.palette.len()));
        let mut cursor = 0usize;
        for r in &rle.runs {
            let pi = r.palette_index;
            let end = cursor + r.length as usize;
            if pi != 0 {
                for i in cursor..end {
                    packed.set(i, pi);
                }
            }
            cursor = end;
        }
        let mut s = Self {
            pos: rle.pos,
            palette: rle.palette.clone(),
            lookup: HashMap::new(),
            indices: Some(packed),
            revision: 0,
        };
        s.compact();
        Ok(s)
    }
}

/// The six neighbour face slices of one section (`RenderDataFactory.neighboringFaces`): for each
/// face, the 32×32 layer of the *neighbouring* section that touches this section. A missing slice
/// reads as air, as Voxy's empty sections do.
///
/// Slice index per face: `±X` -> `(y << 5) | z`, `±Y` -> `(z << 5) | x`, `±Z` -> `(y << 5) | x`.
#[derive(Clone, Debug, Default)]
pub struct NeighborBorders {
    slabs: [Option<Box<[Voxel]>>; 6],
}

impl NeighborBorders {
    pub fn none() -> Self {
        Self::default()
    }

    #[inline]
    fn slab_index(face: Face, x: usize, y: usize, z: usize) -> usize {
        match face.axis() {
            2 => (y << 5) | z,
            0 => (z << 5) | x,
            _ => (y << 5) | x,
        }
    }

    /// The layer of `neighbor` (the section lying across `face` of the target) that touches the
    /// target: `PosX` neighbour contributes its `x = 0` layer, `NegX` its `x = 31`, and so on.
    pub fn extract_slab(neighbor: &OctreeSection, face: Face) -> Box<[Voxel]> {
        let fixed = if face.is_positive() {
            0
        } else {
            SECTION_EDGE - 1
        };
        let mut out = vec![Voxel::AIR; SECTION_EDGE * SECTION_EDGE];
        for a in 0..SECTION_EDGE {
            for b in 0..SECTION_EDGE {
                let (x, y, z) = match face.axis() {
                    2 => (fixed, a, b),
                    0 => (b, fixed, a),
                    _ => (b, a, fixed),
                };
                out[Self::slab_index(face, x, y, z)] = neighbor.get(x, y, z);
            }
        }
        out.into_boxed_slice()
    }

    pub fn set_slab(&mut self, face: Face, slab: Box<[Voxel]>) {
        if slab.len() == SECTION_EDGE * SECTION_EDGE {
            self.slabs[face as usize] = Some(slab);
        }
    }

    /// Neighbour sections indexed by `Face::id()`.
    pub fn from_neighbors(neighbors: [Option<&OctreeSection>; 6]) -> Self {
        let mut b = Self::none();
        for face in Face::ALL {
            if let Some(n) = neighbors[face as usize] {
                b.set_slab(face, Self::extract_slab(n, face));
            }
        }
        b
    }

    pub fn has(&self, face: Face) -> bool {
        self.slabs[face as usize].is_some()
    }

    /// Voxel across `face` of the border cell whose in-section coordinates are `(x, y, z)`
    /// (the coordinate along the face's axis is ignored). `None` when that border is not loaded.
    pub fn get(&self, face: Face, x: usize, y: usize, z: usize) -> Option<Voxel> {
        self.slabs[face as usize]
            .as_ref()
            .map(|s| s[Self::slab_index(face, x, y, z)])
    }
}

/// Pick the parent voxel from eight `children[x << 2 | y << 1 | z]`:
/// each of the four `(x, z)` sub-columns contributes its visible top voxel in this 2×2×2 cell
/// (the upper child `y = 1` when non-air, otherwise the lower child `y = 0`). First decide
/// opaque-vs-translucent coverage by column majority (translucent wins only on a strict majority
/// of active columns so mixed-land 50/50 shorelines stay land, while shallow oceans and rivers
/// stay water); within the winning class pick the majority `block_id`, breaking ties by higher
/// `opacity(block_id)` (Voxy's `Mipper.mip` rule), then higher `y`, then higher index.
pub fn mip_voxels(children: [Voxel; 8], opacity: &dyn Fn(u32) -> u8) -> Voxel {
    let mut votes: [(usize, Voxel); 4] = [(0, Voxel::AIR); 4];
    let mut vote_count = 0usize;
    let mut opaque_count = 0usize;
    for xz in 0..4usize {
        let x = xz >> 1;
        let z = xz & 1;
        let hi = (x << 2) | 2 | z;
        let lo = (x << 2) | z;
        let chosen = if !children[hi].is_air() {
            (hi, children[hi])
        } else if !children[lo].is_air() {
            (lo, children[lo])
        } else {
            continue;
        };
        if opacity(chosen.1.block_id()) > 1 {
            opaque_count += 1;
        }
        votes[vote_count] = chosen;
        vote_count += 1;
    }
    if vote_count > 0 {
        let active = &votes[..vote_count];
        let translucent_count = vote_count - opaque_count;
        let pick_translucent = translucent_count > opaque_count;
        let mut best_idx = 0usize;
        let mut best_key = (0u8, 0u8, 0u8, 0usize);
        for &(idx, v) in active {
            let bid = v.block_id();
            let op = opacity(bid);
            if (op <= 1) != pick_translucent {
                continue;
            }
            let count = active.iter().filter(|(_, u)| u.block_id() == bid).count() as u8;
            let y = ((idx >> 1) & 1) as u8;
            let key = (count, op, y, idx);
            if key > best_key {
                best_key = key;
                best_idx = idx;
            }
        }
        return children[best_idx];
    }
    let mut block = 0u32;
    let mut sky = 0u32;
    for v in &children {
        // Treat unwritten air (light == 0) as open sky (15) when mipping air light so a mix of
        // lit air and unwritten air never averages down to sky 1..2 and darkens coarse cliffs.
        let l = if v.light() == 0 { 0x0F } else { v.light() };
        block += (l & 0xF0) as u32;
        sky += (l & 0x0F) as u32;
    }
    let block = (block / 8) & 0xF0;
    let sky = sky.div_ceil(8);
    children[7].with_light_byte((block | sky) as u8)
}

/// Multi-level 2×2×2 octree mip: eight child sections at `detail - 1` become one parent section
/// at `detail` (`WorldVoxilizedSectionMipper.mipSection` applied across sections). Children are
/// indexed by `child_index(cx, cy, cz)`; `None` is air.
pub fn downsample_2x2x2(
    parent_pos: OctreeSectionPos,
    children: &[Option<&OctreeSection>; 8],
    opacity: &dyn Fn(u32) -> u8,
) -> OctreeSection {
    downsample_2x2x2_onto(parent_pos, None, children, opacity)
}

/// Like [`downsample_2x2x2`], but when `existing` is `Some`, preserves any octant whose child is
/// `None` so partial detail-0 propagation never wipes coarse terrain in sibling octants.
pub fn downsample_2x2x2_onto(
    parent_pos: OctreeSectionPos,
    existing: Option<&OctreeSection>,
    children: &[Option<&OctreeSection>; 8],
    opacity: &dyn Fn(u32) -> u8,
) -> OctreeSection {
    const HALF: usize = SECTION_EDGE / 2;
    let mut out = existing
        .cloned()
        .unwrap_or_else(|| OctreeSection::new(parent_pos));
    let mut last_write = (Voxel::AIR, u16::MAX);
    for cy in 0..2 {
        for cz in 0..2 {
            for cx in 0..2 {
                let Some(child) = children[child_index(cx, cy, cz)] else {
                    continue;
                };
                let (ox, oy, oz) = (cx * HALF, cy * HALF, cz * HALF);
                if child.indices.is_none() {
                    // Uniform child: one mip, written a column at a time.
                    let v = mip_voxels([child.palette[0]; 8], opacity);
                    for pz in 0..HALF {
                        for px in 0..HALF {
                            out.fill_column(ox + px, oz + pz, oy, oy + HALF, v);
                        }
                    }
                    continue;
                }
                // Runs of identical 2x2x2 footprints (solid ground, open air) reuse the last mip.
                let mut memo: Option<([Voxel; 8], Voxel)> = None;
                for py in 0..HALF {
                    for pz in 0..HALF {
                        for px in 0..HALF {
                            let (bx, by, bz) = (px * 2, py * 2, pz * 2);
                            let kids: [Voxel; 8] = std::array::from_fn(|i| {
                                child.get_linear(voxel_index(
                                    bx + (i >> 2),
                                    by + ((i >> 1) & 1),
                                    bz + (i & 1),
                                ))
                            });
                            let m = match memo {
                                Some((k, m)) if k == kids => m,
                                _ => {
                                    let m = mip_voxels(kids, opacity);
                                    memo = Some((kids, m));
                                    m
                                }
                            };
                            out.set_cached(ox + px, oy + py, oz + pz, m, &mut last_write);
                        }
                    }
                }
            }
        }
    }
    out.revision = existing.map_or(1, |e| e.revision.wrapping_add(1));
    out
}

/// The per-voxel form [`downsample_2x2x2_onto`] replaced, kept to check it against.
#[cfg(test)]
pub(crate) fn downsample_2x2x2_onto_reference(
    parent_pos: OctreeSectionPos,
    existing: Option<&OctreeSection>,
    children: &[Option<&OctreeSection>; 8],
    opacity: &dyn Fn(u32) -> u8,
) -> OctreeSection {
    let dense: Vec<Option<Vec<Voxel>>> = children.iter().map(|c| c.map(|s| s.to_dense())).collect();
    let mut out = existing
        .cloned()
        .unwrap_or_else(|| OctreeSection::new(parent_pos));
    for py in 0..SECTION_EDGE {
        for pz in 0..SECTION_EDGE {
            for px in 0..SECTION_EDGE {
                let ci = child_index(px >> 4, py >> 4, pz >> 4);
                let Some(data) = &dense[ci] else { continue };
                let (bx, by, bz) = ((px & 15) * 2, (py & 15) * 2, (pz & 15) * 2);
                let mut kids = [Voxel::AIR; 8];
                for dx in 0..2 {
                    for dy in 0..2 {
                        for dz in 0..2 {
                            kids[(dx << 2) | (dy << 1) | dz] =
                                data[voxel_index(bx + dx, by + dy, bz + dz)];
                        }
                    }
                }
                out.set(px, py, pz, mip_voxels(kids, opacity));
            }
        }
    }
    out.revision = existing.map_or(1, |e| e.revision.wrapping_add(1));
    out
}

/// What the legacy `LodColumn` knew about one run of terrain, handed to the block-id resolver of
/// `lod_section_to_octree`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LodVoxelKind {
    pub rgb: [u8; 3],
    pub material_id: u8,
    pub fluid: bool,
}

/// Adapter from the legacy heightmap `LodSection` to octree sections, so the existing storage,
/// network and generation paths can feed the 3D mesher. Each cell's solid span
/// `[solid_bottom_y, solid_top_y)`, fluid span `[solid_top_y, fluid_top_y)` and every
/// `ExtraSpan` become voxel runs at the section's detail (a voxel covers `1 << detail` blocks),
/// with one section-height of sky-lit air over each column's top (as distant ingest writes it,
/// so top faces read the sky's light). `block_for` maps a kind to a `(block id, biome id)` pair
/// (a zero block id is skipped).
pub fn lod_section_to_octree(
    lod: &LodSection,
    block_for: &mut dyn FnMut(LodVoxelKind) -> (u32, u16),
) -> Vec<OctreeSection> {
    let detail = lod.pos.detail.min(LOD_MAX_DETAIL);
    let per = SECTION_SIZE / SECTION_EDGE;
    let mut out: HashMap<(i32, i32, i32), OctreeSection> = HashMap::new();
    let edge = SECTION_EDGE as i32;
    let size = 1i32 << detail;

    let put = |out: &mut HashMap<(i32, i32, i32), OctreeSection>,
               cx: usize,
               cz: usize,
               bottom: i32,
               top: i32,
               rgba: [u8; 4],
               kind: LodVoxelKind,
               block_for: &mut dyn FnMut(LodVoxelKind) -> (u32, u16)| {
        let (block, biome) = block_for(kind);
        if block == 0 || top <= bottom {
            return;
        }
        let light = rgba[3];
        let voxel = Voxel::new(block, biome, (light >> 4) & 0xF, light & 0xF);
        let v0 = bottom.div_euclid(size);
        let v1 = (top + size - 1).div_euclid(size).max(v0 + 1);
        let ox = lod.pos.x * per as i32 + (cx / SECTION_EDGE) as i32;
        let oz = lod.pos.z * per as i32 + (cz / SECTION_EDGE) as i32;
        for vy in v0..v1 {
            let oy = vy.div_euclid(edge);
            let ly = vy.rem_euclid(edge) as usize;
            let sec = out
                .entry((ox, oy, oz))
                .or_insert_with(|| OctreeSection::new(OctreeSectionPos::new(detail, ox, oy, oz)));
            sec.set(cx % SECTION_EDGE, ly, cz % SECTION_EDGE, voxel);
        }
    };

    for cz in 0..SECTION_SIZE {
        for cx in 0..SECTION_SIZE {
            let col: LodColumn = lod.columns[LodSection::index(cx, cz)];
            if col.is_empty() {
                continue;
            }
            let column_top = (col.solid_top_y.max(col.fluid_top_y) as i32).max(
                lod.extra_spans_at(cx, cz)
                    .iter()
                    .map(|s| s.top_y as i32)
                    .max()
                    .unwrap_or(i32::MIN),
            );
            if col.has_solid() {
                let top = col.solid_top_y as i32;
                let bottom = if col.solid_bottom_y == EMPTY_Y || col.solid_bottom_y as i32 >= top {
                    top - size
                } else {
                    col.solid_bottom_y as i32
                };
                put(
                    &mut out,
                    cx,
                    cz,
                    bottom,
                    top,
                    col.solid_rgba,
                    LodVoxelKind {
                        rgb: [col.solid_rgba[0], col.solid_rgba[1], col.solid_rgba[2]],
                        material_id: col.material_id,
                        fluid: false,
                    },
                    &mut *block_for,
                );
            }
            if col.has_fluid() {
                let base = if col.has_solid() {
                    col.solid_top_y as i32
                } else {
                    col.fluid_top_y as i32 - size
                };
                put(
                    &mut out,
                    cx,
                    cz,
                    base,
                    col.fluid_top_y as i32,
                    col.fluid_rgba,
                    LodVoxelKind {
                        rgb: [col.fluid_rgba[0], col.fluid_rgba[1], col.fluid_rgba[2]],
                        material_id: crate::colors::DH_BLOCK_WATER,
                        fluid: true,
                    },
                    &mut *block_for,
                );
            }
            for span in lod.extra_spans_at(cx, cz) {
                put(
                    &mut out,
                    cx,
                    cz,
                    span.bottom_y as i32,
                    span.top_y as i32,
                    span.rgba,
                    LodVoxelKind {
                        rgb: [span.rgba[0], span.rgba[1], span.rgba[2]],
                        material_id: span.material_id,
                        fluid: span.is_fluid,
                    },
                    &mut *block_for,
                );
            }
            // Sky-lit air over the top, where nothing else is.
            let ox = lod.pos.x * per as i32 + (cx / SECTION_EDGE) as i32;
            let oz = lod.pos.z * per as i32 + (cz / SECTION_EDGE) as i32;
            let v_top = (column_top + size - 1).div_euclid(size);
            for vy in v_top..v_top + edge {
                let (oy, ly) = (vy.div_euclid(edge), vy.rem_euclid(edge) as usize);
                let sec = out.entry((ox, oy, oz)).or_insert_with(|| {
                    OctreeSection::new(OctreeSectionPos::new(detail, ox, oy, oz))
                });
                if sec.get(cx % SECTION_EDGE, ly, cz % SECTION_EDGE).is_air() {
                    sec.set(
                        cx % SECTION_EDGE,
                        ly,
                        cz % SECTION_EDGE,
                        Voxel::air_with_light(15, 0),
                    );
                }
            }
        }
    }
    let mut v: Vec<OctreeSection> = out.into_values().collect();
    v.sort_by_key(|s| s.pos);
    v
}

#[cfg(test)]
mod tests {
    #[test]
    fn downsample_matches_the_reference() {
        use super::*;
        let mut seed = 0x51_7cc1_b727_220a_u64;
        let mut next = move |n: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        let opacity = |id: u32| (id % 3) as u8 * 7;
        for case in 0..12 {
            let mut kids: Vec<OctreeSection> = Vec::new();
            for i in 0..8 {
                let pos = OctreeSectionPos::new(0, i, case, 0);
                let mut s = OctreeSection::new(pos);
                match next(4) {
                    0 => {} // empty air
                    1 => {
                        // uniform non-air (every voxel written)
                        let v = Voxel::new(1 + next(5) as u32, 0, next(16) as u8, 0);
                        for y in 0..32 {
                            for z in 0..32 {
                                s.fill_column(0, z, 0, 32, v);
                                for x in 1..32 {
                                    s.set(x, y, z, v);
                                }
                            }
                        }
                        s.compact();
                    }
                    _ => {
                        let kinds = 1 + next(12);
                        for _ in 0..next(6000) {
                            let v = if next(3) == 0 {
                                Voxel::air_with_light(next(16) as u8, next(16) as u8)
                            } else {
                                Voxel::new(next(kinds) as u32, next(2) as u16, 15, 0)
                            };
                            let (y, z, x0) =
                                (next(32) as usize, next(32) as usize, next(32) as usize);
                            for x in x0..(x0 + 1 + next(10) as usize).min(32) {
                                s.set(x, y, z, v);
                            }
                        }
                    }
                }
                kids.push(s);
            }
            let refs: [Option<&OctreeSection>; 8] =
                std::array::from_fn(|i| (next(5) != 0).then(|| &kids[i]));
            let parent = OctreeSectionPos::new(1, 0, case, 0);
            let existing = (case % 2 == 1).then(|| {
                let mut e = OctreeSection::new(parent);
                for _ in 0..500 {
                    e.set(
                        next(32) as usize,
                        next(32) as usize,
                        next(32) as usize,
                        Voxel::new(9, 0, 15, 0),
                    );
                }
                e
            });
            let a = downsample_2x2x2_onto(parent, existing.as_ref(), &refs, &opacity);
            let b = downsample_2x2x2_onto_reference(parent, existing.as_ref(), &refs, &opacity);
            assert!(a.same_voxels(&b), "case {case}");
        }
    }

    #[test]
    fn set_cached_matches_set() {
        use super::*;
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move |n: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        for case in 0..30 {
            let pos = OctreeSectionPos::new(0, case, 0, 0);
            let (mut a, mut b) = (OctreeSection::new(pos), OctreeSection::new(pos));
            let mut last = (Voxel::AIR, u16::MAX);
            let kinds = 1 + next(if case % 3 == 0 { 2 } else { 200 });
            for _ in 0..next(20_000) {
                let v = if next(4) == 0 {
                    Voxel::AIR
                } else {
                    Voxel::new(next(kinds) as u32, 0, 15, 0)
                };
                let (x, y, z) = (next(33) as usize, next(32) as usize, next(32) as usize);
                assert_eq!(a.set(x, y, z, v), b.set_cached(x, y, z, v, &mut last));
            }
            assert!(a.same_voxels(&b), "case {case}");
        }
    }

    #[test]
    fn to_rle_matches_the_reference_encoder() {
        use super::*;
        // A small LCG: deterministic, no extra dependency.
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |n: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        for case in 0..40 {
            let mut s = OctreeSection::new(OctreeSectionPos::new(0, case, 0, 0));
            let kinds = 1 + next(if case % 4 == 0 { 3 } else { 300 });
            let writes = next(4000) + if case % 5 == 0 { 0 } else { 1 };
            for _ in 0..writes {
                let v = Voxel::new(next(kinds) as u32, next(3) as u16, 15, 0);
                // Runs along x, so there is something to merge.
                let (y, z) = (next(32) as usize, next(32) as usize);
                let x0 = next(32) as usize;
                for x in x0..(x0 + 1 + next(8) as usize).min(32) {
                    s.set(x, y, z, v);
                }
            }
            // Overwrite part of it again so the palette holds unused entries.
            for _ in 0..next(500) {
                s.set(
                    next(32) as usize,
                    next(32) as usize,
                    next(32) as usize,
                    Voxel::AIR,
                );
            }
            let (a, b) = (s.to_rle(), s.to_rle_reference());
            assert_eq!(a.palette, b.palette, "case {case}");
            assert_eq!(a.runs.len(), b.runs.len(), "case {case}");
            for (x, y) in a.runs.iter().zip(&b.runs) {
                assert_eq!((x.palette_index, x.length), (y.palette_index, y.length));
            }
        }
    }

    #[test]
    fn used_voxels_is_the_compacted_palette() {
        use super::*;
        let pos = OctreeSectionPos::new(0, 0, 0, 0);
        let stone = Voxel::new(1, 0, 15, 0);
        let dirt = Voxel::new(2, 3, 15, 0);
        let gone = Voxel::new(7, 1, 0, 0);
        let mut s = OctreeSection::new(pos);
        assert_eq!(s.used_voxels(), vec![Voxel::AIR]);
        s.set(0, 0, 0, stone);
        s.set(5, 6, 7, gone);
        s.set(31, 31, 31, dirt);
        // Overwritten: `gone` stays in the palette but no voxel uses it any more.
        s.set(5, 6, 7, stone);
        let set = |v: Vec<Voxel>| v.into_iter().collect::<std::collections::HashSet<_>>();
        assert_eq!(set(s.used_voxels()), set(s.to_rle().palette));
        assert!(!s.used_voxels().contains(&gone));
        assert_eq!(s.used_voxels().len(), 3);
    }

    use super::*;

    const STONE: u32 = 1;
    const LOG: u32 = 2;
    const LEAVES: u32 = 3;
    const WATER: u32 = 4;
    const SAND: u32 = 5;

    fn opacity(id: u32) -> u8 {
        match id {
            LEAVES => 15, // Mapper.StateEntry: leaves forced to 15
            WATER => 1,
            0 => 0,
            _ => 15,
        }
    }

    #[test]
    fn voxel_mapper_layout_roundtrips() {
        let v = Voxel::new(0xABCDE, 0x1FF, 9, 5);
        assert_eq!(v.block_id(), 0xABCDE);
        assert_eq!(v.biome_id(), 0x1FF);
        assert_eq!(v.sky_light(), 9);
        assert_eq!(v.block_light(), 5);
        assert_eq!(v.light(), 0x59);
        assert_eq!((v.0 >> 27) & ((1 << 20) - 1), 0xABCDE);
        assert!(Voxel::air_with_light(15, 0).is_air());
        assert_eq!(Voxel::air_with_light(15, 0).sky_light(), 15);
    }

    #[test]
    fn section_key_matches_voxy_world_section_id() {
        let p = OctreeSectionPos::new(3, -1, 2, 5);
        let expect = (3u64 << 60) | (2u64 << 52) | (5u64 << 28) | (0xFF_FFFFu64 << 4);
        assert_eq!(p.key(), expect);
    }

    #[test]
    fn uniform_then_paletted_storage() {
        let mut s = OctreeSection::new(OctreeSectionPos::new(0, 0, 0, 0));
        assert!(s.is_empty());
        assert!(!s.set(0, 0, 0, Voxel::AIR));
        assert!(s.set(1, 2, 3, Voxel::new(STONE, 1, 15, 0)));
        assert_eq!(s.get(1, 2, 3).block_id(), STONE);
        assert!(s.get(0, 0, 0).is_air());
        assert_eq!(s.non_air_count(), 1);
        assert!(!s.is_empty());
        // Stone stays in the palette after it is overwritten: still empty.
        s.set(1, 2, 3, Voxel::air_with_light(15, 0));
        assert!(s.is_empty());
        s.set(1, 2, 3, Voxel::new(STONE, 1, 15, 0));
        assert!(!s.set(32, 0, 0, Voxel::new(STONE, 0, 0, 0)));
        assert!(s.get(40, 0, 0).is_air());
    }

    #[test]
    fn rle_roundtrip_and_rejects_bad_data() {
        let mut s = OctreeSection::new(OctreeSectionPos::new(1, 4, -2, 9));
        for y in 0..10 {
            for z in 0..32 {
                for x in 0..32 {
                    s.set(x, y, z, Voxel::new(STONE, 2, 15, 0));
                }
            }
        }
        s.set(5, 20, 5, Voxel::new(LOG, 2, 15, 0));
        let rle = s.to_rle();
        assert!(rle.runs.len() < 10, "runs: {}", rle.runs.len());
        let back = OctreeSection::from_rle(&rle).unwrap();
        assert_eq!(back.to_dense(), s.to_dense());

        let mut bad = rle.clone();
        bad.runs[0].length += 1;
        assert_eq!(
            OctreeSection::from_rle(&bad).unwrap_err(),
            OctreeError::BadRunTotal
        );
        let mut bad = rle.clone();
        bad.runs[0].palette_index = 99;
        assert_eq!(
            OctreeSection::from_rle(&bad).unwrap_err(),
            OctreeError::PaletteIndexOutOfRange
        );
    }

    #[test]
    fn uniform_section_is_one_run() {
        let s = OctreeSection::filled(
            OctreeSectionPos::new(0, 0, 0, 0),
            Voxel::new(STONE, 0, 0, 0),
        );
        let rle = s.to_rle();
        assert_eq!(rle.runs.len(), 1);
        assert_eq!(rle.runs[0].length as usize, SECTION_VOLUME);
    }

    #[test]
    fn mip_prefers_opaque_over_water_and_top_corner_on_ties() {
        let mut kids = [Voxel::AIR; 8];
        kids[0b001] = Voxel::new(WATER, 0, 15, 0);
        kids[0b100] = Voxel::new(STONE, 0, 15, 0);
        assert_eq!(mip_voxels(kids, &opacity).block_id(), STONE);

        let mut kids = [Voxel::AIR; 8];
        kids[0b000] = Voxel::new(STONE, 0, 0, 0);
        kids[0b110] = Voxel::new(LOG, 0, 0, 0);
        assert_eq!(mip_voxels(kids, &opacity).block_id(), LOG);

        // Surface-wins rule: upper Y (dy=1, idx=0b010) always beats lower Y (dy=0, idx=0b101)
        // even when the lower voxel has a higher x index.
        let mut slope = [Voxel::AIR; 8];
        slope[0b101] = Voxel::new(STONE, 0, 15, 0);
        slope[0b010] = Voxel::new(LOG, 0, 15, 0);
        assert_eq!(mip_voxels(slope, &opacity).block_id(), LOG);

        // Majority vote in the upper layer beats a single corner outlier.
        let mut maj = [Voxel::AIR; 8];
        maj[0b010] = Voxel::new(LOG, 0, 15, 0);
        maj[0b011] = Voxel::new(LOG, 0, 15, 0);
        maj[0b110] = Voxel::new(LOG, 0, 15, 0);
        maj[0b111] = Voxel::new(STONE, 0, 15, 0);
        assert_eq!(mip_voxels(maj, &opacity).block_id(), LOG);

        // Water wins over air.
        let mut kids = [Voxel::AIR; 8];
        kids[0b010] = Voxel::new(WATER, 0, 0, 0);
        assert_eq!(mip_voxels(kids, &opacity).block_id(), WATER);
    }

    #[test]
    fn mip_preserves_upper_water_over_stone() {
        // Shallow water directly above floor in the same column stays water.
        let mut kids = [Voxel::AIR; 8];
        kids[0b010] = Voxel::new(WATER, 0, 15, 0);
        kids[0b000] = Voxel::new(STONE, 0, 15, 0);
        assert_eq!(mip_voxels(kids, &opacity), kids[0b010]);

        // Four shallow-water columns (water at y=1 over sand at y=0) stay water.
        let mut shallow = [Voxel::AIR; 8];
        for xz in 0..4usize {
            let x = xz >> 1;
            let z = xz & 1;
            shallow[(x << 2) | z] = Voxel::new(SAND, 0, 15, 0);
            shallow[(x << 2) | 2 | z] = Voxel::new(WATER, 0, 15, 0);
        }
        assert_eq!(mip_voxels(shallow, &opacity).block_id(), WATER);
    }

    #[test]
    fn mip_sparse_water_puddle_does_not_flood_dry_land() {
        // Three dry columns (land at y=0) + one wet puddle (water at y=1 over floor at y=0):
        // land majority (3 vs 1) wins instead of the single upper water flooding the cell.
        let mut swamp = [Voxel::AIR; 8];
        swamp[0b000] = Voxel::new(STONE, 0, 15, 0);
        swamp[0b001] = Voxel::new(STONE, 0, 15, 0);
        swamp[0b100] = Voxel::new(STONE, 0, 15, 0);
        swamp[0b101] = Voxel::new(SAND, 0, 15, 0);
        swamp[0b111] = Voxel::new(WATER, 0, 15, 0);
        assert_eq!(mip_voxels(swamp, &opacity).block_id(), STONE);

        // Two dry columns + two wet columns (even with mixed land blocks like grass + mud):
        // opaque coverage ties translucent (2 vs 2), so opaque land wins.
        swamp[0b010] = Voxel::new(WATER, 0, 15, 0);
        assert_eq!(mip_voxels(swamp, &opacity).block_id(), STONE);
        let mut mixed_shore = [Voxel::AIR; 8];
        mixed_shore[0b000] = Voxel::new(STONE, 0, 15, 0);
        mixed_shore[0b001] = Voxel::new(SAND, 0, 15, 0);
        mixed_shore[0b110] = Voxel::new(WATER, 0, 15, 0);
        mixed_shore[0b111] = Voxel::new(WATER, 0, 15, 0);
        assert_ne!(mip_voxels(mixed_shore, &opacity).block_id(), WATER);

        // Three wet columns + one dry column (river / ocean edge): water majority (3 vs 1) wins.
        swamp[0b011] = Voxel::new(WATER, 0, 15, 0);
        assert_eq!(mip_voxels(swamp, &opacity).block_id(), WATER);
    }

    #[test]
    fn mip_prefers_upper_sand_over_water_in_the_same_layer() {
        let mut kids = [Voxel::AIR; 8];
        kids[0b010] = Voxel::new(SAND, 0, 15, 0);
        kids[0b111] = Voxel::new(WATER, 0, 15, 0);
        kids[0b101] = Voxel::new(STONE, 0, 15, 0);
        assert_eq!(mip_voxels(kids, &opacity), kids[0b010]);
    }

    #[test]
    fn mip_all_air_averages_light() {
        let mut kids = [Voxel::air_with_light(15, 0); 8];
        kids[0] = Voxel::air_with_light(7, 8);
        let m = mip_voxels(kids, &opacity);
        assert!(m.is_air());
        // sky: ceil((7 + 7*15) / 8) = 14, block: ((8 << 4) / 8) & 0xF0 = 0x10
        assert_eq!(m.sky_light(), 14);
        assert_eq!(m.light() & 0xF0, 0x10);
    }

    #[test]
    fn downsample_keeps_canopy_air_gap_and_trunk() {
        // Child (0,0,0): ground y 0..4, trunk at (8,4..12,8), canopy y 12..14 at x 6..11.
        let mut c = OctreeSection::new(OctreeSectionPos::new(0, 0, 0, 0));
        for z in 0..32 {
            for x in 0..32 {
                c.fill_column(x, z, 0, 4, Voxel::new(STONE, 0, 0, 0));
            }
        }
        c.fill_column(8, 8, 4, 12, Voxel::new(LOG, 0, 15, 0));
        for z in 6..11 {
            for x in 6..11 {
                c.fill_column(x, z, 12, 14, Voxel::new(LEAVES, 0, 15, 0));
            }
        }
        let mut kids: [Option<&OctreeSection>; 8] = [None; 8];
        kids[child_index(0, 0, 0)] = Some(&c);
        let parent = downsample_2x2x2(OctreeSectionPos::new(1, 0, 0, 0), &kids, &opacity);
        // Ground: voxel y 0..2. Trunk at parent (4, 2..6, 4). Canopy at parent y 6..7.
        assert_eq!(parent.get(0, 0, 0).block_id(), STONE);
        assert_eq!(parent.get(4, 3, 4).block_id(), LOG);
        assert_eq!(parent.get(4, 6, 4).block_id(), LEAVES);
        // Air gap between ground and canopy away from trunk, and above canopy.
        assert!(parent.get(3, 3, 3).is_air());
        assert!(parent.get(4, 8, 4).is_air());
        // Missing children stay air.
        assert!(parent.get(20, 0, 0).is_air());
        assert_eq!(parent.pos.detail, 1);
    }

    #[test]
    fn border_slabs_extract_touching_layers() {
        let mut east = OctreeSection::new(OctreeSectionPos::new(0, 1, 0, 0));
        east.set(0, 3, 4, Voxel::new(STONE, 0, 0, 0));
        east.set(1, 3, 4, Voxel::new(LOG, 0, 0, 0));
        let mut above = OctreeSection::new(OctreeSectionPos::new(0, 0, 1, 0));
        above.set(7, 0, 9, Voxel::new(WATER, 0, 0, 0));
        let mut n: [Option<&OctreeSection>; 6] = [None; 6];
        n[Face::PosX as usize] = Some(&east);
        n[Face::PosY as usize] = Some(&above);
        let b = NeighborBorders::from_neighbors(n);
        assert!(b.has(Face::PosX) && !b.has(Face::NegX));
        assert_eq!(b.get(Face::PosX, 31, 3, 4).unwrap().block_id(), STONE);
        assert!(b.get(Face::PosX, 31, 3, 5).unwrap().is_air());
        assert_eq!(b.get(Face::PosY, 7, 31, 9).unwrap().block_id(), WATER);
        assert!(b.get(Face::NegZ, 0, 0, 0).is_none());
    }

    #[test]
    fn lod_adapter_places_solid_fluid_and_extra_span_voxels() {
        use crate::lod::{ExtraSpan, SOURCE_LOADED_CHUNK, SectionPos};
        let mut lod = LodSection::new(SectionPos::new(0, 0, 0));
        let col = LodColumn::from_solid_and_fluid(
            70,
            60,
            [100, 100, 100],
            Some(74),
            [10, 20, 200],
            15,
            0,
            SOURCE_LOADED_CHUNK,
        );
        lod.set_cell_with_spans(
            3,
            4,
            col,
            vec![ExtraSpan::new(30, 20, [50, 50, 50], 0, 0, false)],
        );
        let mut next = 10;
        let secs = lod_section_to_octree(&lod, &mut |k| {
            if k.fluid {
                (WATER, 0)
            } else {
                next += 1;
                (next, 0)
            }
        });
        // Extra span y 20..30 is in section y=0, solid y 60..70 spans sections y=1 and y=2, water
        // y 70..74 is in section y=2 (64..96).
        let find = |y: i32| secs.iter().find(|s| s.pos.y == y).unwrap();
        assert!(!find(0).get(3, 25, 4).is_air());
        assert!(find(0).get(3, 31, 4).is_air());
        assert!(!find(1).get(3, 28, 4).is_air()); // y = 60
        assert!(find(1).get(3, 27, 4).is_air()); // y = 59
        assert!(!find(2).get(3, 4, 4).is_air() && find(2).get(3, 4, 4).block_id() != WATER); // y = 68
        assert_eq!(find(2).get(3, 6, 4).block_id(), WATER); // y = 70
        assert!(find(2).get(3, 10, 4).is_air()); // y = 74 exclusive
        // Sky-lit air over the top, a section high (74..106); none at the next column over.
        assert_eq!(find(2).get(3, 10, 4), Voxel::air_with_light(15, 0));
        assert_eq!(find(3).get(3, 9, 4), Voxel::air_with_light(15, 0)); // y = 105
        assert_eq!(find(3).get(3, 10, 4), Voxel::AIR); // y = 106
        assert_eq!(find(2).get(4, 10, 4), Voxel::AIR);
    }

    #[test]
    fn packed_indices_shrink_memory_and_widen_across_bit_widths() {
        let mut s = OctreeSection::new(OctreeSectionPos::new(0, 0, 0, 0));
        // Uniform section allocates no index array.
        assert_eq!(s.index_heap_bytes(), 0);

        // Cover every bit-width boundary: palette sizes 2, 3, 4, 5, 16, 17, 256, and 257.
        // 2 distinct voxels (AIR + 1) -> 1 bit/entry = 4 KiB.
        s.set(0, 0, 0, Voxel::new(1, 0, 15, 0));
        assert_eq!(s.palette_len(), 2);
        assert_eq!(s.index_heap_bytes(), 4096);

        // 3 distinct voxels -> 2 bits/entry = 8 KiB.
        s.set(1, 0, 0, Voxel::new(2, 0, 15, 0));
        assert_eq!(s.palette_len(), 3);
        assert_eq!(s.index_heap_bytes(), 8192);

        // 4 distinct voxels -> still 2 bits/entry = 8 KiB.
        s.set(2, 0, 0, Voxel::new(3, 0, 15, 0));
        assert_eq!(s.palette_len(), 4);
        assert_eq!(s.index_heap_bytes(), 8192);

        // 5 distinct voxels -> 4 bits/entry = 16 KiB.
        s.set(3, 0, 0, Voxel::new(4, 0, 15, 0));
        assert_eq!(s.palette_len(), 5);
        assert_eq!(s.index_heap_bytes(), 16384);

        // 16 distinct voxels (AIR + 1..=15) -> still 4 bits/entry = 16 KiB.
        for i in 5..=15u32 {
            s.set((i - 1) as usize, 0, 0, Voxel::new(i, 0, 15, 0));
        }
        assert_eq!(s.palette_len(), 16);
        assert_eq!(s.index_heap_bytes(), 16384);

        // 17 distinct voxels (AIR + 1..=16) -> 8 bits/entry = 32 KiB.
        s.set(15, 0, 0, Voxel::new(16, 0, 15, 0));
        assert_eq!(s.palette_len(), 17);
        assert_eq!(s.index_heap_bytes(), 32768);

        // 256 distinct voxels (AIR + 1..=255) -> still 8 bits/entry = 32 KiB.
        for i in 17..=255u32 {
            let x = (i as usize) & 31;
            let z = ((i as usize) >> 5) & 31;
            s.set(x, 1, z, Voxel::new(i, 0, 15, 0));
        }
        assert_eq!(s.palette_len(), 256);
        assert_eq!(s.index_heap_bytes(), 32768);

        // 257 distinct voxels (AIR + 1..=256) -> 16 bits/entry = 64 KiB.
        s.set(0, 2, 0, Voxel::new(256, 0, 15, 0));
        assert_eq!(s.palette_len(), 257);
        assert_eq!(s.index_heap_bytes(), 65536);

        // Every voxel written before widening must survive intact.
        for i in 1..=16u32 {
            assert_eq!(s.get((i - 1) as usize, 0, 0), Voxel::new(i, 0, 15, 0));
        }
        for i in 17..=255u32 {
            let x = (i as usize) & 31;
            let z = ((i as usize) >> 5) & 31;
            assert_eq!(s.get(x, 1, z), Voxel::new(i, 0, 15, 0));
        }
        assert_eq!(s.get(0, 2, 0), Voxel::new(256, 0, 15, 0));

        // Overwriting back to 2 distinct voxels and compacting shrinks back to 4 KiB.
        for i in 2..=16u32 {
            s.set((i - 1) as usize, 0, 0, Voxel::AIR);
        }
        for i in 17..=255u32 {
            let x = (i as usize) & 31;
            let z = ((i as usize) >> 5) & 31;
            s.set(x, 1, z, Voxel::AIR);
        }
        s.set(0, 2, 0, Voxel::AIR);
        s.compact();
        assert_eq!(s.index_heap_bytes(), 4096);
        assert_eq!(s.get(0, 0, 0), Voxel::new(1, 0, 15, 0));
    }
}
