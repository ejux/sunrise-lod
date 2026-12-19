//! Far ring: a geometry clipmap of the world's seed past the LOD, out to the world border.
//!
//! Thirteen nested levels of `SIDE x SIDE` height samples, level `k` spaced `32 << k` blocks
//! (32 blocks to 131,072), each centred on the camera and snapped to two of its samples, so a
//! level's window covers `±255` samples and the next level's hole is exactly its window. Samples
//! come from the generator's terrain surface (`sloped_cheese`'s top, about half a block from the
//! real one) and the noise biome (`DetachedChunkGenerator::sample_surface_grid`), band-limited on coarse levels, in tiles of
//! `TILE x TILE` samples kept in memory while the window holds them and cached on disk per seed.
//!
//! The GPU holds each level as a toroidal (wrap-around) ring: world sample `(i, j)` lives in slot
//! `(i mod SIDE, j mod SIDE)`, so moving the window rewrites only the rows it enters (and, when
//! it moves along X, every row's entering columns). Each slot carries the low bits of its sample
//! coordinates, so the shader drops stale slots until their upload lands.
//!
//! Colours are DS's block and biome tint colours (`colors.rs`): the top block a biome's surface
//! rules usually paint, the stand-in forest canopy of `canopy.rs` (its leaves' colour, and on the
//! three finest levels its 5-8 block raise), and flat water at `y = 63` shaded by depth. Real LOD
//! columns (`DimensionLodStore` detail 5/6) overwrite the seed estimate where they exist.

use crate::canopy::{CanopyKind, canopy_for_biome};
use crate::colors::{block_color, water_surface_color};
use crate::lod::{LodSection, SectionPos};
use mod_api::{DetachedChunkGenerator, GenerationError};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

/// Clipmap levels at most: the last (131,072-block spacing) reaches past the world border. The
/// octree path uses the first 13 from 32 blocks; the GPU-resident path all 18 from 1 block.
pub const LEVELS: usize = 18;
/// Samples per side of one level.
pub const SIDE: usize = 511;
/// Samples from a level's centre to its edge.
pub const HALF: i32 = (SIDE as i32 - 1) / 2;
/// `log2` of the finest level's spacing on the octree path (32 blocks).
pub const BASE_SHIFT: u32 = 5;

/// `log2` of level 0's spacing: 1 block on the GPU-resident path (the ring is the whole LOD),
/// [`BASE_SHIFT`] otherwise.
pub fn base_shift() -> u32 {
    if gpu_resident() { 0 } else { BASE_SHIFT }
}

/// Levels in use at most (the coarsest is the same on both paths).
fn max_levels() -> usize {
    LEVELS - base_shift() as usize
}
/// Samples per side of a sampling and disk-cache tile.
pub const TILE: i32 = 32;
/// The top of the sea (vanilla sea level 63: water up to y = 62).
pub const SEA_TOP: f32 = 63.0;
/// Bytes per GPU sample: `height_u16 | tag << 16`, then `rgb | flags << 24`.
pub const SAMPLE_BYTES: usize = 8;
/// Bytes of one level's GPU ring.
pub const LEVEL_BYTES: u64 = (SIDE * SIDE * SAMPLE_BYTES) as u64;
/// Farthest block coordinate a sample may sit at (`ChunkPos.isValid`: ±1,875,000 chunks, less one).
const WORLD_LIMIT: i64 = 29_999_984;
/// Levels at or above this spacing sample band-limited noise (128 blocks and up).
const BAND_LIMIT_SHIFT: u32 = 7;
/// Levels below this get the canopy's 5-8 block raise (32, 64 and 128 blocks).
const CANOPY_RAISE_LEVELS: usize = 3;
/// Levels whose samples real LOD columns overwrite (32 to 256 blocks).
const REAL_LOD_LEVELS: usize = 4;

/// Sample flags (the GPU word's top byte).
pub const FLAG_VALID: u32 = 1;
pub const FLAG_WATER: u32 = 2;
pub const FLAG_REAL: u32 = 4;
pub const FLAG_CANOPY: u32 = 8;

/// The GPU-resident path (the default; `octree_lod` setting off). The ring's samples are generated and coloured
/// on the GPU straight into its level rings (`far_gen_gpu` ring jobs), never read back: the CPU
/// only chooses which tiles to dispatch ([`take_gpu_jobs`]) and remembers which it did.
pub fn gpu_resident() -> bool {
    GPU_RESIDENT.load(Ordering::Relaxed)
}

/// Set from the settings (`config::DhConfig::read_from_host`): the octree path unless the
/// settings were read and say otherwise.
static GPU_RESIDENT: AtomicBool = AtomicBool::new(false);

/// Switches the LOD source; on a change every level starts over (level 0's spacing and the
/// ring contents differ between the paths).
pub fn set_gpu_resident(on: bool) {
    if GPU_RESIDENT.swap(on, Ordering::Relaxed) == on {
        return;
    }
    let mut st = shared().state.lock().unwrap();
    st.epoch += 1;
    st.generation += 1;
    st.in_flight.clear();
    st.lod_changes.clear();
    for level in &mut st.levels {
        *level = Level::default();
    }
}

/// Whether level `k` samples band-limited noise.
pub fn band_limited(level: usize) -> bool {
    base_shift() + level as u32 >= BAND_LIMIT_SHIFT
}

/// The canopy word of the GPU colour table: leaves colour, ground coverage (1-255) on top; 0 for
/// biomes without a canopy.
pub fn canopy_lut(biome: &str) -> u32 {
    let Some(kind) = canopy_for_biome(biome) else {
        return 0;
    };
    let c = block_color(kind.leaves, biome, 0);
    let cover = (canopy_coverage(kind) * 255.0).round().clamp(1.0, 255.0) as u32;
    u32::from(c[0]) | u32::from(c[1]) << 8 | u32::from(c[2]) << 16 | cover << 24
}

/// Spacing of level `k` in blocks.
pub fn spacing(level: usize) -> i64 {
    1 << (base_shift() as usize + level)
}

/// Camera height above sea level at which `level` switches off: its whole window is then seen
/// from above half its reach, where the next level is fine enough.
pub fn level_off_altitude(level: usize) -> f64 {
    0.5 * f64::from(HALF) * spacing(level) as f64
}

/// The levels drawn for a reach of `far_blocks` (0 = off): up to the first whose window
/// reaches it, never more than [`LEVELS`].
pub fn level_count(far_blocks: u32) -> usize {
    if far_blocks == 0 {
        return 0;
    }
    (0..max_levels())
        .find(|&k| f64::from(HALF) * spacing(k) as f64 >= f64::from(far_blocks))
        .map_or(max_levels(), |k| k + 1)
}

/// Window centre of level `k` in its own sample units, snapped to an even sample so the next
/// finer level's window sits on this one's samples (offset by at most one sample).
pub fn window_center(level: usize, cam: f64) -> i64 {
    let s = spacing(level) as f64;
    2 * (cam / (2.0 * s)).round() as i64
}

/// Height encoding: `(h + 128) * 8` in 16 bits (−128 to 8064 blocks at 1/8 block).
pub fn encode_height(h: f32) -> u32 {
    ((h + 128.0) * 8.0).round().clamp(0.0, 65_535.0) as u32
}

pub fn decode_height(v: u32) -> f32 {
    (v & 0xFFFF) as f32 / 8.0 - 128.0
}

/// Low byte of each sample coordinate, so the shader can tell a slot's current sample from a
/// stale one.
pub const fn sample_tag(i: i64, j: i64) -> u32 {
    ((i & 0xFF) as u32) | (((j & 0xFF) as u32) << 8)
}

/// One coloured sample: height (blocks) and `rgb | flags << 24`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sample {
    pub height: f32,
    pub rgbf: u32,
}

impl Sample {
    pub const MISSING: Self = Self {
        height: 0.0,
        rgbf: 0,
    };

    pub fn new(height: f32, rgb: [u8; 3], flags: u32) -> Self {
        Self {
            height,
            rgbf: u32::from(rgb[0])
                | (u32::from(rgb[1]) << 8)
                | (u32::from(rgb[2]) << 16)
                | ((flags | FLAG_VALID) << 24),
        }
    }

    pub fn gpu_words(self, i: i64, j: i64) -> [u32; 2] {
        if self.rgbf >> 24 & FLAG_VALID == 0 {
            return [0, 0];
        }
        [
            encode_height(self.height) | sample_tag(i, j) << 16,
            self.rgbf,
        ]
    }
}

/// Sub-samples per sample along each axis: each sample averages the `SUPER x SUPER` points
/// at the centres of its footprint's quarters, so its colour and height are the ground it
/// covers rather than one point of it (no speckle or moire from single-point sampling).
pub const SUPER: i32 = 2;
/// Sub-samples per tile side.
pub const SUB_SIDE: i32 = TILE * SUPER;

/// A sampled tile before colouring: `SUB_SIDE x SUB_SIDE` sub-sample heights (`NAN`: none) and
/// palette indices (`u8::MAX`: none), row-major. A palette entry is a biome and, in `tops`, the
/// top block the generator's surface rules give there (empty: unknown, colour by biome).
#[derive(Clone, Debug, PartialEq)]
pub struct RawTile {
    pub palette: Vec<String>,
    pub tops: Vec<String>,
    pub heights: Vec<f32>,
    pub biomes: Vec<u8>,
}

impl RawTile {
    const MAGIC: &'static [u8; 4] = b"DSFR";
    // 3: heights from the sloped_cheese surface (2 had the preliminary one); 4: top blocks.
    const VERSION: u8 = 4;
    const CELLS: usize = (SUB_SIDE * SUB_SIDE) as usize;

    pub fn empty() -> Self {
        Self {
            palette: Vec::new(),
            tops: Vec::new(),
            heights: vec![f32::NAN; Self::CELLS],
            biomes: vec![u8::MAX; Self::CELLS],
        }
    }

    /// Sets sub-sample `idx`; false when the tile's palette is full (255 entries).
    pub fn put(&mut self, idx: usize, height: f32, biome: &str) -> bool {
        self.put_top(idx, height, biome, "")
    }

    /// [`Self::put`] with the top block (`""`: unknown).
    pub fn put_top(&mut self, idx: usize, height: f32, biome: &str, top: &str) -> bool {
        let found =
            (0..self.palette.len()).find(|&i| self.palette[i] == biome && self.top(i) == top);
        let id = match found {
            Some(i) => i,
            None if self.palette.len() < usize::from(u8::MAX) => {
                self.tops.resize(self.palette.len(), String::new());
                self.palette.push(biome.to_owned());
                self.tops.push(top.to_owned());
                self.palette.len() - 1
            }
            None => return false,
        };
        self.heights[idx] = height;
        self.biomes[idx] = id as u8;
        true
    }

    /// Palette entry `i`'s top block (`""`: unknown).
    pub fn top(&self, i: usize) -> &str {
        self.tops.get(i).map_or("", String::as_str)
    }

    /// Disk bytes: "DSFR", version, palette (biome, top block), then per sub-sample a u16 height
    /// ([`encode_height`], `0xFFFF` none) and a u8 biome.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + Self::CELLS * 3);
        out.extend_from_slice(Self::MAGIC);
        out.push(Self::VERSION);
        out.push(self.palette.len() as u8);
        for (i, name) in self.palette.iter().enumerate() {
            for b in [name.as_bytes(), self.top(i).as_bytes()] {
                out.push(b.len().min(255) as u8);
                out.extend_from_slice(&b[..b.len().min(255)]);
            }
        }
        for (h, b) in self.heights.iter().zip(&self.biomes) {
            let enc = if *b == u8::MAX || !h.is_finite() {
                0xFFFF
            } else {
                encode_height(*h).min(0xFFFE) as u16
            };
            out.extend_from_slice(&enc.to_le_bytes());
            out.push(*b);
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut at = 0usize;
        let mut take = |n: usize| {
            let s = bytes.get(at..at + n)?;
            at += n;
            Some(s)
        };
        if take(4)? != Self::MAGIC || take(1)?[0] != Self::VERSION {
            return None;
        }
        let names = take(1)?[0] as usize;
        let mut palette = Vec::with_capacity(names);
        let mut tops = Vec::with_capacity(names);
        for _ in 0..names {
            let len = take(1)?[0] as usize;
            palette.push(String::from_utf8(take(len)?.to_vec()).ok()?);
            let len = take(1)?[0] as usize;
            tops.push(String::from_utf8(take(len)?.to_vec()).ok()?);
        }
        let mut raw = Self {
            palette,
            tops,
            ..Self::empty()
        };
        for idx in 0..Self::CELLS {
            let h = u16::from_le_bytes(take(2)?.try_into().ok()?);
            let b = take(1)?[0];
            if h == 0xFFFF || b == u8::MAX {
                continue;
            }
            if usize::from(b) >= raw.palette.len() {
                return None;
            }
            raw.heights[idx] = decode_height(u32::from(h));
            raw.biomes[idx] = b;
        }
        if take(1).is_some() {
            return None;
        }
        Some(raw)
    }
}

/// The top block a biome's surface rules usually paint, at a surface height.
pub fn surface_block(biome: &str, height: f32) -> &'static str {
    let name = biome.strip_prefix("minecraft:").unwrap_or(biome);
    let has = |s: &str| name.contains(s);
    if has("frozen_peaks") || has("jagged_peaks") || has("snowy_slopes") || has("ice_spikes") {
        return "snow_block";
    }
    if has("snowy") || has("frozen") || has("grove") {
        return "snow_block";
    }
    if has("badlands") {
        return "red_sand";
    }
    if has("desert") || has("beach") || has("warm_ocean") {
        return "sand";
    }
    if has("stony") || has("dripstone") {
        return "stone";
    }
    if has("gravelly") {
        return "gravel";
    }
    if has("mushroom") {
        return "mycelium";
    }
    if has("ocean") || has("river") {
        return if height < SEA_TOP - 12.0 {
            "gravel"
        } else {
            "sand"
        };
    }
    if has("mangrove") || has("swamp") {
        return "mud";
    }
    if height > 230.0 {
        return "snow_block";
    }
    if height > 190.0 {
        return "stone";
    }
    "grass_block"
}

/// Fraction of ground a canopy kind's crowns cover (as `canopy.rs` rolls against).
fn canopy_coverage(kind: CanopyKind) -> f32 {
    let side = 2 * kind.radius + 1;
    ((side * side - 4) as f32 / (kind.spacing * kind.spacing) as f32).min(0.95)
}

fn mix_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    std::array::from_fn(|c| {
        (f32::from(a[c]) + (f32::from(b[c]) - f32::from(a[c])) * t).round() as u8
    })
}

/// Colours one sample of level `level` at world block `(x, z)`.
pub fn color_sample(level: usize, x: i64, z: i64, height: f32, biome: &str) -> Sample {
    color_sample_top(level, x, z, height, biome, "")
}

/// [`color_sample`] with the top block the surface rules give (`""`: the biome's usual one).
pub fn color_sample_top(
    level: usize,
    x: i64,
    z: i64,
    height: f32,
    biome: &str,
    top: &str,
) -> Sample {
    if height < SEA_TOP && top == "minecraft:ice" {
        // Frozen sea (`freeze_top_layer`): its ice is the top block, at sea level.
        return Sample::new(SEA_TOP, block_color(top, biome, 0), 0);
    }
    if height < SEA_TOP {
        // The sea floor's height and the water's own colour (ds_far_gen.csh's twin): the far
        // ring draws the floor under a translucent surface of this colour at SEA_TOP.
        return Sample::new(height, water_surface_color(biome, 0), FLAG_WATER);
    }
    let ground = block_color(
        if top.is_empty() {
            surface_block(biome, height)
        } else {
            top
        },
        biome,
        0,
    );
    let Some(kind) = canopy_for_biome(biome) else {
        return Sample::new(height, ground, 0);
    };
    let leaves = block_color(kind.leaves, biome, 0);
    if level < CANOPY_RAISE_LEVELS {
        // `canopy.rs`'s coarse roll: covered samples are leaves, raised 5-8 blocks.
        let step = spacing(level) as i32;
        if let Some((_, top)) =
            crate::canopy::canopy_run(kind, x as i32, z as i32, step, height as i32)
        {
            let raise = (top as f32 - height).clamp(5.0, 8.0);
            return Sample::new(height + raise, leaves, FLAG_CANOPY);
        }
        return Sample::new(height, ground, 0);
    }
    Sample::new(
        height,
        mix_rgb(ground, leaves, canopy_coverage(kind)),
        FLAG_CANOPY,
    )
}

/// World offset of sub-sample `a` (0..SUPER) from its sample, in blocks: the centres of the
/// footprint's `SUPER` equal parts, `s * ((a + 0.5) / SUPER - 0.5)`.
pub fn sub_offset(s: i64, a: i32) -> i64 {
    (s * i64::from(2 * a + 1 - SUPER)).div_euclid(2 * i64::from(SUPER))
}

/// Colours a raw tile of level `level` whose sample `(0, 0)` is world sample `(i0, j0)`: each
/// cell takes the most common coloured sub-sample under it (the first on a tie), never a mean of
/// colours, so a cell is one block-like colour; its height is the mean of the sub-samples of
/// that colour. Water cells are flat at y = 63.
pub fn color_tile(level: usize, i0: i64, j0: i64, raw: &RawTile) -> Vec<Sample> {
    let s = spacing(level);
    let sub = SUPER as usize;
    (0..(TILE * TILE) as usize)
        .map(|n| {
            let (di, dj) = (n % TILE as usize, n / TILE as usize);
            let mut found: Vec<(Sample, u32, f32)> = Vec::with_capacity(sub * sub);
            for b in 0..sub {
                for a in 0..sub {
                    let idx = (dj * sub + b) * SUB_SIDE as usize + di * sub + a;
                    let biome = raw.biomes[idx];
                    let height = raw.heights[idx];
                    if biome == u8::MAX || !height.is_finite() {
                        continue;
                    }
                    let x = (i0 + di as i64) * s + sub_offset(s, a as i32);
                    let z = (j0 + dj as i64) * s + sub_offset(s, b as i32);
                    let b = biome as usize;
                    let one = color_sample_top(level, x, z, height, &raw.palette[b], raw.top(b));
                    // Water counts as one colour (its depth shading varies per sub-sample).
                    let same = |f: &Sample| {
                        f.rgbf == one.rgbf || (f.rgbf >> 24) & one.rgbf >> 24 & FLAG_WATER != 0
                    };
                    match found.iter_mut().find(|(f, _, _)| same(f)) {
                        Some(entry) => {
                            entry.1 += 1;
                            entry.2 += one.height;
                        }
                        None => found.push((one, 1, one.height)),
                    }
                }
            }
            let mut best: Option<&(Sample, u32, f32)> = None;
            for entry in &found {
                if best.is_none_or(|b| entry.1 > b.1) {
                    best = Some(entry);
                }
            }
            match best {
                None => Sample::MISSING,
                Some((sample, count, sum)) => {
                    let f = sample.rgbf >> 24;
                    let rgb = std::array::from_fn(|c| ((sample.rgbf >> (8 * c)) & 0xFF) as u8);
                    // Water too: its height is the sea floor's, under the surface pass.
                    Sample::new(sum / *count as f32, rgb, f)
                }
            }
        })
        .collect()
}

/// Overwrites samples with the real LOD columns under them (detail 5 on the finest level,
/// detail 6 above), returning whether any changed.
pub fn overlay_real_lod(
    level: usize,
    i0: i64,
    j0: i64,
    samples: &mut [Sample],
    sections: &HashMap<SectionPos, LodSection>,
) -> bool {
    let s = spacing(level);
    let detail = if level == 0 { 5 } else { 6 };
    let mut changed = false;
    for (n, sample) in samples.iter_mut().enumerate() {
        let x = (i0 + (n % TILE as usize) as i64) * s;
        let z = (j0 + (n / TILE as usize) as i64) * s;
        let (Ok(bx), Ok(bz)) = (i32::try_from(x), i32::try_from(z)) else {
            continue;
        };
        let pos = SectionPos::from_block(detail, bx, bz);
        let Some(section) = sections.get(&pos) else {
            continue;
        };
        let (cx, cz) = pos.local_cell(bx, bz);
        let col = section.get(cx, cz);
        let real = if col.has_fluid() && (!col.has_solid() || col.fluid_top_y > col.solid_top_y) {
            let rgb = [col.fluid_rgba[0], col.fluid_rgba[1], col.fluid_rgba[2]];
            Sample::new(f32::from(col.fluid_top_y), rgb, FLAG_WATER | FLAG_REAL)
        } else if col.has_solid() {
            let rgb = [col.solid_rgba[0], col.solid_rgba[1], col.solid_rgba[2]];
            Sample::new(f32::from(col.solid_top_y), rgb, FLAG_REAL)
        } else {
            continue;
        };
        if *sample != real {
            *sample = real;
            changed = true;
        }
    }
    changed
}

/// Tile key: level and tile coordinates (tile `(tx, tz)` holds samples
/// `[tx * TILE, tx * TILE + TILE)` along each axis).
pub type TileKey = (u8, i32, i32);

/// The tiles level `level` needs for a window centred on `center` (its sample units):
/// every tile touching the window, less those wholly inside `hole` (inclusive sample range
/// `[lo, hi]` per axis, already shrunk by the overlap) and those wholly past the world border.
pub fn needed_tiles(level: usize, center: [i64; 2], hole: Option<[i64; 4]>) -> Vec<(i32, i32)> {
    let s = spacing(level);
    let limit = WORLD_LIMIT / s;
    let t = i64::from(TILE);
    let range = |c: i64| {
        let lo = (c - i64::from(HALF)).max(-limit - t);
        let hi = (c + i64::from(HALF)).min(limit + t);
        (lo.div_euclid(t), hi.div_euclid(t))
    };
    let ((tx0, tx1), (tz0, tz1)) = (range(center[0]), range(center[1]));
    let mut out = Vec::new();
    for tz in tz0..=tz1 {
        for tx in tx0..=tx1 {
            let (i0, j0) = (tx * t, tz * t);
            // Only vertices strictly inside the hole serve no cell outside it.
            if let Some([hx0, hz0, hx1, hz1]) = hole
                && i0 > hx0
                && i0 + t - 1 < hx1
                && j0 > hz0
                && j0 + t - 1 < hz1
            {
                continue;
            }
            if i0 > limit || i0 + t - 1 < -limit || j0 > limit || j0 + t - 1 < -limit {
                continue;
            }
            out.push((tx as i32, tz as i32));
        }
    }
    out
}

/// Level `level`'s hole in its own sample units: the next finer level's window shrunk by one of
/// that level's samples (so the two overlap and no crack shows), as `[x0, z0, x1, z1]`.
pub fn hole_of(level: usize, cam: [f64; 2]) -> Option<[i64; 4]> {
    let inner = level.checked_sub(1)?;
    let c = [window_center(inner, cam[0]), window_center(inner, cam[1])];
    // Inner samples `[c - HALF + 1, c + HALF - 1]` in this level's units (halved, inward).
    let lo = |c: i64| (c - i64::from(HALF) + 1 + 1).div_euclid(2);
    let hi = |c: i64| (c + i64::from(HALF) - 1).div_euclid(2);
    Some([lo(c[0]), lo(c[1]), hi(c[0]), hi(c[1])])
}

/// What the renderer needs to know about the view.
#[derive(Clone, Debug, PartialEq)]
pub struct View {
    pub dimension: String,
    pub camera: [f64; 3],
    /// Levels in use (0 = far ring off).
    pub levels: usize,
    /// Half-width of vanilla's loaded square in blocks: the ring draws nothing over it.
    pub vanilla_blocks: f64,
    /// Horizontal look direction (x, z; unit, or zero when unknown) and the cosine of the
    /// half-angle a tile counts as on screen within: on-screen tiles are sampled first.
    pub look: [f64; 3],
}

/// A level's CPU state: the tiles its window holds and which GPU ring rows need uploading.
#[derive(Default)]
struct Level {
    center: Option<[i64; 2]>,
    active: bool,
    hole: Option<[i64; 4]>,
    /// GPU-resident path: the finer level's window in this level's samples while that level
    /// draws ([`hole_of`]); cells under its written tiles are hidden, the rest still drawn.
    finer_hole: Option<[i64; 4]>,
    /// GPU-resident path: the strips its window gained since the last frame, dispatched first.
    strips: Vec<GpuJob>,
    tiles: HashMap<(i32, i32), Arc<Vec<Sample>>>,
    /// GPU-resident path: written tiles to write again, after the missing ones (the canopy
    /// colours changed); they keep drawing meanwhile.
    stale: HashSet<(i32, i32)>,
    dirty_rows: Vec<bool>,
    any_dirty: bool,
    /// Samples taken (not from disk) and their total time, for the status line and the doc.
    sampled: u64,
    sample_ns: u64,
    from_disk: u64,
}

impl Level {
    fn mark_rows(&mut self, j0: i64, j1: i64) {
        if self.dirty_rows.len() != SIDE {
            self.dirty_rows = vec![false; SIDE];
        }
        for j in j0..=j1 {
            self.dirty_rows[j.rem_euclid(SIDE as i64) as usize] = true;
        }
        self.any_dirty = true;
    }

    fn mark_all(&mut self) {
        self.dirty_rows = vec![true; SIDE];
        self.any_dirty = true;
    }
}

/// Generator and cache directory of the dimension being viewed.
#[derive(Clone)]
struct Source {
    dimension: String,
    generator: DetachedChunkGenerator,
    cache_dir: Option<PathBuf>,
}

#[derive(Default)]
struct State {
    view: Option<View>,
    source: Option<Source>,
    /// Bumped on every dimension or world change; finished tiles of an older epoch are dropped.
    epoch: u64,
    levels: Vec<Level>,
    in_flight: HashSet<TileKey>,
    /// Block rectangles `[x0, z0, x1, z1]` whose real LOD columns changed.
    lod_changes: Vec<[i64; 4]>,
    /// GPU-resident path: when the windows last jumped (a /tp), see [`since_jump`].
    jumped: Option<std::time::Instant>,
    /// Bumped whenever a level's tiles, window, activity or holes change: the per-frame
    /// derived state below is only recomputed when it moved.
    generation: u64,
    /// [`take_uploads`]' per-level `(ready, finer tile bits, gpu complete)` at a generation.
    draw_cache: Option<(u64, Vec<(bool, [u32; 32], bool)>)>,
    /// Whether any tile was missing ([`missing_tiles`] non-empty) at a generation.
    missing_cache: Option<(u64, bool)>,
    /// `DS_FAR_GEN_VERIFY`: GPU-resident ring tiles to sample again through the compared
    /// readback path, and how many each level has had.
    verify: Vec<TileKey>,
    verified: [u32; LEVELS],
}

/// Ring tiles per level that verify mode samples again (the ring has no readback).
const VERIFY_PER_LEVEL: u32 = 8;

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
    stop: AtomicBool,
}

fn shared() -> &'static Arc<Shared> {
    static SHARED: OnceLock<Arc<Shared>> = OnceLock::new();
    SHARED.get_or_init(|| {
        Arc::new(Shared {
            state: Mutex::new(State {
                levels: (0..LEVELS).map(|_| Level::default()).collect(),
                ..State::default()
            }),
            wake: Condvar::new(),
            stop: AtomicBool::new(false),
        })
    })
}

static WORKERS: Mutex<Vec<JoinHandle<()>>> = Mutex::new(Vec::new());
/// Sampling threads (below normal priority, as the LOD generators): all cores but two, which
/// stay with the game and the server.
fn worker_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(2, |n| n.get().saturating_sub(2))
        .clamp(2, 14)
}

fn ensure_workers() {
    let mut workers = WORKERS.lock().unwrap();
    if !workers.is_empty() {
        return;
    }
    shared().stop.store(false, Ordering::Relaxed);
    for n in 0..worker_threads() {
        let sh = Arc::clone(shared());
        if let Ok(h) = std::thread::Builder::new()
            .name(format!("ds-far-ring-{n}"))
            .spawn(move || worker_loop(&sh))
        {
            workers.push(h);
        }
    }
}

/// Stops the sampling threads and forgets everything (world close).
pub fn shutdown() {
    let sh = shared();
    sh.stop.store(true, Ordering::Relaxed);
    sh.wake.notify_all();
    let handles: Vec<_> = WORKERS.lock().unwrap().drain(..).collect();
    for h in handles {
        let _ = h.join();
    }
    let mut st = sh.state.lock().unwrap();
    let epoch = st.epoch + 1;
    *st = State {
        levels: (0..LEVELS).map(|_| Level::default()).collect(),
        epoch,
        ..State::default()
    };
}

/// Server side: the viewed dimension's generator and cache directory (`<world>/data/
/// distantsunrises/far_ring/<seed>/<dimension>`). Cheap when nothing changed.
pub fn provide_source(
    dimension: &str,
    world_dir: Option<&std::path::Path>,
    seed: Option<i64>,
    generator: impl FnOnce() -> Option<DetachedChunkGenerator>,
    block_key: &dyn Fn(&str) -> Option<mod_api::BlockKey>,
    default_state: &dyn Fn(mod_api::BlockKey) -> Option<mod_api::BlockState>,
) {
    let sh = shared();
    {
        let st = sh.state.lock().unwrap();
        let wanted = st
            .view
            .as_ref()
            .is_some_and(|v| v.dimension == dimension && v.levels > 0);
        let have = st.source.as_ref().is_some_and(|s| s.dimension == dimension);
        if !wanted || have {
            return;
        }
    }
    let Some(generator) = generator() else {
        return;
    };
    let cache_dir = world_dir.map(|w| {
        w.join("data/distantsunrises/far_ring")
            .join(seed.map_or_else(|| "unknown".to_owned(), |s| s.to_string()))
            .join(dimension.replace([':', '/'], "_"))
    });
    if std::env::var_os("DS_FAR_ACCURACY").is_some() {
        let g = generator.clone();
        std::thread::spawn(move || report_accuracy(&g));
    }
    crate::vegetation::provide(&generator, cache_dir.clone(), dimension, block_key);
    if gpu_resident() {
        crate::tree_lod::provide(
            &generator,
            dimension,
            cache_dir.clone(),
            block_key,
            default_state,
        );
    }
    ensure_workers();
    let mut st = sh.state.lock().unwrap();
    st.source = Some(Source {
        dimension: dimension.to_owned(),
        generator,
        cache_dir,
    });
    sh.wake.notify_all();
}

/// `DS_FAR_ACCURACY` diagnostic: the far ring's surface estimate (unfiltered, as level 0 samples
/// it) against the real column (`sample_column_grid`, exact) on 32 x 32 blocks at a few places,
/// near spawn and far out. Logs signed mean, mean and max |difference| and the biome agreement.
fn report_accuracy(g: &DetachedChunkGenerator) {
    use mod_api::ColumnGridQuality;
    const SIDE: usize = 32;
    for origin in [[0, 0], [1000, 1000], [-3000, 2000], [10_000, -10_000], [100_000, 100_000]] {
        let (Ok(est), Ok(real)) = (
            g.sample_surface_grid(origin, 1, SIDE, false),
            g.sample_column_grid(origin, 1, SIDE, ColumnGridQuality::Exact),
        ) else {
            eprintln!("DS_FAR_ACCURACY {origin:?}: sampling failed");
            continue;
        };
        let (mut n, mut sum, mut abs, mut max, mut biome_ok) = (0, 0.0f64, 0.0f64, 0.0f64, 0);
        for dz in 0..SIDE {
            for dx in 0..SIDE {
                let (Some(h), Some(y)) = (est.height(dx, dz), real.column_surface_y(dx, dz)) else {
                    continue;
                };
                // The ring's top face (whole blocks, as `far_height`) against the real one.
                let d = f64::from((h + 0.5).floor()) - f64::from(y);
                n += 1;
                sum += d;
                abs += d.abs();
                max = max.max(d.abs());
                if est.biome(dx, dz).map(|b| b.identifier().to_string())
                    == real.column_biome(dx, dz).map(|b| b.identifier().to_string())
                {
                    biome_ok += 1;
                }
            }
        }
        let n_f = f64::from(n.max(1));
        eprintln!(
            "DS_FAR_ACCURACY {origin:?}: n={n} mean={:.1} mean_abs={:.1} max_abs={max:.0} biome={:.0}% e.g. est={:?} real={:?}",
            sum / n_f,
            abs / n_f,
            100.0 * f64::from(biome_ok) / n_f,
            est.height(0, 0),
            real.column_surface_y(0, 0),
        );
    }
}

/// GPU-resident path: the written tiles of a level as bits `(tx & 31) + 32 * (tz & 31)` (its
/// window spans at most 17 tiles a side, so no two of its tiles share a bit).
fn tile_bits(tiles: &std::collections::HashSet<(i32, i32)>) -> [u32; 32] {
    let mut bits = [0u32; 32];
    for &(tx, tz) in tiles {
        let bit = (tx & 31) as usize + 32 * (tz & 31) as usize;
        bits[bit / 32] |= 1 << (bit % 32);
    }
    bits
}

/// GPU-resident path: per level, the tiles drawn there by it or by finer levels: its written
/// tiles, and those under its finer window whose four finer tiles are drawn. A level skips
/// generating tiles its finer level covers, so its written tiles alone left the next coarser
/// level drawing over them too (a second translucent water surface: the far water's square).
fn drawn_tiles(st: &State) -> Vec<std::collections::HashSet<(i32, i32)>> {
    let mut out: Vec<std::collections::HashSet<(i32, i32)>> = Vec::with_capacity(LEVELS);
    for (k, level) in st.levels.iter().enumerate() {
        let mut set: std::collections::HashSet<(i32, i32)> = level.tiles.keys().copied().collect();
        if let (Some(c), Some(finer)) = (level.center, k.checked_sub(1).map(|j| &out[j])) {
            for t in needed_tiles(k, c, None) {
                if center_tile(level, t)
                    && (0..4).all(|n| finer.contains(&(t.0 * 2 + (n & 1), t.1 * 2 + (n >> 1))))
                {
                    set.insert(t);
                }
            }
        }
        out.push(set);
    }
    out
}

/// GPU-resident path: `level` is active and every cell outside its finer level's window is
/// written (so the next coarser level can skip its centre cells).
fn gpu_complete(level: &Level, k: usize) -> bool {
    level.active
        && level.center.is_some_and(|c| {
            needed_tiles(k, c, level.finer_hole)
                .iter()
                .all(|t| level.tiles.contains_key(t))
        })
}

/// Level `k`'s tile wholly inside its finer level's window, which has written the four finer
/// tiles over it: nothing of it would show.
fn covered_by_finer(st: &State, k: usize, tile: (i32, i32)) -> bool {
    let finer = &st.levels[k.saturating_sub(1)].tiles;
    k > 0
        && center_tile(&st.levels[k], tile)
        && (0..4).all(|n| finer.contains_key(&(tile.0 * 2 + (n & 1), tile.1 * 2 + (n >> 1))))
}

/// True when `level` (index `k`) is active and holds every tile it needs.
fn level_complete(level: &Level, k: usize) -> bool {
    level.active
        && level.center.is_some_and(|c| {
            needed_tiles(k, c, level.hole)
                .iter()
                .all(|t| level.tiles.contains_key(t))
        })
}

/// Every level starts over (the canopy a biome draws changed): rings refill from scratch. On
/// the GPU-resident path only the levels that draw canopy (spacing over 4) are written again,
/// after the missing tiles, and keep drawing until then (a restart cost a whole extra fill).
pub fn restart_levels() {
    let mut st = shared().state.lock().unwrap();
    st.generation += 1;
    if gpu_resident() {
        for (k, level) in st.levels.iter_mut().enumerate() {
            if spacing(k) > 4 {
                let Level { tiles, stale, .. } = level;
                stale.extend(tiles.keys().copied());
            }
        }
        return;
    }
    st.epoch += 1;
    st.in_flight.clear();
    st.lod_changes.clear();
    for level in &mut st.levels {
        *level = Level::default();
    }
}

/// Client side, every tick: where the camera is and how far the ring reaches. Moves each
/// level's window, dropping the tiles it leaves and marking the rows it enters.
pub fn update_view(view: View) {
    crate::vegetation::set_center(view.camera[0], view.camera[2]);
    if gpu_resident() {
        crate::tree_lod::set_camera(view.camera, view.vanilla_blocks, view.look);
    }
    let sh = shared();
    let mut st = sh.state.lock().unwrap();
    let changed_dim = st
        .view
        .as_ref()
        .is_none_or(|v| v.dimension != view.dimension);
    if changed_dim {
        // The GPU rings hold the old dimension's samples, valid tags and all: dropped, not drawn.
        if st.view.is_some() {
            RINGS_STALE.store(true, Ordering::Relaxed);
        }
        st.epoch += 1;
        st.source = None;
        st.in_flight.clear();
        st.lod_changes.clear();
        for level in &mut st.levels {
            *level = Level::default();
        }
    }
    let altitude = (view.camera[1] - f64::from(SEA_TOP)).max(0.0);
    let cam = [view.camera[0], view.camera[2]];
    let mut woke = changed_dim;
    let mut moved = false;
    let mut jumped = false;
    for k in 0..LEVELS {
        let active = k < view.levels && (altitude < level_off_altitude(k) || k + 1 == view.levels);
        // A level fills its hole once the finer level is about to switch off.
        let inner_active =
            k > 0 && k - 1 < view.levels && altitude < 0.6 * level_off_altitude(k - 1);
        // The finer level must also hold all its tiles: the fill runs coarse first, so until
        // then this level covers the hole itself (no sky showing through).
        let hole = if inner_active && !gpu_resident() && level_complete(&st.levels[k - 1], k - 1) {
            hole_of(k, cam)
        } else {
            None
        };
        let finer_hole = if inner_active && gpu_resident() {
            hole_of(k, cam)
        } else {
            None
        };
        let center = [window_center(k, cam[0]), window_center(k, cam[1])];
        let level = &mut st.levels[k];
        woke |= level.active != active || level.hole != hole;
        moved |= level.finer_hole != finer_hole;
        level.active = active;
        level.hole = hole;
        level.finer_hole = finer_hole;
        if level.center == Some(center) {
            continue;
        }
        woke = true;
        let old = level.center.replace(center);
        let t = i64::from(TILE);
        let inside = |tx: i32, tz: i32, c: [i64; 2]| {
            let (i0, j0) = (i64::from(tx) * t, i64::from(tz) * t);
            i0 + t > c[0] - i64::from(HALF)
                && i0 <= c[0] + i64::from(HALF)
                && j0 + t > c[1] - i64::from(HALF)
                && j0 <= c[1] + i64::from(HALF)
        };
        level.tiles.retain(|&(tx, tz), _| inside(tx, tz, center));
        let Level { tiles, stale, .. } = level;
        stale.retain(|t| tiles.contains_key(t));
        if gpu_resident() {
            // A written tile holds the cells that were inside the window: on a small move it
            // stays written once the strip the window gained is (dispatched first, this frame);
            // on a jump every tile is redone.
            let near = old.filter(|o| {
                (o[0] - center[0]).abs() < i64::from(HALF) / 2
                    && (o[1] - center[1]).abs() < i64::from(HALF) / 2
            });
            match near {
                Some(o) => level.strips.extend(entered_strips(k, o, center)),
                None => {
                    level.tiles.clear();
                    level.stale.clear();
                    level.strips.clear();
                    jumped = true;
                }
            }
        }
        match old {
            Some(o) if o[0] == center[0] => {
                // Only rows entered: the slots of rows the window gained.
                let (lo, hi) = if center[1] > o[1] {
                    (o[1] + i64::from(HALF) + 1, center[1] + i64::from(HALF))
                } else {
                    (center[1] - i64::from(HALF), o[1] - i64::from(HALF) - 1)
                };
                level.mark_rows(lo, hi);
            }
            _ => level.mark_all(),
        }
    }
    if jumped {
        st.jumped = Some(std::time::Instant::now());
    }
    if woke || moved {
        st.generation += 1;
    }
    st.view = Some(view);
    if woke {
        sh.wake.notify_all();
    }
}

/// Notes that the real LOD columns of these column-store sections changed.
pub fn note_lod_sections(dimension: &str, sections: &[SectionPos]) {
    if gpu_resident() {
        return;
    }
    let sh = shared();
    let mut st = sh.state.lock().unwrap();
    if st
        .view
        .as_ref()
        .is_none_or(|v| v.dimension != dimension || v.levels == 0)
    {
        return;
    }
    for p in sections.iter().filter(|p| p.detail >= 5) {
        let (x, z) = p.block_origin();
        let span = i64::from(p.block_span());
        st.lod_changes.push([
            i64::from(x),
            i64::from(z),
            i64::from(x) + span,
            i64::from(z) + span,
        ]);
    }
    if !st.lod_changes.is_empty() {
        sh.wake.notify_all();
    }
}

/// One level's rows to upload this frame: `(level, ring row, bytes)`.
pub struct RowUpload {
    pub level: usize,
    pub row: usize,
    pub bytes: Vec<u8>,
}

/// What a frame draws: per level, whether it is drawn, its window origin and its hole.
#[derive(Clone, Copy, Debug, Default)]
pub struct LevelDraw {
    pub active: bool,
    /// World sample coordinates of window sample `(0, 0)`.
    pub origin: [i64; 2],
    pub hole: Option<[i64; 4]>,
    /// GPU-resident path: the finer level's written tiles, bit `(tx & 31) + 32 * (tz & 31)`
    /// (cells inside `hole` are hidden only over these).
    pub finer_tiles: [u32; 32],
    /// Draw the centre cells too: the finer level misses tiles.
    pub all_cells: bool,
    /// The water surface's hole: wherever the finer level draws at all. The ground keeps
    /// drawing under a finer level that is about to switch off (no gaps while it does), but a
    /// second translucent surface there doubles the water (the far water's bluer square).
    pub water_hole: Option<[i64; 4]>,
}

/// Takes up to `max_rows` dirty ring rows (finest levels first) and the levels' draw state.
pub fn take_uploads(max_rows: usize) -> (Vec<RowUpload>, [LevelDraw; LEVELS]) {
    let sh = shared();
    let mut st = sh.state.lock().unwrap();
    let mut draws = [LevelDraw::default(); LEVELS];
    let mut out = Vec::new();
    let cam = st
        .view
        .as_ref()
        .map_or([0.0; 2], |v| [v.camera[0], v.camera[2]]);
    let gpu = gpu_resident();
    let generation = st.generation;
    if st.draw_cache.as_ref().is_none_or(|(g, _)| *g != generation) {
        // A finer level cuts a hole in the next coarser one only once it holds every tile it
        // needs: the fill runs coarse first, and a hole over missing tiles would show sky. (The
        // GPU-resident path cuts by written tiles instead and needs no `ready`.)
        let drawn = if gpu { drawn_tiles(&st) } else { Vec::new() };
        let derived = st
            .levels
            .iter()
            .enumerate()
            .map(|(k, l)| {
                if gpu {
                    (false, tile_bits(&drawn[k]), gpu_complete(l, k))
                } else {
                    (level_complete(l, k), [0; 32], false)
                }
            })
            .collect();
        st.draw_cache = Some((generation, derived));
    }
    let derived = st.draw_cache.as_ref().map(|(_, d)| d.clone()).unwrap_or_default();
    let ready: Vec<bool> = derived.iter().map(|d| d.0).collect();
    let finer: Vec<([u32; 32], bool)> = derived.iter().map(|d| (d.1, d.2)).collect();
    let active: Vec<bool> = st.levels.iter().map(|l| l.active).collect();
    for (k, level) in st.levels.iter_mut().enumerate() {
        let Some(c) = level.center else {
            continue;
        };
        let origin = [c[0] - i64::from(HALF), c[1] - i64::from(HALF)];
        // Cut out wherever the finer level draws. (On the GPU path `finer_hole`, the hole the
        // fill skips, closes early, while the finer level is about to switch off, so that this
        // level's centre is written by then; drawing that centre meanwhile put two levels over
        // the same ground, the finer one's crowns poking through the coarser cells, at every
        // flying height in [0.6, 1] of a level's switch-off altitude. The finer level's written
        // tiles still decide which cells hide.)
        let hole = if gpu {
            (k > 0 && active[k - 1]).then(|| hole_of(k, cam)).flatten()
        } else {
            (k > 0 && ready[k - 1]).then(|| hole_of(k, cam)).flatten()
        };
        draws[k] = LevelDraw {
            water_hole: if gpu && k > 0 && active[k - 1] {
                hole_of(k, cam)
            } else {
                hole
            },
            active: level.active,
            origin,
            // Cut out where the finer level draws.
            hole,
            finer_tiles: if gpu && k > 0 {
                finer[k - 1].0
            } else {
                [0; 32]
            },
            all_cells: gpu && k > 0 && !finer[k - 1].1,
        };
        if !level.any_dirty || out.len() >= max_rows || gpu_resident() {
            continue;
        }
        let mut remaining = false;
        for row in 0..SIDE {
            if !level.dirty_rows[row] {
                continue;
            }
            if out.len() >= max_rows {
                remaining = true;
                break;
            }
            level.dirty_rows[row] = false;
            out.push(RowUpload {
                level: k,
                row,
                bytes: row_bytes(level, origin, row),
            });
        }
        level.any_dirty = remaining;
    }
    (out, draws)
}

/// A level's GPU ring was lost (a failed write released it): upload all its rows again into the
/// new one.
pub fn mark_level_dirty(level: usize) {
    let mut st = shared().state.lock().unwrap();
    if let Some(l) = st.levels.get_mut(level) {
        l.mark_all();
    }
}

/// The GPU bytes of ring row `row` for a window starting at world sample `origin`.
fn row_bytes(level: &Level, origin: [i64; 2], row: usize) -> Vec<u8> {
    let side = SIDE as i64;
    let j = origin[1] + (row as i64 - origin[1]).rem_euclid(side);
    let t = i64::from(TILE);
    let mut bytes = vec![0u8; SIDE * SAMPLE_BYTES];
    for slot in 0..SIDE {
        let i = origin[0] + (slot as i64 - origin[0]).rem_euclid(side);
        let key = (i.div_euclid(t) as i32, j.div_euclid(t) as i32);
        let Some(tile) = level.tiles.get(&key) else {
            continue;
        };
        let n = (j.rem_euclid(t) * t + i.rem_euclid(t)) as usize;
        let [a, b] = tile[n].gpu_words(i, j);
        bytes[slot * 8..slot * 8 + 4].copy_from_slice(&a.to_le_bytes());
        bytes[slot * 8 + 4..slot * 8 + 8].copy_from_slice(&b.to_le_bytes());
    }
    bytes
}

/// One GPU ring job: level `level`'s samples `[i0, i0 + w) x [j0, j0 + h)`, all inside its window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuJob {
    pub level: usize,
    pub i0: i64,
    pub j0: i64,
    pub w: u32,
    pub h: u32,
}

/// The marker a GPU-written tile keeps in `Level::tiles` (its samples live on the GPU only).
fn gpu_written() -> Arc<Vec<Sample>> {
    static W: OnceLock<Arc<Vec<Sample>>> = OnceLock::new();
    Arc::clone(W.get_or_init(|| Arc::new(Vec::new())))
}

/// The missing tiles of every active level, `(priority, level, tile)`, nearest first in each
/// level's own cells (every level's ring fills inside out at once).
fn missing_tiles(st: &State) -> Vec<(u64, usize, (i32, i32))> {
    let Some(view) = st.view.as_ref() else {
        return Vec::new();
    };
    let cam = [view.camera[0], view.camera[2]];
    let mut out = Vec::new();
    for (k, level) in st.levels.iter().enumerate() {
        let Some(center) = level.center.filter(|_| level.active) else {
            continue;
        };
        let s = spacing(k) as f64;
        let half = f64::from(TILE) * 0.5;
        for t in needed_tiles(k, center, level.hole) {
            let held = level.tiles.contains_key(&t);
            let redo = held && level.stale.contains(&t);
            if (held && !redo) || covered_by_finer(st, k, t) {
                continue;
            }
            let dx = (f64::from(t.0) * f64::from(TILE) + half) * s - cam[0];
            let dz = (f64::from(t.1) * f64::from(TILE) + half) * s - cam[1];
            // Under the finer window this level only stands in for the finer one: after it.
            let defer = if level.finer_hole.is_some() && center_tile(level, t) {
                4.0
            } else {
                1.0
            };
            let d = dx.hypot(dz);
            // Off screen (outside the view cone, past the nearest couple of tiles): after.
            let off = d > 2.0 * f64::from(TILE) * s
                && dx * view.look[0] + dz * view.look[1] < view.look[2] * d;
            let behind = if off { 4.0 } else { 1.0 };
            let later = if redo { 64.0 } else { 1.0 };
            out.push(((later * defer * behind * d / s) as u64, k, t));
        }
    }
    out.sort_unstable();
    out
}

/// Whether a tile lies wholly inside `level`'s finer window.
fn center_tile(level: &Level, tile: (i32, i32)) -> bool {
    let Some([hx0, hz0, hx1, hz1]) = level.finer_hole else {
        return false;
    };
    let t = i64::from(TILE);
    let (i0, j0) = (i64::from(tile.0) * t, i64::from(tile.1) * t);
    i0 > hx0 && i0 + t - 1 < hx1 && j0 > hz0 && j0 + t - 1 < hz1
}

/// Seconds since the windows last jumped (GPU-resident path; `f32::MAX` before any).
pub fn since_jump() -> f32 {
    let st = shared().state.lock().unwrap();
    st.jumped.map_or(f32::MAX, |t| t.elapsed().as_secs_f32())
}

/// Whether any active level misses a tile (GPU-resident path).
pub fn gpu_work_pending() -> bool {
    let mut st = shared().state.lock().unwrap();
    st.source.is_some() && any_missing(&mut st)
}

/// Whether [`missing_tiles`] is non-empty, cached per generation (it only changes with tiles,
/// windows and holes, not with where the camera looks).
fn any_missing(st: &mut State) -> bool {
    let generation = st.generation;
    if let Some((g, any)) = st.missing_cache
        && g == generation
    {
        return any;
    }
    let any = !missing_tiles(st).is_empty();
    st.missing_cache = Some((generation, any));
    any
}

/// Up to about `max_cells` cells of GPU ring jobs, nearest first, each tile clipped to its
/// level's window and the world; their tiles count as written from now on (the caller
/// dispatches them before this frame's draw, or calls [`forget_gpu_jobs`]).
pub fn take_gpu_jobs(max_cells: usize) -> Vec<GpuJob> {
    let mut st = shared().state.lock().unwrap();
    if st.source.is_none() {
        RING_PENDING.store(false, Ordering::Relaxed);
        return Vec::new();
    }
    let mut jobs = Vec::new();
    let mut cells = 0usize;
    // The strips the windows gained (their tiles count as written already), when they fit the
    // budget; else their tiles count as missing again and go through the paced path below (a
    // /tp of a few thousand blocks gained ~130k cells of strips: one frame of 0.4 s of GPU).
    let strips: Vec<GpuJob> = st.levels.iter_mut().flat_map(|l| l.strips.drain(..)).collect();
    let strip_cells: usize = strips.iter().map(|j| (j.w * j.h) as usize).sum();
    if strip_cells <= max_cells {
        cells = strip_cells;
        jobs = strips;
    } else {
        forget_jobs_in(&mut st, &strips);
    }
    let any = any_missing(&mut st);
    let missing = if cells < max_cells && any {
        missing_tiles(&st)
    } else {
        Vec::new()
    };
    crate::frame_log::gauge(crate::frame_log::Gauge::RingMissing, missing.len() as u64);
    let mut taken = 0;
    for &(_, k, tile) in &missing {
        if cells >= max_cells {
            break;
        }
        taken += 1;
        let level = &mut st.levels[k];
        let Some(c) = level.center else { continue };
        level.tiles.insert(tile, gpu_written());
        level.stale.remove(&tile);
        if crate::far_gen_gpu::verify_enabled() && st.verified[k] < VERIFY_PER_LEVEL {
            st.verified[k] += 1;
            st.verify.push((k as u8, tile.0, tile.1));
            shared().wake.notify_one();
        }
        // Cells over vanilla's square are sampled too: they stand in while its chunks load.
        if let Some(job) = tile_job(k, tile, c) {
            cells += (job.w * job.h) as usize;
            jobs.push(job);
        }
    }
    if taken > 0 {
        st.generation += 1;
    }
    RING_PENDING.store(any && (missing.is_empty() || taken < missing.len()), Ordering::Relaxed);
    jobs
}

/// Set on a dimension change: `far_ring_gpu` releases its rings before using them again.
pub static RINGS_STALE: AtomicBool = AtomicBool::new(false);

/// Whether the last [`take_gpu_jobs`] left tiles missing (the ring still fills).
static RING_PENDING: AtomicBool = AtomicBool::new(false);

pub fn ring_pending() -> bool {
    RING_PENDING.load(Ordering::Relaxed)
}

/// The samples a level's window gains moving from centre `old` to `new` (both within half a
/// window): up to two rectangles, the gained columns over the new rows and the gained rows
/// over the columns both windows share, clipped to the world.
fn entered_strips(k: usize, old: [i64; 2], new: [i64; 2]) -> Vec<GpuJob> {
    let h = i64::from(HALF);
    let gained = |o: i64, n: i64| match n.cmp(&o) {
        std::cmp::Ordering::Greater => Some((o + h + 1, n + h)),
        std::cmp::Ordering::Less => Some((n - h, o - h - 1)),
        std::cmp::Ordering::Equal => None,
    };
    let shared = |o: i64, n: i64| ((o - h).max(n - h), (o + h).min(n + h));
    let mut out = Vec::new();
    if let Some((i0, i1)) = gained(old[0], new[0]) {
        out.extend(rect_job(k, i0, i1, new[1] - h, new[1] + h));
    }
    if let Some((j0, j1)) = gained(old[1], new[1]) {
        let (i0, i1) = shared(old[0], new[0]);
        out.extend(rect_job(k, i0, i1, j0, j1));
    }
    out
}

/// Samples `[i0, i1] x [j0, j1]` of level `k`, clipped to the world.
fn rect_job(k: usize, i0: i64, i1: i64, j0: i64, j1: i64) -> Option<GpuJob> {
    let limit = WORLD_LIMIT / spacing(k);
    let (i0, i1, j0, j1) = (i0.max(-limit), i1.min(limit), j0.max(-limit), j1.min(limit));
    (i0 <= i1 && j0 <= j1).then(|| GpuJob {
        level: k,
        i0,
        j0,
        w: (i1 - i0 + 1) as u32,
        h: (j1 - j0 + 1) as u32,
    })
}

/// Level `k`'s tile `tile` clipped to its window around `center` and to the world border.
fn tile_job(k: usize, tile: (i32, i32), center: [i64; 2]) -> Option<GpuJob> {
    let t = i64::from(TILE);
    let limit = WORLD_LIMIT / spacing(k);
    let clip = |lo: i64, c: i64| {
        let a = lo.max(c - i64::from(HALF)).max(-limit);
        let b = (lo + t - 1).min(c + i64::from(HALF)).min(limit);
        (a <= b).then_some((a, b))
    };
    let (i0, i1) = clip(i64::from(tile.0) * t, center[0])?;
    let (j0, j1) = clip(i64::from(tile.1) * t, center[1])?;
    Some(GpuJob {
        level: k,
        i0,
        j0,
        w: (i1 - i0 + 1) as u32,
        h: (j1 - j0 + 1) as u32,
    })
}

/// Takes back jobs that were never dispatched: every tile they overlap counts as missing again
/// (a gained strip spans many tiles, and its cells are only redone through them).
pub fn forget_gpu_jobs(jobs: &[GpuJob]) {
    forget_jobs_in(&mut shared().state.lock().unwrap(), jobs);
}

fn forget_jobs_in(st: &mut State, jobs: &[GpuJob]) {
    st.generation += 1;
    let t = i64::from(TILE);
    for j in jobs {
        let tiles = &mut st.levels[j.level].tiles;
        for tz in j.j0.div_euclid(t)..=(j.j0 + i64::from(j.h) - 1).div_euclid(t) {
            for tx in j.i0.div_euclid(t)..=(j.i0 + i64::from(j.w) - 1).div_euclid(t) {
                tiles.remove(&(tx as i32, tz as i32));
            }
        }
    }
}

/// `far_ring=<levels active>/<levels> far_tiles=<held>/<needed> far_queue=<missing>
/// far_sampled=<samples> far_ms=<sampling ms> far_disk=<tiles from disk>` for `ds status`
/// (per level: `far_levels=k:held/needed:ms,...`).
pub fn status_line() -> String {
    let st = shared().state.lock().unwrap();
    let levels = st.view.as_ref().map_or(0, |v| v.levels);
    let (mut held, mut needed, mut sampled, mut ms, mut disk, mut active) = (0, 0, 0, 0, 0, 0);
    let mut per = Vec::new();
    for (k, l) in st.levels.iter().enumerate() {
        let Some(c) = l.center.filter(|_| l.active) else {
            continue;
        };
        active += 1;
        let want = needed_tiles(k, c, l.hole);
        // Tiles under the finer level's written tiles are never sampled (nothing of them shows).
        let have = want
            .iter()
            .filter(|&&t| l.tiles.contains_key(&t) || covered_by_finer(&st, k, t))
            .count();
        held += have;
        needed += want.len();
        sampled += l.sampled;
        ms += l.sample_ns / 1_000_000;
        disk += l.from_disk;
        per.push(format!(
            "{k}:{have}/{}:{}",
            want.len(),
            l.sample_ns / 1_000_000
        ));
    }
    format!(
        "far_ring={active}/{levels} far_tiles={held}/{needed} far_sampled={sampled} far_ms={ms} far_disk={disk} {}{} {} far_levels={}",
        crate::far_gen_gpu::status(),
        if crate::far_gen_gpu::verify_enabled() {
            format!(" verify_ring={}/{}", st.verify.len(), st.verified.iter().sum::<u32>())
        } else {
            String::new()
        },
        crate::tree_lod::status(),
        per.join(",")
    )
}

/// The next tile to fetch: coarsest active level first (the whole view appears at once, then
/// sharpens), nearest the camera within it.
fn next_job(st: &State) -> Option<(TileKey, usize)> {
    if gpu_resident() {
        return None;
    }
    let view = st.view.as_ref()?;
    st.source
        .as_ref()
        .filter(|s| s.dimension == view.dimension)?;
    let cam = [view.camera[0], view.camera[2]];
    for (k, level) in st.levels.iter().enumerate().rev() {
        let Some(center) = level.center.filter(|_| level.active) else {
            continue;
        };
        let s = spacing(k) as f64;
        let best = needed_tiles(k, center, level.hole)
            .into_iter()
            .filter(|t| {
                !level.tiles.contains_key(t) && !st.in_flight.contains(&(k as u8, t.0, t.1))
            })
            .min_by_key(|&(tx, tz)| {
                let half = f64::from(TILE) * 0.5;
                let dx = (f64::from(tx) * f64::from(TILE) + half) * s - cam[0];
                let dz = (f64::from(tz) * f64::from(TILE) + half) * s - cam[1];
                (dx * dx + dz * dz) as u64
            });
        if let Some((tx, tz)) = best {
            return Some(((k as u8, tx, tz), k));
        }
    }
    None
}

fn tile_path(dir: &std::path::Path, key: TileKey) -> PathBuf {
    dir.join(format!("{}", key.0))
        .join(format!("{}_{}.bin", key.1, key.2))
}

/// Samples one tile's sub-samples: in one call when the tile lies inside the world, point by
/// point when it straddles the border. Band-limited at the sub-sample spacing from 128-block
/// levels up, so the 2 x 2 mean is a proper prefilter of the footprint.
fn sample_tile(source: &Source, key: TileKey) -> Option<RawTile> {
    let generator = &source.generator;
    let level = key.0 as usize;
    let s = spacing(level);
    let sub_step = s / i64::from(SUPER);
    let t = i64::from(TILE);
    let (i0, j0) = (i64::from(key.1) * t, i64::from(key.2) * t);
    let band = band_limited(level);
    let (x0, z0) = (i0 * s + sub_offset(s, 0), j0 * s + sub_offset(s, 0));
    let last = i64::from(SUB_SIDE - 1) * sub_step;
    let inside = |v: i64| v.abs() <= WORLD_LIMIT && (v + last).abs() <= WORLD_LIMIT;
    let side = SUB_SIDE as usize;
    let mut raw = RawTile::empty();
    if inside(x0) && inside(z0) {
        if let Some(raw) = crate::far_gen_gpu::sample(
            generator,
            &source.dimension,
            [x0 as i32, z0 as i32],
            sub_step as i32,
            band,
            false,
        ) {
            return Some(raw);
        }
        let grid = match generator.sample_surface_grid(
            [x0 as i32, z0 as i32],
            sub_step as i32,
            side,
            band,
        ) {
            Ok(g) => g,
            Err(GenerationError::Unavailable) => return None,
            Err(_) => return Some(raw),
        };
        for idx in 0..side * side {
            if let (Some(h), Some(b)) = (
                grid.height(idx % side, idx / side),
                grid.biome(idx % side, idx / side),
            ) {
                raw.put(idx, h, b.identifier().as_str());
            }
        }
    } else {
        for idx in 0..side * side {
            let x = x0 + (idx % side) as i64 * sub_step;
            let z = z0 + (idx / side) as i64 * sub_step;
            if x.abs() > WORLD_LIMIT || z.abs() > WORLD_LIMIT {
                continue;
            }
            match generator.sample_surface_grid([x as i32, z as i32], sub_step as i32, 1, band) {
                Ok(g) => {
                    if let (Some(h), Some(b)) = (g.height(0, 0), g.biome(0, 0)) {
                        raw.put(idx, h, b.identifier().as_str());
                    }
                }
                Err(GenerationError::Unavailable) => return None,
                Err(_) => {}
            }
        }
    }
    Some(raw)
}

/// `DS_FAR_GEN_VERIFY`: ring tile `key`'s grid (as [`sample_tile`] lays it out) through
/// `far_gen_gpu::sample_tiles`, which compares it on the CPU. Asked as urgent: GPU-resident,
/// other requests wait behind the ring's budget past their timeout.
fn verify_ring_tile(source: &Source, key: TileKey) {
    let s = spacing(key.0 as usize);
    let sub_step = s / i64::from(SUPER);
    let t = i64::from(TILE);
    let x0 = i64::from(key.1) * t * s + sub_offset(s, 0);
    let z0 = i64::from(key.2) * t * s + sub_offset(s, 0);
    let last = i64::from(SUB_SIDE - 1) * sub_step;
    let inside = |v: i64| v.abs() <= WORLD_LIMIT && (v + last).abs() <= WORLD_LIMIT;
    if inside(x0) && inside(z0) {
        let _ = crate::far_gen_gpu::sample(
            &source.generator,
            &source.dimension,
            [x0 as i32, z0 as i32],
            sub_step as i32,
            band_limited(key.0 as usize),
            true,
        );
    }
}

/// [`overlay_real_lod`] against `dimension`'s column store, under the runtime lock.
fn overlay_from_store(
    dimension: &str,
    level: usize,
    i0: i64,
    j0: i64,
    samples: &mut [Sample],
) -> bool {
    let rt = crate::render_bridge::runtime();
    let st = rt.inner.lock().unwrap();
    st.dimensions
        .get(dimension)
        .is_some_and(|store| overlay_real_lod(level, i0, j0, samples, &store.sections))
}

fn worker_loop(sh: &Shared) {
    crate::gen_worker::lower_current_thread_priority();
    loop {
        if sh.stop.load(Ordering::Relaxed) {
            return;
        }
        let mut st = sh.state.lock().unwrap();
        if let Some(rect) = st.lod_changes.pop() {
            let dim = st.view.as_ref().map(|v| v.dimension.clone());
            drop(st);
            if let Some(dim) = dim {
                refresh_real_lod(sh, &dim, rect);
            }
            continue;
        }
        if gpu_resident() {
            // Never take far_gen_gpu's lock under this one: its render-thread side takes this
            // one under its own (`gpu_work_pending`).
            let source = st.source.clone();
            // Only once the ring is written: until then `far_gen_gpu` serves urgent requests
            // alone and these would time out into the CPU path.
            if !RING_PENDING.load(Ordering::Relaxed)
                && let Some(source) = &source
                && let Some(key) = st.verify.pop()
            {
                drop(st);
                verify_ring_tile(source, key);
                continue;
            }
            let _ = sh
                .wake
                .wait_timeout(st, std::time::Duration::from_millis(250))
                .unwrap();
            if let Some(source) = source
                && !crate::far_gen_gpu::has_program(&source.dimension)
                && crate::far_gen_gpu::ensure_program(&source.generator, &source.dimension)
                    .is_none()
            {
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
            continue;
        }
        let Some((key, level)) = next_job(&st) else {
            let _ = sh
                .wake
                .wait_timeout(st, std::time::Duration::from_millis(250))
                .unwrap();
            continue;
        };
        st.in_flight.insert(key);
        let epoch = st.epoch;
        let source = st.source.clone().expect("next_job checks the source");
        drop(st);

        let path = source.cache_dir.as_ref().map(|d| tile_path(d, key));
        let cached = path
            .as_ref()
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|b| RawTile::from_bytes(&b));
        let from_disk = cached.is_some();
        let started = std::time::Instant::now();
        let raw = cached.or_else(|| sample_tile(&source, key));
        let took = started.elapsed();
        let Some(raw) = raw else {
            // The level closed: wait for a new source.
            let mut st = sh.state.lock().unwrap();
            st.in_flight.remove(&key);
            if st.epoch == epoch {
                st.source = None;
            }
            continue;
        };
        if !from_disk && let Some(p) = &path {
            let _ = p.parent().map(std::fs::create_dir_all);
            let _ = std::fs::write(p, raw.to_bytes());
        }
        let t = i64::from(TILE);
        let (i0, j0) = (i64::from(key.1) * t, i64::from(key.2) * t);
        let mut samples = color_tile(level, i0, j0, &raw);
        if level < REAL_LOD_LEVELS {
            overlay_from_store(&source.dimension, level, i0, j0, &mut samples);
        }

        let mut st = sh.state.lock().unwrap();
        st.in_flight.remove(&key);
        if st.epoch != epoch {
            continue;
        }
        // The tile may land below; derived per-frame state is recomputed either way.
        st.generation += 1;
        let lvl = &mut st.levels[level];
        if from_disk {
            lvl.from_disk += 1;
        } else {
            lvl.sampled += (SUB_SIDE * SUB_SIDE) as u64;
            lvl.sample_ns += took.as_nanos() as u64;
        }
        let Some(center) = lvl.center else { continue };
        let still = needed_tiles(level, center, None).contains(&(key.1, key.2));
        if !still {
            continue;
        }
        lvl.tiles.insert((key.1, key.2), Arc::new(samples));
        let (lo, hi) = (
            j0.max(center[1] - i64::from(HALF)),
            (j0 + t - 1).min(center[1] + i64::from(HALF)),
        );
        if lo <= hi {
            lvl.mark_rows(lo, hi);
        }
    }
}

/// Re-applies real LOD columns to the held tiles of the finest levels under `rect`.
fn refresh_real_lod(sh: &Shared, dimension: &str, rect: [i64; 4]) {
    let t = i64::from(TILE);
    let mut work = Vec::new();
    {
        let st = sh.state.lock().unwrap();
        for (k, level) in st.levels.iter().enumerate().take(REAL_LOD_LEVELS) {
            let s = spacing(k);
            let (tx0, tx1) = (rect[0].div_euclid(t * s), (rect[2] - 1).div_euclid(t * s));
            let (tz0, tz1) = (rect[1].div_euclid(t * s), (rect[3] - 1).div_euclid(t * s));
            for tz in tz0..=tz1 {
                for tx in tx0..=tx1 {
                    let key = (tx as i32, tz as i32);
                    if let Some(tile) = level.tiles.get(&key) {
                        work.push((k, key, Arc::clone(tile)));
                    }
                }
            }
        }
    }
    for (k, key, tile) in work {
        let (i0, j0) = (i64::from(key.0) * t, i64::from(key.1) * t);
        let mut samples = tile.as_ref().clone();
        if !overlay_from_store(dimension, k, i0, j0, &mut samples) {
            continue;
        }
        let mut st = sh.state.lock().unwrap();
        let level = &mut st.levels[k];
        if let Some(held) = level.tiles.get_mut(&key)
            && Arc::ptr_eq(held, &tile)
        {
            *held = Arc::new(samples);
            if let Some(c) = level.center {
                let (lo, hi) = (
                    j0.max(c[1] - i64::from(HALF)),
                    (j0 + t - 1).min(c[1] + i64::from(HALF)),
                );
                if lo <= hi {
                    level.mark_rows(lo, hi);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_move_dispatches_only_the_gained_strips() {
        // +2 along x, -2 along z: columns 256..257 over the new rows, rows -257..-256 over the
        // shared columns.
        let s = entered_strips(0, [0, 0], [2, -2]);
        assert_eq!(s.len(), 2);
        assert_eq!((s[0].i0, s[0].w, s[0].j0, s[0].h), (256, 2, -257, 511));
        assert_eq!((s[1].i0, s[1].w, s[1].j0, s[1].h), (-253, 509, -257, 2));
        assert!(entered_strips(0, [4, 4], [4, 4]).is_empty());
    }

    #[test]
    fn a_forgotten_strip_marks_every_tile_it_crosses_missing() {
        let mut st = State {
            levels: (0..LEVELS).map(|_| Level::default()).collect(),
            ..State::default()
        };
        for tx in -10..10 {
            for tz in -10..10 {
                st.levels[0].tiles.insert((tx, tz), gpu_written());
            }
        }
        let strip = entered_strips(0, [0, 0], [2, 0]).pop().unwrap();
        forget_jobs_in(&mut st, &[strip]);
        let t = i64::from(TILE);
        // Columns 256..257, rows -255..255: tile column 8, every tile row it spans.
        for tz in (-255i64).div_euclid(t)..=255i64.div_euclid(t) {
            assert!(!st.levels[0].tiles.contains_key(&(8, tz as i32)), "tile 8,{tz} kept");
        }
        assert!(st.levels[0].tiles.contains_key(&(7, 0)), "tiles off the strip stay");
    }

    #[test]
    fn gpu_tile_jobs_stay_inside_the_window() {
        // Window of centre 0: samples [-255, 255]. Tile 7 holds [224, 255]: whole.
        assert_eq!(
            tile_job(0, (7, -8), [0, 0]).map(|j| (j.i0, j.j0, j.w, j.h)),
            Some((224, -256 + 1, 32, 31))
        );
        // Centre 10: window [-245, 265]; tile 8 holds [256, 287], clipped to [256, 265].
        let j = tile_job(0, (8, 0), [10, 0]).unwrap();
        assert_eq!((j.i0, j.w), (256, 10));
        // Wholly outside.
        assert_eq!(tile_job(0, (9, 0), [10, 0]), None);
    }
    use crate::lod::DimensionLodStore;

    #[test]
    fn thirteen_levels_reach_the_world_border() {
        assert_eq!(spacing(0), 32);
        assert_eq!(spacing(12), 131_072);
        assert!(i64::from(HALF) * spacing(LEVELS - 1) > 30_000_000);
        assert_eq!(level_count(0), 0);
        assert_eq!(level_count(65_536), 5);
        assert_eq!(level_count(262_144), 7);
        assert_eq!(level_count(30_000_000), max_levels());
    }

    #[test]
    fn a_coarser_window_holds_the_finer_one_with_its_hole() {
        for cam in [0.0, 17.0, -1000.5, 123_456.7, -9_876_543.2] {
            for k in 1..LEVELS {
                let c = window_center(k, cam);
                let inner = window_center(k - 1, cam);
                // The finer window's centre, in this level's units, is within one sample.
                assert!((inner - 2 * c).abs() <= 2, "k {k} cam {cam}");
                let hole = hole_of(k, [cam, cam]).unwrap();
                assert!(hole[0] > c - i64::from(HALF) && hole[2] < c + i64::from(HALF));
                // The hole lies inside the finer window (in finer units, with the overlap).
                assert!(hole[0] * 2 >= inner - i64::from(HALF) + 1);
                assert!(hole[2] * 2 <= inner + i64::from(HALF) - 1);
                // The index mesh's always-hidden centre `[129, 381)` stays inside the hole.
                let origin = c - i64::from(HALF);
                assert!(
                    hole[0] - origin <= 129 && hole[2] - origin >= 381,
                    "k {k} cam {cam}"
                );
            }
        }
    }

    #[test]
    fn needed_tiles_skip_the_hole_and_count_per_level() {
        let c = [0, 0];
        let all = needed_tiles(3, c, None);
        // 511 samples from -255: tiles -8..=7 along each axis.
        assert_eq!(all.len(), 16 * 16);
        assert_eq!(needed_tiles(3, [16, 16], None).len(), 17 * 17);
        let ring = needed_tiles(3, c, hole_of(3, [0.0, 0.0]));
        assert!(ring.len() < all.len() && ring.len() > all.len() / 2);
        // Past the border at the coarsest level, only the tiles inside remain.
        let far = needed_tiles(12, [window_center(12, 29_000_000.0), 0], None);
        assert!(far.len() < 17 * 17);
        assert!(
            far.iter()
                .all(|&(tx, _)| i64::from(tx) * i64::from(TILE) * spacing(12) <= WORLD_LIMIT)
        );
    }

    #[test]
    fn heights_and_tags_round_trip() {
        for h in [-64.0f32, 0.0, 63.0, 70.125, 319.5] {
            assert!((decode_height(encode_height(h)) - h).abs() <= 1.0 / 16.0);
        }
        let s = Sample::new(70.0, [1, 2, 3], FLAG_CANOPY);
        let [a, b] = s.gpu_words(-1, 258);
        assert_eq!(a >> 16, 0xFF | (2 << 8));
        assert_eq!(b >> 24, FLAG_VALID | FLAG_CANOPY);
        assert_eq!(Sample::MISSING.gpu_words(0, 0), [0, 0]);
    }

    #[test]
    fn raw_tiles_round_trip_through_disk_bytes() {
        let mut raw = RawTile::empty();
        for i in 0..RawTile::CELLS {
            if i % 7 != 0 {
                let name = if i % 2 == 0 {
                    "minecraft:forest"
                } else {
                    "minecraft:ocean"
                };
                assert!(raw.put(i, (i % 300) as f32 * 0.125 - 10.0, name));
            }
        }
        // Missing cells hold NaN, so compare through the bytes.
        let back = RawTile::from_bytes(&raw.to_bytes()).expect("round trip");
        assert_eq!(back.to_bytes(), raw.to_bytes());
        assert_eq!(back.palette, raw.palette);
        assert_eq!(back.biomes, raw.biomes);
        let mut bad = raw.to_bytes();
        bad[4] = 99;
        assert_eq!(RawTile::from_bytes(&bad), None);
        assert_eq!(RawTile::from_bytes(&raw.to_bytes()[..100]), None);
    }

    #[test]
    fn a_coarse_level_sees_tiles_two_levels_down_as_drawn() {
        // Three nested levels, each holding only the tiles outside its finer window (as the GPU
        // path generates them): level 2's centre is drawn by level 0 through level 1's centre.
        let mut st = State {
            levels: (0..3).map(|_| Level::default()).collect(),
            ..State::default()
        };
        for k in 0..3 {
            let c = [window_center(k, 0.0), window_center(k, 0.0)];
            let level = &mut st.levels[k];
            level.center = Some(c);
            level.finer_hole = hole_of(k, [0.0; 2]);
            for t in needed_tiles(k, c, level.finer_hole) {
                level.tiles.insert(t, gpu_written());
            }
        }
        let drawn = drawn_tiles(&st);
        let unwritten: Vec<_> = needed_tiles(2, st.levels[2].center.unwrap(), None)
            .into_iter()
            .filter(|t| !st.levels[2].tiles.contains_key(t) && center_tile(&st.levels[2], *t))
            .collect();
        assert!(!unwritten.is_empty());
        // Those sit over level 1's centre, which level 1 never wrote either.
        assert!(unwritten.iter().any(|t| !st.levels[1].tiles.contains_key(&(t.0 * 2, t.1 * 2))));
        assert!(unwritten.iter().all(|t| drawn[2].contains(t)), "{unwritten:?}");
    }

    #[test]
    fn water_keeps_its_floor_and_forests_rise_on_fine_levels() {
        let w = color_sample(0, 0, 0, 40.0, "minecraft:ocean");
        assert_eq!(w.height, 40.0);
        assert_ne!(w.rgbf >> 24 & FLAG_WATER, 0);
        // The water's own colour (the surface pass draws it over the floor): depth shows by the
        // floor's height, not by the colour.
        let rgb = water_surface_color("minecraft:ocean", 0);
        assert_eq!(w.rgbf & 0xFF_FFFF, u32::from_le_bytes([rgb[0], rgb[1], rgb[2], 0]));
        // On the finest level, covered forest samples are leaves 5-8 blocks up.
        let raised: Vec<_> = (0..64)
            .map(|i| color_sample(0, i * 32, 0, 70.0, "minecraft:dark_forest"))
            .filter(|s| s.rgbf >> 24 & FLAG_CANOPY != 0)
            .collect();
        assert!(raised.len() > 32);
        assert!(raised.iter().all(|s| (75.0..=78.0).contains(&s.height)));
        // Coarse levels blend the canopy colour in without raising.
        let coarse = color_sample(5, 0, 0, 70.0, "minecraft:dark_forest");
        assert_eq!(coarse.height, 70.0);
        assert_ne!(coarse.rgbf >> 24 & FLAG_CANOPY, 0);
        assert_eq!(color_sample(0, 0, 0, 70.0, "minecraft:plains").height, 70.0);
    }

    #[test]
    fn real_lod_columns_overwrite_the_estimate() {
        use crate::lod::{LodColumn, SOURCE_LOADED_CHUNK};
        let mut store = DimensionLodStore::default();
        let pos = SectionPos::new(5, 0, 0);
        let col = LodColumn::from_solid_and_fluid(
            90,
            80,
            [10, 200, 30],
            None,
            [0, 0, 0],
            15,
            0,
            SOURCE_LOADED_CHUNK,
        );
        store.get_or_create_mut(pos).set_cell(0, 0, col);
        let mut samples = color_tile(
            0,
            0,
            0,
            &RawTile {
                palette: vec!["minecraft:plains".into()],
                tops: Vec::new(),
                heights: vec![70.0; RawTile::CELLS],
                biomes: vec![0; RawTile::CELLS],
            },
        );
        assert!(overlay_real_lod(0, 0, 0, &mut samples, &store.sections));
        assert_eq!(samples[0].height, 90.0);
        assert_ne!(samples[0].rgbf >> 24 & FLAG_REAL, 0);
        assert_eq!(samples[1].height, 70.0);
        assert!(!overlay_real_lod(0, 0, 0, &mut samples, &store.sections));
    }

    #[test]
    fn row_bytes_follow_the_toroidal_slots() {
        let mut level = Level::default();
        let c = [1000, -1000];
        level.center = Some(c);
        let origin = [c[0] - i64::from(HALF), c[1] - i64::from(HALF)];
        let t = i64::from(TILE);
        // Fill the tile holding the window's first sample.
        let (i, j) = (origin[0], origin[1]);
        let key = (i.div_euclid(t) as i32, j.div_euclid(t) as i32);
        let tile = vec![Sample::new(100.0, [9, 9, 9], 0); (TILE * TILE) as usize];
        level.tiles.insert(key, Arc::new(tile));
        let row = j.rem_euclid(SIDE as i64) as usize;
        let bytes = row_bytes(&level, origin, row);
        let slot = i.rem_euclid(SIDE as i64) as usize;
        let word = u32::from_le_bytes(bytes[slot * 8..slot * 8 + 4].try_into().unwrap());
        assert_eq!(word >> 16, sample_tag(i, j));
        assert!((decode_height(word) - 100.0).abs() < 0.2);
    }

    /// Memory and sampling per level, printed for docs/ds-far-ring.md
    /// (`cargo test -p distantsunrises --lib far_ring_budget -- --nocapture`).
    #[test]
    fn far_ring_budget() {
        let mut total_tiles = 0;
        for k in 0..LEVELS {
            let hole = hole_of(k, [0.0, 0.0]);
            let tiles = needed_tiles(k, [0, 0], if k == 0 { None } else { hole }).len();
            total_tiles += tiles;
            println!(
                "level {k:2}: spacing {:6} reach {:9} tiles {tiles:3} samples {:6} cpu {:5} KiB gpu {} KiB",
                spacing(k),
                i64::from(HALF) * spacing(k),
                tiles * (TILE * TILE) as usize,
                tiles * (TILE * TILE) as usize * std::mem::size_of::<Sample>() / 1024,
                LEVEL_BYTES / 1024,
            );
        }
        assert!(total_tiles < LEVELS * 17 * 17);
    }
}
