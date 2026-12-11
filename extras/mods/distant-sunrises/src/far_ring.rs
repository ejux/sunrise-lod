//! Far ring: a geometry clipmap of the world's seed past the LOD, out to the world border.
//!
//! Thirteen nested levels of `SIDE x SIDE` height samples, level `k` spaced `32 << k` blocks
//! (32 blocks to 131,072), each centred on the camera and snapped to two of its samples, so a
//! level's window covers `±255` samples and the next level's hole is exactly its window. Samples
//! come from the noise router's 2D `chunk_surface_level` and the noise biome
//! (`DetachedChunkGenerator::sample_surface_grid`), band-limited on coarse levels, in tiles of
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

/// Clipmap levels: level 12 (131,072-block spacing) reaches past the world border.
pub const LEVELS: usize = 13;
/// Samples per side of one level.
pub const SIDE: usize = 511;
/// Samples from a level's centre to its edge.
pub const HALF: i32 = (SIDE as i32 - 1) / 2;
/// `log2` of the finest level's spacing (32 blocks).
pub const BASE_SHIFT: u32 = 5;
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

/// Spacing of level `k` in blocks.
pub const fn spacing(level: usize) -> i64 {
    1 << (BASE_SHIFT as usize + level)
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
    (0..LEVELS)
        .find(|&k| f64::from(HALF) * spacing(k) as f64 >= f64::from(far_blocks))
        .map_or(LEVELS, |k| k + 1)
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

/// A sampled tile before colouring: heights and biome palette indices (`u16::MAX`: none).
#[derive(Clone, Debug, PartialEq)]
pub struct RawTile {
    pub palette: Vec<String>,
    pub heights: Vec<f32>,
    pub biomes: Vec<u16>,
}

impl RawTile {
    const MAGIC: &'static [u8; 4] = b"DSFR";
    const VERSION: u8 = 1;

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.heights.len() * 6);
        out.extend_from_slice(Self::MAGIC);
        out.push(Self::VERSION);
        out.extend_from_slice(&(self.palette.len() as u16).to_le_bytes());
        for name in &self.palette {
            let b = name.as_bytes();
            out.push(b.len().min(255) as u8);
            out.extend_from_slice(&b[..b.len().min(255)]);
        }
        out.extend_from_slice(&(self.heights.len() as u32).to_le_bytes());
        for (h, b) in self.heights.iter().zip(&self.biomes) {
            out.extend_from_slice(&h.to_le_bytes());
            out.extend_from_slice(&b.to_le_bytes());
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
        let names = u16::from_le_bytes(take(2)?.try_into().ok()?) as usize;
        let mut palette = Vec::with_capacity(names);
        for _ in 0..names {
            let len = take(1)?[0] as usize;
            palette.push(String::from_utf8(take(len)?.to_vec()).ok()?);
        }
        let count = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
        if count != (TILE * TILE) as usize {
            return None;
        }
        let (mut heights, mut biomes) = (Vec::with_capacity(count), Vec::with_capacity(count));
        for _ in 0..count {
            heights.push(f32::from_le_bytes(take(4)?.try_into().ok()?));
            let b = u16::from_le_bytes(take(2)?.try_into().ok()?);
            if b != u16::MAX && b as usize >= palette.len() {
                return None;
            }
            biomes.push(b);
        }
        Some(Self {
            palette,
            heights,
            biomes,
        })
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
    if height < SEA_TOP {
        // Flat water, shallower water lighter and greener towards its sand.
        let depth = SEA_TOP - height;
        let water = water_surface_color(biome, 0);
        let floor = block_color(surface_block(biome, height), biome, 0);
        let deep = mix_rgb(water, [8, 14, 40], 0.35);
        let shallow = mix_rgb(water, floor, 0.45);
        let t = (-depth / 10.0).exp();
        return Sample::new(SEA_TOP, mix_rgb(deep, shallow, t), FLAG_WATER);
    }
    let ground = block_color(surface_block(biome, height), biome, 0);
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

/// Colours a raw tile of level `level` whose sample `(0, 0)` is world sample `(i0, j0)`.
pub fn color_tile(level: usize, i0: i64, j0: i64, raw: &RawTile) -> Vec<Sample> {
    let s = spacing(level);
    (0..(TILE * TILE) as usize)
        .map(|n| {
            let (di, dj) = ((n % TILE as usize) as i64, (n / TILE as usize) as i64);
            let b = raw.biomes[n];
            let h = raw.heights[n];
            if b == u16::MAX || !h.is_finite() {
                return Sample::MISSING;
            }
            color_sample(
                level,
                (i0 + di) * s,
                (j0 + dj) * s,
                h,
                &raw.palette[b as usize],
            )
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
            if let Some([hx0, hz0, hx1, hz1]) = hole
                && i0 >= hx0
                && i0 + t - 1 <= hx1
                && j0 >= hz0
                && j0 + t - 1 <= hz1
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
}

/// A level's CPU state: the tiles its window holds and which GPU ring rows need uploading.
#[derive(Default)]
struct Level {
    center: Option<[i64; 2]>,
    active: bool,
    hole: Option<[i64; 4]>,
    tiles: HashMap<(i32, i32), Arc<Vec<Sample>>>,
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
}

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
/// Sampling threads (below normal priority, as the LOD generators).
const WORKER_THREADS: usize = 2;

fn ensure_workers() {
    let mut workers = WORKERS.lock().unwrap();
    if !workers.is_empty() {
        return;
    }
    shared().stop.store(false, Ordering::Relaxed);
    for n in 0..WORKER_THREADS {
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
    ensure_workers();
    let mut st = sh.state.lock().unwrap();
    st.source = Some(Source {
        dimension: dimension.to_owned(),
        generator,
        cache_dir,
    });
    sh.wake.notify_all();
}

/// Client side, every tick: where the camera is and how far the ring reaches. Moves each
/// level's window, dropping the tiles it leaves and marking the rows it enters.
pub fn update_view(view: View) {
    let sh = shared();
    let mut st = sh.state.lock().unwrap();
    let changed_dim = st
        .view
        .as_ref()
        .is_none_or(|v| v.dimension != view.dimension);
    if changed_dim {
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
    for k in 0..LEVELS {
        let active = k < view.levels && (altitude < level_off_altitude(k) || k + 1 == view.levels);
        // A level fills its hole once the finer level is about to switch off.
        let inner_active =
            k > 0 && k - 1 < view.levels && altitude < 0.6 * level_off_altitude(k - 1);
        let hole = if inner_active { hole_of(k, cam) } else { None };
        let center = [window_center(k, cam[0]), window_center(k, cam[1])];
        let level = &mut st.levels[k];
        woke |= level.active != active || level.hole != hole;
        level.active = active;
        level.hole = hole;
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
    st.view = Some(view);
    if woke {
        sh.wake.notify_all();
    }
}

/// Notes that the real LOD columns of these column-store sections changed.
pub fn note_lod_sections(dimension: &str, sections: &[SectionPos]) {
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
    let active: Vec<bool> = st.levels.iter().map(|l| l.active).collect();
    for (k, level) in st.levels.iter_mut().enumerate() {
        let Some(c) = level.center else {
            continue;
        };
        let origin = [c[0] - i64::from(HALF), c[1] - i64::from(HALF)];
        draws[k] = LevelDraw {
            active: level.active,
            origin,
            // Cut out where the finer level draws.
            hole: (k > 0 && active[k - 1]).then(|| hole_of(k, cam)).flatten(),
        };
        if !level.any_dirty || out.len() >= max_rows {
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

/// Status: per level `(tiles held, samples taken, ms spent sampling, tiles read from disk)`.
pub fn level_stats() -> Vec<(usize, u64, u64, u64)> {
    let st = shared().state.lock().unwrap();
    st.levels
        .iter()
        .map(|l| {
            (
                l.tiles.len(),
                l.sampled,
                l.sample_ns / 1_000_000,
                l.from_disk,
            )
        })
        .collect()
}

/// The next tile to fetch: finest active level first, nearest the camera within it.
fn next_job(st: &State) -> Option<(TileKey, usize)> {
    let view = st.view.as_ref()?;
    st.source
        .as_ref()
        .filter(|s| s.dimension == view.dimension)?;
    let cam = [view.camera[0], view.camera[2]];
    for (k, level) in st.levels.iter().enumerate() {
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

/// Samples one tile: the whole tile in one call when it lies inside the world, point by point
/// when it straddles the border.
fn sample_tile(generator: &DetachedChunkGenerator, key: TileKey) -> Option<RawTile> {
    let level = key.0 as usize;
    let s = spacing(level);
    let t = i64::from(TILE);
    let (i0, j0) = (i64::from(key.1) * t, i64::from(key.2) * t);
    let band = BASE_SHIFT + level as u32 >= BAND_LIMIT_SHIFT;
    let inside = |i: i64| (i * s).abs() <= WORLD_LIMIT && ((i + t - 1) * s).abs() <= WORLD_LIMIT;
    let n = (TILE * TILE) as usize;
    let mut raw = RawTile {
        palette: Vec::new(),
        heights: vec![f32::NAN; n],
        biomes: vec![u16::MAX; n],
    };
    let mut names: HashMap<String, u16> = HashMap::new();
    let mut put = |raw: &mut RawTile, idx: usize, h: f32, biome: &str| {
        let id = *names.entry(biome.to_owned()).or_insert_with(|| {
            raw.palette.push(biome.to_owned());
            (raw.palette.len() - 1) as u16
        });
        raw.heights[idx] = h;
        raw.biomes[idx] = id;
    };
    if inside(i0) && inside(j0) {
        let grid = match generator.sample_surface_grid(
            [(i0 * s) as i32, (j0 * s) as i32],
            s as i32,
            TILE as usize,
            band,
        ) {
            Ok(g) => g,
            Err(GenerationError::Unavailable) => return None,
            Err(_) => return Some(raw),
        };
        for idx in 0..n {
            let (dx, dz) = (idx % TILE as usize, idx / TILE as usize);
            if let (Some(h), Some(b)) = (grid.height(dx, dz), grid.biome(dx, dz)) {
                put(&mut raw, idx, h, b.identifier().as_str());
            }
        }
    } else {
        for idx in 0..n {
            let (x, z) = (
                (i0 + (idx % TILE as usize) as i64) * s,
                (j0 + (idx / TILE as usize) as i64) * s,
            );
            if x.abs() > WORLD_LIMIT || z.abs() > WORLD_LIMIT {
                continue;
            }
            match generator.sample_surface_grid([x as i32, z as i32], s as i32, 1, band) {
                Ok(g) => {
                    if let (Some(h), Some(b)) = (g.height(0, 0), g.biome(0, 0)) {
                        put(&mut raw, idx, h, b.identifier().as_str());
                    }
                }
                Err(GenerationError::Unavailable) => return None,
                Err(_) => {}
            }
        }
    }
    Some(raw)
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
        let raw = cached.or_else(|| sample_tile(&source.generator, key));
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
        let lvl = &mut st.levels[level];
        if from_disk {
            lvl.from_disk += 1;
        } else {
            lvl.sampled += (TILE * TILE) as u64;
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
    use crate::lod::DimensionLodStore;

    #[test]
    fn thirteen_levels_reach_the_world_border() {
        assert_eq!(spacing(0), 32);
        assert_eq!(spacing(12), 131_072);
        assert!(i64::from(HALF) * spacing(LEVELS - 1) > 30_000_000);
        assert_eq!(level_count(0), 0);
        assert_eq!(level_count(65_536), 5);
        assert_eq!(level_count(262_144), 7);
        assert_eq!(level_count(30_000_000), LEVELS);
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
        let n = (TILE * TILE) as usize;
        let raw = RawTile {
            palette: vec!["minecraft:forest".into(), "minecraft:ocean".into()],
            heights: (0..n).map(|i| i as f32 * 0.5).collect(),
            biomes: (0..n)
                .map(|i| if i % 7 == 0 { u16::MAX } else { (i % 2) as u16 })
                .collect(),
        };
        assert_eq!(RawTile::from_bytes(&raw.to_bytes()), Some(raw.clone()));
        let mut bad = raw.to_bytes();
        bad[4] = 99;
        assert_eq!(RawTile::from_bytes(&bad), None);
        assert_eq!(RawTile::from_bytes(&raw.to_bytes()[..100]), None);
    }

    #[test]
    fn water_is_flat_at_sea_level_and_forests_rise_on_fine_levels() {
        let w = color_sample(0, 0, 0, 40.0, "minecraft:ocean");
        assert_eq!(w.height, SEA_TOP);
        assert_ne!(w.rgbf >> 24 & FLAG_WATER, 0);
        let deep = color_sample(0, 0, 0, 20.0, "minecraft:deep_ocean");
        let shallow = color_sample(0, 0, 0, 60.0, "minecraft:ocean");
        let lum = |s: Sample| (s.rgbf & 0xFF) + (s.rgbf >> 8 & 0xFF) + (s.rgbf >> 16 & 0xFF);
        assert!(lum(deep) < lum(shallow));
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
                heights: vec![70.0; (TILE * TILE) as usize],
                biomes: vec![0; (TILE * TILE) as usize],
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
