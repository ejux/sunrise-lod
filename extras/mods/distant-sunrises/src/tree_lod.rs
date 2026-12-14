//! Vanilla's own trees in the far terrain, where they grow and as they are shaped.
//!
//! The far ring's 1, 2 and 4-block levels draw ground only. These trees stand on it instead: for
//! each 8 x 8-chunk area out to [`REACH`] blocks (nearest first, on low-priority threads), the
//! GPU sampler gives the ground of the area and the chunk around it (64 x 64-block tiles at
//! 1-block spacing, shared with the neighbouring areas: the ring's own heights, surface blocks
//! and biomes), and
//! `DetachedChunkGenerator::stand_in_trees` grows the biome tree features on it with vanilla's
//! seeds, placement and shapes, taking the chunks' biomes from the GPU's. A tree stands where the live world grows it as far as the
//! estimate matches the real ground (a feature's trees share one random: where the ground
//! differs, a tree can fail and the feature's later ones move).
//!
//! Their blocks are kept as vertical runs and drawn as boxes by the far ring's pipeline (its box
//! mode, `far_ring_geom.glsl`): whole blocks near the camera, 2 and 4-block voxels farther out,
//! hidden inside vanilla's render distance (vanilla draws its own trees there, and the stand-in
//! ground is not the real one). Areas on screen go first, then the rest, nearest first; the
//! workers mostly wait on the GPU tile, so there are many of them. Grown areas are kept on disk
//! beside the far ring's cache, so a place seen before has its trees at once. `DS_TREES=0` turns
//! them off.

use mod_api::{BlockKey, BlockState, DetachedChunkGenerator};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Chunks a side of one area: 2 x 2 GPU tiles of 64 x 64 blocks. Its window (the area and the
/// chunk around it) reaches into the tiles around those, which its neighbours share ([`tiles`]).
const AREA: i32 = 8;
const AREA_BLOCKS: i32 = AREA * 16;
/// Window side in blocks (the area and one chunk around it).
const WINDOW: usize = ((AREA + 2) * 16) as usize;
/// How far out the trees reach (blocks): the far ring's 1-4 block levels.
pub const REACH: i32 = 1024;
/// Areas are dropped past this.
const KEEP: i32 = REACH + 256;
/// Areas reaching nearer the camera than this (blocks) grow on the GPU's ground at every block,
/// as vanilla's are; farther ones on ground sampled every [`ROUGH_STEP`] blocks and interpolated
/// (a sixteenth of the GPU work), where the trees are drawn as 2 and 4-block voxels anyway. A
/// rough area is grown again exactly once the camera comes this near.
const EXACT: f64 = 320.0;
const ROUGH_STEP: i32 = 4;
/// Areas nearer than this ask the GPU ahead of other tiles (the vegetation survey): all of them.
const URGENT: f64 = REACH as f64 + 64.0;
/// The on-disk format of a grown area ([`save`]). 3: 8 x 8-chunk areas (1 and 2 had 2 x 2 and
/// 6 x 6 under the same names).
const CACHE_VERSION: u8 = 3;

/// Worker threads. Most of an area's time is the wait for its GPU tile (a few frames), so many
/// wait at once; only [`growers`] of them grow trees at a time. They run at low priority.
const WORKERS: usize = 40;

/// Areas growing at once (CPU): the cores less four for the game, at least two.
fn growers() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get().saturating_sub(4).clamp(2, 12))
}

/// Counts the areas growing, against [`growers`].
fn growing() -> &'static (Mutex<usize>, Condvar) {
    static G: OnceLock<(Mutex<usize>, Condvar)> = OnceLock::new();
    G.get_or_init(Default::default)
}
/// Bytes a box: position, height range, colour and kind, size.
pub const BOX_BYTES: usize = 16;
/// Vertices a box (six faces of two triangles, not indexed).
pub const BOX_VERTICES: u32 = 36;

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TREES").map_or(true, |v| v != "0"))
}

/// One vertical run of a tree's blocks: `len` blocks up from `y` at world column `(x, z)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    x: i32,
    z: i32,
    y: i16,
    len: u8,
    paint: u16,
}

#[derive(Default)]
struct State {
    /// Generator and dimension, and a count that changes with them.
    source: Option<(DetachedChunkGenerator, String)>,
    epoch: u64,
    /// Tree blocks by key: name and far-ring surface kind.
    blocks: HashMap<BlockKey, (String, u32)>,
    /// Surface blocks by `minecraft:` name, for the stand-in ground.
    tops: HashMap<String, BlockState>,
    /// Tree blocks by name (cached areas name their blocks).
    keys: HashMap<String, BlockKey>,
    /// rgb | kind << 24 of each paint, its (block, biome), and the paint of a (block, biome).
    palette: Vec<u32>,
    paint_names: Vec<(String, String)>,
    paint_of: HashMap<(BlockKey, String), u16>,
    /// Held areas: when grown (the build draws them in that order, so a new area only
    /// appends to the boxes) and their runs.
    areas: HashMap<[i32; 2], (u64, Arc<Vec<Run>>)>,
    grown: u64,
    /// The held areas grown on rough ground ([`EXACT`]).
    rough: HashSet<[i32; 2]>,
    in_flight: HashSet<[i32; 2]>,
    camera: Option<[f64; 3]>,
    /// Half-width of vanilla's square (blocks) and the look direction (x, z, cos of the half
    /// angle that counts as on screen), as `far_ring::View` has them.
    vanilla: f64,
    look: [f64; 3],
    cache_dir: Option<PathBuf>,
    /// The areas changed since the last build.
    dirty: bool,
    started: bool,
}

/// The boxes to draw, built off the render thread.
pub struct Built {
    pub version: u64,
    /// World x, z the boxes' positions count from.
    pub anchor: [i64; 2],
    pub bytes: Vec<u8>,
    pub boxes: u32,
    /// The bytes that differ from version - 1's (the rest is unchanged, so only these need
    /// uploading after it).
    pub changed: std::ops::Range<usize>,
    /// Per drawn area: its boxes' bounds (blocks from `anchor`, y absolute) and box range.
    pub areas: Vec<AreaBoxes>,
}

#[derive(Clone, Debug)]
pub struct AreaBoxes {
    pub lo: [f32; 3],
    pub hi: [f32; 3],
    pub boxes: std::ops::Range<u32>,
}

fn state() -> &'static (Mutex<State>, Condvar) {
    static S: OnceLock<(Mutex<State>, Condvar)> = OnceLock::new();
    S.get_or_init(Default::default)
}

fn built_slot() -> &'static Mutex<Option<Arc<Built>>> {
    static B: OnceLock<Mutex<Option<Arc<Built>>>> = OnceLock::new();
    B.get_or_init(Default::default)
}

/// The latest boxes (`None` before the first build).
pub fn built() -> Option<Arc<Built>> {
    built_slot().lock().unwrap().clone()
}

/// Surface blocks the GPU's rules give (`ds_far_gen` tops) that trees could stand on.
const GROUNDS: [&str; 22] = [
    "grass_block",
    "dirt",
    "coarse_dirt",
    "rooted_dirt",
    "podzol",
    "mycelium",
    "mud",
    "moss_block",
    "sand",
    "red_sand",
    "gravel",
    "stone",
    "snow_block",
    "powder_snow",
    "clay",
    "calcite",
    "terracotta",
    "packed_ice",
    "ice",
    "suspicious_sand",
    "pale_moss_block",
    "deepslate",
];

/// The generator of `dimension`, and the block lookups the service needs (from the server tick).
pub fn provide(
    generator: &DetachedChunkGenerator,
    dimension: &str,
    cache_dir: Option<PathBuf>,
    block_key: &dyn Fn(&str) -> Option<BlockKey>,
    default_state: &dyn Fn(BlockKey) -> Option<BlockState>,
) {
    if !enabled() {
        return;
    }
    let (lock, wake) = state();
    let mut st = lock.lock().unwrap();
    if st.source.as_ref().is_some_and(|s| s.1 == dimension) {
        return;
    }
    st.epoch += 1;
    st.areas.clear();
    st.rough.clear();
    st.in_flight.clear();
    st.palette.clear();
    st.paint_names.clear();
    st.paint_of.clear();
    st.cache_dir = cache_dir.map(|d| d.join("trees"));
    st.dirty = true;
    st.blocks.clear();
    let woods = [
        "oak",
        "spruce",
        "birch",
        "jungle",
        "acacia",
        "dark_oak",
        "mangrove",
        "cherry",
        "pale_oak",
        "azalea",
        "flowering_azalea",
    ];
    let leaves = crate::far_ring_gpu::KIND_LEAVES;
    let log = crate::far_ring_gpu::KIND_LOG;
    let mut put = |name: String, kind: u32| {
        if let Some(k) = block_key(&format!("minecraft:{name}")) {
            st.blocks.insert(k, (name, kind));
        }
    };
    for wood in woods {
        put(format!("{wood}_leaves"), leaves);
        for part in ["log", "wood"] {
            put(format!("{wood}_{part}"), log);
        }
    }
    for (name, kind) in [
        ("mangrove_roots", log),
        ("muddy_mangrove_roots", log),
        ("mushroom_stem", log),
        ("brown_mushroom_block", leaves),
        ("red_mushroom_block", leaves),
        ("creaking_heart", log),
        ("bee_nest", log),
        ("vine", leaves),
        ("pale_hanging_moss", leaves),
    ] {
        put(name.to_owned(), kind);
    }
    st.tops.clear();
    st.keys = st
        .blocks
        .iter()
        .map(|(k, (n, _))| (n.clone(), *k))
        .collect();
    for name in GROUNDS {
        let id = format!("minecraft:{name}");
        if let Some(s) = block_key(&id).and_then(default_state) {
            st.tops.insert(id, s);
        }
    }
    st.source = Some((generator.clone(), dimension.to_owned()));
    if !st.started {
        st.started = true;
        for i in 0..WORKERS {
            let _ = std::thread::Builder::new()
                .name(format!("ds-trees-{i}"))
                .spawn(work);
        }
        let _ = std::thread::Builder::new()
            .name("ds-trees-build".into())
            .spawn(build_loop);
    }
    wake.notify_all();
}

/// The camera this frame (world position), vanilla's square and the look direction.
pub fn set_camera(camera: [f64; 3], vanilla: f64, look: [f64; 3]) {
    if !enabled() {
        return;
    }
    let (lock, wake) = state();
    let mut st = lock.lock().unwrap();
    let moved = st
        .camera
        .is_none_or(|c| (c[0] - camera[0]).abs() > 16.0 || (c[2] - camera[2]).abs() > 16.0);
    // A jump: the ground tiles still queued for the old place are dropped unrun.
    if st
        .camera
        .is_some_and(|c| (c[0] - camera[0]).abs() > KEEP as f64 || (c[2] - camera[2]).abs() > KEEP as f64)
    {
        crate::far_gen_gpu::new_urgent_epoch();
    }
    st.camera = Some(camera);
    st.look = look;
    if (st.vanilla - vanilla).abs() > 0.5 {
        st.vanilla = vanilla;
        st.dirty = true;
    }
    if moved {
        st.dirty = true;
        let area = area_of(camera);
        let keep = KEEP / AREA_BLOCKS;
        st.areas
            .retain(|a, _| (a[0] - area[0]).abs() <= keep && (a[1] - area[1]).abs() <= keep);
        let State { areas, rough, .. } = &mut *st;
        rough.retain(|a| areas.contains_key(a));
        wake.notify_all();
    }
}

fn area_of(camera: [f64; 3]) -> [i32; 2] {
    [
        (camera[0].floor() as i64).div_euclid(i64::from(AREA_BLOCKS)) as i32,
        (camera[2].floor() as i64).div_euclid(i64::from(AREA_BLOCKS)) as i32,
    ]
}

/// The next area to grow: within reach, not wholly inside vanilla's square, not grown or
/// growing; on-screen ones first (off-screen ones count three times as far), nearest first.
fn next_area(st: &State) -> Option<[i32; 2]> {
    let cam = st.camera?;
    let c = area_of(cam);
    let reach = REACH / AREA_BLOCKS;
    let half = f64::from(AREA_BLOCKS) / 2.0;
    let mut best: Option<(f64, [i32; 2])> = None;
    for dz in -reach..=reach {
        for dx in -reach..=reach {
            let a = [c[0] + dx, c[1] + dz];
            let centre = [
                f64::from(a[0] * AREA_BLOCKS) + half - cam[0],
                f64::from(a[1] * AREA_BLOCKS) + half - cam[2],
            ];
            let d = centre[0].hypot(centre[1]);
            if d > f64::from(REACH) || inside_vanilla(centre, st.vanilla) {
                continue;
            }
            let on_screen = d < 2.0 * half
                || (centre[0] * st.look[0] + centre[1] * st.look[1]) / d >= st.look[2];
            let score = if on_screen { d } else { 3.0 * d };
            if best.is_some_and(|b| score >= b.0) {
                continue;
            }
            let held = st.areas.contains_key(&a) && !(st.rough.contains(&a) && exact(d));
            if held || st.in_flight.contains(&a) {
                continue;
            }
            best = Some((score, a));
        }
    }
    best.map(|b| b.1)
}

/// Whether an area whose centre is `d` blocks from the camera grows on exact ground.
fn exact(d: f64) -> bool {
    d - f64::from(AREA_BLOCKS) * std::f64::consts::FRAC_1_SQRT_2 < EXACT
}

/// Whether the area centred `centre` (camera-relative) lies wholly inside vanilla's square.
fn inside_vanilla(centre: [f64; 2], vanilla: f64) -> bool {
    let half = f64::from(AREA_BLOCKS) / 2.0;
    centre[0].abs().max(centre[1].abs()) + half + 16.0 < vanilla
}

fn work() {
    crate::gen_worker::lower_current_thread_priority();
    let (lock, wake) = state();
    loop {
        let (generator, dimension, epoch, area, tops, urgent, cache, step) = {
            let mut st = lock.lock().unwrap();
            loop {
                if st.source.is_some()
                    && let Some(a) = next_area(&st)
                {
                    st.in_flight.insert(a);
                    let (g, d) = st.source.clone().unwrap();
                    let cam = st.camera.unwrap_or_default();
                    let centre = [
                        f64::from(a[0] * AREA_BLOCKS + AREA_BLOCKS / 2) - cam[0],
                        f64::from(a[1] * AREA_BLOCKS + AREA_BLOCKS / 2) - cam[2],
                    ];
                    let dist = centre[0].hypot(centre[1]);
                    let step = if exact(dist) { 1 } else { ROUGH_STEP };
                    break (
                        g,
                        d,
                        st.epoch,
                        a,
                        st.tops.clone(),
                        dist < URGENT,
                        st.cache_dir.clone(),
                        step,
                    );
                }
                st = wake.wait(st).unwrap();
            }
        };
        let at = Instant::now();
        let mut fresh = false;
        // Only exact areas are kept on disk.
        let loaded = (step == 1).then(|| load(cache.as_deref(), area, epoch)).flatten();
        let runs = match loaded {
            Some(runs) => {
                LOADED.fetch_add(1, Relaxed);
                Some(runs)
            }
            None => {
                let runs = grow(&generator, &dimension, area, &tops, epoch, urgent, step);
                if runs.is_some() {
                    GROWN.fetch_add(1, Relaxed);
                    GROW_NS.fetch_add(at.elapsed().as_nanos() as u64, Relaxed);
                    fresh = step == 1;
                }
                runs
            }
        };
        let mut st = lock.lock().unwrap();
        st.in_flight.remove(&area);
        if st.epoch != epoch {
            continue;
        }
        match runs {
            Some(runs) => {
                // Drawn first, written after: the write waits on the disk.
                let saved = fresh.then(|| runs.clone());
                st.grown += 1;
                let seq = st.grown;
                st.areas.insert(area, (seq, Arc::new(runs)));
                if step == 1 {
                    st.rough.remove(&area);
                } else {
                    st.rough.insert(area);
                }
                st.dirty = true;
                wake.notify_all();
                drop(st);
                if let Some(runs) = saved {
                    save(cache.as_deref(), area, &runs);
                }
            }
            None => {
                // The GPU is not ready yet (or the call failed): try again in a moment.
                drop(st);
                std::thread::sleep(Duration::from_millis(250));
            }
        }
    }
}

/// The trees of `area` as runs, `None` when the ground or the trees could not be had.
fn grow(
    generator: &DetachedChunkGenerator,
    dimension: &str,
    area: [i32; 2],
    tops: &HashMap<String, BlockState>,
    epoch: u64,
    urgent: bool,
    step: i32,
) -> Option<Vec<Run>> {
    let chunk = [area[0] * AREA, area[1] * AREA];
    let origin = [(chunk[0] - 1) * 16, (chunk[1] - 1) * 16];
    let wait = Instant::now();
    let sub = crate::far_ring::SUB_SIDE;
    // Samples `step` blocks apart, sample (i, j) at block (i, j) * step; the window's columns
    // lie between samples `lo` and `hi` (each side), in tiles of `sub` x `sub` samples.
    let lo = origin.map(|o| o.div_euclid(step));
    let hi = origin.map(|o| (o + WINDOW as i32 - 1).div_euclid(step) + 1);
    let first = lo.map(|l| l.div_euclid(sub));
    let per = [0, 1].map(|k| hi[k].div_euclid(sub) - first[k] + 1);
    let keys: Vec<[i32; 3]> = (0..per[0] * per[1])
        .map(|t| [first[0] + t % per[0], first[1] + t / per[0], step])
        .collect();
    let raws = tiles(generator, dimension, &keys, epoch, urgent)?;
    GPU_NS.fetch_add(wait.elapsed().as_nanos() as u64, Relaxed);
    // Sample (i, j): its height and palette entry, and its tile (for the entry's names).
    let sample = |i: i32, j: i32| {
        let t = (j.div_euclid(sub) - first[1]) * per[0] + i.div_euclid(sub) - first[0];
        let raw = &*raws[t as usize];
        let n = (j.rem_euclid(sub) * sub + i.rem_euclid(sub)) as usize;
        (raw.heights[n], raw.biomes[n], raw)
    };
    let mut levels = Vec::with_capacity(WINDOW * WINDOW);
    let mut ground = Vec::with_capacity(WINDOW * WINDOW);
    let mut biomes = Vec::with_capacity(WINDOW * WINDOW);
    for z in 0..WINDOW {
        for x in 0..WINDOW {
            let (wx, wz) = (origin[0] + x as i32, origin[1] + z as i32);
            let (i, j) = (wx.div_euclid(step), wz.div_euclid(step));
            let (fx, fz) = (
                wx.rem_euclid(step) as f32 / step as f32,
                wz.rem_euclid(step) as f32 / step as f32,
            );
            // Names from the nearest sample; the height between the four around (exact at a
            // sample, so at every column when `step` is 1).
            let near = sample(i + i32::from(fx >= 0.5), j + i32::from(fz >= 0.5));
            let weights = [(1.0 - fx) * (1.0 - fz), fx * (1.0 - fz), (1.0 - fx) * fz, fx * fz];
            let (mut sum, mut weight) = (0.0f32, 0.0f32);
            for (k, w) in weights.into_iter().enumerate() {
                if w > 0.0 {
                    let h = sample(i + (k % 2) as i32, j + (k / 2) as i32).0;
                    if h.is_finite() {
                        sum += h * w;
                        weight += w;
                    }
                }
            }
            let (b, raw) = (near.1, near.2);
            if weight <= 0.0 || b == u8::MAX {
                levels.push(f32::NAN);
                ground.push(None);
                biomes.push(None);
                continue;
            }
            levels.push(sum / weight);
            ground.push(tops.get(raw.top(usize::from(b))).copied());
            biomes.push(raw.palette.get(usize::from(b)).map(String::as_str));
        }
    }
    let blocks = {
        let (count, freed) = growing();
        let gate = Instant::now();
        let mut n = count.lock().unwrap();
        while *n >= growers() {
            n = freed.wait(n).unwrap();
        }
        *n += 1;
        drop(n);
        GATE_NS.fetch_add(gate.elapsed().as_nanos() as u64, Relaxed);
        // Normal priority while growing: below it, the growers got a quarter of a core after a
        // /tp (vanilla's own chunk workers are normal). The render and server threads stay
        // above both.
        let _normal = crate::gen_worker::PriorityBoost::new();
        let stand = Instant::now();
        let blocks = generator.stand_in_trees(
            chunk,
            [AREA as usize, AREA as usize],
            &levels,
            &ground,
            &biomes,
        );
        STAND_NS.fetch_add(stand.elapsed().as_nanos() as u64, Relaxed);
        *count.lock().unwrap() -= 1;
        freed.notify_one();
        blocks.ok()?
    };
    let biome_at = |x: i32, z: i32| -> Option<&str> {
        let (dx, dz) = (x - origin[0], z - origin[1]);
        if dx < 0 || dz < 0 || dx >= WINDOW as i32 || dz >= WINDOW as i32 {
            return None;
        }
        biomes[dz as usize * WINDOW + dx as usize]
    };
    // Column by column, bottom up: runs of one paint.
    let mut cols: HashMap<[i32; 2], Vec<(i32, u16)>> = HashMap::new();
    // The paint of each (block, biome) met here (`None`: not a tree block), from the shared
    // palette once each: the growers share its lock.
    let mut paints: HashMap<(BlockKey, &str), Option<u16>> = HashMap::new();
    for (pos, block) in blocks {
        let key = block.block();
        let biome = biome_at(pos[0], pos[2]).unwrap_or("minecraft:plains");
        let found = match paints.get(&(key, biome)) {
            Some(&p) => p,
            None => {
                let (lock, _) = state();
                let mut st = lock.lock().unwrap();
                if st.epoch != epoch {
                    return Some(Vec::new());
                }
                let p = st
                    .blocks
                    .get(&key)
                    .cloned()
                    .map(|(name, kind)| paint(&mut st, key, &name, kind, biome.to_owned()));
                paints.insert((key, biome), p);
                p
            }
        };
        if let Some(paint) = found {
            cols.entry([pos[0], pos[2]])
                .or_default()
                .push((pos[1], paint));
        }
    }
    let mut runs = Vec::new();
    for ([x, z], mut ys) in cols {
        ys.sort_unstable();
        let mut i = 0;
        while i < ys.len() {
            let (y0, paint) = ys[i];
            let mut j = i + 1;
            while j < ys.len() && ys[j].0 == y0 + (j - i) as i32 && ys[j].1 == paint && j - i < 255
            {
                j += 1;
            }
            runs.push(Run {
                x,
                z,
                y: y0.clamp(-1024, 4000) as i16,
                len: (j - i) as u8,
                paint,
            });
            i = j;
        }
    }
    Some(runs)
}

/// Tiles the cache keeps: about the reach's worth of areas on screen (20 KB each).
const TILE_CACHE: usize = 768;

enum Tile {
    Ready(Arc<crate::far_ring::RawTile>, u64),
    Asked,
}

#[derive(Default)]
struct Tiles {
    epoch: u64,
    tiles: HashMap<[i32; 3], Tile>,
    uses: u64,
}

fn tile_cache() -> &'static (Mutex<Tiles>, Condvar) {
    static T: OnceLock<(Mutex<Tiles>, Condvar)> = OnceLock::new();
    T.get_or_init(Default::default)
}

/// The ground tiles `keys` (tile x, z and sample spacing: `SUB_SIDE` samples a side, the tile at
/// sample `(x, z) * SUB_SIDE`; all of one spacing), each asked of the GPU once while it is kept:
/// neighbouring areas' windows share the tiles they overlap. Tiles another worker has asked for
/// are waited on. `None` when one is not had.
fn tiles(
    generator: &DetachedChunkGenerator,
    dimension: &str,
    keys: &[[i32; 3]],
    epoch: u64,
    urgent: bool,
) -> Option<Vec<Arc<crate::far_ring::RawTile>>> {
    let sub = crate::far_ring::SUB_SIDE;
    let (lock, cv) = tile_cache();
    let mut mine = Vec::new();
    {
        let mut c = lock.lock().unwrap();
        if c.epoch != epoch {
            c.epoch = epoch;
            c.tiles.clear();
        }
        for &k in keys {
            if !c.tiles.contains_key(&k) {
                c.tiles.insert(k, Tile::Asked);
                mine.push(k);
            }
        }
    }
    if !mine.is_empty() {
        TILES_ASKED.fetch_add(mine.len() as u64, Relaxed);
        let step = keys[0][2];
        let origins: Vec<[i32; 2]> =
            mine.iter().map(|k| [k[0] * sub * step, k[1] * sub * step]).collect();
        let got =
            crate::far_gen_gpu::sample_tiles(generator, dimension, &origins, step, false, urgent);
        let mut c = lock.lock().unwrap();
        if c.epoch == epoch {
            match got {
                Some(raws) => {
                    for (k, raw) in mine.iter().zip(raws) {
                        c.uses += 1;
                        let at = c.uses;
                        c.tiles.insert(*k, Tile::Ready(Arc::new(raw), at));
                    }
                }
                None => {
                    for k in &mine {
                        c.tiles.remove(k);
                    }
                }
            }
            // Least recently used first.
            let ready = c.tiles.len().saturating_sub(TILE_CACHE);
            if ready > 0 {
                let mut old: Vec<([i32; 3], u64)> = c
                    .tiles
                    .iter()
                    .filter_map(|(k, t)| match t {
                        Tile::Ready(_, at) if !keys.contains(k) => Some((*k, *at)),
                        _ => None,
                    })
                    .collect();
                old.sort_unstable_by_key(|o| o.1);
                for (k, _) in old.into_iter().take(ready) {
                    c.tiles.remove(&k);
                }
            }
        }
        cv.notify_all();
    }
    let mut c = lock.lock().unwrap();
    loop {
        if c.epoch != epoch {
            return None;
        }
        let mut out = Vec::with_capacity(keys.len());
        let mut waiting = false;
        for k in keys {
            match c.tiles.get(k) {
                Some(Tile::Ready(raw, _)) => out.push(Arc::clone(raw)),
                Some(Tile::Asked) => waiting = true,
                // Another worker's ask failed: the caller tries again later.
                None => return None,
            }
        }
        if !waiting {
            c.uses += 1;
            let at = c.uses;
            for k in keys {
                if let Some(Tile::Ready(_, used)) = c.tiles.get_mut(k) {
                    *used = at;
                }
            }
            return Some(out);
        }
        c = cv.wait(c).unwrap();
    }
}

/// The paint of `key` (`name`, far-ring `kind`) in `biome`, added on first use.
fn paint(st: &mut State, key: BlockKey, name: &str, kind: u32, biome: String) -> u16 {
    if let Some(&p) = st.paint_of.get(&(key, biome.clone())) {
        return p;
    }
    let c = crate::colors::block_color(name, &biome, 0);
    let word = u32::from(c[0]) | u32::from(c[1]) << 8 | u32::from(c[2]) << 16 | kind << 24;
    let p = st.palette.len().min(usize::from(u16::MAX) - 1) as u16;
    if st.palette.len() < usize::from(u16::MAX) - 1 {
        st.palette.push(word);
        st.paint_names.push((name.to_owned(), biome.clone()));
    }
    st.paint_of.insert((key, biome), p);
    p
}

fn cache_file(dir: &std::path::Path, area: [i32; 2]) -> PathBuf {
    dir.join(format!("{}.{}.dstr", area[0], area[1]))
}

/// Writes `area`'s runs ([`encode`]).
fn save(dir: Option<&std::path::Path>, area: [i32; 2], runs: &[Run]) {
    let Some(dir) = dir else {
        return;
    };
    let names = {
        let (lock, _) = state();
        lock.lock().unwrap().paint_names.clone()
    };
    let out = encode(runs, &names);
    let _ = std::fs::create_dir_all(dir);
    let path = cache_file(dir, area);
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, &out).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

/// "DSTR", version, the paints the runs use (block and biome names), then the runs, each
/// with its paint's index in that table. Runs whose paint has no name are left out.
fn encode(runs: &[Run], names: &[(String, String)]) -> Vec<u8> {
    let mut local: HashMap<u16, u16> = HashMap::new();
    let mut table: Vec<&(String, String)> = Vec::new();
    let mut body = Vec::with_capacity(runs.len() * 13);
    for r in runs {
        let Some(n) = names.get(usize::from(r.paint)) else {
            continue;
        };
        let l = *local.entry(r.paint).or_insert_with(|| {
            table.push(n);
            (table.len() - 1) as u16
        });
        body.extend_from_slice(&r.x.to_le_bytes());
        body.extend_from_slice(&r.z.to_le_bytes());
        body.extend_from_slice(&r.y.to_le_bytes());
        body.push(r.len);
        body.extend_from_slice(&l.to_le_bytes());
    }
    let mut out = Vec::with_capacity(body.len() + 64);
    out.extend_from_slice(b"DSTR");
    out.push(CACHE_VERSION);
    out.extend_from_slice(&(table.len() as u16).to_le_bytes());
    for (block, biome) in table {
        for s in [block, biome] {
            let n = s.len().min(255);
            out.push(n as u8);
            out.extend_from_slice(&s.as_bytes()[..n]);
        }
    }
    out.extend_from_slice(&body);
    out
}

/// [`encode`]'s paint names and runs (their `paint` the index in the names), `None` when
/// the bytes are not a whole file of this version.
fn decode(bytes: &[u8]) -> Option<(Vec<(String, String)>, Vec<Run>)> {
    let mut at = 0usize;
    let mut take = |n: usize| -> Option<&[u8]> {
        let s = bytes.get(at..at + n)?;
        at += n;
        Some(s)
    };
    if take(4)? != b"DSTR" || take(1)?[0] != CACHE_VERSION {
        return None;
    }
    let count = u16::from_le_bytes(take(2)?.try_into().ok()?);
    let mut names = Vec::with_capacity(usize::from(count));
    for _ in 0..count {
        let mut pair = [String::new(), String::new()];
        for s in &mut pair {
            let n = usize::from(take(1)?[0]);
            *s = String::from_utf8(take(n)?.to_vec()).ok()?;
        }
        let [block, biome] = pair;
        names.push((block, biome));
    }
    let mut runs = Vec::new();
    loop {
        let Some(r) = take(13) else {
            break;
        };
        let paint = u16::from_le_bytes([r[11], r[12]]);
        if usize::from(paint) >= names.len() {
            return None;
        }
        runs.push(Run {
            x: i32::from_le_bytes(r[0..4].try_into().ok()?),
            z: i32::from_le_bytes(r[4..8].try_into().ok()?),
            y: i16::from_le_bytes([r[8], r[9]]),
            len: r[10],
            paint,
        });
    }
    (at == bytes.len()).then_some((names, runs))
}

/// [`save`]'s runs of `area`, with their paints in this session's palette.
fn load(dir: Option<&std::path::Path>, area: [i32; 2], epoch: u64) -> Option<Vec<Run>> {
    let (names, mut runs) = decode(&std::fs::read(cache_file(dir?, area)).ok()?)?;
    let (lock, _) = state();
    let mut st = lock.lock().unwrap();
    if st.epoch != epoch {
        return None;
    }
    let mut paints = Vec::with_capacity(names.len());
    for (block, biome) in names {
        let key = *st.keys.get(&block)?;
        let kind = st.blocks.get(&key)?.1;
        paints.push(paint(&mut st, key, &block, kind, biome));
    }
    for r in &mut runs {
        r.paint = paints[usize::from(r.paint)];
    }
    Some(runs)
}

/// Voxel size (blocks) for an area `d` blocks from the camera.
fn scale_at(d: f64) -> i32 {
    if d < 320.0 {
        1
    } else if d < 640.0 {
        2
    } else {
        4
    }
}

fn build_loop() {
    crate::gen_worker::lower_current_thread_priority();
    let (lock, _) = state();
    let mut version = 0u64;
    let mut last = Instant::now() - Duration::from_secs(1);
    let mut anchor = [i64::MAX / 2; 2];
    let mut prev: Vec<u8> = Vec::new();
    loop {
        std::thread::sleep(Duration::from_millis(100));
        if last.elapsed() < Duration::from_millis(400) {
            continue;
        }
        let (camera, mut areas, palette, vanilla) = {
            let mut st = lock.lock().unwrap();
            let Some(camera) = st.camera else {
                continue;
            };
            if !st.dirty {
                continue;
            }
            st.dirty = false;
            // Pointer copies: the client tick and the growers wait on this lock.
            let areas: Vec<([i32; 2], u64, Arc<Vec<Run>>)> =
                st.areas.iter().map(|(a, (seq, r))| (*a, *seq, Arc::clone(r))).collect();
            (camera, areas, st.palette.clone(), st.vanilla)
        };
        areas.sort_unstable_by_key(|a| a.1);
        last = Instant::now();
        version += 1;
        // Kept while the camera stays within 16k blocks, so unchanged areas keep their bytes.
        let here = [
            (camera[0].floor() as i64).div_euclid(16) * 16,
            (camera[2].floor() as i64).div_euclid(16) * 16,
        ];
        if (here[0] - anchor[0]).abs() > 16_000 || (here[1] - anchor[1]).abs() > 16_000 {
            anchor = here;
        }
        let anchor = anchor;
        struct Out {
            bytes: Vec<u8>,
            boxes: u32,
            lo: [f32; 3],
            hi: [f32; 3],
        }
        let mut o = Out { bytes: Vec::with_capacity(prev.len()), boxes: 0, lo: [f32::MAX; 3], hi: [f32::MIN; 3] };
        let mut drawn: Vec<AreaBoxes> = Vec::new();
        let emit = |o: &mut Out, x: i32, z: i32, y0: i32, height: i32, word: u32, s: i32| {
            let (dx, dz) = (i64::from(x) - anchor[0], i64::from(z) - anchor[1]);
            if dx.abs() > 30_000 || dz.abs() > 30_000 {
                return;
            }
            let w0 = (dx as i16 as u16 as u32) | (dz as i16 as u16 as u32) << 16;
            let w1 = ((y0 + 1024).clamp(0, 65535) as u32) | (height.clamp(1, 65535) as u32) << 16;
            for w in [w0, w1, word, s as u32] {
                o.bytes.extend_from_slice(&w.to_le_bytes());
            }
            o.boxes += 1;
            let (bl, bh) = (
                [dx as f32, y0 as f32, dz as f32],
                [(dx + i64::from(s)) as f32, (y0 + height) as f32, (dz + i64::from(s)) as f32],
            );
            for i in 0..3 {
                o.lo[i] = o.lo[i].min(bl[i]);
                o.hi[i] = o.hi[i].max(bh[i]);
            }
        };
        for (area, _, runs) in &areas {
            let first = o.boxes;
            let centre = [
                f64::from(area[0] * AREA_BLOCKS + AREA_BLOCKS / 2),
                f64::from(area[1] * AREA_BLOCKS + AREA_BLOCKS / 2),
            ];
            let rel = [centre[0] - camera[0], centre[1] - camera[2]];
            let d = rel[0].hypot(rel[1]);
            if d > f64::from(REACH) + 64.0 || inside_vanilla(rel, vanilla) {
                continue;
            }
            let s = scale_at(d);
            let paint = |p: u16| palette.get(usize::from(p)).copied().unwrap_or(0);
            if s == 1 {
                for r in runs.iter() {
                    emit(
                        &mut o,
                        r.x,
                        r.z,
                        i32::from(r.y),
                        i32::from(r.len),
                        paint(r.paint),
                        1,
                    );
                }
            } else {
            // Coarser voxels: each run marks the s-block cells it passes through; a cell column's
            // marked cells merge into boxes, leaves winning the colour over logs.
            let mut cells: HashMap<[i32; 2], Vec<(i32, i32, u32)>> = HashMap::new();
            for r in runs.iter() {
                let y0 = i32::from(r.y).div_euclid(s);
                let y1 = (i32::from(r.y) + i32::from(r.len) - 1).div_euclid(s);
                cells
                    .entry([r.x.div_euclid(s), r.z.div_euclid(s)])
                    .or_default()
                    .push((y0, y1, paint(r.paint)));
            }
            let leaves = crate::far_ring_gpu::KIND_LEAVES;
            for ([cx, cz], mut spans) in cells {
                spans.sort_unstable_by_key(|s| s.0);
                let mut cur: Option<(i32, i32, u32)> = None;
                for (y0, y1, w) in spans {
                    match cur.as_mut() {
                        Some(c) if y0 <= c.1 + 1 => {
                            c.1 = c.1.max(y1);
                            if w >> 24 == leaves && c.2 >> 24 != leaves {
                                c.2 = w;
                            }
                        }
                        _ => {
                            if let Some(c) = cur {
                                emit(&mut o, cx * s, cz * s, c.0 * s, (c.1 - c.0 + 1) * s, c.2, s);
                            }
                            cur = Some((y0, y1, w));
                        }
                    }
                }
                if let Some(c) = cur {
                    emit(&mut o, cx * s, cz * s, c.0 * s, (c.1 - c.0 + 1) * s, c.2, s);
                }
            }
            }
            if o.boxes > first {
                drawn.push(AreaBoxes { lo: o.lo, hi: o.hi, boxes: first..o.boxes });
            }
            o.lo = [f32::MAX; 3];
            o.hi = [f32::MIN; 3];
        }
        let Out { bytes, boxes, .. } = o;
        let changed = changed_range(&prev, &bytes);
        prev.clone_from(&bytes);
        *built_slot().lock().unwrap() = Some(Arc::new(Built {
            version,
            anchor,
            bytes,
            boxes,
            changed,
            areas: drawn,
        }));
    }
}

/// The byte range of `new` that differs from `old` (to its end when the lengths differ), whole
/// boxes of 16 bytes.
fn changed_range(old: &[u8], new: &[u8]) -> std::ops::Range<usize> {
    let first = old.iter().zip(new).position(|(a, b)| a != b).unwrap_or(old.len().min(new.len()));
    let end = if old.len() == new.len() {
        new.len() - old.iter().rev().zip(new.iter().rev()).position(|(a, b)| a != b).unwrap_or(new.len() - first)
    } else {
        new.len()
    };
    let first = first / 16 * 16;
    first..end.max(first).next_multiple_of(16).min(new.len())
}

/// Areas grown and loaded, the time growing took and the part of it spent waiting for the GPU
/// (ns), for the status line.
static GROWN: AtomicU64 = AtomicU64::new(0);
static LOADED: AtomicU64 = AtomicU64::new(0);
static GROW_NS: AtomicU64 = AtomicU64::new(0);
static GPU_NS: AtomicU64 = AtomicU64::new(0);
/// Time waiting for a grower slot (ns) and ground tiles asked of the GPU.
static GATE_NS: AtomicU64 = AtomicU64::new(0);
/// Time in `stand_in_trees` (ns).
static STAND_NS: AtomicU64 = AtomicU64::new(0);
static TILES_ASKED: AtomicU64 = AtomicU64::new(0);

/// The areas in reach that are neither held nor growing (what [`next_area`] would still pick).
fn missing(st: &State) -> usize {
    let mut probe = State {
        camera: st.camera,
        vanilla: st.vanilla,
        look: st.look,
        ..Default::default()
    };
    let mut n = 0;
    while let Some(a) = next_area(&probe) {
        if !st.areas.contains_key(&a) && !st.in_flight.contains(&a) {
            n += 1;
        }
        probe.in_flight.insert(a);
    }
    n
}

/// `/ds status`: `trees=held/growing/boxes/ms an area (of it GPU wait, grower-slot wait, the
/// engine's growing)/loaded
/// from disk/ground tiles asked`, then `trees_missing=` the areas in reach not had or growing yet.
pub fn status() -> String {
    let (lock, _) = state();
    let st = lock.lock().unwrap();
    let boxes = built().map_or(0, |b| b.boxes);
    let grown = GROWN.load(Relaxed).max(1);
    format!(
        "trees={}/{}/{}/{}ms({}gpu,{}gate,{}grow)/{}disk/{}tiles trees_missing={}",
        st.areas.len(),
        st.in_flight.len(),
        boxes,
        GROW_NS.load(Relaxed) / grown / 1_000_000,
        GPU_NS.load(Relaxed) / grown / 1_000_000,
        GATE_NS.load(Relaxed) / grown / 1_000_000,
        STAND_NS.load(Relaxed) / grown / 1_000_000,
        LOADED.load(Relaxed),
        TILES_ASKED.load(Relaxed),
        missing(&st)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_saved_area_reads_back_with_its_paints() {
        let names = vec![
            ("oak_leaves".to_owned(), "minecraft:forest".to_owned()),
            ("oak_log".to_owned(), "minecraft:forest".to_owned()),
            ("jungle_leaves".to_owned(), "minecraft:jungle".to_owned()),
        ];
        let runs = vec![
            Run {
                x: -40000,
                z: 40017,
                y: 71,
                len: 5,
                paint: 1,
            },
            Run {
                x: -40000,
                z: 40017,
                y: 76,
                len: 3,
                paint: 0,
            },
            Run {
                x: 12,
                z: -7,
                y: -3,
                len: 255,
                paint: 0,
            },
            // No name for this paint: left out.
            Run {
                x: 1,
                z: 1,
                y: 1,
                len: 1,
                paint: 9,
            },
        ];
        let (got_names, got_runs) = decode(&encode(&runs, &names)).unwrap();
        let back: Vec<(i32, i32, i16, u8, &(String, String))> = got_runs
            .iter()
            .map(|r| (r.x, r.z, r.y, r.len, &got_names[usize::from(r.paint)]))
            .collect();
        let want: Vec<(i32, i32, i16, u8, &(String, String))> = runs[..3]
            .iter()
            .map(|r| (r.x, r.z, r.y, r.len, &names[usize::from(r.paint)]))
            .collect();
        assert_eq!(back, want);
        assert_eq!(got_names.len(), 2, "only the paints used are written");
        let bytes = encode(&runs, &names);
        assert!(
            decode(&bytes[..bytes.len() - 1]).is_none(),
            "a cut file is refused"
        );
    }

    #[test]
    fn areas_inside_vanilla_are_left_to_vanilla() {
        assert!(inside_vanilla([0.0, 0.0], 192.0));
        assert!(inside_vanilla([100.0, -100.0], 192.0));
        // Reaching within a chunk of vanilla's edge: grown (vanilla may not have it yet).
        assert!(!inside_vanilla([165.0, 0.0], 192.0));
        assert!(!inside_vanilla([0.0, 0.0], 0.0));
    }

    #[test]
    fn areas_reaching_within_exact_grow_on_exact_ground() {
        // An area's nearest corner, not its centre, decides.
        assert!(exact(EXACT + 40.0));
        assert!(!exact(EXACT + 100.0));
    }
}

