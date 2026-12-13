//! Vanilla's own trees in the far terrain, where they grow and as they are shaped.
//!
//! The far ring's 1, 2 and 4-block levels draw ground only. These trees stand on it instead: for
//! each 2 x 2-chunk area out to [`REACH`] blocks (nearest first, on low-priority threads), the
//! GPU sampler gives the ground of the area and the chunk around it (one 64 x 64-block tile at
//! 1-block spacing: the ring's own heights and surface blocks), and
//! `DetachedChunkGenerator::stand_in_trees` grows the biome tree features on it with vanilla's
//! seeds, placement and shapes. A tree stands where the live world grows it as far as the
//! estimate matches the real ground (a feature's trees share one random: where the ground
//! differs, a tree can fail and the feature's later ones move).
//!
//! Their blocks are kept as vertical runs and drawn as boxes by the far ring's pipeline (its box
//! mode, `far_ring_geom.glsl`): whole blocks near the camera, 2 and 4-block voxels farther out,
//! hidden over the chunks vanilla draws. `DS_TREES=0` turns them off.

use mod_api::{BlockKey, BlockState, DetachedChunkGenerator};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Chunks a side of one area: with the chunk around it, one GPU tile of 64 x 64 blocks.
const AREA: i32 = 2;
const AREA_BLOCKS: i32 = AREA * 16;
/// Window side in blocks (the area and one chunk around it).
const WINDOW: usize = ((AREA + 2) * 16) as usize;
/// How far out the trees reach (blocks): the far ring's 1-4 block levels.
pub const REACH: i32 = 1024;
/// Areas are dropped past this.
const KEEP: i32 = REACH + 256;
const WORKERS: usize = 3;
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
    /// rgb | kind << 24 of each paint, and the paint of a (block, biome).
    palette: Vec<u32>,
    paint_of: HashMap<(BlockKey, String), u16>,
    areas: HashMap<[i32; 2], Vec<Run>>,
    in_flight: HashSet<[i32; 2]>,
    camera: Option<[f64; 3]>,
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
    st.in_flight.clear();
    st.palette.clear();
    st.paint_of.clear();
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

/// The camera this frame (world position).
pub fn set_camera(camera: [f64; 3]) {
    if !enabled() {
        return;
    }
    let (lock, wake) = state();
    let mut st = lock.lock().unwrap();
    let moved = st
        .camera
        .is_none_or(|c| (c[0] - camera[0]).abs() > 16.0 || (c[2] - camera[2]).abs() > 16.0);
    st.camera = Some(camera);
    if moved {
        st.dirty = true;
        let area = area_of(camera);
        let keep = KEEP / AREA_BLOCKS;
        st.areas
            .retain(|a, _| (a[0] - area[0]).abs() <= keep && (a[1] - area[1]).abs() <= keep);
        wake.notify_all();
    }
}

fn area_of(camera: [f64; 3]) -> [i32; 2] {
    [
        (camera[0].floor() as i64).div_euclid(i64::from(AREA_BLOCKS)) as i32,
        (camera[2].floor() as i64).div_euclid(i64::from(AREA_BLOCKS)) as i32,
    ]
}

/// The nearest area within reach not yet grown or growing (by rings around the camera's).
fn next_area(st: &State) -> Option<[i32; 2]> {
    let c = area_of(st.camera?);
    let reach = REACH / AREA_BLOCKS;
    for r in 0..=reach {
        let mut best: Option<(i64, [i32; 2])> = None;
        for dz in -r..=r {
            for dx in -r..=r {
                if dx.abs() != r && dz.abs() != r {
                    continue;
                }
                let a = [c[0] + dx, c[1] + dz];
                if st.areas.contains_key(&a) || st.in_flight.contains(&a) {
                    continue;
                }
                let d = i64::from(dx).pow(2) + i64::from(dz).pow(2);
                if best.is_none_or(|b| d < b.0) {
                    best = Some((d, a));
                }
            }
        }
        if let Some((_, a)) = best {
            return Some(a);
        }
    }
    None
}

fn work() {
    crate::gen_worker::lower_current_thread_priority();
    let (lock, wake) = state();
    loop {
        let (generator, dimension, epoch, area, tops) = {
            let mut st = lock.lock().unwrap();
            loop {
                if st.source.is_some()
                    && let Some(a) = next_area(&st)
                {
                    st.in_flight.insert(a);
                    let (g, d) = st.source.clone().unwrap();
                    break (g, d, st.epoch, a, st.tops.clone());
                }
                st = wake.wait(st).unwrap();
            }
        };
        let at = Instant::now();
        let runs = grow(&generator, &dimension, area, &tops, epoch);
        if runs.is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            GROWN.fetch_add(1, Relaxed);
            GROW_NS.fetch_add(at.elapsed().as_nanos() as u64, Relaxed);
        }
        let mut st = lock.lock().unwrap();
        st.in_flight.remove(&area);
        if st.epoch != epoch {
            continue;
        }
        match runs {
            Some(runs) => {
                st.areas.insert(area, runs);
                st.dirty = true;
                wake.notify_all();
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
) -> Option<Vec<Run>> {
    let chunk = [area[0] * AREA, area[1] * AREA];
    let origin = [(chunk[0] - 1) * 16, (chunk[1] - 1) * 16];
    let raw = crate::far_gen_gpu::sample(generator, dimension, origin, 1, false, false)?;
    let sub = crate::far_ring::SUB_SIDE as usize;
    let mut levels = Vec::with_capacity(WINDOW * WINDOW);
    let mut ground = Vec::with_capacity(WINDOW * WINDOW);
    for z in 0..WINDOW {
        for x in 0..WINDOW {
            let i = z * sub + x;
            let (h, b) = (raw.heights[i], raw.biomes[i]);
            if !h.is_finite() || b == u8::MAX {
                levels.push(f32::NAN);
                ground.push(None);
                continue;
            }
            levels.push(h);
            ground.push(tops.get(raw.top(usize::from(b))).copied());
        }
    }
    let blocks = generator
        .stand_in_trees(chunk, [AREA as usize, AREA as usize], &levels, &ground)
        .ok()?;
    let biome_at = |x: i32, z: i32| -> Option<&str> {
        let (dx, dz) = (x - origin[0], z - origin[1]);
        if dx < 0 || dz < 0 || dx >= WINDOW as i32 || dz >= WINDOW as i32 {
            return None;
        }
        let b = raw.biomes[dz as usize * sub + dx as usize];
        raw.palette.get(usize::from(b)).map(String::as_str)
    };
    // Column by column, bottom up: runs of one paint.
    let mut cols: HashMap<[i32; 2], Vec<(i32, u16)>> = HashMap::new();
    {
        let (lock, _) = state();
        let mut st = lock.lock().unwrap();
        if st.epoch != epoch {
            return Some(Vec::new());
        }
        for (pos, block) in blocks {
            let key = block.block();
            let Some((name, kind)) = st.blocks.get(&key).cloned() else {
                continue;
            };
            let biome = biome_at(pos[0], pos[2])
                .unwrap_or("minecraft:plains")
                .to_owned();
            let paint = match st.paint_of.get(&(key, biome.clone())) {
                Some(&p) => p,
                None => {
                    let c = crate::colors::block_color(&name, &biome, 0);
                    let word =
                        u32::from(c[0]) | u32::from(c[1]) << 8 | u32::from(c[2]) << 16 | kind << 24;
                    let p = st.palette.len().min(usize::from(u16::MAX)) as u16;
                    if st.palette.len() < usize::from(u16::MAX) {
                        st.palette.push(word);
                    }
                    st.paint_of.insert((key, biome), p);
                    p
                }
            };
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
    loop {
        std::thread::sleep(Duration::from_millis(100));
        if last.elapsed() < Duration::from_millis(400) {
            continue;
        }
        let (camera, areas, palette) = {
            let mut st = lock.lock().unwrap();
            let Some(camera) = st.camera else {
                continue;
            };
            if !st.dirty {
                continue;
            }
            st.dirty = false;
            let areas: Vec<([i32; 2], Vec<Run>)> =
                st.areas.iter().map(|(a, r)| (*a, r.clone())).collect();
            (camera, areas, st.palette.clone())
        };
        last = Instant::now();
        version += 1;
        let anchor = [
            (camera[0].floor() as i64).div_euclid(16) * 16,
            (camera[2].floor() as i64).div_euclid(16) * 16,
        ];
        let mut bytes = Vec::new();
        let mut boxes = 0u32;
        let mut emit = |x: i32, z: i32, y0: i32, height: i32, word: u32, s: i32| {
            let (dx, dz) = (i64::from(x) - anchor[0], i64::from(z) - anchor[1]);
            if dx.abs() > 30_000 || dz.abs() > 30_000 {
                return;
            }
            let w0 = (dx as i16 as u16 as u32) | (dz as i16 as u16 as u32) << 16;
            let w1 = ((y0 + 1024).clamp(0, 65535) as u32) | (height.clamp(1, 65535) as u32) << 16;
            for w in [w0, w1, word, s as u32] {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            boxes += 1;
        };
        for (area, runs) in &areas {
            let centre = [
                f64::from(area[0] * AREA_BLOCKS + AREA_BLOCKS / 2),
                f64::from(area[1] * AREA_BLOCKS + AREA_BLOCKS / 2),
            ];
            let d = (centre[0] - camera[0]).hypot(centre[1] - camera[2]);
            if d > f64::from(REACH) + 64.0 {
                continue;
            }
            let s = scale_at(d);
            let paint = |p: u16| palette.get(usize::from(p)).copied().unwrap_or(0);
            if s == 1 {
                for r in runs {
                    emit(
                        r.x,
                        r.z,
                        i32::from(r.y),
                        i32::from(r.len),
                        paint(r.paint),
                        1,
                    );
                }
                continue;
            }
            // Coarser voxels: each run marks the s-block cells it passes through; a cell column's
            // marked cells merge into boxes, leaves winning the colour over logs.
            let mut cells: HashMap<[i32; 2], Vec<(i32, i32, u32)>> = HashMap::new();
            for r in runs {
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
                                emit(cx * s, cz * s, c.0 * s, (c.1 - c.0 + 1) * s, c.2, s);
                            }
                            cur = Some((y0, y1, w));
                        }
                    }
                }
                if let Some(c) = cur {
                    emit(cx * s, cz * s, c.0 * s, (c.1 - c.0 + 1) * s, c.2, s);
                }
            }
        }
        *built_slot().lock().unwrap() = Some(Arc::new(Built {
            version,
            anchor,
            bytes,
            boxes,
        }));
    }
}

/// Areas grown and the time they took (ns), for the status line.
static GROWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GROW_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `/ds status`: `trees=areas held/growing/boxes drawn/ms an area`.
pub fn status() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let (lock, _) = state();
    let st = lock.lock().unwrap();
    let boxes = built().map_or(0, |b| b.boxes);
    let grown = GROWN.load(Relaxed).max(1);
    format!(
        "trees={}/{}/{}/{}ms",
        st.areas.len(),
        st.in_flight.len(),
        boxes,
        GROW_NS.load(Relaxed) / grown / 1_000_000
    )
}
