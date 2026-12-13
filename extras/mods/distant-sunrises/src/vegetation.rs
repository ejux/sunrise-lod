//! Vegetation survey: the stand-in canopy ([`crate::canopy`]) measured from real trees.
//!
//! Distant terrain is sampled without features, so forests are drawn as leaf crowns on a
//! jittered grid. Their look per biome (leaves, crown size, height above the ground, density)
//! comes from generating a few real decorated areas of each biome the far terrain meets
//! (`DetachedChunkGenerator::generate_area`, `Features`) on a low-priority thread and measuring
//! the trees there; biomes not surveyed yet keep the hand-written table. Results are kept per
//! world (`vegetation.txt` beside the far ring's cache) so a world is surveyed once.

use crate::canopy::CanopyKind;
use mod_api::{BlockKey, ChunkSnapshot, DetachedChunkGenerator, GenerationStage};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, RwLock};

/// A biome's measured canopy: `None` when its real trees cover too little ground to draw.
pub type Measured = Option<CanopyKind>;

/// Areas generated per biome, each `AREA` x `AREA` chunks.
const SAMPLES: usize = 3;
const AREA: usize = 3;
/// Below this share of covered ground a biome draws no canopy.
const MIN_COVER: f64 = 0.03;
/// The file format's first line.
const HEADER: &str = "distantsunrises vegetation 1";

#[derive(Default)]
struct State {
    learned: HashMap<String, Measured>,
    /// Biomes queued or being surveyed, with a block position inside them.
    queue: VecDeque<(String, [i32; 2])>,
    asked: HashSet<String>,
    source: Option<(DetachedChunkGenerator, Option<PathBuf>, String)>,
    kinds: HashMap<BlockKey, Kind>,
    center: Option<[i32; 2]>,
    scanned: Option<[i32; 2]>,
}

/// What a block is to the survey (resolved once from the vanilla names below).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Leaves or a huge mushroom's cap: canopy, with its name.
    Canopy(&'static str),
    /// Logs, wood, stems and roots.
    Trunk,
    /// Air and what lies on the ground or hangs from trees (snow, plants, vines).
    Open,
    Water,
}

const WOODS: [&str; 10] = [
    "oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove", "cherry", "pale_oak",
    "azalea",
];
const OPEN: [&str; 18] = [
    "air",
    "cave_air",
    "snow",
    "vine",
    "short_grass",
    "tall_grass",
    "fern",
    "large_fern",
    "dead_bush",
    "dandelion",
    "poppy",
    "sweet_berry_bush",
    "pale_moss_carpet",
    "pale_hanging_moss",
    "moss_carpet",
    "glow_lichen",
    "leaf_litter",
    "bush",
];

/// The survey's block classes, from `block_key` (the host's `minecraft:` id lookup).
fn kinds(block_key: &dyn Fn(&str) -> Option<BlockKey>) -> HashMap<BlockKey, Kind> {
    let mut out = HashMap::new();
    let mut put = |name: String, kind: Kind| {
        if let Some(k) = block_key(&format!("minecraft:{name}")) {
            out.insert(k, kind);
        }
    };
    for wood in WOODS {
        let leaves = format!("{wood}_leaves");
        put(leaves.clone(), Kind::Canopy(intern(&leaves)));
        for part in ["log", "wood", "stem"] {
            put(format!("{wood}_{part}"), Kind::Trunk);
        }
    }
    put(
        "flowering_azalea_leaves".into(),
        Kind::Canopy("flowering_azalea_leaves"),
    );
    for cap in ["red_mushroom_block", "brown_mushroom_block"] {
        put(cap.into(), Kind::Canopy(cap));
    }
    for trunk in ["mushroom_stem", "mangrove_roots", "muddy_mangrove_roots"] {
        put(trunk.into(), Kind::Trunk);
    }
    for open in OPEN {
        put(open.into(), Kind::Open);
    }
    put("water".into(), Kind::Water);
    out
}

fn state() -> &'static (Mutex<State>, Condvar) {
    static S: OnceLock<(Mutex<State>, Condvar)> = OnceLock::new();
    S.get_or_init(|| {
        std::thread::Builder::new()
            .name("ds-vegetation".into())
            .spawn(run)
            .ok();
        (Mutex::new(State::default()), Condvar::new())
    })
}

/// Lock-free reads for the samplers and meshers: a snapshot of what is learned.
fn table() -> &'static RwLock<HashMap<String, Measured>> {
    static T: OnceLock<RwLock<HashMap<String, Measured>>> = OnceLock::new();
    T.get_or_init(Default::default)
}

static VERSION: AtomicU64 = AtomicU64::new(0);

/// Bumped whenever a biome's canopy is learned (GPU tables and rings rebuild on a change).
pub fn version() -> u64 {
    VERSION.load(Ordering::Relaxed)
}

/// The measured canopy of `biome` (`Some(None)`: measured, no canopy), or `None` before it is
/// surveyed.
pub fn learned(biome: &str) -> Option<Measured> {
    table().read().ok()?.get(biome).copied()
}

/// Whether surveys are queued or running.
pub fn busy() -> bool {
    BUSY.load(Ordering::Relaxed)
}
static BUSY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether surveys are on (`DS_VEGETATION_SURVEY=0` turns them off).
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_VEGETATION_SURVEY").map_or(true, |v| v != "0"))
}

/// The generator and per-world cache of `dimension`; loads what an earlier session learned.
pub fn provide(
    generator: &DetachedChunkGenerator,
    cache_dir: Option<PathBuf>,
    dimension: &str,
    block_key: &dyn Fn(&str) -> Option<BlockKey>,
) {
    if !enabled() {
        return;
    }
    let (lock, wake) = state();
    let mut st = lock.lock().unwrap();
    if st.source.as_ref().is_some_and(|s| s.2 == dimension) {
        return;
    }
    st.learned.clear();
    st.queue.clear();
    st.asked.clear();
    st.scanned = None;
    if let Some(dir) = &cache_dir
        && let Ok(text) = std::fs::read_to_string(dir.join("vegetation.txt"))
    {
        st.learned = parse(&text);
        let known: Vec<String> = st.learned.keys().cloned().collect();
        st.asked.extend(known);
    }
    *table().write().unwrap() = st.learned.clone();
    VERSION.fetch_add(1, Ordering::Relaxed);
    st.kinds = kinds(block_key);
    st.source = Some((generator.clone(), cache_dir, dimension.to_owned()));
    wake.notify_all();
}

/// A sampler met `biome` at block `(x, z)`: surveys it once (cheap after the first call).
pub fn note(biome: &str, x: i32, z: i32) {
    if !enabled() || learned(biome).is_some() {
        return;
    }
    let (lock, wake) = state();
    let Ok(mut st) = lock.try_lock() else { return };
    if st.asked.insert(biome.to_owned()) {
        st.queue.push_back((biome.to_owned(), [x, z]));
        wake.notify_all();
    }
}

/// Work for the survey thread.
enum Work {
    Survey(String, [i32; 2]),
    /// Find the biomes around this block position.
    Scan([i32; 2]),
}

fn run() {
    crate::gen_worker::lower_current_thread_priority();
    let (lock, wake) = state();
    loop {
        let (work, generator, dir, kinds) = {
            let mut st = lock.lock().unwrap();
            loop {
                if let Some((g, d, _)) = st.source.as_ref() {
                    let (g, d, k) = (g.clone(), d.clone(), st.kinds.clone());
                    if let Some(job) = st.queue.pop_front() {
                        BUSY.store(true, Ordering::Relaxed);
                        break (Work::Survey(job.0, job.1), g, d, k);
                    }
                    if let Some(c) = st.center
                        && st.scanned.is_none_or(|s| {
                            (s[0] - c[0]).abs().max((s[1] - c[1]).abs()) > SCAN_MOVE
                        })
                    {
                        st.scanned = Some(c);
                        break (Work::Scan(c), g, d, k);
                    }
                }
                BUSY.store(false, Ordering::Relaxed);
                st = wake
                    .wait_timeout(st, std::time::Duration::from_secs(2))
                    .unwrap()
                    .0;
            }
        };
        match work {
            Work::Scan(center) => {
                for (biome, at) in scan(&generator, center) {
                    note_blocking(&biome, at);
                }
            }
            Work::Survey(biome, at) => {
                let measured = survey(&generator, &kinds, &biome, at);
                let mut st = lock.lock().unwrap();
                st.learned.insert(biome.clone(), measured);
                table().write().unwrap().insert(biome.clone(), measured);
                VERSION.fetch_add(1, Ordering::Relaxed);
                if let Some(dir) = dir {
                    let _ = std::fs::create_dir_all(&dir);
                    let _ = std::fs::write(dir.join("vegetation.txt"), format(&st.learned));
                }
                eprintln!("distantsunrises: vegetation of {biome}: {measured:?}");
            }
        }
    }
}

/// Rescan once the camera moved this far (blocks) from the last scan.
const SCAN_MOVE: i32 = 1024;
/// The scan grid: `SCAN_SIDE`^2 samples `SCAN_STEP` blocks apart around the camera.
const SCAN_STEP: i32 = 48;
const SCAN_SIDE: usize = 64;

/// The biomes of the surface grid around `center`, nearest first, each at a sample whose four
/// neighbours share it (inside the biome, not on an edge).
fn scan(generator: &DetachedChunkGenerator, center: [i32; 2]) -> Vec<(String, [i32; 2])> {
    let half = SCAN_STEP * SCAN_SIDE as i32 / 2;
    let origin = [center[0] - half, center[1] - half];
    let Ok(grid) = generator.sample_surface_grid(origin, SCAN_STEP, SCAN_SIDE, false) else {
        return Vec::new();
    };
    let mut found: HashMap<String, (i64, [i32; 2])> = HashMap::new();
    let n = SCAN_SIDE;
    for dz in 1..n - 1 {
        for dx in 1..n - 1 {
            let Some(b) = grid.biome_index(dx, dz) else {
                continue;
            };
            let inside = [(dx - 1, dz), (dx + 1, dz), (dx, dz - 1), (dx, dz + 1)]
                .iter()
                .all(|&(x, z)| grid.biome_index(x, z) == Some(b));
            let Some(key) = grid.biome(dx, dz) else {
                continue;
            };
            if !inside {
                continue;
            }
            let at = [
                origin[0] + dx as i32 * SCAN_STEP,
                origin[1] + dz as i32 * SCAN_STEP,
            ];
            let d = i64::from(at[0] - center[0]).pow(2) + i64::from(at[1] - center[1]).pow(2);
            let e = found
                .entry(key.identifier().as_str().to_owned())
                .or_insert((d, at));
            if d < e.0 {
                *e = (d, at);
            }
        }
    }
    let mut out: Vec<_> = found.into_iter().map(|(b, (d, at))| (d, b, at)).collect();
    out.sort();
    out.into_iter().map(|(_, b, at)| (b, at)).collect()
}

/// [`note`] from the survey thread itself (waits for the lock).
fn note_blocking(biome: &str, at: [i32; 2]) {
    if learned(biome).is_some() {
        return;
    }
    let mut st = state().0.lock().unwrap();
    if st.asked.insert(biome.to_owned()) {
        st.queue.push_back((biome.to_owned(), at));
    }
}

/// Client side, every tick: the camera's block position (scans follow it).
pub fn set_center(x: f64, z: f64) {
    if !enabled() {
        return;
    }
    if let Ok(mut st) = state().0.try_lock() {
        st.center = Some([x as i32, z as i32]);
    }
}

/// Running totals over the surveyed columns of one biome.
#[derive(Default, Debug)]
struct Tally {
    columns: u64,
    covered: u64,
    trunks: u64,
    /// Leaf top + 1 above the ground, and the leaf run's thickness, over covered columns.
    above: u64,
    thick: u64,
    leaves: HashMap<&'static str, u64>,
}

fn survey(
    generator: &DetachedChunkGenerator,
    kinds: &HashMap<BlockKey, Kind>,
    biome: &str,
    at: [i32; 2],
) -> Measured {
    let mut tally = Tally::default();
    // The area centred on the noted position, then two beside it.
    let half = (AREA as i32) * 8;
    for k in 0..SAMPLES as i32 {
        let (x, z) = (at[0] + (k % 2) * half * 2, at[1] + (k / 2) * half * 2);
        let origin = [(x - half) >> 4, (z - half) >> 4];
        let Ok(chunks) = generator.generate_area(origin, [AREA, AREA], GenerationStage::Features)
        else {
            continue;
        };
        let min = [origin[0] * 16, origin[1] * 16];
        for chunk in &chunks {
            measure(chunk, kinds, biome, min, AREA as i32 * 16, &mut tally);
        }
    }
    canopy_from(&tally)
}

/// Adds `chunk`'s columns of `biome` to `tally`, skipping a 2-block border of the area (trees
/// across it come from neighbours the detached area does not decorate).
fn measure(
    chunk: &ChunkSnapshot,
    kinds: &HashMap<BlockKey, Kind>,
    biome: &str,
    min: [i32; 2],
    side: i32,
    tally: &mut Tally,
) {
    let [cx, cz] = chunk.pos();
    let (bottom, top) = (chunk.min_y(), chunk.min_y() + chunk.height());
    // `None`: some other block (ground).
    let kind = |lx: u8, y: i32, lz: u8| {
        chunk
            .block_state(lx, y, lz)
            .map_or(Some(Kind::Open), |s| kinds.get(&s.block()).copied())
    };
    let above_ground =
        |k: Option<Kind>| matches!(k, Some(Kind::Open | Kind::Canopy(_) | Kind::Trunk));
    for lz in 0..16u8 {
        for lx in 0..16u8 {
            let (x, z) = (cx * 16 + i32::from(lx), cz * 16 + i32::from(lz));
            let (ox, oz) = (x - min[0], z - min[1]);
            if ox < 2 || oz < 2 || ox >= side - 2 || oz >= side - 2 {
                continue;
            }
            let Some(surface) = chunk.heightmap(mod_api::Heightmap::WorldSurface, lx, lz) else {
                continue;
            };
            // The highest block that is not open (snow, plants, vines).
            let mut y = surface.min(top) - 1;
            while y > bottom && kind(lx, y, lz) == Some(Kind::Open) {
                y -= 1;
            }
            let first = kind(lx, y, lz);
            if first == Some(Kind::Water)
                || chunk
                    .biome(lx, y, lz)
                    .is_none_or(|b| b.identifier().as_str() != biome)
            {
                continue;
            }
            tally.columns += 1;
            if let Some(Kind::Canopy(leaves)) = first {
                let mut yy = y;
                while yy > bottom && matches!(kind(lx, yy - 1, lz), Some(Kind::Canopy(_))) {
                    yy -= 1;
                }
                let thick = y - yy + 1;
                while yy > bottom && above_ground(kind(lx, yy - 1, lz)) {
                    yy -= 1;
                }
                tally.covered += 1;
                tally.above += (y + 1 - yy).max(1) as u64;
                tally.thick += thick.max(1) as u64;
                *tally.leaves.entry(leaves).or_default() += 1;
            }
            // A trunk base: a trunk block on the ground.
            let mut yy = y;
            while yy > bottom && above_ground(kind(lx, yy, lz)) {
                if kind(lx, yy, lz) == Some(Kind::Trunk) && !above_ground(kind(lx, yy - 1, lz)) {
                    tally.trunks += 1;
                    break;
                }
                yy -= 1;
            }
        }
    }
}

/// The stand-in canopy that draws `tally`: coverage as measured, crowns of the measured area per
/// trunk, the leaf layer at the measured height above the ground.
fn canopy_from(t: &Tally) -> Measured {
    if t.columns < 64 {
        return None;
    }
    let cover = t.covered as f64 / t.columns as f64;
    if cover < MIN_COVER || t.trunks == 0 {
        return None;
    }
    let per_tree = t.covered as f64 / t.trunks as f64;
    let radius = (((per_tree + 4.0).sqrt() - 1.0) / 2.0)
        .round()
        .clamp(1.0, 6.0) as i32;
    let side = 2 * radius + 1;
    let area = f64::from(side * side - 4);
    let spacing = (area / cover.min(0.95))
        .sqrt()
        .round()
        .clamp(f64::from(side), 64.0) as i32;
    let hi = (t.above as f64 / t.covered as f64).round().max(2.0) as i32;
    let thick = (t.thick as f64 / t.covered as f64).round().max(1.0) as i32;
    let lo = (hi - thick).max(1);
    let leaves = t.leaves.iter().max_by_key(|(_, n)| **n).map(|(b, _)| *b)?;
    Some(CanopyKind {
        leaves,
        spacing,
        radius,
        height: (lo, hi.max(lo + 1)),
    })
}

/// Leaf names live for the game (a handful of blocks).
fn intern(name: &str) -> &'static str {
    static NAMES: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut names = NAMES.lock().unwrap();
    if let Some(n) = names.iter().find(|n| **n == name) {
        return n;
    }
    let n: &'static str = Box::leak(name.to_owned().into_boxed_str());
    names.push(n);
    n
}

fn format(learned: &HashMap<String, Measured>) -> String {
    let mut lines: Vec<String> = learned
        .iter()
        .map(|(biome, m)| match m {
            Some(k) => format!(
                "{biome} {} {} {} {} {}",
                k.leaves, k.spacing, k.radius, k.height.0, k.height.1
            ),
            None => format!("{biome} none"),
        })
        .collect();
    lines.sort();
    format!("{HEADER}\n{}\n", lines.join("\n"))
}

fn parse(text: &str) -> HashMap<String, Measured> {
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return HashMap::new();
    }
    lines
        .filter_map(|line| {
            let f: Vec<&str> = line.split_whitespace().collect();
            match f.as_slice() {
                [biome, "none"] => Some(((*biome).to_owned(), None)),
                [biome, leaves, s, r, lo, hi] => Some((
                    (*biome).to_owned(),
                    Some(CanopyKind {
                        leaves: intern(leaves),
                        spacing: s.parse().ok()?,
                        radius: r.parse().ok()?,
                        height: (lo.parse().ok()?, hi.parse().ok()?),
                    }),
                )),
                _ => None,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dense_forest_tally_becomes_a_close_canopy() {
        let mut t = Tally {
            columns: 1000,
            covered: 700,
            trunks: 30,
            above: 700 * 7,
            thick: 700 * 3,
            ..Default::default()
        };
        t.leaves.insert("oak_leaves", 500);
        t.leaves.insert("birch_leaves", 200);
        let k = canopy_from(&t).unwrap();
        assert_eq!(k.leaves, "oak_leaves");
        assert_eq!(k.height, (4, 7));
        // ~23 covered columns per tree: radius 2 (21 columns), spacing for 70% coverage.
        assert_eq!(k.radius, 2);
        assert_eq!(k.spacing, 5);
    }

    #[test]
    fn sparse_trees_draw_no_canopy() {
        let t = Tally {
            columns: 1000,
            covered: 10,
            trunks: 1,
            above: 50,
            thick: 20,
            ..Default::default()
        };
        assert_eq!(canopy_from(&t), None);
    }

    #[test]
    fn the_file_round_trips() {
        let mut m = HashMap::new();
        m.insert("minecraft:plains".to_owned(), None);
        m.insert(
            "minecraft:forest".to_owned(),
            Some(CanopyKind {
                leaves: intern("oak_leaves"),
                spacing: 6,
                radius: 2,
                height: (3, 7),
            }),
        );
        assert_eq!(parse(&format(&m)), m);
        assert!(parse("garbage\nminecraft:forest none").is_empty());
    }
}
