//! GPU generation of far-ring tiles (`DS_FAR_GEN=cpu|gpu|auto`, default auto).
//!
//! The sampling threads of `far_ring` ask here for a tile before sampling it on the CPU. A
//! request waits in a queue; each frame the render thread (inside a compute pass) dispatches up
//! to [`tiles_per_frame`] of them with `ds_far_gen.csh`, reads the result back a frame or more
//! later, and answers the thread with a [`RawTile`] exactly like the CPU sampler's, so colouring,
//! the disk cache and the upload path are unchanged. Anything that goes wrong (no compute, no
//! exportable generator, a failed dispatch or readback, a slow answer) answers `None` and the
//! thread samples on the CPU.

use crate::far_ring::{RawTile, SUB_SIDE};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const SHADER: &str = "distantsunrises:ds_far_gen";
const GROUP: u32 = 64;
const SAMPLES: usize = (SUB_SIDE * SUB_SIDE) as usize;
/// Bytes of one tile's output: a f32 height and a biome entry per sub-sample.
const TILE_BYTES: u64 = (SAMPLES * 8) as u64;
/// Tiles the output buffer can hold between a dispatch and its readback (a few frames of
/// [`URGENT_TILES_MAX`]).
const SLOTS: usize = 160;
/// At most this many urgent tiles (the trees' ground) in one frame.
const URGENT_TILES_MAX: usize = 12;

/// Urgent tiles this frame may take, out of the ring's GPU budget `budget_cells`: a fixed count
/// per frame, never more in a longer frame (scaling with frame time made one slow frame buy a
/// slower one). While the far ring still has tiles to write, two, not charged to it: the trees
/// keep moving but the terrain comes first. Otherwise what the budget buys at about four ring
/// cells a sample (1-block tiles miss the lattice fast path), at least one.
fn urgent_tiles(budget_cells: usize, ring_pending: bool) -> usize {
    if ring_pending {
        return 2;
    }
    (budget_cells / (4 * SAMPLES)).clamp(1, URGENT_TILES_MAX)
}
const GEN_PARAMS_BYTES: u32 = 256;
/// Node values one set may hold (`float v[256]` in `ds_far_gen.csh`).
const MAX_SET_NODES: u32 = 256;
/// Far-ring cells one pace unit buys (a pace unit was one 64 x 64 readback tile; a ring cell
/// costs about a quarter of one with the lattice-corner fast path).
const RING_UNIT_CELLS: usize = 1024;
/// Words per biome in the colour table ([`lut_words`]).
const LUT_WORDS: usize = 8;
/// How long a sampling thread waits for the GPU before taking the tile itself.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(8);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Cpu,
    Gpu,
    Auto,
}

pub fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS_FAR_GEN").as_deref() {
        Ok("cpu") => Mode::Cpu,
        Ok("gpu") => Mode::Gpu,
        _ => Mode::Auto,
    })
}

/// Tiles dispatched per frame at most (`DS_FAR_GEN_TILES`, default 24); the frame-time
/// controller ([`Pace`]) keeps the actual number lower whenever frames get longer.
pub fn tiles_per_frame() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("DS_FAR_GEN_TILES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(24)
            .clamp(1, SLOTS)
    })
}

/// Where a dispatch's samples are: the first one's block position, their spacing, the row
/// length, and whether noise is band-limited at that spacing.
struct Grid {
    origin: [i32; 2],
    step: i32,
    side: i32,
    band: bool,
}

/// One tile's work: where its sub-samples are and how they are filtered.
struct Request {
    grid: Grid,
    urgent: bool,
    /// The tile's words, decoded by the waiting thread (not on the render thread).
    reply: Sender<Option<Vec<u8>>>,
    program: u64,
    /// [`URGENT_EPOCH`] when asked: urgent requests from before a jump are dropped unrun.
    epoch: u64,
    asked: std::time::Instant,
}

/// Bumped when the near LOD's camera jumps ([`new_urgent_epoch`]): queued urgent tiles asked
/// for the old place are answered `None` instead of being run (they went ahead of the new
/// place's for 1-3 s after a /tp).
static URGENT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn new_urgent_epoch() {
    URGENT_EPOCH.fetch_add(1, Ordering::Relaxed);
}

/// Whether a queued request is still wanted: not from before a jump, nor given up on.
fn stale(r: &Request) -> bool {
    (r.urgent && r.epoch != URGENT_EPOCH.load(Ordering::Relaxed)) || r.asked.elapsed() > ANSWER_TIMEOUT
}

pub struct Program {
    id: u64,
    dimension: String,
    program: Arc<mod_api::SurfaceProgram>,
}

struct Shared {
    queue: VecDeque<Request>,
    /// The program of the viewed dimension, once a sampling thread built it.
    program: Option<Arc<Program>>,
    next_id: u64,
}

static SHARED: Mutex<Shared> = Mutex::new(Shared {
    queue: VecDeque::new(),
    program: None,
    next_id: 1,
});
/// Set once the render thread has the pipeline and buffers for the current program.
static READY: AtomicBool = AtomicBool::new(false);
/// Set when the GPU path failed for good (this run): everything samples on the CPU.
static FAILED: AtomicBool = AtomicBool::new(false);
static DISPATCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ANSWERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `DS_FAR_GEN_VERIFY=1`: every GPU tile ([`sample_tiles`], all callers) is also sampled on the
/// CPU and compared. Parity report in `ds status`, per log2(step): samples, height misses over
/// one block (any difference for exact tops), biome misses, largest and mean height
/// difference in blocks.
pub fn verify_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("DS_FAR_GEN_VERIFY").is_some())
}

const LEVELS: usize = 16;
/// Per bucket: samples, height misses, biome misses, max |diff| and sum |diff| in 1/1024 block.
static CMP: [[std::sync::atomic::AtomicU64; 5]; LEVELS] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 5] }; LEVELS];

/// Adds one tile's GPU-vs-CPU differences to the parity counters of bucket `level`.
pub fn compare(level: u8, gpu: &RawTile, cpu: &RawTile) {
    let l = usize::from(level).min(LEVELS - 1);
    let (mut n, mut bad_h, mut bad_b, mut max_d, mut sum_d) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for i in 0..gpu.heights.len() {
        let (a, b) = (gpu.heights[i], cpu.heights[i]);
        if a.is_nan() != b.is_nan() {
            bad_h += 1;
            continue;
        }
        if a.is_nan() {
            continue;
        }
        n += 1;
        let d = (a - b).abs();
        let fixed = (f64::from(d) * 1024.0) as u64;
        max_d = max_d.max(fixed);
        sum_d += fixed;
        // Exact tops (steps up to 8) must match to the block; the far surface within one.
        if d > if exact_tops_enabled() && l <= 3 { 0.5 } else { 1.0 } {
            bad_h += 1;
        }
        let name = |t: &RawTile| t.palette.get(usize::from(t.biomes[i])).cloned();
        if name(gpu) != name(cpu) {
            bad_b += 1;
        }
    }
    CMP[l][0].fetch_add(n, Ordering::Relaxed);
    CMP[l][1].fetch_add(bad_h, Ordering::Relaxed);
    CMP[l][2].fetch_add(bad_b, Ordering::Relaxed);
    CMP[l][3].fetch_max(max_d, Ordering::Relaxed);
    CMP[l][4].fetch_add(sum_d, Ordering::Relaxed);
}

/// The CPU twin of one GPU tile (`sample_surface_grid`, what the kernel reproduces), compared.
/// With exact tops on, the heights are `SurfaceTables::exact_top` on the kernel's own tables.
fn verify_tile(
    generator: &mod_api::DetachedChunkGenerator,
    program: &mod_api::SurfaceProgram,
    origin: [i32; 2],
    step: i32,
    band: bool,
    gpu: &RawTile,
) {
    let side = SUB_SIDE as usize;
    let Ok(grid) = generator.sample_surface_grid(origin, step, side, band) else {
        return;
    };
    let mut cpu = RawTile::empty();
    for idx in 0..side * side {
        let (x, z) = (idx % side, idx / side);
        if let (Some(h), Some(b)) = (grid.height(x, z), grid.biome(x, z)) {
            cpu.put(idx, h, b.identifier().as_str());
        }
    }
    let grid = Grid { origin, step, side: SUB_SIDE, band };
    if let Some(exact) = exact_for(&grid, program) {
        let tables = mod_api::SurfaceTables { words: &program.words };
        let limit = if band { 0.5 / step as f32 } else { 0.0 };
        let [min_y, max_y] = program.clamp_y;
        for idx in 0..side * side {
            let x = origin[0] + (idx % side) as i32 * step;
            let z = origin[1] + (idx / side) as i32 * step;
            let level = tables.surface_level(program.surface_set, program.surface_root, x, z, limit);
            if !level.is_finite() {
                continue;
            }
            let start = (level.floor() as i32 + 32).clamp(min_y, max_y);
            let top = tables.exact_top(exact, [x, z], [start, min_y, max_y]).0;
            cpu.heights[idx] = top.map_or(f32::NAN, |t| t as f32);
        }
    }
    compare(step.max(1).ilog2() as u8, gpu, &cpu);
}

fn parity_report() -> String {
    if !verify_enabled() {
        return String::new();
    }
    let mut out = String::new();
    let eps = *EPS.lock().unwrap();
    if eps.0 > 0 {
        out.push_str(&format!(
            " eps={}/{:e}/{:e}/{}/{:.3}",
            eps.0,
            eps.1,
            eps.2 / eps.0 as f64,
            eps.3,
            eps.4
        ));
    }
    out.push_str(" parity=");
    for (l, c) in CMP.iter().enumerate() {
        let n = c[0].load(Ordering::Relaxed);
        if n > 0 {
            out.push_str(&format!(
                "{l}:{n}/{}/{}/{:.3}/{:.4},",
                c[1].load(Ordering::Relaxed),
                c[2].load(Ordering::Relaxed),
                c[3].load(Ordering::Relaxed) as f64 / 1024.0,
                c[4].load(Ordering::Relaxed) as f64 / 1024.0 / n as f64
            ));
        }
    }
    out
}

/// Near LOD (urgent) requests answered by the GPU.
static LOD_ANSWERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `ds status` fragment.
pub fn status() -> String {
    format!(
        "far_gen={:?}{} gpu_tiles={}/{} lod_gpu={}{}",
        mode(),
        if FAILED.load(Ordering::Relaxed) {
            "(failed)"
        } else if READY.load(Ordering::Relaxed) {
            "(on)"
        } else {
            "(off)"
        },
        ANSWERED.load(Ordering::Relaxed),
        DISPATCHED.load(Ordering::Relaxed),
        LOD_ANSWERED.load(Ordering::Relaxed),
        parity_report(),
    )
}

/// GPU sampling is on and answering.
pub fn ready() -> bool {
    mode() != Mode::Cpu && READY.load(Ordering::Relaxed) && !FAILED.load(Ordering::Relaxed)
}

/// The viewed dimension's GPU program, built here on first use (about a second, holding the
/// lock so other callers wait for it). `None` when GPU sampling is off or failed.
pub fn ensure_program(
    generator: &mod_api::DetachedChunkGenerator,
    dimension: &str,
) -> Option<Arc<Program>> {
    if mode() == Mode::Cpu || FAILED.load(Ordering::Relaxed) {
        return None;
    }
    let mut sh = SHARED.lock().unwrap();
    if let Some(p) = sh.program.clone().filter(|p| p.dimension == dimension) {
        return Some(p);
    }
    let Some(built) = generator.gpu_surface_program() else {
        FAILED.store(true, Ordering::Relaxed);
        return None;
    };
    // The shader keeps a set's node values in `float v[MAX_SET_NODES]`.
    let sizes = [built.surface_set, built.climate_set].map(|[a, b]| b.saturating_sub(a));
    if sizes.iter().any(|&n| n > MAX_SET_NODES) {
        eprintln!("distantsunrises: far gen program too large for the GPU ({sizes:?} > {MAX_SET_NODES})");
        FAILED.store(true, Ordering::Relaxed);
        return None;
    }
    // `biome_search` keeps 6 children a node (`cn[6]`) and a 40-entry stack.
    let (fan_out, stack) = climate_tree_needs(&climate_tree(&built.entries));
    if fan_out > SEARCH_CHILDREN || stack > SEARCH_STACK {
        eprintln!(
            "distantsunrises: climate tree too large for the GPU search (fan-out {fan_out}, stack {stack})"
        );
        FAILED.store(true, Ordering::Relaxed);
        return None;
    }
    let id = sh.next_id;
    sh.next_id += 1;
    let p = Arc::new(Program {
        id,
        dimension: dimension.to_owned(),
        program: Arc::new(built),
    });
    sh.program = Some(Arc::clone(&p));
    READY.store(false, Ordering::Relaxed);
    Some(p)
}

/// Whether the program of `dimension` is built.
pub fn has_program(dimension: &str) -> bool {
    SHARED
        .lock()
        .unwrap()
        .program
        .as_ref()
        .is_some_and(|p| p.dimension == dimension)
}

/// Called by a sampling thread: the tile's raw samples from the GPU, or `None` to sample on the
/// CPU. `origin`/`step` are the first sub-sample's block position and the sub-sample spacing.
/// `urgent` requests (near LOD levels) go ahead of the queued far-ring tiles.
pub fn sample(
    generator: &mod_api::DetachedChunkGenerator,
    dimension: &str,
    origin: [i32; 2],
    step: i32,
    band: bool,
    urgent: bool,
) -> Option<RawTile> {
    sample_tiles(generator, dimension, &[origin], step, band, urgent)?.pop()
}

/// [`sample`] for several tiles at once: all are queued before any is waited on, so they are
/// answered in the same frames. `None` when any of them is not had.
pub fn sample_tiles(
    generator: &mod_api::DetachedChunkGenerator,
    dimension: &str,
    origins: &[[i32; 2]],
    step: i32,
    band: bool,
    urgent: bool,
) -> Option<Vec<RawTile>> {
    let program = ensure_program(generator, dimension)?;
    if !READY.load(Ordering::Relaxed) {
        return None;
    }
    let mut replies = Vec::with_capacity(origins.len());
    let mut sh = SHARED.lock().unwrap();
    for &origin in origins {
        let (tx, rx): (Sender<Option<Vec<u8>>>, Receiver<Option<Vec<u8>>>) = channel();
        let req = Request {
            grid: Grid {
                origin,
                step,
                side: SUB_SIDE,
                band,
            },
            urgent,
            reply: tx,
            program: program.id,
            epoch: URGENT_EPOCH.load(Ordering::Relaxed),
            asked: std::time::Instant::now(),
        };
        if urgent {
            // Behind the other urgent ones: they were asked for in nearest-first order.
            let at = sh.queue.iter().take_while(|r| r.urgent).count();
            sh.queue.insert(at, req);
        } else {
            sh.queue.push_back(req);
        }
        replies.push(rx);
    }
    drop(sh);
    let deadline = std::time::Instant::now() + ANSWER_TIMEOUT;
    let mut tiles = Vec::with_capacity(origins.len());
    for (rx, &origin) in replies.into_iter().zip(origins) {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        let bytes = rx.recv_timeout(left).ok().flatten()?;
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        let grid = Grid { origin, step, side: SUB_SIDE, band };
        if exact_eps_enabled()
            && let Some(exact) = exact_for(&grid, &program.program)
        {
            verify_eps(words, &program.program, exact, &grid);
        }
        let raw = raw_from_words(words, &program.program);
        note_biomes(&raw, &Grid { origin, step, side: SUB_SIDE, band });
        if verify_enabled() {
            verify_tile(generator, &program.program, origin, step, band, &raw);
        }
        tiles.push(raw);
        if urgent {
            LOD_ANSWERED.fetch_add(1, Ordering::Relaxed);
        }
    }
    Some(tiles)
}

/// Words per climate tree node: the box (7 x min, max: the six parameters and the offset),
/// then the first child's node index and the child count (0: a leaf, whose first word is its
/// entry index).
const TREE_WORDS: usize = 16;

/// Children a node may have and stack entries `ds_far_gen.csh` `biome_search` holds.
const SEARCH_CHILDREN: usize = 6;
const SEARCH_STACK: usize = 40;

/// The largest child count of `tree`'s nodes, and the most stack entries `biome_search` can hold
/// at once: popping a node and pushing all its children adds `count - 1` per level.
fn climate_tree_needs(tree: &[i32]) -> (usize, usize) {
    fn walk(tree: &[i32], node: usize) -> (usize, usize) {
        let at = node * TREE_WORDS;
        let count = tree[at + 15] as usize;
        let first = tree[at + 14] as usize;
        (first..first + count).fold((count, 1), |(fan, stack), child| {
            let (f, s) = walk(tree, child);
            (fan.max(f), stack.max(count - 1 + s))
        })
    }
    walk(tree, 0)
}

/// The parameter points as a search tree (vanilla `Climate.RTree`, up to 6 children a node),
/// children of a node contiguous, root first. `ds_far_gen.csh` `biome_search` walks it with
/// branch and bound and picks exactly what the linear scan picks (lowest fitness, then the
/// lowest entry on a tie).
fn climate_tree(entries: &[[i32; 14]]) -> Vec<i32> {
    enum T {
        Leaf(usize),
        Node(Vec<T>),
    }
    let dim = |e: &[i32; 14], d: usize| -> (i32, i32) {
        if d < 6 {
            (e[2 * d], e[2 * d + 1])
        } else {
            (e[12], e[12])
        }
    };
    fn build(ids: &mut [usize], centre: &dyn Fn(usize, usize) -> i64) -> T {
        if ids.len() == 1 {
            return T::Leaf(ids[0]);
        }
        if ids.len() <= 6 {
            return T::Node(ids.iter().map(|&i| T::Leaf(i)).collect());
        }
        let spread = |d: usize| {
            let (lo, hi) = ids.iter().fold((i64::MAX, i64::MIN), |(lo, hi), &i| {
                (lo.min(centre(i, d)), hi.max(centre(i, d)))
            });
            hi - lo
        };
        let d = (0..7).max_by_key(|&d| spread(d)).unwrap_or(0);
        ids.sort_by_key(|&i| centre(i, d));
        let chunk = ids.len().div_ceil(6);
        T::Node(ids.chunks_mut(chunk).map(|c| build(c, centre)).collect())
    }
    fn bounds(t: &T, dim: &dyn Fn(usize, usize) -> (i32, i32)) -> [(i32, i32); 7] {
        match t {
            T::Leaf(i) => std::array::from_fn(|d| dim(*i, d)),
            T::Node(kids) => kids
                .iter()
                .map(|k| bounds(k, dim))
                .fold([(i32::MAX, i32::MIN); 7], |acc, b| {
                    std::array::from_fn(|d| (acc[d].0.min(b[d].0), acc[d].1.max(b[d].1)))
                }),
        }
    }
    if entries.is_empty() {
        return vec![0; TREE_WORDS];
    }
    let centre = |i: usize, d: usize| {
        let (lo, hi) = dim(&entries[i], d);
        i64::from(lo) + i64::from(hi)
    };
    let dim_of = |i: usize, d: usize| dim(&entries[i], d);
    let mut ids: Vec<usize> = (0..entries.len()).collect();
    let root = build(&mut ids, &centre);
    // Breadth first, so each node's children sit together.
    let mut out: Vec<[i32; TREE_WORDS]> = Vec::new();
    let mut queue: std::collections::VecDeque<&T> = std::collections::VecDeque::from([&root]);
    let mut next = 1i32;
    while let Some(t) = queue.pop_front() {
        let mut node = [0i32; TREE_WORDS];
        for (d, (lo, hi)) in bounds(t, &dim_of).into_iter().enumerate() {
            node[2 * d] = lo;
            node[2 * d + 1] = hi;
        }
        match t {
            T::Leaf(i) => node[14] = *i as i32,
            T::Node(kids) => {
                node[14] = next;
                node[15] = kids.len() as i32;
                next += kids.len() as i32;
                queue.extend(kids.iter());
            }
        }
        out.push(node);
    }
    out.into_iter().flatten().collect()
}

/// The far-ring colour table, [`LUT_WORDS`] per biome of `biomes` (`ds_far_gen.csh`
/// `ring_cell`): the surface block's colour at heights 40, 60, 100, 200 and 240 (the
/// thresholds of `far_ring::surface_block`), the water colour, and the canopy's leaves colour
/// with its ground coverage (0-255) in the top byte (0: no canopy), and the canopy's shape
/// (`canopy::CanopyKind`: spacing, radius, leaf layer lo, hi; a byte each).
fn lut_words(biomes: &[String]) -> Vec<u32> {
    let rgb = |c: [u8; 3]| u32::from(c[0]) | u32::from(c[1]) << 8 | u32::from(c[2]) << 16;
    let mut out = Vec::with_capacity(biomes.len().max(1) * LUT_WORDS);
    for biome in biomes {
        for h in [40.0, 60.0, 100.0, 200.0, 240.0] {
            let block = crate::far_ring::surface_block(biome, h);
            // Top byte: the surface kind the far ring textures it with.
            out.push(
                rgb(crate::colors::block_color(block, biome, 0))
                    | crate::far_ring_gpu::surface_kind(block) << 24,
            );
        }
        out.push(rgb(crate::colors::water_surface_color(biome, 0)));
        out.push(crate::far_ring::canopy_lut(biome));
        out.push(crate::canopy::canopy_for_biome(biome).map_or(0, |k| {
            let b = |v: i32| v.clamp(0, 255) as u32;
            b(k.spacing) | b(k.radius) << 8 | b(k.height.0) << 16 | b(k.height.1) << 24
        }));
    }
    out.resize(out.len().max(LUT_WORDS), 0);
    out
}

/// Where the surface rules (`SurfaceProgram::rules`) sit in the kernel's buffers: rule code and
/// noise roots after the program words in `Prog`; the block x biome colour table, the bands and
/// the biome temperatures after the biome table in `Lut` (`ds_far_gen.csh` `rules_*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RuleLayout {
    code: u32,
    roots: u32,
    prog_words: u32,
    table: u32,
    bands: u32,
    temps: u32,
    frost: u32,
    lut_words: u32,
}

fn rule_layout(p: &mod_api::SurfaceProgram) -> Option<RuleLayout> {
    let r = p.rules.as_ref()?;
    if r.code.is_empty() || r.blocks.is_empty() || r.bands.len() != 192 {
        return None;
    }
    let roots = p.words.len() as u32;
    let code = roots + r.noise_roots.len() as u32;
    let table = (p.biomes.len().max(1) * LUT_WORDS) as u32;
    let bands = table + (r.blocks.len() * p.biomes.len()) as u32;
    let temps = bands + 192;
    let frost = temps + 2 * p.biomes.len() as u32;
    Some(RuleLayout {
        code,
        roots,
        prog_words: code + r.code.len() as u32,
        table,
        bands,
        temps,
        frost,
        lut_words: frost + 2,
    })
}

/// `Prog` words: the program, then (with rules) the noise roots and the rule code.
fn prog_words(p: &mod_api::SurfaceProgram) -> Vec<u32> {
    let mut out = p.words.clone();
    if let (Some(r), Some(_)) = (p.rules.as_ref(), rule_layout(p)) {
        out.extend(&r.noise_roots);
        out.extend(&r.code);
    }
    out
}

/// `Lut` words: the biome table, then (with rules) the colour of every rule block in every biome
/// (rgb | surface kind << 24, `block * biomes + biome`), the bands and the temperatures.
fn all_lut_words(p: &mod_api::SurfaceProgram) -> Vec<u32> {
    let mut out = lut_words(&p.biomes);
    if let (Some(r), Some(_)) = (p.rules.as_ref(), rule_layout(p)) {
        let rgb = |c: [u8; 3]| u32::from(c[0]) | u32::from(c[1]) << 8 | u32::from(c[2]) << 16;
        for block in &r.blocks {
            let kind = crate::far_ring_gpu::surface_kind(block) << 24;
            for biome in &p.biomes {
                out.push(rgb(crate::colors::block_color(block, biome, 0)) | kind);
            }
        }
        out.extend(&r.bands);
        for biome in 0..p.biomes.len() {
            let t = r.temperatures.get(biome).copied().unwrap_or([0.8, 0.0]);
            out.extend([t[0].to_bits(), t[1].to_bits()]);
        }
        // `freeze_top_layer`'s snow and ice (the biome does not tint either).
        for block in ["minecraft:snow_block", "minecraft:ice"] {
            out.push(rgb(crate::colors::block_color(block, "minecraft:plains", 0)) | 1 << 24);
        }
    }
    out
}

/// Queues a vegetation survey ([`crate::vegetation::note`]) for each biome of `raw`.
fn note_biomes(raw: &RawTile, grid: &Grid) {
    let mut seen = vec![false; raw.palette.len()];
    for (idx, &b) in raw.biomes.iter().enumerate() {
        let b = usize::from(b);
        if b < seen.len() && !seen[b] {
            seen[b] = true;
            let (dx, dz) = ((idx % SUB_SIDE as usize) as i32, (idx / SUB_SIDE as usize) as i32);
            crate::vegetation::note(&raw.palette[b], grid.origin[0] + dx * grid.step, grid.origin[1] + dz * grid.step);
        }
    }
}

/// Newly measured canopies: rewrite the colour table, then (at most every 10 s, and once the
/// survey queue is quiet or 30 s passed) start the far rings over so they draw them.
fn refresh_vegetation(host: &dyn mod_api::ClientHost, gpu: &mut Gpu) {
    let version = crate::vegetation::version();
    if version == gpu.vegetation {
        return;
    }
    let since = gpu.restarted.map(|t| t.elapsed().as_secs());
    if since.is_some_and(|s| s < 10) || (crate::vegetation::busy() && since.is_some_and(|s| s < 30)) {
        return;
    }
    let words = all_lut_words(&gpu.program.program);
    if gpu.lut.write_range(host, 0, &words_bytes(&words)).is_err() {
        return;
    }
    gpu.vegetation = version;
    gpu.restarted = Some(std::time::Instant::now());
    if crate::far_ring::gpu_resident() {
        crate::far_ring::restart_levels();
    }
}

/// The raw tile from one tile's output words (height bits; biome entry, with the surface rules'
/// top block + 1 in the high half, per sub-sample).
pub fn raw_from_words(words: &[u32], p: &mod_api::SurfaceProgram) -> RawTile {
    let mut raw = RawTile::empty();
    let blocks = p.rules.as_ref().map_or(&[][..], |r| r.blocks.as_slice());
    for idx in 0..SAMPLES.min(words.len() / 2) {
        let h = f32::from_bits(words[idx * 2]);
        let word = words[idx * 2 + 1];
        let b = (word & 0xFFFF) as usize;
        // 0xFFFF and 0xFFFE: `freeze_top_layer`'s snow and ice (`ds_far_gen.csh`).
        let top = match word >> 16 {
            0xFFFF => "minecraft:snow_block",
            0xFFFE => "minecraft:ice",
            t => t
                .checked_sub(1)
                .and_then(|t| blocks.get(t as usize))
                .map_or("", String::as_str),
        };
        if h.is_finite()
            && let Some(name) = p.biomes.get(b)
        {
            raw.put_top(idx, h, name, top);
        }
    }
    raw
}

/// Frame pacing for the generation work: the render thread's frame time (between two calls of
/// [`setup`]) is compared with the quietest recent frame; the tile count per frame grows by one
/// while frames stay within 25% (+1 ms) of it and halves as soon as one does not, so the kernel
/// never stalls the frame loop for long (GPU time is not measurable from here).
struct Pace {
    last: Option<std::time::Instant>,
    recent: VecDeque<f32>,
    tiles: usize,
}

impl Pace {
    /// Tiles per frame the pacer never drops below. It was 8 while every near LOD level was a GPU
    /// tile (one a frame left the view empty for seconds after a /tp); now d0/d1 come from cached
    /// d2 tiles, and 8 kept frames at ~40 ms (GPU time the pacer cannot see) during any fill.
    const FLOOR: usize = 2;

    const fn new() -> Self {
        Self {
            last: None,
            recent: VecDeque::new(),
            tiles: Self::FLOOR,
        }
    }
    fn next(&mut self, queued: bool) -> usize {
        let now = std::time::Instant::now();
        let dt = self
            .last
            .replace(now)
            .map_or(0.0, |t| (now - t).as_secs_f32() * 1000.0);
        if dt > 0.0 && dt < 500.0 {
            self.recent.push_back(dt);
            if self.recent.len() > 240 {
                self.recent.pop_front();
            }
        }
        let quiet = low_percentile(&self.recent);
        if dt > 0.0 && queued {
            if dt > quiet * 1.25 + 1.0 {
                self.tiles = (self.tiles / 2).max(Self::FLOOR);
            } else {
                self.tiles = (self.tiles + 1).min(tiles_per_frame());
            }
        }
        self.tiles.min(tiles_per_frame())
    }
}

static PACE: Mutex<Pace> = Mutex::new(Pace::new());

/// Far-ring cells per frame paced by the frame's measured GPU time (`ClientFrameStats::
/// gpu_time_ns`, a few frames late), aiming it at the quietest recent reading x 1.25 + 2 ms (at
/// least 8 ms): each new reading scales the budget by the square root of (target - quiet) /
/// (reading - quiet), within 0.5-1.25. Grow-by-a-quarter, halve-on-overshoot saw-toothed between
/// 1k and 5k cells (GPU 5-12 ms), averaging half of what the target holds steadily.
struct GpuPace {
    cells: usize,
    recent: VecDeque<f32>,
    /// Recent frame times (ms), for what counts as a slow frame here.
    frames: VecDeque<f32>,
    last: Option<u64>,
}

impl GpuPace {
    const MIN: usize = 1024;
    const MAX: usize = 1 << 18;

    const fn new() -> Self {
        Self {
            // Low start: readings lag ~5 frames, so a high start piled up 25k-cell frames (60+ ms GPU).
            cells: 2 * 1024,
            recent: VecDeque::new(),
            frames: VecDeque::new(),
            last: None,
        }
    }

    /// The budget for this frame, `None` without GPU readings. Backs off on a slow frame as
    /// well: under a shader pack the GPU timer misses this work (it read 3.7 ms while 262k-cell
    /// frames took 300+ ms). A slow frame is one well over the typical (median) frame of the last
    /// few seconds, and never over three times the quickest, rather than over a fixed 20 ms:
    /// under a heavy shader pack every frame was over 20 ms, so the budget sat at its floor and
    /// the rings took a minute or more to fill.
    ///
    /// The reading's rise over the quiet floor is taken as the ring's cost only while the GPU is
    /// the bottleneck (the reading near the frame time): otherwise whatever else raised it (tree
    /// boxes, vanilla's chunks after a /tp) held the ring at its floor while frames had room.
    /// `fresh`: the windows jumped a few seconds ago and the view is mostly empty, so the ring
    /// may take frames up to about 60 fps instead of a quarter over the quiet frame.
    fn next(
        &mut self,
        gpu_ns: Option<u64>,
        frame_ns: Option<u64>,
        pending: bool,
        fresh: bool,
    ) -> Option<usize> {
        let ns = gpu_ns?;
        if self.last != Some(ns) {
            self.last = Some(ns);
            let ms = ns as f32 / 1e6;
            self.recent.push_back(ms);
            if self.recent.len() > 240 {
                self.recent.pop_front();
            }
            // A low percentile, not the minimum: one quick frame (a menu, a loading screen)
            // made every later one look slow for seconds.
            let quiet = low_percentile(&self.recent);
            if pending {
                let f = frame_ns.map(|f| f as f32 / 1e6);
                let slow_frame = f.is_some_and(|f| {
                    self.frames.push_back(f);
                    if self.frames.len() > 240 {
                        self.frames.pop_front();
                    }
                    let mut sorted: Vec<f32> = self.frames.iter().copied().collect();
                    sorted.sort_by(f32::total_cmp);
                    let (quick, typical) = (sorted[sorted.len() / 10], sorted[sorted.len() / 2]);
                    f > (typical + (typical * 0.35).max(6.0))
                        .min(quick * 3.0)
                        .max(if fresh { 20.0f32 } else { 16.0 }.max(quick * 1.2))
                });
                let gpu_bound = f.is_none_or(|f| ms > 0.8 * f);
                let target = if fresh { (16.0 - quiet).max(4.0) } else { (quiet * 1.25 + 2.0).max(8.0) - quiet };
                // The ring's share of the reading; a reading at the quiet floor grows fully.
                let share = (ms - quiet).max(0.1);
                let scale = if slow_frame {
                    0.5
                } else if gpu_bound {
                    (target / share).sqrt().clamp(0.5, 1.25)
                } else {
                    1.25
                };
                self.cells = ((self.cells as f32 * scale) as usize).clamp(Self::MIN, Self::MAX);
            }
        }
        Some(self.cells)
    }
}

/// The 2nd percentile of `v` (0 when empty): past a stray quick frame, but still below a
/// sustained cost of the ring's own (a median would take that for the floor and run away).
fn low_percentile(v: &VecDeque<f32>) -> f32 {
    let mut sorted: Vec<f32> = v.iter().copied().collect();
    sorted.sort_by(f32::total_cmp);
    sorted.get(sorted.len() / 50).copied().unwrap_or(0.0)
}

static GPU_PACE: Mutex<GpuPace> = Mutex::new(GpuPace::new());

struct Gpu {
    program_id: u64,
    prog: mod_api::StorageBufferRef,
    entries: mod_api::StorageBufferRef,
    out: mod_api::StorageBufferRef,
    /// Per biome of the program: [`lut_words`].
    lut: mod_api::StorageBufferRef,
    /// Corner heights of this frame's coarse ring jobs ([`CORNER_FLOATS`]).
    corners: mod_api::StorageBufferRef,
    /// `entries`' length: the entries then their [`climate_tree`] (built once, not per frame).
    entries_bytes: u64,
    /// Readbacks in flight, oldest first: one per frame's batch of tiles, in the contiguous
    /// slots `first..first + requests.len()` of `out` (one staging buffer a frame, not one a tile).
    in_flight: VecDeque<(mod_api::ReadbackTicket, usize, Vec<Request>)>,
    /// Readbacks lost in a row (the frame graph skipped the pass): the GPU path gives up only
    /// after [`LOST_LIMIT`] of them, not on one bad frame.
    lost: u32,
    program: Arc<Program>,
    /// The [`crate::vegetation::version`] `lut` holds the canopy of, and when the rings last
    /// restarted for a newer one.
    vegetation: u64,
    restarted: Option<std::time::Instant>,
}

static GPU: Mutex<Option<Gpu>> = Mutex::new(None);

fn id(text: &str) -> mod_api::Identifier {
    mod_api::Identifier::parse(text).expect("static identifier")
}

pub fn pipelines() -> Vec<mod_api::ComputePipeline> {
    use mod_api::{BindEntry, BindGroupLayout, BindingKind, ComputePipeline};
    let storage = |name: &str, read_only: bool| {
        BindEntry::new(
            name,
            BindingKind::StorageBuffer {
                read_only,
                min_size: 4,
            },
        )
    };
    vec![
        ComputePipeline::builder(id(SHADER), id(SHADER))
            .bind_group_layout(
                BindGroupLayout::builder()
                    .uniform_buffer("GenParams", GEN_PARAMS_BYTES)
                    .entry(storage("Prog", true))
                    .entry(storage("Entries", true))
                    .entry(storage("Out", false))
                    .entry(storage("Lut", true))
                    .entry(storage("Corners", true))
                    .build()
                    .expect("static far gen layout"),
            )
            .build(),
    ]
}

fn words_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The surface nodes a request needs: with every sample on the interpolation lattice (the far
/// ring's always are) the surface root is an `INTERP` whose lattice corner 0 alone counts, so
/// only that corner's nodes (a prefix of the set) run: a quarter of the work.
fn surface_range(r: &Grid, p: &mod_api::SurfaceProgram) -> ([u32; 2], u32) {
    let at = p.words.first().map_or(usize::MAX / 2, |&n| n as usize) + p.surface_root as usize * 8;
    let interp = at + 7 < p.words.len() && p.words[at] & 255 == 12;
    if interp {
        let (cx, cz) = (p.words[at + 5] as i32, p.words[at + 6] as i32);
        let aligned = cx > 0
            && cz > 0
            && r.origin[0].rem_euclid(cx) == 0
            && r.origin[1].rem_euclid(cz) == 0
            && r.step.rem_euclid(cx) == 0
            && r.step.rem_euclid(cz) == 0;
        let corner = p.words[at + 1];
        if aligned && p.surface_set[0] == 0 && corner < p.surface_set[1] {
            return ([0, corner + 1], corner);
        }
    }
    (p.surface_set, p.surface_root)
}

/// `ring`: `[1, i0, j0, 0]` writes far-ring samples straight into a level ring (`ring_job`),
/// `[0; 4]` writes raw height and biome words for a readback.
fn gen_params(r: &Grid, p: &mod_api::SurfaceProgram, count: u32, ring: [i32; 4]) -> Vec<u8> {
    let (set, root) = surface_range(r, p);
    let limit = if r.band { 0.5 / r.step as f32 } else { 0.0 };
    let mut out = Vec::with_capacity(GEN_PARAMS_BYTES as usize);
    let mut i = |v: &[i32]| {
        v.iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes()))
    };
    i(&[r.origin[0], r.origin[1], r.step, r.side]);
    out.extend_from_slice(&limit.to_le_bytes());
    out.extend_from_slice(&[0u8; 12]);
    let u = |out: &mut Vec<u8>, v: &[u32]| {
        v.iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes()))
    };
    u(&mut out, &[set[0], set[1], root, 0]);
    u(
        &mut out,
        &[
            p.climate_set[0],
            p.climate_set[1],
            p.entries.len() as u32,
            // The climate tree's root (`climate_tree`), right after the entries.
            (p.entries.len() * 14) as u32,
        ],
    );
    u(&mut out, &p.climate_roots[..4]);
    u(
        &mut out,
        &[
            p.climate_roots[4],
            p.climate_roots[5],
            p.clamp_y[0] as u32,
            p.clamp_y[1] as u32,
        ],
    );
    let seed = p.zoom_seed as u64;
    u(&mut out, &[(seed >> 32) as u32, seed as u32, 0, count]);
    u(&mut out, &ring.map(|v| v as u32));
    match (p.rules.as_ref(), rule_layout(p)) {
        (Some(r), Some(l)) => {
            let at = p.words.first().map_or(usize::MAX / 2, |&n| n as usize)
                + p.surface_root as usize * 8;
            let cell = |k: usize| {
                if at + 7 < p.words.len() && p.words[at] & 255 == 12 {
                    p.words[at + k]
                } else {
                    4
                }
            };
            u(
                &mut out,
                &[
                    l.code,
                    r.noise_set[0],
                    r.noise_set[1],
                    r.noise_roots.len() as u32,
                ],
            );
            u(
                &mut out,
                &[
                    r.preliminary_root,
                    r.preliminary_offset.to_bits(),
                    l.table,
                    l.bands,
                ],
            );
            u(
                &mut out,
                &[
                    l.temps,
                    p.biomes.len() as u32,
                    r.default_block,
                    r.sea_level as u32,
                ],
            );
            u(&mut out, &[l.roots, cell(5), cell(6), l.frost]);
        }
        _ => out.extend_from_slice(&[0u8; 64]),
    }
    match exact_for(r, p) {
        Some(e) => {
            let [cx, cy, cz] = e.cell.map(|c| c as u32);
            let mut roots = [0u32; 8];
            roots[..e.roots.len()].copy_from_slice(&e.roots);
            u(&mut out, &[e.lattice[0], e.lattice[1], e.block[0], e.block[1]]);
            let mode = if exact_eps_enabled() { 2 } else { 1 };
            u(&mut out, &[e.root, e.roots.len() as u32, cx | cy << 8 | cz << 16, mode]);
            u(&mut out, &roots);
        }
        None => out.extend_from_slice(&[0u8; 64]),
    }
    out
}

/// `DS_EXACT_TOPS=1`: point samples (steps of 8 blocks or less) take exact column tops,
/// `final_density`'s as the chunk's noise fill finds them (PLAN-exact-near-lod.md step 2).
pub fn exact_tops_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_EXACT_TOPS").is_ok_and(|v| v == "1" || v == "2"))
}

/// `DS_EXACT_TOPS=2` (debug, terrain draws wrong): exact-top tiles carry the main body's
/// lattice value at the corner under each top instead, which verify mode measures against
/// the CPU ([`verify_eps`]): the GPU's `final_density` error at lattice corners.
fn exact_eps_enabled() -> bool {
    exact_tops_enabled() && std::env::var("DS_EXACT_TOPS").is_ok_and(|v| v == "2")
}

/// [`verify_eps`]'s totals: corners, max |diff|, sum |diff|, corners over 1e-5, max |value|.
static EPS: std::sync::Mutex<(u64, f64, f64, u64, f64)> = std::sync::Mutex::new((0, 0.0, 0.0, 0, 0.0));

/// `DS_EXACT_TOPS=2`: each word pair of `words` (value bits, corner Y) against the CPU's lattice
/// set at the same corner.
fn verify_eps(words: &[u32], program: &mod_api::SurfaceProgram, exact: &mod_api::ExactSets, grid: &Grid) {
    let tables = mod_api::SurfaceTables { words: &program.words };
    let side = grid.side as usize;
    let [cx, _, cz] = exact.cell;
    let mut lv = vec![0.0f32; (exact.lattice[1] - exact.lattice[0]) as usize];
    let mut eps = EPS.lock().unwrap();
    for idx in 0..side * side {
        let x = grid.origin[0] + (idx % side) as i32 * grid.step;
        let z = grid.origin[1] + (idx / side) as i32 * grid.step;
        let at = [x.div_euclid(cx) * cx, words[idx * 2 + 1] as i32, z.div_euclid(cz) * cz];
        tables.run(exact.lattice, at, 0.0, &mut lv, None);
        let cpu = lv[(exact.roots[0] - exact.lattice[0]) as usize];
        let gpu = f32::from_bits(words[idx * 2]);
        let d = f64::from((gpu - cpu).abs());
        eps.0 += 1;
        eps.1 = eps.1.max(d);
        eps.2 += d;
        eps.3 += u64::from(d > 1e-5);
        eps.4 = eps.4.max(f64::from(cpu.abs()));
    }
}

/// The exact sets grid `r` uses, when exact tops are on for it and fit the kernel.
fn exact_for<'a>(r: &Grid, p: &'a mod_api::SurfaceProgram) -> Option<&'a mod_api::ExactSets> {
    let e = p.exact.as_ref().filter(|_| exact_tops_enabled() && r.step <= 8)?;
    let fits = e.roots.len() <= 8 && e.cell.iter().all(|&c| (1..256).contains(&c)) && e.cell[1] <= 8;
    fits.then_some(e)
}

/// The frame's GPU work: poll finished tiles, then dispatch queued ones. Call from the render
/// thread before anything that may return early; `graph` takes the compute pass.
pub fn setup(
    host: &dyn mod_api::ClientHost,
    graph: &mut dyn mod_api::FrameGraphContext,
    stage: mod_api::RenderLevelStage,
) {
    if mode() == Mode::Cpu || FAILED.load(Ordering::Relaxed) {
        return;
    }
    let mut guard = GPU.lock().unwrap();
    // Answer finished tiles, oldest batch first (their slots free in order).
    if let Some(gpu) = guard.as_mut() {
        while let Some((ticket, _, _)) = gpu.in_flight.front() {
            match ticket.poll_readback(host) {
                Ok(None) => break,
                Ok(Some(bytes)) => {
                    let (_, _, reqs) = gpu.in_flight.pop_front().unwrap();
                    gpu.lost = 0;
                    for (req, tile) in reqs.into_iter().zip(bytes.chunks(TILE_BYTES as usize)) {
                        ANSWERED.fetch_add(1, Ordering::Relaxed);
                        let _ = req.reply.send(Some(tile.to_vec()));
                    }
                }
                Err(_) => {
                    // Lost (the pass did not run this frame): those tiles go back to the CPU.
                    let (_, _, reqs) = gpu.in_flight.pop_front().unwrap();
                    for req in reqs {
                        let _ = req.reply.send(None);
                    }
                    gpu.lost += 1;
                    if gpu.lost >= LOST_LIMIT {
                        fail_all(host, gpu);
                        return;
                    }
                }
            }
        }
    }
    let program = SHARED.lock().unwrap().program.clone();
    let Some(program) = program else { return };
    // (Re)build the buffers for a new program.
    if guard.as_ref().is_none_or(|g| g.program_id != program.id) {
        if let Some(mut old) = guard.take() {
            for (ticket, _, reqs) in old.in_flight.drain(..) {
                let _ = ticket.release(host);
                for req in reqs {
                    let _ = req.reply.send(None);
                }
            }
            for b in [old.prog, old.entries, old.out, old.lut, old.corners] {
                let _ = b.release(host);
            }
        }
        let p = &program.program;
        let mut entries: Vec<u32> = p.entries.iter().flatten().map(|&v| v as u32).collect();
        entries.extend(climate_tree(&p.entries).iter().map(|&v| v as u32));
        let make = |bytes: &[u8], copy: bool| {
            let mut d = mod_api::StorageBufferDescriptor::new(
                (bytes.len() as u64).max(4).next_multiple_of(4),
            );
            if copy {
                d = d.copy_src();
            }
            let b = host.create_storage_buffer(&d).ok()?;
            if !bytes.is_empty() {
                b.write_range(host, 0, bytes).ok()?;
            }
            Some(b)
        };
        let built = (|| {
            let prog = make(&words_bytes(&prog_words(p)), false)?;
            let ent = make(&words_bytes(&entries), false)?;
            let out = make(&vec![0u8; (TILE_BYTES as usize) * SLOTS], true)?;
            let lut = make(&words_bytes(&all_lut_words(p)), false)?;
            let corners = make(&vec![0u8; CORNER_FLOATS * 4], false)?;
            Some((prog, ent, out, lut, corners))
        })();
        let Some((prog, ent, out, lut, corners)) = built else {
            FAILED.store(true, Ordering::Relaxed);
            drain_queue();
            return;
        };
        let entries_bytes = entries.len() as u64 * 4;
        *guard = Some(Gpu {
            entries_bytes,
            program_id: program.id,
            prog,
            entries: ent,
            out,
            lut,
            corners,
            in_flight: VecDeque::new(),
            lost: 0,
            program: Arc::clone(&program),
            vegetation: crate::vegetation::version(),
            restarted: None,
        });
        READY.store(true, Ordering::Relaxed);
        return;
    }
    let Some(gpu) = guard.as_mut() else { return };
    refresh_vegetation(host, gpu);
    // Take this frame's tiles, then far-ring jobs with what the pace leaves.
    let mut batch: Vec<Request> = Vec::new();
    let resident = crate::far_ring::gpu_resident();
    // Before SHARED: never hold it while taking far_ring's lock. Last frame's answer (the
    // missing tiles are only listed once a frame, by `take_gpu_jobs`).
    let ring_pending = resident && crate::far_ring::ring_pending();
    let fresh = resident && crate::far_ring::since_jump() < 10.0;
    let stats = if resident {
        host.client_session().client_frame_stats()
    } else {
        None
    };
    let gpu_ns = stats.as_ref().and_then(|f| f.gpu_time_ns);
    let frame_ns = stats.as_ref().and_then(|f| f.frame_time_ns);
    let (first, room) = contiguous_free(&gpu.in_flight);
    let paced;
    let mut budget = 0;
    {
        let mut sh = SHARED.lock().unwrap();
        let pending = !sh.queue.is_empty() || ring_pending;
        paced = PACE.lock().unwrap().next(pending);
        // GPU-resident, a tile's cells come out of the ring's GPU-timed budget, so near
        // (urgent) tiles, the trees' ground, need not wait on the frame-time pacer as well; and
        // while the ring has tiles to write, only a couple go ahead of it.
        let allowed = if resident {
            budget = GPU_PACE
                .lock()
                .unwrap()
                .next(gpu_ns, frame_ns, ring_pending, fresh)
                .unwrap_or(paced * RING_UNIT_CELLS);
            let urgent = sh.queue.iter().take_while(|r| r.urgent).count();
            let urgent = urgent.min(urgent_tiles(budget, ring_pending));
            if ring_pending { urgent } else { (budget / (4 * SAMPLES)).max(urgent) }
        } else {
            paced
        };
        while batch.len() < allowed.min(room) {
            let Some(req) = sh.queue.pop_front() else {
                break;
            };
            if req.program != gpu.program_id || stale(&req) {
                if stale(&req) {
                    STALE.fetch_add(1, Ordering::Relaxed);
                }
                let _ = req.reply.send(None);
                continue;
            }
            batch.push(req);
        }
    }
    let jobs = if resident {
        // The tiles' cells are the ring's while it pends only past the trees' two.
        let taken = if ring_pending { 0 } else { batch.len() * 4 * SAMPLES };
        let budget = budget.saturating_sub(taken);
        crate::frame_log::gauge(crate::frame_log::Gauge::RingBudget, budget as u64);
        crate::frame_log::gauge(crate::frame_log::Gauge::GpuUs, gpu_ns.unwrap_or(0) / 1000);
        crate::far_ring::take_gpu_jobs(budget)
    } else {
        Vec::new()
    };
    if batch.is_empty() && jobs.is_empty() {
        return;
    }
    let rings: Vec<Option<mod_api::StorageBufferRef>> = jobs
        .iter()
        .map(|j| crate::far_ring_gpu::ring_buffer(host, j.level))
        .collect();
    // No ring buffer: those jobs are skipped below, so their tiles must not count as written.
    let unbuffered: Vec<_> = jobs
        .iter()
        .zip(&rings)
        .filter(|(_, r)| r.is_none())
        .map(|(j, _)| *j)
        .collect();
    if !unbuffered.is_empty() {
        crate::far_ring::forget_gpu_jobs(&unbuffered);
    }
    let assets = host.render_assets();
    let Ok(pipeline) = assets.compute_pipeline(&id(SHADER)) else {
        for req in batch {
            let _ = req.reply.send(None);
        }
        crate::far_ring::forget_gpu_jobs(&jobs);
        fail_all(host, gpu);
        return;
    };
    let desc = mod_api::ComputePassDescriptor::new("distantsunrises:far_gen").before_stage(stage);
    let (prog, entries, out, lut, corner_buf) = (gpu.prog, gpu.entries, gpu.out, gpu.lut, gpu.corners);
    let mut corner_at = 0usize;
    let mut no_room: Vec<crate::far_ring::GpuJob> = Vec::new();
    let p = Arc::clone(&gpu.program.program);
    let layout = rule_layout(&p);
    let lut_len = layout.map_or((p.biomes.len().max(1) * LUT_WORDS) as u64, |l| {
        u64::from(l.lut_words)
    }) * 4;
    let prog_len = layout.map_or(p.words.len() as u64, |l| u64::from(l.prog_words)) * 4;
    let entries_bytes = gpu.entries_bytes;
    let mut ticket: Option<mod_api::ReadbackTicket> = None;
    let added = graph.add_compute_pass(desc, &mut |ctx| {
        let mut run = 0;
        for (n, req) in batch.iter().enumerate() {
            let offset = (first + n) as u64 * TILE_BYTES;
            let params = gen_params(&req.grid, &p, SAMPLES as u32, [0; 4]);
            let bindings = mod_api::DrawBindings::new()
                .inline_uniform("GenParams", &params)
                .storage_buffer("Prog", prog.slice(0, prog_len))
                .storage_buffer("Entries", entries.slice(0, entries_bytes))
                .storage_buffer("Out", out.slice(offset, TILE_BYTES))
                .storage_buffer("Lut", lut.slice(0, lut_len))
                .storage_buffer("Corners", corner_buf.slice(0, 4));
            if ctx
                .dispatch(
                    pipeline,
                    &bindings,
                    [(SAMPLES as u32).div_ceil(GROUP), 1, 1],
                )
                .is_err()
            {
                break;
            }
            run = n + 1;
        }
        // One readback for the frame's tiles (a staging buffer each cost the render thread
        // two blocking error-scope pops and driver allocations).
        if run > 0 {
            ticket = out
                .request_readback(host, first as u64 * TILE_BYTES, run as u64 * TILE_BYTES)
                .ok();
        }
        for (job, ring) in jobs.iter().zip(&rings) {
            let Some(ring) = ring else { continue };
            let s = crate::far_ring::spacing(job.level);
            let grid = Grid {
                origin: [(job.i0 * s) as i32, (job.j0 * s) as i32],
                step: s as i32,
                side: job.w as i32,
                band: crate::far_ring::band_limited(job.level),
            };
            let cells = job.w * job.h;
            // shortcut: DS_RING_NO_BIOME=1 skips the biome, =2 runs its noises but not the search (cost measurement only), =3 tints surface-rule cells magenta (debug).
            static NO_BIOME: std::sync::LazyLock<i32> = std::sync::LazyLock::new(|| {
                std::env::var("DS_RING_NO_BIOME")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0)
            });
            let mut params = gen_params(
                &grid,
                &p,
                cells,
                [1, job.i0 as i32, job.j0 as i32, *NO_BIOME],
            );
            // Cells of 16 blocks or more: their corners first, each evaluated once.
            if s >= 16 {
                let n = ((job.w + 1) * (job.h + 1)) as usize;
                if corner_at + n > CORNER_FLOATS {
                    no_room.push(*job);
                    continue;
                }
                let corner_grid = Grid {
                    origin: [grid.origin[0] - (s / 2) as i32, grid.origin[1] - (s / 2) as i32],
                    step: grid.step,
                    side: job.w as i32 + 1,
                    band: grid.band,
                };
                let cparams = gen_params(&corner_grid, &p, n as u32, [2, 0, 0, 0]);
                let cbind = mod_api::DrawBindings::new()
                    .inline_uniform("GenParams", &cparams)
                    .storage_buffer("Prog", prog.slice(0, prog_len))
                    .storage_buffer("Entries", entries.slice(0, entries_bytes))
                    .storage_buffer("Out", corner_buf.slice(corner_at as u64 * 4, n as u64 * 4))
                    .storage_buffer("Lut", lut.slice(0, lut_len))
                    // Read-only alongside the written range: any other buffer will do.
                    .storage_buffer("Corners", lut.slice(0, 4));
                if ctx.dispatch(pipeline, &cbind, [(n as u32).div_ceil(GROUP), 1, 1]).is_err() {
                    no_room.push(*job);
                    continue;
                }
                // GenParams' `surface.w` (bytes 44..48): where this job's corners start.
                params[44..48].copy_from_slice(&(corner_at as u32).to_le_bytes());
                // Binding offsets must be 256-byte aligned (64 floats).
                corner_at += n.next_multiple_of(64);
            }
            let bindings = mod_api::DrawBindings::new()
                .inline_uniform("GenParams", &params)
                .storage_buffer("Prog", prog.slice(0, prog_len))
                .storage_buffer("Entries", entries.slice(0, entries_bytes))
                .storage_buffer("Out", ring.slice(0, crate::far_ring::LEVEL_BYTES))
                .storage_buffer("Lut", lut.slice(0, lut_len))
                .storage_buffer("Corners", corner_buf.slice(0, CORNER_FLOATS as u64 * 4));
            if ctx
                .dispatch(pipeline, &bindings, [cells.div_ceil(GROUP), 1, 1])
                .is_ok()
            {
                crate::frame_log::count(crate::frame_log::Ctr::RingJobs, 1);
                crate::frame_log::count(crate::frame_log::Ctr::RingCells, u64::from(cells));
            }
        }
    });
    if added.is_err() {
        crate::far_ring::forget_gpu_jobs(&jobs);
    } else if !no_room.is_empty() {
        crate::far_ring::forget_gpu_jobs(&no_room);
    }
    match (added.is_ok(), ticket) {
        (true, Some(t)) => {
            DISPATCHED.fetch_add(batch.len() as u64, Ordering::Relaxed);
            gpu.in_flight.push_back((t, first, batch));
        }
        (ok, t) => {
            if let Some(t) = t {
                let _ = t.release(host);
            }
            for req in batch {
                let _ = req.reply.send(None);
            }
            if !ok {
                gpu.lost += 1;
                if gpu.lost >= LOST_LIMIT {
                    fail_all(host, gpu);
                }
            }
        }
    }
}

/// Corner heights one frame's coarse ring jobs may take (8 MiB): more than the largest budget's
/// cells; a job past it waits for the next frame.
const CORNER_FLOATS: usize = 1 << 21;

/// Readbacks lost (or passes refused) in a row before the GPU path gives up for this run.
const LOST_LIMIT: u32 = 30;
/// Queued requests dropped unrun as [`stale`].
static STALE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The first free slot of `out` and how many follow it free (slots are taken and freed in
/// order, one batch a frame).
fn contiguous_free(in_flight: &VecDeque<(mod_api::ReadbackTicket, usize, Vec<Request>)>) -> (usize, usize) {
    let (Some(front), Some(back)) = (in_flight.front(), in_flight.back()) else {
        return (0, SLOTS);
    };
    ring_room(front.1, back.1 + back.2.len())
}

/// [`contiguous_free`] for the oldest batch starting at `tail` and the newest ending at `head`.
fn ring_room(tail: usize, head: usize) -> (usize, usize) {
    if head > tail {
        if head < SLOTS { (head, SLOTS - head) } else { (0, tail) }
    } else {
        (head, tail - head)
    }
}

/// The GPU path is off for this run: answer everything waiting (the waiters sample on the CPU
/// at once instead of after [`ANSWER_TIMEOUT`]) and free the readbacks.
fn fail_all(host: &dyn mod_api::ClientHost, gpu: &mut Gpu) {
    FAILED.store(true, Ordering::Relaxed);
    for (ticket, _, reqs) in gpu.in_flight.drain(..) {
        let _ = ticket.release(host);
        for req in reqs {
            let _ = req.reply.send(None);
        }
    }
    drain_queue();
}

fn drain_queue() {
    for req in SHARED.lock().unwrap().queue.drain(..) {
        let _ = req.reply.send(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urgent_tiles_never_grow_with_frame_time() {
        assert_eq!(urgent_tiles(0, false), 1, "at least one");
        assert_eq!(urgent_tiles(8 * 4 * SAMPLES, false), 8, "what the budget buys");
        assert_eq!(urgent_tiles(usize::MAX / 2, false), URGENT_TILES_MAX);
        assert_eq!(urgent_tiles(usize::MAX / 2, true), 2, "a share beside the terrain");
    }

    #[test]
    fn readback_slots_are_taken_in_order_and_wrap() {
        assert_eq!(ring_room(0, 10), (10, SLOTS - 10));
        assert_eq!(ring_room(5, SLOTS), (0, 5), "wraps once the end is used");
        assert_eq!(ring_room(20, 7), (7, 13), "wrapped: up to the oldest");
        assert_eq!(ring_room(0, SLOTS), (0, 0), "full");
    }

    /// `ds_far_gen.csh` `biome_search` over `climate_tree`, line for line.
    fn tree_search(tree: &[i32], t: [i32; 6]) -> i32 {
        let fit = |at: usize| {
            (0..7).fold(0u32, |fit, i| {
                let ti = if i < 6 { t[i] } else { 0 };
                let (lo, hi) = (tree[at + 2 * i], tree[at + 2 * i + 1]);
                let d = (ti - hi).max(lo - ti).max(0).min(65535) as u32;
                fit.saturating_add(d * d)
            })
        };
        let (mut best, mut best_e) = (u32::MAX, 0);
        let mut stack = vec![(0usize, 0u32)];
        while let Some((a, f)) = stack.pop() {
            if f > best {
                continue;
            }
            if tree[a + 15] == 0 {
                let e = tree[a + 14];
                if f < best || e < best_e {
                    (best, best_e) = (f, e);
                }
                continue;
            }
            let first = tree[a + 14] as usize * 16;
            let mut kids: Vec<(usize, u32)> = (0..tree[a + 15] as usize)
                .map(|c| (first + c * 16, fit(first + c * 16)))
                .filter(|&(_, fc)| fc <= best)
                .collect();
            kids.sort_by(|x, y| y.1.cmp(&x.1));
            assert!(stack.len() + kids.len() <= 40, "GPU stack too small");
            stack.extend(kids);
        }
        best_e
    }

    #[test]
    fn ring_pace_backs_off_on_slow_frames_the_gpu_timer_misses() {
        let mut pace = GpuPace::new();
        let mut cells = 0;
        for i in 0..40u64 {
            // A steady GPU reading, as under a shader pack, while frames stretch with the budget.
            let frame = 7_000_000 + pace.cells as u64 * 1_000;
            cells = pace.next(Some(3_700_000 + i), Some(frame), true, false).unwrap();
        }
        assert!(cells < 20_000, "{cells}");
    }

    #[test]
    fn ring_pace_grows_when_every_frame_is_slow_anyway() {
        // A heavy shader pack or a frame cap: 33 ms frames whatever the ring does, the GPU
        // reading quiet. The budget must grow, not sit at its floor.
        let mut pace = GpuPace::new();
        let mut cells = 0;
        for i in 0..40u64 {
            // Swinging 19-42 ms, as measured under a shader pack in an unfocused window.
            let frame = [19_000_000, 33_000_000, 42_000_000, 30_000_000][i as usize % 4];
            cells = pace.next(Some(4_000_000 + i), Some(frame), true, false).unwrap();
        }
        assert!(cells > 100_000, "{cells}");
    }

    #[test]
    fn ring_pace_does_not_shrink_for_gpu_time_that_has_room() {
        // Tree boxes raise the reading from 4 to 9 ms while frames stay at 16 ms (a 60 fps cap):
        // not the ring's cost, the GPU has room.
        let mut pace = GpuPace::new();
        let mut cells = 0;
        for i in 0..60u64 {
            let gpu = if i < 20 { 4_000_000 } else { 9_000_000 } + i;
            cells = pace.next(Some(gpu), Some(16_000_000), true, false).unwrap();
        }
        assert!(cells > 100_000, "{cells}");
        // GPU-bound (the reading is the frame): the share above the floor decides.
        let mut pace = GpuPace::new();
        for i in 0..60u64 {
            let gpu = if i < 20 { 4_000_000 } else { 30_000_000 } + i;
            cells = pace.next(Some(gpu), Some(31_000_000), true, false).unwrap();
        }
        assert!(cells < 4_000, "{cells}");
    }

    #[test]
    fn climate_tree_search_matches_the_linear_scan() {
        let mut seed = 0x1234_5678u32;
        let mut rnd = |m: i32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % (2 * m as u32 + 1)) as i32 - m
        };
        let entries: Vec<[i32; 14]> = (0..700)
            .map(|_| {
                let mut e = [0i32; 14];
                for d in 0..6 {
                    let (a, b) = (rnd(12000), rnd(12000));
                    // Some points share a box, so ties happen.
                    let (a, b) = (a / 4000 * 4000, b / 4000 * 4000);
                    (e[2 * d], e[2 * d + 1]) = (a.min(b), a.max(b));
                }
                e[12] = if rnd(3) > 1 { 3750 } else { 0 };
                e
            })
            .collect();
        let tree = climate_tree(&entries);
        // 700 points: 6 x 117, 6 x 20, 5 x 4, 4 leaves: 5 + 5 + 4 + 3 + 1 stack entries.
        assert_eq!(climate_tree_needs(&tree), (6, 18));
        for _ in 0..3000 {
            let t: [i32; 6] = std::array::from_fn(|_| rnd(15000));
            let linear = (0..entries.len())
                .min_by_key(|&i| {
                    let e = &entries[i];
                    let fit = (0..6).fold((e[12] * e[12]) as u32, |f, d| {
                        let dd =
                            (t[d] - e[2 * d + 1]).max(e[2 * d] - t[d]).max(0).min(65535) as u32;
                        f.saturating_add(dd * dd)
                    });
                    (fit, i)
                })
                .unwrap();
            assert_eq!(tree_search(&tree, t) as usize, linear, "{t:?}");
        }
    }

    #[test]
    fn gpu_pace_backs_off_on_slow_gpu_frames_only() {
        let mut p = GpuPace::new();
        assert_eq!(p.next(None, None, true, false), None);
        let start = p.next(Some(5_000_000), None, true, false).unwrap();
        // The same reading again changes nothing; a quiet new one grows the budget.
        assert_eq!(p.next(Some(5_000_000), None, true, false), Some(start));
        let grown = p.next(Some(5_100_000), None, true, false).unwrap();
        assert!(grown > start);
        // 12 ms against a 5 ms quiet frame, target 8.25: share 7 ms of 3.25, scale ~0.68.
        let cut = p.next(Some(12_000_000), None, true, false).unwrap();
        assert!(cut < grown * 3 / 4 && cut > grown / 2, "{grown} -> {cut}");
        // On target (quiet 5 ms -> 8.25 ms) the budget holds.
        let held = p.next(Some(8_250_000), None, true, false).unwrap();
        assert!(held.abs_diff(cut) <= cut / 50, "{cut} -> {held}");
        for n in 0..100 {
            p.next(Some(40_000_000 + n), None, true, false);
        }
        assert_eq!(p.next(Some(41_000_000), None, true, false), Some(GpuPace::MIN));
    }

    #[test]
    fn output_words_become_a_raw_tile() {
        let biomes = vec!["minecraft:plains".to_owned(), "minecraft:desert".to_owned()];
        let mut words = vec![0u32; SAMPLES * 2];
        for i in 0..SAMPLES {
            words[i * 2] = f32::NAN.to_bits();
            words[i * 2 + 1] = 0xFFFF;
        }
        words[0] = 70.5f32.to_bits();
        words[1] = 1 | 1 << 16;
        words[2] = 64.0f32.to_bits();
        words[3] = 0;
        let program = mod_api::SurfaceProgram {
            words: vec![],
            surface_set: [0, 1],
            surface_root: 0,
            climate_set: [1, 2],
            climate_roots: [1; 6],
            clamp_y: [-64, 319],
            zoom_seed: 0,
            entries: vec![],
            biomes,
            exact: None,
            rules: Some(mod_api::SurfaceRules {
                blocks: vec!["minecraft:sand".into()],
                ..Default::default()
            }),
        };
        let raw = raw_from_words(&words, &program);
        assert_eq!(raw.heights[0], 70.5);
        assert_eq!(raw.palette[raw.biomes[0] as usize], "minecraft:desert");
        assert_eq!(raw.top(raw.biomes[0] as usize), "minecraft:sand");
        assert_eq!(raw.palette[raw.biomes[1] as usize], "minecraft:plains");
        assert_eq!(raw.top(raw.biomes[1] as usize), "");
        assert!(raw.heights[2].is_nan() && raw.biomes[2] == u8::MAX);
    }

    #[test]
    fn params_are_the_declared_size() {
        let program = mod_api::SurfaceProgram {
            words: vec![],
            surface_set: [0, 1],
            surface_root: 0,
            climate_set: [1, 2],
            climate_roots: [1; 6],
            clamp_y: [-64, 319],
            zoom_seed: -5,
            entries: vec![],
            biomes: vec![],
            exact: None,
            rules: None,
        };
        let req = Grid {
            origin: [-8, 8],
            step: 16,
            side: SUB_SIDE,
            band: true,
        };
        assert_eq!(
            gen_params(&req, &program, 4096, [0; 4]).len(),
            GEN_PARAMS_BYTES as usize
        );
    }

    #[test]
    fn aligned_requests_run_only_the_first_lattice_corner() {
        // Header (nodes at word 8), three nodes, then the INTERP root (node 3).
        let mut words = vec![8u32, 0, 0, 0, 0, 0, 0, 0];
        for _ in 0..3 {
            words.extend([0u32; 8]);
        }
        words.extend([12, 1, 2, 3, 4, 16, 16, 0]);
        words[0] = 8;
        let program = mod_api::SurfaceProgram {
            words,
            surface_set: [0, 4],
            surface_root: 3,
            climate_set: [4, 5],
            climate_roots: [4; 6],
            clamp_y: [-64, 319],
            zoom_seed: 0,
            entries: vec![],
            biomes: vec![],
            exact: None,
            rules: None,
        };
        let make = |origin: [i32; 2], step: i32| Grid {
            origin,
            step,
            side: SUB_SIDE,
            band: false,
        };
        assert_eq!(surface_range(&make([-32, 48], 16), &program), ([0, 2], 1));
        assert_eq!(surface_range(&make([-30, 48], 16), &program), ([0, 4], 3));
        assert_eq!(surface_range(&make([0, 0], 8), &program), ([0, 4], 3));
    }
}
