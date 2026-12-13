//! Background worker pool for off-thread distant terrain generation via
//! `mod_api::DetachedChunkGenerator`.
//!
//! Worker count is adapted from Distant Horizons' thread presets (LGPL-3.0; see
//! `THIRD_PARTY_NOTICES.md`):
//! `ceil(available_processors * percent)` clamped to `1..=available_processors`, default
//! `Balanced` (50%). [`GenWorkerPool::reconfigure`] applies a preset live.
//!
//! Already-saved Anvil chunks are ingested first through `mod_api::SavedChunkReader` (G3), and
//! only columns without a saved chunk fall back to `DetachedChunkGenerator` (G4); neither loads
//! anything into the live world.
//!
//! Keeps all noise, surface-rule, and biome sampling off the server tick thread.
//! Finished section batches are drained in O(1) during `level_tick_post`, and
//! `server_stopping` cancels and joins all worker threads cleanly.

use crate::config::ThreadPreset;
use crate::lod::SectionPos;
use mod_api::{
    ChunkSnapshot, ColumnGrid, ColumnGridQuality, DetachedChunkGenerator, GenerationError,
    GenerationStage, SavedChunkReader,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Adapted from Distant Horizons' retrieval queue limit (LGPL-3.0): `20 * threads` in flight.
const MAX_RETRIEVAL_REQUESTS_PER_THREAD: usize = 20;

/// Cap on finished `ChunkSnapshot`s buffered in `done` (4 detail-0 jobs of 16 chunks). At or
/// above it no new detail-0 job is dispatched, so a busy server thread cannot let full 3D
/// snapshots pile up: `done` stays below `MAX_DONE_CHUNKS` plus what the already dispatched
/// detail-0 jobs (at most `2 * workers`) can still add.
pub const MAX_DONE_CHUNKS: usize = 64;

/// Whether dispatching another detail-0 job must wait: `done_chunks` snapshots are already
/// buffered, or `unfinished_jobs` detail-0 jobs (queued or running) already fill two per worker.
fn detail0_dispatch_paused(done_chunks: usize, unfinished_jobs: usize, workers: usize) -> bool {
    done_chunks >= MAX_DONE_CHUNKS || unfinished_jobs >= workers.max(1) * 2
}

/// Where a detail-0 job sits in the coarse-first fill (docs/ds-auto-detail.md).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TreePass {
    /// No full-detail stage involved: surface-only ring, coarse levels, custom stages.
    #[default]
    Normal,
    /// Surface sampled now; the full-detail stage it wants waits for the upgrade pass.
    Deferred,
    /// The background upgrade: the full-detail stage over a leaf that was surface sampled.
    Upgrade,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenOutcome {
    Complete,
    Cancelled,
    Error,
}

struct GenJob {
    job_id: u64,
    global_epoch: u64,
    dim_epoch: u64,
    dimension: String,
    /// Player UUID (`0` for single-player camera) that requested this job, so recentering drops
    /// only this player's queued jobs under LAN/dedicated multiplayer.
    owner: u128,
    pos: SectionPos,
    generator: DetachedChunkGenerator,
    saved_reader: Option<SavedChunkReader>,
    /// When set on a `detail == 0` job, the unsaved chunks run together as one
    /// `generate_area(origin, size, stage)` so near/mid distant terrain gets real vanilla trees,
    /// foliage, and surface features, whole across chunk borders.
    feature_stage: Option<GenerationStage>,
    tree: TreePass,
    cells: Vec<(usize, usize)>,
}

pub struct GenResult {
    pub job_id: u64,
    pub global_epoch: u64,
    pub dim_epoch: u64,
    pub dimension: String,
    pub pos: SectionPos,
    pub cells: Vec<(usize, usize)>,
    /// Palette-indexed column grid sampled over the tight bounding square of `cells`,
    /// starting at cell offset `grid_cell_origin`.
    pub grid: Option<Arc<ColumnGrid>>,
    pub grid_cell_origin: (usize, usize),
    /// Chunks read from saved Anvil storage (G3). Their columns are absent from `cells`.
    pub saved_chunks: Vec<([i32; 2], ChunkSnapshot)>,
    /// Chunks generated at `Features`/`Light` stage (G4 full 3D chunks with trees).
    pub generated_chunks: Vec<([i32; 2], ChunkSnapshot)>,
    pub outcome: GenOutcome,
    /// The job's [`TreePass`].
    pub tree: TreePass,
    /// Coarse job sampled on the GPU instead (`grid` is `None`): the server thread turns it into
    /// a column grid ([`crate::pipeline::grid_from_gpu`]), where block states can be resolved.
    pub gpu: Option<GpuGrid>,
}

/// GPU surface samples for a coarse job: `side x side` columns of `raw` (row stride
/// [`crate::far_ring::SUB_SIDE`]) at `origin + (dx, dz) * step`.
pub struct GpuGrid {
    pub origin: [i32; 2],
    pub step: i32,
    pub side: usize,
    pub raw: crate::far_ring::RawTile,
}

struct Shared {
    queue: Mutex<VecDeque<GenJob>>,
    cv: Condvar,
    in_flight: Mutex<HashMap<(String, SectionPos), u64>>,
    dim_epochs: Mutex<HashMap<String, u64>>,
    done: Mutex<Vec<GenResult>>,
    global_epoch: AtomicU64,
    next_job_id: AtomicU64,
    stop: AtomicBool,
    /// Desired worker count; workers with `idx >= target_threads` exit.
    target_threads: AtomicUsize,
    /// `ThreadPreset` discriminant (`threadRunTimeRatio` is derived from it).
    preset: AtomicU8,
    /// True while vanilla near terrain is actively loading; workers yield between batches so
    /// vanilla's chunk generator and mesher keep CPU priority.
    near_loading: AtomicBool,
}

pub struct GenWorkerPool {
    shared: Arc<Shared>,
    handles: Mutex<Vec<JoinHandle<()>>>,
    /// [`GPU_HELPERS`] threads that run only GPU-sampled coarse jobs.
    helpers: Mutex<Vec<JoinHandle<()>>>,
    max_in_flight: AtomicUsize,
}

/// Effective worker core count: respects `SUNRISE_WORKER_THREADS` (matching
/// `sunrise_threads::worker_count()`), falling back to `available_parallelism()`, cached once.
pub fn logical_cpus() -> usize {
    static CPUS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CPUS.get_or_init(|| {
        if let Ok(raw) = std::env::var("SUNRISE_WORKER_THREADS")
            && let Ok(n) = raw.trim().parse::<usize>()
            && n >= 1
        {
            return n;
        }
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .max(1)
    })
}

/// Generation worker share of `preset`'s budget after reserving `pipeline::meshing_threads`,
/// keeping total far-terrain pools (`gen + mesh`) within `preset.thread_count(cores)` (at most
/// half the cores at `Balanced`, matching old engine LOD `lod.rs:48-64`).
fn gen_thread_budget(preset: ThreadPreset) -> usize {
    preset.profile(logical_cpus()).gen_workers
}

/// Run-time share (percent) the workers allow themselves, lowered while the server tick or the
/// frame runs over budget and raised again once both recover (back-off). Updated
/// once per server tick by [`update_throttle`].
static THROTTLE_PCT: AtomicU8 = AtomicU8::new(100);
/// Smoothed client frame time (µs), fed by [`record_frame`].
static FRAME_EWMA_US: AtomicU64 = AtomicU64::new(0);
/// Frames slower than this (smoothed) count as over budget: below 40 fps.
const FRAME_BUDGET_US: u64 = 25_000;
const THROTTLE_MIN_PCT: u8 = 50;

/// Called once per client frame with the time since the previous one.
pub fn record_frame(frame: std::time::Duration) {
    let us = frame.as_micros().min(1_000_000) as u64;
    let old = FRAME_EWMA_US.load(Ordering::Relaxed);
    // 1/8 smoothing: a single spike doesn't throttle, a slow stretch does.
    let new = if old == 0 { us } else { old - old / 8 + us / 8 };
    FRAME_EWMA_US.store(new, Ordering::Relaxed);
}

/// Once per server tick: back off 10 points while over budget, recover 5 points per tick.
pub fn update_throttle(server_has_time: bool) -> u8 {
    let over = !server_has_time || FRAME_EWMA_US.load(Ordering::Relaxed) > FRAME_BUDGET_US;
    let old = THROTTLE_PCT.load(Ordering::Relaxed);
    let new = if over {
        old.saturating_sub(10).max(THROTTLE_MIN_PCT)
    } else {
        old.saturating_add(5).min(100)
    };
    THROTTLE_PCT.store(new, Ordering::Relaxed);
    new
}

#[cfg(windows)]
mod prio {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
    }
    pub const BELOW_NORMAL: i32 = -1;
    pub const NORMAL: i32 = 0;
    pub fn set(priority: i32) {
        // SAFETY: GetCurrentThread returns a pseudo handle for the calling thread, which needs
        // no closing; SetThreadPriority only reads it.
        unsafe {
            SetThreadPriority(GetCurrentThread(), priority);
        }
    }
}

thread_local! {
    /// This thread called [`lower_current_thread_priority`].
    static LOWERED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Live [`PriorityBoost`]s on this thread (locks nest).
    static BOOSTS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Lowers the calling worker below normal priority, so the main, render and server threads win
/// a contended core. Windows only; elsewhere a no-op.
pub(crate) fn lower_current_thread_priority() {
    LOWERED.with(|l| l.set(true));
    #[cfg(windows)]
    prio::set(prio::BELOW_NORMAL);
}

/// Normal priority for a lowered thread while it holds a lock the render thread may need: a
/// below-normal holder preempted on a busy machine stalled frames for hundreds of ms (priority
/// inversion). `None` on threads that never lowered themselves, so they pay nothing.
pub(crate) struct PriorityBoost(());

impl PriorityBoost {
    pub(crate) fn new() -> Option<Self> {
        if !LOWERED.with(std::cell::Cell::get) {
            return None;
        }
        if BOOSTS.with(|b| b.replace(b.get() + 1)) == 0 {
            #[cfg(windows)]
            prio::set(prio::NORMAL);
        }
        Some(Self(()))
    }
}

impl Drop for PriorityBoost {
    fn drop(&mut self) {
        if BOOSTS.with(|b| {
            b.set(b.get() - 1);
            b.get()
        }) == 0
        {
            #[cfg(windows)]
            prio::set(prio::BELOW_NORMAL);
        }
    }
}

/// Small-machine threshold matching the old engine LOD (`lod.rs:1286`, `cores <= 4`): only small
/// machines hold back distant generation dispatch (`HELD_SAMPLE_STEP`) and throttle worker run
/// time while near vanilla chunks are loading. Larger machines keep generating and yield nicely.
pub fn is_small_machine() -> bool {
    logical_cpus() <= 4
}

impl GenWorkerPool {
    pub fn new() -> Self {
        let shared = Arc::new(Shared {
            queue: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            in_flight: Mutex::new(HashMap::new()),
            dim_epochs: Mutex::new(HashMap::new()),
            done: Mutex::new(Vec::new()),
            global_epoch: AtomicU64::new(1),
            next_job_id: AtomicU64::new(1),
            stop: AtomicBool::new(false),
            target_threads: AtomicUsize::new(gen_thread_budget(ThreadPreset::default())),
            preset: AtomicU8::new(ThreadPreset::default() as u8),
            near_loading: AtomicBool::new(false),
        });
        Self {
            shared,
            handles: Mutex::new(Vec::new()),
            helpers: Mutex::new(Vec::new()),
            max_in_flight: AtomicUsize::new(0),
        }
    }

    /// Spawn worker threads if not already running. Returns the number of live workers.
    pub fn ensure_started(&self) -> usize {
        let mut handles = self.handles.lock().unwrap_or_else(|e| e.into_inner());
        if !handles.is_empty() {
            return handles.len();
        }
        self.shared.stop.store(false, Ordering::Release);
        let target = self.shared.target_threads.load(Ordering::Acquire);
        spawn_workers(&self.shared, &mut handles, target);
        let mut helpers = self.helpers.lock().unwrap_or_else(|e| e.into_inner());
        if helpers.is_empty() && crate::far_gen_gpu::mode() != crate::far_gen_gpu::Mode::Cpu {
            for i in 0..GPU_HELPERS {
                let shared = Arc::clone(&self.shared);
                if let Ok(h) = thread::Builder::new()
                    .name(format!("ds-gpugen-{i}"))
                    .spawn(move || worker_loop(shared, GPU_HELPER_IDX))
                {
                    helpers.push(h);
                }
            }
        }
        let spawned = handles.len();
        self.max_in_flight.store(
            spawned * MAX_RETRIEVAL_REQUESTS_PER_THREAD,
            Ordering::Release,
        );
        spawned
    }

    /// Apply a DH thread preset. Spawns extra workers or retires the highest-indexed ones
    /// (they finish their current batch, then exit) and rescales the retrieval cap
    /// (`GeneratedFullDataSourceProvider.getMaxRetrievalQueueCount()` = 20 * threads).
    pub fn reconfigure(&self, preset: ThreadPreset) {
        crate::apply_cpu_profile(preset.profile(logical_cpus()));
        let target = gen_thread_budget(preset);
        if self.shared.preset.load(Ordering::Acquire) == preset as u8
            && self.worker_count() == target
        {
            return;
        }
        self.shared.preset.store(preset as u8, Ordering::Release);
        self.shared.target_threads.store(target, Ordering::Release);
        let mut handles = self.handles.lock().unwrap_or_else(|e| e.into_inner());
        if handles.is_empty() {
            return; // not running; `ensure_started` picks the new target up
        }
        if handles.len() > target {
            // Dropping a `JoinHandle` detaches; the worker sees `idx >= target` and exits.
            handles.truncate(target);
            self.shared.cv.notify_all();
        } else {
            spawn_workers(&self.shared, &mut handles, target);
        }
        self.max_in_flight.store(
            handles.len() * MAX_RETRIEVAL_REQUESTS_PER_THREAD,
            Ordering::Release,
        );
    }

    /// Number of live worker threads.
    pub fn worker_count(&self) -> usize {
        self.handles.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Signal whether vanilla near terrain is actively loading; workers back off between chunks
    /// while true so near terrain finishes first.
    pub fn set_near_loading(&self, loading: bool) {
        self.shared.near_loading.store(loading, Ordering::Relaxed);
    }

    pub fn has_capacity(&self) -> bool {
        let cap = self.max_in_flight.load(Ordering::Acquire);
        if cap == 0 {
            return false;
        }
        let set = self
            .shared
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        set.len() < cap
    }

    /// Current `(in_flight, capacity)` of the generation pool for `/ds status`.
    pub fn pool_status(&self) -> (usize, usize) {
        let cap = self.max_in_flight.load(Ordering::Acquire);
        let in_flight = self
            .shared
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len();
        (in_flight, cap)
    }

    /// Backpressure for detail-0 jobs, the only ones that carry `ChunkSnapshot`s.
    fn detail0_paused(&self) -> bool {
        let (done_chunks, done_jobs) = {
            let done = self.shared.done.lock().unwrap_or_else(|e| e.into_inner());
            (
                done.iter()
                    .map(|r| r.saved_chunks.len() + r.generated_chunks.len())
                    .sum::<usize>(),
                done.iter().filter(|r| r.pos.detail == 0).count(),
            )
        };
        // `in_flight` holds queued, running and finished-but-undrained jobs alike.
        let in_flight_jobs = self
            .shared
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .filter(|(_, p)| p.detail == 0)
            .count();
        detail0_dispatch_paused(
            done_chunks,
            in_flight_jobs.saturating_sub(done_jobs),
            self.worker_count(),
        )
    }

    pub(crate) fn in_flight_sections(&self, dim: &str) -> HashSet<SectionPos> {
        self.shared
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .filter_map(|(d, pos)| (d == dim).then_some(*pos))
            .collect()
    }

    /// Enqueue a distant section for off-thread sampling. Returns `true` if queued,
    /// `false` if no workers are running, the pool is at capacity, or this section is in flight.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue(
        &self,
        dimension: String,
        owner: u128,
        pos: SectionPos,
        generator: DetachedChunkGenerator,
        saved_reader: Option<SavedChunkReader>,
        feature_stage: Option<GenerationStage>,
        tree: TreePass,
        cells: Vec<(usize, usize)>,
    ) -> bool {
        if cells.is_empty() {
            return false;
        }
        if self.ensure_started() == 0 {
            return false;
        }
        // GPU detail-0 jobs carry no snapshots (saved chunks aside): only CPU ones are held back.
        if pos.detail == 0
            && (feature_stage.is_some() || !crate::far_gen_gpu::ready())
            && self.detail0_paused()
        {
            return false;
        }
        let cap = self.max_in_flight.load(Ordering::Acquire);
        let job_id = self.shared.next_job_id.fetch_add(1, Ordering::Relaxed);
        let dim_epoch = {
            let epochs = self
                .shared
                .dim_epochs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            epochs.get(&dimension).copied().unwrap_or(0)
        };
        {
            let mut in_flight = self
                .shared
                .in_flight
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if in_flight.len() >= cap {
                return false;
            }
            let key = (dimension.clone(), pos);
            if in_flight.contains_key(&key) {
                return false;
            }
            in_flight.insert(key, job_id);
        }
        let global_epoch = self.shared.global_epoch.load(Ordering::Acquire);
        let mut q = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(GenJob {
            job_id,
            global_epoch,
            dim_epoch,
            dimension,
            owner,
            pos,
            generator,
            saved_reader,
            feature_stage,
            tree,
            cells,
        });
        // All: a helper woken for a detail-0 job would leave it waiting.
        self.shared.cv.notify_all();
        true
    }

    /// Drain completed results for `dim` matching the current global epoch, dimension epoch,
    /// and `in_flight` job ID, clearing their `in_flight` entries safely.
    pub fn drain_for_dim(&self, dim: &str) -> Vec<GenResult> {
        let current_global = self.shared.global_epoch.load(Ordering::Acquire);
        let current_dim = {
            let epochs = self
                .shared
                .dim_epochs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            epochs.get(dim).copied().unwrap_or(0)
        };

        let mut done = self.shared.done.lock().unwrap_or_else(|e| e.into_inner());
        if done.is_empty() {
            return Vec::new();
        }
        let mut candidates = Vec::new();
        let mut keep = Vec::new();
        let mut stale_keys = Vec::new();
        for res in done.drain(..) {
            if res.global_epoch != current_global {
                stale_keys.push((res.dimension, res.pos, res.job_id));
            } else if res.dimension == dim {
                if res.dim_epoch == current_dim {
                    candidates.push(res);
                } else {
                    stale_keys.push((res.dimension, res.pos, res.job_id));
                }
            } else {
                keep.push(res);
            }
        }
        *done = keep;
        drop(done);

        let mut accepted = Vec::with_capacity(candidates.len());
        {
            let mut in_flight = self
                .shared
                .in_flight
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for (d, p, id) in stale_keys {
                let key = (d, p);
                if in_flight.get(&key) == Some(&id) {
                    in_flight.remove(&key);
                }
            }
            for res in candidates {
                let key = (res.dimension.clone(), res.pos);
                if in_flight.get(&key) == Some(&res.job_id) {
                    in_flight.remove(&key);
                    accepted.push(res);
                }
            }
        }
        accepted
    }

    /// Drop all still-queued (not yet running) jobs for `(dim, owner)` and clear their `in_flight`
    /// entries so recentering on a player's movement immediately reprioritizes that player's new
    /// near ring ahead of stale waiting jobs without disturbing other players on LAN/dedicated
    /// servers (matching DH `LodQuadTree.setCenterBlockPos` /
    /// `WorldGenerationQueue.tryStartNextWorldGenTask`). Running jobs finish normally.
    pub fn drop_queued_for_player(&self, dim: &str, owner: u128) -> usize {
        let mut q = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        let mut in_flight = self
            .shared
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        drop_queued_matching(&mut q, &mut in_flight, dim, owner, |j| {
            (j.dimension.as_str(), j.owner, j.pos, j.job_id)
        })
    }

    /// Forget in-flight jobs in `dim` centred farther than `max_dist` from `center`; running ones
    /// see they are no longer current and discard their work. Returns how many.
    pub fn drop_in_flight_outside(&self, dim: &str, center: [f64; 2], max_dist: f64) -> usize {
        let mut in_flight = self
            .shared
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        drop_outside(&mut in_flight, dim, center, max_dist)
    }

    /// Cancel queued, running, and completed work for a single invalidated section.
    pub fn invalidate_section(&self, dim: &str, pos: SectionPos) {
        self.shared
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|(d, p), _| !(d == dim && *p == pos));
        self.shared
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|job| !(job.dimension == dim && job.pos == pos));
        self.shared
            .done
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|res| !(res.dimension == dim && res.pos == pos));
    }

    /// Cancel queued, running, and completed work for a single unloading dimension by bumping
    /// its per-dimension epoch.
    pub fn reset_dimension(&self, dim: &str) {
        {
            let mut epochs = self
                .shared
                .dim_epochs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let entry = epochs.entry(dim.to_owned()).or_insert(0);
            *entry = entry.wrapping_add(1);
        }
        self.shared
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|job| job.dimension != dim);
        self.shared
            .done
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|res| res.dimension != dim);
        self.shared
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|(d, _), _| d != dim);
    }

    /// Cancel all queued and running work and join every worker thread on world close.
    pub fn shutdown_and_join(&self) {
        self.shared.global_epoch.fetch_add(1, Ordering::Release);
        self.shared.stop.store(true, Ordering::Release);
        self.shared
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.shared
            .done
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.shared
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.shared.cv.notify_all();

        let to_join: Vec<JoinHandle<()>> = {
            let mut handles = self.handles.lock().unwrap_or_else(|e| e.into_inner());
            let mut helpers = self.helpers.lock().unwrap_or_else(|e| e.into_inner());
            handles.drain(..).chain(helpers.drain(..)).collect()
        };
        for handle in to_join {
            let _ = handle.join();
        }
        self.max_in_flight.store(0, Ordering::Release);
        self.shared.stop.store(false, Ordering::Release);
    }
}

impl Default for GenWorkerPool {
    fn default() -> Self {
        Self::new()
    }
}

fn drop_queued_matching<T>(
    queue: &mut VecDeque<T>,
    in_flight: &mut HashMap<(String, SectionPos), u64>,
    dim: &str,
    owner: u128,
    meta: impl Fn(&T) -> (&str, u128, SectionPos, u64),
) -> usize {
    let mut dropped = Vec::new();
    let mut kept = VecDeque::with_capacity(queue.len());
    while let Some(job) = queue.pop_front() {
        let (job_dim, job_owner, pos, job_id) = meta(&job);
        if job_dim == dim && job_owner == owner {
            dropped.push((job_dim.to_owned(), pos, job_id));
        } else {
            kept.push_back(job);
        }
    }
    *queue = kept;
    let count = dropped.len();
    for (d, pos, id) in dropped {
        let key = (d, pos);
        if in_flight.get(&key) == Some(&id) {
            in_flight.remove(&key);
        }
    }
    count
}

fn drop_outside(
    in_flight: &mut HashMap<(String, SectionPos), u64>,
    dim: &str,
    center: [f64; 2],
    max_dist: f64,
) -> usize {
    let before = in_flight.len();
    in_flight.retain(|(d, pos), _| {
        let (bx, bz) = pos.block_center();
        d != dim || (bx - center[0]).hypot(bz - center[1]) <= max_dist
    });
    before - in_flight.len()
}

fn is_job_valid(shared: &Shared, job: &GenJob) -> bool {
    if shared.stop.load(Ordering::Acquire) {
        return false;
    }
    if shared.global_epoch.load(Ordering::Acquire) != job.global_epoch {
        return false;
    }
    let dim_ok = {
        let epochs = shared.dim_epochs.lock().unwrap_or_else(|e| e.into_inner());
        epochs.get(&job.dimension).copied().unwrap_or(0) == job.dim_epoch
    };
    if !dim_ok {
        return false;
    }
    let in_flight = shared.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    in_flight.get(&(job.dimension.clone(), job.pos)) == Some(&job.job_id)
}

fn clear_in_flight_if_matching(shared: &Shared, dim: &str, pos: SectionPos, job_id: u64) {
    let mut in_flight = shared.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    let key = (dim.to_owned(), pos);
    if in_flight.get(&key) == Some(&job_id) {
        in_flight.remove(&key);
    }
}

fn spawn_workers(shared: &Arc<Shared>, handles: &mut Vec<JoinHandle<()>>, target: usize) {
    while handles.len() < target {
        let idx = handles.len();
        let shared_clone = Arc::clone(shared);
        match thread::Builder::new()
            .name(format!("ds-worldgen-{idx}"))
            .spawn(move || worker_loop(shared_clone, idx))
        {
            Ok(handle) => handles.push(handle),
            Err(_) => break,
        }
    }
}

/// Jobs the GPU answers: every coarse one, and detail 0 without a full-detail stage.
fn gpu_job(job: &GenJob) -> bool {
    job.pos.detail >= 1 || job.feature_stage.is_none()
}

type TileSlot = Arc<Mutex<Option<Arc<crate::far_ring::RawTile>>>>;
/// d2 GPU tiles detail-0 surface jobs are built from (one spans 4x4 d0 sections at 4-block
/// spacing), by (world epoch, dimension, d2 position). A slot's own lock makes siblings wait for
/// the first request instead of asking the GPU again.
static D2_TILES: Mutex<Option<HashMap<(u64, String, SectionPos), TileSlot>>> = Mutex::new(None);
/// About 20 MB of tiles.
const D2_TILE_CAP: usize = 1024;

fn d2_slot(job: &GenJob, d2: SectionPos) -> TileSlot {
    let mut map = D2_TILES.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    // shortcut: drops the whole cache when full (only refetch cost); make it LRU if `lod_gpu` shows refetches.
    if map.len() >= D2_TILE_CAP {
        map.clear();
    }
    Arc::clone(
        map.entry((job.global_epoch, job.dimension.clone(), d2))
            .or_default(),
    )
}

fn remember_d2(job: &GenJob, d2: SectionPos, raw: &crate::far_ring::RawTile) {
    *d2_slot(job, d2).lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(raw.clone()));
}

/// The d2 ancestor's GPU tile of a detail-0/1 job, and the block position of its first sample.
fn d2_tile(job: &GenJob) -> Option<(Arc<crate::far_ring::RawTile>, [i32; 2])> {
    let mut d2 = job.pos;
    while d2.detail < 2 {
        d2 = d2.parent()?;
    }
    let (ox, oz) = d2.block_origin();
    let origin = [ox, oz];
    let slot = d2_slot(job, d2);
    let mut tile = slot.lock().unwrap_or_else(|e| e.into_inner());
    if tile.is_none() {
        *tile = crate::far_gen_gpu::sample(
            &job.generator,
            &job.dimension,
            origin,
            d2.cell_size(),
            false,
            true,
        )
        .map(Arc::new);
    }
    Some((Arc::clone(tile.as_ref()?), origin))
}

/// `side x side` columns `step` apart from `origin`, from a d2 tile whose first sample is at
/// `d2_origin` (4-block spacing): heights bilinear (clamped at the tile edge, nearest where a
/// neighbour is missing), biome of the nearest sample.
fn from_d2(
    tile: &crate::far_ring::RawTile,
    d2_origin: [i32; 2],
    origin: [i32; 2],
    step: i32,
    side: usize,
) -> crate::far_ring::RawTile {
    const STEP: f32 = 4.0;
    let n = crate::far_ring::SUB_SIDE as usize;
    let at = |i: f32, j: f32| {
        (j.clamp(0.0, (n - 1) as f32) as usize) * n + i.clamp(0.0, (n - 1) as f32) as usize
    };
    let mut raw = crate::far_ring::RawTile::empty();
    raw.palette = tile.palette.clone();
    for dz in 0..side {
        for dx in 0..side {
            let u = (origin[0] + dx as i32 * step - d2_origin[0]) as f32 / STEP;
            let v = (origin[1] + dz as i32 * step - d2_origin[1]) as f32 / STEP;
            let near = at(u.round(), v.round());
            let (h, b) = (tile.heights[near], tile.biomes[near]);
            if !h.is_finite() || b == u8::MAX {
                continue;
            }
            let (i, j) = (u.floor(), v.floor());
            let (fu, fv) = (u - i, v - j);
            let c = [
                at(i, j),
                at(i + 1.0, j),
                at(i, j + 1.0),
                at(i + 1.0, j + 1.0),
            ]
            .map(|k| tile.heights[k]);
            let lerp =
                (c[0] * (1.0 - fu) + c[1] * fu) * (1.0 - fv) + (c[2] * (1.0 - fu) + c[3] * fu) * fv;
            let idx = dz * n + dx;
            raw.heights[idx] = if lerp.is_finite() { lerp } else { h };
            raw.biomes[idx] = b;
        }
    }
    raw
}

/// Threads that take only coarse jobs while GPU sampling is up: such a job spends its time
/// waiting a few frames for the readback, which held a CPU worker and capped coarse output at
/// about 50 jobs/s on 5 workers.
const GPU_HELPERS: usize = 32;
/// The `idx` the helpers run [`worker_loop`] with.
const GPU_HELPER_IDX: usize = usize::MAX;

fn worker_loop(shared: Arc<Shared>, idx: usize) {
    lower_current_thread_priority();
    let helper = idx == GPU_HELPER_IDX;
    let retired = |shared: &Shared| {
        shared.stop.load(Ordering::Acquire)
            || (!helper && idx >= shared.target_threads.load(Ordering::Acquire))
    };
    loop {
        let job = {
            let mut q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            if helper {
                loop {
                    if retired(&shared) {
                        return;
                    }
                    if crate::far_gen_gpu::ready()
                        && let Some(i) = q.iter().position(gpu_job)
                    {
                        break q.remove(i);
                    }
                    // Timed: GPU sampling may come up while no job arrives.
                    q = shared
                        .cv
                        .wait_timeout(q, std::time::Duration::from_millis(100))
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
            } else {
                while q.is_empty() && !retired(&shared) {
                    q = shared.cv.wait(q).unwrap_or_else(|e| e.into_inner());
                }
                if retired(&shared) {
                    return;
                }
                q.pop_front()
            }
        };
        let Some(job) = job else {
            continue;
        };

        if !is_job_valid(&shared, &job) {
            clear_in_flight_if_matching(&shared, &job.dimension, job.pos, job.job_id);
            continue;
        }

        let busy_start = std::time::Instant::now();
        let mut gpu: Option<GpuGrid> = None;
        let (ox, oz) = job.pos.block_origin();
        let step = job.pos.cell_size();
        let half = step >> 1;

        let run_result = catch_unwind(AssertUnwindSafe(|| {
            let mut grid: Option<Arc<ColumnGrid>> = None;
            let mut grid_cell_origin = (0usize, 0usize);
            let mut saved_chunks: Vec<([i32; 2], ChunkSnapshot)> = Vec::new();
            let mut generated_chunks: Vec<([i32; 2], ChunkSnapshot)> = Vec::new();
            let mut outcome = GenOutcome::Complete;
            let mut fallback_cells: Vec<(usize, usize)> = Vec::with_capacity(job.cells.len());

            // G3 + G4 full 3D chunks for detail-0 (4x4 chunks): read saved Anvil chunks first,
            // then generate the unsaved ones together at `feature_stage` (`Features`/`Light`) as
            // one area, so near/mid terrain carries real vanilla trees and foliage, whole across
            // chunk borders, and the chunks share their generation neighbourhood. Coarser rings
            // stay on fast column grid sampling.
            if job.pos.detail == 0 && (job.saved_reader.is_some() || job.feature_stage.is_some()) {
                let mut chunks: Vec<[i32; 2]> = Vec::new();
                for &(cx, cz) in &job.cells {
                    let chunk = [(ox + cx as i32) >> 4, (oz + cz as i32) >> 4];
                    if !chunks.contains(&chunk) {
                        chunks.push(chunk);
                    }
                }
                let mut covered: HashSet<[i32; 2]> = HashSet::new();
                let mut unsaved: Vec<[i32; 2]> = Vec::new();
                for &chunk in &chunks {
                    if !is_job_valid(&shared, &job) {
                        return (
                            None,
                            (0, 0),
                            saved_chunks,
                            generated_chunks,
                            Vec::new(),
                            GenOutcome::Cancelled,
                        );
                    }
                    if let Some(reader) = job.saved_reader.as_ref()
                        && let Ok(Some(snap)) = reader.read(chunk)
                    {
                        saved_chunks.push((chunk, snap));
                        covered.insert(chunk);
                    } else {
                        unsaved.push(chunk);
                    }
                }
                if let Some(stage) = job.feature_stage
                    && let Some((origin, size)) = area_bounds(&unsaved)
                {
                    if !is_job_valid(&shared, &job) {
                        return (
                            None,
                            (0, 0),
                            saved_chunks,
                            generated_chunks,
                            Vec::new(),
                            GenOutcome::Cancelled,
                        );
                    }
                    if shared.near_loading.load(Ordering::Relaxed) {
                        thread::yield_now();
                    }
                    if let Ok(snaps) = job.generator.generate_area(origin, size, stage) {
                        crate::frame_log::count(
                            crate::frame_log::Ctr::GenAreaChunks,
                            snaps.len() as u64,
                        );
                        crate::frame_log::count(
                            crate::frame_log::Ctr::GenAreaWindow,
                            ((size[0] + 4) * (size[1] + 4)) as u64,
                        );
                        for (i, snap) in snaps.into_iter().enumerate() {
                            let chunk = [
                                origin[0] + (i % size[0]) as i32,
                                origin[1] + (i / size[0]) as i32,
                            ];
                            // A saved chunk inside the area's bounds keeps its saved data.
                            if unsaved.contains(&chunk) {
                                generated_chunks.push((chunk, snap));
                                covered.insert(chunk);
                            }
                        }
                    }
                }
                for &(cx, cz) in &job.cells {
                    let chunk = [(ox + cx as i32) >> 4, (oz + cz as i32) >> 4];
                    if !covered.contains(&chunk) {
                        fallback_cells.push((cx, cz));
                    }
                }
            } else {
                fallback_cells.extend_from_slice(&job.cells);
            }

            // G4: sample all uncovered cells in one shared density-lattice grid call.
            if !fallback_cells.is_empty() {
                if !is_job_valid(&shared, &job) {
                    outcome = GenOutcome::Cancelled;
                } else {
                    if shared.near_loading.load(Ordering::Relaxed) {
                        thread::yield_now();
                    }
                    let (mut min_cx, mut max_cx) = (usize::MAX, 0usize);
                    let (mut min_cz, mut max_cz) = (usize::MAX, 0usize);
                    for &(cx, cz) in &fallback_cells {
                        min_cx = min_cx.min(cx);
                        max_cx = max_cx.max(cx);
                        min_cz = min_cz.min(cz);
                        max_cz = max_cz.max(cz);
                    }
                    let side = (max_cx - min_cx + 1).max(max_cz - min_cz + 1);
                    if job.pos.detail > 0 {
                        crate::frame_log::count(
                            crate::frame_log::Ctr::GenSampledCoarse,
                            (side * side) as u64,
                        );
                    }
                    let origin = [
                        ox + (min_cx as i32) * step + half,
                        oz + (min_cz as i32) * step + half,
                    ];
                    let quality = if job.pos.detail >= 1 {
                        ColumnGridQuality::Approximate
                    } else {
                        ColumnGridQuality::Exact
                    };
                    grid_cell_origin = (min_cx, min_cz);
                    // Coarse levels: the surface straight from the seed on the GPU (a few ms)
                    // instead of the CPU column sampler (~300 ms); the CPU stays the fallback.
                    // On cell corners, not centres: on the noise lattice the kernel runs one
                    // lattice corner (`far_gen_gpu::surface_range`), a quarter of the work.
                    let corner = [origin[0] - half, origin[1] - half];
                    if job.pos.detail >= 2
                        && side <= crate::far_ring::SUB_SIDE as usize
                        && let Some(raw) = crate::far_gen_gpu::sample(
                            &job.generator,
                            &job.dimension,
                            corner,
                            step,
                            false,
                            true,
                        )
                    {
                        if job.pos.detail == 2 && side == crate::far_ring::SUB_SIDE as usize {
                            remember_d2(&job, job.pos, &raw);
                        }
                        gpu = Some(GpuGrid {
                            origin: corner,
                            step,
                            side,
                            raw,
                        });
                    } else if (job.pos.detail == 1 || job.feature_stage.is_none())
                        && let Some((tile, d2_origin)) = d2_tile(&job)
                    {
                        // Detail 0 and 1 surface: interpolated from the d2 ancestor's GPU tile.
                        gpu = Some(GpuGrid {
                            origin,
                            step,
                            side,
                            raw: from_d2(&tile, d2_origin, origin, step, side),
                        });
                    } else {
                        match job
                            .generator
                            .sample_column_grid(origin, step, side, quality)
                        {
                            Ok(sampled) => grid = Some(Arc::new(sampled)),
                            Err(err) => {
                                outcome = classify_grid_error(&err, is_job_valid(&shared, &job));
                            }
                        }
                    }
                }
            }
            (
                grid,
                grid_cell_origin,
                saved_chunks,
                generated_chunks,
                fallback_cells,
                outcome,
            )
        }));

        let (grid, grid_cell_origin, saved_chunks, generated_chunks, cells, outcome) =
            match run_result {
                Ok(parts) => parts,
                Err(_) => (
                    None,
                    (0, 0),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    GenOutcome::Error,
                ),
            };

        // DH `threadRunTimeRatio`: idle for `busy * (1/ratio - 1)` so the thread runs `ratio` of
        // the time (`MinimalImpact` = 0.5, every other preset 1.0). On small machines (`cores <= 4`,
        // matching the old engine LOD's `small` flag), also step back to `MinimalImpact` while
        // vanilla near terrain is actively loading; larger machines only `yield_now()` between
        // chunks so flying never stalls far-terrain fill.
        let mut ratio = ThreadPreset::from_u8(shared.preset.load(Ordering::Acquire))
            .run_time_ratio()
            .min(f64::from(THROTTLE_PCT.load(Ordering::Relaxed)) / 100.0);
        if shared.near_loading.load(Ordering::Relaxed) && is_small_machine() {
            ratio = ratio.min(ThreadPreset::MinimalImpact.run_time_ratio());
        }
        crate::frame_log::count(
            crate::frame_log::Ctr::GenBusyUs,
            busy_start.elapsed().as_micros() as u64,
        );
        if job.pos.detail == 0 {
            crate::frame_log::count(
                crate::frame_log::Ctr::GenBusyD0Us,
                busy_start.elapsed().as_micros() as u64,
            );
        }
        let ready_at = std::time::Instant::now();
        // A GPU-sampled job's busy time was spent waiting for the readback: nothing to give back.
        // The idle time is taken after the result is handed over, so it slows the next job, not
        // this one's way to the screen.
        let idle = (ratio < 1.0 && gpu.is_none())
            .then(|| busy_start.elapsed().mul_f64(1.0 / ratio - 1.0));

        if outcome == GenOutcome::Cancelled {
            clear_in_flight_if_matching(&shared, &job.dimension, job.pos, job.job_id);
            if let Some(idle) = idle {
                thread::sleep(idle);
            }
            continue;
        }

        crate::frame_log::chunks_available_at(
            saved_chunks
                .iter()
                .chain(generated_chunks.iter())
                .map(|(pos, _)| *pos),
            crate::frame_log::Source::Generated,
            ready_at,
        );
        if job.pos.detail == 0 && grid.is_some() && crate::frame_log::enabled() {
            // A detail-0 grid (Surface stage, or chunks that couldn't be generated) is full-detail
            // data for the chunks its cells (block columns) fall in.
            let chunks: std::collections::HashSet<[i32; 2]> = cells
                .iter()
                .map(|&(cx, cz)| [(ox + cx as i32) >> 4, (oz + cz as i32) >> 4])
                .collect();
            crate::frame_log::chunks_available_at(
                chunks,
                crate::frame_log::Source::Generated,
                ready_at,
            );
        }
        shared
            .done
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(GenResult {
                job_id: job.job_id,
                global_epoch: job.global_epoch,
                dim_epoch: job.dim_epoch,
                dimension: job.dimension,
                pos: job.pos,
                cells,
                grid,
                grid_cell_origin,
                saved_chunks,
                generated_chunks,
                outcome,
                tree: job.tree,
                gpu,
            });
        if let Some(idle) = idle {
            thread::sleep(idle);
        }
    }
}

/// The smallest chunk rectangle holding `chunks`, as `(origin, size)` for
/// `DetachedChunkGenerator::generate_area`, or `None` when there are none.
fn area_bounds(chunks: &[[i32; 2]]) -> Option<([i32; 2], [usize; 2])> {
    let first = *chunks.first()?;
    let (mut min, mut max) = (first, first);
    for &[x, z] in chunks {
        min = [min[0].min(x), min[1].min(z)];
        max = [max[0].max(x), max[1].max(z)];
    }
    let size = [
        (max[0] - min[0]) as usize + 1,
        (max[1] - min[1]) as usize + 1,
    ];
    Some((min, size))
}

/// Map a `sample_column_grid` failure to a worker outcome.
/// `Unavailable` on a still-valid job means the dimension has no noise column pipeline (custom
/// terrain): report `Complete` with `grid = None` so `pipeline::ingest_distant` marks the coarse
/// target unavailable instead of retrying forever.
fn classify_grid_error(err: &GenerationError, job_valid: bool) -> GenOutcome {
    if !job_valid {
        GenOutcome::Cancelled
    } else if matches!(err, GenerationError::Unavailable) {
        GenOutcome::Complete
    } else {
        GenOutcome::Error
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d0_columns_interpolate_the_d2_tile() {
        let n = crate::far_ring::SUB_SIDE as usize;
        let mut tile = crate::far_ring::RawTile::empty();
        for i in 0..n * n {
            // Height rises 1 per sample along x; the second column of samples is desert.
            let name = if i % n == 1 {
                "minecraft:desert"
            } else {
                "minecraft:plains"
            };
            tile.put(i, 60.0 + (i % n) as f32, name);
        }
        // Samples at block 2, 6, 10, ...; d0 columns from block 0.
        let raw = from_d2(&tile, [2, 2], [0, 0], 1, 8);
        assert_eq!(raw.heights[0], 60.0); // clamped before the first sample
        assert_eq!(raw.heights[2], 60.0); // on sample 0
        assert_eq!(raw.heights[4], 60.5); // halfway to sample 1
        assert_eq!(raw.heights[6], 61.0);
        let biome = |dx: usize| raw.palette[raw.biomes[dx] as usize].as_str();
        assert_eq!(biome(3), "minecraft:plains"); // nearest is sample 0 (u = 0.25)
        assert_eq!(biome(5), "minecraft:desert"); // nearest is sample 1 (u = 0.75)
        assert!(raw.heights[8].is_nan()); // outside `side`
        // Detail 1: columns 2 blocks apart, from block 1 (cell centres).
        let d1 = from_d2(&tile, [2, 2], [1, 1], 2, 4);
        assert_eq!(d1.heights[1], 60.25); // block 3: a quarter of the way to sample 1
    }

    #[test]
    fn unavailable_grid_marks_complete_without_retrying_as_error() {
        assert_eq!(
            classify_grid_error(&GenerationError::Unavailable, true),
            GenOutcome::Complete
        );
        assert_eq!(
            classify_grid_error(&GenerationError::Unavailable, false),
            GenOutcome::Cancelled
        );
        assert_eq!(
            classify_grid_error(&GenerationError::InvalidPos, true),
            GenOutcome::Error
        );
    }

    #[test]
    fn area_bounds_covers_the_unsaved_chunks() {
        assert_eq!(area_bounds(&[]), None);
        assert_eq!(area_bounds(&[[3, -2]]), Some(([3, -2], [1, 1])));
        // A detail-0 section's 4x4 chunks, one of them saved (absent here).
        let unsaved: Vec<[i32; 2]> = (0..4)
            .flat_map(|z| (0..4).map(move |x| [8 + x, -4 + z]))
            .filter(|&c| c != [8, -4])
            .collect();
        assert_eq!(area_bounds(&unsaved), Some(([8, -4], [4, 4])));
        assert_eq!(area_bounds(&[[1, 5], [2, 4]]), Some(([1, 4], [2, 2])));
    }

    #[test]
    fn done_chunk_cap_pauses_detail0_dispatch() {
        assert!(!detail0_dispatch_paused(0, 0, 4));
        assert!(!detail0_dispatch_paused(MAX_DONE_CHUNKS - 1, 0, 4));
        assert!(detail0_dispatch_paused(MAX_DONE_CHUNKS, 0, 4));
        assert!(detail0_dispatch_paused(MAX_DONE_CHUNKS + 16, 0, 4));
    }

    #[test]
    fn unfinished_detail0_jobs_are_bounded_by_two_per_worker() {
        assert!(!detail0_dispatch_paused(0, 7, 4));
        assert!(detail0_dispatch_paused(0, 8, 4));
        // No workers still counts as one, so the cap never divides to zero.
        assert!(detail0_dispatch_paused(0, 2, 0));
    }

    #[test]
    fn a_full_done_buffer_is_at_most_four_full_jobs() {
        assert_eq!(MAX_DONE_CHUNKS / 16, 4);
    }

    #[test]
    fn drop_outside_keeps_near_and_other_dims() {
        let ow = "minecraft:overworld";
        let near = SectionPos {
            detail: 1,
            x: 0,
            z: 0,
        };
        let far = SectionPos {
            detail: 1,
            x: 1000,
            z: 0,
        };
        let mut m = HashMap::new();
        m.insert((ow.to_owned(), near), 1);
        m.insert((ow.to_owned(), far), 2);
        m.insert(("minecraft:the_nether".to_owned(), far), 3);
        assert_eq!(drop_outside(&mut m, ow, [0.0, 0.0], 2000.0), 1);
        assert!(m.contains_key(&(ow.to_owned(), near)));
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn drop_queued_for_player_clears_only_target_player_waiting_jobs() {
        let ow = "minecraft:overworld";
        let nether = "minecraft:the_nether";
        let p1 = 1u128;
        let p2 = 2u128;

        let running_p1 = SectionPos::new(0, 9, 9);
        let queued_p1_a = SectionPos::new(0, 1, 2);
        let queued_p1_b = SectionPos::new(1, 2, 3);
        let queued_p2 = SectionPos::new(0, 4, 5);
        let queued_nether_p1 = SectionPos::new(0, 6, 7);

        let mut queue = VecDeque::from([
            (ow.to_owned(), p1, queued_p1_a, 2u64),
            (ow.to_owned(), p2, queued_p2, 3u64),
            (ow.to_owned(), p1, queued_p1_b, 4u64),
            (nether.to_owned(), p1, queued_nether_p1, 5u64),
        ]);
        let mut in_flight = HashMap::from([
            ((ow.to_owned(), running_p1), 1u64),
            ((ow.to_owned(), queued_p1_a), 2u64),
            ((ow.to_owned(), queued_p2), 3u64),
            ((ow.to_owned(), queued_p1_b), 4u64),
            ((nether.to_owned(), queued_nether_p1), 5u64),
        ]);

        let dropped = drop_queued_matching(&mut queue, &mut in_flight, ow, p1, |j| {
            (j.0.as_str(), j.1, j.2, j.3)
        });
        assert_eq!(dropped, 2);
        assert_eq!(queue.len(), 2);
        assert!(
            queue
                .iter()
                .any(|j| j.0 == ow && j.1 == p2 && j.2 == queued_p2)
        );
        assert!(
            queue
                .iter()
                .any(|j| j.0 == nether && j.1 == p1 && j.2 == queued_nether_p1)
        );
        // Dropped jobs are removed from `in_flight`; running job and other players/dims stay.
        assert!(!in_flight.contains_key(&(ow.to_owned(), queued_p1_a)));
        assert!(!in_flight.contains_key(&(ow.to_owned(), queued_p1_b)));
        assert!(in_flight.contains_key(&(ow.to_owned(), running_p1)));
        assert!(in_flight.contains_key(&(ow.to_owned(), queued_p2)));
        assert!(in_flight.contains_key(&(nether.to_owned(), queued_nether_p1)));
    }

    #[test]
    fn result_produced_before_reset_dimension_is_dropped_on_drain() {
        let pool = GenWorkerPool::new();
        let dim = "minecraft:overworld";
        let other = "minecraft:the_nether";
        let pos = SectionPos::new(1, 2, 3);
        let global_epoch = pool.shared.global_epoch.load(Ordering::Acquire);
        let old_dim_epoch = 0u64;

        // Simulate a worker finishing a job for `dim` and `other` before `reset_dimension(dim)`.
        {
            let mut in_flight = pool.shared.in_flight.lock().unwrap();
            in_flight.insert((dim.to_owned(), pos), 10);
            in_flight.insert((other.to_owned(), pos), 11);
        }
        {
            let mut done = pool.shared.done.lock().unwrap();
            done.push(GenResult {
                job_id: 10,
                global_epoch,
                dim_epoch: old_dim_epoch,
                dimension: dim.to_owned(),
                pos,
                cells: vec![(0, 0)],
                grid: None,
                grid_cell_origin: (0, 0),
                saved_chunks: Vec::new(),
                generated_chunks: Vec::new(),
                outcome: GenOutcome::Complete,
                tree: TreePass::Normal,
                gpu: None,
            });
            done.push(GenResult {
                job_id: 11,
                global_epoch,
                dim_epoch: 0,
                dimension: other.to_owned(),
                pos,
                cells: vec![(0, 0)],
                grid: None,
                grid_cell_origin: (0, 0),
                saved_chunks: Vec::new(),
                generated_chunks: Vec::new(),
                outcome: GenOutcome::Complete,
                tree: TreePass::Normal,
                gpu: None,
            });
        }

        // Dimension unload bumps `dim`'s epoch; stale `dim` result must be dropped on drain
        // even if a worker pushed it into `done` right after `reset_dimension`.
        pool.reset_dimension(dim);
        {
            let mut done = pool.shared.done.lock().unwrap();
            done.push(GenResult {
                job_id: 10,
                global_epoch,
                dim_epoch: old_dim_epoch,
                dimension: dim.to_owned(),
                pos,
                cells: vec![(0, 0)],
                grid: None,
                grid_cell_origin: (0, 0),
                saved_chunks: Vec::new(),
                generated_chunks: Vec::new(),
                outcome: GenOutcome::Complete,
                tree: TreePass::Normal,
                gpu: None,
            });
        }

        assert!(
            pool.drain_for_dim(dim).is_empty(),
            "results from before reset_dimension must be dropped on drain"
        );
        let other_res = pool.drain_for_dim(other);
        assert_eq!(
            other_res.len(),
            1,
            "reset_dimension must not drop another dimension's results"
        );
        assert_eq!(other_res[0].job_id, 11);
    }
}
