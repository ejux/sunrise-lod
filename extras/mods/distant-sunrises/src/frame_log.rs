//! Per-frame diagnostic log for the flight P99 stutter (see docs/ds-stutter.md).
//!
//! Off unless the environment variable `DS_FRAME_LOG` names a CSV file when the game starts. Then
//! every frame (stamped when `prepare_render_buffers` runs, i.e. once per render-thread frame)
//! appends one row describing the interval since the previous stamp:
//! - the interval itself (the render thread's frame-to-frame time, as DS sees it) and the camera;
//! - how long the render thread waited for DS locks (`rt.inner` through [`TimedMutex`], plus
//!   `ARENA` and `PENDING_SECTIONS` where it takes them), with the site of the longest wait;
//! - the longest time another thread (the server thread, ingest or mesh workers) *held*
//!   `rt.inner` during the interval, and where it was taken;
//! - GPU arena growth (events, bytes copied GPU-to-GPU), uploads (sections, quad bytes, model/tint
//!   table bytes, node-tree/metadata flush bytes) and meshes completed (sections, quads).
//!
//! Rows go through a channel to a writer thread, so the render thread does no file I/O. When the
//! variable is unset, [`TimedMutex::lock`] is a plain lock plus one `OnceLock` read.

use std::cell::Cell;

use crate::gen_worker::PriorityBoost;
use std::io::Write;
use std::ops::{Deref, DerefMut};
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LockResult, Mutex, MutexGuard, OnceLock, PoisonError, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

type Site = &'static Location<'static>;

/// Waits and holds shorter than these aren't attributed to a site (they're still summed).
const WAIT_SITE_MIN: Duration = Duration::from_micros(50);
const HOLD_SITE_MIN: Duration = Duration::from_micros(200);

static WRITER: OnceLock<Option<mpsc::Sender<String>>> = OnceLock::new();

fn writer() -> Option<&'static mpsc::Sender<String>> {
    WRITER
        .get_or_init(|| {
            let path = std::env::var_os("DS_FRAME_LOG")?;
            let file = std::fs::File::create(&path)
                .map_err(|e| log::warn!("DS_FRAME_LOG: can't create {path:?}: {e}"))
                .ok()?;
            let (tx, rx) = mpsc::channel::<String>();
            std::thread::Builder::new()
                .name("ds-frame-log".into())
                .spawn(move || {
                    let mut out = std::io::BufWriter::new(file);
                    let _ = writeln!(
                        out,
                        "{HEADER}{}",
                        CTR_NAMES
                            .iter()
                            .chain(GAUGE_NAMES.iter())
                            .copied()
                            .collect::<Vec<_>>()
                            .join(",")
                    );
                    while let Ok(row) = rx.recv() {
                        let _ = writeln!(out, "{row}");
                        // Drain what's queued, then flush once, so a crash loses little.
                        while let Ok(row) = rx.try_recv() {
                            let _ = writeln!(out, "{row}");
                        }
                        let _ = out.flush();
                    }
                })
                .ok()?;
            log::info!("DS_FRAME_LOG: writing per-frame rows to {path:?}");
            Some(tx)
        })
        .as_ref()
}

pub fn enabled() -> bool {
    writer().is_some()
}

/// `DS_FRAME_LOG_EVERY_MS=<n>`: the lean log the flight bench uses by default. One row per `n` ms
/// instead of per frame (counters still sum over the row's interval), and no lock timing, so the
/// log barely perturbs the run it measures. Unset or 0: a row per frame with lock waits and holds.
fn row_every() -> Option<Duration> {
    static EVERY: OnceLock<Option<Duration>> = OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("DS_FRAME_LOG_EVERY_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(Duration::from_millis)
    })
}

/// Whether DS's lock waits and holds are timed: the per-frame log only.
fn lock_timing() -> bool {
    enabled() && row_every().is_none()
}

const HEADER: &str = "t_unix_us,frame_us,cam_x,cam_y,cam_z,\
render_wait_us,render_wait_max_us,render_wait_site,\
hold_max_us,hold_site,hold_thread,\
grow_events,grow_copy_bytes,upload_sections,upload_quad_bytes,table_bytes,flush_bytes,\
meshes_done,mesh_quads,legacy_backlog,legacy_backlog_max,\
chunks_resident,chunks_resident_full,chunks_loaded_total,\
upload_us,flush_us,";

thread_local! {
    static IS_RENDER: Cell<bool> = const { Cell::new(false) };
}

static RENDER_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static GROW_EVENTS: AtomicU64 = AtomicU64::new(0);
static GROW_COPY_BYTES: AtomicU64 = AtomicU64::new(0);
static UPLOAD_SECTIONS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_QUAD_BYTES: AtomicU64 = AtomicU64::new(0);
static TABLE_BYTES: AtomicU64 = AtomicU64::new(0);
static FLUSH_BYTES: AtomicU64 = AtomicU64::new(0);
static MESHES_DONE: AtomicU64 = AtomicU64::new(0);
static MESH_QUADS: AtomicU64 = AtomicU64::new(0);
/// Chunks waiting for legacy column ingest (all dimensions): a gauge set by the server thread.
static LEGACY_BACKLOG: AtomicU64 = AtomicU64::new(0);
/// Largest backlog seen since the previous frame stamp.
static LEGACY_BACKLOG_MAX: AtomicU64 = AtomicU64::new(0);

/// The non-atomic part of the interval: the longest wait and hold with their sites. Only touched
/// for waits/holds over the site thresholds, so it's rarely contended.
#[derive(Default)]
struct Peaks {
    wait_max: Duration,
    wait_site: Option<Site>,
    hold_max: Duration,
    hold_site: Option<Site>,
    hold_thread: Option<String>,
}

static PEAKS: Mutex<Option<Peaks>> = Mutex::new(None);

struct Stamp {
    at: Instant,
}

static LAST: Mutex<Option<Stamp>> = Mutex::new(None);

fn ns(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

fn site(s: Option<Site>) -> String {
    s.map_or_else(String::new, |l| {
        let file = l.file().rsplit(['/', '\\']).next().unwrap_or(l.file());
        format!("{file}:{}", l.line())
    })
}

fn record_wait(at: Site, waited: Duration) {
    if !IS_RENDER.with(Cell::get) {
        return;
    }
    RENDER_WAIT_NS.fetch_add(ns(waited), Relaxed);
    if waited >= WAIT_SITE_MIN {
        let mut p = PEAKS.lock().unwrap_or_else(PoisonError::into_inner);
        let p = p.get_or_insert_with(Peaks::default);
        if waited > p.wait_max {
            p.wait_max = waited;
            p.wait_site = Some(at);
        }
    }
}

fn record_hold(at: Site, held: Duration) {
    if IS_RENDER.with(Cell::get) || held < HOLD_SITE_MIN {
        return;
    }
    let mut p = PEAKS.lock().unwrap_or_else(PoisonError::into_inner);
    let p = p.get_or_insert_with(Peaks::default);
    if held > p.hold_max {
        p.hold_max = held;
        p.hold_site = Some(at);
        p.hold_thread = std::thread::current().name().map(str::to_owned);
    }
}

/// Times a render-thread lock on one of the render bridge's plain mutexes (`ARENA`,
/// `PENDING_SECTIONS`); a plain `lock()` when the log is off.
#[track_caller]
pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    if !lock_timing() {
        return m.lock().unwrap();
    }
    let at = Location::caller();
    let t0 = Instant::now();
    let g = m.lock().unwrap();
    record_wait(at, t0.elapsed());
    g
}

/// Stamps a render-thread frame and emits the row for the interval since the previous stamp.
/// Call once per frame from the render thread, before DS takes any lock in that frame.
pub fn mark_frame(camera: [f64; 3]) {
    let Some(tx) = writer() else {
        return;
    };
    IS_RENDER.with(|r| r.set(true));
    let now = Instant::now();
    let prev = {
        let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
        if let (Some(every), Some(prev)) = (row_every(), last.as_ref())
            && now - prev.at < every
        {
            return;
        }
        last.replace(Stamp { at: now })
    };
    let Some(prev) = prev else {
        // First frame: nothing to report yet; start every counter from here.
        take_counters();
        return;
    };
    let c = take_counters();
    let peaks = PEAKS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
        .unwrap_or_default();
    let t_unix_us = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_micros());
    let row = format!(
        "{t_unix_us},{},{:.1},{:.1},{:.1},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        (now - prev.at).as_micros(),
        camera[0],
        camera[1],
        camera[2],
        c[0] / 1000,
        peaks.wait_max.as_micros(),
        site(peaks.wait_site),
        peaks.hold_max.as_micros(),
        site(peaks.hold_site),
        peaks.hold_thread.unwrap_or_default().replace(',', ";"),
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8],
        LEGACY_BACKLOG.load(Relaxed),
        LEGACY_BACKLOG_MAX.swap(LEGACY_BACKLOG.load(Relaxed), Relaxed),
        CHUNKS_RESIDENT.load(Relaxed),
        CHUNKS_RESIDENT_FULL.load(Relaxed),
        CHUNKS_LOADED_TOTAL.load(Relaxed),
        c[9] / 1000,
        c[10] / 1000,
    );
    let mut row = row;
    for c in &CTRS {
        row.push_str(&format!(",{}", c.swap(0, Relaxed)));
    }
    for g in &GAUGES {
        row.push_str(&format!(",{}", g.load(Relaxed)));
    }
    let _ = tx.send(row);
}

fn take_counters() -> [u64; 11] {
    [
        RENDER_WAIT_NS.swap(0, Relaxed),
        GROW_EVENTS.swap(0, Relaxed),
        GROW_COPY_BYTES.swap(0, Relaxed),
        UPLOAD_SECTIONS.swap(0, Relaxed),
        UPLOAD_QUAD_BYTES.swap(0, Relaxed),
        TABLE_BYTES.swap(0, Relaxed),
        FLUSH_BYTES.swap(0, Relaxed),
        MESHES_DONE.swap(0, Relaxed),
        MESH_QUADS.swap(0, Relaxed),
        UPLOAD_NS.swap(0, Relaxed),
        FLUSH_NS.swap(0, Relaxed),
    ]
}

// Fill-path recon counters (docs/ds-fill-recon.md): events per frame interval, and gauges
// (latest value). Count only; nothing reads them back.
#[derive(Clone, Copy)]
pub enum Ctr {
    /// Generation jobs enqueued for planner detail 0 / coarser.
    GenEnqD0,
    GenEnqCoarse,
    /// Generation results drained, planner detail 0 / coarser.
    GenDoneD0,
    GenDoneCoarse,
    /// Server ticks where distant generation was on but `server_has_time()` said no.
    DistantNoTime,
    /// Picks that found nothing while the disk-probe cursor hid part of the desired list.
    PickGatedByDisk,
    /// Picks that found nothing with the whole list visible.
    PickExhausted,
    /// Chunk snapshots queued for octree ingest, by source; and dropped by the actor as out of range.
    OctLoaded,
    OctSaved,
    OctGenerated,
    OctDropped,
    /// Finished distant grids dropped by the actor as out of range.
    DistantDropped,
    /// Arena uploads (non-empty) and retirements (empty), octree detail 0 / coarser.
    UpD0,
    UpCoarse,
    RetireD0,
    RetireCoarse,
    /// Sections evicted to the kept cache, octree detail 0 / coarser; brought back; adopted from disk.
    EvictD0,
    EvictCoarse,
    BroughtBack,
    /// Eviction passes where kept sections were waiting but the mesh backlog blocked bring-back.
    BringBackBlocked,
    AdoptedDisk,
    /// Coarse targets marked terminal (never regenerated).
    TerminalMarked,
    /// Microseconds the mesher threads spent building meshes.
    MesherBusyUs,
    /// Queued mesh entries dropped at pop because their section left the desired set.
    MeshCancelled,
    /// Neighbour re-meshes skipped because the shared border didn't change.
    NeighbourSkipped,
    /// Microseconds generation workers spent on jobs (excluding the preset's throttle sleep).
    GenBusyUs,
    /// Server ticks (DS's per-dimension server tick entry).
    ServerTicks,
    /// Microseconds of the legacy ingest budget used, and passes forced past the budget because
    /// the backlog was over its cap.
    LegacySpentUs,
    LegacyOverCap,
    /// Sections left for the next upload pass by the upload budget (counted per pass).
    UploadDeferred,
    /// Part of `GenBusyUs` spent on detail-0 jobs.
    GenBusyD0Us,
    /// Ingest actor: loop iterations, and busy time by phase.
    ActorIters,
    ActorChunksUs,
    ActorGridsUs,
    ActorPropagateUs,
    ActorMeshUs,
    /// Mesh dispatch: calls, jobs handed to meshers, empty sections retired without a job.
    MeshDispatchCalls,
    MeshJobsDispatched,
    MeshEmptyPops,
    /// Ingest actor: microseconds asleep waiting for queue work, and the waits that began while
    /// sections were waiting to mesh and the meshers had free slots (dispatch left undone).
    ActorWaitUs,
    ActorWaitWithWork,
    /// Ingest actor: microseconds on control commands, on eviction and bring-back, on status
    /// publishing, and in all (busy time per iteration, every phase included).
    ActorCtrlUs,
    ActorEvictUs,
    ActorPublishUs,
    ActorWorkUs,
    /// Control commands handled by the actor, and microseconds by kind: save drain, sections
    /// adopted from disk, coarse-target invalidation, everything else.
    CtrlCmds,
    CtrlSavesUs,
    CtrlAdoptUs,
    CtrlInvalidateUs,
    CtrlOtherUs,
    /// Coarse generation jobs enqueued for a position enqueued before (this world), cells they
    /// asked for, and cells `sample_column_grid` sampled (the cells' bounding square).
    GenRegenCoarse,
    GenCellsCoarse,
    GenSampledCoarse,
    /// Loaded-chunk snapshots queued as re-ingests of a chunk whose last snapshot is still held,
    /// and the 16³ sections loaded-chunk ingests wrote and skipped as unchanged.
    OctLoadedRepeat,
    OctSectionsWritten,
    OctSectionsSkipped,
    /// Detail-0 chunks `generate_area` returned, and the chunks it generated for them (the area
    /// and two rings around it, `DetachedChunkGenerator::generate_area`).
    GenAreaChunks,
    GenAreaWindow,
    /// GPU-resident ring jobs dispatched and their cells (`far_ring::take_gpu_jobs`).
    RingJobs,
    RingCells,
    /// Render-thread time in DS's hooks (µs): prepare_render_buffers, frame_graph_setup,
    /// render_level_stage, client_tick_pre.
    HookPrepUs,
    HookGraphUs,
    HookStageUs,
    HookTickUs,
    /// The part of HookGraphUs in far_gen_gpu::setup.
    HookFarGenUs,
}

const CTR_NAMES: [&str; 65] = [
    "gen_enq_d0",
    "gen_enq_coarse",
    "gen_done_d0",
    "gen_done_coarse",
    "distant_no_time",
    "pick_gated_by_disk",
    "pick_exhausted",
    "oct_loaded",
    "oct_saved",
    "oct_generated",
    "oct_dropped",
    "distant_dropped",
    "up_d0",
    "up_coarse",
    "retire_d0",
    "retire_coarse",
    "evict_d0",
    "evict_coarse",
    "brought_back",
    "bring_back_blocked",
    "adopted_disk",
    "terminal_marked",
    "mesher_busy_us",
    "mesh_cancelled",
    "neighbour_skipped",
    "gen_busy_us",
    "server_ticks",
    "legacy_spent_us",
    "legacy_over_cap",
    "upload_deferred",
    "gen_busy_d0_us",
    "actor_iters",
    "actor_chunks_us",
    "actor_grids_us",
    "actor_propagate_us",
    "actor_mesh_us",
    "mesh_dispatch_calls",
    "mesh_jobs_dispatched",
    "mesh_empty_pops",
    "actor_wait_us",
    "actor_wait_with_work",
    "actor_ctrl_us",
    "actor_evict_us",
    "actor_publish_us",
    "actor_work_us",
    "ctrl_cmds",
    "ctrl_saves_us",
    "ctrl_adopt_us",
    "ctrl_invalidate_us",
    "ctrl_other_us",
    "gen_regen_coarse",
    "gen_cells_coarse",
    "gen_sampled_coarse",
    "oct_loaded_repeat",
    "oct_sections_written",
    "oct_sections_skipped",
    "gen_area_chunks",
    "gen_area_window",
    "ring_jobs",
    "ring_cells",
    "hook_prep_us",
    "hook_graph_us",
    "hook_stage_us",
    "hook_tick_us",
    "hook_fargen_us",
];
static CTRS: [AtomicU64; CTR_NAMES.len()] = [const { AtomicU64::new(0) }; CTR_NAMES.len()];

#[derive(Clone, Copy)]
pub enum Gauge {
    GenInFlight,
    MeshPending,
    MeshDirty,
    KeptSections,
    IngestQueue,
    GenWorkers,
    /// Generation run-time share, percent (100 = no throttling).
    ThrottlePct,
    /// Running count of distinct chunk columns beyond the vanilla render distance that ever got
    /// far terrain at any detail (the fair fill metric; tiles changing detail don't count).
    FarNewAny,
    /// The same at full detail.
    FarNewFull,
    /// RAM gauges, once a second: octree sections and their approximate heap bytes, kept
    /// (evicted, RLE) bytes, `distant_column_ys` entries, legacy 2D store sections and bytes.
    OctSections,
    OctBytes,
    KeptBytes,
    ColumnYs,
    LegacySections,
    LegacyBytes,
    /// Columns first shown at full detail beyond the render distance whose detail-0 upload was
    /// never matched to their data (no latency row written for them).
    LatUnmatched,
    /// Chunk columns of the near ring (16 chunks past the render distance) drawn now at any
    /// detail, and at 2-block voxels or finer (2D key level <= 1).
    NearAny,
    NearFine,
    /// GPU-resident ring: cells allowed this frame by the GPU-time pacer, and the frame GPU
    /// time it read (microseconds, 0 = none).
    RingBudget,
    GpuUs,
    /// GPU-resident ring: tiles still missing over all active levels.
    RingMissing,
}

const GAUGE_NAMES: [&str; 21] = [
    "g_gen_in_flight",
    "g_mesh_pending",
    "g_mesh_dirty",
    "g_kept",
    "g_ingest_q",
    "g_gen_workers",
    "g_throttle_pct",
    "g_far_new_any",
    "g_far_new_full",
    "g_oct_sections",
    "g_oct_bytes",
    "g_kept_bytes",
    "g_column_ys",
    "g_legacy_sections",
    "g_legacy_bytes",
    "g_lat_unmatched",
    "g_near_any",
    "g_near_fine",
    "g_ring_budget",
    "g_gpu_us",
    "g_ring_missing",
];
static GAUGES: [AtomicU64; GAUGE_NAMES.len()] = [const { AtomicU64::new(0) }; GAUGE_NAMES.len()];

/// Adds the time since `t0` to `c` in µs.
pub fn count_since(c: Ctr, t0: std::time::Instant) {
    count(c, t0.elapsed().as_micros() as u64);
}

pub fn count(c: Ctr, n: u64) {
    if n > 0 && enabled() {
        CTRS[c as usize].fetch_add(n, Relaxed);
    }
}

pub fn gauge(g: Gauge, v: u64) {
    if enabled() {
        GAUGES[g as usize].store(v, Relaxed);
    }
}

static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);
static FLUSH_NS: AtomicU64 = AtomicU64::new(0);
/// One client-tick upload pass: section uploads and the metadata/node flush.
pub fn upload_timed(upload: Duration, flush: Duration) {
    UPLOAD_NS.fetch_add(ns(upload), Relaxed);
    FLUSH_NS.fetch_add(ns(flush), Relaxed);
}

pub fn arena_grown(copied_bytes: u64) {
    GROW_EVENTS.fetch_add(1, Relaxed);
    GROW_COPY_BYTES.fetch_add(copied_bytes, Relaxed);
}

pub fn section_uploaded(quad_bytes: u64) {
    UPLOAD_SECTIONS.fetch_add(1, Relaxed);
    UPLOAD_QUAD_BYTES.fetch_add(quad_bytes, Relaxed);
}

pub fn table_written(bytes: u64) {
    TABLE_BYTES.fetch_add(bytes, Relaxed);
}

pub fn flushed(bytes: u64) {
    FLUSH_BYTES.fetch_add(bytes, Relaxed);
}

/// The legacy ingest backlog's length after a server-thread pass (`lib.rs`, `ingest_chunk_snapshots`).
pub fn legacy_backlog(chunks: u64) {
    LEGACY_BACKLOG.store(chunks, Relaxed);
    LEGACY_BACKLOG_MAX.fetch_max(chunks, Relaxed);
}

// Far-terrain coverage, in chunk columns (16x16 blocks), computed the same way as the old LOD's
// (`sunrise-oldlod`, `status.lod.chunks_*`) so the two compare:
// - `chunks_resident`: ground area with far terrain resident on the GPU at any detail (the union
//   of every resident section's footprint, coarse and fine levels counted once);
// - `chunks_resident_full`: chunk columns covered by full-detail sections (1-block cells);
// - `chunks_loaded_total`: running count of chunk columns that became covered at full detail
//   (the difference between successive samples; per second in `ds_frame_spikes.py`).
// Sampled once per second; the render thread only copies the resident keys.
static CHUNKS_RESIDENT: AtomicU64 = AtomicU64::new(0);
static CHUNKS_RESIDENT_FULL: AtomicU64 = AtomicU64::new(0);
static CHUNKS_LOADED_TOTAL: AtomicU64 = AtomicU64::new(0);
enum CoverageMsg {
    /// Resident `(detail, x, z)` keys, the camera's chunk column and the vanilla render distance.
    Keys(Vec<(u8, i32, i32)>, (i32, i32), i32),
    /// Chunk columns whose real (detail-0) data became available to DS at the instant, and where
    /// it came from.
    Available(Vec<(i32, i32)>, Instant, Source),
    /// A detail-0 section (32-block x, z) was uploaded and flushed: drawn from the next frame.
    Shown((i32, i32), Instant),
}
/// Where a column's detail-0 data came from, written with each latency row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Source {
    /// DS's own generation workers (generated or read from the save): `g`.
    Generated,
    /// A chunk the game loaded for vanilla terrain: `v`.
    Vanilla,
}

impl Source {
    fn tag(self) -> char {
        match self {
            Source::Generated => 'g',
            Source::Vanilla => 'v',
        }
    }
}

static COVERAGE: OnceLock<Option<mpsc::Sender<CoverageMsg>>> = OnceLock::new();
/// Vanilla render distance in chunks, for the beyond-render-distance filter.
pub static VANILLA_RD: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(12);
static COVERAGE_AT: Mutex<Option<Instant>> = Mutex::new(None);

/// Whether a coverage sample is due (log on, a second since the last one). Marks it taken.
pub fn coverage_due() -> bool {
    if !enabled() {
        return false;
    }
    let mut at = COVERAGE_AT.lock().unwrap_or_else(PoisonError::into_inner);
    let now = Instant::now();
    // 4 Hz, so chunk-to-screen latency is resolved to about 250 ms.
    if at.is_some_and(|t| now - t < Duration::from_millis(250)) {
        return false;
    }
    *at = Some(now);
    true
}

fn coverage_tx() -> Option<&'static mpsc::Sender<CoverageMsg>> {
    COVERAGE
        .get_or_init(|| {
            let (tx, rx) = mpsc::channel::<CoverageMsg>();
            std::thread::Builder::new()
                .name("ds-coverage".into())
                .spawn(move || coverage_thread(&rx))
                .ok()?;
            Some(tx)
        })
        .as_ref()
}

/// Hands the resident sections' `(detail, x, z)` (2D, one per column of sections, finest detail
/// is 0 with 32-block sections) to the coverage thread, with the camera position.
pub fn coverage(keys: Vec<(u8, i32, i32)>, camera: [f64; 3]) {
    let cam = (
        (camera[0].floor() as i32).div_euclid(16),
        (camera[2].floor() as i32).div_euclid(16),
    );
    if let Some(tx) = coverage_tx() {
        let _ = tx.send(CoverageMsg::Keys(keys, cam, VANILLA_RD.load(Relaxed)));
    }
}

/// Chunk columns whose real data just reached DS (generated, saved or loaded chunks): the start
/// of the chunk-to-screen latency.
pub fn chunks_available(columns: impl IntoIterator<Item = [i32; 2]>, source: Source) {
    chunks_available_at(columns, source, Instant::now());
}

/// [`chunks_available`] with the instant the data was ready, for producers that hold results
/// back (the generation workers' throttle sleep) before handing them on.
pub fn chunks_available_at(
    columns: impl IntoIterator<Item = [i32; 2]>,
    source: Source,
    at: Instant,
) {
    if !enabled() {
        return;
    }
    let cols: Vec<(i32, i32)> = columns.into_iter().map(|[x, z]| (x, z)).collect();
    if cols.is_empty() {
        return;
    }
    if let Some(tx) = coverage_tx() {
        let _ = tx.send(CoverageMsg::Available(cols, at, source));
    }
}

/// A detail-0 section at section `(x, z)` was uploaded (the end of chunk-to-screen latency).
pub fn shown_d0(x: i32, z: i32) {
    if !enabled() {
        return;
    }
    if let Some(tx) = coverage_tx() {
        let _ = tx.send(CoverageMsg::Shown((x, z), Instant::now()));
    }
}

fn coverage_thread(rx: &mpsc::Receiver<CoverageMsg>) {
    use std::collections::{HashMap, HashSet};
    let mut prev: HashSet<(i32, i32)> = HashSet::new();
    let mut ever_any: HashSet<(i32, i32)> = HashSet::new();
    let mut ever_full: HashSet<(i32, i32)> = HashSet::new();
    let mut available: HashMap<(i32, i32), (Instant, Source)> = HashMap::new();
    // Per chunk column: the first detail-0 upload of its section after its data became available.
    let mut drawn: HashMap<(i32, i32), Instant> = HashMap::new();
    // Per column first shown at full detail beyond the render distance:
    // `t_unix_us,latency_ms,src` (data available -> first upload of its section; `src` is the
    // data's [`Source`] tag). A column with no matching upload gets no row: it is counted in the
    // `g_lat_unmatched` gauge instead of being given a made-up latency.
    let mut unmatched = 0u64;
    let mut lat_out = std::env::var_os("DS_FRAME_LOG")
        .map(|p| {
            let mut p = std::path::PathBuf::from(p);
            p.set_extension("latency.csv");
            p
        })
        .and_then(|p| std::fs::File::create(p).ok())
        .map(std::io::BufWriter::new);
    if let Some(out) = lat_out.as_mut() {
        let _ = writeln!(out, "t_unix_us,latency_ms,src");
    }
    while let Ok(msg) = rx.recv() {
        match msg {
            CoverageMsg::Available(cols, at, source) => {
                for c in cols {
                    available.entry(c).or_insert((at, source));
                }
            }
            CoverageMsg::Shown((sx, sz), at) => {
                for c in [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(dx, dz)| (sx * 2 + dx, sz * 2 + dz))
                {
                    if available.get(&c).is_some_and(|(a, _)| *a <= at) {
                        drawn.entry(c).or_insert(at);
                    }
                }
            }
            CoverageMsg::Keys(keys, (cx, cz), rd) => {
                let keys: HashSet<_> = keys.into_iter().collect();
                // DS sections are 32 blocks wide at detail 0: 2x2 chunk columns.
                let (any, full) = chunk_coverage(&keys, 2);
                let new = full.difference(&prev).count() as u64;
                CHUNKS_RESIDENT.store(any, Relaxed);
                CHUNKS_RESIDENT_FULL.store(full.len() as u64, Relaxed);
                CHUNKS_LOADED_TOTAL.fetch_add(new, Relaxed);
                let beyond = |(x, z): (i32, i32)| (x - cx).abs().max((z - cz).abs()) > rd;
                for_each_any_column(&keys, 2, |c| {
                    if beyond(c) {
                        ever_any.insert(c);
                    }
                });
                let t_unix_us = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| d.as_micros());
                for &c in &full {
                    if beyond(c) && ever_full.insert(c) {
                        let Some(&(at, source)) = available.get(&c) else {
                            continue;
                        };
                        let Some(drawn) = drawn.get(&c) else {
                            unmatched += 1;
                            continue;
                        };
                        if let Some(out) = lat_out.as_mut() {
                            let _ = writeln!(
                                out,
                                "{t_unix_us},{},{}",
                                drawn.saturating_duration_since(at).as_millis(),
                                source.tag()
                            );
                        }
                    }
                }
                gauge(Gauge::LatUnmatched, unmatched);
                if let Some(out) = lat_out.as_mut() {
                    let _ = out.flush();
                }
                // The near ring: finest resident level per column.
                let ring = |(x, z): (i32, i32)| {
                    let d = (x - cx).abs().max((z - cz).abs());
                    d > rd && d <= rd + 16
                };
                let mut finest: HashMap<(i32, i32), u8> = HashMap::new();
                for &(level, x, z) in &keys {
                    let side = 2 << level;
                    let (x0, z0) = (x * side, z * side);
                    let near = |a: i32, c: i32| a + side > c - rd - 16 && a <= c + rd + 16;
                    if !near(x0, cx) || !near(z0, cz) {
                        continue;
                    }
                    for dx in 0..side {
                        for dz in 0..side {
                            let c = (x0 + dx, z0 + dz);
                            if ring(c) {
                                let l = finest.entry(c).or_insert(level);
                                *l = (*l).min(level);
                            }
                        }
                    }
                }
                gauge(Gauge::NearAny, finest.len() as u64);
                gauge(
                    Gauge::NearFine,
                    finest.values().filter(|&&l| l <= 1).count() as u64,
                );
                gauge(Gauge::FarNewAny, ever_any.len() as u64);
                gauge(Gauge::FarNewFull, ever_full.len() as u64);
                prev = full;
            }
        }
    }
}

/// Calls `f` for every chunk column covered by a key with no resident ancestor (the area shown
/// at any detail), with level-0 keys spanning `side0` columns.
fn for_each_any_column(
    keys: &std::collections::HashSet<(u8, i32, i32)>,
    side0: i32,
    mut f: impl FnMut((i32, i32)),
) {
    for &(level, x, z) in keys {
        let (mut l, mut px, mut pz) = (level, x, z);
        let mut has_ancestor = false;
        while l < 24 {
            l += 1;
            px = px.div_euclid(2);
            pz = pz.div_euclid(2);
            if keys.contains(&(l, px, pz)) {
                has_ancestor = true;
                break;
            }
        }
        if has_ancestor {
            continue;
        }
        let side = side0 << level;
        for dx in 0..side {
            for dz in 0..side {
                f((x * side + dx, z * side + dz));
            }
        }
    }
}

/// Chunk columns covered by a 2D quadtree of `(level, x, z)` keys whose level-0 key spans `side0`
/// chunk columns and whose parent is `(level + 1, x div 2, z div 2)`: the area at any level
/// (keys with no resident ancestor) and the set of columns covered at level 0.
pub fn chunk_coverage(
    keys: &std::collections::HashSet<(u8, i32, i32)>,
    side0: i32,
) -> (u64, std::collections::HashSet<(i32, i32)>) {
    let mut any = 0u64;
    let mut full = std::collections::HashSet::new();
    for &(level, x, z) in keys {
        let (mut l, mut px, mut pz) = (level, x, z);
        let mut has_ancestor = false;
        while l < 24 {
            l += 1;
            px = px.div_euclid(2);
            pz = pz.div_euclid(2);
            if keys.contains(&(l, px, pz)) {
                has_ancestor = true;
                break;
            }
        }
        if !has_ancestor {
            let side = u64::try_from(side0).unwrap_or(0) << level;
            any += side * side;
        }
        if level == 0 {
            for dx in 0..side0 {
                for dz in 0..side0 {
                    full.insert((x * side0 + dx, z * side0 + dz));
                }
            }
        }
    }
    (any, full)
}

pub fn mesh_completed(quads: u64) {
    MESHES_DONE.fetch_add(1, Relaxed);
    MESH_QUADS.fetch_add(quads, Relaxed);
}

/// A `Mutex` that, while the frame log is on, records how long the render thread waits for it and
/// how long other threads hold it, at the caller's source line. Same `lock()` shape as `Mutex`.
pub struct TimedMutex<T> {
    inner: Mutex<T>,
}

impl<T> TimedMutex<T> {
    pub const fn new(value: T) -> Self {
        Self {
            inner: Mutex::new(value),
        }
    }

    #[track_caller]
    pub fn lock(&self) -> LockResult<TimedGuard<'_, T>> {
        // Raised before taking the lock, so the holder never runs below normal.
        let boost = PriorityBoost::new();
        if !lock_timing() {
            return wrap(self.inner.lock(), None, boost);
        }
        let at = Location::caller();
        let t0 = Instant::now();
        let r = self.inner.lock();
        let got = Instant::now();
        record_wait(at, got - t0);
        wrap(r, Some((at, got)), boost)
    }
}

impl<T> TimedMutex<T> {
    /// The lock if it is free right now (a poisoned lock counts as free), else `None`: the
    /// render thread uses this so a busy server tick never stalls a frame.
    pub fn try_lock(&self) -> Option<TimedGuard<'_, T>> {
        let boost = PriorityBoost::new();
        match self.inner.try_lock() {
            Ok(guard) => Some(TimedGuard {
                guard,
                held: None,
                _boost: boost,
            }),
            Err(std::sync::TryLockError::Poisoned(p)) => Some(TimedGuard {
                guard: p.into_inner(),
                held: None,
                _boost: boost,
            }),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }
}

fn wrap<T>(
    r: LockResult<MutexGuard<'_, T>>,
    held: Option<(Site, Instant)>,
    boost: Option<PriorityBoost>,
) -> LockResult<TimedGuard<'_, T>> {
    match r {
        Ok(guard) => Ok(TimedGuard {
            guard,
            held,
            _boost: boost,
        }),
        Err(p) => Err(PoisonError::new(TimedGuard {
            guard: p.into_inner(),
            held,
            _boost: boost,
        })),
    }
}

pub struct TimedGuard<'a, T> {
    guard: MutexGuard<'a, T>,
    held: Option<(Site, Instant)>,
    /// Declared after `guard`: dropped after the lock is released.
    _boost: Option<PriorityBoost>,
}

impl<T> Deref for TimedGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<T> DerefMut for TimedGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.guard
    }
}

impl<T> Drop for TimedGuard<'_, T> {
    fn drop(&mut self) {
        if let Some((at, since)) = self.held {
            record_hold(at, since.elapsed());
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn chunk_coverage_counts_each_column_once() {
        use std::collections::HashSet;
        // A level-1 key over two of its level-0 children, plus a lone level-0 key elsewhere.
        let keys: HashSet<_> = [(1u8, 0, 0), (0, 0, 0), (0, 1, 1), (0, 9, 9)].into();
        let (any, full) = super::chunk_coverage(&keys, 2);
        assert_eq!(any, 16 + 4); // the level-1 footprint (4x4 chunks) and the lone 2x2
        assert_eq!(full.len(), 12); // three level-0 keys, 4 chunks each
    }

    use super::*;

    #[test]
    fn timed_mutex_locks_like_a_mutex() {
        let m = TimedMutex::new(1u32);
        *m.lock().unwrap() += 1;
        assert_eq!(*m.lock().unwrap(), 2);
    }

    #[test]
    fn site_names_the_file_and_line() {
        let here = Location::caller();
        assert_eq!(site(Some(here)), format!("frame_log.rs:{}", here.line()));
        assert_eq!(site(None), "");
    }
}
