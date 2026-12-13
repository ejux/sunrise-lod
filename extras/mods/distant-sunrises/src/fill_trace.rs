//! Fill-planner trace for benchmarks: each rebuild of a desired leaf list (camera moved
//! `SECTION_SIZE` blocks, or config, render distance or zoom changed) resets the fill cursors to
//! the front of the new list, so the fill walks again over leaves that are already resident.
//!
//! Per rebuild this records the planner's own time and the list length, and with it what the
//! fill cursors did in the epoch that the rebuild ends:
//! - `covered_evals`: leaves `pick_distant_target_within` examined and found already covered
//!   (resident in the octree store, or terminal in the legacy store); a covered leaf behind a
//!   gap in the cursor's prefix is examined again on every pick;
//! - `cursor_skipped`: covered leaves the sample cursor stepped over (the contiguous prefix);
//! - `disk_resident`: leaves the `.dhoct` reload cursor probed whose sections were all present;
//! - `scan_us`: time spent in those coverage scans.
//!
//! Records go to the log (`ds-fill-trace ...`) and to a ring buffer that `/ds fill-trace`
//! prints, so the flight benchmark can attach them to each flight. The epoch counters are shared
//! by every desired cache (one per player and dimension); a single-player flight has one.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

/// What the fill cursors did between two rebuilds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Epoch {
    pub covered_evals: u64,
    pub cursor_skipped: u64,
    pub disk_resident: u64,
    pub scan_us: u64,
}

/// One planner rebuild, with the epoch it ended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rebuild {
    pub seq: u64,
    /// The first plan for a cache (no cursor was reset).
    pub initial: bool,
    pub plan_us: u64,
    pub leaves: u32,
    pub prev: Epoch,
}

const LOG_CAP: usize = 512;

static COVERED_EVALS: AtomicU64 = AtomicU64::new(0);
static CURSOR_SKIPPED: AtomicU64 = AtomicU64::new(0);
static DISK_RESIDENT: AtomicU64 = AtomicU64::new(0);
static SCAN_NS: AtomicU64 = AtomicU64::new(0);

static REBUILDS: AtomicU64 = AtomicU64::new(0);
static PLAN_NS_TOTAL: AtomicU64 = AtomicU64::new(0);
static PLAN_NS_MAX: AtomicU64 = AtomicU64::new(0);
static COVERED_TOTAL: AtomicU64 = AtomicU64::new(0);
static DISK_RESIDENT_TOTAL: AtomicU64 = AtomicU64::new(0);
static SCAN_NS_TOTAL: AtomicU64 = AtomicU64::new(0);

static LOG: Mutex<VecDeque<Rebuild>> = Mutex::new(VecDeque::new());

fn ns(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// Add one coverage scan's counts (called once per scan, not per leaf).
pub fn record_scan(covered_evals: u64, cursor_skipped: u64, took: Duration) {
    if covered_evals != 0 {
        COVERED_EVALS.fetch_add(covered_evals, Relaxed);
        COVERED_TOTAL.fetch_add(covered_evals, Relaxed);
    }
    if cursor_skipped != 0 {
        CURSOR_SKIPPED.fetch_add(cursor_skipped, Relaxed);
    }
    let t = ns(took);
    SCAN_NS.fetch_add(t, Relaxed);
    SCAN_NS_TOTAL.fetch_add(t, Relaxed);
}

/// Add the leaves one `.dhoct` reload pass found fully present.
pub fn record_disk_resident(leaves: u64) {
    if leaves != 0 {
        DISK_RESIDENT.fetch_add(leaves, Relaxed);
        DISK_RESIDENT_TOTAL.fetch_add(leaves, Relaxed);
    }
}

/// Record a rebuild of a desired list: closes the current epoch and logs it.
pub fn record_rebuild(took: Duration, leaves: usize, initial: bool) -> Rebuild {
    let t = ns(took);
    let seq = REBUILDS.fetch_add(1, Relaxed) + 1;
    PLAN_NS_TOTAL.fetch_add(t, Relaxed);
    PLAN_NS_MAX.fetch_max(t, Relaxed);
    let prev = Epoch {
        covered_evals: COVERED_EVALS.swap(0, Relaxed),
        cursor_skipped: CURSOR_SKIPPED.swap(0, Relaxed),
        disk_resident: DISK_RESIDENT.swap(0, Relaxed),
        scan_us: SCAN_NS.swap(0, Relaxed) / 1_000,
    };
    let r = Rebuild {
        seq,
        initial,
        plan_us: t / 1_000,
        leaves: u32::try_from(leaves).unwrap_or(u32::MAX),
        prev,
    };
    log::info!("ds-fill-trace {}", format_rebuild(&r));
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    if log.len() == LOG_CAP {
        log.pop_front();
    }
    log.push_back(r);
    r
}

/// One rebuild as `key=value` pairs (the log line and `/ds fill-trace` use the same form).
pub fn format_rebuild(r: &Rebuild) -> String {
    format!(
        "seq={} initial={} plan_us={} leaves={} prev_covered_evals={} prev_cursor_skipped={} prev_disk_resident={} prev_scan_us={}",
        r.seq,
        u8::from(r.initial),
        r.plan_us,
        r.leaves,
        r.prev.covered_evals,
        r.prev.cursor_skipped,
        r.prev.disk_resident,
        r.prev.scan_us,
    )
}

/// Running totals for `/ds status`.
/// The phases of the server tick's `tick_server_dimension`, timed cumulatively.
/// Also the client tick's arena work: `c_upload` (section uploads) and `c_flush` (node tree and
/// metadata), timed per `upload_pending` call.
pub const SERVER_PHASES: [&str; 13] = [
    "loaded",
    "gen_drain",
    "reload_plan",
    "adopt",
    "distant",
    "propagate",
    "saves",
    "sync",
    "loaded_read",
    "loaded_octree",
    "loaded_legacy",
    "c_upload",
    "c_flush",
];
static SERVER_NS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
static SERVER_NS_MAX: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
static SERVER_TICKS: AtomicU64 = AtomicU64::new(0);

/// Adds `elapsed` to server phase `phase` (an index into [`SERVER_PHASES`]).
pub fn record_server_phase(phase: usize, elapsed: Duration) {
    let ns = elapsed.as_nanos() as u64;
    SERVER_NS[phase].fetch_add(ns, Relaxed);
    SERVER_NS_MAX[phase].fetch_max(ns, Relaxed);
}

pub fn record_server_tick() {
    SERVER_TICKS.fetch_add(1, Relaxed);
}

/// `server_ticks=N server_us=loaded:T/M,...` (total and max µs per phase).
pub fn server_line() -> String {
    let phases: Vec<String> = SERVER_PHASES
        .iter()
        .enumerate()
        .map(|(i, name)| {
            format!(
                "{name}:{}/{}",
                SERVER_NS[i].load(Relaxed) / 1_000,
                SERVER_NS_MAX[i].load(Relaxed) / 1_000
            )
        })
        .collect();
    format!(
        "server_ticks={} server_us={}",
        SERVER_TICKS.load(Relaxed),
        phases.join(",")
    )
}

pub fn totals_line() -> String {
    format!(
        "plan_rebuilds={} plan_us_total={} plan_us_max={} rescan_covered={} rescan_disk_resident={} rescan_scan_us={}",
        REBUILDS.load(Relaxed),
        PLAN_NS_TOTAL.load(Relaxed) / 1_000,
        PLAN_NS_MAX.load(Relaxed) / 1_000,
        COVERED_TOTAL.load(Relaxed),
        DISK_RESIDENT_TOTAL.load(Relaxed),
        SCAN_NS_TOTAL.load(Relaxed) / 1_000,
    )
}

/// Rebuilds with `seq > after`, oldest first (at most the last `LOG_CAP`).
pub fn rebuilds_after(after: u64) -> Vec<Rebuild> {
    LOG.lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|r| r.seq > after)
        .copied()
        .collect()
}

/// The current, still open epoch (what the cursors re-scanned since the last rebuild).
pub fn open_epoch() -> Epoch {
    Epoch {
        covered_evals: COVERED_EVALS.load(Relaxed),
        cursor_skipped: CURSOR_SKIPPED.load(Relaxed),
        disk_resident: DISK_RESIDENT.load(Relaxed),
        scan_us: SCAN_NS.load(Relaxed) / 1_000,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The counters are process-wide and other tests' fill scans add to them in parallel, so this
    /// checks lower bounds and the log, not exact epoch contents.
    #[test]
    fn a_rebuild_reports_the_epoch_it_ends_and_is_logged() {
        let before = REBUILDS.load(Relaxed);
        record_scan(5, 2, Duration::from_micros(30));
        record_disk_resident(7);
        let r = record_rebuild(Duration::from_micros(1_500), 900, false);
        assert_eq!(r.plan_us, 1_500);
        assert_eq!(r.leaves, 900);
        let after = record_rebuild(Duration::from_micros(10), 900, false);
        let logged = rebuilds_after(before);
        assert!(logged.iter().any(|x| x.seq == r.seq) && logged.iter().any(|x| x.seq == after.seq));
        // Tests run in parallel and other ones rebuild too: whichever rebuild closed the epoch
        // this test recorded into is logged after `before`.
        let up_to_r = logged.iter().filter(|x| x.seq <= r.seq);
        let (covered, resident) = up_to_r.fold((0, 0), |(c, d), x| {
            (c + x.prev.covered_evals, d + x.prev.disk_resident)
        });
        assert!(covered >= 5 && resident >= 7);
    }
}
