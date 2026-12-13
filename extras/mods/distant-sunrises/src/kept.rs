//! Bounded retention cache for octree sections that leave the active render distance.
//!
//! When the player flies away from an area, non-dirty sections beyond the eviction radius are
//! compressed to RLE (`RleSection`) and held here instead of staying resident in the GPU arena
//! or being discarded. If the player returns within the retention window, sections are restored
//! coarsest detail level first so the horizon fills in before fine detail, without re-generating
//! or hitting disk.
//!
//! Bounded in both time (`KEPT_FOR`) and memory (`KEPT_BYTES`, scaled by render distance). When
//! over budget, the finest and oldest sections are evicted first so coarse terrain stays longest.

use crate::octree::{MAX_OCTREE_DETAIL, OctreeSection, OctreeSectionPos, RleSection, Run, Voxel};
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Retention window for sections that leave the active view.
pub const KEPT_FOR: Duration = Duration::from_secs(600);

/// Upper memory budget for kept RLE sections at maximum render distance (512 MiB, matching the
/// old engine LOD's `KEPT_BYTES` in `a6b0aee30304:crates/sunrise-client-render/src/lod/kept.rs:21`).
pub const KEPT_BYTES: usize = 512 << 20;

/// Reference render distance (chunks) at which the full `KEPT_BYTES` budget applies.
const FULL_BUDGET_RD_CHUNKS: usize = 512;

/// Minimum budget floor (16 MiB) so small render distances still cache a useful return ring.
const MIN_BUDGET_BYTES: usize = 16 << 20;

struct KeptEntry {
    rle: RleSection,
    complete: bool,
    kept_at: Instant,
    bytes: usize,
}

pub struct KeptSections {
    entries: HashMap<OctreeSectionPos, KeptEntry>,
    bytes: usize,
    budget: usize,
    retention: Duration,
    last_trimmed: Instant,
    /// The last bring-back scan found nothing in range: its camera, radii and how far the
    /// camera can move before an entry could come within its radius. Dropped when an entry is
    /// kept.
    idle: Option<(f64, f64, [f64; 5], f64)>,
}

impl Default for KeptSections {
    fn default() -> Self {
        Self::new(KEPT_FOR, KEPT_BYTES)
    }
}

impl KeptSections {
    pub fn new(retention: Duration, budget: usize) -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            budget,
            retention,
            last_trimmed: Instant::now(),
            idle: None,
        }
    }

    /// Scale the memory budget linearly with the configured render distance (clamped to
    /// `MIN_BUDGET_BYTES..=KEPT_BYTES`). At far 128 this yields 128 MiB of RLE-compressed octree
    /// sections — 40% of the old LOD's formula budget (`(512 MiB / 4,700) * 2,937 = 319.9 MiB` in
    /// `a6b0aee30304:crates/sunrise-client-render/src/lod/kept.rs:21,25,57`, which measured
    /// 297.7 MB at +1000). Whether 128 MiB covers the full 1,000-block out-and-back is verified by
    /// the kept size at +1000 in the benchmark.
    pub fn fit_to_render_distance(&mut self, rd_chunks: u32) {
        let rd = (rd_chunks as usize).clamp(16, FULL_BUDGET_RD_CHUNKS);
        let scaled = KEPT_BYTES.saturating_mul(rd) / FULL_BUDGET_RD_CHUNKS;
        self.budget = scaled.clamp(MIN_BUDGET_BYTES, KEPT_BYTES);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn contains(&self, pos: &OctreeSectionPos) -> bool {
        self.entries.contains_key(pos)
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
        self.idle = None;
    }

    /// Compress `section` to RLE and store it in the retention cache.
    pub fn keep(&mut self, section: &OctreeSection, complete: bool) {
        let rle = section.to_rle();
        let bytes = std::mem::size_of::<KeptEntry>()
            + rle.palette.len() * std::mem::size_of::<Voxel>()
            + rle.runs.len() * std::mem::size_of::<Run>();
        let pos = rle.pos;
        self.idle = None;
        let entry = KeptEntry {
            rle,
            complete,
            kept_at: Instant::now(),
            bytes,
        };
        self.bytes = self.bytes.saturating_add(bytes);
        if let Some(old) = self.entries.insert(pos, entry) {
            self.bytes = self.bytes.saturating_sub(old.bytes);
        }
    }

    /// Remove and decode a single kept section.
    pub fn take(&mut self, pos: &OctreeSectionPos) -> Option<(OctreeSection, bool)> {
        let entry = self.entries.remove(pos)?;
        self.bytes = self.bytes.saturating_sub(entry.bytes);
        let section = OctreeSection::from_rle(&entry.rle).ok()?;
        Some((section, entry.complete))
    }

    /// True when a periodic trim is due (every 60 s while non-empty).
    pub fn over_budget(&self) -> bool {
        self.bytes > self.budget
    }

    pub fn trim_due(&self) -> bool {
        !self.entries.is_empty() && self.last_trimmed.elapsed() >= Duration::from_secs(60)
    }

    /// Drop expired entries, then evict finest-detail and oldest entries until within `budget`.
    pub fn trim(&mut self) {
        self.last_trimmed = Instant::now();
        let retention = self.retention;
        let bytes = &mut self.bytes;
        self.entries.retain(|_, entry| {
            let keep = entry.kept_at.elapsed() < retention;
            if !keep {
                *bytes = bytes.saturating_sub(entry.bytes);
            }
            keep
        });
        if self.bytes <= self.budget {
            return;
        }
        let mut order: Vec<(u8, Instant, OctreeSectionPos)> = self
            .entries
            .iter()
            .map(|(&pos, entry)| (pos.detail, entry.kept_at, pos))
            .collect();
        order
            .sort_unstable_by_key(|&(detail, kept_at, pos)| (detail, kept_at, pos.x, pos.y, pos.z));
        for (_, _, pos) in order {
            if self.bytes <= self.budget {
                break;
            }
            if let Some(removed) = self.entries.remove(&pos) {
                self.bytes = self.bytes.saturating_sub(removed.bytes);
            }
        }
    }

    /// Take up to `limit` kept sections that are back within their detail level's active radius
    /// `max_dist_blocks[detail]` of `(cam_x, cam_z)`, ordered **coarsest detail level first**
    /// (`MAX_OCTREE_DETAIL` down to `0`) and nearest first within each level.
    ///
    /// Intentionally returns one detail level per call so the coarsest horizon level meshes and
    /// uploads before finer levels return (matching the old engine LOD's `Lod::bring_back`).
    pub fn take_coarsest_in_range(
        &mut self,
        cam_x: f64,
        cam_z: f64,
        max_dist_blocks: [f64; 5],
        limit: usize,
    ) -> Vec<(OctreeSection, bool)> {
        if self.entries.is_empty() || limit == 0 {
            return Vec::new();
        }
        // No entry was in range at the last scan, and none can be yet (`horizontal_min_dist`
        // moves at most as far as the camera does): skip the scan of every entry.
        if let Some((x, z, dists, margin)) = self.idle
            && dists == max_dist_blocks
            && ((cam_x - x).powi(2) + (cam_z - z).powi(2)).sqrt() < margin
        {
            return Vec::new();
        }
        let max_sq = max_dist_blocks.map(|d| d * d);
        let mut margin = f64::INFINITY;
        // Find the coarsest detail level that currently has at least one in-range kept section.
        let mut best_detail: Option<u8> = None;
        let mut candidates: Vec<(OctreeSectionPos, f64)> = Vec::new();
        for &pos in self.entries.keys() {
            let detail = pos.detail.min(MAX_OCTREE_DETAIL);
            let d_sq = horizontal_min_dist_sq(pos, cam_x, cam_z);
            if d_sq > max_sq[detail as usize] {
                margin = margin.min(d_sq.sqrt() - max_dist_blocks[detail as usize]);
                continue;
            }
            match best_detail {
                Some(best) if detail < best => continue,
                Some(best) if detail > best => {
                    best_detail = Some(detail);
                    candidates.clear();
                    candidates.push((pos, d_sq));
                }
                _ => {
                    best_detail = Some(detail);
                    candidates.push((pos, d_sq));
                }
            }
        }
        if candidates.is_empty() {
            self.idle = Some((cam_x, cam_z, max_dist_blocks, margin));
            return Vec::new();
        }
        self.idle = None;
        // Nearest first; a column's stacked sections tie on distance, so ties go by position
        // (map order is per process and would change which rows come back first).
        candidates.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        candidates.truncate(limit);
        let mut out = Vec::with_capacity(candidates.len());
        for (pos, _) in candidates {
            if let Some(restored) = self.take(&pos) {
                out.push(restored);
            }
        }
        out
    }
}

/// Minimum squared horizontal distance from `(cam_x, cam_z)` to an octree section's footprint.
pub(crate) fn horizontal_min_dist_sq(pos: OctreeSectionPos, cam_x: f64, cam_z: f64) -> f64 {
    let span = (crate::octree::SECTION_EDGE << pos.detail) as f64;
    let min_x = f64::from(pos.x) * span;
    let min_z = f64::from(pos.z) * span;
    let dx = (min_x - cam_x).max(0.0).max(cam_x - (min_x + span));
    let dz = (min_z - cam_z).max(0.0).max(cam_z - (min_z + span));
    dx * dx + dz * dz
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled_section(detail: u8, x: i32, y: i32, z: i32, block_id: u32) -> OctreeSection {
        let mut s = OctreeSection::new(OctreeSectionPos::new(detail, x, y, z));
        s.set(0, 0, 0, Voxel::new(block_id, 1, 15, 0));
        s.set(1, 0, 0, Voxel::new(block_id + 1, 1, 15, 0));
        s
    }

    #[test]
    fn keep_and_take_roundtrips_section_and_completion() {
        let mut kept = KeptSections::new(KEPT_FOR, KEPT_BYTES);
        let pos = OctreeSectionPos::new(1, 2, 0, -3);
        let sec = filled_section(1, 2, 0, -3, 7);
        kept.keep(&sec, true);
        assert_eq!(kept.len(), 1);
        assert!(kept.bytes() > 0);
        let (restored, complete) = kept.take(&pos).expect("kept section must restore");
        assert!(complete);
        assert_eq!(restored.get(0, 0, 0), sec.get(0, 0, 0));
        assert_eq!(restored.get(1, 0, 0), sec.get(1, 0, 0));
        assert!(kept.is_empty());
        assert_eq!(kept.bytes(), 0);
    }

    #[test]
    fn trim_evicts_finest_detail_first_and_expires_old_entries() {
        let mut kept = KeptSections::new(KEPT_FOR, usize::MAX);
        let coarse = filled_section(3, 0, 0, 0, 1);
        let mid = filled_section(1, 0, 0, 0, 2);
        let fine = filled_section(0, 0, 0, 0, 3);
        kept.keep(&coarse, true);
        let one_bytes = kept.bytes();
        kept.keep(&fine, true);
        kept.keep(&mid, true);
        // Budget fits two entries: detail 0 must be evicted while detail 1 and 3 remain.
        kept.budget = one_bytes * 2;
        kept.trim();
        assert!(kept.contains(&coarse.pos));
        assert!(kept.contains(&mid.pos));
        assert!(!kept.contains(&fine.pos));

        kept.retention = Duration::ZERO;
        kept.trim();
        assert!(kept.is_empty());
        assert_eq!(kept.bytes(), 0);
    }

    #[test]
    fn take_coarsest_in_range_returns_coarsest_level_before_finer() {
        let mut kept = KeptSections::new(KEPT_FOR, KEPT_BYTES);
        let d0 = filled_section(0, 0, 0, 0, 1);
        let d2 = filled_section(2, 0, 0, 0, 2);
        let d4 = filled_section(4, 0, 0, 0, 3);
        let far = filled_section(4, 100, 0, 0, 4);
        kept.keep(&d0, true);
        kept.keep(&d2, true);
        kept.keep(&d4, true);
        kept.keep(&far, true);

        let batch1 = kept.take_coarsest_in_range(0.0, 0.0, [1024.0; 5], 8);
        assert_eq!(batch1.len(), 1);
        assert_eq!(batch1[0].0.pos, d4.pos);

        let batch2 = kept.take_coarsest_in_range(0.0, 0.0, [1024.0; 5], 8);
        assert_eq!(batch2.len(), 1);
        assert_eq!(batch2[0].0.pos, d2.pos);

        let batch3 = kept.take_coarsest_in_range(0.0, 0.0, [1024.0; 5], 8);
        assert_eq!(batch3.len(), 1);
        assert_eq!(batch3[0].0.pos, d0.pos);

        // The out-of-range section stays in `kept`.
        assert!(
            kept.take_coarsest_in_range(0.0, 0.0, [1024.0; 5], 8)
                .is_empty()
        );
        assert!(kept.contains(&far.pos));
    }

    #[test]
    fn an_idle_scan_is_skipped_only_while_nothing_can_be_in_range() {
        let mut kept = KeptSections::new(KEPT_FOR, KEPT_BYTES);
        // Detail 0 at x 320..352: 320 blocks from the origin, radius 300.
        let far = filled_section(0, 10, 0, 0, 1);
        kept.keep(&far, true);
        assert!(kept.take_coarsest_in_range(0.0, 0.0, [300.0; 5], 8).is_empty());
        assert_eq!(kept.idle.map(|i| i.3), Some(20.0));
        // Within the margin nothing can have come in range.
        assert!(kept.take_coarsest_in_range(19.0, 0.0, [300.0; 5], 8).is_empty());
        // Past it the scan runs again and finds it.
        let back = kept.take_coarsest_in_range(21.0, 0.0, [300.0; 5], 8);
        assert_eq!(back.len(), 1);
        // A newly kept entry ends the idle state, wherever the camera is.
        kept.keep(&far, true);
        assert!(kept.take_coarsest_in_range(0.0, 0.0, [300.0; 5], 8).is_empty());
        let near = filled_section(0, 1, 0, 0, 2);
        kept.keep(&near, true);
        let back = kept.take_coarsest_in_range(0.0, 0.0, [300.0; 5], 8);
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].0.pos, near.pos);
        // Other radii scan again.
        assert_eq!(kept.take_coarsest_in_range(0.0, 0.0, [400.0; 5], 8).len(), 1);
    }
}
