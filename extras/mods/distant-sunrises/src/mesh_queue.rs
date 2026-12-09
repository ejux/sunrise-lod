//! Sections waiting to mesh, as a bucket queue (docs/ds-fill-recon.md, fixes 1 and "cancel/dedup").
//!
//! Two classes, each an array of FIFO buckets:
//! - **Near**: detail 0, bucket = 64-block distance ring, nearest first.
//! - **Horizon**: detail >= 1, bucket = (detail, ring), coarsest first, then nearest. The coarsest
//!   sections cover the most ground per mesh, so the far horizon paints first.
//!
//! [`MeshQueue::pop`] serves the classes by a fixed share (see [`HORIZON_SHARE`]): neither class
//! can starve the other, and a slot the other class can't use isn't wasted.
//!
//! Costs (n = queued sections, k = popped this call, B = buckets, a constant):
//! - push: O(1). A section already queued is coalesced through the `queued` set.
//! - pop: O(1) amortised per item. Each class keeps a cursor at its lowest non-empty bucket. The
//!   cursor only moves backwards on a push into a lower bucket, so the empty buckets skipped
//!   between moves are paid for by those pushes, plus at most B per camera move.
//! - Camera movement: nothing happens on move. Each entry remembers the ring it was queued under.
//!   On pop the ring is recomputed, and if it changed the entry is re-bucketed: O(1), at most once
//!   per entry per move. The order is approximate: an entry whose ring shrank is found only when
//!   the cursor reaches its old bucket, so it can be served up to (camera movement since it was
//!   queued) / 64 rings late. The queue drains in seconds, so that is a ring or two in flight.
//! - Cancel: `keep` is checked at pop, and a rejected entry is dropped: O(1), no scan.
//! - len / contains: O(1).

use std::collections::{HashSet, VecDeque};

use crate::octree::OctreeSectionPos;

/// Width of a distance ring, in blocks.
const RING: f64 = 64.0;
/// Rings beyond this share the last bucket (16,384 blocks; the far radius tops out at 4,096).
const RINGS: usize = 256;
/// Horizon detail levels: 1..=4.
const COARSE_LEVELS: usize = crate::octree::MAX_OCTREE_DETAIL as usize;

/// Out of every `HORIZON_SHARE.1` pops, at least `HORIZON_SHARE.0` go to the horizon class when it
/// has work. The near class gets the rest.
pub(crate) const HORIZON_SHARE: (usize, usize) = (1, 4);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Near = 0,
    Horizon = 1,
}

fn class_of(pos: OctreeSectionPos) -> Class {
    if pos.detail == 0 {
        Class::Near
    } else {
        Class::Horizon
    }
}

fn ring_of(pos: OctreeSectionPos, camera: [f64; 3]) -> usize {
    let d = crate::kept::horizontal_min_dist_sq(pos, camera[0], camera[2]).sqrt();
    ((d / RING) as usize).min(RINGS - 1)
}

fn bucket_of(pos: OctreeSectionPos, ring: usize) -> usize {
    match class_of(pos) {
        Class::Near => ring,
        // Coarsest first: detail 4 gets buckets 0..RINGS, detail 1 gets the last block.
        Class::Horizon => {
            let coarse_rank = COARSE_LEVELS - (pos.detail as usize).min(COARSE_LEVELS);
            coarse_rank * RINGS + ring
        }
    }
}

struct Lane {
    buckets: Vec<VecDeque<(OctreeSectionPos, u16)>>,
    /// No bucket below this index holds an entry.
    lowest: usize,
    len: usize,
}

impl Lane {
    fn new(buckets: usize) -> Self {
        Self {
            buckets: (0..buckets).map(|_| VecDeque::new()).collect(),
            lowest: buckets,
            len: 0,
        }
    }

    fn push(&mut self, bucket: usize, pos: OctreeSectionPos, ring: usize) {
        self.buckets[bucket].push_back((pos, ring as u16));
        self.lowest = self.lowest.min(bucket);
        self.len += 1;
    }

    fn pop_front(&mut self) -> Option<(OctreeSectionPos, u16)> {
        while self.lowest < self.buckets.len() {
            if let Some(e) = self.buckets[self.lowest].pop_front() {
                self.len -= 1;
                return Some(e);
            }
            self.lowest += 1;
        }
        None
    }

    fn clear(&mut self) {
        for b in &mut self.buckets {
            b.clear();
        }
        self.lowest = self.buckets.len();
        self.len = 0;
    }
}

pub(crate) struct MeshQueue {
    lanes: [Lane; 2],
    queued: HashSet<OctreeSectionPos>,
    /// Pops served since the share counter last reset, per class.
    served: [usize; 2],
    camera: [f64; 3],
}

impl Default for MeshQueue {
    fn default() -> Self {
        Self {
            lanes: [Lane::new(RINGS), Lane::new(RINGS * COARSE_LEVELS)],
            queued: HashSet::new(),
            served: [0; 2],
            camera: [0.0, 64.0, 0.0],
        }
    }
}

impl std::fmt::Debug for MeshQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MeshQueue")
            .field("near", &self.lanes[0].len)
            .field("horizon", &self.lanes[1].len)
            .finish()
    }
}

impl MeshQueue {
    pub(crate) fn len(&self) -> usize {
        self.queued.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.queued.is_empty()
    }

    pub(crate) fn contains(&self, pos: &OctreeSectionPos) -> bool {
        self.queued.contains(pos)
    }

    #[cfg(test)]
    pub(crate) fn positions(&self) -> HashSet<OctreeSectionPos> {
        self.queued.clone()
    }

    pub(crate) fn clear(&mut self) {
        for lane in &mut self.lanes {
            lane.clear();
        }
        self.queued.clear();
    }

    /// Sets the camera used for keys of later pushes and re-keys at pop. O(1): nothing is moved.
    pub(crate) fn set_camera(&mut self, camera: [f64; 3]) {
        self.camera = camera;
    }

    /// Queues `pos` unless it is already queued. Returns whether it was added.
    pub(crate) fn push(&mut self, pos: OctreeSectionPos) -> bool {
        if !self.queued.insert(pos) {
            return false;
        }
        let ring = ring_of(pos, self.camera);
        self.lanes[class_of(pos) as usize].push(bucket_of(pos, ring), pos, ring);
        true
    }

    /// Pops the next entry of one class, re-keying stale entries and dropping the ones `keep`
    /// rejects (they are counted in `dropped`).
    fn pop_class(
        &mut self,
        class: usize,
        keep: &mut impl FnMut(OctreeSectionPos) -> bool,
        dropped: &mut usize,
    ) -> Option<OctreeSectionPos> {
        loop {
            let (pos, ring) = self.lanes[class].pop_front()?;
            if !keep(pos) {
                self.queued.remove(&pos);
                *dropped += 1;
                continue;
            }
            let now = ring_of(pos, self.camera);
            if now != ring as usize {
                self.lanes[class].push(bucket_of(pos, now), pos, now);
                continue;
            }
            self.queued.remove(&pos);
            return Some(pos);
        }
    }

    /// Pops the next section to mesh, honouring the class share. `keep` decides whether an entry
    /// is still wanted (lazy cancel); rejected entries are dropped and counted in `dropped`.
    pub(crate) fn pop(
        &mut self,
        mut keep: impl FnMut(OctreeSectionPos) -> bool,
        dropped: &mut usize,
    ) -> Option<OctreeSectionPos> {
        let (h_min, period) = HORIZON_SHARE;
        if self.served[0] + self.served[1] >= period {
            self.served = [0; 2];
        }
        // The horizon is owed a turn when it has had fewer than its share so far this period
        // and the remaining slots can only just cover it.
        let left = period - (self.served[0] + self.served[1]);
        let owed = h_min.saturating_sub(self.served[1]);
        let order = if owed > 0 && left <= owed {
            [1, 0]
        } else {
            [0, 1]
        };
        for class in order {
            if let Some(pos) = self.pop_class(class, &mut keep, dropped) {
                self.served[class] += 1;
                return Some(pos);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pos(detail: u8, x: i32, z: i32) -> OctreeSectionPos {
        OctreeSectionPos { detail, x, y: 0, z }
    }

    fn drain(q: &mut MeshQueue) -> Vec<OctreeSectionPos> {
        let mut d = 0;
        std::iter::from_fn(|| q.pop(|_| true, &mut d)).collect()
    }

    #[test]
    fn near_is_nearest_first_and_horizon_coarsest_first() {
        let mut q = MeshQueue::default();
        q.set_camera([0.0, 64.0, 0.0]);
        let far0 = pos(0, 20, 0);
        let near0 = pos(0, 1, 0);
        let d1 = pos(1, 1, 0);
        let d4 = pos(4, 3, 0);
        for p in [far0, near0, d1, d4] {
            assert!(q.push(p));
        }
        assert!(!q.push(near0), "a queued section coalesces");
        assert_eq!(q.len(), 4);
        let order = drain(&mut q);
        let near: Vec<_> = order.iter().filter(|p| p.detail == 0).copied().collect();
        let horizon: Vec<_> = order.iter().filter(|p| p.detail > 0).copied().collect();
        assert_eq!(near, vec![near0, far0]);
        assert_eq!(horizon, vec![d4, d1]);
        assert!(q.is_empty());
    }

    #[test]
    fn horizon_gets_its_share_under_a_full_near_lane() {
        let mut q = MeshQueue::default();
        for x in 0..100 {
            q.push(pos(0, x, 0));
        }
        for x in 0..100 {
            q.push(pos(3, x, 0));
        }
        let mut d = 0;
        let first: Vec<_> = (0..40).map(|_| q.pop(|_| true, &mut d).unwrap()).collect();
        let horizon = first.iter().filter(|p| p.detail > 0).count();
        assert_eq!(horizon, 40 * HORIZON_SHARE.0 / HORIZON_SHARE.1);
        // An empty class gives its slots away.
        let mut q = MeshQueue::default();
        for x in 0..10 {
            q.push(pos(2, x, 0));
        }
        assert_eq!(drain(&mut q).len(), 10);
    }

    #[test]
    fn camera_moves_rekey_lazily_and_cancel_drops_at_pop() {
        let mut q = MeshQueue::default();
        q.set_camera([0.0, 64.0, 0.0]);
        let a = pos(0, 0, 0); // ring 0 when queued
        let b = pos(0, 40, 0); // 1,280 blocks away
        q.push(a);
        // Move next to b, then queue b: a's stored ring 0 is stale and is re-keyed at pop.
        q.set_camera([40.0 * 32.0 + 16.0, 64.0, 16.0]);
        q.push(b);
        assert_eq!(drain(&mut q), vec![b, a]);

        q.push(a);
        q.push(b);
        let mut dropped = 0;
        let got: Vec<_> = std::iter::from_fn(|| q.pop(|p| p != a, &mut dropped)).collect();
        assert_eq!((got, dropped), (vec![b], 1));
        assert!(!q.contains(&a));
        assert!(q.push(a), "a dropped section can be queued again");
    }
}
