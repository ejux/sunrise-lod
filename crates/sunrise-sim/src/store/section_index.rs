use std::ops::RangeInclusive;

use sunrise_core::{
    geometry::{Aabb, Vec3},
    position::SectionPos,
};

use super::{
    barrier::{BarrierActive, StoreBarrier},
    column::{OccupantKey, SlotColumn},
    key::Occupant,
    query::QueryControl,
};
use crate::fast_hash::{FxHashMap, FxHashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SectionSeat {
    pub section: u64,
    pub at: u32,
}

#[inline]
pub const fn pack_section(pos: SectionPos) -> u64 {
    pos.pack() as u64
}

#[inline]
pub const fn unpack_section(packed: u64) -> SectionPos {
    SectionPos::unpack(packed as i64)
}

#[inline]
pub fn section_for_position(pos: Vec3) -> u64 {
    let sx = (pos.x.floor() as i32) >> 4;
    let sy = (pos.y.floor() as i32) >> 4;
    let sz = (pos.z.floor() as i32) >> 4;
    pack_section(SectionPos::new(sx, sy, sz))
}

/// How far an entity's box may reach past its section (vanilla `EntitySectionStorage`'s 2.0 query margin).
pub const MAX_ENTITY_RADIUS: f64 = 2.0;

#[inline]
fn section_coord(v: f64) -> i32 {
    (v.floor() as i32) >> 4
}

/// The section corners covering `bounds`, by the rule `section_for_position` uses.
pub fn section_bounds_for_aabb(bounds: Aabb) -> (SectionPos, SectionPos) {
    section_bounds_for_aabb_inflated(bounds, 0.0)
}

/// The section corners covering `bounds` grown by `radius` on every side.
pub fn section_bounds_for_aabb_inflated(bounds: Aabb, radius: f64) -> (SectionPos, SectionPos) {
    let min = bounds.min_position();
    let max = bounds.max_position();
    (
        SectionPos::new(
            section_coord(min.x - radius),
            section_coord(min.y - radius),
            section_coord(min.z - radius),
        ),
        SectionPos::new(
            section_coord(max.x + radius),
            section_coord(max.y + radius),
            section_coord(max.z + radius),
        ),
    )
}

/// `lo..=hi` in vanilla's packed-key order: non-negative coordinates first, then negative ones.
fn unsigned_order(lo: i32, hi: i32) -> [RangeInclusive<i32>; 2] {
    if lo >= 0 || hi < 0 {
        [lo..=hi, 1..=0]
    } else {
        [0..=hi, lo..=-1]
    }
}

#[derive(Clone, Debug)]
struct SectionBucket<O> {
    entries: Vec<Option<O>>,
    live: usize,
    tombstones: usize,
}

impl<O> Default for SectionBucket<O> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            live: 0,
            tombstones: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SectionIndex<O: Occupant> {
    seats: SlotColumn<SectionSeat>,
    other: FxHashMap<O, SectionSeat>,
    sections: FxHashMap<u64, SectionBucket<O>>,
    dirty_sections: FxHashSet<u64>,
    live: usize,
    tombstones: usize,
}

impl<O: Occupant> Default for SectionIndex<O> {
    fn default() -> Self {
        Self::new()
    }
}

impl<O: Occupant> SectionIndex<O> {
    pub fn new() -> Self {
        Self {
            seats: SlotColumn::new(),
            other: FxHashMap::default(),
            sections: FxHashMap::default(),
            dirty_sections: FxHashSet::default(),
            live: 0,
            tombstones: 0,
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.live
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.live == 0
    }

    #[inline]
    pub fn section_count(&self) -> usize {
        self.sections.len()
    }

    #[inline]
    pub const fn tombstone_count(&self) -> usize {
        self.tombstones
    }

    #[inline]
    pub fn needs_compact(&self) -> bool {
        !self.dirty_sections.is_empty() || self.seats.needs_compact()
    }

    pub fn section_len(&self, section: u64) -> usize {
        self.sections.get(&section).map_or(0, |b| b.live)
    }

    pub fn iter_section(&self, section: u64) -> impl Iterator<Item = O> + '_ {
        self.sections
            .get(&section)
            .into_iter()
            .flat_map(|bucket| bucket.entries.iter().copied().flatten())
    }

    pub fn iter_section_pos(&self, pos: SectionPos) -> impl Iterator<Item = O> + '_ {
        self.iter_section(pack_section(pos))
    }

    pub fn iter_sections_in_box(&self, min: SectionPos, max: SectionPos) -> Vec<O> {
        let mut out = Vec::new();
        for sx in min.x..=max.x {
            for sy in min.y..=max.y {
                for sz in min.z..=max.z {
                    out.extend(self.iter_section(pack_section(SectionPos::new(sx, sy, sz))));
                }
            }
        }
        out
    }

    /// Visits every occupant of the sections in the box in vanilla `forEachAccessibleNonEmptySection` order: x, then z and y by packed key.
    pub fn visit_sections_in_box(
        &self,
        min: SectionPos,
        max: SectionPos,
        mut visit: impl FnMut(O) -> QueryControl,
    ) -> QueryControl {
        if self.live == 0 {
            return QueryControl::Continue;
        }
        for sx in min.x..=max.x {
            for sz in unsigned_order(min.z, max.z).into_iter().flatten() {
                for sy in unsigned_order(min.y, max.y).into_iter().flatten() {
                    let Some(bucket) = self
                        .sections
                        .get(&pack_section(SectionPos::new(sx, sy, sz)))
                    else {
                        continue;
                    };
                    for o in bucket.entries.iter().copied().flatten() {
                        if visit(o) == QueryControl::Stop {
                            return QueryControl::Stop;
                        }
                    }
                }
            }
        }
        QueryControl::Continue
    }

    /// Visits the occupants of every section an entity touching `bounds` can live in.
    pub fn visit_sections_in_aabb(
        &self,
        bounds: Aabb,
        visit: impl FnMut(O) -> QueryControl,
    ) -> QueryControl {
        let (min, max) = section_bounds_for_aabb_inflated(bounds, MAX_ENTITY_RADIUS);
        self.visit_sections_in_box(min, max, visit)
    }
}

impl<O: OccupantKey> SectionIndex<O> {
    #[inline]
    pub fn section_of(&self, o: O) -> Option<SectionSeat> {
        match o.entity_key() {
            Some(key) => self.seats.get(key).copied(),
            None => self.other.get(&o).copied(),
        }
    }

    fn set_seat(&mut self, o: O, seat: SectionSeat) {
        match o.entity_key() {
            Some(key) => {
                self.seats.insert(key, seat);
            }
            None => {
                self.other.insert(o, seat);
            }
        }
    }

    fn take_seat(&mut self, o: O) -> Option<SectionSeat> {
        match o.entity_key() {
            Some(key) => self.seats.remove(key),
            None => self.other.remove(&o),
        }
    }

    pub fn insert(&mut self, o: O, section: u64) -> SectionSeat {
        if let Some(existing) = self.section_of(o) {
            if existing.section == section {
                return existing;
            }
            return self.move_section(o, section).map_or(existing, |(_, to)| to);
        }
        let bucket = self.sections.entry(section).or_default();
        let at = u32::try_from(bucket.entries.len()).expect("section entry index overflow");
        bucket.entries.push(Some(o));
        bucket.live += 1;
        self.live += 1;
        let seat = SectionSeat { section, at };
        self.set_seat(o, seat);
        seat
    }

    pub fn remove(&mut self, o: O, _barrier: &StoreBarrier) -> Option<SectionSeat> {
        let seat = self.take_seat(o)?;
        self.tombstone_slot(seat);
        Some(seat)
    }

    pub fn move_section(&mut self, o: O, to_section: u64) -> Option<(SectionSeat, SectionSeat)> {
        let from = self.section_of(o)?;
        if from.section == to_section {
            return None;
        }
        self.tombstone_slot(from);
        let to_bucket = self.sections.entry(to_section).or_default();
        let at = u32::try_from(to_bucket.entries.len()).expect("section entry index overflow");
        to_bucket.entries.push(Some(o));
        to_bucket.live += 1;
        self.live += 1;
        let to = SectionSeat {
            section: to_section,
            at,
        };
        self.set_seat(o, to);
        Some((from, to))
    }

    pub fn undo_insert(&mut self, o: O, seat: SectionSeat) {
        self.take_seat(o);
        self.revoke_appended_slot(seat);
    }

    pub fn undo_remove(&mut self, o: O, seat: SectionSeat) {
        self.restore_tombstone_slot(o, seat);
        self.set_seat(o, seat);
    }

    pub fn undo_move(&mut self, o: O, from: SectionSeat, to: SectionSeat) {
        self.revoke_appended_slot(to);
        self.restore_tombstone_slot(o, from);
        self.set_seat(o, from);
    }

    pub fn compact(&mut self, barrier: &StoreBarrier) -> Result<usize, BarrierActive> {
        barrier.check_compact()?;
        if !self.needs_compact() {
            return Ok(0);
        }
        let mut reclaimed = 0;
        if !self.dirty_sections.is_empty() {
            let dirty: Vec<u64> = self.dirty_sections.drain().collect();
            for section in dirty {
                let mut updates = Vec::new();
                let remove_empty = match self.sections.get_mut(&section) {
                    Some(bucket) if bucket.live == 0 => {
                        reclaimed += bucket.tombstones;
                        self.tombstones -= bucket.tombstones;
                        true
                    }
                    Some(bucket) if bucket.tombstones > 0 => {
                        let mut write = 0usize;
                        for read in 0..bucket.entries.len() {
                            if let Some(occ) = bucket.entries[read] {
                                if write != read {
                                    bucket.entries[write] = Some(occ);
                                    updates.push((occ, write as u32));
                                }
                                write += 1;
                            }
                        }
                        let dropped = bucket.entries.len() - write;
                        bucket.entries.truncate(write);
                        reclaimed += dropped;
                        self.tombstones -= bucket.tombstones;
                        bucket.tombstones = 0;
                        false
                    }
                    _ => false,
                };
                if remove_empty {
                    self.sections.remove(&section);
                } else {
                    for (occ, new_at) in updates {
                        self.set_seat(
                            occ,
                            SectionSeat {
                                section,
                                at: new_at,
                            },
                        );
                    }
                }
            }
        }
        self.seats.compact(barrier)?;
        Ok(reclaimed)
    }

    fn tombstone_slot(&mut self, seat: SectionSeat) {
        if let Some(bucket) = self.sections.get_mut(&seat.section)
            && let Some(slot) = bucket.entries.get_mut(seat.at as usize)
            && slot.take().is_some()
        {
            bucket.live -= 1;
            bucket.tombstones += 1;
            self.live -= 1;
            self.tombstones += 1;
            self.dirty_sections.insert(seat.section);
        }
    }

    fn revoke_appended_slot(&mut self, seat: SectionSeat) {
        if let Some(bucket) = self.sections.get_mut(&seat.section) {
            let idx = seat.at as usize;
            if idx + 1 == bucket.entries.len() {
                if bucket.entries.pop().flatten().is_some() {
                    bucket.live -= 1;
                    self.live -= 1;
                }
                if bucket.live == 0 {
                    self.dirty_sections.insert(seat.section);
                }
            } else if let Some(slot) = bucket.entries.get_mut(idx)
                && slot.take().is_some()
            {
                bucket.live -= 1;
                bucket.tombstones += 1;
                self.live -= 1;
                self.tombstones += 1;
                self.dirty_sections.insert(seat.section);
            }
        }
    }

    fn restore_tombstone_slot(&mut self, o: O, seat: SectionSeat) {
        let bucket = self.sections.entry(seat.section).or_default();
        let idx = seat.at as usize;
        debug_assert!(idx < bucket.entries.len() && bucket.entries[idx].is_none());
        if idx < bucket.entries.len() && bucket.entries[idx].is_none() {
            bucket.entries[idx] = Some(o);
            bucket.live += 1;
            bucket.tombstones -= 1;
            self.live += 1;
            self.tombstones -= 1;
        }
    }
}
