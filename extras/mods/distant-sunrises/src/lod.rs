//! Distant Sunrises multi-detail-level LOD section store and quadtree selector.

use crate::config::{DEFAULT_MAX_EXTRA_SPANS, DhConfig};
use std::collections::{HashMap, HashSet};

/// Width/depth in cells of one LOD section (`64 x 64`, matching DH `FullDataSourceV2.WIDTH`).
pub const SECTION_SIZE: usize = 64;
pub const SECTION_CELLS: usize = SECTION_SIZE * SECTION_SIZE;
/// Up to `d6` (`64 << 6 = 4096` blocks per section), covering render distances past 512 chunks.
pub const MAX_DETAIL: u8 = 6;

/// Sentinel Y value indicating no solid or fluid block in a column.
pub const EMPTY_Y: i16 = i16::MIN;

/// Provenance priority for an LOD column: finer/authoritative sources never get overwritten by
/// coarser generator estimates.
pub const SOURCE_EMPTY: u8 = 0;
pub const SOURCE_DISTANT_SURFACE: u8 = 1;
pub const SOURCE_LOADED_CHUNK: u8 = 2;
/// A server's BlueMap web map (`bluemap`): below every other source, so it only fills cells
/// nothing real or generated reached. A new number (not renumbering the others, which are
/// saved), placed by [`source_rank`].
pub const SOURCE_BLUEMAP: u8 = 3;

/// Priority of a column source: a lower rank never overwrites a higher one.
pub const fn source_rank(source: u8) -> u8 {
    match source {
        SOURCE_EMPTY => 0,
        SOURCE_BLUEMAP => 1,
        SOURCE_DISTANT_SURFACE => 2,
        _ => 3,
    }
}

/// Unique key for one `64 x 64` cell section at a given detail level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SectionPos {
    pub detail: u8,
    pub x: i32,
    pub z: i32,
}

impl SectionPos {
    pub const fn new(detail: u8, x: i32, z: i32) -> Self {
        Self { detail, x, z }
    }

    /// Block width of a single cell at this detail level (`1 << detail`).
    pub const fn cell_size(self) -> i32 {
        1 << self.detail
    }

    /// Block span of the entire 64-cell section (`64 << detail`).
    pub const fn block_span(self) -> i32 {
        (SECTION_SIZE as i32) << self.detail
    }

    /// World block `(x, z)` of cell `(0, 0)`.
    pub const fn block_origin(self) -> (i32, i32) {
        let span = self.block_span();
        (self.x * span, self.z * span)
    }

    /// World center `(x, z)` in blocks.
    pub fn block_center(self) -> (f64, f64) {
        let (ox, oz) = self.block_origin();
        let half = (self.block_span() as f64) * 0.5;
        (ox as f64 + half, oz as f64 + half)
    }

    /// Section containing world block `(bx, bz)` at `detail`.
    pub const fn from_block(detail: u8, bx: i32, bz: i32) -> Self {
        let shift = 6 + detail as u32;
        Self {
            detail,
            x: bx >> shift,
            z: bz >> shift,
        }
    }

    /// Local cell coordinates `(cx, cz)` in `0..64` for world block `(bx, bz)`.
    pub const fn local_cell(self, bx: i32, bz: i32) -> (usize, usize) {
        let (ox, oz) = self.block_origin();
        let cx = ((bx - ox) >> self.detail) as usize;
        let cz = ((bz - oz) >> self.detail) as usize;
        (cx, cz)
    }

    /// Parent section at `detail + 1`.
    pub const fn parent(self) -> Option<Self> {
        if self.detail >= MAX_DETAIL {
            None
        } else {
            Some(Self {
                detail: self.detail + 1,
                x: self.x >> 1,
                z: self.z >> 1,
            })
        }
    }

    /// Four children at `detail - 1`.
    pub const fn children(self) -> Option<[Self; 4]> {
        if self.detail == 0 {
            return None;
        }
        let d = self.detail - 1;
        let bx = self.x << 1;
        let bz = self.z << 1;
        Some([
            Self::new(d, bx, bz),
            Self::new(d, bx + 1, bz),
            Self::new(d, bx, bz + 1),
            Self::new(d, bx + 1, bz + 1),
        ])
    }

    /// Horizontal distance from camera `(cam_x, cam_z)` to the nearest point on this section's
    /// horizontal footprint.
    pub fn min_horizontal_distance(self, cam_x: f64, cam_z: f64) -> f64 {
        let (ox, oz) = self.block_origin();
        let span = self.block_span() as f64;
        let min_x = ox as f64;
        let max_x = min_x + span;
        let min_z = oz as f64;
        let max_z = min_z + span;
        let dx = if cam_x < min_x {
            min_x - cam_x
        } else if cam_x > max_x {
            cam_x - max_x
        } else {
            0.0
        };
        let dz = if cam_z < min_z {
            min_z - cam_z
        } else if cam_z > max_z {
            cam_z - max_z
        } else {
            0.0
        };
        (dx * dx + dz * dz).sqrt()
    }
}

/// Compact 16-byte representation of one LOD column (solid terrain + optional translucent fluid).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LodColumn {
    /// Highest solid block top Y (`EMPTY_Y` when unpopulated).
    pub solid_top_y: i16,
    /// Skirt bottom Y for cliffs/void edges.
    pub solid_bottom_y: i16,
    /// Solid RGB + packed light byte (`(sky_light << 4) | block_light`).
    pub solid_rgba: [u8; 4],
    /// Top Y of translucent fluid (water) above the solid floor (`EMPTY_Y` when dry).
    pub fluid_top_y: i16,
    /// Fluid RGB + packed light byte.
    pub fluid_rgba: [u8; 4],
    /// `SOURCE_EMPTY`, `SOURCE_BLUEMAP`, `SOURCE_DISTANT_SURFACE`, or `SOURCE_LOADED_CHUNK`
    /// (ordered by [`source_rank`]).
    pub source: u8,
    /// Iris / Distant Sunrises 4-bit material ID (`DH_BLOCK_*`, `0..=15`) for solid terrain.
    pub material_id: u8,
}

impl Default for LodColumn {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl LodColumn {
    pub const EMPTY: Self = Self {
        solid_top_y: EMPTY_Y,
        solid_bottom_y: EMPTY_Y,
        solid_rgba: [0, 0, 0, 0xF0],
        fluid_top_y: EMPTY_Y,
        fluid_rgba: [0, 0, 0, 0xF0],
        source: SOURCE_EMPTY,
        material_id: 0,
    };

    pub const fn is_empty(self) -> bool {
        self.solid_top_y == EMPTY_Y && self.fluid_top_y == EMPTY_Y
    }

    pub const fn has_solid(self) -> bool {
        self.solid_top_y != EMPTY_Y
    }

    pub const fn has_fluid(self) -> bool {
        self.fluid_top_y != EMPTY_Y
    }

    pub const fn pack_light(sky: u8, block: u8) -> u8 {
        ((sky & 0x0F) << 4) | (block & 0x0F)
    }

    pub const fn sky_light(rgba: [u8; 4]) -> u8 {
        (rgba[3] >> 4) & 0x0F
    }

    pub const fn block_light(rgba: [u8; 4]) -> u8 {
        rgba[3] & 0x0F
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_solid_and_fluid(
        solid_top_y: i32,
        solid_bottom_y: i32,
        solid_rgb: [u8; 3],
        fluid_top_y: Option<i32>,
        fluid_rgb: [u8; 3],
        sky_light: u8,
        block_light: u8,
        source: u8,
    ) -> Self {
        let light = Self::pack_light(sky_light, block_light);
        let solid_top = solid_top_y.clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16;
        let solid_bot = solid_bottom_y.clamp(i16::MIN as i32 + 1, solid_top as i32) as i16;
        let fluid_top = match fluid_top_y {
            Some(fy) if fy > solid_top_y => fy.clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16,
            _ => EMPTY_Y,
        };
        Self {
            solid_top_y: solid_top,
            solid_bottom_y: solid_bot,
            solid_rgba: [solid_rgb[0], solid_rgb[1], solid_rgb[2], light],
            fluid_top_y: fluid_top,
            fluid_rgba: [fluid_rgb[0], fluid_rgb[1], fluid_rgb[2], light],
            source,
            material_id: 0,
        }
    }

    #[inline]
    pub const fn with_material(mut self, material_id: u8) -> Self {
        self.material_id = material_id & 0x0F;
        self
    }

    #[inline]
    pub const fn with_fluid_light(mut self, sky_light: u8, block_light: u8) -> Self {
        self.fluid_rgba[3] = Self::pack_light(sky_light, block_light);
        self
    }

    pub fn to_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..2].copy_from_slice(&self.solid_top_y.to_le_bytes());
        out[2..4].copy_from_slice(&self.solid_bottom_y.to_le_bytes());
        out[4..8].copy_from_slice(&self.solid_rgba);
        out[8..10].copy_from_slice(&self.fluid_top_y.to_le_bytes());
        out[10..14].copy_from_slice(&self.fluid_rgba);
        out[14] = self.source;
        out[15] = self.material_id & 0x0F;
        out
    }

    pub fn from_bytes(b: [u8; 16]) -> Self {
        Self {
            solid_top_y: i16::from_le_bytes([b[0], b[1]]),
            solid_bottom_y: i16::from_le_bytes([b[2], b[3]]),
            solid_rgba: [b[4], b[5], b[6], b[7]],
            fluid_top_y: i16::from_le_bytes([b[8], b[9]]),
            fluid_rgba: [b[10], b[11], b[12], b[13]],
            source: b[14],
            material_id: b[15] & 0x0F,
        }
    }
}

/// One additional vertical terrain or fluid span beneath the primary surface of an LOD column
/// (overhangs, bridges, caves, Nether caverns beneath the bedrock ceiling, End floating islands).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtraSpan {
    /// Exclusive top Y of this span in blocks.
    pub top_y: i16,
    /// Inclusive bottom Y of this span in blocks (`bottom_y < top_y`).
    pub bottom_y: i16,
    /// RGB + packed light byte (`(sky_light << 4) | block_light`).
    pub rgba: [u8; 4],
    /// `true` for translucent fluids (water/lava surface layers), `false` for solid blocks.
    pub is_fluid: bool,
    /// Iris / Distant Sunrises 4-bit material ID (`DH_BLOCK_*`, `0..=15`).
    pub material_id: u8,
}

impl ExtraSpan {
    pub const SERIALIZED_LEN: usize = 9;

    /// Clamp heights while preserving `EMPTY_Y < bottom_y < top_y`.
    /// The lowest representable span occupies one block above the empty sentinel.
    pub fn new(
        top_y: i32,
        bottom_y: i32,
        rgb: [u8; 3],
        sky_light: u8,
        block_light: u8,
        is_fluid: bool,
    ) -> Self {
        let top = top_y.clamp(i32::from(EMPTY_Y) + 2, i32::from(i16::MAX));
        let bot = bottom_y.clamp(i32::from(EMPTY_Y) + 1, top - 1);
        Self {
            top_y: top as i16,
            bottom_y: bot as i16,
            rgba: [
                rgb[0],
                rgb[1],
                rgb[2],
                LodColumn::pack_light(sky_light, block_light),
            ],
            is_fluid,
            material_id: if is_fluid {
                crate::colors::DH_BLOCK_WATER
            } else {
                crate::colors::DH_BLOCK_UNKNOWN
            },
        }
    }

    pub fn to_bytes(self) -> [u8; Self::SERIALIZED_LEN] {
        let mut out = [0u8; Self::SERIALIZED_LEN];
        out[0..2].copy_from_slice(&self.top_y.to_le_bytes());
        out[2..4].copy_from_slice(&self.bottom_y.to_le_bytes());
        out[4..8].copy_from_slice(&self.rgba);
        out[8] = u8::from(self.is_fluid) | ((self.material_id & 0x0F) << 4);
        out
    }

    pub fn from_bytes(b: [u8; Self::SERIALIZED_LEN]) -> Self {
        Self {
            top_y: i16::from_le_bytes([b[0], b[1]]),
            bottom_y: i16::from_le_bytes([b[2], b[3]]),
            rgba: [b[4], b[5], b[6], b[7]],
            is_fluid: (b[8] & 0x01) != 0,
            material_id: (b[8] >> 4) & 0x0F,
        }
    }
}

/// One `64 x 64` cell LOD section in memory.
#[derive(Clone, Debug)]
pub struct LodSection {
    pub pos: SectionPos,
    pub columns: Vec<LodColumn>,
    /// Optional additional vertical spans per cell (`0..SECTION_CELLS`), kept empty for simple
    /// single-surface Overworld columns so memory stays flat and cache-friendly.
    pub extra_spans: HashMap<u16, Vec<ExtraSpan>>,
    pub populated: u16,
    pub revision: u64,
    pub dirty_save: bool,
}

impl LodSection {
    pub fn new(pos: SectionPos) -> Self {
        Self {
            pos,
            columns: vec![LodColumn::EMPTY; SECTION_CELLS],
            extra_spans: HashMap::new(),
            populated: 0,
            revision: 0,
            dirty_save: false,
        }
    }

    pub fn from_columns(pos: SectionPos, columns: Vec<LodColumn>) -> Self {
        Self::from_columns_and_spans(pos, columns, HashMap::new())
    }

    pub fn from_columns_and_spans(
        pos: SectionPos,
        columns: Vec<LodColumn>,
        extra_spans: HashMap<u16, Vec<ExtraSpan>>,
    ) -> Self {
        let populated = columns.iter().filter(|c| !c.is_empty()).count() as u16;
        Self {
            pos,
            columns,
            extra_spans,
            populated,
            revision: 1,
            dirty_save: false,
        }
    }

    #[inline]
    pub fn index(cx: usize, cz: usize) -> usize {
        cz * SECTION_SIZE + cx
    }

    #[inline]
    pub fn get(&self, cx: usize, cz: usize) -> LodColumn {
        self.columns[Self::index(cx, cz)]
    }

    #[inline]
    pub fn extra_spans_at(&self, cx: usize, cz: usize) -> &[ExtraSpan] {
        let idx = Self::index(cx, cz) as u16;
        self.extra_spans.get(&idx).map_or(&[], Vec::as_slice)
    }

    /// Sets cell `(cx, cz)` unless the existing column's source ranks higher ([`source_rank`]).
    /// Returns `true` if modified.
    pub fn set_cell(&mut self, cx: usize, cz: usize, col: LodColumn) -> bool {
        self.set_cell_with_spans(cx, cz, col, Vec::new())
    }

    /// Sets cell `(cx, cz)` and its lower vertical spans unless the existing column's source
    /// ranks higher ([`source_rank`]).
    pub fn set_cell_with_spans(
        &mut self,
        cx: usize,
        cz: usize,
        col: LodColumn,
        spans: Vec<ExtraSpan>,
    ) -> bool {
        if cx >= SECTION_SIZE || cz >= SECTION_SIZE || col.is_empty() {
            return false;
        }
        let idx = Self::index(cx, cz);
        let cur = self.columns[idx];
        if source_rank(cur.source) > source_rank(col.source) {
            return false;
        }
        let key = idx as u16;
        let same_spans =
            self.extra_spans.get(&key).map_or(&[][..], Vec::as_slice) == spans.as_slice();
        if cur == col && same_spans {
            return false;
        }
        if cur.is_empty() {
            self.populated = self.populated.saturating_add(1);
        }
        self.columns[idx] = col;
        if spans.is_empty() {
            self.extra_spans.remove(&key);
        } else {
            self.extra_spans.insert(key, spans);
        }
        self.revision = self.revision.wrapping_add(1);
        self.dirty_save = true;
        true
    }

    /// Downsamples a 2x2 block of cells `(cx..cx+2, cz..cz+2)` into one parent cell.
    pub fn downsample_2x2(&self, cx: usize, cz: usize) -> LodColumn {
        let samples = [
            self.get(cx, cz),
            self.get(cx + 1, cz),
            self.get(cx, cz + 1),
            self.get(cx + 1, cz + 1),
        ];
        downsample_quad(samples)
    }

    /// Downsamples both primary columns and extra vertical spans for a 2x2 child block.
    pub fn downsample_2x2_with_spans(
        &self,
        cx: usize,
        cz: usize,
        max_extra_spans: usize,
    ) -> (LodColumn, Vec<ExtraSpan>) {
        let col = self.downsample_2x2(cx, cz);
        if col.is_empty() || max_extra_spans == 0 || self.extra_spans.is_empty() {
            return (col, Vec::new());
        }
        let coords = [(cx, cz), (cx + 1, cz), (cx, cz + 1), (cx + 1, cz + 1)];
        let mut all_extra: Vec<ExtraSpan> = Vec::new();
        for (x, z) in coords {
            all_extra.extend_from_slice(self.extra_spans_at(x, z));
        }
        if all_extra.is_empty() {
            return (col, Vec::new());
        }
        // Sort descending by top_y and merge vertically overlapping spans of the same material kind.
        all_extra.sort_by_key(|s| std::cmp::Reverse(s.top_y));
        let mut merged: Vec<ExtraSpan> = Vec::new();
        for span in all_extra {
            if col.has_solid() && span.top_y >= col.solid_bottom_y && !span.is_fluid {
                continue;
            }
            if let Some(last) = merged.last_mut()
                && last.is_fluid == span.is_fluid
                && span.top_y >= last.bottom_y
            {
                last.bottom_y = last.bottom_y.min(span.bottom_y);
                continue;
            }
            if merged.len() < max_extra_spans {
                merged.push(span);
            }
        }
        (col, merged)
    }
}

/// Combine 4 child LOD columns into one parent column by averaging surface height and selecting
/// representative surface color (preferring loaded-chunk data and water where >= 2 cells are wet).
pub fn downsample_quad(samples: [LodColumn; 4]) -> LodColumn {
    let mut solid_count = 0i32;
    let mut top_sum = 0i32;
    let mut bot_min = i16::MAX;
    let mut r_sum = 0u32;
    let mut g_sum = 0u32;
    let mut b_sum = 0u32;
    let mut sky_max = 0u8;
    let mut blk_max = 0u8;
    let mut best_source = SOURCE_EMPTY;
    let mut mat_counts = [0u8; 16];
    let mut mat_top_y = [EMPTY_Y; 16];

    let mut fluid_count = 0i32;
    let mut fluid_top_max = EMPTY_Y;
    let mut fr_sum = 0u32;
    let mut fg_sum = 0u32;
    let mut fb_sum = 0u32;

    for col in samples {
        if col.is_empty() {
            continue;
        }
        if source_rank(col.source) > source_rank(best_source) {
            best_source = col.source;
        }
        if col.has_solid() {
            solid_count += 1;
            top_sum += col.solid_top_y as i32;
            bot_min = bot_min.min(col.solid_bottom_y);
            r_sum += col.solid_rgba[0] as u32;
            g_sum += col.solid_rgba[1] as u32;
            b_sum += col.solid_rgba[2] as u32;
            sky_max = sky_max.max(LodColumn::sky_light(col.solid_rgba));
            blk_max = blk_max.max(LodColumn::block_light(col.solid_rgba));
            let m = (col.material_id & 0x0F) as usize;
            mat_counts[m] += 1;
            mat_top_y[m] = mat_top_y[m].max(col.solid_top_y);
        }
        if col.has_fluid() {
            fluid_count += 1;
            fluid_top_max = fluid_top_max.max(col.fluid_top_y);
            fr_sum += col.fluid_rgba[0] as u32;
            fg_sum += col.fluid_rgba[1] as u32;
            fb_sum += col.fluid_rgba[2] as u32;
        }
    }

    if solid_count == 0 && fluid_count == 0 {
        return LodColumn::EMPTY;
    }

    let mut dominant_mat = 0u8;
    let mut best_count = 0u8;
    let mut best_y = EMPTY_Y;
    for m in 0..16 {
        let c = mat_counts[m];
        if c > best_count || (c == best_count && c > 0 && mat_top_y[m] > best_y) {
            best_count = c;
            best_y = mat_top_y[m];
            dominant_mat = m as u8;
        }
    }

    let light = LodColumn::pack_light(sky_max, blk_max);
    let (solid_top_y, solid_bottom_y, solid_rgba) = if solid_count > 0 {
        let avg_top = (top_sum / solid_count).clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16;
        let bot = bot_min.min(avg_top);
        (
            avg_top,
            bot,
            [
                (r_sum / solid_count as u32) as u8,
                (g_sum / solid_count as u32) as u8,
                (b_sum / solid_count as u32) as u8,
                light,
            ],
        )
    } else {
        (EMPTY_Y, EMPTY_Y, [0, 0, 0, light])
    };

    let (fluid_top_y, fluid_rgba) = if fluid_count >= 2 && fluid_top_max > solid_top_y {
        (
            fluid_top_max,
            [
                (fr_sum / fluid_count as u32) as u8,
                (fg_sum / fluid_count as u32) as u8,
                (fb_sum / fluid_count as u32) as u8,
                light,
            ],
        )
    } else {
        (EMPTY_Y, [0, 0, 0, light])
    };

    LodColumn {
        solid_top_y,
        solid_bottom_y,
        solid_rgba,
        fluid_top_y,
        fluid_rgba,
        source: best_source,
        material_id: dominant_mat,
    }
}

/// Per-dimension LOD section hierarchy and sampling state.
#[derive(Default)]
pub struct DimensionLodStore {
    pub sections: HashMap<SectionPos, LodSection>,
    pub disk_checked: HashSet<SectionPos>,
    /// Terminal jobs for custom generators and the legacy D0/D5/D6 scheduler.
    pub legacy_terminal_targets: HashSet<SectionPos>,
    pub generated_columns: u64,
    /// Detail-0 leaves surface sampled ahead of their full-detail stage (coarse-first fill),
    /// waiting for the background upgrade pass.
    pub tree_upgrades: HashSet<SectionPos>,
    /// `tree_upgrades` was read from disk (or there is no save to read it from).
    pub tree_upgrades_loaded: bool,
}

impl DimensionLodStore {
    pub fn get_or_create_mut(&mut self, pos: SectionPos) -> &mut LodSection {
        self.sections
            .entry(pos)
            .or_insert_with(|| LodSection::new(pos))
    }

    /// Propagate dirty detail `d` updates up to parent detail `d + 1`..=`MAX_DETAIL`, preserving
    /// up to [`DEFAULT_MAX_EXTRA_SPANS`] stacked vertical spans per column.
    pub fn propagate_up(&mut self, start_pos: SectionPos) -> Vec<SectionPos> {
        let mut updated = Vec::new();
        let mut cur_pos = start_pos;
        while let Some(parent_pos) = cur_pos.parent() {
            let Some((child_columns, child_extra)) = self
                .sections
                .get(&cur_pos)
                .map(|s| (s.columns.clone(), s.extra_spans.clone()))
            else {
                break;
            };
            let child_tmp = LodSection {
                pos: cur_pos,
                columns: child_columns,
                extra_spans: child_extra,
                populated: 0,
                revision: 0,
                dirty_save: false,
            };
            let qx = (cur_pos.x & 1) as usize * (SECTION_SIZE / 2);
            let qz = (cur_pos.z & 1) as usize * (SECTION_SIZE / 2);
            let parent = self.get_or_create_mut(parent_pos);
            let mut changed = false;
            for pz in 0..(SECTION_SIZE / 2) {
                for px in 0..(SECTION_SIZE / 2) {
                    let (down, down_spans) = child_tmp.downsample_2x2_with_spans(
                        px * 2,
                        pz * 2,
                        DEFAULT_MAX_EXTRA_SPANS,
                    );
                    if !down.is_empty()
                        && parent.set_cell_with_spans(qx + px, qz + pz, down, down_spans)
                    {
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
            updated.push(parent_pos);
            cur_pos = parent_pos;
        }
        updated
    }
}

/// Hysteresis ratio (`20/19`, +5.26%) applied to nodes that were already split in the previous
/// plan so tiles near a ring boundary do not flicker between detail levels as the camera moves.
pub const SPLIT_HYSTERESIS_NUM: f64 = 20.0;
pub const SPLIT_HYSTERESIS_DEN: f64 = 19.0;

/// Baseline vertical FOV (degrees) at which zoom boost is `1.0`.
const BASELINE_FOV_DEGREES: f32 = 70.0;
/// Minimum magnification factor before zoom-cone splitting activates.
const MIN_ZOOM_BOOST: f32 = 1.5;
/// Upper bound on zoom-cone distance magnification.
const MAX_ZOOM_BOOST: f32 = 10.0;
/// Yaw quantization step (degrees) so small mouse nudges while zoomed do not trigger replans.
const ZOOM_YAW_STEP_DEGREES: f32 = 5.0;

/// Quantized view cone for a zoomed camera (narrow FOV / spyglass). Distant Horizons has no zoom
/// handling of its own; sections inside this cone multiply their split distances by `boost()` so
/// detail-0 and finer rings extend along the zoomed sightline while the rest of the horizon keeps
/// its normal DH rings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ZoomCone {
    /// Quantized yaw bucket (`0..72`, 5° per step).
    yaw_bucket: u16,
    /// Quantized boost in half-steps (`3..=20` representing `1.5..=10.0`).
    boost_halves: u8,
    /// Quantized half-angle of the horizontal cone in whole degrees.
    half_angle_deg: u8,
}

impl ZoomCone {
    /// Build a zoom cone from the camera's yaw and vertical FOV (both in degrees). Returns `None`
    /// when the camera is not meaningfully zoomed (`boost < 1.5`) or inputs are non-finite.
    pub fn from_camera(yaw_degrees: f32, fov_degrees: f32) -> Option<Self> {
        if !yaw_degrees.is_finite() || !fov_degrees.is_finite() || fov_degrees <= 0.5 {
            return None;
        }
        let base_tan = (BASELINE_FOV_DEGREES.to_radians() * 0.5).tan();
        let cur_tan = (fov_degrees.to_radians() * 0.5).tan();
        if cur_tan <= 1e-5 {
            return None;
        }
        let raw_boost = (base_tan / cur_tan).min(MAX_ZOOM_BOOST);
        if raw_boost < MIN_ZOOM_BOOST {
            return None;
        }
        let boost_halves = (raw_boost * 2.0).round().clamp(3.0, MAX_ZOOM_BOOST * 2.0) as u8;
        let buckets = (360.0 / ZOOM_YAW_STEP_DEGREES).round() as u16;
        let yaw_bucket =
            (yaw_degrees.rem_euclid(360.0) / ZOOM_YAW_STEP_DEGREES).round() as u16 % buckets;
        // Scale vertical half-FOV up to cover a widescreen horizontal frustum with panning margin.
        let half_angle_deg = (fov_degrees * 0.5 * 1.6).clamp(12.0, 55.0).round() as u8;
        Some(Self {
            yaw_bucket,
            boost_halves,
            half_angle_deg,
        })
    }

    /// Distance magnification factor for sections inside the cone.
    pub fn boost(self) -> f64 {
        f64::from(self.boost_halves) * 0.5
    }

    /// True if `pos`'s horizontal footprint intersects this view cone from `(cam_x, cam_z)`.
    pub fn covers(self, pos: SectionPos, cam_x: f64, cam_z: f64) -> bool {
        let (ox, oz) = pos.block_origin();
        let half = (pos.block_span() as f64) * 0.5;
        let dx = (ox as f64 + half) - cam_x;
        let dz = (oz as f64 + half) - cam_z;
        let dist_sq = dx * dx + dz * dz;
        let radius = half * std::f64::consts::SQRT_2;
        if dist_sq <= radius * radius {
            return true;
        }
        let dist = dist_sq.sqrt();
        // Minecraft/Sunrise yaw: 0° faces +Z (south), -90° faces +X (east).
        let yaw_rad = (f64::from(self.yaw_bucket) * f64::from(ZOOM_YAW_STEP_DEGREES)).to_radians();
        let fwd_x = -yaw_rad.sin();
        let fwd_z = yaw_rad.cos();
        let cos_angle = (dx * fwd_x + dz * fwd_z) / dist;
        let cone_angle = f64::from(self.half_angle_deg).to_radians() + (radius / dist).atan();
        cos_angle >= cone_angle.min(std::f64::consts::PI).cos()
    }
}

/// Output of planning the desired LOD quadtree around a camera: leaf sections ordered for
/// generation plus the set of split ancestors carried into the next plan for hysteresis.
#[derive(Clone, Debug, Default)]
pub struct DesiredPlan {
    pub leaves: Vec<SectionPos>,
    pub split: HashSet<SectionPos>,
}

impl DimensionLodStore {
    /// Returns the **leaf** sections to populate, mirroring DH's inside-out `LodQuadTree`: each
    /// distance ring is queued only at its target detail level (a node inside its split distance
    /// is replaced by its four children, never queued alongside them). The ring right outside
    /// vanilla's render distance therefore holds only `detail 0` sections; coarse parents are
    /// filled by downsampling from their children (`propagate_up`) or, in far rings, are
    /// themselves the target leaf.
    ///
    /// Leaves are ordered in three fill bands ([`FillBand`]): `Seam` (the `detail 0` ring
    /// straddling the vanilla render-distance edge), then `Backdrop` (`detail >= 2` coarsest
    /// first so the outer horizon paints immediately), then `Rest` (interior/outer `detail 0` and
    /// `detail 1`). Within each band, leaves are ordered by DH's
    /// `WorldGenerationQueue.tryStartNextWorldGenTask` (lines 302-304) score: ascending
    /// `chebyshevDist(center, cam) / (detail + 6)`, where `DhSectionPos` detail starts at
    /// `SECTION_MINIMUM_DETAIL_LEVEL = 6` for our detail 0 (64 blocks).
    pub fn desired_sections_coarse_to_fine(
        cam_x: f64,
        cam_z: f64,
        config: DhConfig,
    ) -> Vec<SectionPos> {
        Self::desired_sections_coarse_to_fine_with_vanilla(cam_x, cam_z, config, 0)
    }

    /// Same as [`Self::desired_sections_coarse_to_fine`], flooring the detail-0 split ring at
    /// `vanilla_rd_chunks + 12` chunks so detail 0 extends past the vanilla render distance.
    pub fn desired_sections_coarse_to_fine_with_vanilla(
        cam_x: f64,
        cam_z: f64,
        config: DhConfig,
        vanilla_rd_chunks: u32,
    ) -> Vec<SectionPos> {
        let empty = HashSet::new();
        Self::plan_desired_sections(cam_x, cam_z, config, vanilla_rd_chunks, &empty, None).leaves
    }

    /// Plan desired leaf sections with 5% split hysteresis (`20/19`) against `previous_splits`
    /// and optional zoomed view-cone refinement (`zoom`), sorted by [`FillBand`] (`Seam ->
    /// Backdrop -> Rest`) with DH's priority score ordering within each band.
    pub fn plan_desired_sections(
        cam_x: f64,
        cam_z: f64,
        config: DhConfig,
        vanilla_rd_chunks: u32,
        previous_splits: &HashSet<SectionPos>,
        zoom: Option<ZoomCone>,
    ) -> DesiredPlan {
        let max_dist = config.render_distance_blocks() as f64;
        let root_span = SectionPos::new(MAX_DETAIL, 0, 0).block_span() as f64;
        let radius_roots = (max_dist / root_span).ceil() as i32 + 1;
        let center_root =
            SectionPos::from_block(MAX_DETAIL, cam_x.floor() as i32, cam_z.floor() as i32);

        let mut plan = DesiredPlan::default();
        for rz in (center_root.z - radius_roots)..=(center_root.z + radius_roots) {
            for rx in (center_root.x - radius_roots)..=(center_root.x + radius_roots) {
                collect_leaf_nodes(
                    SectionPos::new(MAX_DETAIL, rx, rz),
                    cam_x,
                    cam_z,
                    max_dist,
                    config,
                    vanilla_rd_chunks,
                    previous_splits,
                    zoom,
                    &mut plan,
                );
            }
        }
        plan.leaves.sort_by_cached_key(|&p| {
            let band = fill_priority_band(p, cam_x, cam_z, vanilla_rd_chunks);
            let backdrop_detail = if band == FillBand::Backdrop {
                std::cmp::Reverse(p.detail)
            } else {
                std::cmp::Reverse(0)
            };
            // `generation_priority_score` is finite and non-negative, so `to_bits()` preserves Ord.
            let score = generation_priority_score(p, cam_x, cam_z).to_bits();
            (
                band,
                backdrop_detail,
                score,
                std::cmp::Reverse(p.detail),
                p.x,
                p.z,
            )
        });
        plan
    }
}

/// Three-band fill queue order (matching old engine LOD's `SEAM -> BACKDROP -> REST`):
/// - [`Self::Seam`]: `detail == 0` ring straddling the vanilla render-distance edge (one 64-block
///   section inside to two 64-block sections outside `vanilla_rd_chunks * 16`), closing the chunk
///   border without pulling in interior leaves already covered by loaded/saved chunks.
/// - [`Self::Backdrop`]: `detail >= 2` coarse horizon leaves, coarsest-first, so the full far
///   horizon paints in the first seconds instead of waiting for all `d0`/`d1` rings.
/// - [`Self::Rest`]: remaining interior/outer `detail == 0` and `detail == 1` leaves, nearest-first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum FillBand {
    Seam,
    Backdrop,
    Rest,
}

fn fill_priority_band(p: SectionPos, cam_x: f64, cam_z: f64, vanilla_rd_chunks: u32) -> FillBand {
    // Our choice (not a vanilla or DH constant): one detail-0 section (64 blocks) inside the
    // square vanilla render-distance boundary catches straddling leaves, and two detail-0 sections
    // (128 blocks) outside closes the visible seam ring around all four sides and corners.
    const SEAM_INNER_MARGIN: f64 = SECTION_SIZE as f64;
    const SEAM_OUTER_MARGIN: f64 = (SECTION_SIZE * 2) as f64;
    if p.detail == 0 {
        let (ox, oz) = p.block_origin();
        let span = p.block_span() as f64;
        let dx = (ox as f64 - cam_x).max(cam_x - (ox as f64 + span)).max(0.0);
        let dz = (oz as f64 - cam_z).max(cam_z - (oz as f64 + span)).max(0.0);
        // Chebyshev distance matches vanilla's square loaded chunk area so diagonal corners land
        // in Seam alongside axis-aligned edges.
        let dist = dx.max(dz);
        let (inner, outer) = if vanilla_rd_chunks == 0 {
            (0.0, SEAM_INNER_MARGIN)
        } else {
            let edge = (vanilla_rd_chunks as f64) * 16.0;
            (
                (edge - SEAM_INNER_MARGIN).max(0.0),
                edge + SEAM_OUTER_MARGIN,
            )
        };
        if (inner..=outer).contains(&dist) {
            return FillBand::Seam;
        }
    }
    if p.detail >= 2 {
        FillBand::Backdrop
    } else {
        FillBand::Rest
    }
}

/// Priority score matching Distant Horizons' `WorldGenerationQueue.tryStartNextWorldGenTask`
/// (lines 302-303): `chebyshevDist(center, cam) / (detail + SECTION_MINIMUM_DETAIL_LEVEL)`,
/// where `DhSectionPos.SECTION_MINIMUM_DETAIL_LEVEL = 6` for our detail 0 (64 blocks).
fn generation_priority_score(p: SectionPos, cam_x: f64, cam_z: f64) -> f64 {
    const DH_SECTION_MIN_DETAIL_LEVEL: f64 = 6.0;
    let (ox, oz) = p.block_origin();
    let half = (p.block_span() as f64) * 0.5;
    let chebyshev = ((ox as f64 + half) - cam_x)
        .abs()
        .max(((oz as f64 + half) - cam_z).abs());
    chebyshev / (p.detail as f64 + DH_SECTION_MIN_DETAIL_LEVEL)
}

/// Leaf-only traversal: a node inside its split distance (with 20/19 hysteresis when previously
/// split, and zoom-cone magnification when inside `zoom`) is replaced by its children; any other
/// in-range node is the target leaf for its ring and is emitted.
#[allow(clippy::too_many_arguments)]
fn collect_leaf_nodes(
    pos: SectionPos,
    cam_x: f64,
    cam_z: f64,
    max_dist: f64,
    config: DhConfig,
    vanilla_rd_chunks: u32,
    previous_splits: &HashSet<SectionPos>,
    zoom: Option<ZoomCone>,
    plan: &mut DesiredPlan,
) {
    let dist = pos.min_horizontal_distance(cam_x, cam_z);
    if dist > max_dist {
        return;
    }
    let mut split_dist =
        config.detail_split_distance_blocks_with_vanilla(pos.detail, vanilla_rd_chunks) as f64;
    if let Some(cone) = zoom
        && cone.covers(pos, cam_x, cam_z)
    {
        split_dist *= cone.boost();
    }
    if previous_splits.contains(&pos) {
        split_dist *= config.split_hysteresis();
    }
    if pos.detail > 0
        && dist < split_dist
        && let Some(children) = pos.children()
    {
        plan.split.insert(pos);
        for child in children {
            collect_leaf_nodes(
                child,
                cam_x,
                cam_z,
                max_dist,
                config,
                vanilla_rd_chunks,
                previous_splits,
                zoom,
                plan,
            );
        }
        return;
    }
    plan.leaves.push(pos);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// BlueMap columns fill only what nothing else reached: generated or loaded terrain
    /// replaces them, never the reverse, and a parent cell keeps the best child's source.
    #[test]
    fn bluemap_columns_rank_below_real_and_generated_ones() {
        let col = |top: i32, source: u8| {
            LodColumn::from_solid_and_fluid(top, top - 8, [90, 90, 90], None, [0; 3], 15, 0, source)
        };
        for real in [SOURCE_DISTANT_SURFACE, SOURCE_LOADED_CHUNK] {
            let mut sec = LodSection::new(SectionPos::new(5, 0, 0));
            assert!(sec.set_cell(1, 1, col(70, SOURCE_BLUEMAP)));
            assert!(sec.set_cell(1, 1, col(80, real)), "real replaces BlueMap");
            assert!(
                !sec.set_cell(1, 1, col(90, SOURCE_BLUEMAP)),
                "BlueMap never replaces real"
            );
            assert_eq!(sec.get(1, 1).solid_top_y, 80);
            assert!(sec.set_cell(2, 2, col(60, SOURCE_BLUEMAP)));
            assert!(
                sec.set_cell(2, 2, col(61, SOURCE_BLUEMAP)),
                "a newer tile replaces its own"
            );
        }
        let parent = downsample_quad([
            col(70, SOURCE_BLUEMAP),
            col(70, SOURCE_DISTANT_SURFACE),
            LodColumn::EMPTY,
            col(70, SOURCE_BLUEMAP),
        ]);
        assert_eq!(parent.source, SOURCE_DISTANT_SURFACE);
        let parent = downsample_quad([col(70, SOURCE_BLUEMAP); 4]);
        assert_eq!(parent.source, SOURCE_BLUEMAP);
        assert!(source_rank(SOURCE_BLUEMAP) > source_rank(SOURCE_EMPTY));
    }

    #[test]
    fn extra_span_clamps_to_a_nonempty_range_above_the_sentinel() {
        for top in [i32::from(i16::MIN), i32::from(i16::MIN) + 1, -100_000] {
            let span = ExtraSpan::new(top, top - 10, [0; 3], 0, 0, false);
            assert_eq!((span.bottom_y, span.top_y), (EMPTY_Y + 1, EMPTY_Y + 2));
        }
        for (top, bottom, expected) in [
            (64, 58, (58, 64)),
            (64, 70, (63, 64)),
            (100_000, 99_999, (i16::MAX - 1, i16::MAX)),
        ] {
            let span = ExtraSpan::new(top, bottom, [0; 3], 0, 0, false);
            assert_eq!((span.bottom_y, span.top_y), expected);
        }
    }

    #[test]
    fn section_coordinates_and_downsampling_roundtrip() {
        let s0 = SectionPos::from_block(0, -1, 64);
        assert_eq!(s0, SectionPos::new(0, -1, 1));
        assert_eq!(s0.block_origin(), (-64, 64));
        assert_eq!(s0.local_cell(-1, 64), (63, 0));

        let parent = s0.parent().unwrap();
        assert_eq!(parent, SectionPos::new(1, -1, 0));
        assert!(parent.children().unwrap().contains(&s0));

        let mut store = DimensionLodStore::default();
        let col = LodColumn::from_solid_and_fluid(
            70,
            60,
            [120, 180, 90],
            Some(63),
            [63, 118, 228],
            15,
            0,
            SOURCE_LOADED_CHUNK,
        );
        {
            let sec = store.get_or_create_mut(s0);
            assert!(sec.set_cell(0, 0, col));
            // Lower priority source must not overwrite loaded chunk data.
            let weaker = LodColumn::from_solid_and_fluid(
                50,
                40,
                [10, 10, 10],
                None,
                [0, 0, 0],
                15,
                0,
                SOURCE_DISTANT_SURFACE,
            );
            assert!(!sec.set_cell(0, 0, weaker));
        }
        let propagated = store.propagate_up(s0);
        assert_eq!(propagated.len(), MAX_DETAIL as usize);
        let p = store.sections.get(&parent).unwrap();
        assert_eq!(p.get(32, 32).solid_top_y, 70);
    }

    #[test]
    fn desired_sections_are_leaf_only_with_detail_zero_near_camera() {
        let cfg = DhConfig::default();
        let (cx, cz) = (1234.5, -987.25);
        let desired = DimensionLodStore::desired_sections_coarse_to_fine(cx, cz, cfg);
        assert!(!desired.is_empty());

        // The section(s) covering the camera, and everything inside detail 1's split distance,
        // are detail 0 leaves; no detail 6/5/4 ancestor covers the camera.
        let near = cfg.detail_split_distance_blocks(1) as f64;
        for &p in &desired {
            let d = p.min_horizontal_distance(cx, cz);
            if d < near {
                assert_eq!(p.detail, 0, "near section {p:?} at {d} must be detail 0");
            }
            if p.detail > 0 {
                assert!(
                    d >= cfg.detail_split_distance_blocks(p.detail) as f64,
                    "{p:?} is inside its split distance yet queued as a coarse leaf"
                );
            }
        }
        let cam_cover = |p: &SectionPos| p.min_horizontal_distance(cx, cz) == 0.0;
        assert!(desired.iter().any(|p| p.detail == 0 && cam_cover(p)));
        assert!(
            desired
                .iter()
                .filter(|p| cam_cover(p))
                .all(|p| p.detail == 0)
        );

        // Leaf-only: no queued section is an ancestor of another queued section.
        let set: HashSet<SectionPos> = desired.iter().copied().collect();
        assert_eq!(set.len(), desired.len());
        for &p in &desired {
            let mut cur = p;
            while let Some(parent) = cur.parent() {
                assert!(!set.contains(&parent), "{parent:?} queued above leaf {p:?}");
                cur = parent;
            }
        }
    }

    #[test]
    fn desired_sections_are_ordered_nearest_first() {
        let cfg = DhConfig::default();
        let desired = DimensionLodStore::desired_sections_coarse_to_fine(0.5, 0.5, cfg);
        assert_eq!(desired[0].detail, 0);
        assert_eq!(desired[0].min_horizontal_distance(0.5, 0.5), 0.0);
    }

    #[test]
    fn desired_sections_orders_seam_then_backdrop_then_rest() {
        // Pin `generation_priority_score` to DH `WorldGenerationQueue.tryStartNextWorldGenTask`
        // (lines 302-303): detail 0 at center 736 (736 / 6) vs detail 4 at center 2560 (2560 / 10).
        let near_d0 = SectionPos::new(0, 11, 0); // center x = 11*64 + 32 = 736
        let far_d4 = SectionPos::new(4, 2, 0); // center x = 2*1024 + 512 = 2560
        let s_near = generation_priority_score(near_d0, 0.0, 0.0);
        let s_far = generation_priority_score(far_d4, 0.0, 0.0);
        assert!((s_near - 736.0 / 6.0).abs() < 1e-6);
        assert!((s_far - 2560.0 / 10.0).abs() < 1e-6);
        assert!(s_near < s_far);

        // Band membership at vanilla_rd = 12 (edge = 192 blocks, seam ring = [128, 320]):
        // - interior d0 at camera (dist 0) is Rest (already covered by loaded/saved chunks),
        // - edge d0 at x = [192, 256) (dist 192) is Seam,
        // - d2..=d4 are Backdrop,
        // - outer d0 at x = [384, 448) (dist 384) and d1 are Rest.
        assert_eq!(
            fill_priority_band(SectionPos::new(0, 0, 0), 0.0, 0.0, 12),
            FillBand::Rest
        );
        assert_eq!(
            fill_priority_band(SectionPos::new(0, 3, 0), 0.0, 0.0, 12),
            FillBand::Seam
        );
        // Diagonal corner at x=[320,384), z=[320,384): Chebyshev dist 320 <= 320 lands in Seam,
        // whereas Euclidean dist 452.5 > 320 would misclassify it as Rest.
        assert_eq!(
            fill_priority_band(SectionPos::new(0, 5, 5), 0.0, 0.0, 12),
            FillBand::Seam
        );
        assert_eq!(
            fill_priority_band(SectionPos::new(0, 6, 0), 0.0, 0.0, 12),
            FillBand::Rest
        );
        assert_eq!(
            fill_priority_band(SectionPos::new(1, 3, 0), 0.0, 0.0, 12),
            FillBand::Rest
        );
        assert_eq!(
            fill_priority_band(SectionPos::new(2, 2, 0), 0.0, 0.0, 12),
            FillBand::Backdrop
        );
        assert_eq!(fill_priority_band(far_d4, 0.0, 0.0, 12), FillBand::Backdrop);

        let cfg = DhConfig {
            render_distance_chunks: 512,
            ..DhConfig::default()
        };
        let desired =
            DimensionLodStore::desired_sections_coarse_to_fine_with_vanilla(0.0, 0.0, cfg, 12);
        let bands: Vec<FillBand> = desired
            .iter()
            .map(|p| fill_priority_band(*p, 0.0, 0.0, 12))
            .collect();
        assert!(
            bands.windows(2).all(|w| w[0] <= w[1]),
            "leaves must stay ordered Seam -> Backdrop -> Rest"
        );
        assert!(bands.contains(&FillBand::Seam), "expected Seam leaves");
        assert!(
            bands.contains(&FillBand::Backdrop),
            "expected Backdrop leaves"
        );
        assert!(bands.contains(&FillBand::Rest), "expected Rest leaves");

        let backdrop: Vec<u8> = desired
            .iter()
            .filter(|p| fill_priority_band(**p, 0.0, 0.0, 12) == FillBand::Backdrop)
            .map(|p| p.detail)
            .collect();
        assert!(
            backdrop.windows(2).all(|w| w[0] >= w[1]),
            "Backdrop band must sort coarsest-first"
        );
    }

    #[test]
    fn split_hysteresis_holds_previously_split_node_until_five_percent_past_ring() {
        let cfg = DhConfig::default();
        // Medium detail-1 split distance is 384 blocks (12 * 16 * 2).
        // Section (1, 3, 0) spans x = [384, 512), z = [0, 128).
        let target = SectionPos::new(1, 3, 0);
        // From cam_x = 1.0, min distance to target is 383 < 384 -> splits on fresh plan.
        let p0 = DimensionLodStore::plan_desired_sections(1.0, 64.0, cfg, 0, &HashSet::new(), None);
        assert!(p0.split.contains(&target));

        // Move camera slightly away so min distance is 390 (between 384 and 384 * 20/19 = 404.2).
        // Without hysteresis it would coarsen; with `p0.split` it stays split.
        let p_fresh =
            DimensionLodStore::plan_desired_sections(-6.0, 64.0, cfg, 0, &HashSet::new(), None);
        assert!(!p_fresh.split.contains(&target));

        let p_held = DimensionLodStore::plan_desired_sections(-6.0, 64.0, cfg, 0, &p0.split, None);
        assert!(p_held.split.contains(&target));

        // Move camera past 384 * 20/19 = 404.2 (min dist 410) -> finally coarsens.
        let p_far = DimensionLodStore::plan_desired_sections(-26.0, 64.0, cfg, 0, &p0.split, None);
        assert!(!p_far.split.contains(&target));
    }

    #[test]
    fn auto_split_hysteresis_holds_ten_percent_past_ring() {
        let cfg = DhConfig {
            render_distance_chunks: 512,
            screen: Some(crate::config::ScreenView {
                height_px: 1080,
                fov_degrees: 70.0,
            }),
            ..DhConfig::default()
        };
        // k = 385.6, so detail 1 splits inside 771.2 blocks and is held to 848.3.
        let target = SectionPos::new(1, 7, 0); // x = [896, 1024)
        let plan = |cam_x: f64, prev: &HashSet<SectionPos>| {
            DimensionLodStore::plan_desired_sections(cam_x, 64.0, cfg, 0, prev, None)
        };
        let p0 = plan(125.0, &HashSet::new()); // 771 blocks away
        assert!(p0.split.contains(&target));
        assert!(!plan(100.0, &HashSet::new()).split.contains(&target)); // 796
        assert!(plan(100.0, &p0.split).split.contains(&target));
        assert!(plan(60.0, &p0.split).split.contains(&target)); // 836, past Manual's 5%
        assert!(!plan(40.0, &p0.split).split.contains(&target)); // 856
    }

    #[test]
    fn zoom_cone_refines_sections_ahead_and_leaves_behind_unchanged() {
        assert_eq!(ZoomCone::from_camera(0.0, 70.0), None);
        assert_eq!(ZoomCone::from_camera(0.0, 60.0), None);
        assert_eq!(ZoomCone::from_camera(0.0, f32::NAN), None);
        // Small mouse nudge stays in the same yaw bucket.
        assert_eq!(
            ZoomCone::from_camera(1.0, 30.0),
            ZoomCone::from_camera(2.0, 30.0)
        );

        let cfg = DhConfig::default();
        // Facing +Z (yaw 0) at FOV 30°: boost is ~2.5x, so detail 0 reaches ~960 blocks along +Z.
        let cone = ZoomCone::from_camera(0.0, 30.0).expect("FOV 30 must activate zoom cone");
        let plan =
            DimensionLodStore::plan_desired_sections(0.0, 0.0, cfg, 0, &HashSet::new(), Some(cone));
        // Ahead at z = +600 (past normal 384 split ring) -> detail 0.
        let ahead = SectionPos::from_block(0, 0, 600);
        assert!(
            plan.leaves.contains(&ahead),
            "section ahead in FOV-30 cone must split to detail 0"
        );
        // Behind at z = -600 -> stays coarse (not detail 0).
        let behind = SectionPos::from_block(0, 0, -600);
        assert!(
            !plan.leaves.contains(&behind),
            "section behind camera must not split to detail 0"
        );
    }

    #[test]
    fn vanilla_floor_and_extreme_quality_extend_detail_zero_ring() {
        let med = DhConfig {
            horizontal_quality: 1,
            ..DhConfig::default()
        };
        // Medium base detail-1 split is 384 (24 chunks); at vanilla RD 20, floor is (20+12)*16 = 512.
        assert_eq!(med.detail_split_distance_blocks_with_vanilla(1, 8), 384.0);
        assert_eq!(med.detail_split_distance_blocks_with_vanilla(1, 20), 512.0);

        // DH `EDhApiHorizontalQuality.EXTREME`: quadraticBase = 2.2, distanceUnitInBlocks = 20*16 = 320.
        // Detail 1 split = 320 * 2.2 = 704 blocks.
        let extreme = DhConfig {
            horizontal_quality: 3,
            ..DhConfig::default()
        };
        assert!((extreme.detail_split_distance_blocks_with_vanilla(1, 8) - 704.0).abs() < 1e-3);
    }
}
