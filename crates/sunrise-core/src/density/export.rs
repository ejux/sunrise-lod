//! Flattening of a compiled density graph into plain words, for the GPU far-terrain sampler
//! (Distant Sunrises). Not vanilla: it only has to reproduce [`DensitySampler::sample_value`]
//! at block positions, band-limited as `with_band_limit` does.
//!
//! The graph becomes a list of nodes in dependency order, 8 words each, evaluated eagerly (every
//! node once per position). Slices become evaluation contexts (fixed coordinates) so the same
//! sampler under two contexts is two nodes. See `ProgramSet` for the layout of the output.

use super::*;
use std::collections::HashMap;

pub const NODE_WORDS: usize = 8;
/// Spline levels `ds_far_gen.csh` `spline_eval` can walk (its stack arrays hold 8 entries), the
/// constant leaf included.
pub const MAX_SPLINE_DEPTH: usize = 8;
pub const LAYER_WORDS: usize = 16;
pub const NONE: u32 = u32::MAX;

pub mod op {
    pub const CONST: u32 = 0;
    pub const GRAD: u32 = 1;
    pub const NOISE: u32 = 2;
    pub const UNARY: u32 = 3;
    pub const BINARY: u32 = 4;
    pub const CHOICE: u32 = 5;
    pub const LERP: u32 = 6;
    pub const INTERVAL: u32 = 7;
    pub const SPLINE: u32 = 8;
    pub const ROUND: u32 = 9;
    pub const POWER: u32 = 10;
    pub const INTERP: u32 = 12;
    pub const FINDTOP: u32 = 11;
/// The current block's value of interpolated slot `args[0]` ([`Exporter::begin_slots`]).
pub const SLOT: u32 = 13;
}

/// Noise node flags.
pub const NOISE_BAND: u32 = 1;
pub const NOISE_SWAP: u32 = 2;

/// How a context changes one coordinate before a node reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Axis {
    #[default]
    Free,
    Fixed(i32),
    /// Floor to a multiple of `cell`, then add `off` cells.
    Snap { cell: i32, off: i32 },
}

/// Collects nodes, splines and noise layers while samplers export themselves.
#[derive(Default)]
pub struct Exporter {
    pub nodes: Vec<u32>,
    dep_y: Vec<bool>,
    pub splines: Vec<u32>,
    pub aux: Vec<u32>,
    pub layers: Vec<u32>,
    pub perms: Vec<u32>,
    perm_ids: HashMap<[u8; 256], u32>,
    seen: HashMap<(usize, u32), u32>,
    ctxs: Vec<[i32; 6]>,
    fixed: [Axis; 3],
    /// Y step of the surface search being exported (positions are multiples of it).
    pub y_step: Option<i32>,
    set_start: usize,
    /// The first sampler type that could not be exported.
    pub failure: Option<&'static str>,
    /// Slot mode ([`Exporter::begin_slots`]): the `interpolated` inputs met so far, by sampler,
    /// with their cell sizes.
    slots: Option<Vec<(usize, Arc<dyn DensitySampler>, [i32; 3])>>,
}

/// One `interpolated` node of a slot-mode export: its input and cell size.
pub struct Slot {
    pub input: Arc<dyn DensitySampler>,
    pub cell: [i32; 3],
}

/// `value * 2^48` modulo 2^64, as (high, low) words.
fn fixed48(value: f64) -> [u32; 2] {
    let scaled = (value * 281_474_976_710_656.0).round();
    // i128 holds any f64 below 2^127; the low 64 bits are the two's complement value.
    let bits = (scaled as i128) as u64;
    [(bits >> 32) as u32, bits as u32]
}

impl Exporter {
    pub fn new() -> Self {
        let mut e = Self::default();
        e.ctxs.push([0; 6]);
        e
    }
    pub fn fail<T: ?Sized>(&mut self) -> Option<u32> {
        if self.failure.is_none() {
            self.failure = Some(std::any::type_name::<T>());
        }
        None
    }
    pub fn failed(&self) -> bool {
        self.failure.is_some()
    }
    fn ctx_id(&mut self) -> u32 {
        if self.fixed == [Axis::Free; 3] {
            return 0;
        }
        let mut entry = [0i32; 6];
        for (i, axis) in self.fixed.iter().enumerate() {
            match *axis {
                Axis::Free => {}
                Axis::Fixed(v) => {
                    entry[i] = 1;
                    entry[3 + i] = v;
                }
                Axis::Snap { cell, off } => {
                    entry[i] = 2 | (off << 8);
                    entry[3 + i] = cell;
                }
            }
        }
        if let Some(i) = self.ctxs.iter().position(|c| *c == entry) {
            return i as u32;
        }
        self.ctxs.push(entry);
        (self.ctxs.len() - 1) as u32
    }
    /// From now on an `interpolated` node exports as [`op::SLOT`] (its value interpolated
    /// per block by the caller) instead of its 4 corner copies; [`Exporter::take_slots`] gives
    /// the inputs, to export as another set evaluated on the lattice.
    pub fn begin_slots(&mut self) {
        self.slots = Some(Vec::new());
    }
    /// Ends slot mode; the slots met, in slot order.
    pub fn take_slots(&mut self) -> Vec<Slot> {
        self.slots
            .take()
            .unwrap_or_default()
            .into_iter()
            .map(|(_, input, cell)| Slot { input, cell })
            .collect()
    }
    /// In slot mode, the slot of the `interpolated` node with `input` and `cell`.
    pub fn slot(&mut self, input: &Arc<dyn DensitySampler>, cell: [i32; 3]) -> Option<u32> {
        let slots = self.slots.as_mut()?;
        let key = Arc::as_ptr(input) as *const () as usize;
        let k = match slots.iter().position(|s| s.0 == key && s.2 == cell) {
            Some(k) => k,
            None => {
                slots.push((key, Arc::clone(input), cell));
                slots.len() - 1
            }
        };
        Some(k as u32)
    }
    /// Exports `density` as [`ExactSets`]; `None` (no failure recorded) when its `interpolated`
    /// nodes differ in cell size or pass [`MAX_SLOTS`].
    pub fn exact_sets(&mut self, density: &Arc<dyn DensitySampler>) -> Option<ExactSets> {
        self.begin_set();
        self.begin_slots();
        let root = self.child(density);
        let block = self.end_set();
        let slots = self.take_slots();
        let root = root?;
        let cell = slots.first()?.cell;
        if slots.len() > MAX_SLOTS || slots.iter().any(|s| s.cell != cell) {
            return None;
        }
        self.begin_set();
        let roots = slots.iter().map(|s| self.child(&s.input)).collect::<Option<Vec<_>>>()?;
        let lattice = self.end_set();
        Some(ExactSets { lattice, roots, cell, block, root })
    }
    /// Starts a set of nodes evaluated together (one program); node ids stay global.
    pub fn begin_set(&mut self) {
        self.seen.clear();
        self.set_start = self.nodes.len() / NODE_WORDS;
    }
    /// The node range of the set begun last.
    pub fn end_set(&self) -> [u32; 2] {
        [self.set_start as u32, (self.nodes.len() / NODE_WORDS) as u32]
    }
    pub fn dep_y(&self, node: u32) -> bool {
        self.dep_y[node as usize]
    }
    /// Exports `sampler` (once per context) and returns its node.
    pub fn child(&mut self, sampler: &Arc<dyn DensitySampler>) -> Option<u32> {
        self.sampler(sampler.as_ref())
    }
    pub fn sampler(&mut self, sampler: &dyn DensitySampler) -> Option<u32> {
        if self.failed() {
            return None;
        }
        let ctx = self.ctx_id();
        let key = (sampler as *const dyn DensitySampler as *const () as usize, ctx);
        if let Some(&id) = self.seen.get(&key) {
            return Some(id);
        }
        let id = sampler.export(self)?;
        self.seen.insert(key, id);
        Some(id)
    }
    /// Exports `f` with `fixed` coordinates overriding the current ones (a slice).
    pub fn with_fixed<T>(
        &mut self,
        fixed: [Option<i32>; 3],
        f: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let previous = self.fixed;
        for axis in 0..3 {
            if let Some(v) = fixed[axis] {
                self.fixed[axis] = Axis::Fixed(v);
            }
        }
        let out = f(self);
        self.fixed = previous;
        out
    }
    /// Exports `f` at the lattice corner `off` cells from the floor of each of X, Z (cell
    /// sizes `cx`, `cz`); a fixed coordinate stays fixed.
    pub fn with_corner<T>(
        &mut self,
        cells: [i32; 2],
        off: [i32; 2],
        f: impl FnOnce(&mut Self) -> T,
    ) -> Option<T> {
        let previous = self.fixed;
        for (k, axis) in [0usize, 2].into_iter().enumerate() {
            self.fixed[axis] = match self.fixed[axis] {
                Axis::Free => Axis::Snap { cell: cells[k], off: off[k] },
                Axis::Fixed(v) => Axis::Fixed(v),
                Axis::Snap { cell, off: o } if cell == cells[k] => {
                    Axis::Snap { cell, off: o + off[k] }
                }
                Axis::Snap { .. } => {
                    self.fixed = previous;
                    self.fail::<Axis>();
                    return None;
                }
            };
        }
        let out = f(self);
        self.fixed = previous;
        Some(out)
    }
    /// The Y of the current context if fixed.
    pub fn fixed_y(&self) -> Option<i32> {
        match self.fixed[1] {
            Axis::Fixed(v) => Some(v),
            _ => None,
        }
    }
    /// Exports `f` with the Y coordinate free again (a search that walks Y itself).
    pub fn with_free_y<T>(&mut self, step: i32, f: impl FnOnce(&mut Self) -> T) -> T {
        let previous = self.fixed;
        let previous_step = self.y_step;
        self.fixed[1] = Axis::Free;
        self.y_step = Some(step);
        let out = f(self);
        self.fixed = previous;
        self.y_step = previous_step;
        out
    }
    /// Adds a node. `uses_y`: it reads the Y coordinate itself (ignored under a fixed Y).
    pub fn push(&mut self, op: u32, args: [u32; 6], children: &[u32], uses_y: bool) -> u32 {
        let ctx = self.ctx_id();
        let dep = (uses_y && self.fixed[1] == Axis::Free)
            || children.iter().any(|&c| self.dep_y[c as usize]);
        let id = (self.nodes.len() / NODE_WORDS) as u32;
        self.nodes.push(op | u32::from(dep) << 8 | ctx << 12);
        self.nodes.extend(args);
        self.nodes.push(0);
        self.dep_y.push(dep);
        id
    }
    /// The id the next pushed node gets.
    pub fn next_id(&self) -> u32 {
        (self.nodes.len() / NODE_WORDS) as u32
    }
    pub fn constant(&mut self, value: f32) -> u32 {
        self.push(op::CONST, [value.to_bits(), 0, 0, 0, 0, 0], &[], false)
    }
    /// Adds `values` to the aux table; its offset.
    pub fn aux_words(&mut self, values: &[u32]) -> u32 {
        let at = self.aux.len() as u32;
        self.aux.extend_from_slice(values);
        at
    }
    /// A noise's layers for a node using `xz_scale` and `y_scale`: (first layer, count).
    pub fn noise_layers(
        &mut self,
        noise: &dyn Noise,
        xz_scale: f64,
        y_scale: f64,
    ) -> Option<(u32, u32)> {
        let mut layers = Vec::new();
        if !noise.perlin_layers(&mut layers) {
            self.fail::<dyn Noise>();
            return None;
        }
        let first = (self.layers.len() / LAYER_WORDS) as u32;
        for layer in &layers {
            let key = layer.permutations;
            let perm = match self.perm_ids.get(&key) {
                Some(&p) => p,
                None => {
                    let p = (self.perms.len() / 256) as u32;
                    self.perms
                        .extend(layer.permutations.iter().map(|&b| u32::from(b)));
                    self.perm_ids.insert(key, p);
                    p
                }
            };
            let [sxh, sxl] = fixed48(xz_scale * layer.frequency);
            let [syh, syl] = fixed48(y_scale * layer.frequency);
            let [oxh, oxl] = fixed48(layer.offsets[0]);
            let [oyh, oyl] = fixed48(layer.offsets[1]);
            let [ozh, ozl] = fixed48(layer.offsets[2]);
            self.layers.extend([
                perm,
                layer.amplitude.to_bits(),
                (layer.frequency as f32).to_bits(),
                sxh,
                sxl,
                syh,
                syl,
                oxh,
                oxl,
                oyh,
                oyl,
                ozh,
                ozl,
                // Smeared layers: fudge scale, and the layer's Y scale over it (in f64, so a
                // block Y whose input lands on a whole fudge step stays whole in f32).
                (layer.smear as f32).to_bits(),
                if layer.smear == 0.0 { 0.0 } else { ((y_scale * layer.frequency) / layer.smear) as f32 }
                    .to_bits(),
                0,
            ]);
        }
        Some((first, layers.len() as u32))
    }
    /// Adds a spline's records; its offset. Coordinates are exported as nodes. Fails for a spline
    /// nested deeper than [`MAX_SPLINE_DEPTH`].
    pub fn spline(&mut self, spline: &CubicSpline<usize>, coords: &[u32]) -> Option<u32> {
        fn depth(spline: &CubicSpline<usize>) -> usize {
            match spline {
                CubicSpline::Constant(_) => 1,
                CubicSpline::Multipoint(node) => {
                    1 + node
                        .points
                        .iter()
                        .map(|p| depth(&p.value))
                        .max()
                        .unwrap_or(0)
                }
            }
        }
        if depth(spline) > MAX_SPLINE_DEPTH {
            return self.fail::<CubicSpline<usize>>();
        }
        self.spline_records(spline, coords)
    }
    fn spline_records(&mut self, spline: &CubicSpline<usize>, coords: &[u32]) -> Option<u32> {
        match spline {
            CubicSpline::Constant(value) => {
                let at = self.splines.len() as u32;
                self.splines.extend([0, value.to_bits()]);
                Some(at)
            }
            CubicSpline::Multipoint(node) => {
                let mut children = Vec::with_capacity(node.points.len());
                for point in &node.points {
                    children.push(self.spline_records(&point.value, coords)?);
                }
                let at = self.splines.len() as u32;
                self.splines
                    .extend([1, coords[node.coordinate], node.points.len() as u32]);
                for (point, child) in node.points.iter().zip(children) {
                    self.splines
                        .extend([point.location.to_bits(), point.derivative.to_bits(), child]);
                }
                Some(at)
            }
        }
    }
    /// The finished tables, ready to upload: header, nodes, splines, aux, layers, perms, contexts.
    pub fn finish(&self) -> Vec<u32> {
        let mut out = vec![0u32; 8];
        let mut offsets = [0u32; 6];
        let tables: [&[u32]; 6] = [
            &self.nodes,
            &self.splines,
            &self.aux,
            &self.layers,
            &self.perms,
            &[],
        ];
        let ctx_words: Vec<u32> = self.ctxs.iter().flatten().map(|&v| v as u32).collect();
        for (i, table) in tables.iter().enumerate() {
            offsets[i] = out.len() as u32;
            if i == 5 {
                out.extend_from_slice(&ctx_words);
            } else {
                out.extend_from_slice(table);
            }
        }
        out[..6].copy_from_slice(&offsets);
        out
    }
}

/// Everything the GPU far-terrain sampler needs of one world's overworld-style generator.
#[derive(Clone, Debug)]
pub struct SurfaceProgram {
    /// [`Exporter::finish`] tables.
    pub words: Vec<u32>,
    /// Node range and root of the surface-level program (a `FINDTOP` root).
    pub surface_set: [u32; 2],
    pub surface_root: u32,
    /// Node range and the six roots (temperature, humidity, continentalness, erosion, depth,
    /// weirdness) of the climate program.
    pub climate_set: [u32; 2],
    pub climate_roots: [u32; 6],
    /// Level range the surface level is clamped to for biome lookup (`min`, `max` inclusive).
    pub clamp_y: [i32; 2],
    /// The obfuscated biome zoom seed.
    pub zoom_seed: i64,
    /// Biome parameter points: 6 x (min, max), offset, then the index into `biomes`.
    pub entries: Vec<[i32; 14]>,
    pub biomes: Vec<String>,
    /// The surface rules for the top block, when they flatten (`None`: colour by biome).
    pub rules: Option<super::export_rules::SurfaceRules>,
    /// `final_density` as two sets, for exact column tops (`None`: it does not export so).
    pub exact: Option<ExactSets>,
}

/// The most `interpolated` slots [`ExactSets`] carries (the overworld has 5).
pub const MAX_SLOTS: usize = 8;

/// A density exported as two sets (PLAN-exact-near-lod.md 8.1): the inputs of its
/// `interpolated` nodes, evaluated at lattice corners, and the rest, evaluated per block with
/// those inputs interpolated into [`op::SLOT`]s ([`export_eval::Tables::exact_top`]).
///
/// [`export_eval::Tables::exact_top`]: super::export_eval::Tables::exact_top
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactSets {
    /// Node range of the lattice set and its root per slot.
    pub lattice: [u32; 2],
    pub roots: Vec<u32>,
    /// The cell size all slots share.
    pub cell: [i32; 3],
    /// Node range of the per-block set and its root (the density).
    pub block: [u32; 2],
    pub root: u32,
}
