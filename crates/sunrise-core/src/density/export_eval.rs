//! A CPU evaluator of [`super::export`]'s tables, written with the same arithmetic the GPU
//! kernel (`ds_far_gen.csh`) uses (fixed-point noise coordinates, f32 elsewhere), so the export
//! and the numerics can be checked against the real samplers without a GPU.

use super::export::{ExactSets, MAX_SLOTS, NODE_WORDS, NONE, LAYER_WORDS, NOISE_BAND, NOISE_SWAP, op};

const SMOOTH: fn(f32) -> f32 = |v| v * v * v * (v * (v * 6.0 - 15.0) + 10.0);
const GRADIENTS: [[f32; 3]; 16] = [
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, -1.0],
    [1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0],
    [-1.0, 1.0, 0.0],
    [0.0, -1.0, -1.0],
];

fn lerp(d: f32, a: f32, b: f32) -> f32 {
    a + d * (b - a)
}

/// The exported tables, read in place.
pub struct Tables<'a> {
    pub words: &'a [u32],
}

impl<'a> Tables<'a> {
    fn section(&self, i: usize) -> usize {
        self.words[i] as usize
    }
    fn f(&self, at: usize) -> f32 {
        f32::from_bits(self.words[at])
    }
    fn perm(&self, base: usize, i: i32) -> i32 {
        self.words[base + (i & 255) as usize] as i32
    }

    /// `p[1]` is the gradients' Y, `fade_y` the fade's (they differ for smeared layers).
    fn perlin(&self, perm: usize, cell: [i32; 3], p: [f32; 3], fade_y: f32) -> f32 {
        let base = self.section(4) + perm * 256;
        let a = self.perm(base, cell[0]);
        let b = self.perm(base, cell[0] + 1);
        let rows = [
            self.perm(base, a + cell[1]),
            self.perm(base, b + cell[1]),
            self.perm(base, a + cell[1] + 1),
            self.perm(base, b + cell[1] + 1),
        ];
        let mut v = [0.0f32; 8];
        for (i, value) in v.iter_mut().enumerate() {
            let row = rows[i & 3];
            let g = GRADIENTS[(self.perm(base, row + cell[2] + (i >> 2) as i32) & 15) as usize];
            *value = g[0] * (p[0] - (i & 1) as f32)
                + g[1] * (p[1] - ((i >> 1) & 1) as f32)
                + g[2] * (p[2] - ((i >> 2) & 1) as f32);
        }
        let (fx, fy, fz) = (SMOOTH(p[0]), SMOOTH(fade_y), SMOOTH(p[2]));
        let lerp2 = |o: usize| {
            lerp(
                fy,
                lerp(fx, v[o], v[o + 1]),
                lerp(fx, v[o + 2], v[o + 3]),
            )
        };
        lerp(fz, lerp2(0), lerp2(4))
    }

    fn word64(&self, at: usize) -> u64 {
        (u64::from(self.words[at]) << 32) | u64::from(self.words[at + 1])
    }

    /// One axis of a layer: the cell (low byte) and fraction of `coordinate * scale + offset
    /// (+ shift * frequency)`, in 16.48 fixed point modulo 2^16.
    fn axis(coordinate: i32, scale: u64, offset: u64, shift: f32) -> (i32, f32) {
        let mut r = i64::from(coordinate).cast_unsigned().wrapping_mul(scale).wrapping_add(offset);
        if shift != 0.0 {
            let ip = shift.floor();
            let fp = shift - ip;
            let fixed = ((ip as i64).cast_unsigned() << 48) | (((fp * 16_777_216.0) as u64) << 24);
            r = r.wrapping_add(fixed);
        }
        (
            ((r >> 48) & 255) as i32,
            ((r >> 24) & 0xFF_FFFF) as f32 / 16_777_216.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn noise(&self, node: &[u32], pos: [i32; 3], shifts: [f32; 3], limit: f32) -> f32 {
        let (first, count, flags) = (node[1] as usize, node[2] as usize, node[3]);
        let xz = f32::from_bits(node[4]);
        let post = f32::from_bits(node[5]);
        let swap = flags & NOISE_SWAP != 0;
        let banded = flags & NOISE_BAND != 0 && limit > 0.0 && xz != 0.0;
        let mut total = 0.0f32;
        for l in 0..count {
            let at = self.section(3) + (first + l) * LAYER_WORDS;
            let freq = self.f(at + 2);
            let weight = if banded {
                let w = (2.0 - freq / (limit / xz)).clamp(0.0, 1.0);
                if w == 0.0 {
                    continue;
                }
                w
            } else {
                1.0
            };
            let (sxz, sy) = (self.word64(at + 3), self.word64(at + 5));
            let (ox, oy, oz) = (self.word64(at + 7), self.word64(at + 9), self.word64(at + 11));
            let (cx, cy, cz, fx, fy, fz);
            if swap {
                let a = Self::axis(pos[2], sxz, ox, 0.0);
                let b = Self::axis(pos[0], sy, oy, 0.0);
                let c = Self::axis(0, 0, oz, 0.0);
                (cx, fx, cy, fy, cz, fz) = (a.0, a.1, b.0, b.1, c.0, c.1);
            } else {
                let a = Self::axis(pos[0], sxz, ox, shifts[0] * freq);
                let b = Self::axis(pos[1], sy, oy, shifts[1] * freq);
                let c = Self::axis(pos[2], sxz, oz, shifts[2] * freq);
                (cx, fx, cy, fy, cz, fz) = (a.0, a.1, b.0, b.1, c.0, c.1);
            }
            // Smeared layer: vanilla's Y fudge (`compute_fudge_y`) on the gradients' Y.
            let smear = self.f(at + 13);
            let gy = if smear != 0.0 && !swap {
                // In fudge steps: the layer's input Y, or the fraction when that is smaller.
                let steps = pos[1] as f32 * self.f(at + 14);
                let limited = if steps >= 0.0 && steps * smear < fy { steps } else { fy / smear };
                fy - ((limited + 1e-7).floor() * smear)
            } else {
                fy
            };
            let value = self.perlin(self.words[at] as usize, [cx, cy, cz], [fx, gy, fz], fy);
            total += weight * self.f(at + 1) * value;
        }
        total * post
    }

    fn spline(&self, at: usize, v: &[f32], base: u32) -> f32 {
        let s = &self.words[self.section(1) + at..];
        if s[0] == 0 {
            return f32::from_bits(s[1]);
        }
        let input = v[(s[1] - base) as usize];
        let n = s[2] as usize;
        let point = |i: usize| {
            (
                f32::from_bits(s[3 + i * 3]),
                f32::from_bits(s[4 + i * 3]),
                s[5 + i * 3] as usize,
            )
        };
        let mut first = 0;
        let mut remaining = n;
        while remaining != 0 {
            let half = remaining / 2;
            let middle = first + half;
            if input < point(middle).0 {
                remaining = half;
            } else {
                first = middle + 1;
                remaining -= half + 1;
            }
        }
        if first == 0 || first == n {
            let (loc, derivative, child) = point(if first == 0 { 0 } else { first - 1 });
            let value = self.spline(child, v, base);
            return if derivative == 0.0 {
                value
            } else {
                value + derivative * (input - loc)
            };
        }
        let (l_loc, l_der, l_child) = point(first - 1);
        let (r_loc, r_der, r_child) = point(first);
        let width = r_loc - l_loc;
        let alpha = (input - l_loc) / width;
        let lv = self.spline(l_child, v, base);
        let rv = self.spline(r_child, v, base);
        let left_correction = l_der * width - (rv - lv);
        let right_correction = -r_der * width + (rv - lv);
        let linear = lv + alpha * (rv - lv);
        let correction = left_correction + alpha * (right_correction - left_correction);
        linear + (alpha * (1.0 - alpha)) * correction
    }

    fn context(&self, ctx: usize, pos: [i32; 3]) -> [i32; 3] {
        if ctx == 0 {
            return pos;
        }
        let at = self.section(5) + ctx * 6;
        let mut out = pos;
        for a in 0..3 {
            let mode = self.words[at + a] as i32;
            let value = self.words[at + 3 + a] as i32;
            match mode & 255 {
                1 => out[a] = value,
                2 => out[a] = pos[a].div_euclid(value) * value + (mode >> 8) * value,
                _ => {}
            }
        }
        out
    }

    /// Evaluates the nodes `set` at `pos` (X, Y, Z), with the Y-dependent ones only when
    /// `y_pass`. Values land in `v` (indexed from the set start).
    pub fn run(&self, set: [u32; 2], pos: [i32; 3], limit: f32, v: &mut [f32], only_y: Option<bool>) {
        self.run_in(set, set[0], pos, limit, v, only_y, &[]);
    }

    /// [`Tables::run`] for a slot-mode set: `slots` are this block's interpolated slot values.
    pub fn run_slots(&self, set: [u32; 2], pos: [i32; 3], limit: f32, v: &mut [f32], slots: &[f32]) {
        self.run_in(set, set[0], pos, limit, v, None, slots);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_in(
        &self,
        set: [u32; 2],
        base: u32,
        pos: [i32; 3],
        limit: f32,
        v: &mut [f32],
        only_y: Option<bool>,
        slots: &[f32],
    ) {
        let nodes = self.section(0);
        let aux = self.section(2);
        for n in set[0]..set[1] {
            let at = nodes + n as usize * NODE_WORDS;
            let node = &self.words[at..at + NODE_WORDS];
            let dep = (node[0] >> 8) & 1 != 0;
            if let Some(want) = only_y {
                if dep != want {
                    continue;
                }
            }
            let ctx = (node[0] >> 12) as usize;
            let p = self.context(ctx, pos);
            let get = |id: u32| v[(id - base) as usize];
            let value = match node[0] & 255 {
                op::CONST => f32::from_bits(node[1]),
                op::GRAD => {
                    let coordinate = p[node[1] as usize];
                    let (from, to) = (node[3] as i32, node[4] as i32);
                    let (value, factor) = (f32::from_bits(node[5]), f32::from_bits(node[6]));
                    let period = to.wrapping_sub(from);
                    let distance = match node[2] {
                        0 => coordinate.clamp(from.min(to), from.max(to)).wrapping_sub(from),
                        t => {
                            let delta = coordinate.wrapping_sub(from);
                            let cycle = delta.div_euclid(period);
                            let rem = delta.rem_euclid(period);
                            if t == 2 && cycle & 1 != 0 { period - rem } else { rem }
                        }
                    };
                    value + distance as f32 * factor
                }
                op::NOISE => {
                    let a = aux + node[6] as usize;
                    let shift = |i: usize| {
                        let id = self.words[a + i];
                        if id == NONE { 0.0 } else { get(id) }
                    };
                    self.noise(node, p, [shift(0), shift(1), shift(2)], limit)
                }
                op::UNARY => {
                    let x = get(node[1]);
                    let q = [f32::from_bits(node[3]), f32::from_bits(node[4]), f32::from_bits(node[5]), f32::from_bits(node[6])];
                    match node[2] {
                        0 => x.abs(),
                        1 => -x,
                        2 => x * x,
                        3 => x * x * x,
                        4 => x.sqrt(),
                        5 => x.ln(),
                        6 => q[0].powf(x),
                        7 => x.powf(q[0]),
                        8 => 1.0 / x,
                        9 => if x == 0.0 { x } else { x.signum() },
                        10 => {
                            let c = x.clamp(-1.0, 1.0);
                            c / 2.0 - c * c * c / 24.0
                        }
                        11 => if x > 0.0 { x } else { x * q[0] },
                        12 => x + q[0],
                        13 => q[0] - x,
                        14 => x * q[0],
                        15 => q[0] / x,
                        16 => x.min(q[0]),
                        17 => x.max(q[0]),
                        18 => if x >= q[0] && x < q[1] { q[2] } else { q[3] },
                        _ => if x < q[0] { q[0] } else { x.min(q[1]) },
                    }
                }
                op::BINARY => {
                    let (l, r) = (get(node[1]), get(node[2]));
                    match node[3] {
                        0 => l + r,
                        1 => l - r,
                        2 => if l == 0.0 { 0.0 } else { l * r },
                        3 => if l == 0.0 { 0.0 } else { l / r },
                        4 => l.min(r),
                        _ => l.max(r),
                    }
                }
                op::CHOICE => {
                    let x = get(node[1]);
                    let (lo, hi) = (f32::from_bits(node[4]), f32::from_bits(node[5]));
                    if x >= lo && x < hi { get(node[2]) } else { get(node[3]) }
                }
                op::LERP => {
                    let a = get(node[1]);
                    if a == 0.0 {
                        get(node[2])
                    } else if a == 1.0 {
                        get(node[3])
                    } else {
                        let f = get(node[2]);
                        f + a * (get(node[3]) - f)
                    }
                }
                op::INTERVAL => {
                    let x = get(node[1]);
                    let a = aux + node[2] as usize;
                    let count = self.words[a] as usize;
                    let mut pick = count;
                    for t in 0..count {
                        if x < f32::from_bits(self.words[a + 1 + t]) {
                            pick = t;
                            break;
                        }
                    }
                    get(self.words[a + 1 + count + pick])
                }
                op::SPLINE => {
                    let spline = node[1] as usize;
                    self.spline(spline, v, base)
                }
                op::ROUND => {
                    let x = get(node[1]);
                    let multiple = if node[2] == NONE { None } else { Some(get(node[2])) };
                    let round = |y: f32| match node[3] {
                        0 => y.floor(),
                        1 => (y + 0.5).floor(),
                        2 => y.ceil(),
                        _ => y.trunc(),
                    };
                    match multiple {
                        None => round(x),
                        Some(m) if m == 0.0 => x,
                        Some(m) => round(x / m) * m,
                    }
                }
                op::POWER => get(node[1]).powf(get(node[2])),
                op::INTERP => {
                    let (cx, cz) = (node[5] as i32, node[6] as i32);
                    let ax = p[0].rem_euclid(cx) as f32 / cx as f32;
                    let az = p[2].rem_euclid(cz) as f32 / cz as f32;
                    let x0 = lerp(ax, get(node[1]), get(node[2]));
                    let x1 = lerp(ax, get(node[3]), get(node[4]));
                    lerp(az, x0, x1)
                }
                op::FINDTOP => {
                    let (density, start) = (node[1], node[5]);
                    let (lower, cell) = (node[3] as i32, node[4] as i32);
                    let mut y = ((get(node[2]) / cell as f32) as f64).floor() as i32 * cell;
                    let mut found = lower as f32;
                    let refine = node[6] != 0;
                    let mut above: Option<f32> = None;
                    if y > lower {
                        while y >= lower && !(refine && y == lower) {
                            self.run_in([start, n], base, [pos[0], y, pos[2]], limit, v, Some(true), slots);
                            let d = v[(density - base) as usize];
                            if d > 0.0 {
                                found = match above.filter(|_| refine) {
                                    Some(a) => y as f32 + cell as f32 * d / (d - a),
                                    None => y as f32,
                                };
                                break;
                            }
                            above = Some(d);
                            y -= cell;
                        }
                    }
                    found
                }
                op::SLOT => slots.get(node[1] as usize).copied().unwrap_or(f32::NAN),
                _ => f32::NAN,
            };
            v[(n - base) as usize] = value;
        }
    }

    /// A two-set export's value at block `pos`: each slot `k` (cell `cells[k]`) is the lattice
    /// set's root `lattice_roots[k]` at the 8 corners of the block's cell, blended X, then Y, then
    /// Z as `InterpolatedSampler::sample_value` does; then the block set's `root` with them.
    /// `corners` keeps the lattice set's values by corner (the lattice pass): reuse it while the
    /// tables and `limit` stay the same.
    #[allow(clippy::too_many_arguments)]
    pub fn two_set_value(
        &self,
        lattice: [u32; 2],
        lattice_roots: &[u32],
        cells: &[[i32; 3]],
        block: [u32; 2],
        root: u32,
        pos: [i32; 3],
        limit: f32,
        corners: &mut std::collections::HashMap<[i32; 3], Vec<f32>>,
    ) -> f32 {
        let mut slots = Vec::with_capacity(cells.len());
        for (k, cell) in cells.iter().enumerate() {
            let rem: [i32; 3] = std::array::from_fn(|i| pos[i].rem_euclid(cell[i]));
            let corner0: [i32; 3] = std::array::from_fn(|i| pos[i] - rem[i]);
            // Y innermost, as the sampler's corner volume: index z * 4 + x * 2 + y.
            let mut c = [0.0f32; 8];
            for (i, value) in c.iter_mut().enumerate() {
                let (dx, dy, dz) = ((i >> 1) & 1, i & 1, i >> 2);
                let at = [
                    corner0[0] + dx as i32 * cell[0],
                    corner0[1] + dy as i32 * cell[1],
                    corner0[2] + dz as i32 * cell[2],
                ];
                let lv = corners.entry(at).or_insert_with(|| {
                    let mut lv = vec![0.0f32; (lattice[1] - lattice[0]) as usize];
                    self.run(lattice, at, limit, &mut lv, None);
                    lv
                });
                *value = lv[(lattice_roots[k] - lattice[0]) as usize];
            }
            let a: [f32; 3] = std::array::from_fn(|i| rem[i] as f32 / cell[i] as f32);
            let xy0 = lerp(a[1], lerp(a[0], c[0], c[2]), lerp(a[0], c[1], c[3]));
            let xy1 = lerp(a[1], lerp(a[0], c[4], c[6]), lerp(a[0], c[5], c[7]));
            slots.push(lerp(a[2], xy0, xy1));
        }
        let mut v = vec![0.0f32; (block[1] - block[0]) as usize];
        self.run_slots(block, pos, limit, &mut v, &slots);
        v[(root - block[0]) as usize]
    }

    /// The top of column `(x, z)` under `exact`: the block above its highest `d > 0`, or
    /// `None`. Walks down from the cell holding `start` to `min_y` as `fill_cell` fills a chunk:
    /// the lattice set at the cell's 8 corners, each slot blended Z, then X, then up Y by
    /// repeated addition, then the block set per block from the cell's top. Ground in the first
    /// cell may go on above `start`: then the walk starts again from `max_y`'s cell. Returns
    /// the top and whether it restarted. The kernel's `exact_top` is this, line for line.
    pub fn exact_top(
        &self,
        exact: &ExactSets,
        [x, z]: [i32; 2],
        [start, min_y, max_y]: [i32; 3],
    ) -> (Option<i32>, bool) {
        let first = self.exact_walk(exact, [x, z], start, min_y);
        let top_cell = max_y.div_euclid(exact.cell[1]);
        match first {
            (_, true) if start.div_euclid(exact.cell[1]) < top_cell => {
                (self.exact_walk(exact, [x, z], max_y, min_y).0, true)
            }
            (top, _) => (top, false),
        }
    }

    /// [`Tables::exact_top`] from `start`'s cell alone: (top, found in that first cell).
    fn exact_walk(&self, exact: &ExactSets, [x, z]: [i32; 2], start: i32, min_y: i32) -> (Option<i32>, bool) {
        let [cx, cy, cz] = exact.cell;
        let inv = exact.cell.map(|c| 1.0 / c as f32);
        let (x0, z0) = (x.div_euclid(cx) * cx, z.div_euclid(cz) * cz);
        let (ax, az) = ((x - x0) as f32 * inv[0], (z - z0) as f32 * inv[2]);
        let slots = exact.roots.len();
        let mut lv = vec![0.0f32; (exact.lattice[1] - exact.lattice[0]) as usize];
        let mut bv = vec![0.0f32; (exact.block[1] - exact.block[0]) as usize];
        // Slot k's value at the 4 X/Z corners (index dx + 2 dz) of lattice row `y`.
        let mut row = |y: i32| {
            let mut out = [[0.0f32; 4]; MAX_SLOTS];
            for c in 0..4 {
                let at = [x0 + (c & 1) * cx, y, z0 + (c >> 1) * cz];
                self.run(exact.lattice, at, 0.0, &mut lv, None);
                for (k, root) in exact.roots.iter().enumerate() {
                    out[k][c as usize] = lv[(root - exact.lattice[0]) as usize];
                }
            }
            out
        };
        let mut bottom = start.div_euclid(cy) * cy;
        let mut upper = row(bottom + cy);
        let mut first = true;
        let mut values = [[0.0f32; 8]; MAX_SLOTS];
        let mut slot = [0.0f32; MAX_SLOTS];
        while bottom >= min_y {
            let lower = row(bottom);
            for k in 0..slots {
                let (l, u) = (lower[k], upper[k]);
                // `fill_cell`'s corners: index x + 2 y + 4 z.
                let z00 = lerp(az, l[0], l[2]);
                let z01 = lerp(az, u[0], u[2]);
                let z10 = lerp(az, l[1], l[3]);
                let z11 = lerp(az, u[1], u[3]);
                let low = lerp(ax, z00, z10);
                let high = lerp(ax, z01, z11);
                let increment = (high - low) * inv[1];
                let mut value = low + increment * 0.0;
                for v in values[k].iter_mut().take(cy as usize) {
                    *v = value;
                    value += increment;
                }
            }
            for j in (0..cy).rev() {
                for k in 0..slots {
                    slot[k] = values[k][j as usize];
                }
                self.run_slots(exact.block, [x, bottom + j, z], 0.0, &mut bv, &slot[..slots]);
                if bv[(exact.root - exact.block[0]) as usize] > 0.0 {
                    return (Some(bottom + j + 1), first);
                }
            }
            first = false;
            upper = lower;
            bottom -= cy;
        }
        (None, false)
    }

    /// The surface level at block `(x, z)` (the root of `set`).
    pub fn surface_level(&self, set: [u32; 2], root: u32, x: i32, z: i32, limit: f32) -> f32 {
        let mut v = vec![0.0f32; (set[1] - set[0]) as usize];
        self.run(set, [x, 0, z], limit, &mut v, None);
        v[(root - set[0]) as usize]
    }

    /// The six climate fields at block `(x, y, z)`.
    pub fn climate(&self, set: [u32; 2], roots: [u32; 6], pos: [i32; 3], limit: f32) -> [f32; 6] {
        let mut v = vec![0.0f32; (set[1] - set[0]) as usize];
        self.run(set, pos, limit, &mut v, None);
        roots.map(|r| v[(r - set[0]) as usize])
    }
}

#[cfg(test)]
mod tests {
    use super::super::export::Exporter;
    use super::super::*;
    use super::*;
    use crate::noise::{NormalNoise, PerlinNoise};
    use crate::random::LegacyRandom;

    fn noise_sampler(scale: f64, y_scale: f64) -> NoiseSampler {
        let mut builder = NormalNoise::builder();
        builder.set_base_octave(-7);
        builder.set_octave_count(5).unwrap();
        let stack = builder.build().unwrap().create(&mut LegacyRandom::new(42)).unwrap();
        NoiseSampler { noise: Arc::new(stack), xz_scale: scale, y_scale }
    }

    fn eval(sampler: &dyn DensitySampler, pos: [i32; 3], limit: f32) -> (f32, f32) {
        let mut e = Exporter::new();
        e.begin_set();
        let root = e.sampler(sampler).expect("exports");
        let set = e.end_set();
        let words = e.finish();
        let tables = Tables { words: &words };
        let mut v = vec![0.0; (set[1] - set[0]) as usize];
        tables.run(set, pos, limit, &mut v, None);
        let mut context = SamplerContext::default();
        let want = if limit > 0.0 {
            with_band_limit(f64::from(limit), || sampler.sample_value(&mut context, pos))
        } else {
            sampler.sample_value(&mut context, pos)
        };
        (v[(root - set[0]) as usize], want.unwrap())
    }

    #[test]
    fn one_noise_matches_the_sampler() {
        let _ = PerlinNoise::new(&mut LegacyRandom::new(1));
        for scale in [0.25, 0.0125, 1.0] {
            let sampler = noise_sampler(scale, 0.0);
            for pos in [[0, 0, 0], [13, 0, -77], [123_456, 0, -987_654], [-29_000_000, 0, 29_000_000], [5, 70, 9]] {
                for limit in [0.0f32, 0.002] {
                    let (got, want) = eval(&sampler, pos, limit);
                    assert!((got - want).abs() < 2e-4, "scale {scale} pos {pos:?} limit {limit}: {got} vs {want}");
                }
            }
        }
    }

    #[test]
    fn blended_noise_matches_the_sampler() {
        // Vanilla's overworld `old_blended_noise` (smeared Perlin octaves).
        let blended = BlendedNoise {
            xz_scale: 0.25,
            y_scale: 0.125,
            xz_factor: 80.0,
            y_factor: 160.0,
            smear_scale_multiplier: 8.0,
        };
        let sampler = blended.compile(&mut LegacyRandom::new(7)).unwrap();
        let mut positions = vec![[0, 0, 0], [13, 64, -77], [100_000, 96, 100_000], [-3001, -40, 2077]];
        positions.extend((-64..320).step_by(8).map(|y| [1000, y, -1000]));
        for pos in positions {
            let (got, want) = eval(&sampler, pos, 0.0);
            assert!((got - want).abs() < 1e-3 * want.abs().max(1.0), "pos {pos:?}: {got} vs {want}");
        }
    }
}
