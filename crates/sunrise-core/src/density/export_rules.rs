//! Vanilla's surface rules (`SurfaceRules`) for the top block of a column, flattened into plain
//! words for the GPU far-terrain sampler (Distant Sunrises), with the CPU evaluator the GPU kernel
//! (`ds_far_gen.csh`, `surface_rule_block`) mirrors. Not vanilla: it answers one position per
//! column, the top solid block (`stone_above` 1), from the column's surface level and noise biome.
//!
//! The rule tree is stored in preorder. Every rule node can fail (yield no block); a failed node
//! continues at its `end`, which is the next sibling inside the enclosing sequence, so the
//! evaluator needs no recursion: a stack of open sequences' ends suffices.
//!
//! Rules (`rule_op`):
//! - `BLOCK, block`: the block (an index into [`SurfaceRules::blocks`]).
//! - `SEQUENCE, count, end`, then the children: the first child that yields a block.
//! - `CONDITION, condition, end`, then the child: the child when the condition holds.
//! - `BANDS`: vanilla's terracotta band at the position ([`SurfaceRules::bands`]).
//! - `NONE`: no block (ore veins and other rules that never apply at the surface).
//!
//! Conditions (`cond_op`), at their word offset:
//! - `BIOME, words, bits..`: the noise biome's index (into the program's biomes) is set.
//! - `NOISE, noise, min, max`: `noise_values[noise]` within `[min, max]` (f32 bits).
//! - `Y_ABOVE, anchor, multiplier, add_stone`; `WATER, offset, multiplier, add_stone`;
//!   `STONE_DEPTH, offset, add_surface, secondary_range, ceiling`; `GRADIENT, low, high`:
//!   vanilla's formulas (two's complement words).
//! - `NOT, condition`; `HOLE`; `STEEP`; `TEMPERATURE`; `ABOVE_PRELIMINARY`; `CONSTANT, value`.

pub mod rule_op {
    pub const BLOCK: u32 = 0;
    pub const SEQUENCE: u32 = 1;
    pub const CONDITION: u32 = 2;
    pub const BANDS: u32 = 3;
    pub const NONE: u32 = 4;
}

pub mod cond_op {
    pub const BIOME: u32 = 0;
    pub const NOISE: u32 = 1;
    pub const Y_ABOVE: u32 = 2;
    pub const WATER: u32 = 3;
    pub const STONE_DEPTH: u32 = 4;
    pub const GRADIENT: u32 = 5;
    pub const NOT: u32 = 6;
    pub const HOLE: u32 = 7;
    pub const STEEP: u32 = 8;
    pub const TEMPERATURE: u32 = 9;
    pub const ABOVE_PRELIMINARY: u32 = 10;
    pub const CONSTANT: u32 = 11;
}

/// Open sequences the evaluator can hold (the GPU kernel's stack size).
pub const MAX_DEPTH: usize = 32;
/// Noise values a program may read (the GPU kernel keeps them in an array this long).
pub const MAX_NOISES: usize = 32;

/// The surface rules of one generator, ready for the GPU.
#[derive(Clone, Debug, Default)]
pub struct SurfaceRules {
    /// The rule and condition words; the root rule is at word 0.
    pub code: Vec<u32>,
    /// Node range of the noise set (in the program's [`super::export::Exporter`] tables),
    /// evaluated once per column at the top block.
    pub noise_set: [u32; 2],
    /// The noise nodes: `surface`, `surface_secondary`, `clay_bands_offset`, then the rule
    /// noises `NOISE` conditions name by index from 3 on.
    pub noise_roots: Vec<u32>,
    /// A node of the surface set holding the preliminary surface level plus
    /// `-preliminary_offset` (the far surface's search bound, in its first lattice corner).
    pub preliminary_root: u32,
    pub preliminary_offset: f32,
    /// The blocks the rules name (`namespace:path`, no properties).
    pub blocks: Vec<String>,
    /// The block where no rule applies (the noise settings' `default_block`), into `blocks`.
    pub default_block: u32,
    /// The terracotta bands: 192 indices into `blocks`.
    pub bands: Vec<u32>,
    /// Per program biome: base temperature, and 1.0 for the frozen modifier (else 0.0).
    pub temperatures: Vec<[f32; 2]>,
    pub sea_level: i32,
}

/// What one column's top block is evaluated from.
#[derive(Clone, Copy, Debug)]
pub struct RuleColumn<'a> {
    /// The top solid block's y.
    pub y: i32,
    /// The noise biome's index (into the program's biomes).
    pub biome: u32,
    /// The water surface above (`y` of the first fluid block + 1), `i32::MIN` when dry.
    pub water_height: i32,
    /// Solid blocks from the top block down to the first non-solid one (vanilla's
    /// `stoneDepthBelow` at the top block).
    pub stone_below: i32,
    /// `surface_depth(x, z)`: `floor(surface * 2.75 + 3 + random * 0.25)`.
    pub depth: i32,
    /// Values of [`SurfaceRules::noise_roots`] at the column.
    pub noises: &'a [f32],
    /// The preliminary surface level.
    pub preliminary: f32,
    /// `surface(x+1) - surface(x-1)`, `surface(z+1) - surface(z-1)`.
    pub gradient: [i32; 2],
    /// `Biome.coldEnoughToSnow` at the top block.
    pub cold: bool,
    /// A uniform value in `[0, 1)` for vertical gradients at the top block.
    pub gradient_random: f32,
}

impl SurfaceRules {
    /// The top block for `column`: an index into [`Self::blocks`] (the default block where no
    /// rule applies).
    pub fn top_block(&self, column: &RuleColumn) -> u32 {
        self.rule_block(column).unwrap_or(self.default_block)
    }

    /// The block the rules give `column`, `None` when no rule applies.
    pub fn rule_block(&self, column: &RuleColumn) -> Option<u32> {
        let code = &self.code;
        let mut stack = [0usize; MAX_DEPTH];
        let mut sp = 0usize;
        let mut pc = 0usize;
        loop {
            let op = *code.get(pc)?;
            let failed_end = match op {
                rule_op::BLOCK => return Some(code[pc + 1]),
                rule_op::BANDS => {
                    let offset = round_float(column.noises.get(2).copied().unwrap_or(0.0) * 4.0);
                    let index = column.y.wrapping_add(offset).wrapping_add(192) % 192;
                    return usize::try_from(index)
                        .ok()
                        .and_then(|i| self.bands.get(i).copied());
                }
                rule_op::SEQUENCE => {
                    if sp == MAX_DEPTH {
                        return None;
                    }
                    stack[sp] = code[pc + 2] as usize;
                    sp += 1;
                    pc += 3;
                    continue;
                }
                rule_op::CONDITION => {
                    if self.test(code[pc + 1] as usize, column) {
                        pc += 3;
                        continue;
                    }
                    code[pc + 2] as usize
                }
                _ => pc + 1,
            };
            pc = failed_end;
            // A sequence whose last child failed fails too, at its own end (the same word).
            while sp > 0 && pc == stack[sp - 1] {
                sp -= 1;
            }
            if sp == 0 {
                return None;
            }
        }
    }

    fn test(&self, mut at: usize, c: &RuleColumn) -> bool {
        let code = &self.code;
        let mut negate = false;
        while code[at] == cond_op::NOT {
            negate = !negate;
            at = code[at + 1] as usize;
        }
        let w = |i: usize| code[at + i] as i32;
        let stone_above = 1i32;
        let result = match code[at] {
            cond_op::BIOME => {
                let words = code[at + 1] as usize;
                let word = (c.biome / 32) as usize;
                word < words && (code[at + 2 + word] >> (c.biome % 32)) & 1 == 1
            }
            cond_op::NOISE => {
                let value = c.noises.get(code[at + 1] as usize).copied().unwrap_or(0.0);
                value >= f32::from_bits(code[at + 2]) && value <= f32::from_bits(code[at + 3])
            }
            cond_op::Y_ABOVE => {
                let y = c.y.wrapping_add(if w(3) != 0 { stone_above } else { 0 });
                y >= w(1).wrapping_add(c.depth.wrapping_mul(w(2)))
            }
            cond_op::WATER => {
                c.water_height == i32::MIN
                    || c.y.wrapping_add(if w(3) != 0 { stone_above } else { 0 })
                        >= c.water_height
                            .wrapping_add(w(1))
                            .wrapping_add(c.depth.wrapping_mul(w(2)))
            }
            cond_op::STONE_DEPTH => {
                let stone = if w(4) != 0 {
                    c.stone_below
                } else {
                    stone_above
                };
                let surface = if w(2) != 0 { c.depth } else { 0 };
                let range = w(3);
                let secondary = if range == 0 {
                    0
                } else {
                    let s = c.noises.get(1).copied().unwrap_or(0.0);
                    ((s + 1.0) / 2.0 * range as f32) as i32
                };
                stone
                    <= 1i32
                        .wrapping_add(w(1))
                        .wrapping_add(surface)
                        .wrapping_add(secondary)
            }
            cond_op::GRADIENT => {
                let (low, high) = (w(1), w(2));
                if c.y <= low {
                    true
                } else if c.y >= high {
                    false
                } else {
                    let probability = 1.0 - (c.y - low) as f32 / (high - low) as f32;
                    c.gradient_random < probability
                }
            }
            cond_op::HOLE => c.depth <= 0,
            cond_op::STEEP => c.gradient[0] <= -4 || c.gradient[1] >= 4,
            cond_op::TEMPERATURE => c.cold,
            cond_op::ABOVE_PRELIMINARY => {
                c.y >= (c.preliminary.floor() as i32)
                    .wrapping_add(c.depth)
                    .wrapping_sub(8)
            }
            cond_op::CONSTANT => code[at + 1] != 0,
            _ => false,
        };
        result != negate
    }

    /// `Biome.getTemperature` < 0.15 for program biome `biome` at block height `y`, without the
    /// temperature noise's few blocks of jitter on the snow line (`Biome.getHeightAdjustedTemperature`)
    /// and the frozen modifier's patches (frozen biomes count as cold below the snow line).
    pub fn cold_enough_to_snow(&self, biome: u32, y: i32) -> bool {
        let Some(&[base, frozen]) = self.temperatures.get(biome as usize) else {
            return false;
        };
        let snow_line = self.sea_level + 17;
        let t = if y > snow_line {
            base - (y - snow_line) as f32 * 0.05 / 40.0
        } else {
            base
        };
        t < 0.15 || (frozen > 0.5 && base < 0.2)
    }
}

/// Java's `Math.round(float)`, as the bands' noise offset uses it.
pub fn round_float(value: f32) -> i32 {
    (f64::from(value) + 0.5).floor() as i32
}

/// A deterministic stand-in for vanilla's positional random at a column (`[0, 1)`): the GPU
/// kernel computes the same value.
pub fn column_random(x: i32, z: i32, salt: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (z as u32).wrapping_mul(0x85EB_CA77) ^ salt;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h >> 8) as f32 / 16_777_216.0
}

/// `surface_depth` from the `surface` noise value at the column.
pub fn surface_depth(surface_noise: f32, x: i32, z: i32) -> i32 {
    (f64::from(surface_noise) * 2.75 + 3.0 + f64::from(column_random(x, z, 0x5EED)) * 0.25) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn column(y: i32, biome: u32) -> RuleColumn<'static> {
        RuleColumn {
            y,
            biome,
            water_height: i32::MIN,
            stone_below: 64,
            depth: 3,
            noises: &[0.0, 0.0, 0.0, 0.5],
            preliminary: 60.0,
            gradient: [0, 0],
            cold: false,
            gradient_random: 0.5,
        }
    }

    /// sequence(condition(biome 1, sand), condition(noise 3 in [0.4, 0.6], gravel), grass)
    fn program() -> SurfaceRules {
        program_with(true)
    }

    /// [`program`], without the unconditional grass when `fallback` is false.
    fn program_with(fallback: bool) -> SurfaceRules {
        let mut code = vec![rule_op::SEQUENCE, if fallback { 3 } else { 2 }, 0];
        // Conditions live after the tree; patch their offsets once known.
        let c1 = code.len();
        code.extend([rule_op::CONDITION, 0, 0, rule_op::BLOCK, 1]);
        code[c1 + 2] = code.len() as u32;
        let c2 = code.len();
        code.extend([rule_op::CONDITION, 0, 0, rule_op::BLOCK, 2]);
        code[c2 + 2] = code.len() as u32;
        if fallback {
            code.extend([rule_op::BLOCK, 0]);
        }
        code[2] = code.len() as u32;
        code[c1 + 1] = code.len() as u32;
        code.extend([cond_op::BIOME, 1, 0b10]);
        code[c2 + 1] = code.len() as u32;
        code.extend([cond_op::NOISE, 3, 0.4f32.to_bits(), 0.6f32.to_bits()]);
        SurfaceRules {
            code,
            blocks: vec![
                "minecraft:grass_block".into(),
                "minecraft:sand".into(),
                "minecraft:gravel".into(),
            ],
            sea_level: 63,
            ..Default::default()
        }
    }

    #[test]
    fn the_first_matching_child_of_a_sequence_wins() {
        let p = program();
        assert_eq!(p.rule_block(&column(70, 1)), Some(1));
        assert_eq!(p.rule_block(&column(70, 0)), Some(2));
        let mut c = column(70, 0);
        let quiet = [0.0, 0.0, 0.0, 0.9];
        c.noises = &quiet;
        assert_eq!(p.rule_block(&c), Some(0));
    }

    #[test]
    fn a_sequence_with_no_match_yields_nothing() {
        let p = program_with(false);
        let mut c = column(70, 0);
        let quiet = [0.0, 0.0, 0.0, 0.9];
        c.noises = &quiet;
        assert_eq!(p.rule_block(&c), None);
    }

    #[test]
    fn negations_and_vanilla_formulas() {
        let mut p = program();
        let at = p.code.len() as u32;
        p.code.extend([cond_op::NOT, at + 2, cond_op::HOLE]);
        let mut c = column(70, 0);
        assert!(p.test(at as usize, &c));
        c.depth = 0;
        assert!(!p.test(at as usize, &c));
        let y = p.code.len();
        p.code.extend([cond_op::Y_ABOVE, 62, 1, 0]);
        assert!(p.test(y, &column(65, 0)));
        assert!(!p.test(y, &column(64, 0)));
        let water = p.code.len();
        p.code.extend([cond_op::WATER, (-1i32) as u32, 0, 0]);
        let mut wet = column(60, 0);
        wet.water_height = 63;
        assert!(!p.test(water, &wet));
        wet.y = 62;
        assert!(p.test(water, &wet));
        assert!(p.test(water, &column(10, 0)));
    }

    #[test]
    fn snow_starts_above_the_line_for_temperate_biomes() {
        let p = SurfaceRules {
            temperatures: vec![[0.8, 0.0], [0.25, 0.0], [0.0, 1.0]],
            sea_level: 63,
            ..Default::default()
        };
        assert!(!p.cold_enough_to_snow(0, 300));
        assert!(!p.cold_enough_to_snow(1, 100));
        assert!(p.cold_enough_to_snow(1, 80 + 81));
        assert!(p.cold_enough_to_snow(2, 64));
    }
}
