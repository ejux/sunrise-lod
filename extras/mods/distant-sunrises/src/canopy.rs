//! Stand-in forest canopy for surface-only terrain.
//!
//! Past the feature-generation ring, distant columns are sampled without trees, so forests read
//! as bare grass. Forest biomes get leaf crowns on a jittered grid instead: one crown per cell,
//! a few blocks above the ground, in the biome's leaf block. Coarse columns (step >= 4) use the
//! crown coverage as a probability, so the canopy keeps the same density from afar.

/// How a biome's stand-in trees look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanopyKind {
    /// Leaf block (`minecraft:<name>`).
    pub leaves: &'static str,
    /// Grid cell size in blocks: one tree per cell.
    pub spacing: i32,
    /// Crown radius in blocks (Chebyshev with clipped corners).
    pub radius: i32,
    /// Leaf layer above the top block, `[lo, hi)` blocks.
    pub height: (i32, i32),
}

/// The stand-in canopy of a vanilla biome, or `None` for biomes without dense trees.
pub fn canopy_for_biome(biome: &str) -> Option<CanopyKind> {
    let name = biome.strip_prefix("minecraft:").unwrap_or(biome);
    let kind = |leaves, spacing, radius, height| {
        Some(CanopyKind {
            leaves,
            spacing,
            radius,
            height,
        })
    };
    match name {
        "forest" | "flower_forest" => kind("oak_leaves", 6, 2, (3, 7)),
        "windswept_forest" => kind("spruce_leaves", 7, 2, (3, 8)),
        "birch_forest" => kind("birch_leaves", 6, 2, (4, 8)),
        "old_growth_birch_forest" => kind("birch_leaves", 6, 2, (8, 13)),
        "dark_forest" => kind("dark_oak_leaves", 5, 2, (4, 8)),
        "taiga" | "snowy_taiga" => kind("spruce_leaves", 7, 2, (2, 9)),
        "old_growth_pine_taiga" | "old_growth_spruce_taiga" => {
            kind("spruce_leaves", 7, 2, (6, 16))
        }
        "jungle" | "bamboo_jungle" => kind("jungle_leaves", 6, 3, (5, 11)),
        "sparse_jungle" => kind("jungle_leaves", 11, 2, (4, 8)),
        "cherry_grove" => kind("cherry_leaves", 9, 3, (4, 8)),
        "mangrove_swamp" => kind("mangrove_leaves", 7, 3, (4, 9)),
        "swamp" => kind("oak_leaves", 11, 2, (3, 7)),
        "savanna" | "savanna_plateau" => kind("acacia_leaves", 16, 2, (5, 7)),
        _ => None,
    }
}

fn hash(x: i32, z: i32, salt: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (z as u32).wrapping_mul(0x85EB_CA77) ^ salt;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^ (h >> 15)
}

fn in_crown(dx: i32, dz: i32, radius: i32) -> bool {
    let (ax, az) = (dx.abs(), dz.abs());
    ax <= radius && az <= radius && !(ax == radius && az == radius)
}

/// Fraction of ground the crowns cover, for coarse columns.
fn coverage(kind: CanopyKind) -> f64 {
    let side = 2 * kind.radius + 1;
    let area = side * side - 4;
    (f64::from(area) / f64::from(kind.spacing * kind.spacing)).min(0.95)
}

/// Narrowest ring cell that may carry the raised canopy.
///
/// A 5-8 block raise on a cell narrower than this reads as a wall of one-cell-wide green
/// stripes rather than a forest, because every crown edge becomes a vertical face at the
/// sampling resolution. Finer rings tint the ground with the leaf colour instead.
pub const RAISED_CANOPY_MIN_STEP: i32 = 4;

/// The leaf run of the far ring's stand-in canopy: [`canopy_run`] with the raise only on cells
/// at least [`RAISED_CANOPY_MIN_STEP`] wide (`None` on finer cells, which tint instead).
pub fn raised_canopy_run(
    kind: CanopyKind,
    bx: i32,
    bz: i32,
    step: i32,
    top: i32,
) -> Option<(i32, i32)> {
    if step < RAISED_CANOPY_MIN_STEP {
        return None;
    }
    canopy_run(kind, bx, bz, step, top)
}

/// The leaf run `[y0, y1)` above a land column whose top block ends at `top` (exclusive), for
/// the `step`-wide column at `(bx, bz)`; `None` where no crown covers it.
pub fn canopy_run(kind: CanopyKind, bx: i32, bz: i32, step: i32, top: i32) -> Option<(i32, i32)> {
    let covered = if step >= 4 {
        let roll = f64::from(hash(bx, bz, 0x51ED) >> 8) / f64::from(1u32 << 24);
        roll < coverage(kind)
    } else {
        let s = kind.spacing;
        let (cx, cz) = (bx.div_euclid(s), bz.div_euclid(s));
        (-1..=1).any(|ox| {
            (-1..=1).any(|oz| {
                let (gx, gz) = (cx + ox, cz + oz);
                let h = hash(gx, gz, 0x7EE5);
                let tx = gx * s + (h % s as u32) as i32;
                let tz = gz * s + ((h >> 8) % s as u32) as i32;
                in_crown(bx - tx, bz - tz, kind.radius)
            })
        })
    };
    covered.then_some((top + kind.height.0, top + kind.height.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forest_biomes_have_canopy_and_plains_do_not() {
        assert_eq!(canopy_for_biome("minecraft:forest").unwrap().leaves, "oak_leaves");
        assert!(canopy_for_biome("minecraft:plains").is_none());
        assert!(canopy_for_biome("minecraft:ocean").is_none());
    }

    #[test]
    fn fine_and_coarse_coverage_roughly_agree() {
        let kind = canopy_for_biome("forest").unwrap();
        let n = 256;
        let count = |step: i32| {
            let mut c = 0;
            for x in 0..n {
                for z in 0..n {
                    c += canopy_run(kind, x * step, z * step, step, 64).is_some() as i32;
                }
            }
            f64::from(c) / f64::from(n * n)
        };
        let (fine, coarse) = (count(1), count(8));
        assert!(fine > 0.3 && fine < 0.95, "fine {fine}");
        assert!((fine - coarse).abs() < 0.25, "fine {fine} coarse {coarse}");
    }

    #[test]
    fn raised_canopy_needs_four_block_cells() {
        let kind = canopy_for_biome("minecraft:forest").unwrap();
        assert_eq!(raised_canopy_run(kind, 0, 0, 1, 70), None);
        assert_eq!(raised_canopy_run(kind, 0, 0, 2, 70), None);
        let hit = (0..16)
            .flat_map(|x| (0..16).map(move |z| (x * 4, z * 4)))
            .find_map(|(x, z)| raised_canopy_run(kind, x, z, 4, 70))
            .unwrap();
        assert_eq!(hit, (73, 77));
    }

    #[test]
    fn run_sits_above_the_top_block() {
        let kind = canopy_for_biome("forest").unwrap();
        let hit = (0..64)
            .flat_map(|x| (0..64).map(move |z| (x, z)))
            .find_map(|(x, z)| canopy_run(kind, x, z, 1, 70))
            .unwrap();
        assert_eq!(hit, (73, 77));
    }
}
