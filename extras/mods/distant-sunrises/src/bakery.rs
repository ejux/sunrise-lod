//! Model bakery: every block state becomes a compact model of six faces, each a
//! `FACE_GRID`×`FACE_GRID` square of colour texels seen from that side, plus the per-block
//! properties the mesher (`ModelMeta`) and the quad shaders (`pipeline::model_words`) need.
//!
//! A face is sampled by projecting the model's quads that face that way onto the block side and
//! keeping, per sample point, the top-most quad whose texel is not transparent (so overlays such
//! as the grass block's tinted side overlay land on top of their base quad). Identical models
//! share one id, and identical face texel squares share one atlas tile.

use crate::octree::Face;
use std::collections::HashMap;

/// Texels per side of one baked face.
pub const FACE_GRID: usize = 8;
const TEXELS: usize = FACE_GRID * FACE_GRID;
/// Sample points per texel side (2×2 point samples per texel).
const SUB: usize = 2;

pub const MODEL_TRANSLUCENT: u8 = 1 << 0;
pub const MODEL_FULLY_OPAQUE: u8 = 1 << 1;
pub const MODEL_BIOME_COLOURED: u8 = 1 << 2;
pub const MODEL_FLUID: u8 = 1 << 3;
pub const MODEL_CULLS_SAME: u8 = 1 << 4;
pub const MODEL_CONTAINS_FLUID: u8 = 1 << 5;
pub const MODEL_PACK_SKIP_PLANT: u8 = 1 << 6;

/// Texel alpha of an opaque texel that takes the face's tint on a partially tinted face; other
/// opaque texels are 255. Any alpha below 128 is see-through.
pub const TINTED_TEXEL_ALPHA: u8 = 254;

/// Largest model id the quad record can carry.
const MAX_MODELS: usize = crate::mesh::MAX_QUAD_MODEL_ID as usize + 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FluidKind {
    Water,
    Lava,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BakeQuad {
    pub positions: [[f32; 3]; 4],
    pub uvs: [[f32; 2]; 4],
    pub sprite: String,
    pub facing: Face,
    pub tint_index: i32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BakeRequest {
    pub block_id: u32,
    pub name: String,
    pub quads: Vec<BakeQuad>,
    pub fluid: Option<FluidKind>,
    pub translucent: bool,
    /// Shader-pack `block.properties` id; `None` unmapped.
    pub mc_entity: Option<i32>,
    pub light_emission: u8,
}

pub trait SpriteSource {
    fn sprite_pixels(&self, sprite: &str) -> Result<SpritePixels, SpriteError>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpritePixels {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpriteError {
    NoSuchSprite,
}

/// Which colour a face's tinted texels are multiplied by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BakedTint {
    #[default]
    None,
    Grass,
    Foliage,
    Water,
    Constant([u8; 3]),
}

impl BakedTint {
    /// GPU tint kind: 0 none, 1 grass, 2 foliage, 3 water, 4 constant.
    pub const fn kind(self) -> u32 {
        match self {
            BakedTint::None => 0,
            BakedTint::Grass => 1,
            BakedTint::Foliage => 2,
            BakedTint::Water => 3,
            BakedTint::Constant(_) => 4,
        }
    }
}

/// One baked face.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BakedFace {
    pub exists: bool,
    pub occludes: bool,
    /// Some texel is see-through (alpha < 128).
    pub cutout: bool,
    pub tint: BakedTint,
    /// Only the texels with [`TINTED_TEXEL_ALPHA`] take the tint.
    pub partial_tint: bool,
    /// Packed RGBA texels (`pack_rgba`), row `b` of the face's second in-plane axis, column `a`
    /// of its first (`mesh::slice_voxel`'s axes). Untinted colours.
    pub texels: [u32; TEXELS],
    /// Average colour of the covered texels (of the untinted ones on a partially tinted face),
    /// alpha the mean coverage.
    pub average: [u8; 4],
    /// Partially tinted faces: average of the tinted texels and their share (0..=255) of the
    /// covered texels.
    pub tinted_average: [u8; 3],
    pub tinted_share: u8,
    /// Atlas tile shared by every face with these texels; `None` for a flat face.
    pub tile: Option<u32>,
}

impl Default for BakedFace {
    fn default() -> Self {
        Self {
            exists: false,
            occludes: false,
            cutout: false,
            tint: BakedTint::None,
            partial_tint: false,
            texels: [0; TEXELS],
            average: [0; 4],
            tinted_average: [0; 3],
            tinted_share: 0,
            tile: None,
        }
    }
}

/// One distinct model, as `pipeline::model_words` reads it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct BakedModel {
    pub faces: [BakedFace; 6],
    pub flags: u8,
    /// Vanilla directional face shading applies.
    pub shade: bool,
    /// `crate::colors::classify_dh_material`.
    pub dh_material: u8,
    pub mc_entity: i32,
    pub light_emission: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelMeta {
    pub model_id: u32,
    pub flags: u8,
    pub face_exists: u8,
    pub face_occludes: u8,
    pub light_emission: u8,
}

impl ModelMeta {
    pub const EMPTY: ModelMeta = ModelMeta {
        model_id: 0,
        flags: 0,
        face_exists: 0,
        face_occludes: 0,
        light_emission: 0,
    };
    pub fn is_empty(&self) -> bool {
        self.face_exists & 0x3F == 0 && !self.contains_fluid()
    }
    pub fn has_face(&self, face: Face) -> bool {
        self.face_exists & (1 << face.id()) != 0
    }
    pub fn face_occludes(&self, face: Face) -> bool {
        self.face_occludes & (1 << face.id()) != 0
    }
    pub fn translucent(&self) -> bool {
        self.flags & MODEL_TRANSLUCENT != 0
    }
    pub fn fluid(&self) -> bool {
        self.flags & MODEL_FLUID != 0
    }
    pub fn contains_fluid(&self) -> bool {
        self.flags & MODEL_CONTAINS_FLUID != 0
    }
    pub fn culls_same(&self) -> bool {
        self.flags & MODEL_CULLS_SAME != 0
    }
    pub fn biome_coloured(&self) -> bool {
        self.flags & MODEL_BIOME_COLOURED != 0
    }
}

pub trait ModelLookup {
    fn meta(&self, block_id: u32) -> ModelMeta;
    fn water_model_id(&self) -> Option<u32>;
}

/// A plain `block id -> meta` function, with no water model.
impl<F: Fn(u32) -> ModelMeta> ModelLookup for F {
    fn meta(&self, block_id: u32) -> ModelMeta {
        self(block_id)
    }
    fn water_model_id(&self) -> Option<u32> {
        None
    }
}

/// Little-endian RGBA: `r | g << 8 | b << 16 | a << 24` (GLSL `unpackUnorm4x8`).
pub fn pack_rgba(rgba: [u8; 4]) -> u32 {
    u32::from_le_bytes(rgba)
}

fn unpack_rgba(v: u32) -> [u8; 4] {
    v.to_le_bytes()
}

fn base_name(name: &str) -> &str {
    let name = name.split('[').next().unwrap_or(name);
    name.strip_prefix("minecraft:").unwrap_or(name)
}

/// Whether a block state renders translucent (blended) by default.
pub fn default_translucent(name: &str) -> bool {
    let b = base_name(name);
    matches!(
        b,
        "water"
            | "ice"
            | "frosted_ice"
            | "slime_block"
            | "honey_block"
            | "tinted_glass"
            | "nether_portal"
            | "bubble_column"
    ) || b.ends_with("stained_glass")
        || b.ends_with("stained_glass_pane")
}

fn contains_fluid(name: &str) -> bool {
    matches!(
        base_name(name),
        "kelp" | "kelp_plant" | "seagrass" | "tall_seagrass" | "bubble_column"
    ) || name.contains("waterlogged=true")
}

fn culls_same(name: &str) -> bool {
    let b = base_name(name);
    b.contains("glass") || b.ends_with("leaves") || b.ends_with("ice") || b == "water"
}

#[derive(Default)]
pub struct BakedModelTable {
    /// Indexed by model id; entry 0 is the never-drawn "none" model.
    models: Vec<BakedModel>,
    by_model: HashMap<BakedModel, u32>,
    metas: Vec<ModelMeta>,
    tiles: HashMap<[u32; TEXELS], u32>,
    sprites: HashMap<String, Option<SpritePixels>>,
}

/// A request quad projected onto one face: in-plane corners, depth towards the viewer, UVs.
struct Projected<'a> {
    ab: [[f32; 2]; 4],
    depth: [f32; 4],
    uv: [[f32; 2]; 4],
    sprite: Option<&'a SpritePixels>,
    tinted: bool,
}

/// In-plane axes of a face (`mesh::slice_voxel`'s `a`, `b`).
const fn face_axes(face: Face) -> (usize, usize) {
    match face.world_axis() {
        0 => (2, 1),
        1 => (0, 2),
        _ => (0, 1),
    }
}

impl BakedModelTable {
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// Number of model slots, including the "none" model 0 once anything was baked; model ids
    /// run `1..len()`.
    pub fn len(&self) -> usize {
        self.models.len()
    }

    pub fn is_empty(&self) -> bool {
        self.models.len() <= 1
    }

    pub fn model(&self, index: u32) -> Option<&BakedModel> {
        self.models.get(index as usize)
    }

    pub fn meta_for(&self, block_id: u32) -> ModelMeta {
        if block_id == 0 {
            return ModelMeta::EMPTY;
        }
        self.metas
            .get(block_id as usize)
            .copied()
            .unwrap_or(ModelMeta::EMPTY)
    }

    pub fn bake(&mut self, request: &BakeRequest, sprites: &dyn SpriteSource) {
        if request.block_id == 0 {
            return;
        }
        if self.models.is_empty() {
            self.models.push(BakedModel::default());
        }
        let model = self.bake_model(request, sprites);
        let (exists, occludes) = model.faces.iter().enumerate().fold((0u8, 0u8), |(e, o), (i, f)| {
            (e | (u8::from(f.exists) << i), o | (u8::from(f.occludes) << i))
        });
        let model_id = if exists == 0 {
            0
        } else if let Some(&id) = self.by_model.get(&model) {
            id
        } else if self.models.len() < MAX_MODELS {
            let id = self.models.len() as u32;
            self.by_model.insert(model.clone(), id);
            self.models.push(model.clone());
            id
        } else {
            // The quad record cannot name more models: leave the state undrawn rather than wrap.
            log::warn!("distantsunrises: model table full, {} not drawn", request.name);
            0
        };
        let meta = if model_id == 0 && model.flags & MODEL_CONTAINS_FLUID == 0 {
            ModelMeta::EMPTY
        } else {
            ModelMeta {
                model_id,
                flags: model.flags,
                face_exists: if model_id == 0 { 0 } else { exists },
                face_occludes: if model_id == 0 { 0 } else { occludes },
                light_emission: model.light_emission,
            }
        };
        let i = request.block_id as usize;
        if self.metas.len() <= i {
            self.metas.resize(i + 1, ModelMeta::EMPTY);
        }
        self.metas[i] = meta;
    }

    fn sprite(&mut self, name: &str, sprites: &dyn SpriteSource) {
        if !self.sprites.contains_key(name) {
            let px = sprites.sprite_pixels(name).ok().filter(|p| {
                p.width > 0 && p.height > 0 && p.rgba.len() >= (p.width * p.height * 4) as usize
            });
            self.sprites.insert(name.to_owned(), px);
        }
    }

    fn bake_model(&mut self, req: &BakeRequest, sprites: &dyn SpriteSource) -> BakedModel {
        let name = req.name.as_str();
        // The colour helpers match plain block names, without state properties.
        let block = base_name(name);
        let source = crate::colors::tint_source_for_block(block);
        let tint = match source {
            crate::colors::TintSource::None => BakedTint::None,
            crate::colors::TintSource::Grass => BakedTint::Grass,
            crate::colors::TintSource::Foliage => BakedTint::Foliage,
            crate::colors::TintSource::Water => BakedTint::Water,
            crate::colors::TintSource::Fixed(c) => BakedTint::Constant(c),
        };
        let mut flags = 0u8;
        if req.translucent {
            flags |= MODEL_TRANSLUCENT;
        }
        if contains_fluid(name) {
            flags |= MODEL_CONTAINS_FLUID;
        }
        if culls_same(name) {
            flags |= MODEL_CULLS_SAME;
        }
        if crate::colors::is_skippable_for_lod(block) {
            flags |= MODEL_PACK_SKIP_PLANT;
        }
        let mut faces: [BakedFace; 6] = Default::default();
        if let Some(fluid) = req.fluid {
            flags |= MODEL_FLUID | MODEL_CULLS_SAME;
            let (sprite, flat, tint) = match fluid {
                FluidKind::Water => {
                    flags |= MODEL_TRANSLUCENT | MODEL_BIOME_COLOURED;
                    ("minecraft:block/water_still", crate::resource_colors::water_still_rgba(), BakedTint::Water)
                }
                FluidKind::Lava => ("minecraft:block/lava_still", [207, 92, 20, 255], BakedTint::None),
            };
            self.sprite(sprite, sprites);
            let px = self.sprites[sprite].as_ref();
            for face in Face::ALL {
                let f = &mut faces[face as usize];
                f.exists = true;
                f.tint = tint;
                for (t, texel) in f.texels.iter_mut().enumerate() {
                    let rgba = px.map_or(flat, |p| {
                        let [u, v] = [(t % FACE_GRID) as f32 + 0.5, (t / FACE_GRID) as f32 + 0.5];
                        sample(p, [u / FACE_GRID as f32, v / FACE_GRID as f32])
                    });
                    // Water keeps its translucency; lava is solid.
                    let a = if fluid == FluidKind::Water { rgba[3].max(1) } else { 255 };
                    *texel = pack_rgba([rgba[0], rgba[1], rgba[2], a]);
                }
                f.occludes = fluid == FluidKind::Lava;
                finish_face(f);
            }
        } else {
            for q in &req.quads {
                self.sprite(&q.sprite, sprites);
            }
            for face in Face::ALL {
                let f = self.bake_face(req, face, tint);
                faces[face as usize] = f;
            }
        }
        if flags & MODEL_TRANSLUCENT != 0 {
            for f in &mut faces {
                f.occludes = false;
            }
        } else if req.fluid.is_none() && block.contains("leaves") {
            // The flat colour stands for the whole face far away: its holes show darker leaves.
            for f in faces.iter_mut().filter(|f| f.exists && f.cutout) {
                let k = crate::colors::leaf_hole_factor(f32::from(f.average[3]) / 255.0);
                let dim = |c: u8| (f32::from(c) * k).round() as u8;
                for c in 0..3 {
                    f.average[c] = dim(f.average[c]);
                    f.tinted_average[c] = dim(f.tinted_average[c]);
                }
            }
        }
        if faces.iter().all(|f| f.occludes) {
            flags |= MODEL_FULLY_OPAQUE;
        }
        if faces
            .iter()
            .any(|f| f.exists && matches!(f.tint, BakedTint::Grass | BakedTint::Foliage | BakedTint::Water))
        {
            flags |= MODEL_BIOME_COLOURED;
        }
        for f in &mut faces {
            if f.exists && !is_flat(f) {
                let next = self.tiles.len() as u32;
                f.tile = Some(*self.tiles.entry(f.texels).or_insert(next));
            }
        }
        BakedModel {
            faces,
            flags,
            shade: req.light_emission < 15,
            dh_material: crate::colors::classify_dh_material(block),
            mc_entity: req.mc_entity.unwrap_or(0),
            light_emission: req.light_emission.min(15),
        }
    }

    fn bake_face(&self, req: &BakeRequest, face: Face, tint: BakedTint) -> BakedFace {
        let (ax, bx) = face_axes(face);
        let k = face.world_axis();
        let sign = if face.is_positive() { 1.0 } else { -1.0 };
        let side = if face.is_positive() { 1.0 } else { 0.0 };
        let quads: Vec<Projected<'_>> = req
            .quads
            .iter()
            .filter(|q| q.facing == face)
            .map(|q| Projected {
                ab: q.positions.map(|p| [p[ax], p[bx]]),
                depth: q.positions.map(|p| p[k] * sign),
                uv: q.uvs,
                sprite: self.sprites.get(&q.sprite).and_then(Option::as_ref),
                tinted: q.tint_index >= 0 && tint != BakedTint::None,
            })
            .collect();
        let mut f = BakedFace {
            tint,
            ..BakedFace::default()
        };
        if quads.is_empty() {
            return f;
        }
        let mut flush_opaque = true;
        let mut any_tinted = false;
        let mut any_untinted = false;
        const N: f32 = (FACE_GRID * SUB) as f32;
        for t in 0..TEXELS {
            let (ti, tj) = (t % FACE_GRID, t / FACE_GRID);
            let (mut rgb, mut alpha, mut tinted) = ([0f32; 3], 0f32, 0u32);
            for s in 0..SUB * SUB {
                let p = [
                    ((ti * SUB + s % SUB) as f32 + 0.5) / N,
                    ((tj * SUB + s / SUB) as f32 + 0.5) / N,
                ];
                // Top-most visible sample: largest depth, later quads winning ties.
                let mut best: Option<(f32, [u8; 4], bool)> = None;
                for q in &quads {
                    let Some((d, uv)) = hit(q, p) else { continue };
                    let rgba = q.sprite.map_or([160, 160, 160, 255], |s| sample(s, uv));
                    if rgba[3] < 8 {
                        continue;
                    }
                    if best.is_none_or(|(bd, _, _)| d >= bd - 1e-4) {
                        best = Some((d, rgba, q.tinted));
                    }
                }
                match best {
                    Some((d, rgba, tq)) => {
                        let a = f32::from(rgba[3]) / 255.0;
                        for c in 0..3 {
                            rgb[c] += f32::from(rgba[c]) * a;
                        }
                        alpha += a;
                        tinted += u32::from(tq);
                        if rgba[3] < 250 || (d - side * sign).abs() > 1e-3 {
                            flush_opaque = false;
                        }
                    }
                    None => flush_opaque = false,
                }
            }
            let a = alpha / (SUB * SUB) as f32;
            if alpha > 0.0 {
                f.exists = true;
            }
            let colour = if alpha > 0.0 {
                rgb.map(|c| (c / alpha).round().clamp(0.0, 255.0) as u8)
            } else {
                [0; 3]
            };
            let tinted = tinted * 2 > (SUB * SUB) as u32;
            if a >= 0.5 {
                if tinted {
                    any_tinted = true;
                } else {
                    any_untinted = true;
                }
            }
            let a8 = if req.translucent {
                (a * 255.0).round() as u8
            } else if a >= 0.5 {
                if tinted { TINTED_TEXEL_ALPHA } else { 255 }
            } else {
                0
            };
            f.texels[t] = pack_rgba([colour[0], colour[1], colour[2], a8]);
        }
        if !any_tinted {
            f.tint = BakedTint::None;
        }
        f.partial_tint = any_tinted && any_untinted;
        f.occludes = f.exists && flush_opaque;
        finish_face(&mut f);
        f
    }
}

/// Fills cutout and the averages from the texels.
fn finish_face(f: &mut BakedFace) {
    let (mut sum, mut n, mut tsum, mut tn, mut a_sum) = ([0u32; 3], 0u32, [0u32; 3], 0u32, 0u32);
    for &t in &f.texels {
        let c = unpack_rgba(t);
        a_sum += u32::from(c[3]);
        f.cutout |= c[3] < 128;
        if c[3] == 0 {
            continue;
        }
        if f.partial_tint && c[3] == TINTED_TEXEL_ALPHA {
            (0..3).for_each(|i| tsum[i] += u32::from(c[i]));
            tn += 1;
        } else {
            (0..3).for_each(|i| sum[i] += u32::from(c[i]));
            n += 1;
        }
    }
    let avg = |s: [u32; 3], n: u32| s.map(|v| (v / n.max(1)) as u8);
    let a = avg(sum, n);
    f.average = [a[0], a[1], a[2], (a_sum / TEXELS as u32) as u8];
    if f.partial_tint {
        f.tinted_average = avg(tsum, tn);
        f.tinted_share = ((tn * 255) / (n + tn).max(1)) as u8;
    }
}

fn is_flat(f: &BakedFace) -> bool {
    f.texels.iter().all(|&t| t == f.texels[0])
}

/// Whether `p` lies on quad `q` (as two triangles); its depth and UV there.
fn hit(q: &Projected<'_>, p: [f32; 2]) -> Option<(f32, [f32; 2])> {
    for (i, j, k) in [(0, 1, 2), (0, 2, 3)] {
        let (a, b, c) = (q.ab[i], q.ab[j], q.ab[k]);
        let den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        if den.abs() < 1e-6 {
            continue;
        }
        let w0 = ((b[1] - c[1]) * (p[0] - c[0]) + (c[0] - b[0]) * (p[1] - c[1])) / den;
        let w1 = ((c[1] - a[1]) * (p[0] - c[0]) + (a[0] - c[0]) * (p[1] - c[1])) / den;
        let w2 = 1.0 - w0 - w1;
        const E: f32 = -1e-4;
        if w0 >= E && w1 >= E && w2 >= E {
            let d = w0 * q.depth[i] + w1 * q.depth[j] + w2 * q.depth[k];
            let uv = [0, 1].map(|n| w0 * q.uv[i][n] + w1 * q.uv[j][n] + w2 * q.uv[k][n]);
            return Some((d, uv));
        }
    }
    None
}

/// Nearest sprite pixel at `uv` (0..1 across the sprite).
fn sample(s: &SpritePixels, uv: [f32; 2]) -> [u8; 4] {
    let x = ((uv[0].clamp(0.0, 0.9999) * s.width as f32) as u32).min(s.width - 1);
    let y = ((uv[1].clamp(0.0, 0.9999) * s.height as f32) as u32).min(s.height - 1);
    let i = ((y * s.width + x) * 4) as usize;
    [s.rgba[i], s.rgba[i + 1], s.rgba[i + 2], s.rgba[i + 3]]
}

/// Grass, foliage and water colours per biome id, for the quad shaders.
pub struct BiomeTintTable {
    rows: Vec<BiomeTintRow>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BiomeTintRow {
    pub grass: u32,
    pub foliage: u32,
    pub water: u32,
}

impl BiomeTintTable {
    pub fn build(names: &[&str], water: impl Fn(&str) -> Option<u32>) -> Self {
        let rgb = |c: [u8; 3]| pack_rgba([c[0], c[1], c[2], 255]);
        let rows = names
            .iter()
            .map(|&name| {
                let t = crate::colors::BiomeTints::for_biome(name, water(name));
                BiomeTintRow {
                    grass: rgb(t.grass),
                    foliage: rgb(t.foliage),
                    water: rgb(t.water),
                }
            })
            .collect();
        Self { rows }
    }

    pub fn gpu_rows(&self) -> &[BiomeTintRow] {
        &self.rows
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Sprites: every name resolves to a 16×16 solid colour, except `missing` and the ones given.
    pub(crate) struct Sprites(pub HashMap<&'static str, SpritePixels>);

    impl SpriteSource for Sprites {
        fn sprite_pixels(&self, sprite: &str) -> Result<SpritePixels, SpriteError> {
            if sprite.contains("missing") {
                return Err(SpriteError::NoSuchSprite);
            }
            Ok(self.0.get(sprite).cloned().unwrap_or_else(|| solid([120, 120, 120, 255])))
        }
    }

    pub(crate) fn solid(c: [u8; 4]) -> SpritePixels {
        SpritePixels {
            width: 16,
            height: 16,
            rgba: c.iter().copied().cycle().take(16 * 16 * 4).collect(),
        }
    }

    /// Axis-aligned quad of a box `[lo, hi]` on `face`.
    fn box_quad(lo: [f32; 3], hi: [f32; 3], face: Face, sprite: &str, tint: i32) -> BakeQuad {
        let k = face.world_axis();
        let (a, b) = face_axes(face);
        let plane = if face.is_positive() { hi[k] } else { lo[k] };
        let corner = |ua: f32, ub: f32| {
            let mut p = [0.0; 3];
            p[k] = plane;
            p[a] = ua;
            p[b] = ub;
            p
        };
        BakeQuad {
            positions: [
                corner(lo[a], lo[b]),
                corner(hi[a], lo[b]),
                corner(hi[a], hi[b]),
                corner(lo[a], hi[b]),
            ],
            uvs: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            sprite: sprite.into(),
            facing: face,
            tint_index: tint,
        }
    }

    fn cuboid(lo: [f32; 3], hi: [f32; 3], sprite: &str, tint: i32) -> Vec<BakeQuad> {
        Face::ALL.iter().map(|&f| box_quad(lo, hi, f, sprite, tint)).collect()
    }

    fn req(id: u32, name: &str, quads: Vec<BakeQuad>) -> BakeRequest {
        BakeRequest {
            block_id: id,
            name: name.into(),
            quads,
            fluid: None,
            translucent: default_translucent(name),
            mc_entity: None,
            light_emission: 0,
        }
    }

    /// Whole 2×2-pixel cells (one baked texel each) see-through in a diagonal pattern.
    fn holes() -> SpritePixels {
        let mut s = solid([40, 120, 30, 255]);
        for i in 0..256 {
            let (x, y) = (i % 16 / 2, i / 16 / 2);
            if (x + y) % 3 == 0 {
                s.rgba[i * 4 + 3] = 0;
            }
        }
        s
    }

    fn table() -> (BakedModelTable, Sprites) {
        let mut sprites = HashMap::new();
        sprites.insert("leaves", holes());
        let mut overlay = solid([150, 150, 150, 255]);
        for i in 128..256 {
            overlay.rgba[i * 4 + 3] = 0; // lower half transparent
        }
        sprites.insert("overlay", overlay);
        sprites.insert("glass", holes());
        (BakedModelTable::default(), Sprites(sprites))
    }

    const FULL: ([f32; 3], [f32; 3]) = ([0.0; 3], [1.0; 3]);

    #[test]
    fn stone_is_a_fully_opaque_cube() {
        let (mut t, s) = table();
        t.bake(&req(1, "minecraft:stone", cuboid(FULL.0, FULL.1, "stone", -1)), &s);
        let m = t.meta_for(1);
        assert_eq!((m.face_exists, m.face_occludes), (0x3F, 0x3F));
        assert!(m.flags & MODEL_FULLY_OPAQUE != 0 && m.model_id != 0);
        assert!(!m.translucent() && !m.biome_coloured());
    }

    #[test]
    fn bottom_slab_occludes_only_its_bottom() {
        let (mut t, s) = table();
        t.bake(
            &req(1, "minecraft:stone_slab[type=bottom]", cuboid([0.0; 3], [1.0, 0.5, 1.0], "stone", -1)),
            &s,
        );
        let m = t.meta_for(1);
        assert_eq!(m.face_exists, 0x3F);
        assert_eq!(m.face_occludes, 1 << Face::NegY.id());
        assert!(m.flags & MODEL_FULLY_OPAQUE == 0);
    }

    #[test]
    fn leaves_are_biome_coloured_cutout_and_never_occlude() {
        let (mut t, s) = table();
        t.bake(&req(1, "minecraft:oak_leaves[persistent=false]", cuboid(FULL.0, FULL.1, "leaves", 0)), &s);
        let m = t.meta_for(1);
        assert!(m.biome_coloured() && m.face_occludes == 0 && m.face_exists == 0x3F);
        let model = t.model(m.model_id).unwrap();
        assert!(model.faces.iter().all(|f| f.cutout && f.tint == BakedTint::Foliage));
    }

    #[test]
    fn a_leaf_faces_flat_colour_counts_its_holes_as_shaded_leaves() {
        let (mut t, s) = table();
        t.bake(&req(1, "minecraft:oak_leaves", cuboid(FULL.0, FULL.1, "leaves", 0)), &s);
        t.bake(&req(2, "minecraft:glass", cuboid(FULL.0, FULL.1, "leaves", -1)), &s);
        let leaf = t.model(t.meta_for(1).model_id).unwrap().faces[Face::PosY as usize].average;
        let glass = t.model(t.meta_for(2).model_id).unwrap().faces[Face::PosY as usize].average;
        // Same texels: same coverage (tinted texels carry alpha 254, hence the slack), and glass
        // keeps the plain average of its covered texels.
        assert!(leaf[3].abs_diff(glass[3]) <= 1);
        assert_eq!(&glass[..3], &[40, 120, 30]);
        let k = crate::colors::leaf_hole_factor(f32::from(leaf[3]) / 255.0);
        assert!(k < 1.0);
        assert_eq!(&leaf[..3], &[40, 120, 30].map(|c: u8| (f32::from(c) * k).round() as u8));
    }

    #[test]
    fn glass_culls_same_and_does_not_occlude() {
        let (mut t, s) = table();
        t.bake(&req(1, "minecraft:glass", cuboid(FULL.0, FULL.1, "glass", -1)), &s);
        let m = t.meta_for(1);
        assert!(m.culls_same() && m.face_occludes == 0);
    }

    #[test]
    fn water_is_a_translucent_biome_coloured_fluid() {
        let (mut t, s) = table();
        let mut r = req(1, "minecraft:water[level=0]", Vec::new());
        r.fluid = Some(FluidKind::Water);
        t.bake(&r, &s);
        let m = t.meta_for(1);
        assert!(m.fluid() && m.translucent() && m.culls_same() && m.biome_coloured());
        assert_eq!((m.face_exists, m.face_occludes), (0x3F, 0));
        assert!(!t.model(m.model_id).unwrap().faces[0].cutout);
    }

    #[test]
    fn kelp_contains_fluid_and_has_no_top() {
        let (mut t, s) = table();
        // A cross model: two diagonal planes, facing sideways.
        let diag = |facing: Face, a: [f32; 3], b: [f32; 3]| BakeQuad {
            positions: [a, [b[0], a[1], b[2]], [b[0], 1.0, b[2]], [a[0], 1.0, a[2]]],
            uvs: [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            sprite: "kelp".into(),
            facing,
            tint_index: -1,
        };
        let quads = vec![
            diag(Face::NegZ, [0.1, 0.0, 0.1], [0.9, 0.0, 0.9]),
            diag(Face::PosX, [0.1, 0.0, 0.9], [0.9, 0.0, 0.1]),
        ];
        t.bake(&req(1, "minecraft:kelp[age=3]", quads), &s);
        let m = t.meta_for(1);
        assert!(m.contains_fluid() && !m.has_face(Face::PosY) && !m.is_empty());
        assert!(m.has_face(Face::NegZ));
    }

    #[test]
    fn grass_block_side_is_partially_tinted() {
        let (mut t, s) = table();
        let mut quads = cuboid(FULL.0, FULL.1, "dirt", -1);
        quads[Face::PosY as usize].tint_index = 0;
        for f in [Face::NegZ, Face::PosZ, Face::NegX, Face::PosX] {
            quads.push(box_quad(FULL.0, FULL.1, f, "overlay", 0));
        }
        t.bake(&req(1, "minecraft:grass_block[snowy=false]", quads), &s);
        let m = t.meta_for(1);
        let model = t.model(m.model_id).unwrap();
        let side = &model.faces[Face::NegZ as usize];
        assert!(side.partial_tint && side.tint == BakedTint::Grass && side.occludes);
        assert!(side.tinted_share > 0 && side.tinted_share < 255);
        let top = &model.faces[Face::PosY as usize];
        assert!(!top.partial_tint && top.tint == BakedTint::Grass);
        assert!(model.faces[Face::NegY as usize].tint == BakedTint::None);
        assert!(m.biome_coloured() && m.face_occludes == 0x3F);
    }

    #[test]
    fn identical_models_share_an_id_and_air_is_empty() {
        let (mut t, s) = table();
        t.bake(&req(1, "minecraft:stone", cuboid(FULL.0, FULL.1, "stone", -1)), &s);
        t.bake(&req(2, "minecraft:stone", cuboid(FULL.0, FULL.1, "stone", -1)), &s);
        t.bake(&req(3, "minecraft:dirt", cuboid(FULL.0, FULL.1, "dirt2", -1)), &s);
        assert_eq!(t.meta_for(1).model_id, t.meta_for(2).model_id);
        assert_eq!(t.meta_for(0), ModelMeta::EMPTY);
        assert_eq!(t.meta_for(99), ModelMeta::EMPTY);
        // Different classification (dh material) or texels make another model.
        assert_ne!(t.meta_for(1).model_id, t.meta_for(3).model_id);
        assert_eq!(t.len(), 3);
    }

    #[test]
    fn missing_sprite_still_bakes_a_flat_face() {
        let (mut t, s) = table();
        t.bake(&req(1, "minecraft:stone", cuboid(FULL.0, FULL.1, "missing", -1)), &s);
        let m = t.meta_for(1);
        assert_eq!(m.face_exists, 0x3F);
        assert!(t.model(m.model_id).unwrap().faces.iter().all(|f| f.tile.is_none()));
    }

    #[test]
    fn bake_time_per_state() {
        let (mut t, s) = table();
        let mut quads = cuboid(FULL.0, FULL.1, "dirt", -1);
        for f in [Face::NegZ, Face::PosZ, Face::NegX, Face::PosX] {
            quads.push(box_quad(FULL.0, FULL.1, f, "overlay", 0));
        }
        let r = req(1, "minecraft:grass_block", quads);
        t.bake(&r, &s);
        let start = std::time::Instant::now();
        for _ in 0..200 {
            t.bake(&r, &s);
        }
        let per = start.elapsed().as_secs_f64() * 1e6 / 200.0;
        println!("bake: {per:.1} us/state");
        // Generous bound for debug builds; the target is ~50 us in release.
        assert!(per < 5_000.0, "{per} us");
    }

    #[test]
    fn biome_tint_rows_follow_name_order() {
        let t = BiomeTintTable::build(&["minecraft:plains", "minecraft:swamp"], |n| {
            (n == "minecraft:swamp").then_some(0x123456)
        });
        assert_eq!(t.gpu_rows().len(), 2);
        assert_eq!(t.gpu_rows()[1].water, pack_rgba([0x12, 0x34, 0x56, 255]));
    }
}
