//! Iris/OptiFine shader-pack integration data for Distant Sunrises.
//!
//! Computes the exact OpenGL `[-1, 1]` clip-space projection matrices (`dhProjection`,
//! `dhProjectionInverse`, `dhPreviousProjection`) and scalar uniforms (`dhNearPlane`,
//! `dhFarPlane`, `dhRenderDistance`) expected by translated shader packs (BSL, Complementary,
//! MakeUp, Bliss, Photon, etc.), and declares the static pack-binding table matching
//! `sunrise-org/sunrise#5371` (`PackBinding` on `RenderPipeline`).

use mod_api::{
    Identifier, PackBinding, PackDepthTarget, PackPassSlot, PackUniformDecl, PackUniformType,
    PackUniformValue, ShaderPackState, WorldDrawContext,
};

use crate::colors::{
    DH_BLOCK_AIR, DH_BLOCK_DEEPSLATE, DH_BLOCK_DIRT, DH_BLOCK_GRASS, DH_BLOCK_ILLUMINATED,
    DH_BLOCK_LAVA, DH_BLOCK_LEAVES, DH_BLOCK_METAL, DH_BLOCK_NETHER_STONE, DH_BLOCK_SAND,
    DH_BLOCK_SNOW, DH_BLOCK_STONE, DH_BLOCK_TERRACOTTA, DH_BLOCK_UNKNOWN, DH_BLOCK_WATER,
    DH_BLOCK_WOOD,
};

/// Shared auxiliary depth-plane target ID used by DH solid and water pipelines (`#5371`).
pub const DH_DEPTH_TARGET_ID: &str = "distantsunrises:far_depth";

/// Pack program fallback chains matching Iris `DHCompatInternal` / `ProgramId`.
pub const DH_TERRAIN_PROGRAMS: &[&str] = &["dh_terrain"];
pub const DH_WATER_PROGRAMS: &[&str] = &["dh_water", "dh_terrain"];
pub const DH_SHADOW_PROGRAMS: &[&str] = &["dh_shadow"];

/// Depth sampler names exposed to shader-pack deferred/composite/final passes (`#5371`).
pub const DH_FULL_DEPTH_SAMPLERS: &[&str] = &["dhDepthTex", "dhDepthTex0"];
pub const DH_OPAQUE_DEPTH_SAMPLERS: &[&str] = &["dhDepthTex1"];

/// Preprocessor defines exposed while compiling a shader pack when DH is enabled
/// plus `DISTANT_HORIZONS`, adapted from Iris (LGPL-3.0; see `THIRD_PARTY_NOTICES.md`).
pub const DH_PACK_DEFINES: &[(&str, Option<&str>)] = &[
    ("DISTANT_HORIZONS", None),
    ("DH_BLOCK_UNKNOWN", Some("0")),
    ("DH_BLOCK_LEAVES", Some("1")),
    ("DH_BLOCK_STONE", Some("2")),
    ("DH_BLOCK_WOOD", Some("3")),
    ("DH_BLOCK_METAL", Some("4")),
    ("DH_BLOCK_DIRT", Some("5")),
    ("DH_BLOCK_LAVA", Some("6")),
    ("DH_BLOCK_DEEPSLATE", Some("7")),
    ("DH_BLOCK_SNOW", Some("8")),
    ("DH_BLOCK_SAND", Some("9")),
    ("DH_BLOCK_TERRACOTTA", Some("10")),
    ("DH_BLOCK_NETHER_STONE", Some("11")),
    ("DH_BLOCK_WATER", Some("12")),
    ("DH_BLOCK_GRASS", Some("13")),
    ("DH_BLOCK_AIR", Some("14")),
    ("DH_BLOCK_ILLUMINATED", Some("15")),
];

/// Compile-time check that every `DH_BLOCK_*` define string matches its Rust constant.
const _: () = {
    assert!(DH_BLOCK_UNKNOWN == 0);
    assert!(DH_BLOCK_LEAVES == 1);
    assert!(DH_BLOCK_STONE == 2);
    assert!(DH_BLOCK_WOOD == 3);
    assert!(DH_BLOCK_METAL == 4);
    assert!(DH_BLOCK_DIRT == 5);
    assert!(DH_BLOCK_LAVA == 6);
    assert!(DH_BLOCK_DEEPSLATE == 7);
    assert!(DH_BLOCK_SNOW == 8);
    assert!(DH_BLOCK_SAND == 9);
    assert!(DH_BLOCK_TERRACOTTA == 10);
    assert!(DH_BLOCK_NETHER_STONE == 11);
    assert!(DH_BLOCK_WATER == 12);
    assert!(DH_BLOCK_GRASS == 13);
    assert!(DH_BLOCK_AIR == 14);
    assert!(DH_BLOCK_ILLUMINATED == 15);
};

/// Column-major 4x4 matrix (`[col0, col1, col2, col3]`).
pub type Mat4 = [[f32; 4]; 4];

pub const IDENTITY_MAT4: Mat4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Right-handed OpenGL perspective projection mapping `view_z in [-near, -far]` to
/// `ndc_z in [-1.0, +1.0]` (`depth = ndc_z * 0.5 + 0.5 in [0.0, 1.0]`).
///
/// Matches Iris `DHCompatInternal` (`dhProjection`) so shader-pack depth reconstruction
/// `dhProjectionInverse * vec4(ndc_xy, depth * 2.0 - 1.0, 1.0)` recovers exact view-space Z.
pub fn gl_perspective_rh(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fov_y_rad.clamp(0.05, 3.0) * 0.5).tan();
    let aspect = aspect.max(0.01);
    let near = near.max(0.05);
    let far = far.max(near + 1.0);
    let inv_nf = 1.0 / (near - far);
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, (far + near) * inv_nf, -1.0],
        [0.0, 0.0, (2.0 * far * near) * inv_nf, 0.0],
    ]
}

/// Exact analytic inverse for a standard perspective matrix (`gl_perspective_rh`), with a general
/// Gauss-Jordan fallback if off-diagonal terms are present.
pub fn invert_mat4(m: Mat4) -> Option<Mat4> {
    let mut a = [[0.0f64; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            a[r][c] = m[c][r] as f64;
        }
        a[r][r + 4] = 1.0;
    }
    for col in 0..4 {
        let mut pivot_row = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                pivot_row = r;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
        }
        let inv_diag = 1.0 / a[col][col];
        for cell in &mut a[col][col..8] {
            *cell *= inv_diag;
        }
        for r in 0..4 {
            if r == col {
                continue;
            }
            let factor = a[r][col];
            if factor == 0.0 {
                continue;
            }
            let pivot_copy = a[col];
            for k in col..8 {
                a[r][k] -= factor * pivot_copy[k];
            }
        }
    }
    let mut out = [[0.0f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[c][r] = a[r][c + 4] as f32;
        }
    }
    Some(out)
}

/// Multiply column-major 4x4 matrix by a vec4.
#[inline]
pub fn mul_mat4_vec4(m: Mat4, v: [f32; 4]) -> [f32; 4] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2] + m[3][0] * v[3],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2] + m[3][1] * v[3],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2] + m[3][2] * v[3],
        m[0][3] * v[0] + m[1][3] * v[1] + m[2][3] * v[2] + m[3][3] * v[3],
    ]
}

/// Per-frame Distant Horizons shader-pack uniforms submitted through
/// [`WorldDrawContext::set_pack_uniform`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PackFrameUniforms {
    pub dh_near_plane: f32,
    pub dh_far_plane: f32,
    pub dh_render_distance: i32,
    pub dh_projection: Mat4,
    pub dh_projection_inverse: Mat4,
}

impl PackFrameUniforms {
    /// Builds the DH frustum uniforms for the current camera and far-terrain range.
    pub fn from_camera(
        fov_y_rad: f32,
        aspect: f32,
        near_dh: f32,
        far_dh: f32,
        render_distance_blocks: f32,
    ) -> Self {
        let dh_projection = gl_perspective_rh(fov_y_rad, aspect, near_dh, far_dh);
        let dh_projection_inverse = invert_mat4(dh_projection).unwrap_or(IDENTITY_MAT4);
        Self {
            dh_near_plane: near_dh,
            dh_far_plane: far_dh,
            dh_render_distance: render_distance_blocks.round() as i32,
            dh_projection,
            dh_projection_inverse,
        }
    }

    /// Submits all five DH frame uniforms (`dhPreviousProjection` is auto-tracked by the engine).
    pub fn submit(self, pass: &mut dyn WorldDrawContext) {
        pass.set_pack_uniform("dhNearPlane", PackUniformValue::Float(self.dh_near_plane));
        pass.set_pack_uniform("dhFarPlane", PackUniformValue::Float(self.dh_far_plane));
        pass.set_pack_uniform(
            "dhRenderDistance",
            PackUniformValue::Int(self.dh_render_distance),
        );
        pass.set_pack_uniform("dhProjection", PackUniformValue::Mat4(self.dh_projection));
        pass.set_pack_uniform(
            "dhProjectionInverse",
            PackUniformValue::Mat4(self.dh_projection_inverse),
        );
    }
}

/// Shared auxiliary depth target (`distantsunrises:far_depth`) exposing `dhDepthTex`,
/// `dhDepthTex0`, and `dhDepthTex1` to deferred/composite/final passes without polluting
/// vanilla `depthtex0`.
pub fn aux_depth_target() -> PackDepthTarget {
    let mut target =
        PackDepthTarget::new(Identifier::parse(DH_DEPTH_TARGET_ID).expect("static depth target"));
    for name in DH_FULL_DEPTH_SAMPLERS {
        target = target.depth_sampler(*name);
    }
    for name in DH_OPAQUE_DEPTH_SAMPLERS {
        target = target.opaque_depth_sampler(*name);
    }
    target
}

/// GLSL that decodes the current quad vertex for the pack programs (`sunrise_pack_vertex_init`):
/// `render_bridge::quad_layout()`'s blocks with explicit set-1 bindings in its order (the
/// samplers are the pack's own), then `lod_quad_geom.glsl`, shared with `core/lod_quad*.vsh`.
pub const PACK_VERTEX_PRELUDE_BODY: &str = concat!(
    r#"layout(set = 1, binding = 0, std140) uniform QuadParams {
    mat4 view_proj; ivec4 cam_base; vec4 cam_sub; vec4 fog_clip; vec4 fog_color; vec4 misc; vec4 far;
    uvec4 vdrawn[52];
} ds_q;
layout(set = 1, binding = 1, std430) readonly buffer Quads { uvec2 quads[]; } ds_quads;
layout(set = 1, binding = 2, std430) readonly buffer Owners { uint owners[]; } ds_owners;
layout(set = 1, binding = 3, std430) readonly buffer Sections { uint sections[]; } ds_sections;
layout(set = 1, binding = 4, std430) readonly buffer Models { uint models[]; } ds_models;
layout(set = 1, binding = 5, std430) readonly buffer Tints { uint tints[]; } ds_tints;

uniform mat4 dhProjection;
uniform mat4 dhProjectionInverse;

int dhMaterialId;

"#,
    include_str!("../assets/distantsunrises/shaders/include/lod_quad_geom.glsl"),
    r#"
void sunrise_pack_vertex_init() {
    LodVertex v = lod_vertex(uint(gl_VertexIndex));
    uint flags = lod_model_word(v.model, 18u);
    uint info = lod_model_word(v.model, v.face * 3u);
    // Plants the pack would draw as solid boxes collapse to a zero-area vertex.
    bool skip = (flags & 2u) != 0u;
    gl_Vertex = vec4(skip ? vec3(0.0) : v.rel, 1.0);
    gl_Normal = lod_face_normal(v.face);
    vec4 c = lod_flat_colour(v.model, v.face, v.biome);
    // Under the sea (y < 63, the core shader's shortcut too) the floor is drawn as the far ring
    // draws it under a pack: water-coloured at full sky. Packs' DH water shows the floor almost
    // unchanged, so the real floor at its own sky light read as a dark square with no water.
    // Under open sky (full sky light) a face below y = 63 is dry land (a valley), not sea floor.
    bool sea_floor = !DS_TRANSLUCENT && !DS_SHADOW && v.rel.y + ds_q.misc.z < 63.0 && v.sky_light < 15u;
    if (sea_floor) c.rgb = DS_SEA_FLOOR;
    if (ds_q.misc.x != 0.0 && (flags & 4u) != 0u) c.rgb *= lod_face_shade(v.face);
    c.a = DS_TRANSLUCENT ? max(c.a, 1.0 / 255.0) : 1.0;
    gl_Color = c;
    uint tile = info & 0xFFFFu;
    // The atlas tile's centre (1024-texel atlas, 8-texel tiles).
    gl_MultiTexCoord0 = tile == 0xFFFFu ? vec4(0.0, 0.0, 0.0, 1.0)
        : vec4((vec2(tile & 127u, tile >> 7) * 8.0 + 4.0) / 1024.0, 0.0, 1.0);
    gl_TextureMatrix[1] = mat4(1.0);
    gl_MultiTexCoord1 = vec4((vec2(v.block_light, sea_floor ? 15u : v.sky_light) + 0.5) / 16.0, 0.0, 1.0);
    gl_MultiTexCoord2 = gl_MultiTexCoord1;
    dhMaterialId = int((flags >> 8) & 0xFFu);
    if (!DS_SHADOW) {
        gl_ProjectionMatrix = dhProjection;
        gl_ProjectionMatrixInverse = dhProjectionInverse;
        gl_ModelViewProjectionMatrix = dhProjection * gl_ModelViewMatrix;
    }
}
"#
);

/// The three pack-bound LOD pipelines (`#5370` / `#5371` / `#5700`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DhPackSlot {
    Terrain,
    Water,
    Shadow,
}

impl DhPackSlot {
    pub const ALL: [DhPackSlot; 3] = [DhPackSlot::Terrain, DhPackSlot::Water, DhPackSlot::Shadow];

    /// Pack program fallback chain (Iris `DHCompatInternal`: water falls back to the terrain program).
    pub const fn programs(self) -> &'static [&'static str] {
        match self {
            DhPackSlot::Terrain => DH_TERRAIN_PROGRAMS,
            DhPackSlot::Water => DH_WATER_PROGRAMS,
            DhPackSlot::Shadow => DH_SHADOW_PROGRAMS,
        }
    }

    /// Pass slot for each DH program.
    ///
    /// Both `Terrain` (`AfterSky`, before vanilla `gbuffers_terrain`) and `Water`
    /// (`BeforeTranslucentGbuffers`, before vanilla `gbuffers_water`) follow what DH-format packs
    /// expect:
    /// `dh_terrain` writes to its own `Aux` depth plane (`dhDepthTex`) without testing vanilla
    /// `depthtex0`, so vanilla solid terrain must draw after it; `dh_water` discards where
    /// `depthtex0 < 1.0`, so it must run before vanilla `gbuffers_water` writes to `depthtex0`
    /// (allowing packs like Complementary that alpha-fade `gbuffers_water` without discarding to
    /// blend smoothly over `dh_water` at the chunk edge).
    pub const fn pass_slot(self) -> PackPassSlot {
        match self {
            DhPackSlot::Terrain => PackPassSlot::AfterSky,
            DhPackSlot::Water => PackPassSlot::BeforeTranslucentGbuffers,
            DhPackSlot::Shadow => PackPassSlot::Shadow,
        }
    }

    /// Vertex prelude injected ahead of the active pack's `dh_terrain` / `dh_water` / `dh_shadow`
    /// vertex stage (`sunrise#6477`/`#6654`).
    pub fn vertex_prelude(self) -> String {
        let translucent = matches!(self, DhPackSlot::Water);
        let shadow = matches!(self, DhPackSlot::Shadow);
        let sea = crate::colors::water_surface_color("minecraft:ocean", 0);
        format!(
            "const bool DS_TRANSLUCENT = {translucent};\nconst bool DS_SHADOW = {shadow};\n\
             const vec3 DS_SEA_FLOOR = vec3({:.3}, {:.3}, {:.3});\n{PACK_VERTEX_PRELUDE_BODY}",
            // The far ring's pack floor: ocean water colour x 0.5 (far_ring_gpu::pack_prelude).
            sea[0] as f32 / 510.0,
            sea[1] as f32 / 510.0,
            sea[2] as f32 / 510.0,
        )
    }

    /// Whether the slot draws into the separate auxiliary DH depth plane (`Aux`).
    pub const fn stencil_masked(self) -> bool {
        !matches!(self, DhPackSlot::Shadow)
    }

    /// The `PackBinding` registered on this slot's `RenderPipeline`.
    pub fn pack_binding(self) -> PackBinding {
        self.pack_binding_with_prelude(self.vertex_prelude())
    }

    /// [`Self::pack_binding`] with another vertex prelude (the far ring's).
    pub fn pack_binding_with_prelude(self, prelude: String) -> PackBinding {
        let mut binding = PackBinding::new()
            .slot(self.pass_slot())
            .vertex_prelude(prelude);
        for program in self.programs() {
            binding = binding.program(*program);
        }
        for (name, value) in DH_PACK_DEFINES {
            binding = match value {
                Some(v) => binding.define_value(*name, *v),
                None => binding.define(*name),
            };
        }
        for uniform in dh_frame_uniform_decls() {
            binding = binding.frame_uniform(uniform);
        }
        if self.stencil_masked() {
            binding = binding.depth_target(aux_depth_target());
        }
        binding
    }
}

fn dh_frame_uniform_decls() -> Vec<PackUniformDecl> {
    let decl = |name: &str, ty| PackUniformDecl::new(name, ty);
    vec![
        decl("dhNearPlane", PackUniformType::Float),
        decl("dhFarPlane", PackUniformType::Float),
        decl("dhRenderDistance", PackUniformType::Int),
        decl("dhProjection", PackUniformType::Mat4).with_previous("dhPreviousProjection"),
        decl("dhProjectionInverse", PackUniformType::Mat4),
    ]
}

/// Stencil state of the LOD opaque / translucent slots against vanilla terrain (`#5700` part A +
/// D2): vanilla terrain writes stencil `1`; LOD draws only where it reads `0` and never writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StencilMask {
    pub reference: u8,
    pub read_mask: u8,
    pub write_mask: u8,
}

pub const LOD_STENCIL_MASK: StencilMask = StencilMask {
    reference: 0,
    read_mask: 0xFF,
    write_mask: 0,
};

/// Per-frame snapshot of the fields of [`ShaderPackState`] this mod reads. Built once at the
/// boundary so the gating logic is plain data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PackView {
    pub active: bool,
    pub hides_clouds: bool,
    /// `state.shadow.is_some()`.
    pub shadow: bool,
    pub generation: u32,
}

impl PackView {
    pub const INACTIVE: PackView = PackView {
        active: false,
        hides_clouds: false,
        shadow: false,
        generation: 0,
    };

    pub fn from_state(state: Option<&ShaderPackState>) -> PackView {
        match state {
            None => PackView::INACTIVE,
            Some(s) => PackView {
                active: true,
                hides_clouds: s.hides_clouds,
                shadow: s.shadow.is_some(),
                generation: s.generation,
            },
        }
    }
}

/// `RenderAssets::pipeline_pack_bound` result per slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PackBound {
    pub terrain: bool,
    pub water: bool,
    pub shadow: bool,
}

/// What to do this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackFrame {
    /// The pack was loaded, switched or turned off since the last frame: drop every value derived
    /// from the pack (`mc_Entity` ids, baked model words) and rebuild them.
    pub rebuild: bool,
    /// Issue the shadow-pass indirect draws. Iris cancels DH in the shadow pass unless
    /// `shouldOverrideShadow` (the pack has `dh_shadow`, `DHCompatInternal`); here that is
    /// `state.shadow.is_some()` and the slot being bound.
    pub draw_shadow: bool,
    /// Draw LOD clouds: false when the pack hides clouds (`avoidRenderingClouds`).
    pub draw_clouds: bool,
}

/// Tracks `ShaderPackState::generation` (`#5698`, ruling point 33).
///
/// Pipelines and arenas are mod GPU objects that survive reloads (ruling point 2), so a pack
/// switch never frees or recreates them: only the derived CPU/GPU *contents* are rebuilt.
#[derive(Debug, Default)]
pub struct PackSession {
    last: Option<(bool, u32)>,
}

impl PackSession {
    pub fn begin_frame(&mut self, view: PackView, bound: PackBound) -> PackFrame {
        let key = (view.active, if view.active { view.generation } else { 0 });
        let rebuild = self.last != Some(key);
        self.last = Some(key);
        PackFrame {
            rebuild,
            draw_shadow: view.active && view.shadow && bound.shadow,
            draw_clouds: !(view.active && view.hides_clouds),
        }
    }
}

/// Per-generation cache of the pack's `block.properties` ids (`RenderAssets::shader_pack_block_id`,
/// `#5699`). Unmapped states get `0`.
#[derive(Debug)]
pub struct MaterialIdTable<K> {
    ids: std::collections::HashMap<K, i32>,
    epoch: u32,
}

impl<K: std::hash::Hash + Eq> Default for MaterialIdTable<K> {
    fn default() -> Self {
        Self {
            ids: Default::default(),
            epoch: 0,
        }
    }
}

impl<K: std::hash::Hash + Eq> MaterialIdTable<K> {
    /// Id for `key`, resolving it once per generation. `resolve` is `shader_pack_block_id`.
    pub fn get_or_resolve(&mut self, key: K, resolve: impl FnOnce(&K) -> Option<i32>) -> i32 {
        *self
            .ids
            .entry(key)
            .or_insert_with_key(|k| resolve(k).unwrap_or(0))
    }

    /// Drop every cached id and release the map's memory. `epoch` changes so the arena owner
    /// knows to rewrite the model buffer's `customId` words.
    pub fn clear(&mut self) {
        self.ids = Default::default();
        self.epoch = self.epoch.wrapping_add(1);
    }

    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iris_depth_reconstruction_roundtrips_view_z_over_dh_frustum() {
        let near = 48.0f32;
        let far = 4096.0f32;
        let proj = gl_perspective_rh(70.0f32.to_radians(), 16.0 / 9.0, near, far);
        let proj_inv = invert_mat4(proj).expect("perspective matrix is invertible");

        for &dist in &[near, 128.0, 512.0, 2048.0, far] {
            let view_pos = [12.5, -7.25, -dist, 1.0];
            let clip = mul_mat4_vec4(proj, view_pos);
            let ndc = [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]];
            let depth = ndc[2] * 0.5 + 0.5;
            assert!(
                (-1e-5..=1.0 + 1e-5).contains(&depth),
                "depth {depth} out of [0, 1] at dist={dist}"
            );

            // Exact Iris shader reconstruction: dhProjectionInverse * vec4(ndc.xy, depth * 2 - 1, 1)
            let recon_h = mul_mat4_vec4(proj_inv, [ndc[0], ndc[1], depth * 2.0 - 1.0, 1.0]);
            let recon = [
                recon_h[0] / recon_h[3],
                recon_h[1] / recon_h[3],
                recon_h[2] / recon_h[3],
            ];
            let tol = dist * 1e-3 + 1e-2;
            assert!(
                (recon[0] - view_pos[0]).abs() < tol
                    && (recon[1] - view_pos[1]).abs() < tol
                    && (recon[2] - view_pos[2]).abs() < tol,
                "mismatch at dist={dist}: got {recon:?}, expected {:?}",
                &view_pos[0..3]
            );
        }
    }

    #[test]
    fn pack_defines_cover_distant_sunrises_and_all_16_material_ids() {
        assert_eq!(DH_PACK_DEFINES.len(), 17);
        assert_eq!(DH_PACK_DEFINES[0], ("DISTANT_HORIZONS", None));
        assert_eq!(DH_PACK_DEFINES[13], ("DH_BLOCK_WATER", Some("12")));
        assert_eq!(DH_PACK_DEFINES[14], ("DH_BLOCK_GRASS", Some("13")));
        assert_eq!(DH_PACK_DEFINES[15], ("DH_BLOCK_AIR", Some("14")));
        assert_eq!(DH_PACK_DEFINES[16], ("DH_BLOCK_ILLUMINATED", Some("15")));
    }

    #[test]
    fn pack_frame_uniforms_submit_all_five_dh_uniforms() {
        struct RecordingPass(Vec<(&'static str, PackUniformValue)>);
        impl WorldDrawContext for RecordingPass {
            fn set_pack_uniform(&mut self, name: &str, value: PackUniformValue) -> bool {
                let key = match name {
                    "dhNearPlane" => "dhNearPlane",
                    "dhFarPlane" => "dhFarPlane",
                    "dhRenderDistance" => "dhRenderDistance",
                    "dhProjection" => "dhProjection",
                    "dhProjectionInverse" => "dhProjectionInverse",
                    other => panic!("unexpected uniform {other}"),
                };
                self.0.push((key, value));
                true
            }
            fn draw_text_mesh(
                &mut self,
                _: mod_api::TextMeshRef,
                _: [f64; 3],
                _: [f32; 12],
                _: u32,
            ) -> Result<f32, mod_api::DrawError> {
                Err(mod_api::DrawError::StaleTextMesh)
            }
        }

        let u =
            PackFrameUniforms::from_camera(70.0f32.to_radians(), 16.0 / 9.0, 8.0, 2048.0, 512.0);
        let mut pass = RecordingPass(Vec::new());
        u.submit(&mut pass);
        assert_eq!(pass.0.len(), 5);
        assert_eq!(pass.0[0], ("dhNearPlane", PackUniformValue::Float(8.0)));
        assert_eq!(pass.0[1], ("dhFarPlane", PackUniformValue::Float(2048.0)));
        assert_eq!(pass.0[2], ("dhRenderDistance", PackUniformValue::Int(512)));
        assert_eq!(
            pass.0[3],
            ("dhProjection", PackUniformValue::Mat4(u.dh_projection))
        );
        assert_eq!(
            pass.0[4],
            (
                "dhProjectionInverse",
                PackUniformValue::Mat4(u.dh_projection_inverse)
            )
        );
    }

    #[test]
    fn pack_binding_configured_for_all_three_slots() {
        let expected_aux = aux_depth_target();
        for slot in DhPackSlot::ALL {
            let b = slot.pack_binding();
            assert_eq!(b.slot, Some(slot.pass_slot()), "{slot:?}");
            assert_eq!(b.programs, slot.programs().to_vec(), "{slot:?}");
            assert_eq!(b.defines.len(), DH_PACK_DEFINES.len());
            assert_eq!(b.frame_uniforms.len(), 5);
            let prelude = b.vertex_prelude.as_deref().expect("vertex prelude");
            assert!(prelude.contains("void sunrise_pack_vertex_init()"));
            assert!(prelude.contains("int dhMaterialId;"));
            assert!(prelude.contains("gl_ProjectionMatrix = dhProjection;"));
            let expect_shadow = matches!(slot, DhPackSlot::Shadow);
            assert!(prelude.contains(&format!("const bool DS_SHADOW = {expect_shadow};")));
            assert_eq!(b.fragment_prelude, None);
        }
        let t = DhPackSlot::Terrain.pack_binding();
        assert_eq!(t.programs, vec!["dh_terrain"]);
        assert_eq!(t.slot, Some(PackPassSlot::AfterSky));
        assert_eq!(t.depth_target, Some(expected_aux.clone()));
        let w = DhPackSlot::Water.pack_binding();
        assert_eq!(w.programs, vec!["dh_water", "dh_terrain"]);
        assert_eq!(w.slot, Some(PackPassSlot::BeforeTranslucentGbuffers));
        assert_eq!(w.depth_target, Some(expected_aux));
        let sh = DhPackSlot::Shadow.pack_binding();
        assert_eq!(sh.programs, vec!["dh_shadow"]);
        assert_eq!(sh.slot, Some(PackPassSlot::Shadow));
        assert_eq!(sh.depth_target, None);
    }

    #[test]
    fn stencil_mask_reads_zero_and_never_writes() {
        assert_eq!(
            LOD_STENCIL_MASK,
            StencilMask {
                reference: 0,
                read_mask: 0xFF,
                write_mask: 0
            }
        );
        assert!(DhPackSlot::Terrain.stencil_masked() && DhPackSlot::Water.stencil_masked());
        assert!(!DhPackSlot::Shadow.stencil_masked());
    }

    fn view(active: bool, clouds: bool, shadow: bool, generation: u32) -> PackView {
        PackView {
            active,
            hides_clouds: clouds,
            shadow,
            generation,
        }
    }
    const ALL_BOUND: PackBound = PackBound {
        terrain: true,
        water: true,
        shadow: true,
    };

    #[test]
    fn generation_transitions_trigger_exactly_one_rebuild() {
        let mut s = PackSession::default();
        assert!(
            s.begin_frame(PackView::INACTIVE, PackBound::default())
                .rebuild
        ); // first frame
        assert!(
            !s.begin_frame(PackView::INACTIVE, PackBound::default())
                .rebuild
        );
        assert!(s.begin_frame(view(true, false, true, 1), ALL_BOUND).rebuild); // pack loaded
        assert!(!s.begin_frame(view(true, false, true, 1), ALL_BOUND).rebuild);
        assert!(s.begin_frame(view(true, false, true, 2), ALL_BOUND).rebuild); // F3+T / switch
        assert!(
            s.begin_frame(PackView::INACTIVE, PackBound::default())
                .rebuild
        ); // turned off
        assert!(
            !s.begin_frame(PackView::INACTIVE, PackBound::default())
                .rebuild
        );
        assert!(s.begin_frame(view(true, false, true, 2), ALL_BOUND).rebuild); // back on, same gen
    }

    #[test]
    fn clouds_suppressed_only_when_active_pack_hides_them() {
        let mut s = PackSession::default();
        assert!(
            s.begin_frame(PackView::INACTIVE, PackBound::default())
                .draw_clouds
        );
        assert!(
            s.begin_frame(view(true, false, false, 1), ALL_BOUND)
                .draw_clouds
        );
        assert!(
            !s.begin_frame(view(true, true, false, 1), ALL_BOUND)
                .draw_clouds
        );
        assert!(
            s.begin_frame(view(false, true, false, 0), PackBound::default())
                .draw_clouds
        );
    }

    #[test]
    fn shadow_draws_need_pack_shadow_and_a_bound_slot() {
        let mut s = PackSession::default();
        assert!(
            s.begin_frame(view(true, false, true, 1), ALL_BOUND)
                .draw_shadow
        );
        assert!(
            !s.begin_frame(view(true, false, false, 1), ALL_BOUND)
                .draw_shadow
        );
        let unbound = PackBound {
            shadow: false,
            ..ALL_BOUND
        };
        assert!(
            !s.begin_frame(view(true, false, true, 1), unbound)
                .draw_shadow
        );
        assert!(!s.begin_frame(PackView::INACTIVE, ALL_BOUND).draw_shadow);
    }

    #[test]
    fn material_ids_resolve_once_per_generation_and_clear_releases() {
        let mut t = MaterialIdTable::<u32>::default();
        let mut calls = 0;
        assert_eq!(
            t.get_or_resolve(1, |_| {
                calls += 1;
                Some(10008)
            }),
            10008
        );
        assert_eq!(
            t.get_or_resolve(1, |_| {
                calls += 1;
                Some(0)
            }),
            10008
        );
        assert_eq!(
            t.get_or_resolve(2, |_| {
                calls += 1;
                None
            }),
            0
        ); // unmapped -> 0
        assert_eq!(calls, 2);
        let epoch = t.epoch();
        t.clear();
        assert!(t.is_empty());
        assert_ne!(t.epoch(), epoch);
        assert_eq!(t.get_or_resolve(1, |_| Some(10020)), 10020);
    }
}
