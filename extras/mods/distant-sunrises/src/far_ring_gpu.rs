//! GPU side of the far ring (`far_ring.rs`): one storage-buffer ring per level, one shared index
//! mesh over a level's 511 x 511 cells, and per active level one draw per run of visible
//! 32 x 32-cell blocks (`ds_far_ring.vsh/fsh`).
//!
//! The index buffer is laid out block by block, each block's ring cells first and its centre
//! cells `[CENTER_LO, CENTER_HI)^2` (always inside the finer level's hole) last, so a level whose
//! finer level draws skips them and blocks outside the view frustum are never drawn.

use crate::far_ring::{self, LEVEL_BYTES, LEVELS, SIDE};
use crate::stage3_camera::CameraMatrices;
use std::sync::Mutex;

pub const SHADER: &str = "distantsunrises:core/ds_far_ring";
pub const PIPELINE: &str = "distantsunrises:far_ring";
/// The water surface over the sea floor (translucent, no shader pack).
pub const WATER_SHADER: &str = "distantsunrises:core/ds_far_water";
pub const WATER_PIPELINE: &str = "distantsunrises:far_water";

const FRAME_BYTES: u32 =
    128 + 16 + crate::render_bridge::VANILLA_DRAWN_WORDS as u32 * 4;
const LEVEL_UNIFORM_BYTES: u32 = 208;
/// Window cells always inside the finer level's hole (see `far_ring` tests).
const CENTER_LO: usize = 129;
const CENTER_HI: usize = 381;
/// After a /tp the ring stands in over vanilla's square until vanilla holds its whole chunk disc,
/// then this much longer while the last chunks mesh (and at least this long after the jump).
const VANILLA_MESH_SECS: f32 = 1.5;
/// Stand-in never past this after a jump (a server that never fills the disc).
const VANILLA_LOAD_MAX_SECS: f32 = 30.0;
/// (seconds since the jump at the last frame, when vanilla's disc was first whole since it).
static VANILLA_FULL_AT: Mutex<(f32, Option<std::time::Instant>)> = Mutex::new((f32::MAX, None));

/// Whether the ring stands in over vanilla's square this frame (see [`VANILLA_MESH_SECS`]).
fn standing_in(since_jump: f32, vanilla_full: bool) -> bool {
    let mut g = VANILLA_FULL_AT.lock().unwrap();
    if since_jump < g.0 {
        g.1 = None; // a new jump
    }
    g.0 = since_jump;
    if !vanilla_full {
        g.1 = None;
    } else if g.1.is_none() {
        g.1 = Some(std::time::Instant::now());
    }
    let full_for = g.1.map_or(0.0, |t| t.elapsed().as_secs_f32());
    since_jump < VANILLA_LOAD_MAX_SECS && (since_jump < VANILLA_MESH_SECS || full_for < VANILLA_MESH_SECS)
}
/// Ring rows uploaded per frame (4 KiB each).
const ROWS_PER_FRAME: usize = 384;
/// Height fog: density per block at sea level and its falloff with height.
const FOG_DENSITY: f32 = 1.0 / 12_000.0;
const FOG_FALLOFF: f32 = 1.0 / 400.0;
/// Planet radius in blocks when curvature is on.
const PLANET_RADIUS: f64 = 2_000_000.0;
/// Where the ring starts and is fully in, as fractions of the LOD's reach. The ring is drawn
/// everywhere (start below zero): it sits one block under the real LOD, which wins where it
/// exists, and it shows through wherever the LOD has not filled yet (after a teleport).
pub const BLEND_START: f32 = -1.0;
pub const BLEND_END: f32 = 0.0;

fn id(text: &str) -> mod_api::Identifier {
    mod_api::Identifier::parse(text).expect("static identifier")
}

/// The far ring's block faces: per surface kind (sample bits 28..31, `ds_far_gen` LUT top
/// byte) a 16 px top tile stored as detail (luminance over the tile's mean, x128) and a side tile
/// in its own colours, with the side's mean colour at row 32.
pub const TEXTURE: &str = "distantsunrises:far_surfaces";
const TEX_W: u32 = 256;
const TEX_H: u32 = 48;
/// `(top sprite, side sprite)` by kind; [`surface_kind`] maps surface block names here.
const SURFACES: [(&str, &str); 10] = [
    // The side with its grass fringe, as vanilla's steps show it (plain dirt read browner).
    ("grass_block_top", "grass_block_side"),
    ("snow", "snow"),
    ("red_sand", "red_sand"),
    ("sand", "sand"),
    ("stone", "stone"),
    ("gravel", "gravel"),
    ("mycelium_top", "dirt"),
    ("mud", "mud"),
    ("oak_leaves", "oak_leaves"),
    // Logs and other wood (`tree_lod`): the bark's detail over the block's own colour.
    ("oak_log", "oak_log"),
];
/// The leaves kind (canopy cells).
pub const KIND_LEAVES: u32 = 8;
/// Logs and wood (`tree_lod`'s trunks).
pub const KIND_LOG: u32 = 9;
static TEXTURE_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The kind of a `far_ring::surface_block` name (grass for anything unlisted).
pub fn surface_kind(block: &str) -> u32 {
    let name = block.strip_prefix("minecraft:").unwrap_or(block);
    match name {
        "snow_block" | "snow" => 1,
        "red_sand" => 2,
        "sand" => 3,
        "stone" => 4,
        "gravel" => 5,
        "mycelium" => 6,
        "mud" => 7,
        _ => 0,
    }
}

/// The first 16x16 frame of a block sprite, nearest-sampled.
fn sprite16(host: &dyn mod_api::ClientHost, name: &str) -> Option<Vec<[u8; 4]>> {
    let sprite = host.texture_sprites(&[name]).pop().flatten()?;
    let px = host.render_assets().atlas_sprite_pixels(sprite).ok()?;
    let side = px.width.min(px.height) as usize;
    if side == 0 || px.rgba.len() < (px.width as usize) * side * 4 {
        return None;
    }
    Some(
        (0..256)
            .map(|i| {
                let (x, y) = ((i % 16) * side / 16, (i / 16) * side / 16);
                let o = (y * px.width as usize + x) * 4;
                [px.rgba[o], px.rgba[o + 1], px.rgba[o + 2], px.rgba[o + 3]]
            })
            .collect(),
    )
}

/// The surface texture from the loaded block sprites, built once (`client_tick_pre`); until it
/// exists the ring draws untextured. Missing sprites leave their tile neutral.
pub fn ensure_texture(host: &mut dyn mod_api::ClientHost) {
    use std::sync::atomic::Ordering;
    if TEXTURE_READY.load(Ordering::Relaxed) {
        return;
    }
    let (w, h) = (TEX_W as usize, TEX_H as usize);
    let mut px = vec![128u8; w * h * 4];
    let mut put = |x: usize, y: usize, c: [u8; 4]| px[(y * w + x) * 4..][..4].copy_from_slice(&c);
    let lum = |c: [u8; 4]| 0.299 * f32::from(c[0]) + 0.587 * f32::from(c[1]) + 0.114 * f32::from(c[2]);
    let mut any = false;
    for (k, (top, side)) in SURFACES.iter().enumerate() {
        if let Some(t) = sprite16(&*host, &format!("minecraft:block/{top}")) {
            any = true;
            let mean = (t.iter().map(|&c| lum(c)).sum::<f32>() / 256.0).max(1.0);
            for (i, &c) in t.iter().enumerate() {
                let d = (lum(c) / mean * 128.0).clamp(0.0, 255.0) as u8;
                put(k * 16 + i % 16, i / 16, [d, d, d, 255]);
            }
        }
        if let Some(t) = sprite16(&*host, &format!("minecraft:block/{side}")) {
            let mut sum = [0u32; 3];
            for (i, &c) in t.iter().enumerate() {
                (0..3).for_each(|n| sum[n] += u32::from(c[n]));
                put(k * 16 + i % 16, 16 + i / 16, [c[0], c[1], c[2], 255]);
            }
            let m = sum.map(|v| (v / 256) as u8);
            put(k * 16, 32, [m[0], m[1], m[2], 255]);
        }
    }
    if !any {
        return; // sprites not loaded yet: try again next tick
    }
    if host
        .create_dynamic_texture(&id(TEXTURE), TEX_W, TEX_H, 1, &px)
        .is_ok()
    {
        TEXTURE_READY.store(true, Ordering::Relaxed);
    }
}

pub fn layout() -> mod_api::BindGroupLayout {
    use mod_api::{Sampler, SamplerAddress, SamplerFilter};
    mod_api::BindGroupLayout::builder()
        .uniform_buffer("FarFrame", FRAME_BYTES)
        .uniform_buffer("FarLevel", LEVEL_UNIFORM_BYTES)
        .entry(mod_api::BindEntry::new(
            "FarSamples",
            mod_api::BindingKind::StorageBuffer {
                read_only: true,
                min_size: 8,
            },
        ))
        .sampler(
            "Lightmap",
            Sampler::new(SamplerFilter::Linear, SamplerAddress::ClampToEdge),
        )
        .sampler(
            "FarTex",
            Sampler::new(SamplerFilter::Nearest, SamplerAddress::ClampToEdge),
        )
        .build()
        .expect("static far ring layout")
}

pub fn register(event: &mut mod_api::RegisterRenderPipelinesEvent<'_>) {
    use mod_api::{PipelineBlend, PrimitiveTopology, RenderPipeline, WorldDepth};
    event.register(
        RenderPipeline::new(
            id(PIPELINE),
            id(SHADER),
            PipelineBlend::Opaque,
            WorldDepth::Tested,
        )
        .depth_write(true)
        .topology(PrimitiveTopology::Triangles)
        .cull(false)
        .bind_group_layout(layout())
        // Under a shader pack the ring drives the pack's dh_terrain program like the LOD does
        // (its gbuffers, lighting, DH depth plane and far plane), from the same geometry.
        .pack_binding(
            crate::shader_pack::DhPackSlot::Terrain.pack_binding_with_prelude(pack_prelude(false)),
        ),
    );
    event.register(
        RenderPipeline::new(
            id(WATER_PIPELINE),
            id(WATER_SHADER),
            PipelineBlend::Translucent,
            WorldDepth::Tested,
        )
        .depth_write(false)
        .topology(PrimitiveTopology::Triangles)
        .cull(false)
        .bind_group_layout(layout())
        // Under a shader pack the surface drives the pack's dh_water, as the LOD's water does:
        // its dh_terrain lit the water as blue ground (opaque, no reflections).
        .pack_binding(
            crate::shader_pack::DhPackSlot::Water.pack_binding_with_prelude(pack_prelude(true)),
        ),
    );
}

/// Vertex prelude for the pack's dh_terrain program: `layout()`'s set-1 bindings (FarFrame 0,
/// FarLevel 1, FarSamples 2) and `far_ring_geom.glsl`, filling the compatibility inputs the
/// way `shader_pack.rs`'s LOD prelude does. Dropped cells collapse to a zero-area vertex.
fn pack_prelude(water: bool) -> String {
    format!(
        r#"const bool DS_TRANSLUCENT = {water};
const bool DS_SHADOW = false;
layout(set = 1, binding = 0, std140) uniform FarFrame {{
    mat4 view_proj; vec4 cam; vec4 fog; vec4 sun; vec4 misc; vec4 cam_xz; uvec4 vdrawn[52];
}} ds_far_frame;
layout(set = 1, binding = 1, std140) uniform FarLevel {{
    ivec4 slots; vec4 origin; vec4 hole; vec4 blend; ivec4 fine; uvec4 finer_tiles[8];
}} ds_far_level;
layout(set = 1, binding = 2, std430) readonly buffer FarSamples {{ uvec2 samples[]; }} ds_far_samples;

uniform mat4 dhProjection;
uniform mat4 dhProjectionInverse;

int dhMaterialId;

{geom}

void sunrise_pack_vertex_init() {{
    FarVertex v = far_ring_vertex(int(gl_VertexIndex));
    // The terrain pass draws the sea floor, the water pass (cell tops at y = 63) only water.
    bool keep = v.keep && (!DS_TRANSLUCENT || v.water);
    gl_Vertex = vec4(keep ? v.world : vec3(0.0), 1.0);
    gl_Normal = v.normal;
    // Water cells carry the water's colour: the surface draws it at vanilla's alpha (as the
    // LOD's water quads); the floor under it has no colour of its own here, so a darker one.
    vec3 rgb = v.albedo * (v.water ? (DS_TRANSLUCENT ? 1.0 : 0.5) : (ds_far_frame.misc.x != 0.0 ? v.face : 1.0));
    gl_Color = vec4(rgb, DS_TRANSLUCENT ? 180.0 / 255.0 : 1.0);
    gl_MultiTexCoord0 = vec4(0.0, 0.0, 0.0, 1.0);
    gl_TextureMatrix[1] = mat4(1.0);
    gl_MultiTexCoord1 = vec4(0.5 / 16.0, 15.5 / 16.0, 0.0, 1.0);
    gl_MultiTexCoord2 = gl_MultiTexCoord1;
    // DH material ids (`EDhApiBlockMaterial`): 1 leaves, 12 water, 13 grass.
    dhMaterialId = v.water ? 12 : (v.canopy ? 1 : 13);
    gl_ProjectionMatrix = dhProjection;
    gl_ProjectionMatrixInverse = dhProjectionInverse;
    gl_ModelViewProjectionMatrix = dhProjection * gl_ModelViewMatrix;
}}
"#,
        // Preludes are parsed alone (no `#define`, no binding defines): spell the names out.
        geom = [
            ("FAR_SAMPLES", "ds_far_samples.samples"),
            ("FAR_SLOTS", "ds_far_level.slots"),
            ("FAR_ORIGIN", "ds_far_level.origin"),
            ("FAR_HOLE", "ds_far_level.hole"),
            ("FAR_BLEND", "ds_far_level.blend"),
            ("FAR_FINE", "ds_far_level.fine"),
            ("FAR_TILES", "ds_far_level.finer_tiles"),
            ("FAR_CAMXZ", "ds_far_frame.cam_xz"),
            ("FAR_VDRAWN", "ds_far_frame.vdrawn"),
            ("FAR_CAM", "ds_far_frame.cam"),
            // The terrain pass draws the floor, the water pass the surface at y = 63.
            ("FAR_SEABED", if water { "false" } else { "true" }),
        ]
        .iter()
        .fold(
            include_str!("../assets/distantsunrises/shaders/include/far_ring_geom.glsl").to_owned(),
            |g, (name, value)| g.replace(name, value),
        )
    )
}

/// Cells per side of a culling block: the index buffer is laid out block by block and each
/// frame draws only the blocks inside the view frustum ([`visible_ranges`]).
const BLOCK: usize = 32;
const BLOCKS: usize = SIDE.div_ceil(BLOCK);

/// One culling block's cells in the index buffer, in cells: `start`, then `ring` cells outside
/// the always-hidden centre, then the rest (`all` in total).
#[derive(Clone, Copy, Debug)]
struct BlockSpan {
    start: u32,
    ring: u32,
    all: u32,
}

/// The block layout, row-major by block (`bv * BLOCKS + bu`). Within a block the ring cells come
/// first and the centre cells `[CENTER_LO, CENTER_HI)^2` (always inside the finer level's hole)
/// last, so a level whose finer level draws skips them and blocks wholly inside drop out.
fn block_cells() -> (Vec<(usize, usize)>, Vec<BlockSpan>) {
    let center = |c: usize| (CENTER_LO..CENTER_HI).contains(&c);
    let mut cells = Vec::with_capacity(SIDE * SIDE);
    let mut spans = Vec::with_capacity(BLOCKS * BLOCKS);
    for bv in 0..BLOCKS {
        for bu in 0..BLOCKS {
            let start = cells.len() as u32;
            let (us, vs) = (bu * BLOCK..((bu + 1) * BLOCK).min(SIDE), bv * BLOCK..((bv + 1) * BLOCK).min(SIDE));
            let mut inner = Vec::new();
            for v in vs {
                for u in us.clone() {
                    if center(u) && center(v) {
                        inner.push((u, v));
                    } else {
                        cells.push((u, v));
                    }
                }
            }
            let ring = cells.len() as u32 - start;
            cells.extend_from_slice(&inner);
            spans.push(BlockSpan { start, ring, all: cells.len() as u32 - start });
        }
    }
    (cells, spans)
}

/// The shared index buffer in [`block_cells`] order.
/// Each cell is three quads (top, wall towards +u, wall towards +v) over the vertex ids
/// `cell * 12 + part * 4 + corner` that `ds_far_ring.vsh` expands.
pub fn index_bytes() -> Vec<u8> {
    index_bytes_parts(3)
}

/// [`index_bytes`] with each cell's first `parts` quads (1: tops only, the water pass).
fn index_bytes_parts(parts: u32) -> Vec<u8> {
    let (cells, _) = block_cells();
    let mut out = Vec::with_capacity(cells.len() * 6 * parts as usize);
    for (u, v) in cells {
        let base = ((v * SIDE + u) * 12) as u32;
        for part in 0..parts {
            let a = base + part * 4;
            out.extend_from_slice(&[a, a + 1, a + 2, a + 2, a + 1, a + 3]);
        }
    }
    bytemuck::cast_slice(&out).to_vec()
}

/// Lowest and highest world heights a cell can draw at (the sample encoding's range, the
/// 1-block offset, the stand-in sink and the shader-pack water sink below that).
const CELL_Y_MIN: f64 = -128.0 - 1.0 - 4.0 - 128.0;
const CELL_Y_MAX: f64 = 8064.0;

/// What [`visible_ranges`] needs about one level's placement this frame.
struct LevelView {
    /// Camera-relative world x/z of window cell `(0, 0)`'s centre.
    rel: [f64; 2],
    spacing: f64,
    /// Camera-relative y range every cell lies in, before curvature.
    y: [f64; 2],
    /// Curvature drop per squared block (`FarFrame.cam.w`).
    curvature: f64,
}

/// Index ranges (in cells) of the blocks whose bounds touch the view frustum, adjacent blocks
/// merged into one range. `ring_only` drops each block's centre cells. Window cells map to
/// world space directly (the toroidal slot wrap is in the shader's fetch), so the blocks need no
/// wrapping here.
fn visible_ranges(
    spans: &[BlockSpan],
    planes: &[[f64; 4]; 4],
    view: &LevelView,
    ring_only: bool,
    out: &mut Vec<std::ops::Range<u32>>,
) {
    out.clear();
    let s = view.spacing;
    for bv in 0..BLOCKS {
        let z0 = view.rel[1] + (bv * BLOCK) as f64 * s - 0.51 * s;
        let z1 = view.rel[1] + (((bv + 1) * BLOCK).min(SIDE) as f64 + 0.01) * s; // cells of 1-8 blocks reach half a cell further (far_align)
        for bu in 0..BLOCKS {
            let span = spans[bv * BLOCKS + bu];
            let n = if ring_only { span.ring } else { span.all };
            if n == 0 {
                continue;
            }
            let x0 = view.rel[0] + (bu * BLOCK) as f64 * s - 0.51 * s;
            let x1 = view.rel[0] + (((bu + 1) * BLOCK).min(SIDE) as f64 + 0.01) * s; // cells of 1-8 blocks reach half a cell further (far_align)
            let far2 = x0.abs().max(x1.abs()).powi(2) + z0.abs().max(z1.abs()).powi(2);
            // The octree path sinks cells inside the LOD's reach by 1.5 spacings (`far_sink`).
            let (y0, y1) = (view.y[0] - 1.5 * s - view.curvature * far2, view.y[1]);
            let outside = planes.iter().any(|p| {
                let x = if p[0] >= 0.0 { x1 } else { x0 };
                let y = if p[1] >= 0.0 { y1 } else { y0 };
                let z = if p[2] >= 0.0 { z1 } else { z0 };
                p[0] * x + p[1] * y + p[2] * z + p[3] < 0.0
            });
            if outside {
                continue;
            }
            let r = span.start..span.start + n;
            match out.last_mut() {
                Some(last) if last.end == r.start => last.end = r.end,
                _ => out.push(r),
            }
        }
    }
}

/// Left, right, bottom, top planes of a camera-relative view-projection (inside where
/// `dot(n, p) + d >= 0`), in f64 for the coarse levels' distances.
fn frustum_planes(m: &[f32; 16]) -> [[f64; 4]; 4] {
    let row = |r: usize| [m[r], m[4 + r], m[8 + r], m[12 + r]].map(f64::from);
    let (x, y, w) = (row(0), row(1), row(3));
    let add = |a: [f64; 4], b: [f64; 4], k: f64| std::array::from_fn(|i| a[i] + k * b[i]);
    [add(w, x, 1.0), add(w, x, -1.0), add(w, y, 1.0), add(w, y, -1.0)]
}

struct Gpu {
    rings: [Option<mod_api::StorageBufferRef>; LEVELS],
    mesh: Option<mod_api::MeshRef>,
    /// Cell tops only, for the water pass (counts: a third of `mesh`'s).
    tops: Option<mod_api::MeshRef>,
    spans: Vec<BlockSpan>,
    /// `tree_lod`'s boxes: their buffer (and its size), the version in it, and a vertex-less mesh.
    trees: Option<(mod_api::StorageBufferRef, u64)>,
    trees_version: u64,
    trees_mesh: Option<mod_api::MeshRef>,
}

static GPU: Mutex<Option<Gpu>> = Mutex::new(None);

/// What a frame needs from the renderer's state.
pub struct FrameInputs {
    pub fog_color: [f32; 4],
    pub fog_enabled: bool,
    pub shading: bool,
    pub lod_reach: f32,
    /// Vanilla's loaded half-width in blocks: no ring over it.
    pub vanilla_reach: f32,
    /// Vanilla holds every chunk of its render distance's disc.
    pub vanilla_full: bool,
    pub curvature: bool,
    /// Shader pack active: the ring stops at the pack's DH far plane, whose depth linearisation
    /// is wrong beyond it (0 = no limit).
    pub max_distance: f32,
    /// Where the water surface pass draws (`None`: no pass).
    pub water_stage: Option<mod_api::RenderLevelStage>,
}

/// Where this frame's far-ring fog starts (`FarLevel.blend.z`, f32 bits), for the LOD quads'
/// fog: both haze alike from the same edge, whether or not the ring is GPU-resident.
static FOG_NEAR: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The far ring's fog start this frame (negative or 0: from the camera).
pub fn fog_near() -> f32 {
    f32::from_bits(FOG_NEAR.load(std::sync::atomic::Ordering::Relaxed))
}

/// The viewed level's day time, set each client tick, for the sun's direction.
static DAY_TIME: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(6000);

pub fn set_day_time(ticks: i64) {
    DAY_TIME.store(ticks, std::sync::atomic::Ordering::Relaxed);
}

/// Height-fog parameters `(density, falloff)` the far ring and the LOD quads share.
pub fn fog_params(fog_enabled: bool) -> (f32, f32) {
    if fog_enabled {
        (FOG_DENSITY, FOG_FALLOFF)
    } else {
        (0.0, FOG_FALLOFF)
    }
}

/// Level `level`'s ring, created (zeroed: every slot invalid) on first use. The GPU-resident
/// path's ring jobs write into it.
pub fn ring_buffer(
    host: &dyn mod_api::ClientHost,
    level: usize,
) -> Option<mod_api::StorageBufferRef> {
    let mut guard = GPU.lock().unwrap();
    let gpu = guard.get_or_insert_with(|| Gpu {
        rings: [None; LEVELS],
        mesh: None,
        tops: None,
        spans: Vec::new(),
        trees: None,
        trees_version: 0,
        trees_mesh: None,
    });
    drop_stale_rings(host, gpu);
    if gpu.rings[level].is_none() {
        gpu.rings[level] = host
            .create_storage_buffer(&mod_api::StorageBufferDescriptor::new(LEVEL_BYTES))
            .ok();
    }
    gpu.rings[level]
}

/// After a dimension change the rings hold the old dimension's samples: released (recreated
/// zeroed on next use), so nothing of them draws.
fn drop_stale_rings(host: &dyn mod_api::ClientHost, gpu: &mut Gpu) {
    if far_ring::RINGS_STALE.swap(false, std::sync::atomic::Ordering::Relaxed) {
        for r in gpu.rings.iter_mut().filter_map(Option::take) {
            let _ = r.release(host);
        }
    }
}

/// Runs of consecutive rows of one level as single writes: `(level, first row, bytes)`.
fn merge_rows(uploads: Vec<far_ring::RowUpload>) -> Vec<(usize, usize, Vec<u8>)> {
    let mut out: Vec<(usize, usize, Vec<u8>)> = Vec::new();
    let row_bytes = SIDE * far_ring::SAMPLE_BYTES;
    for up in uploads {
        match out.last_mut() {
            Some((level, first, bytes))
                if *level == up.level && *first + bytes.len() / row_bytes == up.row =>
            {
                bytes.extend_from_slice(&up.bytes);
            }
            _ => out.push((up.level, up.row, up.bytes)),
        }
    }
    out
}

/// Uploads dirty ring rows and prepares one draw per active level.
pub fn prepare(
    host: &dyn mod_api::ClientHost,
    camera: &CameraMatrices,
    inputs: &FrameInputs,
    stage: mod_api::RenderLevelStage,
    context: &mut dyn mod_api::PrepareRenderBuffersContext,
    prepared: &mut Vec<(mod_api::RenderLevelStage, mod_api::PreparedWorldDraw)>,
) {
    use mod_api::{DrawBindings, MeshDraw, TextureSource};
    let (uploads, draws) = far_ring::take_uploads(ROWS_PER_FRAME);
    if !draws.iter().any(|d| d.active) && uploads.is_empty() && crate::tree_lod::built().is_none() {
        return;
    }
    let mut guard = GPU.lock().unwrap();
    let gpu = guard.get_or_insert_with(|| Gpu {
        rings: [None; LEVELS],
        mesh: None,
        tops: None,
        spans: Vec::new(),
        trees: None,
        trees_version: 0,
        trees_mesh: None,
    });
    drop_stale_rings(host, gpu);
    let mut lost = [false; LEVELS];
    for (level, row, bytes) in merge_rows(uploads) {
        if lost[level] {
            continue;
        }
        let ring = match gpu.rings[level] {
            Some(r) => r,
            None => {
                let Ok(r) =
                    host.create_storage_buffer(&mod_api::StorageBufferDescriptor::new(LEVEL_BYTES))
                else {
                    // These rows were taken: send the whole level again next frame.
                    lost[level] = true;
                    continue;
                };
                gpu.rings[level] = Some(r);
                r
            }
        };
        let offset = (row * SIDE * far_ring::SAMPLE_BYTES) as u64;
        if ring.write_range(host, offset, &bytes).is_err() {
            // The new buffer starts empty: every row of the level goes again, not just the rest.
            let _ = ring.release(host);
            gpu.rings[level] = None;
            lost[level] = true;
        }
    }
    for level in (0..LEVELS).filter(|&k| lost[k]) {
        far_ring::mark_level_dirty(level);
    }
    let mesh = match gpu.mesh {
        Some(m) => m,
        None => {
            let indices = index_bytes();
            let dummy = [0u8; 24];
            let vertex = [mod_api::MeshBufferInit::from_bytes(24, &dummy)];
            let desc = mod_api::MeshDescriptor::new(&vertex).with_indices(
                mod_api::MeshIndexInit::from_bytes(mod_api::IndexFormat::Uint32, &indices),
            );
            let Ok(m) = host.create_mesh(&desc) else {
                return;
            };
            gpu.mesh = Some(m);
            m
        }
    };
    let Ok(pipeline) = host.render_assets().render_pipeline(&id(PIPELINE)) else {
        return;
    };
    let water = inputs.water_stage.and_then(|stage| {
        let p = host.render_assets().render_pipeline(&id(WATER_PIPELINE)).ok()?;
        let tops = match gpu.tops {
            Some(m) => m,
            None => {
                let indices = index_bytes_parts(1);
                let dummy = [0u8; 24];
                let vertex = [mod_api::MeshBufferInit::from_bytes(24, &dummy)];
                let desc = mod_api::MeshDescriptor::new(&vertex).with_indices(
                    mod_api::MeshIndexInit::from_bytes(mod_api::IndexFormat::Uint32, &indices),
                );
                let m = host.create_mesh(&desc).ok()?;
                gpu.tops = Some(m);
                m
            }
        };
        Some((stage, p, tops))
    });
    let (density, falloff) = fog_params(inputs.fog_enabled);
    let curvature = if inputs.curvature {
        (0.5 / PLANET_RADIUS) as f32
    } else {
        0.0
    };
    let mut frame = Vec::with_capacity(FRAME_BYTES as usize);
    let mut f32s = |v: &[f32]| {
        v.iter()
            .for_each(|x| frame.extend_from_slice(&x.to_le_bytes()))
    };
    f32s(&camera.view_projection());
    f32s(&[
        camera.position[1] as f32,
        camera.near,
        inputs.lod_reach,
        curvature,
    ]);
    f32s(&[
        inputs.fog_color[0],
        inputs.fog_color[1],
        inputs.fog_color[2],
        density,
    ]);
    let sun = sun_direction(DAY_TIME.load(std::sync::atomic::Ordering::Relaxed));
    f32s(&[sun[0], sun[1], sun[2], falloff]);
    let far = draws
        .iter()
        .enumerate()
        .filter(|(_, d)| d.active)
        .map(|(k, _)| 255.0 * far_ring::spacing(k) as f32)
        .fold(0.0f32, f32::max);
    f32s(&[
        f32::from(u8::from(inputs.shading)),
        0.6,
        far,
        inputs.max_distance,
    ]);
    f32s(&[
        camera.position[0].rem_euclid(16.0) as f32,
        camera.position[2].rem_euclid(16.0) as f32,
        0.0,
        0.0,
    ]);
    let cam_chunk = [
        (camera.position[0].floor() as i64 >> 4) as i32,
        (camera.position[2].floor() as i64 >> 4) as i32,
    ];
    crate::render_bridge::vanilla_drawn_bits(host, cam_chunk, (inputs.vanilla_reach.abs() / 16.0).round() as i32)
        .iter()
        .for_each(|w| frame.extend_from_slice(&w.to_le_bytes()));
    let side = SIDE as i64;
    let tex_id = id(TEXTURE);
    let ready = TEXTURE_READY.load(std::sync::atomic::Ordering::Relaxed);
    // Until the surface texture exists, bind any texture and draw untextured (FarLevel blend.w).
    let (far_tex, textured) = if ready {
        (TextureSource::DynamicTexture(&tex_id), 1.0f32)
    } else {
        (TextureSource::Lightmap, 0.0)
    };
    let vanilla_reach = if far_ring::gpu_resident() && standing_in(far_ring::since_jump(), inputs.vanilla_full) {
        -inputs.vanilla_reach
    } else {
        inputs.vanilla_reach
    };
    FOG_NEAR.store(vanilla_reach.to_bits(), std::sync::atomic::Ordering::Relaxed);
    if gpu.spans.is_empty() {
        gpu.spans = block_cells().1;
    }
    let planes = frustum_planes(&camera.view_projection());
    let mut ranges = Vec::new();
    for (k, draw) in draws.iter().enumerate() {
        let Some(ring) = gpu.rings[k].filter(|_| draw.active) else {
            continue;
        };
        let s = far_ring::spacing(k);
        let rel = [
            (draw.origin[0] * s) as f64 - camera.position[0],
            (draw.origin[1] * s) as f64 - camera.position[2],
        ];
        let level_bytes = |hole: Option<[i64; 4]>| {
        let mut level = Vec::with_capacity(LEVEL_UNIFORM_BYTES as usize);
        for v in [
            draw.origin[0].rem_euclid(side) as i32,
            draw.origin[1].rem_euclid(side) as i32,
            (draw.origin[0] & 0xFF) as i32,
            (draw.origin[1] & 0xFF) as i32,
        ] {
            level.extend_from_slice(&v.to_le_bytes());
        }
        let has_hole = hole.is_some();
        let hole = hole.map_or([1.0, 1.0, 0.0, 0.0], |h| {
            [
                (h[0] - draw.origin[0]) as f32,
                (h[1] - draw.origin[1]) as f32,
                (h[2] - draw.origin[0]) as f32,
                (h[3] - draw.origin[1]) as f32,
            ]
        });
        // The finest drawn level reaches in to the LOD; coarser ones only fill their ring.
        for v in [rel[0] as f32, rel[1] as f32, s as f32, k as f32]
            .into_iter()
            .chain(hole)
            // Negative: for a while after a /tp the ring stands in over vanilla's square,
            // sunk under it, until vanilla's chunks are in.
            .chain([BLEND_START, BLEND_END, vanilla_reach, textured])
        {
            level.extend_from_slice(&v.to_le_bytes());
        }
        // Finer tiles are counted from world sample 2 * (origin mod 512) (bit index mod 32).
        for v in [
            draw.origin[0].rem_euclid(512) as i32,
            draw.origin[1].rem_euclid(512) as i32,
            i32::from(has_hole && far_ring::gpu_resident()),
            i32::from(far_ring::gpu_resident()),
        ] {
            level.extend_from_slice(&v.to_le_bytes());
        }
        for w in draw.finer_tiles {
            level.extend_from_slice(&w.to_le_bytes());
        }
        level
        };
        let level = level_bytes(draw.hole);
        let view = LevelView {
            rel,
            spacing: s as f64,
            y: [CELL_Y_MIN - camera.position[1], CELL_Y_MAX - camera.position[1]],
            curvature: f64::from(curvature),
        };
        let ring_only = draw.hole.is_some() && !draw.all_cells;
        visible_ranges(&gpu.spans, &planes, &view, ring_only, &mut ranges);
        let bindings = DrawBindings::new()
            .inline_uniform("FarFrame", &frame)
            .inline_uniform("FarLevel", &level)
            .storage_buffer("FarSamples", ring.slice(0, LEVEL_BYTES))
            .texture("Lightmap", TextureSource::Lightmap)
            .texture("FarTex", far_tex);
        for r in &ranges {
            match context.draw_mesh(
                stage,
                pipeline,
                mesh,
                MeshDraw::indexed(r.start * 18..r.end * 18, 0),
                &bindings,
            ) {
                Ok(batch) => prepared.push((stage, batch)),
                Err(mod_api::PipelineDrawError::Mesh(mod_api::MeshError::Stale)) => {
                    gpu.mesh = None;
                    return;
                }
                Err(_) => {}
            }
        }
        if let Some((water_stage, water_pipeline, tops)) = water {
            // Its own hole (`LevelDraw::water_hole`): then the centre cells go through it too.
            let water_level = if draw.water_hole == draw.hole {
                level.clone()
            } else {
                visible_ranges(&gpu.spans, &planes, &view, false, &mut ranges);
                level_bytes(draw.water_hole)
            };
            let water_bindings = DrawBindings::new()
                .inline_uniform("FarFrame", &frame)
                .inline_uniform("FarLevel", &water_level)
                .storage_buffer("FarSamples", ring.slice(0, LEVEL_BYTES))
                .texture("Lightmap", TextureSource::Lightmap)
                .texture("FarTex", far_tex);
            for r in &ranges {
                match context.draw_mesh(
                    water_stage,
                    water_pipeline,
                    tops,
                    MeshDraw::indexed(r.start * 6..r.end * 6, 0),
                    &water_bindings,
                ) {
                    Ok(batch) => prepared.push((water_stage, batch)),
                    Err(mod_api::PipelineDrawError::Mesh(mod_api::MeshError::Stale)) => {
                        gpu.tops = None;
                        return;
                    }
                    Err(_) => {}
                }
            }
        }
    }
    draw_trees(
        host,
        gpu,
        camera,
        &frame,
        vanilla_reach,
        textured,
        far_tex,
        pipeline,
        stage,
        context,
        prepared,
    );
}

/// `tree_lod`'s boxes, through the ring's pipeline in its box mode (`FarLevel.fine.w` 2).
#[allow(clippy::too_many_arguments)]
fn draw_trees(
    host: &dyn mod_api::ClientHost,
    gpu: &mut Gpu,
    camera: &CameraMatrices,
    frame: &[u8],
    vanilla_reach: f32,
    textured: f32,
    far_tex: mod_api::TextureSource<'_>,
    pipeline: mod_api::RenderPipelineRef,
    stage: mod_api::RenderLevelStage,
    context: &mut dyn mod_api::PrepareRenderBuffersContext,
    prepared: &mut Vec<(mod_api::RenderLevelStage, mod_api::PreparedWorldDraw)>,
) {
    use mod_api::{DrawBindings, MeshDraw, TextureSource};
    let Some(built) = crate::tree_lod::built() else {
        return;
    };
    if built.boxes == 0 {
        return;
    }
    if gpu.trees_version != built.version {
        let need = built.bytes.len() as u64;
        // After the version before it, only the changed bytes (a new area appends).
        let mut range = if gpu.trees_version + 1 == built.version {
            built.changed.clone()
        } else {
            0..built.bytes.len()
        };
        if gpu.trees.is_none_or(|(_, size)| size < need) {
            range = 0..built.bytes.len();
            if let Some((old, _)) = gpu.trees.take() {
                let _ = old.release(host);
            }
            let size = need.next_power_of_two().max(1 << 16);
            let Ok(b) = host.create_storage_buffer(&mod_api::StorageBufferDescriptor::new(size))
            else {
                return;
            };
            gpu.trees = Some((b, size));
        }
        let Some((buffer, _)) = gpu.trees else {
            return;
        };
        if !range.is_empty() && buffer.write_range(host, range.start as u64, &built.bytes[range]).is_err() {
            let _ = buffer.release(host);
            gpu.trees = None;
            return;
        }
        gpu.trees_version = built.version;
    }
    let Some((buffer, size)) = gpu.trees else {
        return;
    };
    let mesh = match gpu.trees_mesh {
        Some(m) => m,
        None => {
            let dummy = [0u8; 24];
            let vertex = [mod_api::MeshBufferInit::from_bytes(24, &dummy)];
            let Ok(m) = host.create_mesh(&mod_api::MeshDescriptor::new(&vertex)) else {
                return;
            };
            gpu.trees_mesh = Some(m);
            m
        }
    };
    let mut level = Vec::with_capacity(LEVEL_UNIFORM_BYTES as usize);
    for v in [0i32; 4] {
        level.extend_from_slice(&v.to_le_bytes());
    }
    let rel = [
        (built.anchor[0] as f64 - camera.position[0]) as f32,
        (built.anchor[1] as f64 - camera.position[2]) as f32,
    ];
    for v in [
        rel[0],
        rel[1],
        1.0,
        -1.0,
        1.0,
        1.0,
        0.0,
        0.0,
        BLEND_START,
        BLEND_END,
        vanilla_reach,
        textured,
    ] {
        level.extend_from_slice(&v.to_le_bytes());
    }
    for v in [0i32, 0, 0, 2] {
        level.extend_from_slice(&v.to_le_bytes());
    }
    level.resize(LEVEL_UNIFORM_BYTES as usize, 0);
    let bindings = DrawBindings::new()
        .inline_uniform("FarFrame", frame)
        .inline_uniform("FarLevel", &level)
        .storage_buffer("FarSamples", buffer.slice(0, size))
        .texture("Lightmap", TextureSource::Lightmap)
        .texture("FarTex", far_tex);
    // Only the areas in view (most of the reach is behind or beside the camera).
    let planes = frustum_planes(&camera.view_projection());
    let cam_y = camera.position[1];
    let mut ranges: Vec<std::ops::Range<u32>> = Vec::new();
    for a in &built.areas {
        let lo = [f64::from(a.lo[0] + rel[0]), f64::from(a.lo[1]) - cam_y - 64.0, f64::from(a.lo[2] + rel[1])]; // 64: the curvature drop
        let hi = [f64::from(a.hi[0] + rel[0]), f64::from(a.hi[1]) - cam_y, f64::from(a.hi[2] + rel[1])];
        let outside = planes.iter().any(|p| {
            let x = if p[0] >= 0.0 { hi[0] } else { lo[0] };
            let y = if p[1] >= 0.0 { hi[1] } else { lo[1] };
            let z = if p[2] >= 0.0 { hi[2] } else { lo[2] };
            p[0] * x + p[1] * y + p[2] * z + p[3] < 0.0
        });
        if outside {
            continue;
        }
        match ranges.last_mut() {
            Some(last) if last.end == a.boxes.start => last.end = a.boxes.end,
            _ => ranges.push(a.boxes.clone()),
        }
    }
    let v = crate::tree_lod::BOX_VERTICES;
    for r in ranges {
        match context.draw_mesh(stage, pipeline, mesh, MeshDraw::vertices(r.start * v..r.end * v), &bindings) {
            Ok(batch) => prepared.push((stage, batch)),
            Err(mod_api::PipelineDrawError::Mesh(mod_api::MeshError::Stale)) => {
                gpu.trees_mesh = None;
                return;
            }
            Err(_) => {}
        }
    }
}

/// The direction to the sun for a day time in ticks (vanilla `DimensionType.timeOfDay`, the sun
/// rising in the east, +X).
pub fn sun_direction(day_time: i64) -> [f32; 3] {
    let d = ((day_time as f64 / 24_000.0) - 0.25).rem_euclid(1.0);
    let e = 0.5 - (d * std::f64::consts::PI).cos() / 2.0;
    let angle = (d * 2.0 + e) / 3.0 * std::f64::consts::TAU;
    [(-angle.sin()) as f32, angle.cos() as f32, 0.0]
}

/// Releases the GPU rings and mesh (world close); the next frame rebuilds them.
pub fn release(host: &dyn mod_api::ClientHost) {
    if let Some(gpu) = GPU.lock().unwrap().take() {
        for r in gpu.rings.into_iter().flatten() {
            let _ = r.release(host);
        }
        if let Some(m) = gpu.mesh {
            let _ = m.release(host);
        }
        if let Some(m) = gpu.tops {
            let _ = m.release(host);
        }
        if let Some((b, _)) = gpu.trees {
            let _ = b.release(host);
        }
        if let Some(m) = gpu.trees_mesh {
            let _ = m.release(host);
        }
    }
}

/// Forgets the handles without releasing them (Sunrise already retired the mesh).
pub fn forget_mesh() {
    if let Some(gpu) = GPU.lock().unwrap().as_mut() {
        gpu.mesh = None;
        gpu.tops = None;
        gpu.trees_mesh = None;
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn stands_in_until_vanilla_is_whole_then_meshes() {
        use super::standing_in;
        assert!(standing_in(0.5, true), "always right after the jump");
        assert!(standing_in(10.0, false), "vanilla still loading");
        assert!(standing_in(10.1, true), "whole, but not yet meshed");
        assert!(!standing_in(31.0, false), "capped");
        assert!(standing_in(0.2, false), "a new jump");
    }

    use super::*;

    #[test]
    fn index_buffer_is_block_ordered_with_each_centre_last() {
        let bytes = index_bytes();
        let idx: &[u32] = bytemuck::cast_slice(&bytes);
        let cells = SIDE * SIDE;
        assert_eq!(idx.len(), cells * 18);
        assert!(idx.iter().all(|&i| (i as usize) < SIDE * SIDE * 12));
        let (_, spans) = block_cells();
        let center = (CENTER_HI - CENTER_LO) * (CENTER_HI - CENTER_LO);
        assert_eq!(spans.iter().map(|b| (b.all - b.ring) as usize).sum::<usize>(), center);
        let mut next = 0;
        for (k, b) in spans.iter().enumerate() {
            assert_eq!(b.start, next, "blocks are contiguous");
            next += b.all;
            let (bu, bv) = (k % BLOCKS, k / BLOCKS);
            for c in b.start..b.start + b.all {
                let cell = idx[c as usize * 18] as usize / 12;
                let (u, v) = (cell % SIDE, cell / SIDE);
                assert_eq!((u / BLOCK, v / BLOCK), (bu, bv), "cell in its block");
                let inside = (CENTER_LO..CENTER_HI).contains(&u) && (CENTER_LO..CENTER_HI).contains(&v);
                assert_eq!(inside, c >= b.start + b.ring, "centre cells last");
            }
        }
        assert_eq!(next as usize, cells);
        assert_eq!(index_bytes_parts(1).len() * 3, bytes.len());
    }

    /// A camera at the origin looking down +x with a 90 degree frustum, as planes.
    fn planes_looking_plus_x() -> [[f64; 4]; 4] {
        // Inside: x >= |z| and x >= |y| (90 degrees both ways).
        [[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, -1.0, 0.0], [1.0, 1.0, 0.0, 0.0], [1.0, -1.0, 0.0, 0.0]]
    }

    #[test]
    fn culling_keeps_what_is_in_front_and_drops_what_is_behind() {
        let (_, spans) = block_cells();
        let half = (SIDE as f64 - 1.0) / 2.0;
        let view = LevelView {
            rel: [-half * 4.0, -half * 4.0],
            spacing: 4.0,
            y: [CELL_Y_MIN - 64.0, CELL_Y_MAX - 64.0],
            curvature: 0.0,
        };
        let mut ranges = Vec::new();
        visible_ranges(&spans, &planes_looking_plus_x(), &view, false, &mut ranges);
        let drawn: u32 = ranges.iter().map(|r| r.end - r.start).sum();
        assert!(drawn > 0 && (drawn as usize) < SIDE * SIDE / 2, "{drawn}");
        // Every cell in front of the camera within the 90 degree wedge is drawn.
        let (cells, _) = block_cells();
        let in_range = |c: u32| ranges.iter().any(|r| r.contains(&c));
        for (k, &(u, v)) in cells.iter().enumerate() {
            let (x, z) = (view.rel[0] + u as f64 * 4.0, view.rel[1] + v as f64 * 4.0);
            if x > z.abs() + 8.0 {
                assert!(in_range(k as u32), "cell {u},{v} in view but culled");
            }
            if x < -140.0 {
                assert!(!in_range(k as u32), "cell {u},{v} behind but drawn");
            }
        }
        // Ranges are merged and sorted.
        assert!(ranges.windows(2).all(|w| w[0].end < w[1].start));
        // Ring-only drops the centre blocks.
        let mut ring = Vec::new();
        visible_ranges(&spans, &planes_looking_plus_x(), &view, true, &mut ring);
        let ring_drawn: u32 = ring.iter().map(|r| r.end - r.start).sum();
        assert!(ring_drawn < drawn);
    }

    #[test]
    fn consecutive_rows_of_a_level_merge_into_one_write() {
        let row = |level, row| far_ring::RowUpload {
            level,
            row,
            bytes: vec![row as u8; SIDE * far_ring::SAMPLE_BYTES],
        };
        let merged = merge_rows(vec![row(0, 3), row(0, 4), row(0, 5), row(0, 9), row(2, 10), row(2, 11)]);
        let shape: Vec<_> = merged
            .iter()
            .map(|(l, r, b)| (*l, *r, b.len() / (SIDE * far_ring::SAMPLE_BYTES)))
            .collect();
        assert_eq!(shape, [(0, 3, 3), (0, 9, 1), (2, 10, 2)]);
        assert_eq!(merged[0].2[SIDE * far_ring::SAMPLE_BYTES], 4, "rows stay in order");
    }

    #[test]
    fn frustum_planes_match_render_bridge_convention() {
        // Identity view-projection: inside is |x| <= w, |y| <= w with w = 1.
        let mut m = [0.0f32; 16];
        for i in 0..4 {
            m[i * 5] = 1.0;
        }
        let p = frustum_planes(&m);
        let inside = |x: f64, y: f64| p.iter().all(|q| q[0] * x + q[1] * y + q[3] >= 0.0);
        assert!(inside(0.5, -0.5));
        assert!(!inside(1.5, 0.0) && !inside(0.0, -1.5));
    }

    #[test]
    fn sun_is_overhead_at_noon_and_west_at_dusk() {
        let noon = sun_direction(6000);
        assert!(noon[1] > 0.99);
        // Vanilla's sun sets just before 12,800 ticks.
        let dusk = sun_direction(12_700);
        assert!(dusk[0] < -0.9 && dusk[1].abs() < 0.1, "{dusk:?}");
    }
}
