//! Thread-safe bridge between Distant Sunrises mod hooks, background workers, and the GPU-driven
//! renderer (`gpu_arena`, GLSL shaders under `assets/distantsunrises/shaders/`).
//!
//! No `wgpu` types and no `[native.*]`: everything goes through Sunrise's general render API.
//!
//! On the plain classic transparency route, optional `lod_ssao` samples opaque LOD depth and
//! `lod_ssao_apply` composites before translucent LODs. Skip both passes on OIT and under
//! shader packs, where the plain classic slot and depth ordering do not hold.

use crate::api::{LodWorldGenerator, RemoteLodProvider};
use crate::config::DhConfig;
use crate::gen_worker::GenWorkerPool;
use crate::lod::{DimensionLodStore, SectionPos};
use crate::octree::OctreeSectionPos;
use crate::stage3_camera::CameraMatrices;
use crate::storage::{IoResponse, LodIoWorker};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::Instant;

use crate::gpu_arena::{
    ArenaConfig, ArenaError, BuiltSection, GpuArena, MODEL_WORDS,
};

/// Shader ids (`assets/distantsunrises/shaders/{core,compute}/<path>`).
pub const SHADER_SSAO: &str = "distantsunrises:lod_ssao";
pub const SHADER_SSAO_APPLY: &str = "distantsunrises:core/lod_ssao_apply";

pub const PIPELINE_OPAQUE: &str = "distantsunrises:lod_opaque";
pub const PIPELINE_TRANSLUCENT: &str = "distantsunrises:lod_translucent";
pub const PIPELINE_SSAO_APPLY: &str = "distantsunrises:lod_ssao_apply";
pub const PIPELINE_PACK_SHADOW: &str = "distantsunrises:lod_pack_shadow";

/// Compute workgroup sizes; must match `local_size_*` in the `.csh` files.
const SSAO_WORKGROUP: u32 = 8;

fn id(text: &str) -> mod_api::Identifier {
    mod_api::Identifier::parse(text).expect("static identifier")
}

fn plain_ssao_enabled(enabled: bool, improved_transparency: bool, pack_active: bool) -> bool {
    enabled && !improved_transparency && !pack_active
}

/// A storage-buffer layout entry (`std430`, set 1). `min_size` is the size of the GLSL block's
/// fixed part (one array element): the bound slice must hold at least that.
fn storage(name: &str, read_only: bool, min_size: u32) -> mod_api::BindEntry {
    mod_api::BindEntry::new(
        name,
        mod_api::BindingKind::StorageBuffer {
            read_only,
            min_size,
        },
    )
}

/// Shaders of the arena quads (`shaders/core/lod_quad*`, bodies in `shaders/include/`).
pub const SHADER_QUAD: &str = "distantsunrises:core/lod_quad";
pub const SHADER_QUAD_TRANSLUCENT: &str = "distantsunrises:core/lod_quad_translucent";
/// The octree compute passes, in dispatch order (`shaders/compute/lod_*.csh`).
const COMPUTE_RESET: &str = "distantsunrises:lod_reset";
const COMPUTE_SELECT: &str = "distantsunrises:lod_select";
const COMPUTE_SCAN: &str = "distantsunrises:lod_scan";
const COMPUTE_SCATTER: &str = "distantsunrises:lod_scatter";
const COMPUTE_PLACE: &str = "distantsunrises:lod_place";
const COMPUTE_WORKGROUP: u32 = 64;

/// Set-1 bindings of the quad pipelines and the shader-pack prelude, in binding order:
/// `QuadParams`, the arena's quads, owners, section records, models and biome tints, then the
/// `Lightmap` and `BlockAtlas` samplers.
pub fn quad_layout() -> mod_api::BindGroupLayout {
    use mod_api::{Sampler, SamplerAddress, SamplerFilter};
    mod_api::BindGroupLayout::builder()
        .uniform_buffer("QuadParams", QUAD_PARAMS_BYTES)
        .entry(storage("Quads", true, 8))
        .entry(storage("Owners", true, 4))
        .entry(storage("Sections", true, 4))
        .entry(storage("Models", true, 4))
        .entry(storage("Tints", true, 4))
        .sampler(
            "Lightmap",
            Sampler::new(SamplerFilter::Linear, SamplerAddress::ClampToEdge),
        )
        .sampler(
            "BlockAtlas",
            Sampler::new(SamplerFilter::Nearest, SamplerAddress::ClampToEdge),
        )
        .build()
        .expect("static quad layout")
}

/// Bytes of the `QuadParams` block (`shaders/include/lod_quad_blocks.glsl`).
pub const QUAD_PARAMS_BYTES: u32 = 160 + VANILLA_DRAWN_WORDS as u32 * 4;

/// Radius (chunks) of the square around the camera's chunk that [`vanilla_drawn_bits`] covers.
pub const VANILLA_DRAWN_RADIUS: i32 = 40;
const VANILLA_DRAWN_SIDE: i32 = 2 * VANILLA_DRAWN_RADIUS + 1;
/// `u32`s of the bitmap, rounded up to whole `uvec4`s (std140 array stride).
pub const VANILLA_DRAWN_WORDS: usize =
    ((VANILLA_DRAWN_SIDE * VANILLA_DRAWN_SIDE) as usize).div_ceil(128) * 4;

/// The chunk columns vanilla draws (`visit_rendered_chunk_columns`) as a bitmap around
/// `cam_chunk`: bit `(dz + R) * (2R + 1) + (dx + R)`. The LOD is cut only where vanilla really
/// draws: a radius alone left LOD sea floor bare (its water cut a chunk further out) wherever
/// vanilla had not meshed an edge chunk, and holes over chunks still loading.
pub fn vanilla_drawn_bits(
    host: &dyn mod_api::ClientHost,
    cam_chunk: [i32; 2],
    render_distance: i32,
) -> [u32; VANILLA_DRAWN_WORDS] {
    let mut bits = [0u32; VANILLA_DRAWN_WORDS];
    let _ = host.visit_rendered_chunk_columns(&mut |[x, z]| {
        let (dx, dz) = (x - cam_chunk[0], z - cam_chunk[1]);
        // Meshed is not drawn: vanilla draws only the columns in its view distance's circle
        // (`ChunkTrackingView.isInViewDistance`), not the square's corners it loads and meshes.
        // Taking those for drawn hid the far terrain there: sky through the corners.
        if dx.abs() <= VANILLA_DRAWN_RADIUS
            && dz.abs() <= VANILLA_DRAWN_RADIUS
            && in_view_distance(dx, dz, render_distance)
        {
            let i = ((dz + VANILLA_DRAWN_RADIUS) * VANILLA_DRAWN_SIDE + dx + VANILLA_DRAWN_RADIUS)
                as usize;
            bits[i / 32] |= 1 << (i % 32);
        }
        std::ops::ControlFlow::Continue(())
    });
    bits
}

/// `ChunkTrackingView.isInViewDistance` (`sunrise_level::chunk_streamer::in_view_distance`):
/// a column of slack on each axis.
pub fn in_view_distance(dx: i32, dz: i32, radius: i32) -> bool {
    let gap = |d: i32| i64::from((d.abs() - 1).max(0));
    gap(dx) * gap(dx) + gap(dz) * gap(dz) < i64::from(radius) * i64::from(radius)
}

/// The `QuadParams` block: camera-relative view-projection, the camera split, near plane,
/// `fog_and_clip` (as `prepare_draws` computes it), fog colour, then shading, the vanilla mask
/// (chunks), the camera's y and where the GPU far ring's water starts, then where the far-ring
/// fog starts (the far ring's own, [`crate::far_ring_gpu::fog_near`]), then the chunks vanilla
/// draws ([`vanilla_drawn_bits`]).
#[allow(clippy::too_many_arguments)]
pub fn quad_params_bytes(
    view_proj: &[f32; 16],
    camera: [f64; 3],
    near: f32,
    fog_and_clip: [f32; 4],
    fog_color: [f32; 4],
    shading: bool,
    mask_chunks: f32,
    ring_water_from: f32,
    far_fog_near: f32,
    vanilla_drawn: &[u32; VANILLA_DRAWN_WORDS],
) -> Vec<u8> {
    let (base, sub) = camera_split(camera);
    Std140(Vec::with_capacity(QUAD_PARAMS_BYTES as usize))
        .f32s(view_proj)
        .i32s(&[base[0], base[1], base[2], 0])
        .f32s(&[sub[0], sub[1], sub[2], near])
        .f32s(&fog_and_clip)
        .f32s(&fog_color)
        .f32s(&[f32::from(shading), mask_chunks, camera[1] as f32, ring_water_from])
        .f32s(&[far_fog_near, 0.0, 0.0, 0.0])
        .u32s(vanilla_drawn)
        .0
}

/// Bytes of the `SelectParams` block of the octree compute shaders.
const SELECT_PARAMS_BYTES: u32 = 128;

/// The compute passes' layout (each `.csh` declares all of it). The indirect dispatches
/// (`lod_scatter`, `lod_place`) leave out `Ctrl`, which holds their arguments: one buffer may not
/// be both indirect and writable storage in a dispatch.
fn select_layout(with_ctrl: bool) -> mod_api::BindGroupLayout {
    let mut b = mod_api::BindGroupLayout::builder()
        .uniform_buffer("SelectParams", SELECT_PARAMS_BYTES)
        .entry(storage("Sections", true, 4))
        .entry(storage("Nodes", true, 4))
        .entry(storage("Cmds", false, 4));
    if with_ctrl {
        b = b.entry(storage("Ctrl", false, 4));
    }
    b.entry(storage("Hist", false, 4))
        .entry(storage("Items", false, 4))
        .build()
        .expect("static select layout")
}

/// Left, right, bottom, top planes of `view_proj` (camera-relative): inside where
/// `dot(n, p) + d >= 0`. No near or far plane (reversed infinite depth).
fn frustum_planes(m: &[f32; 16]) -> [[f32; 4]; 4] {
    let row = |r: usize| [m[r], m[4 + r], m[8 + r], m[12 + r]];
    let (x, y, w) = (row(0), row(1), row(3));
    let add = |a: [f32; 4], b: [f32; 4], k: f32| std::array::from_fn(|i| a[i] + k * b[i]);
    [add(w, x, 1.0), add(w, x, -1.0), add(w, y, 1.0), add(w, y, -1.0)]
}

/// The `SelectParams` block: camera split and render distance, refine distances for detail
/// 1..4 (`gpu_arena::wants_refine`), high-water, compact / sort flags, first translucent
/// command, and the frustum planes.
#[allow(clippy::too_many_arguments)]
fn select_params_bytes(
    view_proj: &[f32; 16],
    camera: [f64; 3],
    render_distance: f32,
    split: [f32; 4],
    high_water: u32,
    compact: bool,
    sort: bool,
    first_translucent: u32,
) -> Vec<u8> {
    let (base, sub) = camera_split(camera);
    let mut w = Std140(Vec::with_capacity(SELECT_PARAMS_BYTES as usize))
        .i32s(&[base[0], base[1], base[2], 0])
        .f32s(&[sub[0], sub[1], sub[2], render_distance])
        .f32s(&split)
        .u32s(&[high_water, u32::from(compact), u32::from(sort), first_translucent]);
    for plane in frustum_planes(view_proj) {
        w = w.f32s(&plane);
    }
    w.0
}

/// Registers render and compute pipelines. Called from `Hooks::register_render_pipelines`.
pub fn register_pipelines(event: &mut mod_api::RegisterRenderPipelinesEvent<'_>) {
    use crate::shader_pack::{DhPackSlot, LOD_STENCIL_MASK};
    use mod_api::{
        DepthCompare, DepthState, PipelineBlend, PrimitiveTopology, RenderPipeline,
        StencilOperation::Keep, StencilPerFaceTest, StencilTest, WorldDepth,
    };
    // LOD draws only where vanilla terrain left the stencil at its reference, never writing it.
    let stencil = StencilTest::both(
        StencilPerFaceTest::new(Keep, Keep, Keep, DepthCompare::Equal),
        LOD_STENCIL_MASK.read_mask.into(),
        LOD_STENCIL_MASK.write_mask.into(),
        LOD_STENCIL_MASK.reference.into(),
    );
    let quad = |pipeline: &str, shader: &str, blend, slot: DhPackSlot| {
        let depth = DepthState::new(DepthCompare::GreaterEqual, true);
        RenderPipeline::new(id(pipeline), id(shader), blend, WorldDepth::Tested)
            .depth_write(true)
            .depth_stencil(Some(if slot.stencil_masked() {
                depth.stencil_test(Some(stencil))
            } else {
                depth
            }))
            .topology(PrimitiveTopology::Triangles)
            .cull(false)
            .bind_group_layout(quad_layout())
            .pack_binding(slot.pack_binding())
    };
    event.register(quad(
        PIPELINE_OPAQUE,
        SHADER_QUAD,
        PipelineBlend::Opaque,
        DhPackSlot::Terrain,
    ));
    event.register(quad(
        PIPELINE_TRANSLUCENT,
        SHADER_QUAD_TRANSLUCENT,
        PipelineBlend::Translucent,
        DhPackSlot::Water,
    ));
    event.register(
        quad(
            PIPELINE_PACK_SHADOW,
            SHADER_QUAD,
            PipelineBlend::Opaque,
            DhPackSlot::Shadow,
        )
        .optional(),
    );
    crate::far_ring_gpu::register(event);
    register_compute(event);
}

/// Octree compute pipelines and SSAO.
fn compute_pipelines() -> Vec<mod_api::ComputePipeline> {
    use mod_api::{
        BindGroupLayout, ComputePipeline, Sampler, SamplerAddress, SamplerFilter,
        StorageImageAccess,
    };
    let mut all: Vec<ComputePipeline> = [
        COMPUTE_RESET,
        COMPUTE_SELECT,
        COMPUTE_SCAN,
        COMPUTE_SCATTER,
        COMPUTE_PLACE,
    ]
    .iter()
    .map(|&name| {
        let indirect = name == COMPUTE_SCATTER || name == COMPUTE_PLACE;
        ComputePipeline::builder(id(name), id(name))
            .bind_group_layout(select_layout(!indirect))
            .build()
    })
    .collect();
    all.extend([
        ComputePipeline::builder(id("distantsunrises:lod_ssao"), id(SHADER_SSAO))
            .bind_group_layout(
                BindGroupLayout::builder()
                    .uniform_buffer("SsaoParams", 32)
                    .sampler(
                        "WorldDepthTex",
                        Sampler::new(SamplerFilter::Nearest, SamplerAddress::ClampToEdge),
                    )
                    .entry(mod_api::BindEntry::new(
                        "SsaoOut",
                        mod_api::BindingKind::StorageImage {
                            access: StorageImageAccess::WriteOnly,
                        },
                    ))
                    .build()
                    .expect("static ssao layout"),
            )
            .build(),
    ]);
    all.extend(crate::far_gen_gpu::pipelines());
    all
}

fn register_compute(event: &mut mod_api::RegisterRenderPipelinesEvent<'_>) {
    use mod_api::{BindGroupLayout, Sampler, SamplerAddress, SamplerFilter};
    for pipeline in compute_pipelines() {
        event.compute_pipeline(pipeline);
    }
    event.register(
        mod_api::RenderPipeline::new(
            id(PIPELINE_SSAO_APPLY),
            id(SHADER_SSAO_APPLY),
            mod_api::PipelineBlend::Translucent,
            mod_api::WorldDepth::ThroughWalls,
        )
        .topology(mod_api::PrimitiveTopology::Triangles)
        .cull(false)
        .bind_group_layout(
            BindGroupLayout::builder()
                .sampler(
                    "SsaoTex",
                    Sampler::new(SamplerFilter::Nearest, SamplerAddress::ClampToEdge),
                )
                .build()
                .expect("static ssao_apply layout"),
        ),
    );
}

/// Writes `v` as little-endian f32s / u32s / i32s into a std140 byte buffer.
struct Std140(Vec<u8>);

impl Std140 {
    fn f32s(mut self, v: &[f32]) -> Self {
        v.iter()
            .for_each(|x| self.0.extend_from_slice(&x.to_le_bytes()));
        self
    }
    fn u32s(mut self, v: &[u32]) -> Self {
        v.iter()
            .for_each(|x| self.0.extend_from_slice(&x.to_le_bytes()));
        self
    }
    fn i32s(mut self, v: &[i32]) -> Self {
        v.iter()
            .for_each(|x| self.0.extend_from_slice(&x.to_le_bytes()));
        self
    }
}


/// Camera block position split into its 32-block section (`>> 5`) and the sub-section remainder,
/// so shader math stays in f32 near the camera.
pub fn camera_split(camera: [f64; 3]) -> ([i32; 3], [f32; 3]) {
    let base = camera.map(|c| (c.floor() as i64 >> 5) as i32);
    let sub = std::array::from_fn(|i| (camera[i] - f64::from(base[i] << 5)) as f32);
    (base, sub)
}

/// Half-resolution SSAO target size, rounded up.
fn ssao_size(viewport: [u32; 2]) -> [u32; 2] {
    [viewport[0].div_ceil(2), viewport[1].div_ceil(2)]
}

/// Mod-owned half-resolution `R32Float` SSAO output target, resized with the viewport.
#[derive(Clone, Copy)]
struct SsaoTarget {
    target: mod_api::RenderTargetRef,
    size: [u32; 2],
}

static SSAO: Mutex<Option<SsaoTarget>> = Mutex::new(None);

/// Whether the frame graph accepted the SSAO pass and dispatch for the current target. Reset at
/// the start of compute setup and on invalidation so the composite never samples old AO.
static SSAO_WRITTEN: AtomicBool = AtomicBool::new(false);

impl SsaoTarget {
    fn dest(&self) -> mod_api::StorageImageBinding {
        mod_api::StorageImageBinding::new(self.target, 0, 0)
    }
    fn source(&self) -> mod_api::TextureSource<'static> {
        mod_api::TextureSource::RenderTargetColorMip(mod_api::RenderTargetMipView::single(
            self.target,
            0,
            0,
        ))
    }
}

fn ensure_ssao(
    host: &dyn mod_api::ClientHost,
    size: [u32; 2],
    slot: &Mutex<Option<SsaoTarget>>,
    written: &AtomicBool,
) -> Option<SsaoTarget> {
    use mod_api::{RenderTargetDescriptor, RenderTargetFormat, StorageImageAccess};
    let mut slot = slot.lock().unwrap();
    if let Some(s) = slot.filter(|s| s.size == size) {
        return Some(s);
    }
    release_ssao(host, &mut slot, written);
    let desc = RenderTargetDescriptor::new(size)
        .color_target(RenderTargetFormat::R32Float)
        .mip_levels(1)
        .storage(StorageImageAccess::WriteOnly);
    let target = host.create_render_target(&desc).ok()?;
    let made = SsaoTarget { target, size };
    *slot = Some(made);
    Some(made)
}

fn release_ssao(
    host: &dyn mod_api::ClientHost,
    slot: &mut Option<SsaoTarget>,
    written: &AtomicBool,
) {
    if let Some(old) = slot.take() {
        let _ = old.target.release(host);
    }
    written.store(false, Ordering::Release);
}

/// Releases the SSAO target on logout or when the frame graph refuses it as stale.
pub fn drop_ssao(host: &dyn mod_api::ClientHost) {
    release_ssao(host, &mut SSAO.lock().unwrap(), &SSAO_WRITTEN);
}

fn is_ssao_target_stale(err: &mod_api::FrameGraphError) -> bool {
    matches!(
        err,
        mod_api::FrameGraphError::InvalidTarget(mod_api::RenderTargetError::Stale)
    )
}

/// Near-clip plane in blocks, adapted from Distant Horizons' `RenderUtil` (LGPL-3.0; see
/// `THIRD_PARTY_NOTICES.md`).
///
/// With a shader pack active, DH's automatic overdraw ratio is `0.2` (keeping screen corners from
/// cutting out); without a pack, auto mode (`< 0.0`) scales by vanilla render distance
/// (`<=2: 0.2`, `<=4: 0.3`, `<=6: 0.6`, `<=10: 0.8`, `>10: 0.9`) and explicit values clamp to
/// `0.05..=1.0`. Divided by the fixed 70° corner-frustum factor so frustum corners stay inside
/// vanilla's render distance regardless of zoom FOV.
fn dh_near_clip_plane(
    vanilla_far_blocks: f32,
    overdraw_prevention: f32,
    aspect: f32,
    shader_pack_active: bool,
) -> f32 {
    let overdraw = if shader_pack_active {
        0.2
    } else if overdraw_prevention < 0.0 {
        let rd_chunks = (vanilla_far_blocks / 16.0).round() as i32;
        if rd_chunks <= 2 {
            0.2
        } else if rd_chunks <= 4 {
            0.3
        } else if rd_chunks <= 6 {
            0.6
        } else if rd_chunks <= 10 {
            0.8
        } else {
            0.9
        }
    } else {
        overdraw_prevention.clamp(0.05, 1.0)
    };
    let near_clip = (vanilla_far_blocks * overdraw).max(1.0);
    let aspect = f64::from(aspect.max(0.1));
    let tan_half_fov = (70.0_f64.to_radians() * 0.5).tan();
    let denom = (1.0 + tan_half_fov * tan_half_fov * (aspect * aspect + 1.0)).sqrt();
    (f64::from(near_clip) / denom) as f32
}

/// Vanilla's loaded chunk disc minus a one-chunk margin (its edge chunks may still be loading or
/// fogged). Capped by the chunks vanilla really holds, so a server view distance below the client
/// render distance, or chunks still arriving, never leave a ring with neither vanilla nor LOD.
/// Off with the near clip (`overdraw_prevention == 0`).
fn vanilla_mask_chunks(frame: &RenderFrameParams, clip_dist: f32) -> f32 {
    if clip_dist <= 0.0 {
        return 0.0;
    }
    let rd = (frame.vanilla_far_blocks / 16.0).round();
    (rd.min(frame.vanilla_loaded_radius_chunks) - 1.0).max(0.0)
}

/// Distance (chunks) from `cam_chunk` to the nearest chunk within `rd` that vanilla has not
/// loaded: every chunk strictly closer is loaded. `rd` when the whole disc is loaded, 0 when the
/// camera's own chunk is missing. O(rd²) lookups; cached per camera chunk by the caller.
fn loaded_disc_radius_chunks(loaded: &HashSet<[i32; 2]>, cam_chunk: [i32; 2], rd: i32) -> f32 {
    let rd = rd.max(0);
    let mut min_d2 = i64::from(rd) * i64::from(rd);
    let mut missing = false;
    for dz in -rd..=rd {
        for dx in -rd..=rd {
            let d2 = i64::from(dx * dx + dz * dz);
            if d2 > min_d2 || (missing && d2 >= min_d2) {
                continue;
            }
            if !loaded.contains(&[cam_chunk[0] + dx, cam_chunk[1] + dz]) {
                min_d2 = d2;
                missing = true;
            }
        }
    }
    if missing {
        (min_d2 as f32).sqrt()
    } else {
        rd as f32
    }
}

/// Consistent near-clip distance shared between the LOD dither fade and compute SSAO; `0.0` disables clipping when `overdraw_prevention == 0.0`.
fn vanilla_clip_dist(frame: &RenderFrameParams, aspect: f32) -> f32 {
    if frame.config.overdraw_prevention != 0.0 {
        dh_near_clip_plane(
            frame.vanilla_far_blocks,
            frame.config.overdraw_prevention,
            aspect,
            false,
        )
    } else {
        0.0
    }
}

/// Sections built off-thread and waiting for a `&mut ClientHost` to reach the arena.
static PENDING_SECTIONS: Mutex<Vec<(SectionKey, BuiltSection)>> = Mutex::new(Vec::new());

/// Section uploads per upload pass (µs), set by the CPU profile; what doesn't fit waits for the
/// next pass, ahead of anything queued since.
static UPLOAD_BUDGET_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1_000);

pub(crate) fn set_upload_budget(budget: std::time::Duration) {
    UPLOAD_BUDGET_US.store(
        budget.as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Time of the previous `prepare_draws`, for the generation throttle's frame time.
static LAST_FRAME: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// One shared GPU geometry arena survives dimension and world changes. Only
/// the active world owns arena section slots (flushed to the GPU on the next enabled upload tick).
/// `RenderResourceReuse` recycles the geometry buffer via `getOrCreateGeometryBuffer` /
/// `giveBackGeometryBuffer` rather than reallocating VRAM.
/// Integrated unloads clear the departing dimension's GPU slots and upload residency but keep
/// its CPU octree for fast re-upload. [`crate::pipeline::client_tick`] admits completions only
/// for the active live dimension.
static ARENA: Mutex<Option<ArenaState>> = Mutex::new(None);

/// Identity of an uploaded section: `(dimension, lod level, section position)`.
pub type SectionKey = (String, u8, [i32; 3]);

struct ArenaState {
    arena: GpuArena,
    /// Shared quad index pattern (`0,1,2,2,1,3` per quad) the indirect commands index into.
    /// `None` after a Sunrise mesh retirement until recreated on demand in `prepare_draws`.
    quad_mesh: Option<mod_api::MeshRef>,
    ids: HashMap<SectionKey, u32>,
}

/// Model words, biome tint words and the baked face atlas (RGBA8, `ATLAS_SIDE²`).
type Tables = (Vec<u32>, Vec<u32>, Vec<u8>);

/// Queued table upload held under one mutex so full-table retries and tint-only updates never
/// nest locks or overwrite newer tints.
#[derive(Debug, PartialEq, Eq)]
enum PendingTables {
    Full(Tables),
    TintsOnly(Vec<u32>),
    /// Models appended to the uploaded table: their words from `first_model`, the whole tint
    /// table, and the atlas rows their tiles touched (`(first row, RGBA8 rows)`).
    Append {
        first_model: u32,
        words: Vec<u32>,
        tints: Vec<u32>,
        rows: Option<(u32, Vec<u8>)>,
    },
}

/// A model-table write: words from model `first`.
struct ModelWrite<'a> {
    first: u32,
    words: &'a [u32],
}

/// An atlas write: the whole texture, or rows from `y0` of an existing one.
enum AtlasWrite<'a> {
    Full(&'a [u8]),
    Rows { y0: u32, rgba: &'a [u8] },
}

static PENDING_TABLES: Mutex<Option<PendingTables>> = Mutex::new(None);
static ATLAS_CREATED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Id of the dynamic texture holding the baked per-face texels.
pub const ATLAS_TEXTURE: &str = "distantsunrises:lod_atlas";

/// Queues the baked model words and biome tint words for the next `upload_pending` (they replace
/// the previous tables, which a resource reload or new block id makes stale).
pub fn queue_model_tables(model_words: Vec<u32>, biome_tint_words: Vec<u32>, atlas: Vec<u8>) {
    *PENDING_TABLES.lock().unwrap() =
        Some(PendingTables::Full((model_words, biome_tint_words, atlas)));
}

/// Queues models appended since the last table upload (see [`PendingTables::Append`]). Refused
/// (`false`: the caller queues full tables instead) unless the atlas exists and nothing but a
/// tint refresh is pending, which the append's newer tints replace.
pub fn queue_model_append(
    first_model: u32,
    words: Vec<u32>,
    tints: Vec<u32>,
    rows: Option<(u32, Vec<u8>)>,
) -> bool {
    let mut slot = PENDING_TABLES.lock().unwrap();
    if !ATLAS_CREATED.load(std::sync::atomic::Ordering::Relaxed)
        || !matches!(*slot, None | Some(PendingTables::TintsOnly(_)))
    {
        return false;
    }
    *slot = Some(PendingTables::Append {
        first_model,
        words,
        tints,
        rows,
    });
    true
}

fn enqueue_biome_tints(slot: &mut Option<PendingTables>, biome_tint_words: Vec<u32>) {
    match slot {
        Some(PendingTables::Full((_, pending_tints, _)))
        | Some(PendingTables::Append {
            tints: pending_tints,
            ..
        }) => {
            *pending_tints = biome_tint_words;
        }
        _ => *slot = Some(PendingTables::TintsOnly(biome_tint_words)),
    }
}

/// Queues only the biome tint table for the next `upload_pending` without rebuilding models or
/// the face atlas (used when a newly encountered biome or active level updates water tints).
/// If a full-table upload is already pending (including an atlas retry), updates its tint words
/// in place so a retry can never overwrite newer tints.
pub fn queue_biome_tints(biome_tint_words: Vec<u32>) {
    enqueue_biome_tints(&mut PENDING_TABLES.lock().unwrap(), biome_tint_words);
}

/// Queues a mesh. An empty mesh retires old geometry but only resolves its octant with coverage.
pub fn submit_built_section(key: SectionKey, section: BuiltSection) {
    crate::frame_log::mesh_completed(section.quads.len() as u64);
    PENDING_SECTIONS.lock().unwrap().push((key, section));
}

/// Most quads one indirect command can span (a 32³ section's worth of faces in one bucket).
const MAX_QUADS_PER_COMMAND: u32 = 1 << 16;

/// A mesh holding only the shared quad index buffer; its one vertex binding is never read (the
/// vertex stages pull quads from the arena by `gl_VertexID`). It has the stride of the default
/// `position_tex_color` binding, which a pipeline with no declared binding must be drawn with.
fn create_quad_mesh(
    host: &dyn mod_api::ClientHost,
) -> Result<mod_api::MeshRef, crate::gpu_arena::ArenaError> {
    use mod_api::{IndexFormat, MeshBufferInit, MeshDescriptor, MeshIndexInit};
    let mut bytes = Vec::with_capacity(MAX_QUADS_PER_COMMAND as usize * 24);
    for q in 0..MAX_QUADS_PER_COMMAND {
        for i in [0u32, 1, 2, 2, 1, 3] {
            bytes.extend_from_slice(&(q * 4 + i).to_le_bytes());
        }
    }
    let dummy = [0u8; 24];
    let vertex = [MeshBufferInit::from_bytes(24, &dummy)];
    let desc = MeshDescriptor::new(&vertex)
        .with_indices(MeshIndexInit::from_bytes(IndexFormat::Uint32, &bytes));
    host.create_mesh(&desc)
        .map_err(|_| crate::gpu_arena::ArenaError::Buffer(mod_api::BufferError::Unavailable))
}

/// Creates the arena on first use (ruling 2: it then survives reloads and world close),
/// uploads pending sections and flushes metadata. Call from `client_tick_pre`. Errors are logged
/// through [`report`]; the frame goes on without them.
pub(crate) fn upload_pending(
    host: &mut dyn mod_api::ClientHost,
    active_dim: Option<&str>,
    y_bounds: Option<(i32, i32)>,
) {
    crate::far_ring_gpu::ensure_texture(host);
    report_arena(
        "arena upload",
        try_upload_pending(host, active_dim, y_bounds),
    );
}

/// Allocates the arena buffers first, then the shared quad mesh; a mesh failure releases every
/// buffer so nothing leaks.
fn create_state(
    host: &mut dyn mod_api::ClientHost,
    config: ArenaConfig,
) -> Result<ArenaState, ArenaError> {
    let arena = GpuArena::new(host, config)?;
    match create_quad_mesh(&*host) {
        Ok(quad_mesh) => Ok(ArenaState {
            arena,
            quad_mesh: Some(quad_mesh),
            ids: HashMap::new(),
        }),
        Err(e) => {
            arena.release(host);
            Err(e)
        }
    }
}

/// Releases the quad mesh and every arena buffer, ignoring failures.
fn release_state(host: &mut dyn mod_api::ClientHost, state: ArenaState) {
    if let Some(mesh) = state.quad_mesh {
        let _ = mesh.release(&*host);
    }
    state.arena.release(host);
}

/// The live quad mesh, recreated into `slot` when a Sunrise mesh retirement cleared it.
fn ensure_quad_mesh(
    host: &dyn mod_api::ClientHost,
    slot: &mut Option<mod_api::MeshRef>,
) -> Result<mod_api::MeshRef, ArenaError> {
    if let Some(mesh) = *slot {
        return Ok(mesh);
    }
    let mesh = create_quad_mesh(host)?;
    *slot = Some(mesh);
    Ok(mesh)
}

/// Answers world close / client disconnect (`recipe_properties.rs:37 -> 46` ->
/// `native_lifecycle.rs:232`, `clear_mod_meshes()`), which runs after `client_player_logging_out`
/// on both integrated and remote clients (never on dimension change). Releases best-effort and
/// clears the handle, leaving `GpuArena` intact; `prepare_draws` recreates it on demand.
pub fn drop_quad_mesh(host: &dyn mod_api::ClientHost) {
    if let Some(state) = ARENA.lock().unwrap().as_mut()
        && let Some(old) = state.quad_mesh.take()
    {
        let _ = old.release(host);
    }
}

/// Answers resource reload (`packs/mod.rs:650 -> 742`), where `clear_mod_meshes()` has already
/// retired the handle before `client_resources_reloaded` fires (and `ClientReloadHost` has no
/// `MeshContext`). Clears the handle, leaving `GpuArena` intact.
pub fn clear_quad_mesh() {
    if let Some(state) = ARENA.lock().unwrap().as_mut() {
        state.quad_mesh = None;
    }
}

/// A draw named a mesh Sunrise already retired.
fn is_mesh_stale(err: &mod_api::PipelineDrawError) -> bool {
    matches!(
        err,
        mod_api::PipelineDrawError::Mesh(mod_api::MeshError::Stale)
    )
}

/// `(drawn sections, drawn quads)` for the status line when a terrain draw was prepared;
/// `None` clears the status counters without counting a drawn frame.
fn prepared_frame_counts(
    prepared_terrain_draws: u32,
    section_high_water: u32,
    live_sections: usize,
) -> Option<(u64, u64)> {
    (prepared_terrain_draws > 0).then_some((section_high_water as u64, live_sections as u64))
}

/// Puts `tables` back in the queue unless newer ones were queued meanwhile. If a tint-only
/// refresh arrived while a full-table upload was in flight, fold the newer tints into the
/// restored full-table retry so neither the retry nor the fresher tints are lost.
fn restore_tables_if_empty(slot: &mut Option<PendingTables>, tables: PendingTables) {
    match (&*slot, tables) {
        (None, queued) => *slot = Some(queued),
        (Some(PendingTables::TintsOnly(_)), PendingTables::Full((models, _, atlas))) => {
            if let Some(PendingTables::TintsOnly(newer_tints)) = slot.take() {
                *slot = Some(PendingTables::Full((models, newer_tints, atlas)));
            }
        }
        (
            Some(PendingTables::TintsOnly(_)),
            PendingTables::Append {
                first_model,
                words,
                rows,
                ..
            },
        ) => {
            if let Some(PendingTables::TintsOnly(tints)) = slot.take() {
                *slot = Some(PendingTables::Append {
                    first_model,
                    words,
                    tints,
                    rows,
                });
            }
        }
        _ => {}
    }
}

/// Drops every queued mesh of `dimension`.
fn purge_pending_dimension(pending: &mut Vec<(SectionKey, BuiltSection)>, dimension: &str) {
    pending.retain(|(key, _)| key.0 != dimension);
}

/// The arena is dead: keeps the `queued` tables for the replacement, hands the old state to
/// `teardown_state`, and drops every queued mesh (they may belong to dimensions that unload
/// before the replacement exists, and the replacement is re-filled from the stores).
fn apply_arena_loss<T>(
    arena_slot: &mut Option<T>,
    tables_slot: &mut Option<PendingTables>,
    pending: &mut Vec<(SectionKey, BuiltSection)>,
    queued: PendingTables,
    teardown_state: impl FnOnce(T),
) {
    // An append only extends the lost arena's tables; the replacement gets full ones
    // (`reset_arena_state` marks the models for a full upload).
    if !matches!(queued, PendingTables::Append { .. }) {
        restore_tables_if_empty(tables_slot, queued);
    }
    if let Some(state) = arena_slot.take() {
        teardown_state(state);
    }
    pending.clear();
}

/// The renderer or a handle is gone, so a new arena is needed. Payload errors such as
/// `OutOfRange` are not: an identical arena would refuse the same payload again.
fn is_arena_lost(err: &ArenaError) -> bool {
    matches!(
        err,
        ArenaError::Buffer(
            mod_api::BufferError::Unavailable
                | mod_api::BufferError::Stale
                | mod_api::BufferError::NotOwned
        )
    )
}

/// What became of a table publication.
#[derive(Debug, PartialEq, Eq)]
enum Published {
    Done,
    /// The atlas was refused; keep the arena and try again next tick.
    Retry(PendingTables),
    /// A write found the arena dead; the tables are kept for the replacement.
    ArenaLost(PendingTables),
}

/// Writes the queued tables through the given writers. Write failures go to `on_error` with their
/// site; only a lost arena stops the publication.
fn publish_tables_with(
    queued: PendingTables,
    mut on_error: impl FnMut(&'static str, ArenaError),
    mut write_models: impl FnMut(ModelWrite<'_>) -> Result<(), ArenaError>,
    mut write_tints: impl FnMut(&[u32]) -> Result<(), ArenaError>,
    mut write_atlas: impl FnMut(AtlasWrite<'_>) -> bool,
) -> Published {
    match queued {
        PendingTables::Append {
            first_model,
            words,
            tints,
            rows,
        } => {
            for (what, r) in [
                ("write models", write_models(ModelWrite { first: first_model, words: &words })),
                ("write biome tints", write_tints(&tints)),
            ] {
                if let Err(e) = r {
                    let lost = is_arena_lost(&e);
                    on_error(what, e);
                    if lost {
                        return Published::ArenaLost(PendingTables::Append {
                            first_model,
                            words,
                            tints,
                            rows,
                        });
                    }
                }
            }
            match &rows {
                Some((y0, rgba)) if !write_atlas(AtlasWrite::Rows { y0: *y0, rgba }) => {
                    Published::Retry(PendingTables::Append {
                        first_model,
                        words,
                        tints,
                        rows,
                    })
                }
                _ => Published::Done,
            }
        }
        PendingTables::Full(tables) => {
            if let Err(e) = write_models(ModelWrite { first: 0, words: &tables.0 }) {
                let lost = is_arena_lost(&e);
                on_error("write models", e);
                if lost {
                    return Published::ArenaLost(PendingTables::Full(tables));
                }
            }
            if let Err(e) = write_tints(&tables.1) {
                let lost = is_arena_lost(&e);
                on_error("write biome tints", e);
                if lost {
                    return Published::ArenaLost(PendingTables::Full(tables));
                }
            }
            if write_atlas(AtlasWrite::Full(&tables.2)) {
                Published::Done
            } else {
                Published::Retry(PendingTables::Full(tables))
            }
        }
        PendingTables::TintsOnly(tints) => {
            if let Err(e) = write_tints(&tints) {
                let lost = is_arena_lost(&e);
                on_error("write biome tints", e);
                if lost {
                    return Published::ArenaLost(PendingTables::TintsOnly(tints));
                }
            }
            Published::Done
        }
    }
}

/// Creates the baked face atlas on first use and updates it afterwards. A refused atlas leaves
/// every model on its flat colour: tile size stays in the table, so the caller keeps trying
/// rather than drawing from a missing texture.
fn write_atlas(host: &mut dyn mod_api::ClientHost, write: AtlasWrite<'_>) -> bool {
    let id = mod_api::Identifier::parse(ATLAS_TEXTURE).expect("static texture id");
    let side = crate::pipeline::ATLAS_SIDE as u32;
    let atlas = match write {
        AtlasWrite::Rows { y0, rgba } => {
            let rows = (rgba.len() / (side as usize * 4)) as u32;
            return host
                .update_dynamic_texture_region(&id, 0, [0, y0], [side, rows], rgba)
                .is_ok();
        }
        AtlasWrite::Full(atlas) => atlas,
    };
    let done = if ATLAS_CREATED.load(std::sync::atomic::Ordering::Relaxed) {
        host.update_dynamic_texture(&id, side, side, atlas)
    } else {
        host.create_dynamic_texture(&id, side, side, 1, atlas)
    };
    let wrote = done.is_ok();
    if wrote {
        ATLAS_CREATED.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    wrote
}

// Lock order: `ARENA` -> `PENDING_TABLES` -> `PENDING_SECTIONS` when nested.
/// Current GPU arena capacities, starting compact (~20.5 MiB) and doubling on demand when a world
/// exceeds the initial section, geometry, node, or model budget.
static ARENA_CONFIG: LazyLock<Mutex<ArenaConfig>> = LazyLock::new(Default::default);

/// The last tick's active dimension and y bounds, for uploads made from `prepare_draws`.
static FRAME_UPLOAD_CTX: Mutex<Option<(Option<String>, Option<(i32, i32)>)>> = Mutex::new(None);

/// Sections uploaded per frame from `prepare_draws`, and the time cap for them. Spreading the
/// 20 Hz batch across frames keeps each frame's queued writes small; the tick drains the rest
/// and does everything that needs a mutable host (creating and growing the arena, tables).
const FRAME_UPLOAD_SECTIONS: usize = 16;
const FRAME_UPLOAD_BUDGET: std::time::Duration = std::time::Duration::from_micros(1_000);

/// Upload cap multiplier for a backlog of `pending` built sections: 1x up to 64 waiting, growing
/// to 4x at 256, so a /tp burst drains in a few frames instead of trickling at the steady cap.
fn backlog_scale(pending: usize) -> u32 {
    (pending / 64).clamp(1, 4) as u32
}

/// Section-upload time the tick spent since the last frame slice (µs): the slice only gets what
/// is left of the frame's budget, so a tick frame never pays both caps.
static TICK_UPLOAD_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The frame slice's cap: its own `FRAME_UPLOAD_BUDGET x scale`, but never more than what the tick
/// left of the frame's shared budget (`tick_budget x scale`).
fn frame_slice_budget(
    scale: u32,
    tick_budget: std::time::Duration,
    tick_spent: std::time::Duration,
) -> std::time::Duration {
    (FRAME_UPLOAD_BUDGET * scale).min((tick_budget * scale).saturating_sub(tick_spent))
}

/// `DS_FRAME_UPLOADS=0` keeps every upload in the tick (A/B benches).
fn frame_uploads_on() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("DS_FRAME_UPLOADS").map_or(true, |v| v != "0"));
    *ON
}

/// Uploads up to [`FRAME_UPLOAD_SECTIONS`] pending sections and flushes, inside the frame.
/// Anything needing a bigger arena goes back to the front of the queue for the tick.
fn upload_frame_slice(host: &dyn mod_api::ClientHost, state: &mut ArenaState) {
    let Some((active_dim, y_bounds)) = FRAME_UPLOAD_CTX.lock().unwrap().clone() else {
        return;
    };
    let started = std::time::Instant::now();
    let tick_spent = std::time::Duration::from_micros(
        TICK_UPLOAD_US.swap(0, std::sync::atomic::Ordering::Relaxed),
    );
    let (batch, budget): (Vec<(SectionKey, BuiltSection)>, std::time::Duration) = {
        let mut queue = crate::frame_log::lock(&PENDING_SECTIONS);
        let scale = backlog_scale(queue.len());
        let budget = frame_slice_budget(
            scale,
            std::time::Duration::from_micros(
                UPLOAD_BUDGET_US.load(std::sync::atomic::Ordering::Relaxed),
            ),
            tick_spent,
        );
        if budget.is_zero() {
            return;
        }
        let n = queue.len().min(FRAME_UPLOAD_SECTIONS * scale as usize);
        (queue.drain(..n).collect(), budget)
    };
    if batch.is_empty() {
        return;
    }
    let mut batch = batch.into_iter();
    while let Some((key, section)) = batch.next() {
        if active_dim.as_deref() != Some(key.0.as_str()) {
            continue;
        }
        let old = state.ids.get(&key).copied();
        let [x, y, z] = section.pos;
        let pos = OctreeSectionPos::new(section.level, x, y, z);
        if section.is_empty() {
            crate::frame_log::count(
                if section.level == 0 {
                    crate::frame_log::Ctr::RetireD0
                } else {
                    crate::frame_log::Ctr::RetireCoarse
                },
                1,
            );
            if let Some(old) = old {
                if report_arena("remove section", state.arena.remove(old)).is_none() {
                    continue;
                }
                state.ids.remove(&key);
            }
            if section.complete {
                state.arena.mark_empty(key.0, pos);
            } else {
                state.arena.forget_empty(&key.0, pos);
            }
            continue;
        }
        let res = if state.arena.node_room_for_one() {
            state.arena.upload_replace(host, old, &section)
        } else {
            Err(ArenaError::NodesFull)
        };
        match res {
            Err(ArenaError::GeometryFull | ArenaError::SectionsFull | ArenaError::NodesFull) => {
                // The tick grows the arena: put this and the rest back in front, in order.
                let mut queue = crate::frame_log::lock(&PENDING_SECTIONS);
                let newer = std::mem::take(&mut *queue);
                queue.push((key, section));
                queue.extend(batch);
                queue.extend(newer);
                break;
            }
            res => {
                crate::frame_log::count(
                    if section.level == 0 {
                        crate::frame_log::Ctr::UpD0
                    } else {
                        crate::frame_log::Ctr::UpCoarse
                    },
                    1,
                );
                state.arena.forget_empty(&key.0, pos);
                if let Some(new) = report_arena("upload section", res) {
                    state.ids.insert(key, new);
                    if section.level == 0 {
                        crate::frame_log::shown_d0(x, z);
                    }
                }
            }
        }
        if started.elapsed() >= budget {
            let mut queue = crate::frame_log::lock(&PENDING_SECTIONS);
            let newer = std::mem::take(&mut *queue);
            queue.extend(batch);
            queue.extend(newer);
            break;
        }
    }
    let upload_time = started.elapsed();
    let flush_at = std::time::Instant::now();
    // `NodesFull` is left for the tick, which grows the node buffer and flushes again.
    let _ = state.arena.flush(host, active_dim.as_deref(), y_bounds);
    crate::frame_log::upload_timed(upload_time, flush_at.elapsed());
}

// `ARENA` is never held across a call into `crate::pipeline`.
fn try_upload_pending(
    host: &mut dyn mod_api::ClientHost,
    active_dim: Option<&str>,
    y_bounds: Option<(i32, i32)>,
) -> Result<(), crate::gpu_arena::ArenaError> {
    *FRAME_UPLOAD_CTX.lock().unwrap() = Some((active_dim.map(str::to_owned), y_bounds));
    let mut guard = crate::frame_log::lock(&ARENA);
    let created = guard.is_none();
    if created {
        let cfg = *ARENA_CONFIG.lock().unwrap();
        *guard = Some(create_state(host, cfg)?);
    }
    let tables = PENDING_TABLES.lock().unwrap().take();
    if let Some(queued) = tables {
        let state = guard.as_mut().unwrap();
        let needed_models = match &queued {
            PendingTables::Full((words, _, _)) => (words.len() as u64).div_ceil(MODEL_WORDS),
            PendingTables::Append {
                first_model, words, ..
            } => u64::from(*first_model) + (words.len() as u64).div_ceil(MODEL_WORDS),
            PendingTables::TintsOnly(_) => 0,
        };
        if needed_models > state.arena.max_models() {
            let mut next_cfg = state.arena.config();
            if next_cfg.grow_models_for(needed_models) {
                match state.arena.grow(host, next_cfg) {
                    Ok(()) => {
                        *ARENA_CONFIG.lock().unwrap() = state.arena.config();
                    }
                    Err(e) => {
                        report_arena::<()>("grow model buffer", Err(e));
                    }
                }
            }
        }
        // Each writer needs the host mutably, but only one runs at a time.
        let host_cell = std::cell::RefCell::new(&mut *host);
        let published = publish_tables_with(
            queued,
            |what, e| {
                report_arena::<()>(what, Err(e));
            },
            |m| {
                state
                    .arena
                    .write_models(&mut **host_cell.borrow_mut(), m.first, m.words)
            },
            |words| {
                state
                    .arena
                    .write_biome_tints(&mut **host_cell.borrow_mut(), 0, words)
            },
            |atlas| write_atlas(&mut **host_cell.borrow_mut(), atlas),
        );
        match published {
            Published::Done => {}
            Published::Retry(queued) => {
                restore_tables_if_empty(&mut PENDING_TABLES.lock().unwrap(), queued);
            }
            Published::ArenaLost(queued) => {
                apply_arena_loss(
                    &mut *guard,
                    &mut PENDING_TABLES.lock().unwrap(),
                    &mut PENDING_SECTIONS.lock().unwrap(),
                    queued,
                    |state| release_state(host, state),
                );
                drop(guard);
                crate::pipeline::reset_arena_state();
                return Ok(());
            }
        }
    }
    let state = guard.as_mut().unwrap();
    // One section failing (arena full, bad write) never drops the rest of the batch: each is
    // handled on its own, logged through `report`, and the metadata flush still runs.
    let upload_at = std::time::Instant::now();
    // Taken in its own statement: a guard in the `for` head would live until the loop ends and
    // block the ingest actor's `submit_built_section` for the whole upload batch.
    let pending = std::mem::take(&mut *crate::frame_log::lock(&PENDING_SECTIONS));
    let budget = std::time::Duration::from_micros(
        UPLOAD_BUDGET_US.load(std::sync::atomic::Ordering::Relaxed),
    ) * backlog_scale(pending.len());
    let mut pending = pending.into_iter();
    while let Some((key, section)) = pending.next() {
        if upload_at.elapsed() >= budget {
            // Out of budget: the rest goes back ahead of anything queued meanwhile, so a newer
            // build of the same section still lands after it.
            let mut queue = crate::frame_log::lock(&PENDING_SECTIONS);
            let newer = std::mem::take(&mut *queue);
            queue.push((key, section));
            queue.extend(pending);
            queue.extend(newer);
            crate::frame_log::count(crate::frame_log::Ctr::UploadDeferred, queue.len() as u64);
            break;
        }
        if active_dim != Some(key.0.as_str()) {
            continue;
        }
        let old = state.ids.get(&key).copied();
        crate::frame_log::count(
            match (section.is_empty(), section.level == 0) {
                (false, true) => crate::frame_log::Ctr::UpD0,
                (false, false) => crate::frame_log::Ctr::UpCoarse,
                (true, true) => crate::frame_log::Ctr::RetireD0,
                (true, false) => crate::frame_log::Ctr::RetireCoarse,
            },
            1,
        );
        let [x, y, z] = section.pos;
        let pos = OctreeSectionPos::new(section.level, x, y, z);
        if section.is_empty() {
            if let Some(old) = old {
                if report_arena("remove section", state.arena.remove(old)).is_none() {
                    continue;
                }
                state.ids.remove(&key);
            }
            if section.complete {
                state.arena.mark_empty(key.0, pos);
            } else {
                state.arena.forget_empty(&key.0, pos);
            }
            continue;
        }
        state.arena.forget_empty(&key.0, pos);
        // `upload_replace` keeps the old section live when the new one cannot be stored. On
        // `GeometryFull` or `SectionsFull`, grow the GPU arena in place via `copy_buffer_to_buffer`
        // (keeping every live section's id and quad offset) and retry in the same frame.
        let mut res = state.arena.upload_replace(&*host, old, &section);
        while let Err(err @ (ArenaError::GeometryFull | ArenaError::SectionsFull)) = &res {
            let mut next_cfg = state.arena.config();
            if !next_cfg.grow_for_error(err) {
                break;
            }
            match state.arena.grow(host, next_cfg) {
                Ok(()) => {
                    *ARENA_CONFIG.lock().unwrap() = state.arena.config();
                    res = state.arena.upload_replace(&*host, old, &section);
                }
                Err(grow_err) => {
                    report_arena::<()>("grow arena", Err(grow_err));
                    break;
                }
            }
        }
        if let Some(new) = report_arena("upload section", res) {
            state.ids.insert(key, new);
            if section.level == 0 {
                crate::frame_log::shown_d0(x, z);
            }
        }
    }
    let upload_time = upload_at.elapsed();
    TICK_UPLOAD_US.fetch_add(
        upload_time.as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    // Only the active dimension owns arena section slots. Grow on `NodesFull` in place and retry
    // in the same frame.
    crate::fill_trace::record_server_phase(11, upload_time);
    let flush_at = std::time::Instant::now();
    let mut flushed = state.arena.flush(&*host, active_dim, y_bounds);
    while let Err(err @ ArenaError::NodesFull) = &flushed {
        let mut next_cfg = state.arena.config();
        if !next_cfg.grow_for_error(err) {
            break;
        }
        match state.arena.grow(host, next_cfg) {
            Ok(()) => {
                *ARENA_CONFIG.lock().unwrap() = state.arena.config();
                flushed = state.arena.flush(&*host, active_dim, y_bounds);
            }
            Err(grow_err) => {
                report_arena::<()>("grow arena nodes", Err(grow_err));
                break;
            }
        }
    }
    crate::fill_trace::record_server_phase(12, flush_at.elapsed());
    crate::frame_log::upload_timed(upload_time, flush_at.elapsed());
    drop(guard);
    if created {
        crate::pipeline::mark_models_dirty();
    }
    flushed
}

/// Drops every section of `dimension` (world / dimension change); the buffers stay. Queued
/// meshes of the dimension are dropped even when no arena exists.
pub fn clear_dimension(dimension: &str) -> Result<(), crate::gpu_arena::ArenaError> {
    flush_report_summaries();
    let mut guard = ARENA.lock().unwrap();
    purge_pending_dimension(&mut PENDING_SECTIONS.lock().unwrap(), dimension);
    let Some(state) = guard.as_mut() else {
        drop(guard);
        clear_frame_stats();
        return Ok(());
    };
    state.arena.clear_dimension_coverage(Some(dimension));
    let doomed: Vec<_> = state
        .ids
        .keys()
        .filter(|k| k.0 == dimension)
        .cloned()
        .collect();
    let mut result = Ok(());
    for key in doomed {
        let id = state.ids.remove(&key).unwrap();
        if let Err(e) = state.arena.remove(id) {
            result = Err(e);
        }
    }
    drop(guard);
    clear_frame_stats();
    result
}

fn clear_all_pending_and_ids(
    pending: &mut Vec<(SectionKey, BuiltSection)>,
    ids: &mut HashMap<SectionKey, u32>,
    mut remove: impl FnMut(u32) -> Result<(), crate::gpu_arena::ArenaError>,
) -> Result<(), crate::gpu_arena::ArenaError> {
    pending.clear();
    let mut result = Ok(());
    for (_, id) in ids.drain() {
        if let Err(e) = remove(id) {
            result = Err(e);
        }
    }
    result
}

/// Drops every uploaded and pending section across all dimensions (session logout or remote
/// level unload); the reusable arena buffers and tables stay.
pub fn clear_all_sections() -> Result<(), crate::gpu_arena::ArenaError> {
    flush_report_summaries();
    let mut guard = ARENA.lock().unwrap();
    let mut pending = PENDING_SECTIONS.lock().unwrap();
    let result = match guard.as_mut() {
        Some(state) => {
            state.arena.clear_dimension_coverage(None);
            clear_all_pending_and_ids(&mut pending, &mut state.ids, |id| state.arena.remove(id))
        }
        None => {
            pending.clear();
            Ok(())
        }
    };
    drop(pending);
    drop(guard);
    clear_frame_stats();
    result
}

static FRAME_ID: AtomicU32 = AtomicU32::new(0);
/// Dispatches accepted by the frame graph during the latest compute setup.
static COMPUTE_DISPATCHES: AtomicU32 = AtomicU32::new(0);

/// The frame's parameters, set by [`begin_frame`] in `prepare_render_buffers`.
static FRAME: Mutex<Option<RenderFrameParams>> = Mutex::new(None);

/// Draws prepared in `prepare_render_buffers`, issued in their stage by [`draw_stage`].
static PREPARED: Mutex<Vec<(mod_api::RenderLevelStage, mod_api::PreparedWorldDraw)>> =
    Mutex::new(Vec::new());

/// Stage the plain opaque LOD draw runs in (before entities so mobs and block entities sort
/// against far terrain on both classic and OIT routes).
pub const OPAQUE_STAGE: mod_api::RenderLevelStage = mod_api::RenderLevelStage::AfterOpaqueBlocks;
/// Stage after which the Dev 2 classic SSAO compute pass runs: after opaque entities and before
/// classic translucent terrain, `PIPELINE_SSAO_APPLY`, and `PIPELINE_TRANSLUCENT`.
pub const SSAO_AFTER_STAGE: mod_api::RenderLevelStage =
    mod_api::RenderLevelStage::AfterTranslucentFeatures;
/// Stage of the classic or pack-bound translucent LOD draw.
pub const TRANSLUCENT_STAGE: mod_api::RenderLevelStage =
    mod_api::RenderLevelStage::AfterTranslucentBlocks;

/// Opaque LOD draw stage: `AfterOpaqueBlocks` without a shader pack (so entities sort in front),
/// or `AfterOpaqueFeatures` under a shader pack on Dev 2 so terrain-owning packs with
/// unblendable `colortex0` and no feature programs still reach the engine callback.
fn opaque_stage(shader_pack_active: bool) -> mod_api::RenderLevelStage {
    if shader_pack_active {
        mod_api::RenderLevelStage::AfterOpaqueFeatures
    } else {
        OPAQUE_STAGE
    }
}

/// Whether this adapter draws with GPU-written command counts (`multi_draw_indirect_count`):
/// `0` unknown, `1` no, `2` yes. Read once; the adapter doesn't change while the game runs, and
/// `render_capabilities` builds a `Vec` on every call.

static COUNT_DRAWS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether command generation compacts visible commands and the draws read their count from the
/// render queue, instead of walking every slot up to the
/// section ID high-water.
fn count_draws(host: &dyn mod_api::ClientHost) -> bool {
    match COUNT_DRAWS.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let yes = host.render_capabilities().multi_draw_indirect_count;
            COUNT_DRAWS.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
            yes
        }
    }
}

/// Plain OIT is order-independent and skips the back-to-front translucent radix sort;
/// classic and shader-pack translucent draws keep it.
fn sort_translucent_commands(improved_transparency: bool, shader_pack_active: bool) -> bool {
    !improved_transparency || shader_pack_active
}

fn translucent_stages(
    improved_transparency: bool,
    pack_water_bound: bool,
) -> &'static [mod_api::RenderLevelStage] {
    use mod_api::{OitStage, RenderLevelStage::OitTranslucent};
    if improved_transparency && !pack_water_bound {
        &[
            OitTranslucent(OitStage::DepthBounds),
            OitTranslucent(OitStage::Transmittance),
            OitTranslucent(OitStage::Accumulate),
        ]
    } else {
        &[TRANSLUCENT_STAGE]
    }
}

/// Starts the frame: drains workers, stores the frame parameters and drops last frame's prepared
/// draws. Called first from `Hooks::prepare_render_buffers`.
pub fn begin_frame(camera: [f64; 3]) {
    FRAME_ID.fetch_add(1, Ordering::Relaxed);
    let frame = begin_render_frame(camera);
    *FRAME.lock().unwrap() = Some(frame);
    PREPARED.lock().unwrap().clear();
}

/// Records traversal and command generation on both routes, and optional SSAO for plain classic
/// transparency. Called from `Hooks::frame_graph_setup`.
pub fn setup_compute(
    host: &dyn mod_api::ClientHost,
    camera: &CameraMatrices,
    improved_transparency: bool,
    graph: &mut dyn mod_api::FrameGraphContext,
) {
    use mod_api::{ComputePassDescriptor, DrawBindings, FrameTarget, TextureSource};
    // Early returns and routes without plain SSAO leave this frame unwritten.
    SSAO_WRITTEN.store(false, Ordering::Release);
    COMPUTE_DISPATCHES.store(0, Ordering::Relaxed);
    // Far-ring tile generation runs whatever the LOD arena is doing.
    let t0 = std::time::Instant::now();
    crate::far_gen_gpu::setup(host, graph, OPAQUE_STAGE);
    crate::frame_log::count_since(crate::frame_log::Ctr::HookFarGenUs, t0);
    let Some(frame) = FRAME.lock().unwrap().clone() else {
        return;
    };
    let guard = crate::frame_log::lock(&ARENA);
    let Some(state) = guard.as_ref() else { return };
    let arena = &state.arena;
    let sections = arena.section_high_water();
    if !frame.enabled || sections == 0 || !arena.is_published() {
        return;
    }
    let Some([w, h]) = host.window_size().filter(|&[w, h]| w != 0 && h != 0) else {
        return;
    };
    let assets = host.render_assets();
    let mut compute_dispatches = 0u32;
    // Selection and commands, then translucent ordering where the route blends in order.
    let pipes = [
        COMPUTE_RESET,
        COMPUTE_SELECT,
        COMPUTE_SCAN,
        COMPUTE_SCATTER,
        COMPUTE_PLACE,
    ]
    .map(|name| assets.compute_pipeline(&id(name)).ok());
    if let [Some(reset), Some(select), scan, scatter, place] = pipes {
        let sort = sort_translucent_commands(improved_transparency, host.shader_pack_active());
        let b = *arena.buffers();
        let capacity = arena.config().sections;
        let vanilla_rd = (frame.vanilla_far_blocks / 16.0).round().max(0.0) as u32;
        let split: [f32; 4] = std::array::from_fn(|i| {
            frame
                .config
                .detail_split_distance_blocks_with_vanilla(i as u8 + 1, vanilla_rd)
        });
        let params = select_params_bytes(
            &camera.view_projection(),
            camera.position,
            frame.config.render_distance_blocks(),
            split,
            sections,
            count_draws(host),
            sort,
            capacity * crate::gpu_arena::OPAQUE_COMMANDS as u32,
        );
        let whole = |buf: mod_api::StorageBufferRef, i: usize| buf.slice(0, b.sizes[i]);
        let common = |with_ctrl: bool| {
            let mut d = DrawBindings::new()
                .inline_uniform("SelectParams", &params)
                .storage_buffer("Sections", whole(b.sections, 2))
                .storage_buffer("Nodes", whole(b.nodes, 3))
                .storage_buffer("Cmds", whole(b.commands, 6));
            if with_ctrl {
                d = d.storage_buffer("Ctrl", whole(b.ctrl, 7));
            }
            d.storage_buffer("Hist", whole(b.hist, 8))
                .storage_buffer("Items", whole(b.items, 9))
        };
        let groups = |n: u32| n.div_ceil(COMPUTE_WORKGROUP);
        let added = graph.add_compute_pass(
            ComputePassDescriptor::new("distantsunrises:octree").before_stage(OPAQUE_STAGE),
            &mut |ctx| {
                let direct = common(true);
                let indirect = common(false);
                let reset_groups = groups((2 * sections).max(crate::gpu_arena::SORT_BUCKETS));
                let mut ok = report("lod_reset dispatch", ctx.dispatch(reset, &direct, [reset_groups, 1, 1])).is_some();
                ok = ok && report("lod_select dispatch", ctx.dispatch(select, &direct, [groups(sections), 1, 1])).is_some();
                compute_dispatches += u32::from(ok) * 2;
                if !(ok && sort) {
                    return;
                }
                let (Some(scan), Some(scatter), Some(place)) = (scan, scatter, place) else {
                    return;
                };
                let steps = [
                    report("lod_scan dispatch", ctx.dispatch(scan, &direct, [1, 1, 1])),
                    report("lod_scatter dispatch", ctx.dispatch_indirect(scatter, &indirect, b.ctrl, 12)),
                    report("lod_place dispatch", ctx.dispatch_indirect(place, &indirect, b.ctrl, 12)),
                ];
                compute_dispatches += steps.iter().filter(|s| s.is_some()).count() as u32;
            },
        );
        report("add octree compute pass", added);
    }

    // OIT collapses the two ordering anchors into one. A pack can reorder them or export
    // WorldDepth before opaque LODs, even if it doesn't bind the LOD terrain pipeline.
    // Compute setup owns allocation; the later composite only uses this frame's matching target.
    let [sw, sh] = ssao_size([w, h]);
    if plain_ssao_enabled(
        frame.config.ssao_enabled,
        improved_transparency,
        host.shader_pack_active(),
    ) && let (Ok(ssao_pipe), Some(ssao_target)) = (
        assets.compute_pipeline(&id("distantsunrises:lod_ssao")),
        ensure_ssao(host, [sw, sh], &SSAO, &SSAO_WRITTEN),
    ) {
        let aspect = (camera.projection[5] / camera.projection[0].abs().max(1e-4)).abs();
        let clip_dist = vanilla_clip_dist(&frame, aspect);
        let ssao_params = Std140(Vec::with_capacity(32))
            .f32s(&[
                camera.projection[0].abs().max(1e-4),
                camera.projection[5].abs().max(1e-4),
                camera.near,
                clip_dist,
            ])
            .i32s(&[sw as i32, sh as i32, w as i32, h as i32])
            .0;
        let ssao_desc = ComputePassDescriptor::new("distantsunrises:ssao")
            .reads(FrameTarget::MainDepth)
            .writes(FrameTarget::Mod(ssao_target.target))
            .after_stage(SSAO_AFTER_STAGE)
            .before_stage(TRANSLUCENT_STAGE);
        let mut ssao_dispatched = false;
        let added_ssao = graph.add_compute_pass(ssao_desc, &mut |ctx| {
            let bindings = DrawBindings::new()
                .inline_uniform("SsaoParams", &ssao_params)
                .texture("WorldDepthTex", TextureSource::WorldDepth)
                .storage_image("SsaoOut", ssao_target.dest());
            ssao_dispatched = report(
                "ssao dispatch",
                ctx.dispatch(
                    ssao_pipe,
                    &bindings,
                    [sw.div_ceil(SSAO_WORKGROUP), sh.div_ceil(SSAO_WORKGROUP), 1],
                ),
            )
            .is_some();
        });
        compute_dispatches += u32::from(ssao_dispatched);
        if let Err(e) = &added_ssao
            && is_ssao_target_stale(e)
        {
            drop_ssao(host);
        }
        if report("add_ssao_compute_pass", added_ssao).is_some() && ssao_dispatched {
            SSAO_WRITTEN.store(true, Ordering::Release);
        }
    }
    COMPUTE_DISPATCHES.store(compute_dispatches, Ordering::Relaxed);
}

/// Prepares opaque and translucent indirect draws, using pack-linked pipelines where bound.
/// On the plain classic route, the optional SSAO composite goes before the translucent LOD draw
/// in [`TRANSLUCENT_STAGE`]. Called from `Hooks::prepare_render_buffers`.
pub fn prepare_draws(
    host: &dyn mod_api::ClientHost,
    camera: &CameraMatrices,
    improved_transparency: bool,
    context: &mut dyn mod_api::PrepareRenderBuffersContext,
) {
    use mod_api::{DrawBindings, IndirectDraw, TextureSource};
    let Some(frame) = FRAME.lock().unwrap().clone() else {
        clear_frame_stats();
        return;
    };
    {
        let now = std::time::Instant::now();
        if let Some(prev) = LAST_FRAME.lock().unwrap().replace(now) {
            crate::gen_worker::record_frame(now - prev);
        }
    }
    let far_ring_on = far_ring_drawn(&frame, host.shader_pack_active());
    if far_ring_on {
        let mut prepared = Vec::new();
        crate::far_ring_gpu::prepare(
            host,
            camera,
            &crate::far_ring_gpu::FrameInputs {
                fog_color: frame.fog_color,
                fog_enabled: frame.config.fog_enabled,
                shading: frame.config.shading_enabled,
                lod_reach: frame.config.render_distance_blocks(),
                vanilla_reach: frame.vanilla_far_blocks,
                vanilla_full: frame.vanilla_loaded_radius_chunks >= (frame.vanilla_far_blocks / 16.0).round(),
                curvature: frame.config.far_terrain_curvature,
                max_distance: if host.shader_pack_active() {
                    pack_far_plane(&frame.config)
                } else {
                    0.0
                },
                water_stage: Some(TRANSLUCENT_STAGE),
            },
            // Under a shader pack the opaque world draws at a different stage (as the LOD's).
            opaque_stage(host.shader_pack_active()),
            context,
            &mut prepared,
        );
        PREPARED.lock().unwrap().extend(prepared);
    }
    let mut guard = crate::frame_log::lock(&ARENA);
    let Some(state) = guard.as_mut() else {
        drop(guard);
        clear_frame_stats();
        return;
    };
    if frame_uploads_on() {
        upload_frame_slice(host, state);
    }
    let arena = &state.arena;
    if crate::frame_log::coverage_due() {
        crate::frame_log::coverage(arena.resident_columns(), camera.position);
    }
    let sections = arena.section_high_water();
    if !frame.enabled || sections == 0 || !arena.is_published() {
        drop(guard);
        clear_frame_stats();
        return;
    }
    let Some(quad_mesh) = report_arena(
        "quad mesh recreate",
        ensure_quad_mesh(host, &mut state.quad_mesh),
    ) else {
        drop(guard);
        clear_frame_stats();
        return;
    };
    let mut prepared_terrain_draws = 0u32;
    let assets = host.render_assets();
    let view_proj = camera.view_projection();
    let rd_blocks = frame.config.render_distance_blocks().max(256.0);
    let far_dh = (rd_blocks * 1.4).max(1024.0);
    let atlas_id = id(ATLAS_TEXTURE);
    let aspect = (camera.projection[5] / camera.projection[0].abs().max(1e-4)).abs();
    let clip_dist = vanilla_clip_dist(&frame, aspect);
    // Keep mid-ground hills crisp, respecting
    // `fog_enabled` and `fog_spherical`.
    let (fog_start, fog_end) = if frame.config.fog_enabled {
        let start = (rd_blocks * 0.55).max(frame.vanilla_far_blocks + 64.0);
        (start, rd_blocks.max(start + 64.0))
    } else {
        (far_dh * 4.0, far_dh * 8.0)
    };
    // With the far ring, the LOD takes its height fog and draws to its own edge
    // (`fog_and_clip.w < 0` carries the LOD's reach).
    let fog_and_clip = if far_ring_on {
        let (density, falloff) = crate::far_ring_gpu::fog_params(frame.config.fog_enabled);
        [
            density,
            falloff,
            clip_dist,
            -frame.config.render_distance_blocks(),
        ]
    } else {
        [
            fog_start,
            fog_end,
            clip_dist,
            f32::from(frame.config.fog_spherical),
        ]
    };
    let shader_pack_active = host.shader_pack_active();
    // Apply compute SSAO multiplicatively onto opaque LODs before sorted translucent water draws.
    if plain_ssao_enabled(
        frame.config.ssao_enabled,
        improved_transparency,
        shader_pack_active,
    ) && SSAO_WRITTEN.load(Ordering::Acquire)
        && let (Some(win_size), Ok(ssao_apply)) = (
            host.window_size(),
            assets.render_pipeline(&id(PIPELINE_SSAO_APPLY)),
        )
        && let Some(ssao_target) =
            { *SSAO.lock().unwrap() }.filter(|s| s.size == ssao_size(win_size))
    {
        let bindings = DrawBindings::new().texture("SsaoTex", ssao_target.source());
        let drawn = context.draw_mesh(
            TRANSLUCENT_STAGE,
            ssao_apply,
            quad_mesh,
            mod_api::MeshDraw::indexed(0..3, 0),
            &bindings,
        );
        // Proxy reconfiguration retires every mod mesh without `client_player_logging_out` or
        // `client_resources_reloaded` (`raw_ingress.rs:518`, `Event::Reconfiguring` ->
        // `native_lifecycle_world_closed()` -> `clear_mod_meshes()`, sunrise-org/sunrise#6622).
        if let Err(e) = &drawn
            && is_mesh_stale(e)
        {
            state.quad_mesh = None;
        }
        if let Some(batch) = report("ssao_apply draw", drawn) {
            PREPARED.lock().unwrap().push((TRANSLUCENT_STAGE, batch));
        }
    }
    // Opaque commands from 0 (count at ctrl 0), translucent after the opaque region (count at
    // ctrl 4); both written by this frame's `distantsunrises:octree` compute pass.
    let b = *arena.buffers();
    let params = quad_params_bytes(
        &view_proj,
        camera.position,
        camera.near,
        fog_and_clip,
        frame.fog_color,
        frame.config.shading_enabled,
        vanilla_mask_chunks(&frame, clip_dist),
        // Where the GPU far ring's water takes over (its `FAR_BLEND.z`); 0: no ring water.
        if far_ring_drawn(&frame, host.shader_pack_active()) && crate::far_ring::gpu_resident() {
            frame.vanilla_far_blocks
        } else {
            0.0
        },
        crate::far_ring_gpu::fog_near(),
        &vanilla_drawn_bits(
            host,
            [
                (camera.position[0].floor() as i64 >> 4) as i32,
                (camera.position[2].floor() as i64 >> 4) as i32,
            ],
            (frame.vanilla_far_blocks / 16.0).round() as i32,
        ),
    );
    let whole = |buf: mod_api::StorageBufferRef, i: usize| buf.slice(0, b.sizes[i]);
    let bindings = DrawBindings::new()
        .inline_uniform("QuadParams", &params)
        .storage_buffer("Quads", whole(b.quads, 0))
        .storage_buffer("Owners", whole(b.owners, 1))
        .storage_buffer("Sections", whole(b.sections, 2))
        .storage_buffer("Models", whole(b.models, 4))
        .storage_buffer("Tints", whole(b.tints, 5))
        .texture("Lightmap", TextureSource::Lightmap)
        .texture("BlockAtlas", TextureSource::DynamicTexture(&atlas_id));
    let compact = count_draws(host);
    let translucent_offset = u64::from(arena.config().sections)
        * crate::gpu_arena::OPAQUE_COMMANDS
        * crate::gpu_arena::COMMAND_BYTES;
    let commands = |pipeline, translucent: bool| {
        let (offset, max, count_at) = if translucent {
            (translucent_offset, sections * 2, 4)
        } else {
            (0, sections * 6, 0)
        };
        let draw = IndirectDraw::new(pipeline, b.commands, max, &bindings)
            .with_mesh(quad_mesh)
            .with_offset(offset);
        if compact {
            draw.with_count_buffer(b.ctrl, count_at)
        } else {
            draw
        }
    };
    let mut batches = Vec::new();
    let opaque = assets.render_pipeline(&id(PIPELINE_OPAQUE)).ok();
    if let Some(p) = opaque {
        batches.push((opaque_stage(shader_pack_active), commands(p, false)));
    }
    if let Ok(p) = assets.render_pipeline(&id(PIPELINE_TRANSLUCENT)) {
        let water_bound = shader_pack_active && assets.pipeline_pack_bound(p);
        for &stage in translucent_stages(improved_transparency, water_bound) {
            batches.push((stage, commands(p, true)));
        }
    }
    if shader_pack_active
        && let Ok(p) = assets.render_pipeline(&id(PIPELINE_PACK_SHADOW))
        && assets.pipeline_pack_bound(p)
    {
        batches.push((opaque_stage(shader_pack_active), commands(p, false)));
    }
    for (stage, draw) in batches {
        let drawn = context.draw_indirect(stage, &draw);
        if let Err(e) = &drawn
            && is_mesh_stale(e)
        {
            state.quad_mesh = None;
        }
        if let Some(batch) = report("lod quad draw", drawn) {
            PREPARED.lock().unwrap().push((stage, batch));
            prepared_terrain_draws += 1;
        }
    }
    let counts = prepared_frame_counts(prepared_terrain_draws, sections, arena.live_sections());
    drop(guard);
    match counts {
        Some((drawn_sections, drawn_quads)) => record_frame_stats(drawn_sections, drawn_quads),
        None => clear_frame_stats(),
    }
}

/// Whether this frame draws the far ring: on in the settings, no shader pack (whose programs
/// it does not feed yet) and DS enabled.
fn far_ring_drawn(frame: &RenderFrameParams, shader_pack_active: bool) -> bool {
    // On under shader packs too (the walls-only-for-cliffs fix cured the smearing);
    // `DS_FAR_RING_PACK=0` turns it off there.
    static PACK_OK: LazyLock<bool> = LazyLock::new(|| {
        std::env::var("DS_FAR_RING_PACK").is_ok_and(|v| v != "0")
            || std::env::var("DS_FAR_RING_PACK").is_err()
    });
    frame.enabled && (!shader_pack_active || *PACK_OK) && frame.config.far_terrain_blocks > 0
}

/// The pack's `dhFarPlane`, adapted from Iris (LGPL-3.0; see `THIRD_PARTY_NOTICES.md`):
/// `(lodBlockDist + 512) * sqrt(2)` so far-corner LODs are never
/// clipped; with the far ring on, out to the ring (at most 65,536 blocks, a 4,096-chunk DH).
fn pack_far_plane(cfg: &crate::config::DhConfig) -> f32 {
    let lod = (cfg.render_distance_blocks().max(256.0) + 512.0) * std::f32::consts::SQRT_2;
    let ring = if cfg.far_terrain_blocks > 0 {
        (cfg.far_terrain_blocks as f32).min(65_536.0)
    } else {
        0.0
    };
    lod.max(ring).max(1024.0)
}

/// Submits per-frame DH shader-pack uniforms (`dhProjection`, `dhProjectionInverse`,
/// `dhNearPlane`, `dhFarPlane`, `dhRenderDistance`) during `Hooks::submit_custom_geometry`,
/// before `WorldPrimitives::prepare` snapshots pack uniforms for `PackPost`.
pub fn submit_pack_uniforms(
    host: &dyn mod_api::ClientHost,
    camera: &CameraMatrices,
    draw: &mut dyn mod_api::WorldDrawContext,
) {
    if !host.shader_pack_active() {
        return;
    }
    let (cfg, vanilla_far_blocks) = match runtime().inner.try_lock() {
        Some(st) => (st.config, st.vanilla_far_blocks),
        None => match last_render_params() {
            Some(last) => last,
            None => return,
        },
    };
    if !cfg.enabled {
        return;
    }
    let rd_blocks = cfg.render_distance_blocks().max(256.0);
    let far_dh = pack_far_plane(&cfg);
    let aspect = host
        .window_size()
        .filter(|&[w, h]| w > 0 && h > 0)
        .map_or_else(
            || (camera.projection[5] / camera.projection[0].abs().max(1e-4)).abs(),
            |[w, h]| w as f32 / h as f32,
        );
    let near_dh = dh_near_clip_plane(vanilla_far_blocks, cfg.overdraw_prevention, aspect, true);
    crate::shader_pack::PackFrameUniforms::from_camera(
        camera.fov_degrees.to_radians(),
        aspect,
        near_dh,
        far_dh,
        rd_blocks,
    )
    .submit(draw);
}

/// Issues the draws prepared for `stage`. Called from `Hooks::render_level_stage`.
pub fn draw_stage(
    stage: mod_api::RenderLevelStage,
    context: &mut dyn mod_api::RenderLevelStageContext,
) {
    use mod_api::StagePass;
    let mut pass = context.pass();
    for &(s, batch) in PREPARED.lock().unwrap().iter() {
        if s == stage {
            let drawn = match &mut pass {
                StagePass::World(pass) => pass.draw(batch),
                StagePass::Oit(_, pass) => pass.draw(batch),
                StagePass::None => return,
            };
            report("pass.draw", drawn);
        }
    }
}

/// Snapshot of client frame parameters passed from the mod crate to the stage renderer.
#[derive(Clone, Debug)]
pub struct RenderFrameParams {
    pub enabled: bool,
    pub active_dimension: String,
    pub config: DhConfig,
    pub fog_color: [f32; 4],
    pub vanilla_far_blocks: f32,
    /// Radius (chunks) of the largest disc around the camera's chunk that vanilla has fully
    /// loaded; caps the LOD mask so LOD is never hidden where vanilla has no chunk.
    pub vanilla_loaded_radius_chunks: f32,
}

/// Telemetry counters surfaced on the F3 debug screen (`RegisterDebugEntriesEvent`).
#[derive(Clone, Copy, Debug, Default)]
pub struct DhStats {
    pub active_sections: usize,
    pub rendered_sections: u64,
    pub rendered_quads: u64,
    pub generated_columns: u64,
    pub saved_sections: u64,
    pub frames_drawn: u64,
    pub compute_dispatches: u32,
}

/// Shared runtime state accessible from `Hooks` and the stage renderer.
pub struct DhRuntime {
    pub enabled_flag: AtomicBool,
    pub rendered_sections: AtomicU64,
    pub rendered_quads: AtomicU64,
    pub saved_sections: AtomicU64,
    pub frames_drawn: AtomicU64,
    pub io: LodIoWorker,
    pub gen_pool: GenWorkerPool,
    pub inner: crate::frame_log::TimedMutex<DhState>,
}

pub struct DhState {
    pub config: DhConfig,
    pub world_dir: Option<PathBuf>,
    pub active_dimension: String,
    pub camera: Option<CameraMatrices>,
    pub camera_pos: [f64; 3],
    pub has_camera: bool,
    pub fog_color: [f32; 4],
    pub vanilla_far_blocks: f32,
    pub rain_level: f32,
    pub thunder_level: f32,
    /// Client's current vanilla render distance in chunks (from `ClientHost::graphics_options`).
    pub vanilla_render_distance_chunks: i32,
    /// Loaded vanilla client chunk coordinates for accurate seam handling.
    pub client_loaded_chunks: HashSet<[i32; 2]>,
    /// Bumped on every change to `client_loaded_chunks`; keys `loaded_disc_cache`.
    pub client_loaded_gen: u64,
    /// `(camera chunk, render distance, client_loaded_gen, radius)` of the last
    /// [`loaded_disc_radius_chunks`] result.
    pub loaded_disc_cache: Option<([i32; 2], i32, u64, f32)>,
    pub dimensions: HashMap<String, DimensionLodStore>,
    pub pending_chunks: HashMap<String, VecDeque<[i32; 2]>>,
    pub pending_chunk_set: HashMap<String, HashSet<[i32; 2]>>,
    /// Public API: per-dimension custom world generators overriding built-in distant sampling.
    pub world_generators: HashMap<String, Arc<dyn LodWorldGenerator>>,
    /// Changes on every successful registration or removal, including same-Arc replacement.
    pub world_generator_epoch: u64,
    /// Public API: per-dimension client-side remote LOD providers.
    pub remote_providers: HashMap<String, Arc<dyn RemoteLodProvider>>,
    /// Public API: dimensions where built-in distant generation is explicitly disabled.
    pub disabled_builtin_gen: HashSet<String>,
    /// Public API: dimensions where built-in multiplayer LOD networking is explicitly disabled.
    pub disabled_builtin_net: HashSet<String>,
    /// Public API: section positions already requested from a registered `RemoteLodProvider`.
    pub remote_requested: HashMap<String, HashSet<SectionPos>>,
    /// Per-dimension round-robin cursor across connected players for dedicated/LAN server distant
    /// generation (per dimension so two dimensions with equal player counts do not alias).
    pub server_player_round_robin: HashMap<String, usize>,
    /// Cached desired-section order keyed by `(dimension, player_uuid)` (`0` for local camera),
    /// rebuilt when config, vanilla render distance, zoom cone, or camera chunk changes.
    pub desired_cache: HashMap<(String, u128), DesiredCache>,
    /// Rotating index over sorted active `(dimension, player)` targets for full-RD `.dhoct` reload.
    pub disk_reload_cursor: usize,
    /// Earliest instant the next synchronous distant-sampling batch may run for each dimension.
    pub next_distant_sample: HashMap<String, Instant>,
    /// Last time a near vanilla chunk loaded into `pending_chunks` for each dimension (used to
    /// back off far generation while near terrain is actively streaming).
    pub near_chunk_activity_at: HashMap<String, Instant>,
    /// Last time a paced distant generation batch ran while near terrain was loading.
    pub last_held_sample_at: HashMap<String, Instant>,
}

/// Cached result of `DimensionLodStore::plan_desired_sections`.
pub struct DesiredCache {
    pub center: [i32; 2],
    pub config: DhConfig,
    pub vanilla_rd_chunks: u32,
    pub zoom: Option<crate::lod::ZoomCone>,
    pub split: HashSet<SectionPos>,
    pub list: Arc<[SectionPos]>,
    pub disk_cursor: usize,
    pub octree_disk_cursor: usize,
    pub sample_cursor: usize,
    /// Coarse-only (detail >= 1) view of `list` for picking while detail-0 generation is paused.
    pub coarse: CoarseCursor,
}

/// Indices of `list`'s coarse leaves (detail >= 1) in list order, with their own sample cursor,
/// so a paused detail-0 class doesn't end the tick's dispatch (docs/ds-fill-recon.md, fix 4).
/// Built lazily, O(L), once per list (checked by pointer, O(1)).
#[derive(Clone, Default, Debug)]
pub struct CoarseCursor {
    built_for: usize,
    index: Option<Arc<[u32]>>,
    pub cursor: usize,
    /// Set by the dispatch loop for the rest of a tick once the pool refuses detail-0 work: the
    /// picker then scans only the coarse index.
    pub skip_detail0: bool,
}

impl CoarseCursor {
    pub fn index(&mut self, list: &Arc<[SectionPos]>) -> Arc<[u32]> {
        let ptr = Arc::as_ptr(list) as *const SectionPos as usize;
        if self.built_for != ptr || self.index.is_none() {
            self.index = Some(
                list.iter()
                    .enumerate()
                    .filter(|(_, p)| p.detail >= 1)
                    .map(|(i, _)| i as u32)
                    .collect(),
            );
            self.built_for = ptr;
            self.cursor = 0;
        }
        Arc::clone(self.index.as_ref().unwrap())
    }
}

impl Default for DhState {
    fn default() -> Self {
        Self {
            config: DhConfig::default(),
            world_dir: None,
            active_dimension: "minecraft:overworld".to_owned(),
            camera: None,
            camera_pos: [0.0, 64.0, 0.0],
            has_camera: false,
            fog_color: [0.75, 0.85, 1.0, 1.0],
            vanilla_far_blocks: 80.0,
            rain_level: 0.0,
            thunder_level: 0.0,
            vanilla_render_distance_chunks: 12,
            client_loaded_chunks: HashSet::new(),
            client_loaded_gen: 0,
            loaded_disc_cache: None,
            dimensions: HashMap::new(),
            pending_chunks: HashMap::new(),
            pending_chunk_set: HashMap::new(),
            world_generators: HashMap::new(),
            world_generator_epoch: 0,
            remote_providers: HashMap::new(),
            disabled_builtin_gen: HashSet::new(),
            disabled_builtin_net: HashSet::new(),
            remote_requested: HashMap::new(),
            server_player_round_robin: HashMap::new(),
            desired_cache: HashMap::new(),
            disk_reload_cursor: 0,
            next_distant_sample: HashMap::new(),
            near_chunk_activity_at: HashMap::new(),
            last_held_sample_at: HashMap::new(),
        }
    }
}

impl DhState {
    pub fn clear_dimension_server_state(&mut self, dimension: &str) {
        self.dimensions.remove(dimension);
        self.pending_chunks.remove(dimension);
        self.pending_chunk_set.remove(dimension);
        self.server_player_round_robin.remove(dimension);
        self.next_distant_sample.remove(dimension);
        self.near_chunk_activity_at.remove(dimension);
        self.last_held_sample_at.remove(dimension);
        self.desired_cache.retain(|(dim, _), _| dim != dimension);
    }

    pub fn clear_server_world_state(&mut self) {
        self.world_dir = None;
        self.dimensions.clear();
        self.desired_cache.clear();
        self.disk_reload_cursor = 0;
        self.pending_chunks.clear();
        self.pending_chunk_set.clear();
        self.server_player_round_robin.clear();
        self.next_distant_sample.clear();
        self.near_chunk_activity_at.clear();
        self.last_held_sample_at.clear();
    }

    pub fn clear_client_session_state(&mut self) {
        self.camera = None;
        self.has_camera = false;
        self.client_loaded_chunks.clear();
        self.client_loaded_gen = self.client_loaded_gen.wrapping_add(1);
        self.remote_requested.clear();
    }

    fn adopt_io_responses(&mut self, responses: Vec<IoResponse>) -> u64 {
        let mut saved = 0;
        for res in responses {
            match res {
                IoResponse::Saved => saved += 1,
                IoResponse::Loaded { dimension, section } => {
                    let Some(dim) = self.dimensions.get_mut(&dimension) else {
                        continue;
                    };
                    let newer = dim
                        .sections
                        .get(&section.pos)
                        .is_none_or(|existing| existing.populated < section.populated);
                    if newer {
                        dim.sections.insert(section.pos, section);
                    }
                }
            }
        }
        saved
    }
}

static RUNTIME: OnceLock<Arc<DhRuntime>> = OnceLock::new();

pub fn runtime() -> &'static Arc<DhRuntime> {
    RUNTIME.get_or_init(|| {
        Arc::new(DhRuntime {
            enabled_flag: AtomicBool::new(true),
            rendered_sections: AtomicU64::new(0),
            rendered_quads: AtomicU64::new(0),
            saved_sections: AtomicU64::new(0),
            frames_drawn: AtomicU64::new(0),
            io: LodIoWorker::spawn(),
            gen_pool: GenWorkerPool::new(),
            inner: crate::frame_log::TimedMutex::new(DhState::default()),
        })
    })
}

/// Drains background IO results into the section store and returns this frame's parameters.
pub fn begin_render_frame(camera: [f64; 3]) -> RenderFrameParams {
    let rt = runtime();
    // The render thread never waits on the server's lock: when it is held, this frame reuses the
    // last frame's parameters and the IO drain waits for the next frame.
    let Some(mut st) = rt.inner.try_lock() else {
        RENDER_LOCK_SKIPS.fetch_add(1, Ordering::Relaxed);
        if let Some(last) = LAST_PARAMS.lock().unwrap().clone() {
            return last;
        }
        let mut st = rt.inner.lock().unwrap();
        return begin_render_frame_locked(rt, &mut st, camera);
    };
    begin_render_frame_locked(rt, &mut st, camera)
}

/// Frames that reused the previous frame's parameters because the server held `rt.inner`.
pub static RENDER_LOCK_SKIPS: AtomicU64 = AtomicU64::new(0);
/// The last parameters [`begin_render_frame`] built, for frames that skip the lock.
static LAST_PARAMS: Mutex<Option<RenderFrameParams>> = Mutex::new(None);

/// The render thread's last-known `(config, vanilla_far_blocks)`, for hooks that skip the lock.
pub fn last_render_params() -> Option<(DhConfig, f32)> {
    LAST_PARAMS
        .lock()
        .unwrap()
        .as_ref()
        .map(|p| (p.config, p.vanilla_far_blocks))
}

fn begin_render_frame_locked(
    rt: &DhRuntime,
    st: &mut DhState,
    camera: [f64; 3],
) -> RenderFrameParams {
    st.camera_pos = camera;
    st.has_camera = true;

    // Drain under rt.inner, matching close's lock order, so a pre-bump reply cannot
    // repopulate retired state. Adoption drops replies for unloaded dimensions.
    let saved = st.adopt_io_responses(rt.io.drain_responses());
    if saved > 0 {
        rt.saved_sections.fetch_add(saved, Ordering::Relaxed);
    }

    let rd = (st.vanilla_far_blocks / 16.0).round() as i32;
    let cam_chunk = [
        (camera[0].floor() as i64 >> 4) as i32,
        (camera[2].floor() as i64 >> 4) as i32,
    ];
    let key = (cam_chunk, rd, st.client_loaded_gen);
    let vanilla_loaded_radius_chunks = match st.loaded_disc_cache {
        Some((c, r, g, radius)) if (c, r, g) == key => radius,
        _ => {
            let radius = loaded_disc_radius_chunks(&st.client_loaded_chunks, cam_chunk, rd);
            st.loaded_disc_cache = Some((key.0, key.1, key.2, radius));
            radius
        }
    };

    let params = RenderFrameParams {
        enabled: st.config.enabled,
        active_dimension: st.active_dimension.clone(),
        config: st.config,
        fog_color: st.fog_color,
        vanilla_far_blocks: st.vanilla_far_blocks,
        vanilla_loaded_radius_chunks,
    };
    *LAST_PARAMS.lock().unwrap() = Some(params.clone());
    params
}

/// Called by `record_stage` at the end of a frame.
pub fn record_frame_stats(rendered_sections: u64, rendered_quads: u64) {
    let rt = runtime();
    rt.rendered_sections
        .store(rendered_sections, Ordering::Relaxed);
    rt.rendered_quads.store(rendered_quads, Ordering::Relaxed);
    rt.frames_drawn.fetch_add(1, Ordering::Relaxed);
}

/// Clears the status line's drawn counts without counting a drawn frame (unload or no-draw).
pub fn clear_frame_stats() {
    let rt = runtime();
    rt.rendered_sections.store(0, Ordering::Relaxed);
    rt.rendered_quads.store(0, Ordering::Relaxed);
}

/// Current arena occupancy, independent of whether the last frame prepared a draw.
pub(crate) fn arena_usage() -> (usize, u64) {
    ARENA.lock().unwrap().as_ref().map_or((0, 0), |state| {
        (
            state.arena.live_sections(),
            state.arena.used_geometry_bytes(),
        )
    })
}

/// Snapshot stats for the F3 debug screen.
pub fn stats() -> DhStats {
    /// The last `(active sections, generated columns)` read, for F3 frames that find the
    /// server holding `rt.inner` (the render thread never waits on it).
    static LAST: Mutex<(usize, u64)> = Mutex::new((0, 0));
    let rt = runtime();
    let (active_sections, generated_columns) = match rt.inner.try_lock() {
        Some(st) => {
            let dim = st.dimensions.get(&st.active_dimension);
            let counts = (
                dim.map_or(0, |d| d.sections.len()),
                dim.map_or(0, |d| d.generated_columns),
            );
            drop(st);
            *LAST.lock().unwrap() = counts;
            counts
        }
        None => *LAST.lock().unwrap(),
    };
    DhStats {
        active_sections,
        rendered_sections: rt.rendered_sections.load(Ordering::Relaxed),
        rendered_quads: rt.rendered_quads.load(Ordering::Relaxed),
        generated_columns,
        saved_sections: rt.saved_sections.load(Ordering::Relaxed),
        frames_drawn: rt.frames_drawn.load(Ordering::Relaxed),
        compute_dispatches: COMPUTE_DISPATCHES.load(Ordering::Relaxed),
    }
}

const REPORT_INITIAL_BURST: u64 = 5;
type ReportCause = (&'static str, &'static str);

#[derive(Default)]
struct ReportCount {
    total: u64,
    reported: u64,
}

#[derive(Default)]
struct Reports(HashMap<ReportCause, ReportCount>);

impl Reports {
    fn record(&mut self, cause: ReportCause) -> Option<(u64, u64)> {
        let count = self.0.entry(cause).or_default();
        count.total += 1;
        let total = count.total;
        if total <= REPORT_INITIAL_BURST || is_summary_milestone(total) {
            let suppressed = total - count.reported - 1;
            count.reported = total;
            Some((total, suppressed))
        } else {
            None
        }
    }

    fn flush(&mut self, mut emit: impl FnMut(ReportCause, u64, u64)) {
        for (&cause, count) in &mut self.0 {
            if count.total > count.reported {
                emit(cause, count.total, count.total - count.reported);
                count.reported = count.total;
            }
        }
    }
}

fn is_summary_milestone(mut total: u64) -> bool {
    if total < 10 {
        return false;
    }
    while total.is_multiple_of(10) {
        total /= 10;
    }
    matches!(total, 1 | 2 | 5)
}

static REPORTS: LazyLock<Mutex<Reports>> = LazyLock::new(|| Mutex::new(Reports::default()));

pub(crate) fn report_warning(
    what: &'static str,
    cause: &'static str,
    detail: std::fmt::Arguments<'_>,
) {
    if let Some((total, suppressed)) = REPORTS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .record((what, cause))
    {
        log::warn!(
            "distantsunrises: {what} ({cause}): {detail}; total={total}, suppressed={suppressed}"
        );
    }
}

/// Reports errors suppressed since the last warning, retaining cumulative totals.
pub fn flush_report_summaries() {
    REPORTS.lock().unwrap_or_else(|p| p.into_inner()).flush(|(what, cause), total, suppressed| {
        log::warn!("distantsunrises: {what} ({cause}): final summary; total={total}, suppressed={suppressed}");
    });
}

fn report<T, E: std::fmt::Debug>(what: &'static str, result: Result<T, E>) -> Option<T> {
    result
        .inspect_err(|e| report_warning(what, what, format_args!("{e:?}")))
        .ok()
}

fn report_arena<T>(what: &'static str, result: Result<T, ArenaError>) -> Option<T> {
    result
        .inspect_err(|e| {
            let cause = match e {
                ArenaError::GeometryFull => "GeometryFull",
                ArenaError::SectionsFull => "SectionsFull",
                ArenaError::NodesFull => "NodesFull",
                ArenaError::EmptySection => "EmptySection",
                ArenaError::UnknownSection(_) => "UnknownSection",
                ArenaError::Buffer(_) => "Buffer",
            };
            report_warning(what, cause, format_args!("{e:?}"));
        })
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mod_api::{BindingKind, BufferError};
    use std::cell::Cell;
    use std::path::Path;

    #[test]
    fn quad_params_and_layout_match_the_shader_blocks() {
        let bytes = quad_params_bytes(
            &[0.0; 16],
            [1.5, 70.0, -3.0],
            0.05,
            [1.0; 4],
            [0.5; 4],
            true,
            3.0,
            0.0,
            0.0,
            &[0; VANILLA_DRAWN_WORDS],
        );
        assert_eq!(bytes.len(), QUAD_PARAMS_BYTES as usize);
        let blocks = glsl_buffer_min_sizes(
            "lod_quad_blocks",
            include_str!("../assets/distantsunrises/shaders/include/lod_quad_blocks.glsl"),
        );
        let layout = quad_layout();
        let mut buffers = 0;
        for entry in layout.entries() {
            let name = entry.name.as_str();
            let (std140, size) = match entry.kind {
                BindingKind::UniformBuffer { min_size, .. } => (true, min_size),
                BindingKind::StorageBuffer { min_size, .. } => (false, min_size),
                _ => continue,
            };
            buffers += 1;
            assert_eq!(blocks[name], (std140, size), "{name}");
        }
        assert_eq!(blocks.len(), buffers, "every shader block is bound");
        let select = select_params_bytes(&[0.0; 16], [0.0; 3], 512.0, [1.0; 4], 3, true, true, 6);
        assert_eq!(select.len(), SELECT_PARAMS_BYTES as usize);
    }

    #[test]
    fn pack_prelude_declares_quad_layout_buffers_in_binding_order() {
        let prelude = crate::shader_pack::PACK_VERTEX_PRELUDE_BODY;
        let declared: Vec<(u32, &str)> = prelude
            .lines()
            .filter_map(|l| {
                let rest = l.strip_prefix("layout(set = 1, binding = ")?;
                let (binding, rest) = rest.split_once(',')?;
                let name = rest
                    .split_whitespace()
                    .skip_while(|w| !matches!(*w, "uniform" | "buffer"))
                    .nth(1)?;
                Some((binding.parse().ok()?, name))
            })
            .collect();
        let layout = quad_layout();
        let expected: Vec<(u32, &str)> = layout
            .entries()
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                matches!(
                    e.kind,
                    BindingKind::UniformBuffer { .. } | BindingKind::StorageBuffer { .. }
                )
            })
            .map(|(i, e)| (i as u32, e.name.as_str()))
            .collect();
        assert_eq!(declared, expected);
        // The core shaders and the prelude share the decoding; the prelude may not #include.
        assert!(!prelude.contains("#include") && !prelude.contains("#define"));
    }

    #[test]
    fn far_ring_uniforms_match_both_shader_blocks() {
        let layout = crate::far_ring_gpu::layout();
        for name in ["FarFrame", "FarLevel"] {
            let entry = layout
                .entries()
                .iter()
                .find(|entry| entry.name.as_str() == name)
                .unwrap();
            let BindingKind::UniformBuffer { min_size, .. } = entry.kind else {
                panic!("{name} must be a uniform buffer");
            };
            for source in [
                include_str!("../assets/distantsunrises/shaders/core/ds_far_ring.vsh"),
                include_str!("../assets/distantsunrises/shaders/core/ds_far_ring.fsh"),
            ] {
                assert_eq!(
                    glsl_buffer_min_sizes("ds_far_ring", source)[name],
                    (true, min_size),
                    "{name}"
                );
            }
        }
    }

    /// Returns `(size, alignment)` for a GLSL struct or interface block. Unsupported member
    /// syntax fails loudly.
    fn glsl_struct_layout(
        context: &str,
        body: &[&str],
        std140: bool,
        structs: &HashMap<&str, [(u32, u32); 2]>,
    ) -> (u32, u32) {
        let body = body
            .strip_suffix(&[";"])
            .unwrap_or_else(|| panic!("{context}: expected a terminated member list"));
        let mut members = body.split(|&token| token == ";").peekable();
        let mut offset = 0u32;
        let mut struct_align = if std140 { 16 } else { 1 };
        while let Some(member) = members.next() {
            let &[ty, _, ref suffix @ ..] = member else {
                panic!("{context}: unsupported member declaration {member:?}");
            };
            let (mut size, mut align) = match ty {
                "uint" | "int" | "float" => (4, 4),
                "uvec2" | "ivec2" | "vec2" => (8, 8),
                "ivec3" | "vec3" => (12, 16),
                "uvec4" | "ivec4" | "vec4" => (16, 16),
                "mat4" => (64, 16),
                _ => structs
                    .get(ty)
                    .unwrap_or_else(|| panic!("{context}: unsupported member type {ty}"))
                    [usize::from(std140)],
            };
            let count = match suffix {
                [] => None,
                ["[", "]"] if members.peek().is_none() => Some(1),
                ["[", count, "]"] => Some(
                    count
                        .parse::<u32>()
                        .unwrap_or_else(|_| panic!("{context}: unsupported array length {count}")),
                ),
                _ => panic!("{context}: unsupported member declaration {member:?}"),
            };
            if let Some(count) = count {
                if std140 {
                    align = align.max(16);
                }
                // The minimum binding includes one stride for an unsized trailing array.
                size = size.next_multiple_of(align) * count;
            }
            offset = offset.next_multiple_of(align) + size;
            struct_align = struct_align.max(align);
        }
        // Naga rounds the whole block, including when the last member is an unsized array.
        (offset.next_multiple_of(struct_align), struct_align)
    }

    /// Finds interface blocks by block name (not their optional instance name).
    fn glsl_buffer_min_sizes<'a>(
        shader: &str,
        mut source: &'a str,
    ) -> HashMap<&'a str, (bool, u32)> {
        let mut tokens = Vec::new();
        loop {
            source = source.trim_start();
            let Some(first) = source.chars().next() else {
                break;
            };
            if let Some(comment) = source.strip_prefix("//") {
                source = comment.split_once('\n').map_or("", |(_, rest)| rest);
            } else if let Some(comment) = source.strip_prefix("/*") {
                source = comment
                    .split_once("*/")
                    .unwrap_or_else(|| panic!("{shader}: unterminated block comment"))
                    .1;
            } else {
                let word_char = |c: char| c.is_ascii_alphanumeric() || c == '_';
                let end = if word_char(first) {
                    source.find(|c| !word_char(c)).unwrap_or(source.len())
                } else {
                    first.len_utf8()
                };
                let (token, rest) = source.split_at(end);
                tokens.push(token);
                source = rest;
            }
        }

        let mut structs = HashMap::new();
        let mut blocks = HashMap::new();
        for (i, declaration) in tokens.windows(3).enumerate() {
            let &[kind @ ("struct" | "buffer" | "uniform"), name, "{"] = declaration else {
                continue;
            };
            let context = format!("{shader} / {name}");
            let tail = &tokens[i + 3..];
            let end = tail
                .iter()
                .position(|&token| token == "}")
                .unwrap_or_else(|| panic!("{context}: unterminated declaration"));
            let body = &tail[..end];
            if kind == "struct" {
                let layouts = [false, true]
                    .map(|std140| glsl_struct_layout(&context, body, std140, &structs));
                assert!(
                    structs.insert(name, layouts).is_none(),
                    "{context}: duplicate struct"
                );
            } else {
                let std140 = kind == "uniform";
                let standard = if std140 { "std140" } else { "std430" };
                let header = tokens[..i]
                    .rsplit(|&token| matches!(token, ";" | "}" | "{"))
                    .next()
                    .unwrap();
                assert!(
                    header
                        .windows(4)
                        .any(|layout| layout == ["layout", "(", standard, ")"]),
                    "{context}: expected layout({standard})"
                );
                let (size, _) = glsl_struct_layout(&context, body, std140, &structs);
                assert!(
                    blocks.insert(name, (std140, size)).is_none(),
                    "{context}: duplicate block"
                );
            }
        }
        blocks
    }

    #[test]
    fn compute_pipeline_buffer_min_binding_sizes_match_glsl() {
        let old_queue = glsl_buffer_min_sizes(
            "old cmdgen",
            "layout(std430) readonly buffer RenderQueue { uvec4 header; uint section_ids[]; };",
        );
        // This is the old declaration that made the 20-byte binding too small.
        assert_eq!(old_queue["RenderQueue"], (false, 32));

        let uniform = glsl_buffer_min_sizes(
            "std140 padding",
            "struct Pair { vec2 xy; float z; };
             layout(std140) uniform Params { float head; Pair values[2]; float tail[2]; };",
        );
        assert_eq!(uniform["Params"], (true, 80));

        for pipeline in compute_pipelines() {
            let shader = &pipeline.shader;
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
                "assets/{}/shaders/compute/{}.csh",
                shader.namespace(),
                shader.path(),
            ));
            let source = std::fs::read_to_string(&path)
                .unwrap_or_else(|err| panic!("{}: {err}", path.display()));
            let mut blocks = glsl_buffer_min_sizes(shader.as_str(), &source);
            for entry in pipeline.bind_group_layout.entries() {
                let (std140, declared) = match entry.kind {
                    BindingKind::StorageBuffer { min_size, .. } => (false, min_size),
                    BindingKind::UniformBuffer { min_size, .. } => (true, min_size),
                    _ => continue,
                };
                let name = entry.name.as_str();
                // The game refuses a pipeline whose layout and shader disagree on `readonly`
                // (a refused cmdgen silently draws no far terrain).
                if let BindingKind::StorageBuffer { read_only, .. } = entry.kind {
                    let shader_readonly = source
                        .lines()
                        .any(|l| l.contains("readonly") && l.contains(&format!("buffer {name} ")));
                    assert_eq!(
                        read_only, shader_readonly,
                        "{shader} / {name}: layout read_only {read_only} but shader readonly {shader_readonly}"
                    );
                }
                let (block_std140, required) = blocks
                    .remove(name)
                    .unwrap_or_else(|| panic!("{shader} / {name}: missing GLSL block"));
                assert_eq!(
                    std140, block_std140,
                    "{shader} / {name}: buffer kind mismatch"
                );
                assert!(
                    declared >= required,
                    "{shader} / {name}: min_binding_size {declared} is below GLSL minimum {required}"
                );
            }
            assert!(
                blocks.is_empty(),
                "{shader}: unbound GLSL blocks: {blocks:?}"
            );
        }
    }

    #[test]
    fn plain_ssao_runs_only_on_the_unpacked_classic_route() {
        assert!(plain_ssao_enabled(true, false, false));
        assert!(!plain_ssao_enabled(true, true, false));
        assert!(!plain_ssao_enabled(true, false, true));
        assert!(!plain_ssao_enabled(true, true, true));
        assert!(!plain_ssao_enabled(false, false, false));
    }

    #[test]
    fn opaque_stage_draws_before_entities_without_shader_pack() {
        assert_eq!(
            opaque_stage(false),
            mod_api::RenderLevelStage::AfterOpaqueBlocks
        );
        assert_eq!(
            opaque_stage(true),
            mod_api::RenderLevelStage::AfterOpaqueFeatures
        );
    }

    #[test]
    fn sort_translucent_commands_skips_only_plain_oit() {
        assert!(!sort_translucent_commands(true, false));
        assert!(sort_translucent_commands(false, false));
        assert!(sort_translucent_commands(false, true));
        assert!(sort_translucent_commands(true, true));
    }

    #[test]
    fn translucent_stages_route_only_plain_improved_transparency_to_oit() {
        use mod_api::{OitStage, RenderLevelStage};

        assert_eq!(
            translucent_stages(true, false),
            &[
                RenderLevelStage::OitTranslucent(OitStage::DepthBounds),
                RenderLevelStage::OitTranslucent(OitStage::Transmittance),
                RenderLevelStage::OitTranslucent(OitStage::Accumulate),
            ],
        );
        for (improved_transparency, pack_water_bound) in
            [(false, false), (false, true), (true, true)]
        {
            assert_eq!(
                translucent_stages(improved_transparency, pack_water_bound),
                &[RenderLevelStage::AfterTranslucentBlocks],
            );
        }
    }

    #[test]
    fn is_ssao_target_stale_matches_only_stale_target_refusals() {
        use mod_api::{FrameGraphError, RenderTargetError};

        assert!(is_ssao_target_stale(&FrameGraphError::InvalidTarget(
            RenderTargetError::Stale,
        )));
        for other in [
            FrameGraphError::InvalidTarget(RenderTargetError::NotOwned),
            FrameGraphError::InvalidTarget(RenderTargetError::Unavailable),
            FrameGraphError::Unavailable,
        ] {
            assert!(!is_ssao_target_stale(&other));
        }
    }

    #[test]
    fn clearing_ssao_requires_a_new_target_at_the_same_size() {
        use mod_api::{RenderTargetDescriptor, RenderTargetError, RenderTargetRef};

        #[derive(Default)]
        struct AllocationHost(Cell<u32>);
        impl mod_api::Host for AllocationHost {}
        mod_api::impl_host_areas!(AllocationHost);
        impl mod_api::ClientHost for AllocationHost {}
        mod_api::impl_client_host_areas!(AllocationHost, except(client_render));
        impl mod_api::prelude::ClientRenderClientHost for AllocationHost {
            fn create_render_target(
                &self,
                _: &RenderTargetDescriptor,
            ) -> Result<RenderTargetRef, RenderTargetError> {
                let slot = self.0.get();
                self.0.set(slot + 1);
                Ok(mod_api::__private::built::render_target_ref(1, slot))
            }
        }

        let host = AllocationHost::default();
        let slot = Mutex::new(None);
        let written = AtomicBool::new(false);
        let size = [960, 540];
        let first = ensure_ssao(&host, size, &slot, &written).unwrap().target;
        written.store(true, Ordering::Release);
        assert_eq!(
            ensure_ssao(&host, size, &slot, &written).unwrap().target,
            first
        );

        // Even if the host cannot release the handle, it must not survive in the slot.
        release_ssao(&host, &mut slot.lock().unwrap(), &written);
        assert!(slot.lock().unwrap().is_none());
        assert!(!written.load(Ordering::Acquire));
        assert_ne!(
            ensure_ssao(&host, size, &slot, &written).unwrap().target,
            first
        );
        assert_eq!(host.0.get(), 2);
    }

    #[test]
    fn ssao_size_rounds_up_to_half_resolution() {
        assert_eq!(ssao_size([1920, 1080]), [960, 540]);
        assert_eq!(ssao_size([1921, 1081]), [961, 541]);
        assert_eq!(ssao_size([1, 1]), [1, 1]);
    }

    #[test]
    fn dh_state_clears_dimension_world_and_client_session_state_preserving_api_hooks() {
        use crate::api::{LodGenOutput, LodGenRequest, LodSectionPos};

        struct Hooks;
        impl LodWorldGenerator for Hooks {
            fn generate(&self, _: &LodGenRequest, _: &mut dyn FnMut(LodGenOutput)) {}
        }
        impl RemoteLodProvider for Hooks {
            fn request_section(&self, _: &str, _: LodSectionPos, _: i64) {}
        }

        let config = DhConfig {
            enabled: false,
            ..DhConfig::default()
        };
        let (unloaded, active) = ("test:unloaded", "test:active");
        let camera = CameraMatrices {
            position: [1.0, 2.0, 3.0],
            yaw: 30.0,
            pitch: 20.0,
            fov_degrees: 70.0,
            near: 0.1,
            far: 100.0,
            view: [0.0; 16],
            projection: [0.0; 16],
        };
        let path = PathBuf::from("test-world");
        let pos = SectionPos::new(0, 0, 0);
        let chunks = HashSet::from([[2, 3]]);
        let mut st = DhState {
            config,
            world_dir: Some(path.clone()),
            active_dimension: active.into(),
            camera: Some(camera),
            camera_pos: camera.position,
            has_camera: true,
            fog_color: [0.1, 0.2, 0.3, 1.0],
            vanilla_far_blocks: 512.0,
            rain_level: 0.25,
            thunder_level: 0.75,
            vanilla_render_distance_chunks: 32,
            client_loaded_chunks: chunks.clone(),
            disk_reload_cursor: 3,
            ..DhState::default()
        };
        let generator: Arc<dyn LodWorldGenerator> = Arc::new(Hooks);
        let provider: Arc<dyn RemoteLodProvider> = Arc::new(Hooks);
        for dim in [unloaded, active].map(str::to_owned) {
            st.dimensions.entry(dim.clone()).or_default();
            st.pending_chunks
                .insert(dim.clone(), chunks.iter().copied().collect());
            st.pending_chunk_set.insert(dim.clone(), chunks.clone());
            st.server_player_round_robin.insert(dim.clone(), 3);
            st.next_distant_sample.insert(dim.clone(), Instant::now());
            st.desired_cache.insert(
                (dim.clone(), 0),
                DesiredCache {
                    center: [2, 3],
                    config,
                    vanilla_rd_chunks: 0,
                    zoom: None,
                    split: HashSet::new(),
                    list: Arc::from([pos]),
                    disk_cursor: 1,
                    octree_disk_cursor: 1,
                    sample_cursor: 0,
                    coarse: Default::default(),
                },
            );
            st.world_generators.insert(dim.clone(), generator.clone());
            st.remote_providers.insert(dim.clone(), provider.clone());
            st.disabled_builtin_gen.insert(dim.clone());
            st.disabled_builtin_net.insert(dim.clone());
            st.remote_requested.insert(dim, HashSet::from([pos]));
        }

        fn keys<V>(map: &HashMap<String, V>) -> Vec<&str> {
            map.keys().map(String::as_str).collect()
        }

        st.clear_dimension_server_state(unloaded);
        assert_eq!(st.disk_reload_cursor, 3);
        for expected in [Some(active), None] {
            assert_eq!(st.world_dir.as_deref(), expected.map(|_| path.as_path()));
            for actual in [
                keys(&st.dimensions),
                keys(&st.pending_chunks),
                keys(&st.pending_chunk_set),
                keys(&st.server_player_round_robin),
                keys(&st.next_distant_sample),
                st.desired_cache
                    .keys()
                    .map(|(dim, _)| dim.as_str())
                    .collect(),
            ] {
                assert!(actual.into_iter().eq(expected));
            }
            assert_eq!(st.camera, Some(camera));
            assert!(st.has_camera);
            assert_eq!(st.client_loaded_chunks, chunks);
            for dim in [active, unloaded] {
                assert_eq!(st.remote_requested[dim], HashSet::from([pos]));
            }
            if expected.is_some() {
                st.clear_server_world_state();
                assert_eq!(st.disk_reload_cursor, 0);
            }
        }
        st.clear_client_session_state();
        assert!(!st.has_camera);
        assert!(st.camera.is_none());
        assert!(st.client_loaded_chunks.is_empty());
        assert!(st.remote_requested.is_empty());
        assert_eq!(st.config, config);
        assert_eq!(st.active_dimension, active);
        assert_eq!(st.camera_pos, camera.position);
        assert_eq!(st.fog_color, [0.1, 0.2, 0.3, 1.0]);
        assert_eq!(st.vanilla_far_blocks, 512.0);
        assert_eq!((st.rain_level, st.thunder_level), (0.25, 0.75));
        assert_eq!(st.vanilla_render_distance_chunks, 32);
        for dim in [unloaded, active] {
            assert!(Arc::ptr_eq(&st.world_generators[dim], &generator));
            assert!(Arc::ptr_eq(&st.remote_providers[dim], &provider));
            assert!(st.disabled_builtin_gen.contains(dim));
            assert!(st.disabled_builtin_net.contains(dim));
        }
    }

    #[test]
    fn adopt_io_responses_drops_loaded_section_for_unloaded_dimension() {
        use crate::lod::LodSection;

        let (reopened, active) = ("custom:reopened", "minecraft:overworld");
        let pos = SectionPos::new(0, 0, 0);
        let dir = crate::storage::fresh_tmp_dir("reopen-column-store");
        let io = LodIoWorker::spawn();
        let mut st = DhState::default();
        for dim in [reopened, active] {
            st.dimensions.entry(dim.into()).or_default();
            io.request_save(dir.clone(), dim.into(), LodSection::new(pos));
            io.request_load(dir.clone(), dim.into(), pos);
        }
        io.flush();
        st.clear_dimension_server_state(reopened);
        st.adopt_io_responses(vec![IoResponse::Loaded {
            dimension: reopened.into(),
            section: LodSection::new(pos),
        }]);
        assert!(!st.dimensions.contains_key(reopened));

        io.discard_dimension_load_replies(reopened);
        st.dimensions.entry(reopened.into()).or_default();
        let saved = st.adopt_io_responses(io.drain_responses());
        drop(io);
        std::fs::remove_dir_all(dir).unwrap();
        assert_eq!(saved, 2);
        assert!(st.dimensions[reopened].sections.is_empty());
        assert!(st.dimensions[active].sections.contains_key(&pos));
    }

    fn tables() -> PendingTables {
        PendingTables::Full((vec![1, 2], vec![3], vec![4, 5, 6]))
    }

    #[test]
    fn an_append_writes_its_models_at_their_offset_and_only_its_atlas_rows() {
        let mut errors = Vec::new();
        let (mut models, mut rows) = (None, None);
        let queued = PendingTables::Append {
            first_model: 7,
            words: vec![1, 2, 3],
            tints: vec![9],
            rows: Some((16, vec![0; 1024 * 4 * 8])),
        };
        let published = publish_tables_with(
            queued,
            |what, e| errors.push((what, e)),
            |m| {
                models = Some((m.first, m.words.to_vec()));
                Ok(())
            },
            |_| Ok(()),
            |a| {
                rows = match a {
                    AtlasWrite::Rows { y0, rgba } => Some((y0, rgba.len())),
                    AtlasWrite::Full(_) => None,
                };
                true
            },
        );
        assert_eq!(published, Published::Done);
        assert_eq!(models, Some((7, vec![1, 2, 3])));
        assert_eq!(rows, Some((16, 1024 * 4 * 8)));
        assert!(errors.is_empty());
        // A lost arena drops a pending append: the replacement gets full tables.
        let mut slot = None;
        let mut pending = Vec::new();
        let mut arena = Some(());
        apply_arena_loss(
            &mut arena,
            &mut slot,
            &mut pending,
            PendingTables::Append { first_model: 1, words: vec![], tints: vec![], rows: None },
            |_| {},
        );
        assert_eq!(slot, None);
    }

    #[test]
    fn the_frame_slice_gets_only_what_the_tick_left() {
        use std::time::Duration;
        let ms = Duration::from_millis;
        // No tick this frame: the slice's own cap, as before.
        assert_eq!(frame_slice_budget(1, ms(1), ms(0)), ms(1));
        assert_eq!(frame_slice_budget(4, ms(1), ms(0)), ms(4));
        // A tick that spent part of the shared budget leaves the rest; all of it leaves none.
        assert_eq!(frame_slice_budget(4, ms(1), ms(3)), ms(1));
        assert_eq!(frame_slice_budget(2, ms(1), ms(5)), Duration::ZERO);
    }

    fn buffer_err(e: BufferError) -> Result<(), ArenaError> {
        Err(ArenaError::Buffer(e))
    }

    /// `(site, Debug of the error)` pairs, since `ArenaError` is not comparable.
    fn sites(errors: &[(&'static str, ArenaError)]) -> Vec<(&'static str, String)> {
        errors.iter().map(|(w, e)| (*w, format!("{e:?}"))).collect()
    }

    fn mesh() -> BuiltSection {
        let mut quads = crate::mesh::SectionQuads::default();
        quads.opaque.push(crate::mesh::PackedQuad::default());
        BuiltSection::from_mesh(&quads, false)
    }

    fn key(dim: &str) -> SectionKey {
        (dim.to_owned(), 0u8, [0; 3])
    }

    fn pending_dims(pending: &[(SectionKey, BuiltSection)]) -> Vec<&str> {
        pending.iter().map(|(k, _)| k.0.as_str()).collect()
    }

    #[test]
    fn publish_tables_fatal_buffer_error_marks_arena_lost_and_skips_later_writes() {
        let fatal = |i: u8| match i {
            0 => BufferError::Stale,
            1 => BufferError::Unavailable,
            _ => BufferError::NotOwned,
        };
        for kind in 0..3 {
            for on_models in [true, false] {
                let (tints, atlas) = (Cell::new(0), Cell::new(0));
                let mut errors = Vec::new();
                let published = publish_tables_with(
                    tables(),
                    |what, e| errors.push((what, e)),
                    |_| {
                        if on_models {
                            buffer_err(fatal(kind))
                        } else {
                            Ok(())
                        }
                    },
                    |_| {
                        tints.set(tints.get() + 1);
                        if on_models {
                            Ok(())
                        } else {
                            buffer_err(fatal(kind))
                        }
                    },
                    |_| {
                        atlas.set(atlas.get() + 1);
                        true
                    },
                );
                assert_eq!(published, Published::ArenaLost(tables()));
                assert_eq!(tints.get(), u32::from(!on_models));
                assert_eq!(atlas.get(), 0);
                let site = if on_models {
                    "write models"
                } else {
                    "write biome tints"
                };
                assert_eq!(
                    sites(&errors),
                    [(site, format!("{:?}", ArenaError::Buffer(fatal(kind))))]
                );
            }
        }
    }

    #[test]
    fn publish_tables_out_of_range_keeps_arena_without_retry_loop() {
        for on_models in [true, false] {
            let atlas = Cell::new(0);
            let mut errors = Vec::new();
            let published = publish_tables_with(
                tables(),
                |what, e| errors.push((what, e)),
                |_| {
                    if on_models {
                        buffer_err(BufferError::OutOfRange)
                    } else {
                        Ok(())
                    }
                },
                |_| {
                    if on_models {
                        Ok(())
                    } else {
                        buffer_err(BufferError::OutOfRange)
                    }
                },
                |_| {
                    atlas.set(atlas.get() + 1);
                    true
                },
            );
            assert_eq!(published, Published::Done);
            assert_eq!(atlas.get(), 1);
            let site = if on_models {
                "write models"
            } else {
                "write biome tints"
            };
            assert_eq!(
                sites(&errors),
                [(
                    site,
                    format!("{:?}", ArenaError::Buffer(BufferError::OutOfRange))
                )]
            );
        }
    }

    #[test]
    fn publish_tables_refused_atlas_retries_without_losing_arena() {
        let mut errors = Vec::new();
        let published = publish_tables_with(
            tables(),
            |what, e| errors.push((what, e)),
            |_| Ok(()),
            |_| Ok(()),
            |_| false,
        );
        assert_eq!(published, Published::Retry(tables()));
        assert!(errors.is_empty());
    }

    #[test]
    fn restore_tables_if_empty_keeps_newer_queued_tables() {
        let mut slot = None;
        restore_tables_if_empty(&mut slot, tables());
        assert_eq!(slot, Some(tables()));
        let newer = PendingTables::Full((vec![9], vec![], vec![]));
        let mut slot = Some(PendingTables::Full((vec![9], vec![], vec![])));
        restore_tables_if_empty(&mut slot, tables());
        assert_eq!(slot, Some(newer));
    }

    #[test]
    fn atlas_refusal_fresh_tint_and_retry_uploads_newer_tints() {
        // Case 1: full upload refuses atlas, restores into slot, fresh tint arrives before retry.
        let mut slot = Some(PendingTables::Full((
            vec![1, 2],
            vec![0x3F76E4],
            vec![4, 5, 6],
        )));
        let mut errors = Vec::new();
        let first = publish_tables_with(
            slot.take().unwrap(),
            |what, e| errors.push((what, e)),
            |_| Ok(()),
            |_| Ok(()),
            |_| false,
        );
        let Published::Retry(retrying) = first else {
            panic!("expected Retry, got {first:?}");
        };
        restore_tables_if_empty(&mut slot, retrying);
        enqueue_biome_tints(&mut slot, vec![0x617B64]);

        let mut uploaded_tints = Vec::new();
        let retry = publish_tables_with(
            slot.take().unwrap(),
            |what, e| errors.push((what, e)),
            |_| Ok(()),
            |words| {
                uploaded_tints = words.to_vec();
                Ok(())
            },
            |_| true,
        );
        assert_eq!(retry, Published::Done);
        assert_eq!(uploaded_tints, [0x617B64]);
        assert!(errors.is_empty());

        // Case 2: fresh tint arrives while the full upload is in flight (slot empty) before
        // restore runs; restore folds the newer tints into the retrying full upload.
        let mut slot = None;
        enqueue_biome_tints(&mut slot, vec![0x3A7A6A]);
        restore_tables_if_empty(
            &mut slot,
            PendingTables::Full((vec![1, 2], vec![0x3F76E4], vec![4, 5, 6])),
        );
        assert_eq!(
            slot,
            Some(PendingTables::Full((
                vec![1, 2],
                vec![0x3A7A6A],
                vec![4, 5, 6],
            )))
        );

        // Case 3: tint-only upload hitting a lost arena uses the same ArenaLost recovery path.
        let mut arena_slot = Some(7u32);
        let mut pending = vec![(key("minecraft:overworld"), mesh())];
        let mut released = Vec::new();
        let lost = publish_tables_with(
            PendingTables::TintsOnly(vec![0x617B64]),
            |what, e| errors.push((what, e)),
            |_| unreachable!("tint-only upload must not write models"),
            |_| buffer_err(BufferError::Stale),
            |_| unreachable!("tint-only upload must not write atlas"),
        );
        let Published::ArenaLost(queued) = lost else {
            panic!("expected ArenaLost, got {lost:?}");
        };
        let mut tables_slot = None;
        apply_arena_loss(
            &mut arena_slot,
            &mut tables_slot,
            &mut pending,
            queued,
            |s| released.push(s),
        );
        assert!(arena_slot.is_none());
        assert_eq!(released, [7]);
        assert!(pending.is_empty());
        assert_eq!(tables_slot, Some(PendingTables::TintsOnly(vec![0x617B64])));
    }

    #[test]
    fn clear_all_pending_and_ids_retires_every_dimension() {
        let overworld = key("minecraft:overworld");
        let nether = key("minecraft:the_nether");
        let mut pending = vec![(overworld.clone(), mesh()), (nether.clone(), mesh())];
        let mut ids = HashMap::from([(overworld, 1), (nether, 2)]);
        let mut attempted = Vec::new();

        let result = clear_all_pending_and_ids(&mut pending, &mut ids, |id| {
            attempted.push(id);
            // Fail the first removal regardless of the map's iteration order.
            if attempted.len() == 1 {
                Err(ArenaError::UnknownSection(id))
            } else {
                Ok(())
            }
        });

        assert!(pending.is_empty());
        assert!(ids.is_empty());
        assert!(
            matches!(result, Err(ArenaError::UnknownSection(id)) if Some(&id) == attempted.first())
        );
        attempted.sort_unstable();
        assert_eq!(attempted, [1, 2]);
    }

    #[test]
    fn arena_loss_and_dimension_unload_leave_no_stale_meshes_for_recovery() {
        let mut arena_slot = Some(1u32);
        let mut tables_slot: Option<PendingTables> = None;
        let mut pending = vec![(key("dim_a"), mesh()), (key("dim_b"), mesh())];
        let mut released = Vec::new();
        let mut errors = Vec::new();

        // The table write finds the arena dead.
        let lost = publish_tables_with(
            tables(),
            |what, e| errors.push((what, e)),
            |_| buffer_err(BufferError::Stale),
            |_| Ok(()),
            |_| true,
        );
        let Published::ArenaLost(queued) = lost else {
            panic!("expected ArenaLost, got {lost:?}");
        };
        assert_eq!(
            sites(&errors),
            [(
                "write models",
                format!("{:?}", ArenaError::Buffer(BufferError::Stale))
            )]
        );

        apply_arena_loss(
            &mut arena_slot,
            &mut tables_slot,
            &mut pending,
            queued,
            |state| released.push(state),
        );
        assert!(arena_slot.is_none());
        assert_eq!(released, [1]);
        assert_eq!(tables_slot, Some(tables()));
        assert!(pending.is_empty());

        // Before recovery, meshes arrive and one dimension unloads.
        pending.push((key("dim_a"), mesh()));
        pending.push((key("dim_b"), mesh()));
        purge_pending_dimension(&mut pending, "dim_a");

        // The replacement arena takes the kept tables.
        arena_slot = Some(2u32);
        let recovered = publish_tables_with(
            tables_slot.take().unwrap(),
            |what, e| errors.push((what, e)),
            |_| Ok(()),
            |_| Ok(()),
            |_| true,
        );
        assert_eq!(recovered, Published::Done);
        assert_eq!(errors.len(), 1);
        assert_eq!(arena_slot, Some(2));
        assert_eq!(released, [1]);
        assert_eq!(pending_dims(&pending), ["dim_b"]);
    }

    #[test]
    fn prepared_frame_counts_skips_frame_when_no_terrain_draw_was_prepared() {
        assert_eq!(prepared_frame_counts(0, 7, 5), None);
        assert_eq!(prepared_frame_counts(1, 7, 5), Some((7, 5)));
        assert_eq!(prepared_frame_counts(2, 7, 5), Some((7, 5)));
    }

    #[test]
    fn is_mesh_stale_matches_only_a_retired_quad_mesh() {
        use mod_api::{MeshError, PipelineDrawError};
        assert!(is_mesh_stale(&PipelineDrawError::Mesh(MeshError::Stale)));
        assert!(!is_mesh_stale(&PipelineDrawError::Mesh(
            MeshError::Unavailable
        )));
        assert!(!is_mesh_stale(&PipelineDrawError::InvalidRange));
        assert!(!is_mesh_stale(&PipelineDrawError::Buffer(
            BufferError::Stale
        )));
    }

    #[test]
    fn reporting_counts_each_site_and_cause_independently() {
        let mut reports = Reports::default();
        for total in 1..=REPORT_INITIAL_BURST {
            assert_eq!(reports.record(("upload", "GeometryFull")), Some((total, 0)));
        }
        assert_eq!(reports.record(("upload", "GeometryFull")), None);
        assert_eq!(reports.record(("upload", "SectionsFull")), Some((1, 0)));
        assert_eq!(reports.record(("replace", "GeometryFull")), Some((1, 0)));
    }

    #[test]
    fn milestones_follow_the_exact_one_two_five_cadence() {
        let milestones: Vec<_> = (0..=1000).filter(|&n| is_summary_milestone(n)).collect();
        assert_eq!(milestones, [10, 20, 50, 100, 200, 500, 1000]);
    }

    #[test]
    fn flush_reports_the_final_count_once_between_milestones() {
        let mut reports = Reports::default();
        let cause = ("upload", "GeometryFull");
        for total in 1..=63 {
            let expected = match total {
                1..=5 => Some((total, 0)),
                10 => Some((10, 4)),
                20 => Some((20, 9)),
                50 => Some((50, 29)),
                _ => None,
            };
            assert_eq!(reports.record(cause), expected);
        }
        let mut flushed = Vec::new();
        for _ in 0..2 {
            reports.flush(|key, total, suppressed| flushed.push((key, total, suppressed)));
        }
        assert_eq!(flushed, [(cause, 63, 13)]);
    }

    #[test]
    fn dh_near_clip_plane_scales_with_vanilla_render_distance() {
        let aspect = 16.0_f32 / 9.0;
        let tan_half = (70.0_f64.to_radians() * 0.5).tan();
        let denom = (1.0 + tan_half * tan_half * (f64::from(aspect).powi(2) + 1.0)).sqrt();

        // Shader-pack active: DH `RenderUtil.getNearClipPlaneInBlocks` uses overdraw = 0.2.
        let pack_rd4 = dh_near_clip_plane(64.0, 0.9, aspect, true);
        let pack_rd8 = dh_near_clip_plane(128.0, 0.9, aspect, true);
        let pack_rd16 = dh_near_clip_plane(256.0, 0.9, aspect, true);
        let pack_rd32 = dh_near_clip_plane(512.0, 0.9, aspect, true);
        assert!((pack_rd8 - (128.0 * 0.2 / denom) as f32).abs() < 1e-4);
        assert!(pack_rd4 < pack_rd8 && pack_rd8 < pack_rd16 && pack_rd16 < pack_rd32);

        // Plain (no shader pack): clip_dist scales with render distance and its 1.5x Bayer fade
        // completes inside vanilla's loaded chunk radius (no holes past the vanilla border).
        let plain_rd8 = dh_near_clip_plane(128.0, 0.9, aspect, false);
        let plain_rd16 = dh_near_clip_plane(256.0, 0.9, aspect, false);
        assert!((plain_rd8 - (128.0 * 0.9 / denom) as f32).abs() < 1e-4);
        assert!(plain_rd8 * 1.5 < 128.0);
        assert!(plain_rd16 * 1.5 < 256.0);
        assert!(plain_rd8 < plain_rd16);

        // Auto mode (< 0.0) follows RenderUtil's RD table (<=10 chunks -> 0.8, >10 -> 0.9).
        let auto_rd8 = dh_near_clip_plane(128.0, -1.0, aspect, false);
        let auto_rd12 = dh_near_clip_plane(192.0, -1.0, aspect, false);
        assert!((auto_rd8 - (128.0 * 0.8 / denom) as f32).abs() < 1e-4);
        assert!((auto_rd12 - (192.0 * 0.9 / denom) as f32).abs() < 1e-4);
    }

    #[test]
    fn loaded_disc_radius_is_the_distance_to_the_nearest_missing_chunk() {
        let rd = 8;
        let full: HashSet<[i32; 2]> = (-rd..=rd)
            .flat_map(|z| (-rd..=rd).map(move |x| [x + 100, z - 40]))
            .collect();
        assert_eq!(loaded_disc_radius_chunks(&full, [100, -40], rd), 8.0);
        let mut holed = full.clone();
        holed.remove(&[103, -40]);
        assert_eq!(loaded_disc_radius_chunks(&holed, [100, -40], rd), 3.0);
        holed.remove(&[100, -40]);
        assert_eq!(loaded_disc_radius_chunks(&holed, [100, -40], rd), 0.0);
        assert_eq!(loaded_disc_radius_chunks(&HashSet::new(), [0, 0], rd), 0.0);
    }
}

/// `/ds handoff`: see [`GpuArena::handoff_blockers`]. `None` before the arena exists.
pub(crate) fn handoff_blockers(
    dim: &str,
    cam: [f64; 3],
    radius: f64,
) -> Option<Vec<(OctreeSectionPos, Vec<(OctreeSectionPos, bool)>)>> {
    let y_bounds = FRAME_UPLOAD_CTX
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .and_then(|(_, y)| y);
    let guard = ARENA.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .as_ref()
        .map(|state| state.arena.handoff_blockers(dim, y_bounds, cam, radius))
}
