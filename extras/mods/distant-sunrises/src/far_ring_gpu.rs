//! GPU side of the far ring (`far_ring.rs`): one storage-buffer ring per level, one shared index
//! mesh over a level's 510 x 510 cells, and one draw per active level (`ds_far_ring.vsh/fsh`).
//!
//! The index buffer lists the ring cells first and the centre cells `[CENTER_LO, CENTER_HI)`
//! (always inside the finer level's hole) last, so a level whose finer level draws stops before
//! the centre and only the few cells along the hole's edge are cut in the fragment shader.

use crate::far_ring::{self, LEVEL_BYTES, LEVELS, SIDE};
use crate::stage3_camera::CameraMatrices;
use std::sync::Mutex;

pub const SHADER: &str = "distantsunrises:core/ds_far_ring";
pub const PIPELINE: &str = "distantsunrises:far_ring";

const FRAME_BYTES: u32 = 128;
const LEVEL_UNIFORM_BYTES: u32 = 64;
/// Window cells always inside the finer level's hole (see `far_ring` tests).
const CENTER_LO: usize = 129;
const CENTER_HI: usize = 381;
/// Ring rows uploaded per frame (4 KiB each).
const ROWS_PER_FRAME: usize = 384;
/// Height fog: density per block at sea level and its falloff with height.
const FOG_DENSITY: f32 = 1.0 / 45_000.0;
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
        .bind_group_layout(layout()),
    );
}

/// The shared index buffer: ring cells, then centre cells. Returns `(bytes, ring indices)`.
/// Each cell is three quads (top, wall towards +u, wall towards +v) over the vertex ids
/// `cell * 12 + part * 4 + corner` that `ds_far_ring.vsh` expands.
pub fn index_bytes() -> (Vec<u8>, u32) {
    let center = |c: usize| (CENTER_LO..CENTER_HI).contains(&c);
    let mut ring = Vec::with_capacity(SIDE * SIDE * 18);
    let mut inner = Vec::new();
    for v in 0..SIDE {
        for u in 0..SIDE {
            let base = ((v * SIDE + u) * 12) as u32;
            let out = if center(u) && center(v) {
                &mut inner
            } else {
                &mut ring
            };
            for part in 0..3u32 {
                let a = base + part * 4;
                out.extend_from_slice(&[a, a + 1, a + 2, a + 2, a + 1, a + 3]);
            }
        }
    }
    let ring_count = ring.len() as u32;
    ring.extend_from_slice(&inner);
    (bytemuck::cast_slice(&ring).to_vec(), ring_count)
}

struct Gpu {
    rings: [Option<mod_api::StorageBufferRef>; LEVELS],
    mesh: Option<mod_api::MeshRef>,
    ring_indices: u32,
    all_indices: u32,
}

static GPU: Mutex<Option<Gpu>> = Mutex::new(None);

/// What a frame needs from the renderer's state.
pub struct FrameInputs {
    pub fog_color: [f32; 4],
    pub fog_enabled: bool,
    pub shading: bool,
    pub lod_reach: f32,
    pub curvature: bool,
    /// Shader pack active: the ring stops at the pack's DH far plane, whose depth linearisation
    /// is wrong beyond it (0 = no limit).
    pub max_distance: f32,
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
    if !draws.iter().any(|d| d.active) && uploads.is_empty() {
        return;
    }
    let mut guard = GPU.lock().unwrap();
    let gpu = guard.get_or_insert_with(|| Gpu {
        rings: [None; LEVELS],
        mesh: None,
        ring_indices: 0,
        all_indices: 0,
    });
    for up in &uploads {
        let ring = match gpu.rings[up.level] {
            Some(r) => r,
            None => {
                let Ok(r) =
                    host.create_storage_buffer(&mod_api::StorageBufferDescriptor::new(LEVEL_BYTES))
                else {
                    continue;
                };
                gpu.rings[up.level] = Some(r);
                r
            }
        };
        let offset = (up.row * SIDE * far_ring::SAMPLE_BYTES) as u64;
        if ring.write_range(host, offset, &up.bytes).is_err() {
            gpu.rings[up.level] = None;
        }
    }
    let mesh = match gpu.mesh {
        Some(m) => m,
        None => {
            let (indices, ring_count) = index_bytes();
            let dummy = [0u8; 24];
            let vertex = [mod_api::MeshBufferInit::from_bytes(24, &dummy)];
            let desc = mod_api::MeshDescriptor::new(&vertex).with_indices(
                mod_api::MeshIndexInit::from_bytes(mod_api::IndexFormat::Uint32, &indices),
            );
            let Ok(m) = host.create_mesh(&desc) else {
                return;
            };
            gpu.mesh = Some(m);
            gpu.ring_indices = ring_count;
            gpu.all_indices = (indices.len() / 4) as u32;
            m
        }
    };
    let Ok(pipeline) = host.render_assets().render_pipeline(&id(PIPELINE)) else {
        return;
    };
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
    f32s(&[f32::from(u8::from(inputs.shading)), 0.6, far, inputs.max_distance]);
    let side = SIDE as i64;
    for (k, draw) in draws.iter().enumerate() {
        let Some(ring) = gpu.rings[k].filter(|_| draw.active) else {
            continue;
        };
        let s = far_ring::spacing(k);
        let rel = [
            (draw.origin[0] * s) as f64 - camera.position[0],
            (draw.origin[1] * s) as f64 - camera.position[2],
        ];
        let mut level = Vec::with_capacity(LEVEL_UNIFORM_BYTES as usize);
        for v in [
            draw.origin[0].rem_euclid(side) as i32,
            draw.origin[1].rem_euclid(side) as i32,
            (draw.origin[0] & 0xFF) as i32,
            (draw.origin[1] & 0xFF) as i32,
        ] {
            level.extend_from_slice(&v.to_le_bytes());
        }
        let hole = draw.hole.map_or([1.0, 1.0, 0.0, 0.0], |h| {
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
            .chain([BLEND_START, BLEND_END, 0.0, 0.0])
        {
            level.extend_from_slice(&v.to_le_bytes());
        }
        let count = if draw.hole.is_some() {
            gpu.ring_indices
        } else {
            gpu.all_indices
        };
        let bindings = DrawBindings::new()
            .inline_uniform("FarFrame", &frame)
            .inline_uniform("FarLevel", &level)
            .storage_buffer("FarSamples", ring.slice(0, LEVEL_BYTES))
            .texture("Lightmap", TextureSource::Lightmap);
        match context.draw_mesh(
            stage,
            pipeline,
            mesh,
            MeshDraw::indexed(0..count, 0),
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
    }
}

/// Forgets the handles without releasing them (Sunrise already retired the mesh).
pub fn forget_mesh() {
    if let Some(gpu) = GPU.lock().unwrap().as_mut() {
        gpu.mesh = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_buffer_puts_the_centre_last() {
        let (bytes, ring) = index_bytes();
        let all = (bytes.len() / 4) as u32;
        let cells = SIDE * SIDE;
        assert_eq!(all as usize, cells * 18);
        let center = (CENTER_HI - CENTER_LO) * (CENTER_HI - CENTER_LO);
        assert_eq!(ring as usize, (cells - center) * 18);
        let idx: &[u32] = bytemuck::cast_slice(&bytes);
        assert!(idx.iter().all(|&i| (i as usize) < SIDE * SIDE * 12));
        // Every centre index lies inside the always-hidden square.
        for &i in &idx[ring as usize..] {
            let cell = i as usize / 12;
            let (u, v) = (cell % SIDE, cell / SIDE);
            assert!((CENTER_LO..CENTER_HI).contains(&u) && (CENTER_LO..CENTER_HI).contains(&v));
        }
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
