//! GPU generation of far-ring tiles (`DS_FAR_GEN=cpu|gpu|auto`, default auto).
//!
//! The sampling threads of `far_ring` ask here for a tile before sampling it on the CPU. A
//! request waits in a queue; each frame the render thread (inside a compute pass) dispatches up
//! to [`tiles_per_frame`] of them with `ds_far_gen.csh`, reads the result back a frame or more
//! later, and answers the thread with a [`RawTile`] exactly like the CPU sampler's, so colouring,
//! the disk cache and the upload path are unchanged. Anything that goes wrong (no compute, no
//! exportable generator, a failed dispatch or readback, a slow answer) answers `None` and the
//! thread samples on the CPU.

use crate::far_ring::{RawTile, SUB_SIDE, TileKey};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const SHADER: &str = "distantsunrises:ds_far_gen";
const GROUP: u32 = 64;
const SAMPLES: usize = (SUB_SIDE * SUB_SIDE) as usize;
/// Bytes of one tile's output: a f32 height and a biome entry per sub-sample.
const TILE_BYTES: u64 = (SAMPLES * 8) as u64;
/// Tiles the output buffer can hold between a dispatch and its readback.
const SLOTS: usize = 16;
const GEN_PARAMS_BYTES: u32 = 112;
/// How long a sampling thread waits for the GPU before taking the tile itself.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(8);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Cpu,
    Gpu,
    Auto,
}

pub fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS_FAR_GEN").as_deref() {
        Ok("cpu") => Mode::Cpu,
        Ok("gpu") => Mode::Gpu,
        _ => Mode::Auto,
    })
}

/// Tiles dispatched per frame (`DS_FAR_GEN_TILES`, default 4).
pub fn tiles_per_frame() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("DS_FAR_GEN_TILES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
            .clamp(1, SLOTS)
    })
}

/// One tile's work: where its sub-samples are and how they are filtered.
struct Request {
    key: TileKey,
    origin: [i32; 2],
    step: i32,
    band: bool,
    reply: Sender<Option<RawTile>>,
    program: u64,
}

struct Program {
    id: u64,
    dimension: String,
    program: Arc<mod_api::SurfaceProgram>,
}

struct Shared {
    queue: VecDeque<Request>,
    /// The program of the viewed dimension, once a sampling thread built it.
    program: Option<Arc<Program>>,
    next_id: u64,
}

static SHARED: Mutex<Shared> = Mutex::new(Shared {
    queue: VecDeque::new(),
    program: None,
    next_id: 1,
});
/// Set once the render thread has the pipeline and buffers for the current program.
static READY: AtomicBool = AtomicBool::new(false);
/// Set when the GPU path failed for good (this run): everything samples on the CPU.
static FAILED: AtomicBool = AtomicBool::new(false);
static DISPATCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ANSWERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `ds status` fragment.
pub fn status() -> String {
    format!(
        "far_gen={:?}{} gpu_tiles={}/{}",
        mode(),
        if FAILED.load(Ordering::Relaxed) {
            "(failed)"
        } else if READY.load(Ordering::Relaxed) {
            "(on)"
        } else {
            "(off)"
        },
        ANSWERED.load(Ordering::Relaxed),
        DISPATCHED.load(Ordering::Relaxed),
    )
}

/// Called by a sampling thread: the tile's raw samples from the GPU, or `None` to sample on the
/// CPU. `origin`/`step` are the first sub-sample's block position and the sub-sample spacing.
pub fn sample(
    generator: &mod_api::DetachedChunkGenerator,
    dimension: &str,
    key: TileKey,
    origin: [i32; 2],
    step: i32,
    band: bool,
) -> Option<RawTile> {
    if mode() == Mode::Cpu || FAILED.load(Ordering::Relaxed) {
        return None;
    }
    let program = {
        let mut sh = SHARED.lock().unwrap();
        match sh.program.clone() {
            Some(p) if p.dimension == dimension => p,
            _ => {
                // Build it here (about a second), holding the lock so the others wait for it.
                let Some(built) = generator.gpu_surface_program() else {
                    FAILED.store(true, Ordering::Relaxed);
                    return None;
                };
                let id = sh.next_id;
                sh.next_id += 1;
                let p = Arc::new(Program {
                    id,
                    dimension: dimension.to_owned(),
                    program: Arc::new(built),
                });
                sh.program = Some(Arc::clone(&p));
                READY.store(false, Ordering::Relaxed);
                p
            }
        }
    };
    if !READY.load(Ordering::Relaxed) {
        return None;
    }
    let (tx, rx): (Sender<Option<RawTile>>, Receiver<Option<RawTile>>) = channel();
    SHARED.lock().unwrap().queue.push_back(Request {
        key,
        origin,
        step,
        band,
        reply: tx,
        program: program.id,
    });
    rx.recv_timeout(ANSWER_TIMEOUT).ok().flatten()
}

/// The raw tile from one tile's output words (height bits, biome entry per sub-sample).
pub fn raw_from_words(words: &[u32], biomes: &[String]) -> RawTile {
    let mut raw = RawTile::empty();
    for idx in 0..SAMPLES.min(words.len() / 2) {
        let h = f32::from_bits(words[idx * 2]);
        let b = words[idx * 2 + 1] as usize;
        if h.is_finite()
            && let Some(name) = biomes.get(b)
        {
            raw.put(idx, h, name);
        }
    }
    raw
}

struct Gpu {
    program_id: u64,
    prog: mod_api::StorageBufferRef,
    entries: mod_api::StorageBufferRef,
    out: mod_api::StorageBufferRef,
    free: Vec<usize>,
    in_flight: Vec<(mod_api::ReadbackTicket, usize, Request)>,
    program: Arc<Program>,
}

static GPU: Mutex<Option<Gpu>> = Mutex::new(None);

fn id(text: &str) -> mod_api::Identifier {
    mod_api::Identifier::parse(text).expect("static identifier")
}

pub fn pipelines() -> Vec<mod_api::ComputePipeline> {
    use mod_api::{BindEntry, BindGroupLayout, BindingKind, ComputePipeline};
    let storage = |name: &str, read_only: bool| {
        BindEntry::new(
            name,
            BindingKind::StorageBuffer {
                read_only,
                min_size: 4,
            },
        )
    };
    vec![
        ComputePipeline::builder(id(SHADER), id(SHADER))
            .bind_group_layout(
                BindGroupLayout::builder()
                    .uniform_buffer("GenParams", GEN_PARAMS_BYTES)
                    .entry(storage("Prog", true))
                    .entry(storage("Entries", true))
                    .entry(storage("Out", false))
                    .build()
                    .expect("static far gen layout"),
            )
            .build(),
    ]
}

fn words_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn gen_params(r: &Request, p: &mod_api::SurfaceProgram, count: u32) -> Vec<u8> {
    let limit = if r.band { 0.5 / r.step as f32 } else { 0.0 };
    let mut out = Vec::with_capacity(GEN_PARAMS_BYTES as usize);
    let mut i = |v: &[i32]| v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    i(&[r.origin[0], r.origin[1], r.step, SUB_SIDE]);
    out.extend_from_slice(&limit.to_le_bytes());
    out.extend_from_slice(&[0u8; 12]);
    let u = |out: &mut Vec<u8>, v: &[u32]| v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    u(&mut out, &[p.surface_set[0], p.surface_set[1], p.surface_root, 0]);
    u(&mut out, &[p.climate_set[0], p.climate_set[1], p.entries.len() as u32, 0]);
    u(&mut out, &p.climate_roots[..4]);
    u(
        &mut out,
        &[p.climate_roots[4], p.climate_roots[5], p.clamp_y[0] as u32, p.clamp_y[1] as u32],
    );
    let seed = p.zoom_seed as u64;
    u(&mut out, &[(seed >> 32) as u32, seed as u32, 0, count]);
    out
}

/// The frame's GPU work: poll finished tiles, then dispatch queued ones. Call from the render
/// thread before anything that may return early; `graph` takes the compute pass.
pub fn setup(host: &dyn mod_api::ClientHost, graph: &mut dyn mod_api::FrameGraphContext, stage: mod_api::RenderLevelStage) {
    if mode() == Mode::Cpu || FAILED.load(Ordering::Relaxed) {
        return;
    }
    let mut guard = GPU.lock().unwrap();
    // Answer finished tiles.
    if let Some(gpu) = guard.as_mut() {
        let mut i = 0;
        while i < gpu.in_flight.len() {
            match gpu.in_flight[i].0.poll_readback(host) {
                Ok(None) => i += 1,
                Ok(Some(bytes)) => {
                    let (_, slot, req) = gpu.in_flight.swap_remove(i);
                    let words: Vec<u32> = bytes
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let raw = raw_from_words(&words, &gpu.program.program.biomes);
                    ANSWERED.fetch_add(1, Ordering::Relaxed);
                    let _ = req.reply.send(Some(raw));
                    gpu.free.push(slot);
                }
                Err(_) => {
                    let (_, slot, req) = gpu.in_flight.swap_remove(i);
                    let _ = req.reply.send(None);
                    gpu.free.push(slot);
                    FAILED.store(true, Ordering::Relaxed);
                }
            }
        }
    }
    let program = SHARED.lock().unwrap().program.clone();
    let Some(program) = program else { return };
    // (Re)build the buffers for a new program.
    if guard.as_ref().is_none_or(|g| g.program_id != program.id) {
        if let Some(old) = guard.take() {
            for (_, _, req) in old.in_flight {
                let _ = req.reply.send(None);
            }
            for b in [old.prog, old.entries, old.out] {
                let _ = b.release(host);
            }
        }
        let p = &program.program;
        let entries: Vec<u32> = p.entries.iter().flatten().map(|&v| v as u32).collect();
        let make = |bytes: &[u8], copy: bool| {
            let mut d = mod_api::StorageBufferDescriptor::new((bytes.len() as u64).max(4).next_multiple_of(4));
            if copy {
                d = d.copy_src();
            }
            let b = host.create_storage_buffer(&d).ok()?;
            if !bytes.is_empty() {
                b.write_range(host, 0, bytes).ok()?;
            }
            Some(b)
        };
        let built = (|| {
            let prog = make(&words_bytes(&p.words), false)?;
            let ent = make(&words_bytes(&entries), false)?;
            let out = make(&vec![0u8; (TILE_BYTES as usize) * SLOTS], true)?;
            Some((prog, ent, out))
        })();
        let Some((prog, ent, out)) = built else {
            FAILED.store(true, Ordering::Relaxed);
            return;
        };
        *guard = Some(Gpu {
            program_id: program.id,
            prog,
            entries: ent,
            out,
            free: (0..SLOTS).collect(),
            in_flight: Vec::new(),
            program: Arc::clone(&program),
        });
        READY.store(true, Ordering::Relaxed);
        return;
    }
    let Some(gpu) = guard.as_mut() else { return };
    // Take this frame's tiles.
    let mut batch: Vec<(usize, Request)> = Vec::new();
    {
        let mut sh = SHARED.lock().unwrap();
        while batch.len() < tiles_per_frame() && !gpu.free.is_empty() {
            let Some(req) = sh.queue.pop_front() else { break };
            if req.program != gpu.program_id {
                let _ = req.reply.send(None);
                continue;
            }
            let slot = gpu.free.pop().unwrap();
            batch.push((slot, req));
        }
    }
    if batch.is_empty() {
        return;
    }
    let assets = host.render_assets();
    let Ok(pipeline) = assets.compute_pipeline(&id(SHADER)) else {
        FAILED.store(true, Ordering::Relaxed);
        for (_, req) in batch {
            let _ = req.reply.send(None);
        }
        return;
    };
    let desc = mod_api::ComputePassDescriptor::new("distantsunrises:far_gen").before_stage(stage);
    let (prog, entries, out) = (gpu.prog, gpu.entries, gpu.out);
    let p = Arc::clone(&gpu.program.program);
    let mut tickets: Vec<Option<mod_api::ReadbackTicket>> = vec![None; batch.len()];
    let added = graph.add_compute_pass(desc, &mut |ctx| {
        for (n, (slot, req)) in batch.iter().enumerate() {
            let offset = *slot as u64 * TILE_BYTES;
            let params = gen_params(req, &p, SAMPLES as u32);
            let bindings = mod_api::DrawBindings::new()
                .inline_uniform("GenParams", &params)
                .storage_buffer("Prog", prog.slice(0, p.words.len() as u64 * 4))
                .storage_buffer("Entries", entries.slice(0, (p.entries.len() * 14 * 4) as u64))
                .storage_buffer("Out", out.slice(offset, TILE_BYTES));
            if ctx
                .dispatch(pipeline, &bindings, [(SAMPLES as u32).div_ceil(GROUP), 1, 1])
                .is_err()
            {
                continue;
            }
            tickets[n] = out.request_readback(host, offset, TILE_BYTES).ok();
        }
    });
    let ok = added.is_ok();
    for ((slot, req), ticket) in batch.into_iter().zip(tickets) {
        match (ok, ticket) {
            (true, Some(t)) => {
                DISPATCHED.fetch_add(1, Ordering::Relaxed);
                gpu.in_flight.push((t, slot, req));
            }
            _ => {
                let _ = req.reply.send(None);
                gpu.free.push(slot);
                if !ok {
                    FAILED.store(true, Ordering::Relaxed);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_words_become_a_raw_tile() {
        let biomes = vec!["minecraft:plains".to_owned(), "minecraft:desert".to_owned()];
        let mut words = vec![0u32; SAMPLES * 2];
        for i in 0..SAMPLES {
            words[i * 2] = f32::NAN.to_bits();
            words[i * 2 + 1] = 0xFFFF;
        }
        words[0] = 70.5f32.to_bits();
        words[1] = 1;
        words[2] = 64.0f32.to_bits();
        words[3] = 0;
        let raw = raw_from_words(&words, &biomes);
        assert_eq!(raw.heights[0], 70.5);
        assert_eq!(raw.palette[raw.biomes[0] as usize], "minecraft:desert");
        assert_eq!(raw.palette[raw.biomes[1] as usize], "minecraft:plains");
        assert!(raw.heights[2].is_nan() && raw.biomes[2] == u8::MAX);
    }

    #[test]
    fn params_are_the_declared_size() {
        let program = mod_api::SurfaceProgram {
            words: vec![],
            surface_set: [0, 1],
            surface_root: 0,
            climate_set: [1, 2],
            climate_roots: [1; 6],
            clamp_y: [-64, 319],
            zoom_seed: -5,
            entries: vec![],
            biomes: vec![],
        };
        let (tx, _rx) = channel();
        let req = Request { key: (0, 0, 0), origin: [-8, 8], step: 16, band: true, reply: tx, program: 1 };
        assert_eq!(gen_params(&req, &program, 4096).len(), GEN_PARAMS_BYTES as usize);
    }
}
