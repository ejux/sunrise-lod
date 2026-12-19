//! Distant Sunrises native mod for Sunrise.
//!
//! Architecture (32³ octree renderer on Sunrise's general mod API, zero `[native.*]`):
//! - The server ingests loaded chunks (`ChunkSnapshot`) and distant ungenerated terrain
//!   (`DetachedChunkGenerator::sample_column_grid`) during `level_tick_post` under
//!   `host.server_has_time()` budgeting into 32³ octree sections (`octree`, `pipeline`), and
//!   persists them (`DHLOD003` / `.dhoct`, `storage`) on a background IO worker.
//! - `pipeline` greedy-meshes each section into packed quads (`mesh`) using the baked
//!   per-block models and face atlas (`bakery`) and hands them to the GPU arena.
//! - `network::octree_sync` streams sections to remote clients over one raw play channel.
//! - The client tracks camera, settings (`Options > Mods`), fog colors (`render_fog`) and
//!   F3 telemetry. GPU compute passes select visible LOD sections and build indirect
//!   commands, and GPU indirect draws render the quads from `gpu_arena`; shader packs use
//!   pack-linked pipelines.

pub mod api;
pub mod bakery;
pub mod bluemap;
pub mod bluemap_feed;
pub mod canopy;
pub mod tree_lod;
pub mod vegetation;
pub mod colors;
pub mod commands;
pub mod config;
pub mod dh_v2;
pub mod far_gen_gpu;
pub mod far_ring;
pub mod far_ring_gpu;
pub mod fill_trace;
pub mod frame_log;
pub mod gen_worker;
pub mod gpu_arena;
pub mod kept;
pub mod lod;
pub mod mesh;
mod mesh_queue;
pub mod network;
pub mod octree;
pub mod octree_ingest;
pub mod pipeline;
pub mod render_bridge;
pub mod resource_colors;
pub mod shader_pack;
pub mod stage3_camera;
pub mod storage;

use crate::api::{LodGenRequest, LodGenStep, LodSectionPos, LodWorldGenerator, ingest_gen_output};
use crate::colors::{
    block_color, classify_dh_material, is_skippable_for_lod, is_water_block, water_surface_color,
};
use crate::commands::DhKeybinds;
use crate::config::{DhConfig, MOD_ID};

/// Embedded `sunrise-mod.toml` — the single source of truth for `id`, `version`, `side`, and
/// `default_enabled` passed to `sunrise_game::BuiltInMod`.
pub const MANIFEST_TOML: &str = include_str!("../sunrise-mod.toml");

/// Entry point passed to `sunrise_game::BuiltInMod { hooks: distantsunrises::mod_hooks, .. }`.
pub fn mod_hooks() -> Box<dyn mod_api::Hooks> {
    hooks()
}
use crate::gen_worker::{GenOutcome, TreePass};
use crate::lod::{
    DimensionLodStore, LodColumn, SECTION_CELLS, SECTION_SIZE, SOURCE_DISTANT_SURFACE,
    SOURCE_LOADED_CHUNK, SectionPos, ZoomCone,
};
use crate::octree::MAX_OCTREE_DETAIL;
use crate::pipeline::DistantCoverage;
use crate::render_bridge::{DesiredCache, DhState, runtime, stats};
use mod_api::client::fog::FogType;
use mod_api::{
    self, BlockChangedEvent, ChunkLoadEvent, ChunkUnloadEvent, ClientBlockChangedEvent,
    ClientChunkLoadEvent, ClientChunkUnloadEvent, ClientHost, ClientLevelLoadEvent,
    ClientLevelUnloadEvent, ClientReloadHost, ClientSetupContext, ClientSetupEvent,
    ClientTickPreEvent, DebugEntry, DebugGroup, Heightmap, Hooks, Host, HostSide,
    LevelDimension, LevelHost, LevelLoadEvent, LevelTickPostEvent, LevelUnloadEvent,
    RegisterClientCommandsEvent, RegisterDebugEntriesEvent, Registrar, RegistrationContext,
    RenderFogEvent, ServerHost, ServerStartedEvent, ServerStoppedEvent, ServerStoppingEvent,
    SettingChangedEvent,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::RangeInclusive;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

/// Depth below the `WorldSurface` heightmap scanned per loaded chunk column to see through
/// foliage/water to the solid ocean/ground floor.
const LOADED_SCAN_BELOW: u32 = 24;
const LOADED_SCAN_ABOVE: u32 = 2;

/// Number of loaded chunks sampled per server tick when time remains.
const CHUNKS_PER_TICK: usize = 4;
/// Per-tick wall-time budget for custom `LodWorldGenerator` callbacks on the server thread.
const DISTANT_SAMPLE_BUDGET: std::time::Duration = std::time::Duration::from_millis(4);
/// Cooldown applied when built-in generation is disabled or no detached generator is available.
const DISTANT_SAMPLE_MAX_COOLDOWN: std::time::Duration = std::time::Duration::from_millis(250);

#[derive(Default)]
struct DistantHorizonsMod {
    keybinds: Mutex<DhKeybinds>,
}

#[mod_api::sunrise_mod]
impl Hooks for DistantHorizonsMod {
    fn register(&self, registrar: &mut dyn Registrar, _cx: &RegistrationContext) {
        DhConfig::register_settings(registrar);
        commands::register_key_mappings(registrar);
        network::octree_sync::register_payloads(registrar);
    }

    fn register_render_pipelines(
        &self,
        _context: &RegistrationContext,
        event: &mut mod_api::RegisterRenderPipelinesEvent<'_>,
    ) {
        render_bridge::register_pipelines(event);
    }

    fn prepare_render_buffers(
        &self,
        host: &dyn ClientHost,
        event: &mut mod_api::PrepareRenderBuffersEvent<'_>,
    ) {
        if !host.on(MOD_ID) {
            return;
        }
        let t0 = std::time::Instant::now();
        let camera = stage3_camera::CameraMatrices::from_camera(event.view.camera);
        frame_log::mark_frame(camera.position);
        render_bridge::begin_frame(camera.position);
        render_bridge::prepare_draws(
            host,
            &camera,
            event.view.improved_transparency,
            event.context,
        );
        frame_log::count_since(frame_log::Ctr::HookPrepUs, t0);
    }

    fn frame_graph_setup(
        &self,
        host: &dyn ClientHost,
        event: &mut mod_api::FrameGraphSetupEvent<'_>,
    ) {
        if !host.on(MOD_ID) {
            return;
        }
        let t0 = std::time::Instant::now();
        let camera = stage3_camera::CameraMatrices::from_camera(event.view.camera);
        render_bridge::setup_compute(host, &camera, event.view.improved_transparency, event.graph);
        frame_log::count_since(frame_log::Ctr::HookGraphUs, t0);
    }

    fn render_level_stage(
        &self,
        host: &dyn ClientHost,
        event: &mut mod_api::RenderLevelStageEvent<'_>,
    ) {
        if host.on(MOD_ID) {
            let t0 = std::time::Instant::now();
            render_bridge::draw_stage(event.stage, event.context);
            frame_log::count_since(frame_log::Ctr::HookStageUs, t0);
        }
    }

    fn submit_custom_geometry(
        &self,
        host: &dyn ClientHost,
        event: &mut mod_api::SubmitCustomGeometryEvent<'_>,
    ) {
        if !host.on(MOD_ID) {
            return;
        }
        let camera = stage3_camera::CameraMatrices::from_camera(event.view.camera);
        render_bridge::submit_pack_uniforms(host, &camera, event.draw);
    }

    fn client_setup(&self, host: &mut dyn ClientSetupContext, _event: &mut ClientSetupEvent) {
        *self.keybinds.lock().unwrap() = DhKeybinds::resolve(host);
        let _ = resource_colors::reload_from_resources(host);
    }

    fn client_resources_reloaded(
        &self,
        host: &dyn ClientReloadHost,
        _event: &mut mod_api::ClientResourcesReloadedEvent,
    ) {
        let _ = resource_colors::reload_from_resources(host);
        pipeline::invalidate_models();
        render_bridge::clear_quad_mesh();
        far_ring_gpu::forget_mesh();
    }

    fn client_player_logging_out(
        &self,
        host: &mut dyn ClientHost,
        _event: &mut mod_api::ClientPlayerLoggingOutEvent,
    ) {
        bluemap_feed::reset();
        let _ = render_bridge::clear_all_sections();
        render_bridge::drop_quad_mesh(host);
        far_ring_gpu::release(host);
        render_bridge::drop_ssao(host);
        network::octree_sync::client_reset();
        let is_remote = is_remote_client(host);
        if is_remote {
            pipeline::clear_all();
            pipeline::shutdown_and_join();
        }
        let mut st = runtime().inner.lock().unwrap();
        if is_remote {
            st.dimensions.clear();
        }
        st.clear_client_session_state();
    }

    fn register_client_commands(
        &self,
        _host: &mut dyn ClientHost,
        event: &mut RegisterClientCommandsEvent<'_>,
    ) {
        commands::register_client_commands(event.commands);
    }

    fn register_debug_entries(
        &self,
        _cx: &RegistrationContext,
        event: &mut RegisterDebugEntriesEvent<'_>,
    ) {
        event.entries.push(
            DebugEntry::text(
                format!("{MOD_ID}:status"),
                DebugGroup::ChunkGeneration,
                |_host, lines| {
                    let s = stats();
                    lines.push(format!(
                        "DH: sec={} drawn={} quads={} gen={} saved={}",
                        s.active_sections,
                        s.rendered_sections,
                        s.rendered_quads,
                        s.generated_columns,
                        s.saved_sections
                    ));
                },
            )
            .with_reduced_debug_info(true),
        );
    }

    fn setting_changed(&self, host: &dyn Host, _event: &mut SettingChangedEvent<'_>) {
        sync_client_config(host);
    }

    fn client_level_load(&self, host: &mut dyn ClientHost, event: &mut ClientLevelLoadEvent<'_>) {
        sync_client_config(host);
        {
            let mut st = runtime().inner.lock().unwrap();
            st.active_dimension = event.dimension.to_owned();
            st.client_loaded_chunks.clear();
            st.client_loaded_gen = st.client_loaded_gen.wrapping_add(1);
        }
        // Dev 2 loads the new dimension before unloading the old one; same-level respawns
        // fire neither hook. The old dimension's residency can be retired independently.
        pipeline::requeue_dimension(event.dimension);
    }

    fn client_level_unload(
        &self,
        host: &mut dyn ClientHost,
        event: &mut ClientLevelUnloadEvent<'_>,
    ) {
        bluemap_feed::reset();
        let is_remote = is_remote_client(host);
        if is_remote {
            let _ = render_bridge::clear_all_sections();
        } else {
            let _ = render_bridge::clear_dimension(event.dimension);
        }
        network::octree_sync::client_reset();
        if is_remote {
            pipeline::clear_all();
            pipeline::shutdown_and_join();
        } else {
            pipeline::forget_gpu_residency(event.dimension);
        }
        let mut st = runtime().inner.lock().unwrap();
        if is_remote {
            st.dimensions.clear();
            st.clear_client_session_state();
        } else {
            st.camera = None;
            st.has_camera = false;
            st.remote_requested.remove(event.dimension);
            st.client_loaded_chunks.clear();
            st.client_loaded_gen = st.client_loaded_gen.wrapping_add(1);
        }
    }

    fn client_chunk_load(&self, _host: &mut dyn ClientHost, event: &mut ClientChunkLoadEvent<'_>) {
        // Tracked even while the mod is off (unload is too), so enabling it mid-session sees
        // every loaded chunk.
        let rt = runtime();
        let mut st = rt.inner.lock().unwrap();
        st.client_loaded_chunks.insert(event.chunk);
        st.client_loaded_gen = st.client_loaded_gen.wrapping_add(1);
    }

    fn client_chunk_unload(
        &self,
        _host: &mut dyn ClientHost,
        event: &mut ClientChunkUnloadEvent<'_>,
    ) {
        let rt = runtime();
        let mut st = rt.inner.lock().unwrap();
        st.client_loaded_chunks.remove(&event.chunk);
        st.client_loaded_gen = st.client_loaded_gen.wrapping_add(1);
    }

    fn client_block_changed(&self, host: &dyn ClientHost, event: &mut ClientBlockChangedEvent<'_>) {
        if !host.on(MOD_ID) || event.predicted {
            return;
        }
        // Record chunk coordinate for future client-side ChunkSnapshot refresh (G1/#5233).
        let _ = (event.dimension, [event.pos.x >> 4, event.pos.z >> 4]);
    }

    fn client_tick_pre(&self, host: &mut dyn ClientHost, _event: &mut ClientTickPreEvent) {
        let t0 = std::time::Instant::now();
        client_tick_body(self, host);
        frame_log::count_since(frame_log::Ctr::HookTickUs, t0);
    }

    fn render_fog(&self, host: &dyn ClientHost, event: &mut RenderFogEvent<'_>) {
        if !host.on(MOD_ID) {
            return;
        }
        let rt = runtime();
        let Some(mut st) = rt.inner.try_lock() else {
            // Server holds the lock: keep last frame's fog colour and distance, and still
            // apply the vanilla-fog cut from the last known config.
            render_bridge::RENDER_LOCK_SKIPS.fetch_add(1, Ordering::Relaxed);
            if let Some((cfg, _)) = render_bridge::last_render_params()
                && cfg.enabled
                && cfg.disable_vanilla_fog
                && event.fog_type == FogType::Atmospheric
            {
                event.fog.environmental_start = 1e9;
                event.fog.environmental_end = 2e9;
                event.fog.render_distance_start = 1e9;
                event.fog.render_distance_end = 2e9;
            }
            return;
        };
        st.fog_color = event.fog.color;
        // Vanilla render distance in blocks (matches DH `MinecraftClientWrapper.getRenderDistance()` * 16).
        // Do NOT read `event.fog.render_distance_end`, which becomes `2e9` when Sunrise fog is disabled
        // and would push `clip_dist` to ~1e9 (discarding all DS chunks).
        let rd_chunks = host.graphics_options().render_distance.max(2);
        st.vanilla_far_blocks = (rd_chunks as f32) * 16.0;
        // Disable vanilla atmospheric environmental + render-distance fog so foreground chunks
        // are not hazed out at the vanilla border before Distant Sunrises draws far fog
        // (matches Sunrise `fog.rs:447-448`).
        // Underwater/lava/powder-snow fog stays vanilla-exact.
        if st.config.enabled
            && st.config.disable_vanilla_fog
            && event.fog_type == FogType::Atmospheric
        {
            event.fog.environmental_start = 1e9;
            event.fog.environmental_end = 2e9;
            event.fog.render_distance_start = 1e9;
            event.fog.render_distance_end = 2e9;
        }
    }

    fn server_started(&self, host: &mut dyn ServerHost, _event: &mut ServerStartedEvent) {
        let world_dir = host.world_dir();
        // `DS_CLEAR_DISK_CACHE=1`: start cold (benches), deleting this world's saved far terrain
        // before anything loads it. Only DS's own folder; the world's chunks are untouched.
        if std::env::var("DS_CLEAR_DISK_CACHE").is_ok_and(|v| v == "1")
            && let Some(dir) = world_dir.as_ref().map(|w| w.join("distant_sunrises"))
            && dir.is_dir()
        {
            match std::fs::remove_dir_all(&dir) {
                Ok(()) => log::info!("distantsunrises: cleared the disk cache {}", dir.display()),
                Err(e) => log::warn!("distantsunrises: could not clear {}: {e}", dir.display()),
            }
        }
        let rt = runtime();
        rt.gen_pool.shutdown_and_join();
        rt.gen_pool.ensure_started();
        let mut st = rt.inner.lock().unwrap();
        st.world_dir = world_dir;
        pipeline::install_sync_source();
    }

    fn server_stopping(&self, host: &mut dyn ServerHost, _event: &mut ServerStoppingEvent) {
        let world_dir = host.world_dir();
        let rt = runtime();
        rt.gen_pool.shutdown_and_join();
        rt.io.cancel_loads_and_advance_session();
        flush_dirty_sections(world_dir);
    }

    fn server_stopped(&self, _host: &mut dyn ServerHost, _event: &mut ServerStoppedEvent) {
        // In Dev 2, server_lifecycle/mod.rs:21-23, 38-47, 67-95 skips server_stopping on
        // failed init or an errored or panicked tick. A whole-world save failure can skip the
        // per-level close loop (server_lifecycle/mod.rs:239-289), and a per-level save.flush()
        // failure skips level_unload (world/levels.rs:2100-2134). server_stopped always fires
        // after server teardown.
        clear_closed_world_state();
    }

    fn level_load(&self, host: &mut dyn ServerHost, event: &mut LevelLoadEvent<'_>) {
        if let Some((min_y, height)) = host
            .level(event.dimension)
            .and_then(|level| level.height(host))
        {
            pipeline::set_y_bounds(event.dimension, (min_y, min_y + height));
        }
        let world_dir = host.world_dir();
        let rt = runtime();
        let mut st = rt.inner.lock().unwrap();
        if st.world_dir.is_none() {
            st.world_dir = world_dir;
        }
        st.dimensions.entry(event.dimension.to_owned()).or_default();
    }

    fn level_unload(&self, host: &mut dyn ServerHost, event: &mut LevelUnloadEvent<'_>) {
        let world_dir = host.world_dir();
        let rt = runtime();
        rt.gen_pool.reset_dimension(event.dimension);
        clear_legacy_backlog(Some(event.dimension));
        flush_dirty_sections(world_dir);
        pipeline::clear_dimension(event.dimension);
        {
            let mut st = rt.inner.lock().unwrap();
            rt.io.discard_dimension_load_replies(event.dimension);
            st.clear_dimension_server_state(event.dimension);
        }
    }

    fn chunk_load(&self, host: &mut dyn ServerHost, event: &mut ChunkLoadEvent<'_>) {
        if !host.on(MOD_ID) {
            return;
        }
        enqueue_chunk(event.dimension, event.chunk);
    }

    fn chunk_unload(&self, _host: &mut dyn ServerHost, event: &mut ChunkUnloadEvent<'_>) {
        // Tracked even while the mod is off: the held snapshot must not outlive the chunk.
        pipeline::forget_loaded_chunk(event.dimension, event.chunk);
    }

    fn block_changed(&self, _level: &dyn LevelHost, event: &mut BlockChangedEvent) {
        let chunk = [event.pos.x >> 4, event.pos.z >> 4];
        let dim_id = match &event.dimension {
            LevelDimension::Overworld => "minecraft:overworld",
            LevelDimension::Nether => "minecraft:the_nether",
            LevelDimension::End => "minecraft:the_end",
            LevelDimension::Custom(key) => key.id(),
        };
        enqueue_chunk(dim_id, chunk);
    }

    fn level_tick_post(&self, host: HostSide<'_>, event: &mut LevelTickPostEvent) {
        let HostSide::Server(host) = host else {
            return;
        };
        if !host.on(MOD_ID) || !host.server_has_time() {
            return;
        }
        let dim = event.level.dimension_id();
        tick_server_dimension(host, dim);
    }
}

fn is_remote_client(host: &dyn ClientHost) -> bool {
    host.client_session()
        .client_server()
        .is_some_and(|s| !s.integrated_local)
}

/// Client side of `octree_sync` on a remote server: send our config once, then ask for the
/// sections around the camera and adopt what comes back.
fn poll_remote_octree(host: &mut dyn ClientHost) {
    if !is_remote_client(host) || !host.has_channel(&network::octree_sync::octree_sync_channel_id())
    {
        return;
    }
    let (enabled, dim, camera) = {
        let st = runtime().inner.lock().unwrap();
        (
            st.config.enabled && st.has_camera,
            st.active_dimension.clone(),
            st.camera_pos,
        )
    };
    if !enabled {
        return;
    }
    network::octree_sync::client_send_config_once(host);
    pipeline::client_sync(
        host,
        &dim,
        camera,
        STORED_RADIUS_SECTIONS,
        SYNC_REQUESTS_PER_TICK,
    );
}

fn sync_client_config(host: &dyn Host) {
    let cfg = DhConfig::read_from_host(host);
    let rt = runtime();
    rt.enabled_flag.store(cfg.enabled, Ordering::Relaxed);
    rt.inner.lock().unwrap().config = cfg;
    rt.gen_pool.reconfigure(cfg.thread_preset);
}

fn enqueue_chunk(dimension: &str, chunk: [i32; 2]) {
    let rt = runtime();
    let mut st = rt.inner.lock().unwrap();
    let set = st
        .pending_chunk_set
        .entry(dimension.to_owned())
        .or_default();
    if set.insert(chunk) {
        st.pending_chunks
            .entry(dimension.to_owned())
            .or_default()
            .push_back(chunk);
        st.near_chunk_activity_at
            .insert(dimension.to_owned(), std::time::Instant::now());
    }
}

/// Radius in level-0 sections for remote octree sync.
const STORED_RADIUS_SECTIONS: i32 = 8;
/// Per-tick `.dhoct` disk probe/load queue budget so a reopened world reloads stored sections
/// quickly before distant generation runs.
const STORED_REQUESTS_PER_TICK: usize = 512;
const SYNC_REQUESTS_PER_TICK: usize = 16;
const SAVES_PER_TICK: usize = 32;

/// Selects the next unexhausted `(dimension, target_key, center)` from sorted `targets`
/// starting at `*cursor`, advancing `*cursor` past it. When `open == 0`, returns `None`
/// without advancing `*cursor`.
fn pick_disk_reload_target(
    targets: &[(String, u128, [f64; 3])],
    open: usize,
    cursor: &mut usize,
    is_exhausted: impl Fn(&str, u128, [f64; 3]) -> bool,
) -> Option<(String, u128, [f64; 3])> {
    let n = targets.len();
    if n == 0 {
        *cursor = 0;
        return None;
    }
    if open == 0 {
        return None;
    }
    let start = *cursor % n;
    for offset in 0..n {
        let idx = (start + offset) % n;
        let (dim, key, pos) = &targets[idx];
        if is_exhausted(dim, *key, *pos) {
            continue;
        }
        *cursor = (idx + 1) % n;
        return Some((dim.clone(), *key, *pos));
    }
    None
}

fn tick_server_dimension(host: &mut dyn ServerHost, dim: &str) {
    let rt = runtime();
    let world_dir = host.world_dir();
    fill_trace::record_server_tick();
    LEGACY_SPENT_NS.store(0, Ordering::Relaxed);
    frame_log::gauge(
        frame_log::Gauge::GenInFlight,
        rt.gen_pool.pool_status().0 as u64,
    );
    frame_log::gauge(
        frame_log::Gauge::GenWorkers,
        rt.gen_pool.worker_count() as u64,
    );
    legacy_ram_gauges();
    evict_legacy_out_of_range(host, dim);
    far_ring::provide_source(
        dim,
        world_dir.as_deref(),
        host.level(dim).and_then(|l| l.seed(host)),
        || host.level(dim).and_then(|l| l.detached_generator(host)),
        &|name| host.block_key(name),
        &|key| host.block_state_default(key),
    );
    frame_log::count(frame_log::Ctr::ServerTicks, 1);
    let mut lap = std::time::Instant::now();
    let mut phase = |i: usize| {
        let now = std::time::Instant::now();
        fill_trace::record_server_phase(i, now - lap);
        lap = now;
    };

    // 1. Sample a small batch of newly loaded / modified chunks via `ChunkSnapshot`.
    let chunks_to_sample: Vec<[i32; 2]> = {
        let mut st = rt.inner.lock().unwrap();
        if st.world_dir.is_none() && world_dir.is_some() {
            st.world_dir = world_dir.clone();
        }
        let mut batch = Vec::with_capacity(CHUNKS_PER_TICK);
        let st_ref = &mut *st;
        if let Some(queue) = st_ref.pending_chunks.get_mut(dim) {
            let mut set = st_ref.pending_chunk_set.get_mut(dim);
            for _ in 0..CHUNKS_PER_TICK {
                let Some(c) = queue.pop_front() else {
                    break;
                };
                if let Some(ref mut s) = set {
                    s.remove(&c);
                }
                batch.push(c);
            }
        }
        batch
    };

    let mut dirty_sections: HashSet<SectionPos> = HashSet::new();
    if !chunks_to_sample.is_empty() {
        sample_loaded_chunks(host, dim, &chunks_to_sample, &mut dirty_sections);
    }
    phase(0);

    // 1b. Drain completed off-thread distant terrain generation results (fast O(1) ingest).
    drain_gen_results(host, dim, &mut dirty_sections);
    phase(1);

    // 2. Octree persistence: adopt finished `.dhoct` loads and probe stored sections across the
    //    configured render distance BEFORE distant generation runs, so a reopened world reloads
    //    saved `.dhoct` regions instead of regenerating them.
    let (distant_on, cam, cfg, active_dim, rr_cursor, near_loading, save_root) = {
        let st = rt.inner.lock().unwrap();
        let pending_len = st.pending_chunks.get(dim).map_or(0, VecDeque::len);
        let near_loading = pending_len >= 4
            || (pending_len > 0
                && st
                    .near_chunk_activity_at
                    .get(dim)
                    .is_some_and(|t| t.elapsed() < HELD_SAMPLE_STEP));
        (
            st.config.enabled && st.config.distant_generation,
            if st.has_camera {
                Some(st.camera_pos)
            } else {
                None
            },
            st.config,
            st.active_dimension.clone(),
            st.server_player_round_robin.get(dim).copied().unwrap_or(0),
            near_loading,
            st.world_dir.clone(),
        )
    };
    rt.gen_pool.set_near_loading(near_loading);

    let players: Vec<_> = host
        .players()
        .server_players()
        .into_iter()
        .filter_map(|p| {
            let pos = p.body(host)?.entity().position(host)?;
            Some((p, pos))
        })
        .collect();
    pipeline::set_player_positions(
        players
            .iter()
            .map(|&(p, pos)| (p, (pos[0] as i32, pos[2] as i32)))
            .collect(),
    );
    let mut reload_targets = Vec::new();
    let mut reload = None;
    let budget = STORED_REQUESTS_PER_TICK.saturating_sub(rt.io.pending_octree_loads_len());
    if cfg.enabled {
        reload_targets.extend(players.iter().filter_map(|&(p, pos)| {
            let d = p.dimension(host)?;
            Some((d.as_str().to_owned(), p.uuid(), pos))
        }));
        if reload_targets.is_empty()
            && let Some(center) = cam
        {
            reload_targets.push((active_dim.clone(), 0, center));
        }
        reload_targets.sort_unstable_by(|a, b| (&a.0, a.1).cmp(&(&b.0, b.1)));

        let mut guard = rt.inner.lock().unwrap();
        let st = &mut *guard;
        st.desired_cache.retain(|(d, key), _| {
            d != dim
                || (*key == 0 && cam.is_some() && dim == active_dim)
                || reload_targets
                    .iter()
                    .any(|(td, tk, _)| td == dim && tk == key)
        });
        if save_root.is_some() {
            let caches = &st.desired_cache;
            let vanilla_rd = st.vanilla_render_distance_chunks.max(0) as u32;
            let active_zoom = active_camera_zoom(st);
            let active_dim_ref = st.active_dimension.as_str();
            let chosen = pick_disk_reload_target(
                &reload_targets,
                budget,
                &mut st.disk_reload_cursor,
                |d, key, pos| {
                    let zoom = (d == active_dim_ref).then_some(active_zoom).flatten();
                    caches.get(&(d.to_owned(), key)).is_some_and(|c| {
                        c.octree_disk_cursor >= c.list.len()
                            && desired_cache_matches(c, pos, cfg, vanilla_rd, zoom)
                    })
                },
            );
            if let Some((target_dim, target_key, center)) = chosen {
                let key = (target_dim, target_key);
                let (cache, recentered) =
                    ensure_desired_cache_tracked(st, key.clone(), center, cfg);
                if recentered {
                    drop_stale_jobs(&rt.gen_pool, &key.0, key.1, center, cfg);
                }
                reload = Some((key, Arc::clone(&cache.list), cache.octree_disk_cursor));
            }
        }
    }
    phase(2);
    if let Some(ref dir) = save_root {
        pipeline::adopt_loaded(host, &rt.io);
        if let Some((key, list, mut cursor)) = reload {
            pipeline::request_stored_sections_for_leaves(
                &rt.io,
                dir,
                &key.0,
                &list,
                &mut cursor,
                budget,
            );
            let mut st = rt.inner.lock().unwrap();
            if let Some(cache) = st.desired_cache.get_mut(&key)
                && Arc::ptr_eq(&cache.list, &list)
            {
                cache.octree_disk_cursor = cache.octree_disk_cursor.max(cursor);
            }
        }
    }

    phase(3);
    // 3. If time remains and distant generation is on, sample distant terrain around connected
    //    players in `dim` (round-robin, supporting dedicated & LAN servers) or the local camera.
    let has_time = !distant_on || host.server_has_time();
    frame_log::gauge(
        frame_log::Gauge::ThrottlePct,
        u64::from(gen_worker::update_throttle(host.server_has_time())),
    );
    if distant_on && !has_time {
        frame_log::count(frame_log::Ctr::DistantNoTime, 1);
    }
    if distant_on && has_time {
        let dim_id = mod_api::Identifier::parse(dim).ok();
        let player_centers: Vec<(u128, [f64; 3])> = players
            .iter()
            .filter(|&&(p, _)| dim_id.is_some() && p.dimension(host) == dim_id)
            .map(|&(p, pos)| (p.uuid(), pos))
            .collect();
        if !player_centers.is_empty() {
            let n = player_centers.len();
            for offset in 0..n {
                let idx = (rr_cursor + offset) % n;
                let (player_key, center) = player_centers[idx];
                match sample_distant_sections(host, dim, player_key, center, cfg, near_loading) {
                    SampleOutcome::Cooldown => break,
                    SampleOutcome::Sampled => {
                        let mut st = rt.inner.lock().unwrap();
                        st.server_player_round_robin
                            .insert(dim.to_owned(), (idx + 1) % n);
                        break;
                    }
                    SampleOutcome::Exhausted => {
                        let mut st = rt.inner.lock().unwrap();
                        st.server_player_round_robin
                            .insert(dim.to_owned(), (idx + 1) % n);
                    }
                }
            }
        } else if dim == active_dim
            && let Some(center) = cam
        {
            let _ = sample_distant_sections(host, dim, 0, center, cfg, near_loading);
        }
    }

    // Legacy column chunks left over from earlier ticks, within what's left of this tick's budget.
    ingest_chunk_snapshots(host, dim, Vec::new(), &mut dirty_sections);
    phase(4);
    // 4. Propagate dirty sections up the quadtree of the column store, flush octree saves,
    //    and serve connected clients.
    if !dirty_sections.is_empty() {
        let mut st = rt.inner.lock().unwrap();
        let store = st.dimensions.entry(dim.to_owned()).or_default();
        let mut far = Vec::new();
        for &pos in &dirty_sections {
            far.push(pos);
            far.extend(store.propagate_up(pos));
        }
        drop(st);
        far_ring::note_lod_sections(dim, &far);
    }
    phase(5);
    if let Some(ref dir) = save_root {
        let _ = pipeline::flush_saves(&rt.io, dir, SAVES_PER_TICK);
    }
    phase(6);
    if dim == "minecraft:overworld" && host.server_is_published() {
        network::octree_sync::server_tick(host);
    }
    phase(7);
}

fn read_loaded_or_saved_chunk(
    host: &dyn ServerHost,
    level: mod_api::LevelRef,
    pos: [i32; 2],
    saved_reader: &mut Option<Option<mod_api::SavedChunkReader>>,
) -> (
    Option<(mod_api::ChunkSnapshot, pipeline::SnapshotSource)>,
    Option<(&'static str, String)>,
) {
    if let Some(snap) = level.chunk_ref(host, pos).and_then(|c| c.snapshot(host)) {
        return (Some((snap, pipeline::SnapshotSource::Loaded)), None);
    }
    let Some(reader) = saved_reader
        .get_or_insert_with(|| level.saved_chunk_reader(host))
        .as_ref()
    else {
        return (None, None);
    };
    match reader.read(pos) {
        Ok(Some(snap)) => (Some((snap, pipeline::SnapshotSource::Saved)), None),
        Ok(None) => (None, None),
        Err(err) => {
            let cause = match &err {
                mod_api::SavedChunkError::Unavailable => "Unavailable",
                mod_api::SavedChunkError::InvalidPos => "InvalidPos",
                mod_api::SavedChunkError::Io(_) => "Io",
                _ => "Other",
            };
            (None, Some((cause, format!("chunk={pos:?} err={err}"))))
        }
    }
}

fn sample_loaded_chunks(
    host: &dyn ServerHost,
    dim: &str,
    chunks: &[[i32; 2]],
    dirty_sections: &mut HashSet<SectionPos>,
) {
    let Some(level) = host.level(dim) else {
        return;
    };

    let mut saved_reader: Option<Option<mod_api::SavedChunkReader>> = None;
    let mut snapshots = Vec::with_capacity(chunks.len());
    for &pos in chunks {
        let read_at = std::time::Instant::now();
        let (entry, read_err) = read_loaded_or_saved_chunk(host, level, pos, &mut saved_reader);
        fill_trace::record_server_phase(8, read_at.elapsed());
        if let Some((cause, detail)) = read_err {
            render_bridge::report_warning(
                "saved_chunk_reader.read",
                cause,
                format_args!("{detail}"),
            );
        }
        if let Some((snapshot, source)) = entry {
            let octree_at = std::time::Instant::now();
            pipeline::ingest_chunk(host, dim, pos, &snapshot, source);
            fill_trace::record_server_phase(9, octree_at.elapsed());
            snapshots.push((pos, Some(snapshot)));
        } else {
            snapshots.push((pos, None));
        }
    }
    let legacy_at = std::time::Instant::now();
    ingest_chunk_snapshots(host, dim, snapshots, dirty_sections);
    fill_trace::record_server_phase(10, legacy_at.elapsed());
}

/// Legacy column ingest time per dimension per server tick. Chunks past it wait in
/// `LEGACY_BACKLOG` for the next tick (docs/ds-stutter.md: this scan held `rt.inner` for up to
/// 42 ms in one go, and the render thread takes that lock every frame).
/// Legacy ingest budget per server tick (µs), set by the CPU profile (`thread_preset`).
static LEGACY_INGEST_BUDGET_US: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(4_000);

/// Applies the budgets of a [`config::CpuProfile`]; the pools read their own counts.
pub(crate) fn apply_cpu_profile(profile: config::CpuProfile) {
    LEGACY_INGEST_BUDGET_US.store(profile.ingest_budget.as_micros() as u64, Ordering::Relaxed);
    render_bridge::set_upload_budget(profile.upload_budget);
    pipeline::set_wanted_mesh_threads(profile.mesh_threads);
}
/// Longest single `rt.inner` hold during legacy ingest; the lock is released between batches.
const LEGACY_INGEST_HOLD: std::time::Duration = std::time::Duration::from_millis(1);
/// Backlog length past which the per-tick budget no longer applies, so the backlog (which keeps
/// chunk sections alive) can't grow without bound. Batches still release the lock.
const LEGACY_BACKLOG_MAX: usize = 512;

type LegacyItem = ([i32; 2], mod_api::ChunkSnapshot);
/// Chunk snapshots waiting for legacy column ingest, per dimension (server thread).
static LEGACY_BACKLOG: Mutex<std::collections::BTreeMap<String, VecDeque<LegacyItem>>> =
    Mutex::new(std::collections::BTreeMap::new());
/// Legacy ingest time spent in the current `tick_server_dimension` call.
static LEGACY_SPENT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn clear_legacy_backlog(dim: Option<&str>) {
    let mut backlog = LEGACY_BACKLOG.lock().unwrap_or_else(|e| e.into_inner());
    match dim {
        Some(dim) => {
            backlog.remove(dim);
        }
        None => backlog.clear(),
    }
    frame_log::legacy_backlog(backlog.values().map(|q| q.len() as u64).sum());
}

/// Converts chunk snapshots (live G1 or saved G3) into LOD columns with one solid span and optional
/// fluid. New snapshots join the dimension's backlog; the backlog is ingested oldest first within
/// `LEGACY_INGEST_BUDGET` per tick, taking `rt.inner` per batch of at most `LEGACY_INGEST_HOLD`.
/// Call with an empty `snapshots` to only work the backlog down.
fn ingest_chunk_snapshots(
    host: &dyn ServerHost,
    dim: &str,
    snapshots: Vec<([i32; 2], Option<mod_api::ChunkSnapshot>)>,
    dirty_sections: &mut HashSet<SectionPos>,
) {
    let budget_ns = LEGACY_INGEST_BUDGET_US
        .load(Ordering::Relaxed)
        .saturating_mul(1000);
    let mut backlog = LEGACY_BACKLOG.lock().unwrap_or_else(|e| e.into_inner());
    let queue = backlog.entry(dim.to_owned()).or_default();
    frame_log::chunks_available(
        snapshots
            .iter()
            .filter(|(_, s)| s.is_some())
            .map(|(pos, _)| *pos),
        frame_log::Source::Vanilla,
    );
    queue.extend(
        snapshots
            .into_iter()
            .filter_map(|(pos, snap)| snap.map(|s| (pos, s))),
    );
    let may_go_on = |queue: &VecDeque<LegacyItem>, batch: std::time::Duration| {
        !queue.is_empty()
            && (LEGACY_SPENT_NS.load(Ordering::Relaxed) + batch.as_nanos() as u64 <= budget_ns
                || queue.len() > LEGACY_BACKLOG_MAX)
    };
    let rt = runtime();
    while may_go_on(queue, std::time::Duration::ZERO) {
        let batch_at = std::time::Instant::now();
        {
            let mut st = rt.inner.lock().unwrap();
            let store = st.dimensions.entry(dim.to_owned()).or_default();
            while let Some((pos, snap)) = queue.pop_front() {
                ingest_chunk_snapshots_into(host, store, &[(pos, Some(snap))], dirty_sections);
                if batch_at.elapsed() >= LEGACY_INGEST_HOLD || !may_go_on(queue, batch_at.elapsed())
                {
                    break;
                }
            }
        }
        let spent = u64::try_from(batch_at.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let before = LEGACY_SPENT_NS.fetch_add(spent, Ordering::Relaxed);
        frame_log::count(frame_log::Ctr::LegacySpentUs, spent / 1000);
        if before + spent > budget_ns {
            frame_log::count(frame_log::Ctr::LegacyOverCap, 1);
        }
    }
    if queue.is_empty() {
        backlog.remove(dim);
    }
    frame_log::legacy_backlog(backlog.values().map(|q| q.len() as u64).sum());
}

fn ingest_chunk_snapshots_into(
    host: &dyn ServerHost,
    store: &mut lod::DimensionLodStore,
    snapshots: &[([i32; 2], Option<mod_api::ChunkSnapshot>)],
    dirty_sections: &mut HashSet<SectionPos>,
) {
    let mut block_id_cache: HashMap<mod_api::BlockState, &str> = HashMap::new();

    for ([cx, cz], snap_opt) in snapshots {
        let Some(snap) = snap_opt else {
            continue;
        };
        let bx0 = cx << 4;
        let bz0 = cz << 4;

        for lz in 0..16u8 {
            for lx in 0..16u8 {
                let Some(base_y) = snap.heightmap(Heightmap::WorldSurface, lx, lz) else {
                    continue;
                };
                let bx = bx0 + i32::from(lx);
                let bz = bz0 + i32::from(lz);
                let ocean_y = snap
                    .heightmap(Heightmap::OceanFloor, lx, lz)
                    .unwrap_or(base_y);
                let y_min = (base_y - (LOADED_SCAN_BELOW as i32) + 1)
                    .min(ocean_y - 2)
                    .max(snap.min_y());
                let y_max = base_y + (LOADED_SCAN_ABOVE as i32);

                let mut fluid_top: Option<i32> = None;
                let mut primary_span: Option<(i32, i32, &str)> = None;
                let mut in_solid_span = false;

                // Keep scanning after the first solid span to find the highest fluid block.
                for y in (y_min..=y_max).rev() {
                    let block_id = match snap.block_state(lx, y, lz) {
                        Some(state) => *block_id_cache
                            .entry(state)
                            .or_insert_with(|| state.block().id(host).unwrap_or("minecraft:stone")),
                        None => "minecraft:air",
                    };
                    if is_water_block(block_id) {
                        in_solid_span = false;
                        if fluid_top.is_none() {
                            fluid_top = Some(y);
                        }
                        continue;
                    }
                    if is_skippable_for_lod(block_id) {
                        in_solid_span = false;
                        continue;
                    }
                    match &mut primary_span {
                        Some(span) if in_solid_span => span.1 = y,
                        Some(_) => {}
                        None => {
                            primary_span = Some((y, y, block_id));
                            in_solid_span = true;
                        }
                    }
                }

                let (top_y, primary_bot_y, block_id) = match primary_span {
                    Some((ty, by, id)) => (ty, (by - 1).min(ty - 8), id),
                    None => match fluid_top {
                        Some(fy) => (fy - 4, fy - 12, "minecraft:sand"),
                        None => continue,
                    },
                };

                let biome_id = snap
                    .biome(lx, top_y, lz)
                    .map(|k| k.identifier().as_str())
                    .unwrap_or("minecraft:plains");
                let fluid_biome_id = fluid_top
                    .and_then(|fy| snap.biome(lx, fy, lz))
                    .map(|k| k.identifier().as_str())
                    .unwrap_or(biome_id);
                let solid_rgb = block_color(block_id, biome_id, 0);
                let fluid_rgb = water_surface_color(fluid_biome_id, 0);
                let (solid_sky, solid_blk) = if snap.has_light() {
                    snap.light(lx, top_y + 1, lz).unwrap_or((15, 0))
                } else {
                    let sky = match fluid_top {
                        Some(fy) if fy > top_y => 15u8.saturating_sub((fy - top_y).min(15) as u8),
                        _ => 15,
                    };
                    (sky, 0)
                };
                let (fluid_sky, fluid_blk) = match fluid_top {
                    Some(fy) if snap.has_light() => snap.light(lx, fy + 1, lz).unwrap_or((15, 0)),
                    _ => (15, 0),
                };
                let lod_col = LodColumn::from_solid_and_fluid(
                    top_y,
                    primary_bot_y,
                    solid_rgb,
                    fluid_top,
                    fluid_rgb,
                    solid_sky,
                    solid_blk,
                    SOURCE_LOADED_CHUNK,
                )
                .with_fluid_light(fluid_sky, fluid_blk)
                .with_material(classify_dh_material(block_id));

                let sec_pos = SectionPos::from_block(0, bx, bz);
                let (cell_x, cell_z) = sec_pos.local_cell(bx, bz);
                let sec = store.get_or_create_mut(sec_pos);
                if sec.set_cell(cell_x, cell_z, lod_col) {
                    dirty_sections.insert(sec_pos);
                }
            }
        }
    }
}

enum SampleOutcome {
    /// Dimension cooldown has not elapsed yet; do not advance round-robin.
    Cooldown,
    /// Player's desired-section list has no unsampled sections left; try the next player.
    Exhausted,
    /// Ran at least one sampling batch (or hit a rate-limited terminal path); advance round-robin.
    Sampled,
}

/// Minimum interval between distant-generation dispatches while vanilla near terrain is actively
/// loading so far generation steps behind near chunks.
const HELD_SAMPLE_STEP: std::time::Duration = std::time::Duration::from_millis(500);

fn active_camera_zoom(st: &DhState) -> Option<ZoomCone> {
    st.camera
        .and_then(|c| ZoomCone::from_camera(c.yaw, c.fov_degrees))
}

/// Matches DH `QuadTree.setCenterBlockPos` (`FullDataSourceV2.WIDTH = 64` blocks Manhattan
/// distance), plus config, vanilla render-distance, or zoom-cone changes.
fn desired_cache_matches(
    cache: &DesiredCache,
    cam: [f64; 3],
    cfg: DhConfig,
    vanilla_rd_chunks: u32,
    zoom: Option<ZoomCone>,
) -> bool {
    let cx = cam[0].floor() as i32;
    let cz = cam[2].floor() as i32;
    cache.config == cfg
        && cache.vanilla_rd_chunks == vanilla_rd_chunks
        && cache.zoom == zoom
        && cache.center[0]
            .abs_diff(cx)
            .saturating_add(cache.center[1].abs_diff(cz))
            < SECTION_SIZE as u32
}

/// Rebuilds the desired leaves when config, vanilla render distance, zoom cone, or movement of at
/// least `SECTION_SIZE` (64) blocks Manhattan distance occurs (matching DH
/// `QuadTree.setCenterBlockPos` threshold `FullDataSourceV2.WIDTH`), carrying forward the previous
/// `split` set for 5% (`20/19`) hysteresis so tiles near ring boundaries do not flicker.
/// After a recenter: drop this player's waiting jobs, and running ones now out of range. Running
/// jobs hold pool capacity too: after a /tp, ~80 old-spot jobs finished (and were thrown away)
/// before the new spot got any, ~2 s.
fn drop_stale_jobs(
    pool: &gen_worker::GenWorkerPool,
    dim: &str,
    player_key: u128,
    cam: [f64; 3],
    cfg: DhConfig,
) {
    pool.drop_queued_for_player(dim, player_key);
    pool.drop_in_flight_outside(
        dim,
        [cam[0], cam[2]],
        f64::from(cfg.render_distance_blocks()) + 128.0,
    );
}

#[cfg(test)]
fn ensure_desired_cache(
    st: &mut DhState,
    cache_key: (String, u128),
    cam: [f64; 3],
    cfg: DhConfig,
) -> &mut DesiredCache {
    ensure_desired_cache_tracked(st, cache_key, cam, cfg).0
}

/// Same as [`ensure_desired_cache`], also returning whether an existing cache was replaced.
fn ensure_desired_cache_tracked(
    st: &mut DhState,
    cache_key: (String, u128),
    cam: [f64; 3],
    cfg: DhConfig,
) -> (&mut DesiredCache, bool) {
    let vanilla_rd = st.vanilla_render_distance_chunks.max(0) as u32;
    let zoom = (cache_key.0 == st.active_dimension)
        .then(|| active_camera_zoom(st))
        .flatten();
    let build = |prev_splits: &HashSet<SectionPos>, initial: bool| {
        let started = std::time::Instant::now();
        let plan = DimensionLodStore::plan_desired_sections(
            cam[0],
            cam[2],
            cfg,
            vanilla_rd,
            prev_splits,
            zoom,
        );
        fill_trace::record_rebuild(started.elapsed(), plan.leaves.len(), initial);
        DesiredCache {
            center: [cam[0].floor() as i32, cam[2].floor() as i32],
            config: cfg,
            vanilla_rd_chunks: vanilla_rd,
            zoom,
            split: plan.split,
            list: DimensionLodStore::with_previews(&plan.leaves, cam[0], cam[2], vanilla_rd).into(),
            disk_cursor: 0,
            octree_disk_cursor: 0,
            sample_cursor: 0,
            coarse: Default::default(),
        }
    };
    let mut recentered = false;
    let cache = st
        .desired_cache
        .entry(cache_key)
        .and_modify(|cache| {
            if !desired_cache_matches(cache, cam, cfg, vanilla_rd, zoom) {
                *cache = build(&cache.split, false);
                recentered = true;
            }
        })
        .or_insert_with(|| build(&HashSet::new(), true));
    (cache, recentered)
}

enum DistantTarget {
    Custom(Arc<dyn LodWorldGenerator>),
    Builtin(Vec<(usize, usize)>),
}

/// Choose the generator before checking the store it serves. Built-in detail 0..=4 jobs check
/// octree (`.dhoct`) coverage first so a reopened world never regenerates sections loaded from
/// `.dhoct` even when the legacy column store is empty.
#[cfg(test)]
fn pick_distant_target<C: octree_ingest::CoverageSource>(
    cache: &mut DesiredCache,
    legacy: &DimensionLodStore,
    custom: Option<(&Arc<dyn LodWorldGenerator>, RangeInclusive<u8>)>,
    in_flight: &HashSet<SectionPos>,
    octree: Option<&C>,
) -> Option<(SectionPos, DistantTarget)> {
    pick_distant_target_within(cache, legacy, custom, in_flight, octree, usize::MAX)
}

/// True when `pos` or any of its coarser ancestors is present in `set`, so a pending coarser
/// `.dhoct` disk load also holds back finer leaves under it until the ancestor arrives.
fn has_self_or_ancestor(pos: SectionPos, set: &HashSet<SectionPos>) -> bool {
    let mut cur = Some(pos);
    while let Some(p) = cur {
        if set.contains(&p) {
            return true;
        }
        cur = p.parent();
    }
    false
}

fn pick_distant_target_within<C: octree_ingest::CoverageSource>(
    cache: &mut DesiredCache,
    legacy: &DimensionLodStore,
    custom: Option<(&Arc<dyn LodWorldGenerator>, RangeInclusive<u8>)>,
    in_flight: &HashSet<SectionPos>,
    octree: Option<&C>,
    disk_probed_limit: usize,
) -> Option<(SectionPos, DistantTarget)> {
    let started = std::time::Instant::now();
    let (mut covered, mut skipped) = (0u64, 0u64);
    let picked = pick_distant_target_scan(
        cache,
        legacy,
        custom,
        in_flight,
        octree,
        disk_probed_limit,
        &mut covered,
        &mut skipped,
    );
    fill_trace::record_scan(covered, skipped, started.elapsed());
    picked
}

/// What a desired leaf still needs generated, or `None` when it is covered.
fn leaf_target<C: octree_ingest::CoverageSource>(
    pos: SectionPos,
    legacy: &DimensionLodStore,
    custom: &Option<(&Arc<dyn LodWorldGenerator>, RangeInclusive<u8>)>,
    octree: Option<&C>,
) -> Option<DistantTarget> {
    let custom = custom
        .as_ref()
        .filter(|(_, range)| range.contains(&pos.detail));
    let cells = (0..SECTION_SIZE).flat_map(|z| (0..SECTION_SIZE).map(move |x| (x, z)));
    if custom.is_none() && (0..=MAX_OCTREE_DETAIL).contains(&pos.detail) {
        let missing = match octree {
            Some(store) => store.coarse_cells_needed(pos),
            None => cells.collect(),
        };
        if !missing.is_empty() {
            return Some(DistantTarget::Builtin(missing));
        }
    } else if !legacy.legacy_terminal_targets.contains(&pos) {
        let section = legacy.sections.get(&pos);
        if !section.is_some_and(|s| s.populated as usize == SECTION_CELLS) {
            if let Some((generator, _)) = custom {
                return Some(DistantTarget::Custom(Arc::clone(generator)));
            }
            let missing = cells
                .filter(|&(x, z)| section.is_none_or(|s| s.get(x, z).is_empty()))
                .collect();
            return Some(DistantTarget::Builtin(missing));
        }
    }
    None
}

/// The scan of [`pick_distant_target_within`], counting covered leaves it examined (`covered`)
/// and those the sample cursor stepped over (`skipped`) for [`fill_trace`].
#[allow(clippy::too_many_arguments)]
fn pick_distant_target_scan<C: octree_ingest::CoverageSource>(
    cache: &mut DesiredCache,
    legacy: &DimensionLodStore,
    custom: Option<(&Arc<dyn LodWorldGenerator>, RangeInclusive<u8>)>,
    in_flight: &HashSet<SectionPos>,
    octree: Option<&C>,
    disk_probed_limit: usize,
    covered: &mut u64,
    skipped: &mut u64,
) -> Option<(SectionPos, DistantTarget)> {
    let limit = cache.list.len().min(disk_probed_limit);
    // d5/d6 leaves reload from `.dhreg` on their own cursor (`next_legacy_disk_load`): one it
    // hasn't reached yet may be on disk, so don't generate it yet.
    let legacy_limit = if disk_probed_limit == usize::MAX {
        usize::MAX
    } else {
        cache.disk_cursor
    };
    let unprobed_legacy =
        |scan: usize, pos: SectionPos| pos.detail > MAX_OCTREE_DETAIL && scan >= legacy_limit;
    if cache.coarse.skip_detail0 {
        // Detail-0 generation is paused this tick: scan the coarse-only index instead
        // (docs/ds-fill-recon.md, fix 4). Same order and coverage rules as below.
        let index = cache.coarse.index(&cache.list);
        for i in cache.coarse.cursor..index.len() {
            let scan = index[i] as usize;
            if scan >= limit {
                break;
            }
            let pos = cache.list[scan];
            if has_self_or_ancestor(pos, in_flight) || unprobed_legacy(scan, pos) {
                continue;
            }
            if let Some(target) = leaf_target(pos, legacy, &custom, octree) {
                return Some((pos, target));
            }
            *covered += 1;
            if i == cache.coarse.cursor {
                cache.coarse.cursor += 1;
            }
        }
        return None;
    }
    for scan in cache.sample_cursor..limit {
        let pos = cache.list[scan];
        if has_self_or_ancestor(pos, in_flight) || unprobed_legacy(scan, pos) {
            continue;
        }
        if let Some(target) = leaf_target(pos, legacy, &custom, octree) {
            return Some((pos, target));
        }
        *covered += 1;
        if scan == cache.sample_cursor {
            cache.sample_cursor += 1;
            *skipped += 1;
        }
    }
    frame_log::count(
        if limit < cache.list.len() {
            frame_log::Ctr::PickGatedByDisk
        } else {
            frame_log::Ctr::PickExhausted
        },
        1,
    );
    None
}

/// Select the next unchecked `.dhreg` row. Built-in D1–D4 uses the separate octree reload path.
fn next_legacy_disk_load(
    cache: &mut DesiredCache,
    store: &mut DimensionLodStore,
    custom_range: Option<&RangeInclusive<u8>>,
) -> Option<SectionPos> {
    while let Some(&pos) = cache.list.get(cache.disk_cursor) {
        cache.disk_cursor += 1;
        if (!(1..=MAX_OCTREE_DETAIL).contains(&pos.detail)
            || custom_range.is_some_and(|range| range.contains(&pos.detail)))
            && store.disk_checked.insert(pos)
        {
            return Some(pos);
        }
    }
    None
}

/// A concurrent registration rewinds the cursors; do not advance them with stale eligibility.
#[track_caller]
fn lock_current_world_generator(
    state: &frame_log::TimedMutex<DhState>,
    epoch: u64,
) -> Option<frame_log::TimedGuard<'_, DhState>> {
    let st = state.lock().unwrap();
    (st.world_generator_epoch == epoch).then_some(st)
}

/// Advances unthrottled column-store load checks and, once this dimension's cooldown has
/// elapsed, runs distant-sampling batches up to `DISTANT_SAMPLE_BUDGET` (4 ms/tick).
fn sample_distant_sections(
    host: &dyn ServerHost,
    dim: &str,
    player_key: u128,
    cam: [f64; 3],
    cfg: DhConfig,
    near_loading: bool,
) -> SampleOutcome {
    let rt = runtime();
    let cache_key = (dim.to_owned(), player_key);
    let (custom_gen, epoch, vanilla_rd) = {
        let st = rt.inner.lock().unwrap();
        (
            st.world_generators.get(dim).cloned(),
            st.world_generator_epoch,
            st.vanilla_render_distance_chunks,
        )
    };
    // The detail range is a mod callback; don't invoke it under the runtime lock.
    let custom = custom_gen.as_ref().map(|g| (g, g.detail_range()));
    let has_save_root = {
        let Some(mut st) = lock_current_world_generator(&rt.inner, epoch) else {
            return SampleOutcome::Cooldown;
        };
        let (_, recentered) = ensure_desired_cache_tracked(&mut st, cache_key.clone(), cam, cfg);
        if recentered {
            // Evict stale waiting jobs for this player from the previous center so the newly
            // centered detail-0 ring starts immediately (matching DH
            // `LodQuadTree.updateAllRenderSections`).
            drop_stale_jobs(&rt.gen_pool, dim, player_key, cam, cfg);
        }
        let save_root = st.world_dir.clone();
        let now = std::time::Instant::now();
        let sample_due = st
            .next_distant_sample
            .get(dim)
            .is_none_or(|&next| now >= next);
        let small_machine = gen_worker::is_small_machine();
        let held_by_near = near_loading
            && small_machine
            && st
                .last_held_sample_at
                .get(dim)
                .is_some_and(|t| t.elapsed() < HELD_SAMPLE_STEP);

        let st_ref = &mut *st;
        let cache = st_ref.desired_cache.get_mut(&cache_key).unwrap();
        let store = st_ref.dimensions.entry(dim.to_owned()).or_default();

        if !store.tree_upgrades_loaded {
            store.tree_upgrades_loaded = true;
            if let Some(ref dir) = save_root {
                store
                    .tree_upgrades
                    .extend(storage::load_tree_upgrades(dir, dim));
            }
        }
        if let Some(ref dir) = save_root {
            let custom_range = custom.as_ref().map(|(_, range)| range);
            for _ in 0..8 {
                let Some(pos) = next_legacy_disk_load(cache, store, custom_range) else {
                    break;
                };
                rt.io.request_load(dir.clone(), dim.to_owned(), pos);
            }
        }

        if !sample_due || held_by_near {
            return SampleOutcome::Cooldown;
        }
        if near_loading && small_machine {
            st_ref.last_held_sample_at.insert(dim.to_owned(), now);
        }
        save_root.is_some()
    };

    // On > 4-core machines, keep up to `SAMPLE_JOBS = 4` detail-0 jobs dispatching per tick during
    // `near_loading` (matching old engine LOD `lod.rs:36`, `const SAMPLE_JOBS: usize = 4`). Coarse
    // jobs don't count: they sample on the GPU and barely touch the CPU vanilla is loading with.
    const NEAR_LOADING_MAX_ENQUEUES: usize = 4;
    const INGEST_BACKLOG_CAP: usize = 32;
    let small_machine = gen_worker::is_small_machine();
    let max_enqueues_this_tick = if near_loading {
        if small_machine {
            1
        } else {
            NEAR_LOADING_MAX_ENQUEUES
        }
    } else {
        usize::MAX
    };
    let mut enqueued_this_tick = 0usize;
    // Once the pool refuses detail-0 work this tick, keep picking coarse leaves instead of ending
    // the tick (docs/ds-fill-recon.md, fix 4).
    let mut detail0_blocked = false;
    let budget_start = std::time::Instant::now();
    let mut ran_any = false;
    let mut detached_gen: Option<Option<mod_api::DetachedChunkGenerator>> = None;
    // Set once the picker has nothing left to dispatch: only then may the upgrade pass run.
    let mut surface_exhausted = false;
    let pending_disk_leaves = if has_save_root {
        rt.io.pending_octree_leaf_set(dim)
    } else {
        HashSet::new()
    };

    loop {
        if enqueued_this_tick >= max_enqueues_this_tick || !rt.gen_pool.has_capacity() {
            break;
        }

        if pipeline::ingest_actor_failed() {
            break;
        }
        // Back-pressure: the single ingest actor also ingests loaded chunks and feeds the meshers.
        // With GPU coarse jobs it fell minutes behind (queue in the hundreds, meshers idle) on a
        // plain world load.
        if pipeline::ingest_backlog() > INGEST_BACKLOG_CAP {
            break;
        }
        let mut in_flight = rt.gen_pool.in_flight_sections(dim);
        in_flight.extend(pending_disk_leaves.iter().copied());
        let (target_section, builtin_disabled) = {
            let Some(mut st) = lock_current_world_generator(&rt.inner, epoch) else {
                break;
            };
            let builtin_disabled = st.disabled_builtin_gen.contains(dim);
            let st_ref = &mut *st;
            let Some(cache) = st_ref.desired_cache.get_mut(&cache_key) else {
                break;
            };
            let store = st_ref.dimensions.entry(dim.to_owned()).or_default();

            let disk_probed_limit = if has_save_root {
                cache.octree_disk_cursor
            } else {
                usize::MAX
            };
            cache.coarse.skip_detail0 = detail0_blocked;
            let picked = pipeline::pick_distant_target(
                dim,
                cache,
                store,
                custom.clone(),
                &in_flight,
                disk_probed_limit,
            );
            (picked, builtin_disabled)
        };

        let Some((pos, target)) = target_section else {
            surface_exhausted = true;
            break;
        };

        let cells = match target {
            DistantTarget::Builtin(cells) => cells,
            DistantTarget::Custom(generator) => {
                generator.pre_task_start();
                let req = LodGenRequest {
                    dimension: dim.to_owned(),
                    pos: LodSectionPos::from(pos),
                    target_step: LodGenStep::Surface,
                };
                let mut produced = 0usize;
                generator.generate(&req, &mut |out| {
                    if let Ok(n) = ingest_gen_output(dim, out) {
                        produced = produced.saturating_add(n);
                    }
                });
                let mut st = rt.inner.lock().unwrap();
                let store = st.dimensions.entry(dim.to_owned()).or_default();
                // A registered generator owns this request. Its legacy column output is
                // terminal for scheduling, not octree coverage.
                store.legacy_terminal_targets.insert(pos);
                store.generated_columns = store.generated_columns.saturating_add(produced as u64);
                ran_any = true;
                if budget_start.elapsed() >= DISTANT_SAMPLE_BUDGET {
                    break;
                }
                continue;
            }
        };

        if builtin_disabled {
            let mut st = rt.inner.lock().unwrap();
            st.next_distant_sample.insert(
                dim.to_owned(),
                std::time::Instant::now() + DISTANT_SAMPLE_MAX_COOLDOWN,
            );
            return if ran_any {
                SampleOutcome::Sampled
            } else {
                SampleOutcome::Cooldown
            };
        }

        let generator = detached_gen
            .get_or_insert_with(|| host.level(dim).and_then(|l| l.detached_generator(host)));
        let Some(gen_handle) = generator.clone() else {
            rt.inner.lock().unwrap().next_distant_sample.insert(
                dim.to_owned(),
                std::time::Instant::now() + DISTANT_SAMPLE_MAX_COOLDOWN,
            );
            return if ran_any {
                SampleOutcome::Sampled
            } else {
                SampleOutcome::Cooldown
            };
        };

        let saved_reader = host.level(dim).and_then(|l| l.saved_chunk_reader(host));
        // Coarse first: the surface everywhere now, the full-detail stage later.
        let (feature_stage, tree) =
            coarse_first_stage(pos.detail, leaf_feature_stage(pos, cam, cfg, vanilla_rd));
        let n_cells = cells.len() as u64;
        // Detail 0 without a full-detail stage is GPU work too (gen_worker `gpu_job`).
        let cpu_job = (pos.detail == 0 && feature_stage.is_some()) || !crate::far_gen_gpu::ready();
        if rt.gen_pool.enqueue(
            dim.to_owned(),
            player_key,
            pos,
            gen_handle,
            saved_reader,
            feature_stage,
            tree,
            cells,
        ) {
            if pos.detail > 0 && frame_log::enabled() {
                // Diagnostic: coarse positions enqueued before in this session.
                static SEEN: std::sync::Mutex<Option<HashSet<(String, SectionPos)>>> =
                    std::sync::Mutex::new(None);
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if !seen
                    .get_or_insert_with(HashSet::new)
                    .insert((dim.to_owned(), pos))
                {
                    frame_log::count(frame_log::Ctr::GenRegenCoarse, 1);
                }
                frame_log::count(frame_log::Ctr::GenCellsCoarse, n_cells);
            }
            ran_any = true;
            if cpu_job {
                enqueued_this_tick += 1;
            }
            frame_log::count(
                if pos.detail == 0 {
                    frame_log::Ctr::GenEnqD0
                } else {
                    frame_log::Ctr::GenEnqCoarse
                },
                1,
            );
        } else if pos.detail == 0 && !detail0_blocked && rt.gen_pool.has_capacity() {
            detail0_blocked = true;
        } else {
            break;
        }
    }

    if surface_exhausted && !near_loading && !detail0_blocked {
        ran_any |= dispatch_tree_upgrades(
            host,
            dim,
            player_key,
            cam,
            cfg,
            vanilla_rd,
            &pending_disk_leaves,
            &mut detached_gen,
        );
    }

    if ran_any {
        SampleOutcome::Sampled
    } else {
        SampleOutcome::Exhausted
    }
}

/// The full-detail stage a leaf wants from its nearest point's Chebyshev distance in chunks:
/// `distant_generation_stage` inside the surface-only distance, `None` past it.
fn leaf_feature_stage(
    pos: SectionPos,
    cam: [f64; 3],
    cfg: DhConfig,
    vanilla_rd: i32,
) -> Option<mod_api::GenerationStage> {
    let (bx, bz) = pos.block_origin();
    let size = pos.block_span();
    let near = |c: f64, lo: i32| {
        let lo = f64::from(lo);
        (lo - c).max(c - (lo + f64::from(size))).max(0.0)
    };
    let dist = (near(cam[0], bx).max(near(cam[2], bz)) / 16.0).floor() as i32;
    cfg.feature_stage_at(dist, vanilla_rd)
}

/// Coarse-first fill: a detail-0 leaf that wants a full-detail stage is surface sampled first
/// and remembered for the upgrade pass, so trees never hold up the surface anywhere.
/// Returns the stage to run now and the job's [`TreePass`].
fn coarse_first_stage(
    detail: u8,
    wanted: Option<mod_api::GenerationStage>,
) -> (Option<mod_api::GenerationStage>, TreePass) {
    match wanted {
        Some(_) if detail == 0 => (None, TreePass::Deferred),
        _ => (wanted, TreePass::Normal),
    }
}

/// Books a finished job's [`TreePass`] in the dimension's pending upgrades: a deferred leaf that
/// surface sampled anything (`sampled`) waits for its upgrade; an upgrade that completed, or
/// failed, leaves the set (a failure isn't retried forever). Cancelled jobs change nothing.
fn note_tree_pass(
    pending: &mut HashSet<SectionPos>,
    pos: SectionPos,
    tree: TreePass,
    outcome: GenOutcome,
    sampled: bool,
) {
    match (tree, outcome) {
        (TreePass::Deferred, GenOutcome::Complete) if sampled => {
            pending.insert(pos);
        }
        (TreePass::Upgrade, GenOutcome::Complete | GenOutcome::Error) => {
            pending.remove(&pos);
        }
        _ => {}
    }
}

/// The next pending upgrade in desired-list order (seam first, then nearest), among leaves
/// still inside the full-detail ring (`wants_detail`) and not in flight.
fn pick_tree_upgrade(
    list: &[SectionPos],
    pending: &HashSet<SectionPos>,
    in_flight: &HashSet<SectionPos>,
    wants_detail: impl Fn(SectionPos) -> bool,
) -> Option<SectionPos> {
    if pending.is_empty() {
        return None;
    }
    list.iter().copied().find(|&pos| {
        pos.detail == 0
            && pending.contains(&pos)
            && !has_self_or_ancestor(pos, in_flight)
            && wants_detail(pos)
    })
}

/// Upgrade jobs may hold at most half the workers (at least one), so a surface leaf that turns
/// up while they run (the player moved) still finds a free worker soon.
fn max_tree_upgrades_in_flight(workers: usize) -> usize {
    (workers / 2).max(1)
}

/// Background upgrade pass of the coarse-first fill: once the surface picker has nothing left,
/// re-request surface-sampled detail-0 leaves at their full-detail stage. Returns whether it
/// enqueued anything.
#[allow(clippy::too_many_arguments)]
fn dispatch_tree_upgrades(
    host: &dyn ServerHost,
    dim: &str,
    player_key: u128,
    cam: [f64; 3],
    cfg: DhConfig,
    vanilla_rd: i32,
    pending_disk_leaves: &HashSet<SectionPos>,
    detached_gen: &mut Option<Option<mod_api::DetachedChunkGenerator>>,
) -> bool {
    let rt = runtime();
    let cap = max_tree_upgrades_in_flight(rt.gen_pool.worker_count());
    let mut enqueued = false;
    while rt.gen_pool.has_capacity() {
        let mut in_flight = rt.gen_pool.in_flight_sections(dim);
        let picked = {
            let mut st = rt.inner.lock().unwrap();
            if st.disabled_builtin_gen.contains(dim) {
                return enqueued;
            }
            let st_ref = &mut *st;
            let Some(cache) = st_ref.desired_cache.get(&(dim.to_owned(), player_key)) else {
                return enqueued;
            };
            let Some(store) = st_ref.dimensions.get(dim) else {
                return enqueued;
            };
            let running = in_flight
                .iter()
                .filter(|p| store.tree_upgrades.contains(p))
                .count();
            if running >= cap {
                return enqueued;
            }
            in_flight.extend(pending_disk_leaves.iter().copied());
            pick_tree_upgrade(&cache.list, &store.tree_upgrades, &in_flight, |pos| {
                leaf_feature_stage(pos, cam, cfg, vanilla_rd).is_some()
            })
        };
        let Some(pos) = picked else {
            return enqueued;
        };
        let Some(gen_handle) = detached_gen
            .get_or_insert_with(|| host.level(dim).and_then(|l| l.detached_generator(host)))
            .clone()
        else {
            return enqueued;
        };
        let saved_reader = host.level(dim).and_then(|l| l.saved_chunk_reader(host));
        let cells = (0..SECTION_SIZE)
            .flat_map(|z| (0..SECTION_SIZE).map(move |x| (x, z)))
            .collect();
        if !rt.gen_pool.enqueue(
            dim.to_owned(),
            player_key,
            pos,
            gen_handle,
            saved_reader,
            leaf_feature_stage(pos, cam, cfg, vanilla_rd),
            TreePass::Upgrade,
            cells,
        ) {
            return enqueued;
        }
        enqueued = true;
    }
    enqueued
}

/// Ingest completed off-thread `DetachedChunkGenerator` section results on the server thread.
fn drain_gen_results(host: &dyn ServerHost, dim: &str, dirty_sections: &mut HashSet<SectionPos>) {
    let rt = runtime();
    let mut results = rt.gen_pool.drain_for_dim(dim);
    if results.is_empty() {
        return;
    }
    // G3: chunks read from saved Anvil storage go through the same snapshot ingest as live chunks.
    let saved: Vec<([i32; 2], Option<mod_api::ChunkSnapshot>)> = results
        .iter_mut()
        .flat_map(|r| std::mem::take(&mut r.saved_chunks))
        .map(|(pos, snap)| (pos, Some(snap)))
        .collect();
    for (chunk, snapshot) in &saved {
        if let Some(snapshot) = snapshot {
            pipeline::ingest_chunk(host, dim, *chunk, snapshot, pipeline::SnapshotSource::Saved);
        }
    }
    if !saved.is_empty() {
        let legacy_at = std::time::Instant::now();
        ingest_chunk_snapshots(host, dim, saved, dirty_sections);
        fill_trace::record_server_phase(10, legacy_at.elapsed());
    }

    // G4 full 3D chunks (trees & features in detail-0 near/mid ring).
    // One batch per finished job (up to 16 chunks): a single `PIPELINE` lock and a single
    // `propagate_dirty` instead of one per chunk.
    let mut generated: Vec<([i32; 2], Option<mod_api::ChunkSnapshot>)> = Vec::new();
    for r in results.iter_mut() {
        let chunks = std::mem::take(&mut r.generated_chunks);
        if chunks.is_empty() {
            continue;
        }
        let batch: Vec<([i32; 2], &mod_api::ChunkSnapshot)> =
            chunks.iter().map(|(pos, snap)| (*pos, snap)).collect();
        pipeline::ingest_chunks_batch(host, dim, &batch, pipeline::SnapshotSource::Distant);
        generated.extend(chunks.into_iter().map(|(pos, snap)| (pos, Some(snap))));
    }
    if !generated.is_empty() {
        let legacy_at = std::time::Instant::now();
        ingest_chunk_snapshots(host, dim, generated, dirty_sections);
        fill_trace::record_server_phase(10, legacy_at.elapsed());
    }

    // Coarse jobs sampled on the GPU become column grids here, where block states resolve.
    for res in results.iter_mut() {
        if let Some(g) = res.gpu.take() {
            res.grid = pipeline::grid_from_gpu(host, &g).map(Arc::new);
            if res.grid.is_none() {
                res.outcome = gen_worker::GenOutcome::Error;
            }
        }
    }
    let coverage: Vec<_> = results
        .iter()
        .map(|res| {
            pipeline::ingest_distant(
                host,
                dim,
                res.pos,
                &res.cells,
                res.grid.as_ref().map(Arc::clone),
                res.grid_cell_origin,
                res.outcome,
            )
        })
        .collect();

    let mut block_id_cache: HashMap<mod_api::BlockKey, &str> = HashMap::new();
    let mut had_error = false;
    {
        for (res, (coverage, written)) in results.into_iter().zip(coverage) {
            frame_log::count(
                if res.pos.detail == 0 {
                    frame_log::Ctr::GenDoneD0
                } else {
                    frame_log::Ctr::GenDoneCoarse
                },
                1,
            );
            // One `rt.inner` hold per result, not one across all of them: the render thread
            // takes this lock every frame (docs/ds-stutter.md).
            let mut st = rt.inner.lock().unwrap();
            let store = st.dimensions.entry(dim.to_owned()).or_default();
            note_tree_pass(
                &mut store.tree_upgrades,
                res.pos,
                res.tree,
                res.outcome,
                res.grid.is_some(),
            );
            if (1..=MAX_OCTREE_DETAIL).contains(&res.pos.detail) {
                store.generated_columns = store.generated_columns.saturating_add(written as u64);
                had_error |= match res.outcome {
                    GenOutcome::Error => true,
                    GenOutcome::Complete => coverage == DistantCoverage::Incomplete,
                    GenOutcome::Cancelled => false,
                };
                continue;
            }
            let step = res.pos.cell_size();
            let skirt = (step * 4).clamp(8, 32);
            let mut updated_any = false;
            let mut non_empty_count = 0u64;

            if let Some(grid) = res.grid.as_ref() {
                let sec = store.get_or_create_mut(res.pos);
                for &(cx, cz) in &res.cells {
                    let existing = sec.get(cx, cz);
                    if existing.source == SOURCE_LOADED_CHUNK {
                        continue;
                    }
                    let (Some(dx), Some(dz)) = (
                        cx.checked_sub(res.grid_cell_origin.0),
                        cz.checked_sub(res.grid_cell_origin.1),
                    ) else {
                        continue;
                    };
                    let Some(height) = grid.column_surface_y(dx, dz) else {
                        continue;
                    };
                    let spans = grid.column_spans(dx, dz);
                    let top_block = spans
                        .iter()
                        .rev()
                        .find(|s| s.y0 < height && height <= s.y1)
                        .or_else(|| spans.last())
                        .and_then(|s| grid.blocks().get(s.block as usize))
                        .map(|s| s.block());
                    let Some(block_key) = top_block else {
                        continue;
                    };
                    let biome_name = grid
                        .column_biome(dx, dz)
                        .map(|k| k.identifier().as_str())
                        .unwrap_or("minecraft:plains");
                    let block_id = *block_id_cache
                        .entry(block_key)
                        .or_insert_with(|| block_key.id(host).unwrap_or("minecraft:stone"));
                    let water = grid.column_water_y(dx, dz);
                    // Stand-in canopy, as the octree levels draw it (`canopy.rs`): a covered
                    // cell's top is its leaves, so forests read darker out to the far edge.
                    let (ox, oz) = res.pos.block_origin();
                    let canopy = crate::canopy::canopy_for_biome(biome_name)
                        .filter(|_| water.is_none_or(|wy| wy <= height))
                        .and_then(|kind| {
                            let (bx, bz) = (ox + cx as i32 * step, oz + cz as i32 * step);
                            crate::canopy::canopy_run(kind, bx, bz, step, height)
                                .map(|(_, y1)| (kind.leaves, y1))
                        });
                    let (block_id, height) = canopy.unwrap_or((block_id, height));
                    let solid_rgb = block_color(block_id, biome_name, 0);
                    let fluid_rgb = water_surface_color(biome_name, 0);
                    // Water attenuates sky light by 1 per block of depth (vanilla `WaterFluid.getLightBlock = 1`).
                    let solid_sky = match water {
                        Some(wy) if wy > height => 15u8.saturating_sub((wy - height).min(15) as u8),
                        _ => 15,
                    };
                    let lod_col = LodColumn::from_solid_and_fluid(
                        height,
                        height - skirt,
                        solid_rgb,
                        water,
                        fluid_rgb,
                        solid_sky,
                        0,
                        SOURCE_DISTANT_SURFACE,
                    )
                    .with_fluid_light(15, 0)
                    .with_material(classify_dh_material(block_id));
                    if sec.set_cell(cx, cz, lod_col) {
                        updated_any = true;
                    }
                    non_empty_count += 1;
                }
            }

            store.generated_columns = store.generated_columns.saturating_add(non_empty_count);
            if res.outcome == GenOutcome::Complete {
                store.legacy_terminal_targets.insert(res.pos);
            }
            had_error |= res.outcome == GenOutcome::Error;
            if updated_any {
                dirty_sections.insert(res.pos);
            }
        }
    }
    if had_error {
        rt.inner.lock().unwrap().next_distant_sample.insert(
            dim.to_owned(),
            std::time::Instant::now() + DISTANT_SAMPLE_MAX_COOLDOWN,
        );
    }
}

/// Retires all world-owned server caches and workers at the world close boundary.
fn clear_closed_world_state() {
    let rt = runtime();
    rt.gen_pool.shutdown_and_join();
    far_ring::shutdown();
    clear_legacy_backlog(None);
    {
        let mut st = rt.inner.lock().unwrap();
        rt.io.cancel_loads_and_advance_session();
        st.clear_server_world_state();
    }
    pipeline::clear_all();
    pipeline::shutdown_and_join();
    network::octree_sync::server_reset();
}

fn flush_dirty_sections(world_dir: Option<std::path::PathBuf>) {
    let rt = runtime();
    let world_dir = world_dir.or_else(|| rt.inner.lock().unwrap().world_dir.clone());
    if let Some(dir) = world_dir.as_ref() {
        save_tree_upgrades(dir);
    }
    if let Some(dir) = world_dir {
        loop {
            match pipeline::flush_saves(&rt.io, &dir, usize::MAX) {
                Ok(0) => break,
                Ok(_) => {}
                Err(pipeline::ActorFailed) => {
                    log::warn!(
                        "distantsunrises: ds-ingest actor previously failed; unsaved octree \
                         sections in memory could not be flushed on world close (restart required \
                         to re-enable ingest)"
                    );
                    break;
                }
            }
        }
    }
    rt.io.flush();
}

/// Writes every loaded dimension's pending tree upgrades beside its regions.
fn save_tree_upgrades(world_dir: &std::path::Path) {
    let sets: Vec<(String, Vec<SectionPos>)> = {
        let st = runtime().inner.lock().unwrap();
        st.dimensions
            .iter()
            .filter(|(_, store)| store.tree_upgrades_loaded)
            .map(|(dim, store)| {
                let mut leaves: Vec<SectionPos> = store.tree_upgrades.iter().copied().collect();
                leaves.sort_unstable();
                (dim.clone(), leaves)
            })
            .collect()
    };
    for (dim, leaves) in sets {
        if let Err(e) = storage::save_tree_upgrades(world_dir, &dim, &leaves) {
            log::warn!("distantsunrises: could not save pending tree upgrades for {dim}: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coarse_first_defers_only_detail0_full_detail_stages() {
        use mod_api::GenerationStage::{Features, Light};
        assert!(matches!(
            coarse_first_stage(0, Some(Features)),
            (None, TreePass::Deferred)
        ));
        assert!(matches!(
            coarse_first_stage(0, Some(Light)),
            (None, TreePass::Deferred)
        ));
        assert!(matches!(
            coarse_first_stage(0, None),
            (None, TreePass::Normal)
        ));
        assert!(matches!(
            coarse_first_stage(2, Some(Features)),
            (Some(Features), TreePass::Normal)
        ));
    }

    #[test]
    fn tree_passes_book_pending_upgrades() {
        let pos = SectionPos::new(0, 3, -2);
        let mut pending = HashSet::new();
        // A deferred leaf served wholly from saved chunks sampled nothing: no upgrade.
        note_tree_pass(
            &mut pending,
            pos,
            TreePass::Deferred,
            GenOutcome::Complete,
            false,
        );
        assert!(pending.is_empty());
        // Cancelled or failed deferred jobs are retried by the surface pass instead.
        note_tree_pass(
            &mut pending,
            pos,
            TreePass::Deferred,
            GenOutcome::Cancelled,
            true,
        );
        note_tree_pass(
            &mut pending,
            pos,
            TreePass::Deferred,
            GenOutcome::Error,
            true,
        );
        assert!(pending.is_empty());
        note_tree_pass(
            &mut pending,
            pos,
            TreePass::Deferred,
            GenOutcome::Complete,
            true,
        );
        assert!(pending.contains(&pos));
        // A cancelled upgrade (player moved) stays pending; a finished one leaves.
        note_tree_pass(
            &mut pending,
            pos,
            TreePass::Upgrade,
            GenOutcome::Cancelled,
            false,
        );
        assert!(pending.contains(&pos));
        note_tree_pass(
            &mut pending,
            pos,
            TreePass::Upgrade,
            GenOutcome::Complete,
            false,
        );
        assert!(pending.is_empty());
        pending.insert(pos);
        note_tree_pass(
            &mut pending,
            pos,
            TreePass::Upgrade,
            GenOutcome::Error,
            false,
        );
        assert!(pending.is_empty());
        // Normal jobs never touch the set.
        pending.insert(pos);
        note_tree_pass(
            &mut pending,
            pos,
            TreePass::Normal,
            GenOutcome::Complete,
            true,
        );
        assert!(pending.contains(&pos));
    }

    #[test]
    fn tree_upgrades_follow_the_desired_order_inside_the_ring() {
        let mut cfg = DhConfig::default();
        cfg.surface_only_beyond_chunks = 20; // full detail to 20 chunks, inside the detail-0 ring
        let cam = [0.5, 70.0, 0.5];
        let list = DimensionLodStore::desired_sections_coarse_to_fine_with_vanilla(
            cam[0], cam[2], cfg, 12,
        );
        let wants = |pos| leaf_feature_stage(pos, cam, cfg, 12).is_some();
        let d0: Vec<SectionPos> = list.iter().copied().filter(|p| p.detail == 0).collect();
        let inside: Vec<SectionPos> = d0.iter().copied().filter(|&p| wants(p)).collect();
        let outside = d0
            .iter()
            .copied()
            .find(|&p| !wants(p))
            .expect("surface-only d0");
        assert!(inside.len() > 3);
        let none = HashSet::new();
        // Nothing pending: nothing to upgrade, whatever is uncovered.
        assert_eq!(pick_tree_upgrade(&list, &none, &none, wants), None);
        // Pending leaves come back in list order (seam first), skipping in-flight ones and
        // those now past the full-detail ring.
        let pending: HashSet<SectionPos> = [inside[3], inside[1], outside].into();
        assert_eq!(
            pick_tree_upgrade(&list, &pending, &none, wants),
            Some(inside[1])
        );
        let busy: HashSet<SectionPos> = [inside[1]].into();
        assert_eq!(
            pick_tree_upgrade(&list, &pending, &busy, wants),
            Some(inside[3])
        );
        let busy: HashSet<SectionPos> = [inside[1], inside[3]].into();
        assert_eq!(pick_tree_upgrade(&list, &pending, &busy, wants), None);
        // A coarse ancestor in flight holds the leaf back too.
        let parent: HashSet<SectionPos> = [inside[1].parent().unwrap()].into();
        assert_ne!(
            pick_tree_upgrade(&list, &pending, &parent, wants),
            Some(inside[1])
        );
        // Upgrades leave at least half the workers to the surface.
        assert_eq!(max_tree_upgrades_in_flight(0), 1);
        assert_eq!(max_tree_upgrades_in_flight(1), 1);
        assert_eq!(max_tree_upgrades_in_flight(5), 2);
        assert_eq!(max_tree_upgrades_in_flight(10), 5);
    }

    #[test]
    fn paused_detail0_picks_coarse_from_its_own_cursor() {
        let d0 = SectionPos {
            detail: 0,
            x: 0,
            z: 0,
        };
        let d1 = SectionPos {
            detail: 1,
            x: 3,
            z: 0,
        };
        let d2 = SectionPos {
            detail: 2,
            x: 5,
            z: 0,
        };
        let mut cache = DesiredCache {
            center: [0, 0],
            config: DhConfig::default(),
            vanilla_rd_chunks: 8,
            zoom: None,
            split: HashSet::new(),
            list: vec![d0, d1, d2].into(),
            disk_cursor: 0,
            octree_disk_cursor: 0,
            sample_cursor: 0,
            coarse: Default::default(),
        };
        let legacy = DimensionLodStore::default();
        let store = crate::octree_ingest::OctreeIngestStore::default();
        let pick = |cache: &mut DesiredCache, in_flight: &HashSet<SectionPos>| {
            pick_distant_target_within(cache, &legacy, None, in_flight, Some(&store), usize::MAX)
                .map(|(p, _)| p)
        };
        assert_eq!(pick(&mut cache, &HashSet::new()), Some(d0));
        cache.coarse.skip_detail0 = true;
        assert_eq!(pick(&mut cache, &HashSet::new()), Some(d1));
        assert_eq!(pick(&mut cache, &HashSet::from([d1])), Some(d2));
        cache.coarse.skip_detail0 = false;
        assert_eq!(pick(&mut cache, &HashSet::new()), Some(d0));
    }

    #[test]
    fn d5_leaf_waits_for_its_disk_reload_check() {
        let d5 = SectionPos {
            detail: 5,
            x: 1,
            z: 0,
        };
        let mut cache = DesiredCache {
            center: [0, 0],
            config: DhConfig::default(),
            vanilla_rd_chunks: 8,
            zoom: None,
            split: HashSet::new(),
            list: vec![d5].into(),
            disk_cursor: 0,
            octree_disk_cursor: 1,
            sample_cursor: 0,
            coarse: Default::default(),
        };
        let legacy = DimensionLodStore::default();
        let store = crate::octree_ingest::OctreeIngestStore::default();
        let pick = |cache: &mut DesiredCache, limit| {
            pick_distant_target_within(cache, &legacy, None, &HashSet::new(), Some(&store), limit)
                .map(|(p, _)| p)
        };
        // With a save root: not before the legacy cursor has requested its load.
        assert_eq!(pick(&mut cache, 1), None);
        cache.disk_cursor = 1;
        assert_eq!(pick(&mut cache, 1), Some(d5));
        // Without one there is nothing to wait for.
        cache.disk_cursor = 0;
        assert_eq!(pick(&mut cache, usize::MAX), Some(d5));
    }

    #[test]
    fn disk_reload_rotating_cursor_is_fair_across_players_and_dimensions() {
        let (ow, nether) = ("minecraft:overworld", "minecraft:the_nether");
        let p1 = (ow.to_owned(), 1, [0.0, 64.0, 0.0]);
        let p2 = (ow.to_owned(), 2, [128.0, 64.0, 0.0]);
        let tick = |targets: &[_], open, exhausted, cursor: &mut usize| {
            pick_disk_reload_target(targets, open, cursor, |_, key, _| key == exhausted)
        };
        let mut cursor = 0;
        let both = [p1.clone(), p2.clone()];
        assert_eq!(tick(&both, 64, 0, &mut cursor), Some(p1.clone()));
        assert_eq!(cursor, 1);
        assert_eq!(tick(&both, 0, 0, &mut cursor), None);
        assert_eq!(cursor, 1);
        assert_eq!(tick(&both, 64, 0, &mut cursor), Some(p2.clone()));
        assert_eq!(cursor, 0);
        assert_eq!(tick(&both, 64, 0, &mut cursor), Some(p1.clone()));

        // Only Overworld's callback runs: Nether is already past the shared deadline.
        cursor = 0;
        let nether_player = (nether.to_owned(), p2.1, p2.2);
        let split = [p1.clone(), nether_player.clone()];
        assert_eq!(tick(&split, 64, 0, &mut cursor), Some(p1.clone()));
        assert_eq!(cursor, 1);
        assert_eq!(tick(&split, 0, 0, &mut cursor), None);
        assert_eq!(cursor, 1);
        assert_eq!(tick(&split, 64, 0, &mut cursor), Some(nether_player));
        assert_eq!(cursor, 0);
        assert_eq!(tick(&split, 64, 0, &mut cursor), Some(p1.clone()));
        assert_eq!(tick(&split, 64, 2, &mut cursor), Some(p1));
    }

    #[test]
    fn queued_chunk_load_unloaded_before_ingest_reads_saved_chunk() {
        use mod_api::testing::{FakeChunkSnapshot, FakeHost};
        use mod_api::{BiomeKey, Heightmap, SavedChunkError, SavedChunkReader};

        const SAVED_POS: [i32; 2] = [3, -2];
        const ERR_POS: [i32; 2] = [4, -2];
        const TOP_Y: i32 = 64;
        const SKY_LIGHT: u8 = 14;
        const BLOCK_LIGHT: u8 = 3;

        let mut host = FakeHost::new();
        let level = host.level.level();
        let air = host.registries.block_state("minecraft:air");
        let stone = host.registries.block_state("minecraft:stone");
        let plains = BiomeKey::parse("minecraft:plains").expect("plains biome key");

        let saved_snapshot = FakeChunkSnapshot::new(SAVED_POS, 0, 8, air)
            .fill_y_range(0, TOP_Y, stone)
            .with_biome(plains)
            .with_heightmap(Heightmap::WorldSurface, TOP_Y + 1)
            .with_heightmap(Heightmap::OceanFloor, TOP_Y + 1)
            .with_default_light(0, 0)
            .fill_light_y_range(TOP_Y + 1, 127, SKY_LIGHT, BLOCK_LIGHT)
            .build();

        // Simulate a chunk that was loaded, saved, and unloaded before ingest.
        host.level
            .set_loaded_chunk(SAVED_POS, saved_snapshot.clone());
        host.level
            .set_saved_chunk(SAVED_POS, Ok(Some(saved_snapshot)));
        host.level.unload_chunk(SAVED_POS);
        host.level.set_saved_chunk(
            ERR_POS,
            Err(SavedChunkError::Io("corrupt region".to_owned())),
        );

        let mut saved_reader: Option<Option<SavedChunkReader>> = None;
        let (saved_entry, saved_err) =
            read_loaded_or_saved_chunk(&host, level, SAVED_POS, &mut saved_reader);
        assert_eq!(
            saved_err, None,
            "successful saved read must report no error"
        );
        let (saved_snap, saved_source) =
            saved_entry.expect("unloaded chunk must fall back to saved reader");
        assert!(matches!(saved_source, pipeline::SnapshotSource::Saved));

        let (err_entry, err_report) =
            read_loaded_or_saved_chunk(&host, level, ERR_POS, &mut saved_reader);
        assert!(
            err_entry.is_none(),
            "failed saved read must return no snapshot"
        );
        assert_eq!(
            err_report,
            Some(("Io", format!("chunk={ERR_POS:?} err=corrupt region"))),
            "failed saved read must return the cause and detail for reporting"
        );

        let mut store = lod::DimensionLodStore::default();
        let mut dirty_sections = HashSet::new();
        let snapshots = [(SAVED_POS, Some(saved_snap)), (ERR_POS, None)];
        ingest_chunk_snapshots_into(&host, &mut store, &snapshots, &mut dirty_sections);

        let expected_rgb = block_color("minecraft:stone", "minecraft:plains", 0);
        let expected_rgba = [
            expected_rgb[0],
            expected_rgb[1],
            expected_rgb[2],
            (SKY_LIGHT << 4) | BLOCK_LIGHT,
        ];
        let expected_material = classify_dh_material("minecraft:stone");

        let bx = SAVED_POS[0] << 4;
        let bz = SAVED_POS[1] << 4;
        let sec_pos = SectionPos::from_block(0, bx, bz);
        let (cell_x, cell_z) = sec_pos.local_cell(bx, bz);
        assert!(dirty_sections.contains(&sec_pos));
        let col = store
            .sections
            .get(&sec_pos)
            .expect("section for saved chunk must exist")
            .get(cell_x, cell_z);
        assert_eq!(col.solid_top_y, TOP_Y as i16);
        assert_eq!(col.solid_rgba, expected_rgba);
        assert!(!col.has_fluid());
        assert_eq!(col.source, SOURCE_LOADED_CHUNK);
        assert_eq!(col.material_id, expected_material);

        let err_bx = ERR_POS[0] << 4;
        let err_bz = ERR_POS[1] << 4;
        let err_sec_pos = SectionPos::from_block(0, err_bx, err_bz);
        let (err_x, err_z) = err_sec_pos.local_cell(err_bx, err_bz);
        let err_col = store
            .sections
            .get(&err_sec_pos)
            .map(|s| s.get(err_x, err_z))
            .unwrap_or_default();
        assert!(
            err_col.is_empty(),
            "failed saved-chunk read must leave column empty"
        );
    }

    #[test]
    fn partial_dhoct_coverage_continues_distant_detail0_fill_without_stalling() {
        use crate::octree::{OctreeSection, OctreeSectionPos, Voxel};
        use crate::octree_ingest::{IngestSource, OctreeIngestStore, ingest_chunk_culled};
        use crate::storage::{
            DEFAULT_OCTREE_COMPRESSION, LodIoWorker, OctreeMapping, RegionCache, fresh_tmp_dir,
        };
        use mod_api::BiomeKey;
        use mod_api::testing::{FakeChunkSnapshot, FakeHost};

        let dim = "minecraft:overworld";
        let dir = fresh_tmp_dir("partial-dhoct-fill");

        // Leaf 0 is covered on disk (only y = 0..=9 surface sections saved, no underground y < 0),
        // while leaves 1 and 2 have no `.dhoct` region on disk.
        let leaf0 = SectionPos::new(0, 0, 0);
        let leaf1 = SectionPos::new(0, 20, 0);
        let leaf2 = SectionPos::new(0, 21, 0);
        {
            let mut region = RegionCache::default();
            for dx in 0..2 {
                for dz in 0..2 {
                    for sy in 0..=9 {
                        let pos = OctreeSectionPos::new(0, dx, sy, dz);
                        let mut sec = OctreeSection::new(pos);
                        if sy == 2 {
                            sec.set(0, 0, 0, Voxel::new(1, 0, 15, 0));
                        }
                        region
                            .save_octree_section(
                                &dir,
                                dim,
                                &sec,
                                &OctreeMapping::default(),
                                true,
                                DEFAULT_OCTREE_COMPRESSION,
                            )
                            .unwrap();
                    }
                }
            }
        }

        // Probe disk across all three leaves (simulating partial `.dhoct` coverage) and verify
        // `octree_disk_cursor` reaches the end of the desired list with 0 pending loads left.
        let io = LodIoWorker::spawn();
        let leaves = vec![leaf0, leaf1, leaf2];
        let mut disk_cursor = 0usize;
        let _ = pipeline::request_stored_sections_for_leaves(
            &io,
            &dir,
            dim,
            &leaves,
            &mut disk_cursor,
            STORED_REQUESTS_PER_TICK,
        );
        io.flush();
        assert_eq!(disk_cursor, leaves.len());
        assert_eq!(io.pending_octree_loads_len(), 0);

        let mut store = OctreeIngestStore::default();
        store.set_y_bounds((-64, 320));
        for loaded in io.drain_octree_responses() {
            if loaded.dimension == dim {
                store.adopt_section(loaded.section, loaded.complete);
            }
        }
        drop(io);
        let _ = std::fs::remove_dir_all(&dir);

        let mut cache = DesiredCache {
            center: [0, 0],
            config: DhConfig::default(),
            vanilla_rd_chunks: 8,
            zoom: None,
            split: HashSet::new(),
            list: leaves.into(),
            disk_cursor: 0,
            octree_disk_cursor: disk_cursor,
            sample_cursor: 0,
            coarse: Default::default(),
        };
        let mut legacy = DimensionLodStore::default();
        // Pre-populate leaf 2 in `legacy.sections` (e.g. from a `.dhreg` row) while the octree
        // store has nothing for leaf 2: detail-0 scheduling must still pick leaf 2 so missing
        // octree voxels are generated.
        let mut legacy_leaf2 = lod::LodSection::new(leaf2);
        let dummy_col = lod::LodColumn {
            solid_top_y: 64,
            solid_rgba: [128, 128, 128, 255],
            source: lod::SOURCE_LOADED_CHUNK,
            ..Default::default()
        };
        for z in 0..lod::SECTION_SIZE {
            for x in 0..lod::SECTION_SIZE {
                legacy_leaf2.set_cell(x, z, dummy_col);
            }
        }
        assert_eq!(legacy_leaf2.populated as usize, lod::SECTION_CELLS);
        legacy.sections.insert(leaf2, legacy_leaf2);
        let empty = HashSet::new();

        // Leaf 0 is already covered by `.dhoct` (even without y < 0 underground sections), so
        // generation must skip leaf 0 and pick leaf 1.
        let (picked1, _) = pick_distant_target_within(
            &mut cache,
            &legacy,
            None,
            &empty,
            Some(&store),
            disk_cursor,
        )
        .expect("uncovered leaf 1 must be picked");
        assert_eq!(picked1, leaf1);

        // Simulate distant detail-0 generation of leaf 1 with `cull_distant_underground = true`
        // across Overworld y = -64..320 (24 vanilla sections).
        let mut host = FakeHost::new();
        let air = host.registries.block_state("minecraft:air");
        let stone = host.registries.block_state("minecraft:stone");
        let plains = BiomeKey::parse("minecraft:plains").expect("plains biome key");
        let base_cx = leaf1.x * 4;
        let base_cz = leaf1.z * 4;
        for cz in 0..4 {
            for cx in 0..4 {
                let cpos = [base_cx + cx, base_cz + cz];
                let snap = FakeChunkSnapshot::new(cpos, -64, 24, air)
                    .fill_y_range(-64, 63, stone)
                    .with_biome(plains.clone())
                    .build();
                let mut block_id = |b| if b == air { 0 } else { 1 };
                let mut biome_id = |_: &str| 0u16;
                assert!(ingest_chunk_culled(
                    &mut store,
                    cpos,
                    &snap,
                    IngestSource::Distant,
                    true,
                    &mut block_id,
                    &mut biome_id,
                ));
            }
        }

        // Leaf 1 must now be recognized as covered so `sample_cursor` advances to leaf 2 instead
        // of regenerating leaf 1 in an infinite loop.
        assert!(
            store.coarse_cells_needed(leaf1).is_empty(),
            "distant detail-0 leaf must have no remaining cells after culled underground ingest"
        );
        let (picked2, _) = pick_distant_target_within(
            &mut cache,
            &legacy,
            None,
            &empty,
            Some(&store),
            disk_cursor,
        )
        .expect("fill must continue past leaf 1 to leaf 2");
        assert_eq!(picked2, leaf2);
        assert_eq!(cache.sample_cursor, 2);
    }
}

/// Legacy 2D column store size, once a second while the frame log is on.
fn legacy_ram_gauges() {
    static AT: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    if !frame_log::enabled() {
        return;
    }
    {
        let mut at = AT.lock().unwrap_or_else(|e| e.into_inner());
        if at.is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(1)) {
            return;
        }
        *at = Some(std::time::Instant::now());
    }
    let st = runtime().inner.lock().unwrap();
    let (mut n, mut bytes) = (0usize, 0usize);
    for store in st.dimensions.values() {
        n += store.sections.len();
        for sec in store.sections.values() {
            bytes += std::mem::size_of::<lod::LodSection>()
                + sec.columns.capacity() * std::mem::size_of::<lod::LodColumn>()
                + sec
                    .extra_spans
                    .values()
                    .map(|v| 32 + v.capacity() * std::mem::size_of::<lod::ExtraSpan>())
                    .sum::<usize>();
        }
    }
    drop(st);
    frame_log::gauge(frame_log::Gauge::LegacySections, n as u64);
    frame_log::gauge(frame_log::Gauge::LegacyBytes, bytes as u64);
}

/// Drops legacy 2D sections farther than the far-terrain radius (+25 %) from every player, every
/// 5 s per dimension. They are an in-memory cache fed by ingest (the octree is what's drawn), so
/// without this the store grew with every block flown. `dirty_save` is no guard: every column
/// write sets it, and only API writes save, immediately (`api::queue_save`).
fn evict_legacy_out_of_range(host: &dyn ServerHost, dim: &str) {
    static AT: std::sync::Mutex<Option<HashMap<String, std::time::Instant>>> =
        std::sync::Mutex::new(None);
    {
        let mut at = AT.lock().unwrap_or_else(|e| e.into_inner());
        let map = at.get_or_insert_with(HashMap::new);
        if map
            .get(dim)
            .is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(5))
        {
            return;
        }
        map.insert(dim.to_owned(), std::time::Instant::now());
    }
    let players = pipeline::player_positions_xz();
    if players.is_empty() {
        return;
    }
    let radius = f64::from(DhConfig::read_from_host(host).render_distance_chunks) * 16.0 * 1.25;
    let mut st = runtime().inner.lock().unwrap();
    let Some(store) = st.dimensions.get_mut(dim) else {
        return;
    };
    store.sections.retain(|pos, _| {
        let (ox, oz) = pos.block_origin();
        let span = f64::from(pos.block_span());
        players.iter().any(|&(px, pz)| {
            let near = |c: f64, lo: f64| (lo - c).max(c - (lo + span)).max(0.0);
            near(f64::from(px), f64::from(ox)).max(near(f64::from(pz), f64::from(oz))) <= radius
        })
    });
}

/// `Hooks::client_tick_pre`'s work (timed by the hook).
fn client_tick_body(this: &DistantHorizonsMod, host: &mut dyn ClientHost) {
    let rt = runtime();
    // Blocking locks on the render thread: take `inner` as few times per tick as possible.
    let active_dim_now = rt.inner.lock().unwrap().active_dimension.clone();
    if host.on(MOD_ID) {
        let active_dim = host.level(&active_dim_now).is_some().then_some(active_dim_now.as_str());
        pipeline::client_tick(host, active_dim);
    }
    // Auto detail distances: the window's height and the FOV option (not sprint or potion
    // zoom). No render scale is exposed to mods, so the window height is the render height.
    let screen_changed = host
        .window_size()
        .is_some_and(|[_, height]| config::observe_screen(height, host.graphics_options().fov));
    let cfg = DhConfig::read_from_host(host);
    if screen_changed && let Some(k) = cfg.raw_auto_k() {
        let vanilla_rd = host.graphics_options().render_distance.max(2) as u32;
        log::info!(
            "distantsunrises: auto detail k = {k:.0} blocks, rings {:?}, full detail to {} chunks",
            cfg.split_distances_blocks(vanilla_rd).map(|d| d.round()),
            cfg.surface_only_beyond(vanilla_rd as i32),
        );
    }
    rt.enabled_flag.store(cfg.enabled, Ordering::Relaxed);

    if host.playing() {
        let kb = this.keybinds.lock().unwrap();
        kb.poll(host);
    }

    // Don't publish a camera from menu ticks when play is obstructed.
    let cam = host.playing().then(|| host.camera()).flatten();
    let gfx_opts = host.graphics_options();
    let (rain_level, thunder_level) = host
        .level(&active_dim_now)
        .and_then(|lvl| lvl.weather(host))
        .unwrap_or((0.0, 0.0));
    if let Some(t) = host
        .level(&active_dim_now)
        .and_then(|lvl| lvl.day_time(host))
    {
        far_ring_gpu::set_day_time(t);
    }

    let (remote_batch, kept_args, (bm_dim, bm_cam, bm_rd)) = {
        let mut st = rt.inner.lock().unwrap();
        st.config = cfg;
        st.vanilla_render_distance_chunks = gfx_opts.render_distance.max(2);
        frame_log::VANILLA_RD.store(
            st.vanilla_render_distance_chunks,
            std::sync::atomic::Ordering::Relaxed,
        );
        st.rain_level = rain_level.clamp(0.0, 1.0);
        st.thunder_level = thunder_level.clamp(0.0, 1.0);
        if let Some(camera) = cam {
            st.camera = Some(stage3_camera::CameraMatrices::from_camera(&camera));
            st.camera_pos = camera.position;
            st.has_camera = true;
            st.vanilla_far_blocks = (st.vanilla_render_distance_chunks as f32) * 16.0;
            far_ring::update_view(far_ring::View {
                dimension: active_dim_now.clone(),
                camera: camera.position,
                levels: if !cfg.enabled {
                    0
                } else if far_ring::gpu_resident() {
                    // The ring is the whole LOD: out to the LOD's reach at least.
                    let lod = cfg.render_distance_blocks() as u32;
                    far_ring::level_count(cfg.far_terrain_blocks.max(lod))
                } else {
                    far_ring::level_count(cfg.far_terrain_blocks)
                },
                vanilla_blocks: f64::from(st.vanilla_far_blocks),
                look: {
                    // Minecraft yaw: 0 looks to +z, 90 to -x. Margin of 20 degrees past
                    // the horizontal half-FOV (wide screens see ~1.8x the vertical FOV).
                    let yaw = f64::from(camera.yaw).to_radians();
                    let half = (f64::from(camera.fov_degrees) * 0.9 + 20.0).min(179.0);
                    [-yaw.sin(), yaw.cos(), half.to_radians().cos()]
                },
            });
        }

        let active_dim = st.active_dimension.clone();
        let vanilla_rd = st.vanilla_render_distance_chunks.max(0) as u32;
        let kept_args = (cfg.enabled && st.has_camera).then(|| {
            let max_dist = cfg.render_distance_blocks() as f64;
            // Per-detail active radii matching the quadtree split rings so each detail level
            // evicts once it leaves its own active ring (matching old LOD's plan-membership
            // eviction in `a6b0aee30304:crates/sunrise-client-render/src/lod.rs:2147-2165`).
            let active_radii = [
                f64::from(cfg.detail_split_distance_blocks_with_vanilla(1, vanilla_rd))
                    .min(max_dist),
                f64::from(cfg.detail_split_distance_blocks_with_vanilla(2, vanilla_rd))
                    .min(max_dist),
                f64::from(cfg.detail_split_distance_blocks_with_vanilla(3, vanilla_rd))
                    .min(max_dist),
                f64::from(cfg.detail_split_distance_blocks_with_vanilla(4, vanilla_rd))
                    .min(max_dist),
                max_dist,
            ];
            (
                active_dim.clone(),
                st.camera_pos,
                active_radii,
                cfg.render_distance_chunks,
            )
        });
        let remote_batch = if cfg.enabled && st.has_camera {
            if let Some(provider) = st.remote_providers.get(&active_dim).cloned() {
                // The whole plan (100-200 µs) only when the camera's chunk, the config or the
                // render distance changed: this runs every tick under `rt.inner`.
                type PlanKey = ([i64; 2], DhConfig, u32);
                static PLAN: std::sync::Mutex<Option<(PlanKey, Vec<lod::SectionPos>)>> =
                    std::sync::Mutex::new(None);
                let vanilla_rd = st.vanilla_render_distance_chunks.max(0) as u32;
                let key: PlanKey = (
                    [
                        st.camera_pos[0].floor() as i64 >> 4,
                        st.camera_pos[2].floor() as i64 >> 4,
                    ],
                    cfg,
                    vanilla_rd,
                );
                let mut plan = PLAN.lock().unwrap();
                if plan.as_ref().is_none_or(|(k, _)| *k != key) {
                    let desired = DimensionLodStore::desired_sections_coarse_to_fine_with_vanilla(
                        st.camera_pos[0],
                        st.camera_pos[2],
                        cfg,
                        vanilla_rd,
                    );
                    *plan = Some((key, desired));
                }
                let desired = plan.as_ref().map_or(&[][..], |(_, d)| d.as_slice());
                let mut to_request = Vec::with_capacity(4);
                for &pos in desired {
                    let populated = st
                        .dimensions
                        .get(&active_dim)
                        .and_then(|d| d.sections.get(&pos))
                        .map(|s| s.populated > 0)
                        .unwrap_or(false);
                    if populated {
                        continue;
                    }
                    if st
                        .remote_requested
                        .entry(active_dim.clone())
                        .or_default()
                        .insert(pos)
                    {
                        to_request.push(pos);
                        if to_request.len() >= 4 {
                            break;
                        }
                    }
                }
                Some((provider, active_dim.clone(), to_request))
            } else {
                None
            }
        } else {
            None
        };
        // A server's BlueMap, where the player named it (or let DS find it).
        let bm = (active_dim, st.has_camera.then_some(st.camera_pos), vanilla_rd);
        (remote_batch, kept_args, bm)
    };

    if let Some((dim, pos, max_dist, rd_chunks)) = kept_args {
        pipeline::maintain_kept_and_bring_back(&dim, pos, max_dist, rd_chunks);
    }

    bluemap_feed::tick(host, &bm_dim, bm_cam, cfg, bm_rd);

    if let Some((provider, dim, positions)) = remote_batch {
        for pos in positions {
            provider.request_section(&dim, LodSectionPos::from(pos), 0);
        }
    } else {
        poll_remote_octree(host);
    }
}
