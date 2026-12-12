use mod_api::{Host, Registrar, SettingKey, SettingSpec};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

static SETTING_KEYS: OnceLock<RwLock<HashMap<String, SettingKey>>> = OnceLock::new();

fn key_store() -> &'static RwLock<HashMap<String, SettingKey>> {
    SETTING_KEYS.get_or_init(|| RwLock::new(HashMap::new()))
}

pub fn setting_key(name: &str) -> Option<SettingKey> {
    key_store().read().ok()?.get(name).copied()
}

pub const MOD_ID: &str = "distantsunrises";

pub const KEY_ENABLED: &str = "enabled";
pub const KEY_RENDER_DISTANCE: &str = "render_distance_chunks";
pub const KEY_HORIZONTAL_QUALITY: &str = "horizontal_quality";
pub const KEY_DISTANT_GENERATION: &str = "distant_generation";
// A new key keeps persisted indices from the old four-choice setting from being reinterpreted.
pub const KEY_DISTANT_GENERATION_STAGE: &str = "distant_generation_stage";
pub const KEY_FOG_ENABLED: &str = "fog_enabled";
pub const KEY_FAR_TERRAIN_DETAIL: &str = "far_terrain_detail";
/// Largest LOD render distance the slider and `/ds radius` allow (32768 blocks).
pub const MAX_RENDER_DISTANCE_CHUNKS: u32 = 2048;
pub const KEY_SURFACE_ONLY_BEYOND: &str = "surface_only_beyond_chunks";
pub const KEY_OVERDRAW_PREVENTION: &str = "overdraw_prevention";
pub const KEY_SHADING_ENABLED: &str = "shading_enabled";
pub const KEY_SSAO_ENABLED: &str = "ssao_enabled";
pub const KEY_DISABLE_VANILLA_FOG: &str = "disable_vanilla_fog";
pub const KEY_FOG_SPHERICAL: &str = "fog_spherical";
pub const KEY_THREAD_PRESET: &str = "thread_preset";
pub const KEY_DETAIL_DISTANCES: &str = "detail_distances";
pub const KEY_SHARPNESS: &str = "sharpness_pixels";
/// Sharpness slider bounds and default, in on-screen pixels of allowed error.
pub const MIN_SHARPNESS_PX: u8 = 1;
pub const MAX_SHARPNESS_PX: u8 = 8;
pub const DEFAULT_SHARPNESS_PX: u8 = 2;

/// How the detail rings are sized.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DetailDistances {
    /// From the render height, the FOV option and Sharpness: a cell never covers more than
    /// Sharpness pixels on screen where it starts (docs/ds-auto-detail.md).
    #[default]
    Auto,
    /// From Horizontal Quality, as DH does.
    Manual,
}

/// The render height and base FOV (the FOV option, not sprint or potion zoom) Auto sizes the
/// rings from, as last accepted by [`ScreenTracker`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenView {
    pub height_px: u32,
    pub fov_degrees: f32,
}

/// `k` in blocks: the distance at which one block covers `error_px` pixels on a screen
/// `height_px` tall with vertical FOV `fov_degrees`. A cell `2^n` blocks wide covers `error_px`
/// pixels at `2^n * k`.
pub fn auto_detail_k(height_px: f64, fov_degrees: f64, error_px: f64) -> f64 {
    let tan_half = (fov_degrees.clamp(1.0, 179.0).to_radians() * 0.5).tan();
    height_px.max(1.0) / (2.0 * tan_half * error_px.max(0.1))
}

/// Relative change of height or FOV that Auto ignores (5%), so a window dragged by a few
/// pixels or a nudged FOV slider doesn't replan every ring.
pub const SCREEN_CHANGE_THRESHOLD: f64 = 0.05;

/// Keeps the [`ScreenView`] Auto uses, accepting a new one only once height or FOV moved more
/// than [`SCREEN_CHANGE_THRESHOLD`] from it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScreenTracker {
    current: Option<ScreenView>,
}

impl ScreenTracker {
    /// Offers this frame's height and FOV option; returns `true` when the accepted view changed.
    pub fn observe(&mut self, height_px: u32, fov_degrees: f32) -> bool {
        if height_px == 0 || !fov_degrees.is_finite() || fov_degrees <= 0.0 {
            return false;
        }
        let moved = |old: f64, new: f64| ((new - old) / old).abs() > SCREEN_CHANGE_THRESHOLD;
        let accept = self.current.is_none_or(|cur| {
            moved(f64::from(cur.height_px), f64::from(height_px))
                || moved(f64::from(cur.fov_degrees), f64::from(fov_degrees))
        });
        if accept {
            self.current = Some(ScreenView {
                height_px,
                fov_degrees,
            });
        }
        accept
    }

    pub fn current(&self) -> Option<ScreenView> {
        self.current
    }
}

static SCREEN: std::sync::Mutex<ScreenTracker> =
    std::sync::Mutex::new(ScreenTracker { current: None });

/// Called by the client tick with the window height and the FOV option.
pub fn observe_screen(height_px: u32, fov_degrees: f32) -> bool {
    SCREEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .observe(height_px, fov_degrees)
}

/// The view Auto sizes from, `None` until a client frame reported one.
pub fn screen_view() -> Option<ScreenView> {
    SCREEN.lock().unwrap_or_else(|e| e.into_inner()).current()
}

/// Split hysteresis while Auto sizes the rings (10%): a ring that grows or shrinks with the
/// window must not flip the tiles sitting on its edge back and forth.
pub const AUTO_SPLIT_HYSTERESIS: f64 = 1.10;

/// Look for a server's BlueMap the player didn't name in `bluemap::SERVERS_FILE` (off: only named
/// maps are fetched).
pub const KEY_BLUEMAP_AUTO_DETECT: &str = "bluemap_auto_detect";
pub const KEY_FAR_TERRAIN_DISTANCE: &str = "far_terrain_distance";
pub const KEY_FAR_TERRAIN_CURVATURE: &str = "far_terrain_curvature";
pub const KEY_OCTREE_LOD: &str = "octree_lod";

/// Reach of the far ring (`far_ring.rs`) past the LOD, in blocks, per choice index: off, then
/// 65,536 to the world border. The default (262,144) is the 7 finest clipmap levels.
pub const FAR_TERRAIN_DISTANCES: [u32; 6] = [0, 65_536, 262_144, 1_048_576, 4_194_304, 30_000_000];
const FAR_TERRAIN_DEFAULT: u32 = 2;

/// What a [`ThreadPreset`] sets, scaled to the machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuProfile {
    /// Distant generation workers (run below normal priority).
    pub gen_workers: usize,
    /// Mesher threads (read once, when the mesher pool starts).
    pub mesh_threads: usize,
    /// Legacy column ingest per server tick.
    pub ingest_budget: std::time::Duration,
    /// GPU section uploads per upload pass; the rest waits for the next pass.
    pub upload_budget: std::time::Duration,
}

/// Mirrors `EDhApiThreadPreset` and `ThreadPresetConfigEventHandler` (percent of logical
/// processors per preset; `CUSTOM` has no fixed value and is not offered).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ThreadPreset {
    MinimalImpact = 0,
    LowImpact = 1,
    #[default]
    Balanced = 2,
    Aggressive = 3,
    IPaidForTheWholeCpu = 4,
}

impl ThreadPreset {
    pub const ALL: [Self; 5] = [
        Self::MinimalImpact,
        Self::LowImpact,
        Self::Balanced,
        Self::Aggressive,
        Self::IPaidForTheWholeCpu,
    ];

    /// `getThreadCountByPercent(0.1 / 0.25 / 0.5 / 0.75 / 1.0)`.
    pub const fn percent(self) -> f64 {
        match self {
            Self::MinimalImpact => 0.1,
            Self::LowImpact => 0.25,
            Self::Balanced => 0.5,
            Self::Aggressive => 0.75,
            Self::IPaidForTheWholeCpu => 1.0,
        }
    }

    /// `ceil(total * percent)` clamped to `1..=total`.
    pub fn thread_count(self, total_logical_processors: usize) -> usize {
        let total = total_logical_processors.max(1);
        (((total as f64) * self.percent()).ceil() as usize).clamp(1, total)
    }

    /// What the preset sets on a machine with `cores` logical CPUs (docs/ds-fill-recon.md,
    /// "aggressiveness preset"). Far-terrain threads are `thread_count(cores)`, but at most
    /// `cores - 3` so the main, render and server threads keep 3; meshers get today's share
    /// (halved at the two low levels) and generation the rest. Each pool keeps at least one
    /// thread, so a 4-thread machine runs one of each.
    pub fn profile(self, cores: usize) -> CpuProfile {
        let cores = cores.max(1);
        let far = self.thread_count(cores).min(cores.saturating_sub(3)).max(1);
        let base_mesh = crate::pipeline::meshing_threads(cores);
        let mesh_threads = match self {
            Self::MinimalImpact | Self::LowImpact => (base_mesh / 2).max(1),
            _ => base_mesh,
        }
        .min(far.saturating_sub(1).max(1));
        let ms = |v: u64| std::time::Duration::from_micros(v);
        let (ingest_budget, upload_budget) = match self {
            Self::MinimalImpact => (ms(2_000), ms(500)),
            Self::LowImpact => (ms(3_000), ms(750)),
            Self::Balanced => (ms(4_000), ms(1_000)),
            Self::Aggressive => (ms(6_000), ms(2_000)),
            Self::IPaidForTheWholeCpu => (ms(8_000), ms(3_000)),
        };
        CpuProfile {
            gen_workers: far.saturating_sub(mesh_threads).max(1),
            mesh_threads,
            ingest_budget,
            upload_budget,
        }
    }

    /// `threadRunTime` column of the preset table: `MinimalImpact` 0.5, all others 1.0.
    pub const fn run_time_ratio(self) -> f64 {
        match self {
            Self::MinimalImpact => 0.5,
            _ => 1.0,
        }
    }

    pub fn from_index(index: u32) -> Self {
        Self::ALL.get(index as usize).copied().unwrap_or_default()
    }

    pub fn from_u8(v: u8) -> Self {
        Self::from_index(u32::from(v))
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().replace(['_', '-'], "").as_str() {
            "minimalimpact" | "minimal" => Some(Self::MinimalImpact),
            "lowimpact" | "low" => Some(Self::LowImpact),
            "balanced" => Some(Self::Balanced),
            "aggressive" => Some(Self::Aggressive),
            "ipaidforthewholecpu" | "whole" | "all" => Some(Self::IPaidForTheWholeCpu),
            _ => None,
        }
    }

    pub const fn label_key(self) -> &'static str {
        match self {
            Self::MinimalImpact => "distantsunrises.setting.thread_preset.minimal_impact",
            Self::LowImpact => "distantsunrises.setting.thread_preset.low_impact",
            Self::Balanced => "distantsunrises.setting.thread_preset.balanced",
            Self::Aggressive => "distantsunrises.setting.thread_preset.aggressive",
            Self::IPaidForTheWholeCpu => {
                "distantsunrises.setting.thread_preset.i_paid_for_the_whole_cpu"
            }
        }
    }
}

/// Largest detail level Auto scales `k` by (`MAX_DETAIL`).
const MAX_AUTO_DETAIL: u8 = crate::lod::MAX_DETAIL;

/// Maximum extra vertical spans retained per column beneath the primary surface.
pub const DEFAULT_MAX_EXTRA_SPANS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistantGenerationStage {
    Surface,
    Features,
    Full,
}

impl DistantGenerationStage {
    pub const fn from_choice_index(index: u32) -> Self {
        match index {
            0 => Self::Surface,
            2 => Self::Full,
            _ => Self::Features,
        }
    }

    pub const fn feature_stage(self) -> Option<mod_api::GenerationStage> {
        match self {
            Self::Surface => None,
            Self::Features => Some(mod_api::GenerationStage::Features),
            Self::Full => Some(mod_api::GenerationStage::Light),
        }
    }
}

fn distant_generation_stage_spec() -> SettingSpec {
    SettingSpec::choice(
        KEY_DISTANT_GENERATION_STAGE,
        "distantsunrises.setting.distant_generation_stage",
        [
            "distantsunrises.setting.gen_stage.surface",
            "distantsunrises.setting.gen_stage.features",
            "distantsunrises.setting.gen_stage.full",
        ],
        1, // Features; legacy indices are not read under this key.
    )
    .tooltip("distantsunrises.setting.distant_generation_stage.tooltip")
}

/// Far terrain detail past the "surface-only beyond" distance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FarTerrainDetail {
    /// Unvisited terrain past the distance is sampled as surface columns (height, top block,
    /// biome colour, water, a few blocks of fill below): no chunk generation, no caves or
    /// structures. Real chunk data (loaded or saved) still replaces it.
    Surface,
    /// `distant_generation_stage` everywhere.
    Full,
}

impl DhConfig {
    /// The generation stage for a detail-0 job whose nearest point is `distance_chunks`
    /// (Chebyshev) from the player: `distant_generation_stage` within the surface-only distance,
    /// surface sampling past it.
    pub fn feature_stage_at(
        &self,
        distance_chunks: i32,
        vanilla_rd_chunks: i32,
    ) -> Option<mod_api::GenerationStage> {
        if self.far_terrain_detail == FarTerrainDetail::Surface
            && distance_chunks > self.surface_only_beyond(vanilla_rd_chunks)
        {
            return None;
        }
        self.distant_generation_stage.feature_stage()
    }

    /// The surface-only distance in chunks (how far the full-detail tree ring reaches).
    /// - Auto: where one block drops below Sharpness pixels, `k` blocks, at least the vanilla
    ///   render distance.
    /// - Manual: the setting; 0 is off, no full-detail ring at all (-1, so every distance is
    ///   past it).
    /// - Auto before a client frame reported the screen: render distance + 32, the old default.
    pub fn surface_only_beyond(&self, vanilla_rd_chunks: i32) -> i32 {
        if let Some(k) = self.raw_auto_k() {
            return ((k / 16.0).ceil() as i32).max(vanilla_rd_chunks);
        }
        match (self.detail_distances, self.surface_only_beyond_chunks) {
            (DetailDistances::Manual, 0) => -1,
            (DetailDistances::Auto, 0) => vanilla_rd_chunks + 32,
            (_, chunks) => chunks as i32,
        }
    }

    /// `k` from the screen and Sharpness, before any clamp; `None` in Manual or before the
    /// screen is known.
    pub fn raw_auto_k(&self) -> Option<f64> {
        if self.detail_distances != DetailDistances::Auto {
            return None;
        }
        let screen = self.screen?;
        Some(auto_detail_k(
            f64::from(screen.height_px),
            f64::from(screen.fov_degrees),
            f64::from(self.sharpness_px.clamp(MIN_SHARPNESS_PX, MAX_SHARPNESS_PX)),
        ))
    }

    /// The `k` the rings use in Auto: [`Self::raw_auto_k`], raised so the detail-1 ring is never
    /// inside the vanilla floor (`vanilla_rd_chunks + 12` chunks, as in Manual).
    pub fn auto_k(&self, vanilla_rd_chunks: u32) -> Option<f64> {
        let k = self.raw_auto_k()?;
        let floor_d1 = if vanilla_rd_chunks > 0 {
            f64::from(vanilla_rd_chunks + 12) * 16.0
        } else {
            0.0
        };
        Some(k.max(floor_d1 * 0.5))
    }

    /// Split hysteresis factor for nodes split in the previous plan: 10% in Auto, DH's 5%
    /// (`20/19`) in Manual.
    pub fn split_hysteresis(&self) -> f64 {
        if self.raw_auto_k().is_some() {
            AUTO_SPLIT_HYSTERESIS
        } else {
            crate::lod::SPLIT_HYSTERESIS_NUM / crate::lod::SPLIT_HYSTERESIS_DEN
        }
    }
}

/// Runtime settings mirrored from Sunrise's mod settings UI (`Options > Mods > Distant Sunrises`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DhConfig {
    pub enabled: bool,
    pub render_distance_chunks: u32,
    /// 0 = Low, 1 = Medium, 2 = High, 3 = Extreme (DH `EDhApiHorizontalQuality`).
    pub horizontal_quality: u32,
    pub distant_generation: bool,
    pub distant_generation_stage: DistantGenerationStage,
    pub far_terrain_detail: FarTerrainDetail,
    /// 0 = vanilla render distance + 32.
    pub surface_only_beyond_chunks: u32,
    pub detail_distances: DetailDistances,
    /// Allowed on-screen error in pixels for Auto, 1..=8.
    pub sharpness_px: u8,
    /// Accepted render height and FOV option ([`screen_view`]); `None` until a client frame.
    pub screen: Option<ScreenView>,
    pub fog_enabled: bool,
    pub overdraw_prevention: f32,
    pub shading_enabled: bool,
    pub ssao_enabled: bool,
    pub disable_vanilla_fog: bool,
    pub fog_spherical: bool,
    /// Worldgen/ingest thread preset (`EDhApiThreadPreset`).
    pub thread_preset: ThreadPreset,
    /// Far ring reach in blocks (0 = off), one of [`FAR_TERRAIN_DISTANCES`].
    pub far_terrain_blocks: u32,
    /// Bend the far ring down with distance, as on a planet.
    pub far_terrain_curvature: bool,
    /// The octree LOD (generation, ingest, meshes) instead of the GPU-resident ring
    /// (`far_ring::gpu_resident`); off: no distant generation, loaded chunks still ingested.
    pub octree_lod: bool,
}

impl Default for DhConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            render_distance_chunks: 128,
            horizontal_quality: 1,
            distant_generation: true,
            distant_generation_stage: DistantGenerationStage::Features,
            far_terrain_detail: FarTerrainDetail::Surface,
            surface_only_beyond_chunks: 0,
            detail_distances: DetailDistances::Auto,
            sharpness_px: DEFAULT_SHARPNESS_PX,
            screen: None,
            fog_enabled: true,
            overdraw_prevention: 0.9,
            shading_enabled: true,
            ssao_enabled: true,
            disable_vanilla_fog: true,
            fog_spherical: false,
            thread_preset: ThreadPreset::Balanced,
            far_terrain_blocks: FAR_TERRAIN_DISTANCES[FAR_TERRAIN_DEFAULT as usize],
            far_terrain_curvature: false,
            octree_lod: false,
        }
    }
}

impl DhConfig {
    pub fn render_distance_blocks(self) -> f32 {
        (self.render_distance_chunks as f32) * 16.0
    }

    /// Distance in blocks at which `detail` (0..=6) should subdivide to `detail - 1`.
    ///
    /// Auto (once the screen is known): `2^detail * k` ([`Self::auto_k`], so detail 1 is never
    /// inside the vanilla floor), at most the LOD render distance.
    ///
    /// Manual: matching DH `EDhApiHorizontalQuality` (`EDhApiHorizontalQuality.java:39-42`) and
    /// `LodQuadTree.calcDetailLevelFromDistance` (`LodQuadTree.java:1237-1259`):
    /// `distanceUnitInBlocks * 16 * quadraticBase^detail`, with `detail == 1` floored at
    /// `vanilla_rd_chunks + 12` chunks so detail 0 always extends cleanly past the vanilla edge.
    pub fn detail_split_distance_blocks_with_vanilla(
        self,
        detail: u8,
        vanilla_rd_chunks: u32,
    ) -> f32 {
        if detail == 0 {
            return 0.0;
        }
        if let Some(k) = self.auto_k(vanilla_rd_chunks) {
            let split = k * f64::from(1u32 << detail.min(MAX_AUTO_DETAIL));
            return split.min(f64::from(self.render_distance_blocks())) as f32;
        }
        let (quadratic_base, unit_chunks): (f32, f32) = match self.horizontal_quality {
            0 => (2.0, 8.0),  // EDhApiHorizontalQuality.LOW
            2 => (2.2, 16.0), // EDhApiHorizontalQuality.HIGH
            3 => (2.2, 20.0), // EDhApiHorizontalQuality.EXTREME
            _ => (2.0, 12.0), // EDhApiHorizontalQuality.MEDIUM
        };
        let split = unit_chunks * 16.0 * quadratic_base.powi(i32::from(detail));
        if detail == 1 && vanilla_rd_chunks > 0 {
            split.max((vanilla_rd_chunks + 12) as f32 * 16.0)
        } else {
            split
        }
    }

    /// Distance in blocks at which `detail` (0..=6) should subdivide to `detail - 1` (without a
    /// vanilla-RD floor).
    pub fn detail_split_distance_blocks(self, detail: u8) -> f32 {
        self.detail_split_distance_blocks_with_vanilla(detail, 0)
    }

    /// The detail rings in blocks, `[d1, d2, .., d6]` split distances, for `/ds` and logs.
    pub fn split_distances_blocks(self, vanilla_rd_chunks: u32) -> [f32; 6] {
        std::array::from_fn(|i| {
            self.detail_split_distance_blocks_with_vanilla(i as u8 + 1, vanilla_rd_chunks)
        })
    }

    pub fn register_settings(registrar: &mut dyn Registrar) {
        let specs = [
            SettingSpec::toggle(KEY_ENABLED, "distantsunrises.setting.enabled", true)
                .tooltip("distantsunrises.setting.enabled.tooltip"),
            SettingSpec::range(
                KEY_RENDER_DISTANCE,
                "distantsunrises.setting.render_distance_chunks",
                32.0,
                MAX_RENDER_DISTANCE_CHUNKS as f64,
                8.0,
                128.0,
            )
            .tooltip("distantsunrises.setting.render_distance_chunks.tooltip"),
            SettingSpec::choice(
                KEY_DETAIL_DISTANCES,
                "distantsunrises.setting.detail_distances",
                [
                    "distantsunrises.setting.detail_distances.auto",
                    "distantsunrises.setting.detail_distances.manual",
                ],
                0,
            )
            .tooltip("distantsunrises.setting.detail_distances.tooltip"),
            SettingSpec::range(
                KEY_SHARPNESS,
                "distantsunrises.setting.sharpness_pixels",
                f64::from(MIN_SHARPNESS_PX),
                f64::from(MAX_SHARPNESS_PX),
                1.0,
                f64::from(DEFAULT_SHARPNESS_PX),
            )
            .tooltip("distantsunrises.setting.sharpness_pixels.tooltip"),
            SettingSpec::choice(
                KEY_HORIZONTAL_QUALITY,
                "distantsunrises.setting.horizontal_quality",
                [
                    "distantsunrises.setting.quality.low",
                    "distantsunrises.setting.quality.medium",
                    "distantsunrises.setting.quality.high",
                    "distantsunrises.setting.quality.extreme",
                ],
                1,
            )
            .tooltip("distantsunrises.setting.horizontal_quality.tooltip"),
            SettingSpec::toggle(
                KEY_DISTANT_GENERATION,
                "distantsunrises.setting.distant_generation",
                true,
            )
            .tooltip("distantsunrises.setting.distant_generation.tooltip"),
            distant_generation_stage_spec(),
            SettingSpec::choice(
                KEY_FAR_TERRAIN_DETAIL,
                "distantsunrises.setting.far_terrain_detail",
                [
                    "distantsunrises.setting.far_terrain_detail.surface",
                    "distantsunrises.setting.far_terrain_detail.full",
                ],
                0,
            )
            .tooltip("distantsunrises.setting.far_terrain_detail.tooltip"),
            SettingSpec::range(
                KEY_SURFACE_ONLY_BEYOND,
                "distantsunrises.setting.surface_only_beyond_chunks",
                0.0,
                512.0,
                4.0,
                0.0,
            )
            .tooltip("distantsunrises.setting.surface_only_beyond_chunks.tooltip"),
            SettingSpec::toggle(KEY_FOG_ENABLED, "distantsunrises.setting.fog_enabled", true)
                .tooltip("distantsunrises.setting.fog_enabled.tooltip"),
            SettingSpec::range(
                KEY_OVERDRAW_PREVENTION,
                "distantsunrises.setting.overdraw_prevention",
                0.0,
                1.0,
                0.05,
                0.9,
            )
            .tooltip("distantsunrises.setting.overdraw_prevention.tooltip"),
            SettingSpec::toggle(
                KEY_SHADING_ENABLED,
                "distantsunrises.setting.shading_enabled",
                true,
            )
            .tooltip("distantsunrises.setting.shading_enabled.tooltip"),
            SettingSpec::toggle(
                KEY_SSAO_ENABLED,
                "distantsunrises.setting.ssao_enabled",
                true,
            )
            .tooltip("distantsunrises.setting.ssao_enabled.tooltip"),
            SettingSpec::toggle(
                KEY_DISABLE_VANILLA_FOG,
                "distantsunrises.setting.disable_vanilla_fog",
                true,
            )
            .tooltip("distantsunrises.setting.disable_vanilla_fog.tooltip"),
            SettingSpec::toggle(
                KEY_FOG_SPHERICAL,
                "distantsunrises.setting.fog_spherical",
                false,
            )
            .tooltip("distantsunrises.setting.fog_spherical.tooltip"),
            SettingSpec::choice(
                KEY_THREAD_PRESET,
                "distantsunrises.setting.thread_preset",
                ThreadPreset::ALL.map(ThreadPreset::label_key),
                ThreadPreset::Balanced as usize,
            )
            .tooltip("distantsunrises.setting.thread_preset.tooltip"),
            SettingSpec::toggle(
                KEY_BLUEMAP_AUTO_DETECT,
                "distantsunrises.setting.bluemap_auto_detect",
                false,
            )
            .tooltip("distantsunrises.setting.bluemap_auto_detect.tooltip"),
            SettingSpec::choice(
                KEY_FAR_TERRAIN_DISTANCE,
                "distantsunrises.setting.far_terrain_distance",
                [
                    "distantsunrises.setting.far_terrain_distance.off",
                    "distantsunrises.setting.far_terrain_distance.64k",
                    "distantsunrises.setting.far_terrain_distance.256k",
                    "distantsunrises.setting.far_terrain_distance.1m",
                    "distantsunrises.setting.far_terrain_distance.4m",
                    "distantsunrises.setting.far_terrain_distance.border",
                ],
                FAR_TERRAIN_DEFAULT as usize,
            )
            .tooltip("distantsunrises.setting.far_terrain_distance.tooltip"),
            SettingSpec::toggle(
                KEY_FAR_TERRAIN_CURVATURE,
                "distantsunrises.setting.far_terrain_curvature",
                false,
            )
            .tooltip("distantsunrises.setting.far_terrain_curvature.tooltip"),
            SettingSpec::toggle(KEY_OCTREE_LOD, "distantsunrises.setting.octree_lod", false)
                .tooltip("distantsunrises.setting.octree_lod.tooltip"),
        ];
        let mut registered = HashMap::with_capacity(specs.len());
        for spec in specs {
            let name = spec.key.clone();
            if let Ok(key) = registrar.register_setting(spec) {
                registered.insert(name, key);
            }
        }
        if !registered.is_empty()
            && let Ok(mut guard) = key_store().write()
        {
            *guard = registered;
        }
    }

    pub fn read_from_host(host: &dyn Host) -> Self {
        let def = Self::default();
        let read_bool = |name: &str, fallback: bool| {
            setting_key(name)
                .and_then(|k| host.setting_bool(k).ok())
                .unwrap_or(fallback)
        };
        let read_choice = |name: &str, fallback: u32| {
            setting_key(name)
                .and_then(|k| host.setting_choice(k).ok())
                .unwrap_or(fallback)
        };
        let read_f64 = |name: &str| setting_key(name).and_then(|k| host.setting_f64(k).ok());
        Self {
            enabled: read_bool(KEY_ENABLED, def.enabled),
            render_distance_chunks: read_f64(KEY_RENDER_DISTANCE)
                .map(|v| (v.round() as u32).clamp(32, MAX_RENDER_DISTANCE_CHUNKS))
                .unwrap_or(def.render_distance_chunks),
            horizontal_quality: read_choice(KEY_HORIZONTAL_QUALITY, def.horizontal_quality),
            distant_generation: read_bool(KEY_DISTANT_GENERATION, def.distant_generation),
            distant_generation_stage: setting_key(KEY_DISTANT_GENERATION_STAGE)
                .and_then(|k| host.setting_choice(k).ok())
                .map(DistantGenerationStage::from_choice_index)
                .unwrap_or(def.distant_generation_stage),
            far_terrain_detail: match read_choice(KEY_FAR_TERRAIN_DETAIL, 0) {
                1 => FarTerrainDetail::Full,
                _ => FarTerrainDetail::Surface,
            },
            surface_only_beyond_chunks: read_f64(KEY_SURFACE_ONLY_BEYOND)
                .map(|v| v.round().clamp(0.0, 512.0) as u32)
                .unwrap_or(def.surface_only_beyond_chunks),
            detail_distances: match read_choice(KEY_DETAIL_DISTANCES, 0) {
                1 => DetailDistances::Manual,
                _ => DetailDistances::Auto,
            },
            sharpness_px: read_f64(KEY_SHARPNESS)
                .filter(|v| v.is_finite())
                .map(|v| {
                    v.round()
                        .clamp(f64::from(MIN_SHARPNESS_PX), f64::from(MAX_SHARPNESS_PX))
                        as u8
                })
                .unwrap_or(def.sharpness_px),
            screen: screen_view(),
            fog_enabled: read_bool(KEY_FOG_ENABLED, def.fog_enabled),
            overdraw_prevention: read_f64(KEY_OVERDRAW_PREVENTION)
                .map(|v| (v as f32).clamp(0.0, 1.0))
                .unwrap_or(def.overdraw_prevention),
            shading_enabled: read_bool(KEY_SHADING_ENABLED, def.shading_enabled),
            ssao_enabled: read_bool(KEY_SSAO_ENABLED, def.ssao_enabled),
            disable_vanilla_fog: read_bool(KEY_DISABLE_VANILLA_FOG, def.disable_vanilla_fog),
            fog_spherical: read_bool(KEY_FOG_SPHERICAL, def.fog_spherical),
            thread_preset: ThreadPreset::from_index(read_choice(
                KEY_THREAD_PRESET,
                def.thread_preset as u32,
            )),
            far_terrain_blocks: FAR_TERRAIN_DISTANCES
                .get(read_choice(KEY_FAR_TERRAIN_DISTANCE, FAR_TERRAIN_DEFAULT) as usize)
                .copied()
                .unwrap_or(def.far_terrain_blocks),
            far_terrain_curvature: read_bool(KEY_FAR_TERRAIN_CURVATURE, def.far_terrain_curvature),
            octree_lod: read_bool(KEY_OCTREE_LOD, def.octree_lod),
        }
        .with_lod_source()
    }

    /// Applies the LOD source (`DS_LOD_SOURCE=gpu|octree` overrides the setting): the
    /// GPU-resident ring generates nothing on the CPU past the loaded chunks.
    fn with_lod_source(mut self) -> Self {
        let gpu = match std::env::var("DS_LOD_SOURCE").as_deref() {
            Ok("gpu") => true,
            Ok("octree") => false,
            _ => !self.octree_lod,
        };
        crate::far_ring::set_gpu_resident(gpu);
        if gpu {
            self.distant_generation = false;
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mod_api::SettingValue;

    #[test]
    fn surface_past_the_surface_only_distance() {
        let feat = Some(mod_api::GenerationStage::Features);
        let mut cfg = DhConfig::default();
        // Default: Surface, auto distance = render distance + 32.
        assert_eq!(cfg.feature_stage_at(44, 12), feat);
        assert_eq!(cfg.feature_stage_at(45, 12), None);
        cfg.surface_only_beyond_chunks = 40;
        assert_eq!(cfg.feature_stage_at(40, 12), feat);
        assert_eq!(cfg.feature_stage_at(41, 12), None);
        cfg.far_terrain_detail = FarTerrainDetail::Full;
        assert_eq!(cfg.feature_stage_at(400, 12), feat);
        // The stage setting still applies within the distance.
        cfg.far_terrain_detail = FarTerrainDetail::Surface;
        cfg.distant_generation_stage = DistantGenerationStage::Surface;
        assert_eq!(cfg.feature_stage_at(0, 12), None);
    }

    fn auto(height_px: u32, fov_degrees: f32, sharpness_px: u8) -> DhConfig {
        DhConfig {
            render_distance_chunks: MAX_RENDER_DISTANCE_CHUNKS,
            sharpness_px,
            screen: Some(ScreenView {
                height_px,
                fov_degrees,
            }),
            ..DhConfig::default()
        }
    }

    #[test]
    fn auto_k_matches_the_pixel_error_formula() {
        // 1080 / (2 * tan(35 deg) * 2) = 385.6 blocks.
        let k = auto_detail_k(1080.0, 70.0, 2.0);
        assert!((k - 385.6).abs() < 0.1, "{k}");
        // Doubling the height or halving the error doubles k.
        assert!((auto_detail_k(2160.0, 70.0, 2.0) - 2.0 * k).abs() < 1e-6);
        assert!((auto_detail_k(1080.0, 70.0, 1.0) - 2.0 * k).abs() < 1e-6);
        // A wider FOV shrinks it.
        assert!(auto_detail_k(1080.0, 110.0, 2.0) < k);
        assert_eq!(auto(1080, 70.0, 2).raw_auto_k(), Some(k));
        // Manual or no screen yet: no k.
        let manual = DhConfig {
            detail_distances: DetailDistances::Manual,
            ..auto(1080, 70.0, 2)
        };
        assert_eq!(manual.raw_auto_k(), None);
        assert_eq!(DhConfig::default().raw_auto_k(), None);
    }

    #[test]
    fn surface_only_beyond_follows_auto_k_and_manual() {
        // Auto with a screen: ceil(385.6 / 16) = 25 chunks, never below the vanilla distance.
        assert_eq!(auto(1080, 70.0, 2).surface_only_beyond(12), 25);
        assert_eq!(auto(1080, 70.0, 2).surface_only_beyond(30), 30);
        // Auto before a screen is known: the old rd + 32.
        assert_eq!(DhConfig::default().surface_only_beyond(12), 44);
        // Manual: the setting, 0 means no full-detail ring.
        let manual = |chunks| DhConfig {
            detail_distances: DetailDistances::Manual,
            surface_only_beyond_chunks: chunks,
            ..auto(1080, 70.0, 2)
        };
        assert_eq!(manual(0).surface_only_beyond(12), -1);
        assert_eq!(manual(40).surface_only_beyond(12), 40);
    }

    #[test]
    fn auto_split_distances_double_per_level() {
        let cfg = auto(1080, 70.0, 2);
        let k = cfg.raw_auto_k().unwrap();
        // Level n splits to n - 1 inside 2^n * k; no vanilla floor at render distance 0.
        for n in 1..=6u8 {
            let want = (k * f64::from(1u32 << n)) as f32;
            assert_eq!(cfg.detail_split_distance_blocks_with_vanilla(n, 0), want);
        }
        assert_eq!(cfg.detail_split_distance_blocks_with_vanilla(0, 12), 0.0);
        assert!((cfg.split_distances_blocks(12)[0] - 771.2).abs() < 0.1);
        // Sharpness 8 at 720p: k = 64, rings closer than Medium.
        let coarse = auto(720, 70.0, 8);
        assert!((coarse.raw_auto_k().unwrap() - 64.3).abs() < 0.1);
    }

    #[test]
    fn auto_split_distances_clamp_to_vanilla_and_lod_distance() {
        // k = 64 at 720p / 8 px, but detail 1 never starts inside (rd + 12) chunks, and every
        // ring keeps its factor of two above it.
        let cfg = auto(720, 70.0, 8);
        assert_eq!(cfg.detail_split_distance_blocks_with_vanilla(1, 12), 384.0);
        assert_eq!(cfg.detail_split_distance_blocks_with_vanilla(2, 12), 768.0);
        assert_eq!(cfg.detail_split_distance_blocks_with_vanilla(1, 32), 704.0);
        // Never past the LOD render distance (128 chunks = 2048 blocks here).
        let near = DhConfig {
            render_distance_chunks: 128,
            ..auto(2160, 70.0, 1)
        };
        assert_eq!(
            near.detail_split_distance_blocks_with_vanilla(1, 12),
            2048.0
        );
        assert_eq!(
            near.detail_split_distance_blocks_with_vanilla(6, 12),
            2048.0
        );
    }

    #[test]
    fn manual_and_unknown_screen_keep_quality_distances() {
        let medium = DhConfig::default();
        let manual = DhConfig {
            detail_distances: DetailDistances::Manual,
            ..auto(2160, 70.0, 1)
        };
        for n in 0..=6 {
            for rd in [0, 12, 32] {
                let want = medium.detail_split_distance_blocks_with_vanilla(n, rd);
                assert_eq!(
                    manual.detail_split_distance_blocks_with_vanilla(n, rd),
                    want
                );
            }
        }
        assert_eq!(
            medium.detail_split_distance_blocks_with_vanilla(1, 0),
            384.0
        );
        assert!((manual.split_hysteresis() - 20.0 / 19.0).abs() < 1e-12);
        assert_eq!(
            auto(1080, 70.0, 2).split_hysteresis(),
            AUTO_SPLIT_HYSTERESIS
        );
    }

    #[test]
    fn screen_tracker_ignores_changes_under_five_percent() {
        let mut t = ScreenTracker::default();
        assert!(!t.observe(0, 70.0));
        assert!(!t.observe(1080, f32::NAN));
        assert_eq!(t.current(), None);
        assert!(t.observe(1080, 70.0));
        assert!(!t.observe(1080, 70.0));
        // 4% taller, 4% wider FOV: ignored.
        assert!(!t.observe(1123, 72.8));
        // Creeping by 4% steps never drifts: each step is measured from the accepted view.
        assert!(!t.observe(1100, 70.0));
        assert!(t.observe(1140, 70.0)); // 5.6% over 1080
        assert_eq!(t.current().unwrap().height_px, 1140);
        assert!(t.observe(1140, 80.0));
        assert!(t.observe(1440, 80.0));
        assert!(t.observe(1300, 80.0)); // shrinking counts too
    }

    #[test]
    fn detail_distance_settings_default_to_auto_and_two_pixels() {
        let cfg = DhConfig::default();
        assert_eq!(cfg.detail_distances, DetailDistances::Auto);
        assert_eq!(cfg.sharpness_px, 2);
    }

    #[test]
    fn distant_generation_choice_indices() {
        use DistantGenerationStage::{Features, Full, Surface};
        for (index, expected) in [(0, Surface), (1, Features), (2, Full), (3, Features)] {
            assert_eq!(DistantGenerationStage::from_choice_index(index), expected);
        }
    }

    #[test]
    fn distant_generation_feature_stages() {
        use DistantGenerationStage::{Features, Full, Surface};
        use mod_api::GenerationStage;
        assert!(Surface.feature_stage().is_none());
        assert!(matches!(
            Features.feature_stage(),
            Some(GenerationStage::Features)
        ));
        assert!(matches!(Full.feature_stage(), Some(GenerationStage::Light)));
    }

    #[test]
    fn distant_generation_stage_reads_new_key_without_reusing_legacy_indices() {
        use DistantGenerationStage::{Features, Full, Surface};
        let spec = distant_generation_stage_spec();
        assert_eq!(spec.key, "distant_generation_stage");
        for (stored, expected_index, expected_stage) in [
            // An old settings folder has no value under the new key.
            (None, 1, Features),
            (Some("0"), 0, Surface),
            (Some("1"), 1, Features),
            (Some("2"), 2, Full),
            (Some("3"), 1, Features),
            (Some("invalid"), 1, Features),
        ] {
            let SettingValue::Choice(index) = spec.read(stored) else {
                panic!("generation stage must be a choice");
            };
            assert_eq!(index, expected_index, "stored value: {stored:?}");
            assert_eq!(
                DistantGenerationStage::from_choice_index(index as u32),
                expected_stage
            );
        }
    }

    #[test]
    fn thread_preset_counts_match_dh_formula() {
        // DH javadoc table (4/8/16 cores) for the 0.1 and 1.0 rows, plus 50/25/75%.
        let cases = [
            (ThreadPreset::MinimalImpact, [1, 1, 2]),
            (ThreadPreset::LowImpact, [1, 2, 4]),
            (ThreadPreset::Balanced, [2, 4, 8]),
            (ThreadPreset::Aggressive, [3, 6, 12]),
            (ThreadPreset::IPaidForTheWholeCpu, [4, 8, 16]),
        ];
        for (preset, expected) in cases {
            for (total, want) in [4, 8, 16].into_iter().zip(expected) {
                assert_eq!(preset.thread_count(total), want, "{preset:?} on {total}");
            }
        }
        assert_eq!(ThreadPreset::MinimalImpact.thread_count(0), 1);
        // Profiles: Balanced keeps today's pools on 8 and 16 threads; 3 threads stay free.
        let p = |preset: ThreadPreset, cores| {
            let p = preset.profile(cores);
            (p.gen_workers, p.mesh_threads)
        };
        assert_eq!(p(ThreadPreset::Balanced, 16), (5, 3));
        assert_eq!(p(ThreadPreset::Balanced, 8), (3, 1));
        assert_eq!(p(ThreadPreset::Aggressive, 16), (9, 3));
        assert_eq!(p(ThreadPreset::IPaidForTheWholeCpu, 16), (10, 3));
        assert_eq!(p(ThreadPreset::LowImpact, 16), (3, 1));
        assert_eq!(p(ThreadPreset::Balanced, 4), (1, 1));
        for cores in [4, 6, 8, 12, 16, 24, 32] {
            for preset in ThreadPreset::ALL {
                let (g, m) = p(preset, cores);
                assert!(g >= 1 && m >= 1);
                assert!(g + m <= (cores - 3).max(2), "{preset:?} on {cores}");
            }
        }
        assert_eq!(ThreadPreset::default(), ThreadPreset::Balanced);
        assert_eq!(
            ThreadPreset::parse("I_PAID_FOR_THE_WHOLE_CPU"),
            Some(ThreadPreset::IPaidForTheWholeCpu)
        );
    }
}
