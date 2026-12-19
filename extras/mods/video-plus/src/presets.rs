//! Graphics presets owned by Video+ (moved out of engine `graphics_preset.rs`).
//!
//! Presets write only Video+'s own tier controls (`render_distance`, `opaque_ice`,
//! `resolution_scale`, `antialiasing`, `dither_cutout_mips`), leaving vanilla Video Settings
//! options and all unrelated player tuning untouched.

use mod_api::{
    AntiAliasingMode, ClientHost, RenderControlsChange, RenderControlsState,
    VanillaVideoOptionsChange,
};

/// Graphics preset tiers offered on Video+'s General tab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    FullPerformance,
    Performance,
    Balanced,
    Quality,
    Ultra,
    Custom,
}

impl Preset {
    pub const ALL: [Self; 6] = [
        Self::FullPerformance,
        Self::Performance,
        Self::Balanced,
        Self::Quality,
        Self::Ultra,
        Self::Custom,
    ];

    pub const fn lang_key(self) -> &'static str {
        match self {
            Self::FullPerformance => "sunrise_video_plus.preset.full_performance",
            Self::Performance => "sunrise_video_plus.preset.performance",
            Self::Balanced => "sunrise_video_plus.preset.balanced",
            Self::Quality => "sunrise_video_plus.preset.quality",
            Self::Ultra => "sunrise_video_plus.preset.ultra",
            Self::Custom => "sunrise_video_plus.preset.custom",
        }
    }

    /// Next preset in the tier cycle, or `None` for [`Preset::Custom`] so custom tuning is never
    /// overwritten by a stray click.
    pub fn next(self) -> Option<Self> {
        match self {
            Self::FullPerformance => Some(Self::Performance),
            Self::Performance => Some(Self::Balanced),
            Self::Balanced => Some(Self::Quality),
            Self::Quality => Some(Self::Ultra),
            Self::Ultra => Some(Self::FullPerformance),
            Self::Custom => None,
        }
    }
}

struct Table {
    render_distance: u8,
    opaque_ice: bool,
    resolution_scale: u16,
    antialiasing: AntiAliasingMode,
    dither_cutout_mips: bool,
}

fn table(preset: Preset) -> Option<Table> {
    Some(match preset {
        Preset::FullPerformance => Table {
            render_distance: 6,
            opaque_ice: true,
            resolution_scale: 75,
            antialiasing: AntiAliasingMode::Off,
            dither_cutout_mips: false,
        },
        Preset::Performance => Table {
            render_distance: 8,
            opaque_ice: false,
            resolution_scale: 100,
            antialiasing: AntiAliasingMode::Off,
            dither_cutout_mips: false,
        },
        Preset::Balanced => Table {
            render_distance: 12,
            opaque_ice: false,
            resolution_scale: 100,
            antialiasing: AntiAliasingMode::Off,
            dither_cutout_mips: false,
        },
        Preset::Quality => Table {
            render_distance: 16,
            opaque_ice: false,
            resolution_scale: 100,
            antialiasing: AntiAliasingMode::Fxaa,
            dither_cutout_mips: false,
        },
        Preset::Ultra => Table {
            render_distance: 24,
            opaque_ice: false,
            resolution_scale: 100,
            antialiasing: AntiAliasingMode::Fxaa,
            dither_cutout_mips: true,
        },
        Preset::Custom => return None,
    })
}

/// Build the sparse patches for `preset`. Returns `None` for `Preset::Custom`.
pub fn patches_for(preset: Preset) -> Option<(VanillaVideoOptionsChange, RenderControlsChange)> {
    let t = table(preset)?;
    let mut vanilla = VanillaVideoOptionsChange::default();
    vanilla.render_distance = Some(t.render_distance);

    let mut render = RenderControlsChange::default();
    render.opaque_ice = Some(t.opaque_ice);
    render.resolution_scale = Some(t.resolution_scale);
    render.antialiasing = Some(t.antialiasing);
    render.dither_cutout_mips = Some(t.dither_cutout_mips);

    Some((vanilla, render))
}

/// Apply `preset` through the typed sparse-patch host methods.
pub fn apply_preset(preset: Preset, host: &mut dyn ClientHost) {
    if let Some((vanilla, render)) = patches_for(preset) {
        host.apply_vanilla_video_options(&vanilla);
        host.apply_render_controls(&render);
    }
}

/// Infer which preset matches the current state, or [`Preset::Custom`] if none matches.
pub fn detect_preset(render: &RenderControlsState, render_distance: i32) -> Preset {
    for preset in [
        Preset::FullPerformance,
        Preset::Performance,
        Preset::Balanced,
        Preset::Quality,
        Preset::Ultra,
    ] {
        if let Some(t) = table(preset)
            && render_distance == i32::from(t.render_distance)
            && render.opaque_ice == t.opaque_ice
            && render.resolution_scale == t.resolution_scale
            && render.antialiasing == t.antialiasing
            && render.dither_cutout_mips == t.dither_cutout_mips
        {
            return preset;
        }
    }
    Preset::Custom
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_patches_match_independent_tier_table_and_custom_does_not_cycle() {
        let expected = [
            (
                Preset::FullPerformance,
                6_u8,
                true,
                75_u16,
                AntiAliasingMode::Off,
                false,
            ),
            (
                Preset::Performance,
                8,
                false,
                100,
                AntiAliasingMode::Off,
                false,
            ),
            (
                Preset::Balanced,
                12,
                false,
                100,
                AntiAliasingMode::Off,
                false,
            ),
            (
                Preset::Quality,
                16,
                false,
                100,
                AntiAliasingMode::Fxaa,
                false,
            ),
            (Preset::Ultra, 24, false, 100, AntiAliasingMode::Fxaa, true),
        ];

        for (preset, rd, opaque_ice, res_scale, aa, dither) in expected {
            let (vanilla, render) = patches_for(preset).expect("non-custom preset");
            assert_eq!(vanilla.render_distance, Some(rd));
            assert_eq!(render.opaque_ice, Some(opaque_ice));
            assert_eq!(render.resolution_scale, Some(res_scale));
            assert_eq!(render.antialiasing, Some(aa));
            assert_eq!(render.dither_cutout_mips, Some(dither));
            // Unrelated controls stay None.
            assert!(render.cave_culling.is_none());
            assert!(render.entity_culling.is_none());
            assert!(render.particle_culling.is_none());
            assert!(render.gpu_culling.is_none());
            assert!(render.leaf_culling.is_none());
            assert!(render.translucent_batching.is_none());
            assert!(render.hdr.is_none());
            assert!(render.workers.is_none());
            assert!(render.present_mode.is_none());
            assert!(render.pacing.is_none());
            assert!(render.battery_mode.is_none());
            assert!(render.animated_textures.is_none());
            assert!(render.sky.is_none());
            assert!(render.fog.is_none());
            assert!(render.weather.is_none());
            assert!(render.dynamic_lights.is_none());
            assert!(render.hide_block_particles.is_none());

            // Independent state construction matches detect_preset.
            let mut state = RenderControlsState::default();
            state.opaque_ice = opaque_ice;
            state.resolution_scale = res_scale;
            state.antialiasing = aa;
            state.dither_cutout_mips = dither;
            assert_eq!(detect_preset(&state, i32::from(rd)), preset);
        }

        // Custom state does not match any tier and does not cycle.
        let mut custom = RenderControlsState::default();
        custom.resolution_scale = 85;
        assert_eq!(detect_preset(&custom, 12), Preset::Custom);
        assert!(patches_for(Preset::Custom).is_none());
        assert_eq!(Preset::Custom.next(), None);
    }
}
