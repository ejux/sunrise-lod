//! Video+ tabbed settings screen built on `ContainerObjectSelectionList` and `Slider`.
//!
//! Mounts a 5-tab header (`General`, `Quality`, `Performance`, `Advanced`, `HDR`), a scrolled
//! `ContainerObjectSelectionList` of `Slider`s and vanilla nine-sliced option buttons, and a
//! `Done` button returning to the originating parent screen (`VideoSettingsScreen`).

use crate::MOD_ID;
use crate::presets;
use mod_api::client::widgets::{
    Button, ContainerListEntry, ContainerObjectSelectionList, DEFAULT_OPTIONS_ROW_HEIGHT,
    ScreenWidget, ScreenWidgets, Slider,
};
use mod_api::{
    AntiAliasingMode, ClientHost, DrawContext, EntityCullingOption, FrameGenerationMode,
    FramePacingOption, GpuCullingOption, GpuCullingSupport, HdrOutputOption, LeafCullingOption,
    ParticleCullingOption, PresentModeOption, RenderControlsChange, ScreenTarget, Text,
    UpscalingMode, VanillaVideoOptionsChange,
};
use std::sync::{Arc, Mutex};

const ROW_W: f32 = 310.0;
const HALF_W: f32 = 150.0;
const RIGHT_X: f32 = 160.0;
const CTRL_H: f32 = 20.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tab {
    #[default]
    General,
    Quality,
    Performance,
    Advanced,
    Hdr,
}

impl Tab {
    pub const ALL: [Self; 5] = [
        Self::General,
        Self::Quality,
        Self::Performance,
        Self::Advanced,
        Self::Hdr,
    ];

    pub const fn lang_key(self) -> &'static str {
        match self {
            Self::General => "sunrise_video_plus.tab.general",
            Self::Quality => "sunrise_video_plus.tab.quality",
            Self::Performance => "sunrise_video_plus.tab.performance",
            Self::Advanced => "sunrise_video_plus.tab.advanced",
            Self::Hdr => "sunrise_video_plus.tab.hdr",
        }
    }
}

/// Shared UI state for the Video+ screen (only mutated on user interaction, never per frame).
#[derive(Default)]
pub struct ScreenState {
    pub tab: Tab,
    pub size: [f32; 2],
    pub in_world: bool,
}

fn tr(key: &str) -> Text {
    Text::translate(key, vec![])
}

fn tr_arg(key: &str, arg: impl Into<String>) -> Text {
    Text::translate(key, vec![Text::literal(arg.into())])
}

fn option_label(key: &str, value: Text) -> Text {
    Text::translate("options.generic_value", vec![tr(key), value])
}

fn on_off(on: bool) -> Text {
    tr(if on { "options.on" } else { "options.off" })
}

/// A vanilla nine-sliced option button mounted inside a `ContainerObjectSelectionList` row.
struct OptionRowButton {
    rect: [f32; 4],
    label: Text,
    active: bool,
    on_press: Box<dyn FnMut(&mut dyn ClientHost) + Send + 'static>,
}

impl OptionRowButton {
    fn new(
        rect: [f32; 4],
        label: Text,
        on_press: impl FnMut(&mut dyn ClientHost) + Send + 'static,
    ) -> Self {
        Self {
            rect,
            label,
            active: true,
            on_press: Box::new(on_press),
        }
    }

    fn active(mut self, active: bool) -> Self {
        self.active = active;
        self
    }

    fn trigger(&mut self, host: &mut dyn ClientHost) {
        if self.active {
            (self.on_press)(host);
        }
    }
}

impl ScreenWidget for OptionRowButton {
    fn bounds(&self) -> [f32; 4] {
        self.rect
    }

    fn active(&self) -> bool {
        self.active
    }

    fn render(
        &mut self,
        _host: &dyn ClientHost,
        draw: &mut dyn DrawContext,
        _mouse: [f32; 2],
        hovered: bool,
        focused: bool,
        _partial_tick: f32,
    ) {
        let sprite = if !self.active {
            "widget/button_disabled"
        } else if hovered || focused {
            "widget/button_highlighted"
        } else {
            "widget/button"
        };
        draw.gui_nine_slice(sprite, self.rect, 0xFFFF_FFFF);
        let color = if self.active {
            0xFFFF_FFFF
        } else {
            0xFFA0_A0A0
        };
        let text_rect = [
            self.rect[0] + 4.0,
            self.rect[1],
            (self.rect[2] - 8.0).max(0.0),
            self.rect[3],
        ];
        let _ = draw.scrolling_text(&self.label, text_rect, color);
    }

    fn mouse_clicked(
        &mut self,
        host: &mut dyn ClientHost,
        mouse: [f32; 2],
        button: i32,
        _modifiers: u32,
        _double_click: bool,
    ) -> bool {
        if button != 0 || !self.active {
            return false;
        }
        let [x, y, w, h] = self.rect;
        if mouse[0] < x || mouse[1] < y || mouse[0] >= x + w || mouse[1] >= y + h {
            return false;
        }
        self.trigger(host);
        true
    }

    fn key_pressed(
        &mut self,
        host: &mut dyn ClientHost,
        key: &str,
        _repeat: bool,
        _modifiers: u32,
    ) -> bool {
        if !self.active {
            return false;
        }
        if matches!(
            key,
            "key.keyboard.enter" | "key.keyboard.keypad.enter" | "key.keyboard.space"
        ) {
            self.trigger(host);
            return true;
        }
        false
    }
}

fn pair_entries(controls: Vec<Box<dyn ScreenWidget>>) -> Vec<ContainerListEntry> {
    let mut rows = Vec::new();
    let mut iter = controls.into_iter();
    while let Some(left) = iter.next() {
        if let Some(right) = iter.next() {
            rows.push(ContainerListEntry::new(vec![left, right]));
        } else {
            rows.push(ContainerListEntry::new(vec![left]));
        }
    }
    rows
}

fn rect_for(slot: usize) -> [f32; 4] {
    if slot.is_multiple_of(2) {
        [0.0, 2.0, HALF_W, CTRL_H]
    } else {
        [RIGHT_X, 2.0, HALF_W, CTRL_H]
    }
}

fn rebuild_in_place(host: &mut dyn ClientHost, state: &Arc<Mutex<ScreenState>>) {
    let (tab, size, in_world) = {
        let g = state.lock().unwrap_or_else(|e| e.into_inner());
        (g.tab, g.size, g.in_world)
    };
    let render = host.render_controls();
    let caps = host.render_control_capabilities();
    let vanilla = host.graphics_options();

    let Some(widgets) = host.screen_widgets() else {
        return;
    };
    let existing: Vec<_> = widgets.children().iter().map(|c| c.id).collect();
    for id in existing {
        widgets.remove(id);
    }
    mount_widgets(widgets, state, tab, size, in_world, render, caps, vanilla);
}

/// Mount all widgets for the Video+ screen (called from `screen_init_post` and on in-place tab
/// switches / option refreshes).
pub fn mount_from_init(
    host: &dyn ClientHost,
    widgets: &mut dyn ScreenWidgets,
    state: &Arc<Mutex<ScreenState>>,
    screen_rect: [f32; 4],
    in_world: bool,
) {
    let size = [screen_rect[2].max(320.0), screen_rect[3].max(200.0)];
    let tab = {
        let mut g = state.lock().unwrap_or_else(|e| e.into_inner());
        g.size = size;
        g.in_world = in_world;
        g.tab
    };
    let render = host.render_controls();
    let caps = host.render_control_capabilities();
    let vanilla = host.graphics_options();
    mount_widgets(widgets, state, tab, size, in_world, render, caps, vanilla);
}

#[allow(clippy::too_many_arguments)]
fn mount_widgets(
    widgets: &mut dyn ScreenWidgets,
    state: &Arc<Mutex<ScreenState>>,
    tab: Tab,
    size: [f32; 2],
    in_world: bool,
    render: mod_api::RenderControlsState,
    caps: mod_api::RenderControlCapabilities,
    vanilla: mod_api::ClientGraphicsOptions,
) {
    let [w, h] = size;
    let cx = (w * 0.5).floor();

    // Top tab bar (5 tabs centered above the scrolled list, shrinking cleanly on 320-wide screens).
    let tab_gap = 4.0;
    let count = Tab::ALL.len() as f32;
    let max_tab_w = ((w - 16.0 - (count - 1.0) * tab_gap) / count)
        .floor()
        .max(48.0);
    let tab_w = 78.0_f32.min(max_tab_w);
    let total_w = count * tab_w + (count - 1.0) * tab_gap;
    let start_x = ((w - total_w) * 0.5).floor();
    for (idx, t) in Tab::ALL.iter().copied().enumerate() {
        let x = start_x + idx as f32 * (tab_w + tab_gap);
        let st = Arc::clone(state);
        let btn = Button::new([x, 22.0, tab_w, 20.0], tr(t.lang_key()), move |_, host| {
            {
                let mut g = st.lock().unwrap_or_else(|e| e.into_inner());
                g.tab = t;
            }
            rebuild_in_place(host, &st);
        })
        .active(t != tab);
        widgets.add_button(btn);
    }

    // Scrolled list of interactive controls built on ContainerObjectSelectionList + Slider.
    let list_top = 48.0;
    let list_h = (h - list_top - 36.0).max(60.0);
    let entries = build_tab_entries(tab, state, render, caps, vanilla);
    let list =
        ContainerObjectSelectionList::new([0.0, list_top, w, list_h], DEFAULT_OPTIONS_ROW_HEIGHT)
            .row_width(ROW_W)
            .menu_background(in_world, true)
            .entries(entries);
    widgets.add_widget(Box::new(list));

    // Bottom Done button returning to originating Video Settings.
    widgets.add_button(Button::new(
        [cx - 100.0, h - 27.0, 200.0, 20.0],
        tr("gui.done"),
        |_, host| {
            host.mod_screen_close(MOD_ID);
        },
    ));
}

fn build_tab_entries(
    tab: Tab,
    state: &Arc<Mutex<ScreenState>>,
    r: mod_api::RenderControlsState,
    caps: mod_api::RenderControlCapabilities,
    v: mod_api::ClientGraphicsOptions,
) -> Vec<ContainerListEntry> {
    match tab {
        Tab::General => build_general(state, r, v),
        Tab::Quality => build_quality(state, r),
        Tab::Performance => build_performance(state, r, caps),
        Tab::Advanced => build_advanced(state, r, caps),
        Tab::Hdr => build_hdr(state, r, caps),
    }
}

fn build_general(
    state: &Arc<Mutex<ScreenState>>,
    r: mod_api::RenderControlsState,
    v: mod_api::ClientGraphicsOptions,
) -> Vec<ContainerListEntry> {
    let preset = presets::detect_preset(&r, v.render_distance);
    let next_preset = preset.next();
    let st = Arc::clone(state);
    let preset_btn = OptionRowButton::new(
        [0.0, 2.0, ROW_W, CTRL_H],
        option_label("sunrise_video_plus.preset", tr(preset.lang_key())),
        move |host| {
            if let Some(next) = next_preset {
                presets::apply_preset(next, host);
                rebuild_in_place(host, &st);
            }
        },
    )
    .active(next_preset.is_some());

    let rd_slider = Slider::new(
        [0.0, 2.0, ROW_W, CTRL_H],
        2.0,
        128.0,
        1.0,
        f64::from(v.render_distance.clamp(2, 128)),
        tr("sunrise_video_plus.render_distance"),
    )
    .label_format(|val| {
        option_label(
            "sunrise_video_plus.render_distance",
            tr_arg(
                "sunrise_video_plus.value.chunks",
                format!("{}", val.round() as i32),
            ),
        )
    })
    .on_change(|val, host| {
        let mut change = VanillaVideoOptionsChange::default();
        change.render_distance = Some(val.round().clamp(2.0, 128.0) as u8);
        host.apply_vanilla_video_options(&change);
    });

    vec![
        ContainerListEntry::single(preset_btn),
        ContainerListEntry::single(rd_slider),
    ]
}

fn toggle_btn(
    slot: usize,
    key: &'static str,
    current: bool,
    state: &Arc<Mutex<ScreenState>>,
    apply: impl Fn(bool) -> RenderControlsChange + Send + 'static,
) -> Box<dyn ScreenWidget> {
    let st = Arc::clone(state);
    Box::new(OptionRowButton::new(
        rect_for(slot),
        option_label(key, on_off(current)),
        move |host| {
            host.apply_render_controls(&apply(!current));
            rebuild_in_place(host, &st);
        },
    ))
}

fn build_quality(
    state: &Arc<Mutex<ScreenState>>,
    r: mod_api::RenderControlsState,
) -> Vec<ContainerListEntry> {
    let mut controls: Vec<Box<dyn ScreenWidget>> = Vec::new();

    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.sky",
        r.sky,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.sky = Some(v);
            c
        },
    ));
    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.fog",
        r.fog,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.fog = Some(v);
            c
        },
    ));
    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.weather",
        r.weather,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.weather = Some(v);
            c
        },
    ));
    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.animated_textures",
        r.animated_textures,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.animated_textures = Some(v);
            c
        },
    ));
    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.dither_cutout_mips",
        r.dither_cutout_mips,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.dither_cutout_mips = Some(v);
            c
        },
    ));
    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.dynamic_lights",
        r.dynamic_lights,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.dynamic_lights = Some(v);
            c
        },
    ));
    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.hide_block_particles",
        r.hide_block_particles,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.hide_block_particles = Some(v);
            c
        },
    ));

    let res_slot = controls.len();
    controls.push(Box::new(
        Slider::new(
            rect_for(res_slot),
            50.0,
            200.0,
            5.0,
            f64::from(r.resolution_scale),
            tr("sunrise_video_plus.resolution_scale"),
        )
        .label_format(|val| {
            option_label(
                "sunrise_video_plus.resolution_scale",
                tr_arg(
                    "sunrise_video_plus.value.percent",
                    format!("{}", val.round() as u16),
                ),
            )
        })
        .on_change(|val, host| {
            let mut c = RenderControlsChange::default();
            c.resolution_scale = Some(val.round().clamp(50.0, 200.0) as u16);
            host.apply_render_controls(&c);
        }),
    ));

    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.dynamic_resolution",
        r.dynamic_resolution,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.dynamic_resolution = Some(v);
            c
        },
    ));

    let fps_slot = controls.len();
    controls.push(Box::new(
        Slider::new(
            rect_for(fps_slot),
            30.0,
            240.0,
            5.0,
            f64::from(r.target_fps),
            tr("sunrise_video_plus.target_fps"),
        )
        .active(r.dynamic_resolution)
        .label_format(|val| {
            option_label(
                "sunrise_video_plus.target_fps",
                tr_arg(
                    "sunrise_video_plus.value.fps",
                    format!("{}", val.round() as u16),
                ),
            )
        })
        .on_change(|val, host| {
            let mut c = RenderControlsChange::default();
            c.target_fps = Some(val.round().clamp(30.0, 240.0) as u16);
            host.apply_render_controls(&c);
        }),
    ));

    // Anti-Aliasing cycle
    let aa_slot = controls.len();
    let aa_key = match r.antialiasing {
        AntiAliasingMode::Off => "sunrise_video_plus.antialiasing.off",
        AntiAliasingMode::Fxaa => "sunrise_video_plus.antialiasing.fxaa",
        AntiAliasingMode::Taa => "sunrise_video_plus.antialiasing.taa",
    };
    let st = Arc::clone(state);
    controls.push(Box::new(OptionRowButton::new(
        rect_for(aa_slot),
        option_label("sunrise_video_plus.antialiasing", tr(aa_key)),
        move |host| {
            let mut c = RenderControlsChange::default();
            c.antialiasing = Some(match r.antialiasing {
                AntiAliasingMode::Off => AntiAliasingMode::Fxaa,
                AntiAliasingMode::Fxaa => AntiAliasingMode::Taa,
                AntiAliasingMode::Taa => AntiAliasingMode::Off,
            });
            host.apply_render_controls(&c);
            rebuild_in_place(host, &st);
        },
    )));

    // TAA Upscaling cycle
    let up_slot = controls.len();
    let up_key = match r.upscaling {
        UpscalingMode::Native => "sunrise_video_plus.upscaling.native",
        UpscalingMode::Quality => "sunrise_video_plus.upscaling.quality",
        UpscalingMode::Balanced => "sunrise_video_plus.upscaling.balanced",
        UpscalingMode::Performance => "sunrise_video_plus.upscaling.performance",
        UpscalingMode::UltraPerformance => "sunrise_video_plus.upscaling.ultra_performance",
    };
    let st = Arc::clone(state);
    controls.push(Box::new(
        OptionRowButton::new(
            rect_for(up_slot),
            option_label("sunrise_video_plus.upscaling", tr(up_key)),
            move |host| {
                let mut c = RenderControlsChange::default();
                c.upscaling = Some(match r.upscaling {
                    UpscalingMode::Native => UpscalingMode::Quality,
                    UpscalingMode::Quality => UpscalingMode::Balanced,
                    UpscalingMode::Balanced => UpscalingMode::Performance,
                    UpscalingMode::Performance => UpscalingMode::UltraPerformance,
                    UpscalingMode::UltraPerformance => UpscalingMode::Native,
                });
                host.apply_render_controls(&c);
                rebuild_in_place(host, &st);
            },
        )
        .active(r.antialiasing == AntiAliasingMode::Taa),
    ));

    // Upscaling sharpness
    let sharp_slot = controls.len();
    controls.push(Box::new(
        Slider::new(
            rect_for(sharp_slot),
            0.0,
            100.0,
            5.0,
            f64::from(r.upscaling_sharpness),
            tr("sunrise_video_plus.upscaling_sharpness"),
        )
        .active(r.antialiasing == AntiAliasingMode::Taa && r.upscaling != UpscalingMode::Native)
        .label_format(|val| {
            option_label(
                "sunrise_video_plus.upscaling_sharpness",
                tr_arg(
                    "sunrise_video_plus.value.percent",
                    format!("{}", val.round() as u8),
                ),
            )
        })
        .on_change(|val, host| {
            let mut c = RenderControlsChange::default();
            c.upscaling_sharpness = Some(val.round().clamp(0.0, 100.0) as u8);
            host.apply_render_controls(&c);
        }),
    ));

    // Screenshot quality (1x/2x/4x/8x)
    let sq_slot = controls.len();
    let st = Arc::clone(state);
    controls.push(Box::new(OptionRowButton::new(
        rect_for(sq_slot),
        option_label(
            "sunrise_video_plus.screenshot_quality",
            Text::literal(format!("{}x", r.screenshot_quality)),
        ),
        move |host| {
            let mut c = RenderControlsChange::default();
            c.screenshot_quality = Some(match r.screenshot_quality {
                1 => 2,
                2 => 4,
                4 => 8,
                _ => 1,
            });
            host.apply_render_controls(&c);
            rebuild_in_place(host, &st);
        },
    )));

    // Frame Generation
    let fg_slot = controls.len();
    let fg_key = match r.frame_generation {
        FrameGenerationMode::Off => "sunrise_video_plus.frame_generation.off",
        FrameGenerationMode::Fsr31 => "sunrise_video_plus.frame_generation.fsr31",
    };
    let st = Arc::clone(state);
    controls.push(Box::new(OptionRowButton::new(
        rect_for(fg_slot),
        option_label("sunrise_video_plus.frame_generation", tr(fg_key)),
        move |host| {
            let mut c = RenderControlsChange::default();
            c.frame_generation = Some(match r.frame_generation {
                FrameGenerationMode::Off => FrameGenerationMode::Fsr31,
                FrameGenerationMode::Fsr31 => FrameGenerationMode::Off,
            });
            host.apply_render_controls(&c);
            rebuild_in_place(host, &st);
        },
    )));

    pair_entries(controls)
}

fn build_performance(
    state: &Arc<Mutex<ScreenState>>,
    r: mod_api::RenderControlsState,
    caps: mod_api::RenderControlCapabilities,
) -> Vec<ContainerListEntry> {
    let mut controls: Vec<Box<dyn ScreenWidget>> = Vec::new();

    let cu_slot = controls.len();
    controls.push(Box::new(
        Slider::new(
            rect_for(cu_slot),
            0.0,
            64.0,
            1.0,
            f64::from(r.chunk_updates.min(64)),
            tr("sunrise_video_plus.chunk_updates"),
        )
        .label_format(|val| {
            let n = val.round() as u16;
            option_label(
                "sunrise_video_plus.chunk_updates",
                if n == 0 {
                    tr("sunrise_video_plus.value.unlimited")
                } else {
                    Text::literal(n.to_string())
                },
            )
        })
        .on_change(|val, host| {
            let mut c = RenderControlsChange::default();
            c.chunk_updates = Some(val.round().clamp(0.0, 64.0) as u16);
            host.apply_render_controls(&c);
        }),
    ));

    let ub_slot = controls.len();
    controls.push(Box::new(
        Slider::new(
            rect_for(ub_slot),
            0.0,
            4096.0,
            128.0,
            f64::from(r.upload_budget_kib.min(4096)),
            tr("sunrise_video_plus.upload_budget"),
        )
        .label_format(|val| {
            let n = val.round() as u32;
            option_label(
                "sunrise_video_plus.upload_budget",
                if n == 0 {
                    tr("sunrise_video_plus.value.unlimited")
                } else {
                    Text::literal(n.to_string())
                },
            )
        })
        .on_change(|val, host| {
            let mut c = RenderControlsChange::default();
            c.upload_budget_kib = Some(val.round().clamp(0.0, 4096.0) as u32);
            host.apply_render_controls(&c);
        }),
    ));

    let wk_slot = controls.len();
    controls.push(Box::new(
        Slider::new(
            rect_for(wk_slot),
            0.0,
            16.0,
            1.0,
            f64::from(r.workers.min(16)),
            tr("sunrise_video_plus.workers"),
        )
        .label_format(|val| {
            let n = val.round() as u16;
            option_label(
                "sunrise_video_plus.workers",
                if n == 0 {
                    tr("sunrise_video_plus.value.auto")
                } else {
                    Text::literal(n.to_string())
                },
            )
        })
        .on_change(|val, host| {
            let mut c = RenderControlsChange::default();
            c.workers = Some(val.round().clamp(0.0, 16.0) as u16);
            host.apply_render_controls(&c);
        }),
    ));

    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.cave_culling",
        r.cave_culling,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.cave_culling = Some(v);
            c
        },
    ));

    let gpu_slot = controls.len();
    let gpu_key = match r.gpu_culling {
        GpuCullingOption::Off => "sunrise_video_plus.gpu_culling.off",
        GpuCullingOption::On => "sunrise_video_plus.gpu_culling.on",
        GpuCullingOption::Auto => "sunrise_video_plus.gpu_culling.auto",
    };
    let st = Arc::clone(state);
    controls.push(Box::new(
        OptionRowButton::new(
            rect_for(gpu_slot),
            option_label("sunrise_video_plus.gpu_culling", tr(gpu_key)),
            move |host| {
                let mut c = RenderControlsChange::default();
                c.gpu_culling = Some(match r.gpu_culling {
                    GpuCullingOption::Off => GpuCullingOption::On,
                    GpuCullingOption::On => GpuCullingOption::Auto,
                    GpuCullingOption::Auto => GpuCullingOption::Off,
                });
                host.apply_render_controls(&c);
                rebuild_in_place(host, &st);
            },
        )
        .active(caps.gpu_culling == GpuCullingSupport::Offered),
    ));

    let ec_slot = controls.len();
    let ec_key = match r.entity_culling {
        EntityCullingOption::Off => "sunrise_video_plus.entity_culling.off",
        EntityCullingOption::Synchronous => "sunrise_video_plus.entity_culling.sync",
        EntityCullingOption::Asynchronous => "sunrise_video_plus.entity_culling.async",
    };
    let st = Arc::clone(state);
    controls.push(Box::new(OptionRowButton::new(
        rect_for(ec_slot),
        option_label("sunrise_video_plus.entity_culling", tr(ec_key)),
        move |host| {
            let mut c = RenderControlsChange::default();
            c.entity_culling = Some(match r.entity_culling {
                EntityCullingOption::Off => EntityCullingOption::Synchronous,
                EntityCullingOption::Synchronous => EntityCullingOption::Asynchronous,
                EntityCullingOption::Asynchronous => EntityCullingOption::Off,
            });
            host.apply_render_controls(&c);
            rebuild_in_place(host, &st);
        },
    )));

    let ep_slot = controls.len();
    controls.push(Box::new(
        Slider::new(
            rect_for(ep_slot),
            0.0,
            512.0,
            16.0,
            f64::from(r.entity_culling_precheck.min(512)),
            tr("sunrise_video_plus.entity_culling_precheck"),
        )
        .on_change(|val, host| {
            let mut c = RenderControlsChange::default();
            c.entity_culling_precheck = Some(val.round().clamp(0.0, 512.0) as u16);
            host.apply_render_controls(&c);
        }),
    ));

    let pc_slot = controls.len();
    let pc_key = match r.particle_culling {
        ParticleCullingOption::Off => "sunrise_video_plus.particle_culling.off",
        ParticleCullingOption::Synchronous => "sunrise_video_plus.particle_culling.sync",
        ParticleCullingOption::Asynchronous => "sunrise_video_plus.particle_culling.async",
    };
    let st = Arc::clone(state);
    controls.push(Box::new(OptionRowButton::new(
        rect_for(pc_slot),
        option_label("sunrise_video_plus.particle_culling", tr(pc_key)),
        move |host| {
            let mut c = RenderControlsChange::default();
            c.particle_culling = Some(match r.particle_culling {
                ParticleCullingOption::Off => ParticleCullingOption::Synchronous,
                ParticleCullingOption::Synchronous => ParticleCullingOption::Asynchronous,
                ParticleCullingOption::Asynchronous => ParticleCullingOption::Off,
            });
            host.apply_render_controls(&c);
            rebuild_in_place(host, &st);
        },
    )));

    let lc_slot = controls.len();
    let lc_key = match r.leaf_culling {
        LeafCullingOption::Off => "sunrise_video_plus.leaf_culling.off",
        LeafCullingOption::Hidden => "sunrise_video_plus.leaf_culling.hidden",
        LeafCullingOption::Solid => "sunrise_video_plus.leaf_culling.solid",
        LeafCullingOption::SolidAggressive => "sunrise_video_plus.leaf_culling.solid_aggressive",
        LeafCullingOption::Hollow => "sunrise_video_plus.leaf_culling.hollow",
    };
    let st = Arc::clone(state);
    controls.push(Box::new(OptionRowButton::new(
        rect_for(lc_slot),
        option_label("sunrise_video_plus.leaf_culling", tr(lc_key)),
        move |host| {
            let mut c = RenderControlsChange::default();
            c.leaf_culling = Some(match r.leaf_culling {
                LeafCullingOption::Off => LeafCullingOption::Hidden,
                LeafCullingOption::Hidden => LeafCullingOption::Solid,
                LeafCullingOption::Solid => LeafCullingOption::SolidAggressive,
                LeafCullingOption::SolidAggressive => LeafCullingOption::Hollow,
                LeafCullingOption::Hollow => LeafCullingOption::Off,
            });
            host.apply_render_controls(&c);
            rebuild_in_place(host, &st);
        },
    )));

    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.opaque_ice",
        r.opaque_ice,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.opaque_ice = Some(v);
            c
        },
    ));
    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.cache_shulker_boxes",
        r.cache_shulker_boxes,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.cache_shulker_boxes = Some(v);
            c
        },
    ));
    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.cache_signs",
        r.cache_signs,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.cache_signs = Some(v);
            c
        },
    ));
    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.cache_decorated_pots",
        r.cache_decorated_pots,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.cache_decorated_pots = Some(v);
            c
        },
    ));
    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.cache_bells",
        r.cache_bells,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.cache_bells = Some(v);
            c
        },
    ));
    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.cache_chests",
        r.cache_chests,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.cache_chests = Some(v);
            c
        },
    ));
    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.cache_banners",
        r.cache_banners,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.cache_banners = Some(v);
            c
        },
    ));
    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.cache_copper_golem_statues",
        r.cache_copper_golem_statues,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.cache_copper_golem_statues = Some(v);
            c
        },
    ));
    controls.push(toggle_btn(
        controls.len(),
        "sunrise_video_plus.battery_mode",
        r.battery_mode,
        state,
        |v| {
            let mut c = RenderControlsChange::default();
            c.battery_mode = Some(v);
            c
        },
    ));

    pair_entries(controls)
}

fn build_advanced(
    state: &Arc<Mutex<ScreenState>>,
    r: mod_api::RenderControlsState,
    caps: mod_api::RenderControlCapabilities,
) -> Vec<ContainerListEntry> {
    let mut controls: Vec<Box<dyn ScreenWidget>> = Vec::new();

    let pm_key = match r.present_mode {
        PresentModeOption::Auto => "sunrise_video_plus.present_mode.auto",
        PresentModeOption::Fifo => "sunrise_video_plus.present_mode.fifo",
        PresentModeOption::Mailbox => "sunrise_video_plus.present_mode.mailbox",
        PresentModeOption::Immediate => "sunrise_video_plus.present_mode.immediate",
    };
    let st = Arc::clone(state);
    controls.push(Box::new(OptionRowButton::new(
        rect_for(0),
        option_label("sunrise_video_plus.present_mode", tr(pm_key)),
        move |host| {
            let mut c = RenderControlsChange::default();
            c.present_mode = Some(match r.present_mode {
                PresentModeOption::Auto => PresentModeOption::Fifo,
                PresentModeOption::Fifo => PresentModeOption::Mailbox,
                PresentModeOption::Mailbox => PresentModeOption::Immediate,
                PresentModeOption::Immediate => PresentModeOption::Auto,
            });
            host.apply_render_controls(&c);
            rebuild_in_place(host, &st);
        },
    )));

    let pace_key = match r.pacing {
        FramePacingOption::Efficient => "sunrise_video_plus.pacing.efficient",
        FramePacingOption::Precise => "sunrise_video_plus.pacing.precise",
    };
    let st = Arc::clone(state);
    controls.push(Box::new(OptionRowButton::new(
        rect_for(1),
        option_label("sunrise_video_plus.pacing", tr(pace_key)),
        move |host| {
            let mut c = RenderControlsChange::default();
            c.pacing = Some(match r.pacing {
                FramePacingOption::Efficient => FramePacingOption::Precise,
                FramePacingOption::Precise => FramePacingOption::Efficient,
            });
            host.apply_render_controls(&c);
            rebuild_in_place(host, &st);
        },
    )));

    let st = Arc::clone(state);
    controls.push(Box::new(
        OptionRowButton::new(
            rect_for(2),
            option_label(
                "sunrise_video_plus.translucent_batching",
                on_off(r.translucent_batching && caps.translucent_batching_offered),
            ),
            move |host| {
                let mut c = RenderControlsChange::default();
                c.translucent_batching = Some(!r.translucent_batching);
                host.apply_render_controls(&c);
                rebuild_in_place(host, &st);
            },
        )
        .active(caps.translucent_batching_offered),
    ));

    pair_entries(controls)
}

fn build_hdr(
    state: &Arc<Mutex<ScreenState>>,
    r: mod_api::RenderControlsState,
    caps: mod_api::RenderControlCapabilities,
) -> Vec<ContainerListEntry> {
    let mut controls: Vec<Box<dyn ScreenWidget>> = Vec::new();

    let hdr_key = match r.hdr {
        HdrOutputOption::Off => "sunrise_video_plus.hdr.off",
        HdrOutputOption::On => "sunrise_video_plus.hdr.on",
        HdrOutputOption::Auto => "sunrise_video_plus.hdr.auto",
    };
    let st = Arc::clone(state);
    controls.push(Box::new(
        OptionRowButton::new(
            rect_for(controls.len()),
            option_label("sunrise_video_plus.hdr", tr(hdr_key)),
            move |host| {
                let mut c = RenderControlsChange::default();
                c.hdr = Some(match r.hdr {
                    HdrOutputOption::Off => HdrOutputOption::On,
                    HdrOutputOption::On => HdrOutputOption::Auto,
                    HdrOutputOption::Auto => HdrOutputOption::Off,
                });
                host.apply_render_controls(&c);
                rebuild_in_place(host, &st);
            },
        )
        .active(caps.hdr_offered && !caps.hdr_held),
    ));

    let st = Arc::clone(state);
    controls.push(Box::new(
        OptionRowButton::new(
            rect_for(controls.len()),
            option_label(
                "sunrise_video_plus.hdr_smooth_gradients",
                on_off(r.hdr_smooth_gradients && caps.wide_frame_supported),
            ),
            move |host| {
                let mut c = RenderControlsChange::default();
                c.hdr_smooth_gradients = Some(!r.hdr_smooth_gradients);
                host.apply_render_controls(&c);
                rebuild_in_place(host, &st);
            },
        )
        .active(caps.wide_frame_supported),
    ));

    // HDR Calibration opens via ordinary child-screen navigation (`ScreenTarget::HdrCalibration`).
    controls.push(Box::new(
        OptionRowButton::new(
            rect_for(controls.len()),
            tr("sunrise_video_plus.hdr_calibrate"),
            |host| {
                let _ = host.open_vanilla_screen_child(ScreenTarget::HdrCalibration);
            },
        )
        .active(caps.hdr_active),
    ));

    let st = Arc::clone(state);
    controls.push(Box::new(
        OptionRowButton::new(
            rect_for(controls.len()),
            option_label("sunrise_video_plus.hdr_lighting", on_off(r.hdr_lighting)),
            move |host| {
                let mut c = RenderControlsChange::default();
                c.hdr_lighting = Some(!r.hdr_lighting);
                host.apply_render_controls(&c);
                rebuild_in_place(host, &st);
            },
        )
        .active(caps.hdr_active && !caps.hdr_pack_lights),
    ));

    let peak_slot = controls.len();
    controls.push(Box::new(
        Slider::new(
            rect_for(peak_slot),
            0.0,
            4000.0,
            50.0,
            f64::from(r.hdr_peak.min(4000)),
            tr("sunrise_video_plus.hdr_peak"),
        )
        .active(caps.hdr_active)
        .label_format(|val| {
            let n = val.round() as u32;
            option_label(
                "sunrise_video_plus.hdr_peak",
                if n == 0 {
                    tr("sunrise_video_plus.value.auto")
                } else {
                    tr_arg("sunrise_video_plus.value.nits", n.to_string())
                },
            )
        })
        .on_change(|val, host| {
            let mut c = RenderControlsChange::default();
            c.hdr_peak = Some(val.round().clamp(0.0, 4000.0) as u32);
            host.apply_render_controls(&c);
        }),
    ));

    let pw_slot = controls.len();
    controls.push(Box::new(
        Slider::new(
            rect_for(pw_slot),
            0.0,
            1000.0,
            10.0,
            f64::from(r.hdr_paper_white.min(1000)),
            tr("sunrise_video_plus.hdr_paper_white"),
        )
        .active(caps.hdr_active)
        .label_format(|val| {
            let n = val.round() as u32;
            option_label(
                "sunrise_video_plus.hdr_paper_white",
                if n == 0 {
                    tr("sunrise_video_plus.value.auto")
                } else {
                    tr_arg("sunrise_video_plus.value.nits", n.to_string())
                },
            )
        })
        .on_change(|val, host| {
            let mut c = RenderControlsChange::default();
            c.hdr_paper_white = Some(val.round().clamp(0.0, 1000.0) as u32);
            host.apply_render_controls(&c);
        }),
    ));

    let ui_slot = controls.len();
    controls.push(Box::new(
        Slider::new(
            rect_for(ui_slot),
            0.0,
            1000.0,
            10.0,
            f64::from(r.hdr_ui_nits.min(1000)),
            tr("sunrise_video_plus.hdr_ui_brightness"),
        )
        .active(caps.hdr_active)
        .label_format(|val| {
            let n = val.round() as u32;
            option_label(
                "sunrise_video_plus.hdr_ui_brightness",
                if n == 0 {
                    tr("sunrise_video_plus.value.auto")
                } else {
                    tr_arg("sunrise_video_plus.value.nits", n.to_string())
                },
            )
        })
        .on_change(|val, host| {
            let mut c = RenderControlsChange::default();
            c.hdr_ui_nits = Some(val.round().clamp(0.0, 1000.0) as u32);
            host.apply_render_controls(&c);
        }),
    ));

    let bl_slot = controls.len();
    controls.push(Box::new(
        Slider::new(
            rect_for(bl_slot),
            0.0,
            50.0,
            1.0,
            f64::from(r.hdr_black_level.min(50)),
            tr("sunrise_video_plus.hdr_black_level"),
        )
        .active(caps.hdr_active)
        .label_format(|val| {
            let n = val.round() as u32;
            option_label(
                "sunrise_video_plus.hdr_black_level",
                if n == 0 {
                    tr("sunrise_video_plus.value.none")
                } else {
                    tr_arg(
                        "sunrise_video_plus.value.nits",
                        format!("{:.2}", n as f32 / 100.0),
                    )
                },
            )
        })
        .on_change(|val, host| {
            let mut c = RenderControlsChange::default();
            c.hdr_black_level = Some(val.round().clamp(0.0, 50.0) as u32);
            host.apply_render_controls(&c);
        }),
    ));

    pair_entries(controls)
}
