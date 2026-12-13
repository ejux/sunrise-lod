//! Client commands (`/ds` / `/distantsunrises`) and Controls keybind handling.
//!
//! Uses Sunrise's `register_client_commands` / `command` hooks and `Registrar::register_key_mapping`
//! so every action works in single-player, LAN, and multiplayer without needing a server-side mod.

use crate::config::{
    DhConfig, KEY_DISTANT_GENERATION, KEY_ENABLED, KEY_FOG_ENABLED, KEY_HORIZONTAL_QUALITY,
    KEY_RENDER_DISTANCE, KEY_SSAO_ENABLED, KEY_THREAD_PRESET, MOD_ID, ThreadPreset, setting_key,
};
use crate::render_bridge::{
    PIPELINE_OPAQUE, PIPELINE_PACK_SHADOW, PIPELINE_TRANSLUCENT, arena_usage, runtime, stats,
};
use mod_api::{
    ClientCommandRegistration, ClientHost, ClientSetupContext, Command, CommandArgumentValue,
    CommandInvocation, Identifier, KeyConflictContext, KeyRegistration, ModKeyMappingRef,
    Registrar, SettingValue, Text,
};
use std::sync::atomic::Ordering;

pub const KEYBIND_TOGGLE_RENDERING: &str = "toggle_rendering";
pub const KEYBIND_CYCLE_QUALITY: &str = "cycle_quality";
pub const KEYBIND_CLEAR_CACHE: &str = "clear_cache";

/// Register Controls keybinds for Distant Sunrises.
pub fn register_key_mappings(registrar: &mut dyn Registrar) {
    registrar.register_key_mapping(
        KeyRegistration::new(KEYBIND_TOGGLE_RENDERING, "key.keyboard.unknown")
            .label("distantsunrises.key.toggle_rendering")
            .category("distantsunrises.key.category")
            .context(KeyConflictContext::InGame),
    );
    registrar.register_key_mapping(
        KeyRegistration::new(KEYBIND_CYCLE_QUALITY, "key.keyboard.unknown")
            .label("distantsunrises.key.cycle_quality")
            .category("distantsunrises.key.category")
            .context(KeyConflictContext::InGame),
    );
    registrar.register_key_mapping(
        KeyRegistration::new(KEYBIND_CLEAR_CACHE, "key.keyboard.unknown")
            .label("distantsunrises.key.clear_cache")
            .category("distantsunrises.key.category")
            .context(KeyConflictContext::InGame),
    );
}

/// Resolved client key mapping handles cached after `client_setup`.
#[derive(Default)]
pub struct DhKeybinds {
    pub toggle_rendering: Option<ModKeyMappingRef>,
    pub cycle_quality: Option<ModKeyMappingRef>,
    pub clear_cache: Option<ModKeyMappingRef>,
}

impl DhKeybinds {
    pub fn resolve(host: &dyn ClientSetupContext) -> Self {
        Self {
            toggle_rendering: host.mod_key_mapping(MOD_ID, KEYBIND_TOGGLE_RENDERING).ok(),
            cycle_quality: host.mod_key_mapping(MOD_ID, KEYBIND_CYCLE_QUALITY).ok(),
            clear_cache: host.mod_key_mapping(MOD_ID, KEYBIND_CLEAR_CACHE).ok(),
        }
    }

    pub fn poll(&self, host: &mut dyn ClientHost) {
        if let Some(m) = self.toggle_rendering
            && m.consume_click(host).unwrap_or(false)
        {
            let now_enabled = toggle_enabled(host);
            let key = if now_enabled {
                "distantsunrises.command.toggled_on"
            } else {
                "distantsunrises.command.toggled_off"
            };
            let _ = host.set_overlay_message(Text::translate(key, Vec::new()), false);
        }

        if let Some(m) = self.cycle_quality
            && m.consume_click(host).unwrap_or(false)
        {
            let next = cycle_horizontal_quality(host);
            let label_key = quality_label_key(next);
            let _ = host.set_overlay_message(
                Text::translate(
                    "distantsunrises.command.quality_set",
                    vec![Text::translate(label_key, Vec::new())],
                ),
                false,
            );
        }

        if let Some(m) = self.clear_cache
            && m.consume_click(host).unwrap_or(false)
        {
            let cleared = clear_active_dimension_cache();
            let _ = host.set_overlay_message(
                Text::translate(
                    "distantsunrises.command.cleared",
                    vec![Text::literal(cleared.to_string())],
                ),
                false,
            );
        }
    }
}

fn write_setting(host: &mut dyn ClientHost, key_name: &str, value: SettingValue) {
    if let Some(key) = setting_key(key_name) {
        let _ = host.set_setting(key, value);
    }
}

/// Register client command completions and executors for `/ds` and `/distantsunrises`.
pub fn register_client_commands(commands: &mut Vec<ClientCommandRegistration>) {
    let usages = [
        "",
        " status",
        " stats",
        " toggle",
        " radius <chunks:integer>",
        " distance <chunks:integer>",
        " quality <preset:word>",
        " preset <preset:word>",
        " fog <mode:word>",
        " ssao <mode:word>",
        " gen <mode:word>",
        " threads <preset:word>",
        " clear",
        " remesh",
        " handoff",
        " fill-trace",
        " fill-trace <after:integer>",
        " help",
    ];
    for prefix in ["ds", "distantsunrises"] {
        for suffix in usages {
            commands.push(Command::new(&format!("{prefix}{suffix}")).executes_client(
                |host, inv| {
                    handle_client_invocation(host, inv);
                    Some(1)
                },
            ));
        }
    }
}

fn handle_client_invocation(host: &mut dyn ClientHost, inv: &CommandInvocation) {
    let sub = inv.literals.get(1).map(String::as_str).unwrap_or("status");
    let arg_owned = inv.arguments.first().and_then(|a| match &a.value {
        CommandArgumentValue::String(s) => Some(s.clone()),
        CommandArgumentValue::Integer(n) => Some(n.to_string()),
        _ => None,
    });
    dispatch_client_command(host, sub, arg_owned.as_deref());
}

fn dispatch_client_command(host: &mut dyn ClientHost, sub: &str, arg: Option<&str>) {
    match sub.to_ascii_lowercase().as_str() {
        "status" | "stats" => {
            send_status(host);
        }
        "fill-trace" => {
            // One line per planner rebuild after `after` (default all kept), then the open epoch.
            let after = arg.and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            for r in crate::fill_trace::rebuilds_after(after) {
                let line = format!("ds-fill-trace {}", crate::fill_trace::format_rebuild(&r));
                let _ = host.chat_line(Text::literal(line));
            }
            let e = crate::fill_trace::open_epoch();
            let _ = host.chat_line(Text::literal(format!(
                "ds-fill-trace open covered_evals={} cursor_skipped={} disk_resident={} scan_us={} {}",
                e.covered_evals,
                e.cursor_skipped,
                e.disk_resident,
                e.scan_us,
                crate::fill_trace::totals_line(),
            )));
        }
        "toggle" => {
            let enabled = toggle_enabled(host);
            let key = if enabled {
                "distantsunrises.command.toggled_on"
            } else {
                "distantsunrises.command.toggled_off"
            };
            let _ = host.chat_line(Text::translate(key, Vec::new()));
        }
        "radius" | "distance" => match arg.and_then(|s| s.parse::<u32>().ok()) {
            Some(chunks) => {
                let clamped = chunks.clamp(32, crate::config::MAX_RENDER_DISTANCE_CHUNKS);
                write_setting(
                    host,
                    KEY_RENDER_DISTANCE,
                    SettingValue::Range(f64::from(clamped)),
                );
                refresh_config(host);
                let _ = host.chat_line(Text::translate(
                    "distantsunrises.command.radius_set",
                    vec![Text::literal(clamped.to_string())],
                ));
            }
            None => {
                let _ = host.chat_line(Text::translate(
                    "distantsunrises.command.usage_radius",
                    Vec::new(),
                ));
            }
        },
        "quality" => match arg.map(str::to_ascii_lowercase).as_deref() {
            Some("low") => {
                set_quality(host, 0);
            }
            Some("medium" | "med") => {
                set_quality(host, 1);
            }
            Some("high") => {
                set_quality(host, 2);
            }
            Some("extreme") => {
                set_quality(host, 3);
            }
            _ => {
                let _ = host.chat_line(Text::translate(
                    "distantsunrises.command.usage_quality",
                    Vec::new(),
                ));
            }
        },
        "preset" => match arg.map(str::to_ascii_lowercase).as_deref() {
            Some("low") => apply_preset(
                host,
                QualityPreset {
                    radius: 64,
                    h_qual: 0,
                    ssao_on: false,
                    label_key: "distantsunrises.setting.quality.low",
                },
            ),
            Some("medium" | "med") => apply_preset(
                host,
                QualityPreset {
                    radius: 128,
                    h_qual: 1,
                    ssao_on: true,
                    label_key: "distantsunrises.setting.quality.medium",
                },
            ),
            Some("high") => apply_preset(
                host,
                QualityPreset {
                    radius: 256,
                    h_qual: 2,
                    ssao_on: true,
                    label_key: "distantsunrises.setting.quality.high",
                },
            ),
            Some("extreme") => apply_preset(
                host,
                QualityPreset {
                    radius: 512,
                    h_qual: 3,
                    ssao_on: true,
                    label_key: "distantsunrises.setting.quality.extreme",
                },
            ),
            _ => {
                let _ = host.chat_line(Text::translate(
                    "distantsunrises.command.usage_preset",
                    Vec::new(),
                ));
            }
        },
        "ssao" => match parse_toggle_arg(arg) {
            Some(v) => {
                write_setting(host, KEY_SSAO_ENABLED, SettingValue::Toggle(v));
                refresh_config(host);
                let _ = host.chat_line(Text::translate(
                    if v {
                        "distantsunrises.command.setting_on"
                    } else {
                        "distantsunrises.command.setting_off"
                    },
                    vec![Text::literal("ssao")],
                ));
            }
            None => {
                let _ = host.chat_line(Text::translate(
                    "distantsunrises.command.usage_toggle",
                    vec![Text::literal("ssao")],
                ));
            }
        },
        "fog" => match parse_toggle_arg(arg) {
            Some(v) => {
                write_setting(host, KEY_FOG_ENABLED, SettingValue::Toggle(v));
                refresh_config(host);
                let _ = host.chat_line(Text::translate(
                    if v {
                        "distantsunrises.command.fog_on"
                    } else {
                        "distantsunrises.command.fog_off"
                    },
                    Vec::new(),
                ));
            }
            None => {
                let _ = host.chat_line(Text::translate(
                    "distantsunrises.command.usage_toggle",
                    vec![Text::literal("fog")],
                ));
            }
        },
        "gen" => match parse_toggle_arg(arg) {
            Some(v) => {
                write_setting(host, KEY_DISTANT_GENERATION, SettingValue::Toggle(v));
                refresh_config(host);
                let _ = host.chat_line(Text::translate(
                    if v {
                        "distantsunrises.command.setting_on"
                    } else {
                        "distantsunrises.command.setting_off"
                    },
                    vec![Text::literal("gen")],
                ));
            }
            None => {
                let _ = host.chat_line(Text::translate(
                    "distantsunrises.command.usage_toggle",
                    vec![Text::literal("gen")],
                ));
            }
        },
        "threads" => match arg.and_then(ThreadPreset::parse) {
            Some(preset) => {
                write_setting(
                    host,
                    KEY_THREAD_PRESET,
                    SettingValue::Choice(preset as usize),
                );
                refresh_config(host);
                let _ = host.chat_line(Text::translate(
                    "distantsunrises.command.threads_set",
                    vec![Text::translate(preset.label_key(), Vec::new())],
                ));
            }
            None => {
                let _ = host.chat_line(Text::translate(
                    "distantsunrises.command.usage_threads",
                    Vec::new(),
                ));
            }
        },
        "clear" => {
            let cleared = clear_active_dimension_cache();
            let _ = host.chat_line(Text::translate(
                "distantsunrises.command.cleared",
                vec![Text::literal(cleared.to_string())],
            ));
        }
        "handoff" => send_handoff(host),
        "remesh" => {
            let count = crate::pipeline::invalidate_models();
            let _ = host.chat_line(Text::translate(
                "distantsunrises.command.remeshed",
                vec![Text::literal(count.to_string())],
            ));
        }
        _ => {
            let _ = host.chat_line(Text::translate("distantsunrises.command.help", Vec::new()));
        }
    }
}

fn parse_toggle_arg(arg: Option<&str>) -> Option<bool> {
    match arg.map(str::to_ascii_lowercase).as_deref() {
        Some("on" | "true" | "1" | "enable") => Some(true),
        Some("off" | "false" | "0" | "disable") => Some(false),
        _ => None,
    }
}

fn quality_label_key(q: u32) -> &'static str {
    match q {
        0 => "distantsunrises.setting.quality.low",
        2 => "distantsunrises.setting.quality.high",
        3 => "distantsunrises.setting.quality.extreme",
        _ => "distantsunrises.setting.quality.medium",
    }
}

/// Choosing a Horizontal Quality by command means Manual detail distances: in Auto it would
/// change nothing.
fn use_manual_detail_distances(host: &mut dyn ClientHost) {
    write_setting(
        host,
        crate::config::KEY_DETAIL_DISTANCES,
        SettingValue::Choice(1),
    );
}

fn refresh_config(host: &dyn ClientHost) -> DhConfig {
    let cfg = DhConfig::read_from_host(host);
    let rt = runtime();
    rt.enabled_flag.store(cfg.enabled, Ordering::Relaxed);
    rt.inner.lock().unwrap().config = cfg;
    rt.gen_pool.reconfigure(cfg.thread_preset);
    cfg
}

fn toggle_enabled(host: &mut dyn ClientHost) -> bool {
    let current = DhConfig::read_from_host(host).enabled;
    let next = !current;
    write_setting(host, KEY_ENABLED, SettingValue::Toggle(next));
    refresh_config(host).enabled
}

fn cycle_horizontal_quality(host: &mut dyn ClientHost) -> u32 {
    let cur = DhConfig::read_from_host(host).horizontal_quality;
    let next = (cur + 1) % 4;
    use_manual_detail_distances(host);
    write_setting(
        host,
        KEY_HORIZONTAL_QUALITY,
        SettingValue::Choice(next as usize),
    );
    refresh_config(host).horizontal_quality
}

fn set_quality(host: &mut dyn ClientHost, preset: u32) {
    use_manual_detail_distances(host);
    write_setting(
        host,
        KEY_HORIZONTAL_QUALITY,
        SettingValue::Choice(preset as usize),
    );
    refresh_config(host);
    let _ = host.chat_line(Text::translate(
        "distantsunrises.command.quality_set",
        vec![Text::translate(quality_label_key(preset), Vec::new())],
    ));
}

struct QualityPreset {
    radius: u32,
    h_qual: u32,
    ssao_on: bool,
    label_key: &'static str,
}

fn apply_preset(host: &mut dyn ClientHost, p: QualityPreset) {
    write_setting(
        host,
        KEY_RENDER_DISTANCE,
        SettingValue::Range(f64::from(p.radius)),
    );
    write_setting(
        host,
        KEY_HORIZONTAL_QUALITY,
        SettingValue::Choice(p.h_qual as usize),
    );
    write_setting(host, KEY_SSAO_ENABLED, SettingValue::Toggle(p.ssao_on));
    use_manual_detail_distances(host);
    refresh_config(host);
    let _ = host.chat_line(Text::translate(
        "distantsunrises.command.preset_set",
        vec![Text::translate(p.label_key, Vec::new())],
    ));
}

fn send_status(host: &mut dyn ClientHost) {
    let s = stats();
    let (dim, cfg, rain, thunder, disk_cursor) = {
        let st = runtime().inner.lock().unwrap();
        let active_dim = st.active_dimension.clone();
        let disk_cursor = st
            .desired_cache
            .iter()
            .filter(|((d, _), _)| d == &active_dim)
            .min_by_key(|((_, k), _)| *k)
            .map(|(_, c)| (c.octree_disk_cursor, c.list.len()));
        (
            active_dim,
            st.config,
            st.rain_level,
            st.thunder_level,
            disk_cursor,
        )
    };
    let state_key = if cfg.enabled {
        "distantsunrises.command.state_on"
    } else {
        "distantsunrises.command.state_off"
    };
    let (arena_sections, arena_bytes) = arena_usage();
    let (ingest_q, ingest_busy) = crate::pipeline::ingest_actor_stats();
    let ingest_label = if crate::pipeline::ingest_actor_failed() {
        "ingest=FAILED(restart required)".to_owned()
    } else {
        format!("ingest_q={ingest_q} ingest_busy={ingest_busy}%")
    };
    let detail_stats = match crate::pipeline::detail_section_counts(&dim) {
        Some((d, kept)) => format!(
            "details={}/{}/{}/{}/{} kept={kept} {ingest_label}",
            d[0], d[1], d[2], d[3], d[4]
        ),
        None => format!("details=? kept=? {ingest_label}"),
    };
    let pack_active = u32::from(host.shader_pack_active());
    let assets = host.render_assets();
    let is_bound = |name: &str| {
        Identifier::parse(name)
            .ok()
            .and_then(|id| assets.render_pipeline(&id).ok())
            .is_some_and(|p| assets.pipeline_pack_bound(p))
    };
    let (bound_opaque, bound_translucent, bound_shadow) = (
        u32::from(is_bound(PIPELINE_OPAQUE)),
        u32::from(is_bound(PIPELINE_TRANSLUCENT)),
        u32::from(is_bound(PIPELINE_PACK_SHADOW)),
    );
    let rt = runtime();
    let pending_octree_disk = rt.io.pending_octree_loads_len();
    let (gen_in_flight, gen_cap) = rt.gen_pool.pool_status();
    let disk_cursor_str = match disk_cursor {
        Some((cur, total)) => format!("{cur}/{total}"),
        None => "-".to_owned(),
    };
    let status = Text::translate(
        "distantsunrises.command.status_line",
        vec![
            Text::translate(state_key, Vec::new()),
            Text::literal(dim),
            Text::literal(cfg.render_distance_chunks.to_string()),
            Text::literal(s.active_sections.to_string()),
            Text::literal(s.rendered_sections.to_string()),
            Text::literal(s.rendered_quads.to_string()),
            Text::literal(format!("{:.0}%/{:.0}%", rain * 100.0, thunder * 100.0)),
        ],
    )
    .append(Text::literal(format!(
        " {detail_stats} disk_cursor={disk_cursor_str} pending_octree_disk={pending_octree_disk} gen_pool={gen_in_flight}/{gen_cap} arena_sections={arena_sections} arena_bytes={arena_bytes} compute_dispatches={} pack_active={pack_active} pack_bound={bound_opaque}/{bound_translucent}/{bound_shadow} {} {} render_lock_skips={}",
        s.compute_dispatches,
        crate::fill_trace::totals_line(),
        crate::fill_trace::server_line(),
        crate::far_ring::status_line(),
    )));
    let _ = host.chat_line(status);
}

/// Drop cached sections and meshes for the active dimension so they rebuild cleanly.
pub fn clear_active_dimension_cache() -> usize {
    let rt = runtime();
    let mut st = rt.inner.lock().unwrap();
    let dim = st.active_dimension.clone();
    let removed = st
        .dimensions
        .remove(&dim)
        .map(|d| d.sections.len())
        .unwrap_or(0);
    st.remote_requested.remove(&dim);
    removed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toggle_parser_handles_expected_keywords() {
        assert_eq!(parse_toggle_arg(Some("on")), Some(true));
        assert_eq!(parse_toggle_arg(Some("TRUE")), Some(true));
        assert_eq!(parse_toggle_arg(Some("off")), Some(false));
        assert_eq!(parse_toggle_arg(Some("0")), Some(false));
        assert_eq!(parse_toggle_arg(Some("maybe")), None);
        assert_eq!(parse_toggle_arg(None), None);
    }

    #[test]
    fn client_command_list_covers_ds_and_distantsunrises_aliases() {
        let mut cmds = Vec::new();
        register_client_commands(&mut cmds);
        assert_eq!(cmds.len(), 36);
    }
}

/// `/ds handoff`: why coarse sections near the player still draw instead of their children.
/// Totals go to chat; every blocked section and child goes to stdout as `ds-handoff` lines.
fn send_handoff(host: &mut dyn ClientHost) {
    let (dim, cam, rd) = {
        let st = crate::render_bridge::runtime().inner.lock().unwrap();
        (
            st.active_dimension.clone(),
            st.camera_pos,
            st.vanilla_render_distance_chunks.max(2),
        )
    };
    let radius = f64::from(rd + 4) * 16.0;
    let Some(blocked) = crate::render_bridge::handoff_blockers(&dim, cam, radius) else {
        let _ = host.chat_line(Text::literal("ds-handoff: no arena yet".to_owned()));
        return;
    };
    let kids: Vec<_> = blocked
        .iter()
        .flat_map(|(_, k)| k.iter().map(|&(pos, _)| pos))
        .collect();
    let states = crate::pipeline::section_states(&dim, kids);
    let mut by_detail = std::collections::BTreeMap::<u8, usize>::new();
    let mut by_state = std::collections::BTreeMap::<String, usize>::new();
    let mut i = 0;
    println!(
        "ds-handoff camera {:.0},{:.0},{:.0} radius {radius} blocked parents {}",
        cam[0],
        cam[1],
        cam[2],
        blocked.len()
    );
    for (parent, children) in &blocked {
        *by_detail.entry(parent.detail).or_default() += 1;
        for &(child, uploaded_incomplete) in children {
            let actor = states.get(i).copied().unwrap_or("?");
            i += 1;
            let gpu = if uploaded_incomplete {
                "gpu: uploaded, incomplete"
            } else {
                "gpu: not uploaded"
            };
            let key = format!("d{} {gpu}; actor: {actor}", child.detail);
            println!(
                "ds-handoff parent d{} {},{},{} child {},{},{} {gpu}; actor: {actor}",
                parent.detail, parent.x, parent.y, parent.z, child.x, child.y, child.z
            );
            *by_state.entry(key).or_default() += 1;
        }
    }
    let _ = host.chat_line(Text::literal(format!(
        "ds-handoff: {} coarse sections within {} chunks can't hand off; by detail {:?}",
        blocked.len(),
        rd + 4,
        by_detail
    )));
    for (state, n) in by_state {
        let _ = host.chat_line(Text::literal(format!("  {n} children: {state}")));
    }
}
