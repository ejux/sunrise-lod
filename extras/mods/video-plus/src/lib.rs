//! Sunrise Video+ — built-in typed-API client mod (`sunrise_video_plus`).
//!
//! Augments vanilla 26.3's Video Settings screen with a single `Video+...` button that opens
//! Video+'s tabbed screen (General/Presets, Quality, Performance, Advanced, HDR) built on
//! `ContainerObjectSelectionList` and `Slider`. Keeps vanilla `preferredGraphicsBackend` on
//! vanilla Video Settings, keeps `sunrise-graphics.txt` as the single authoritative store,
//! activates saved overrides once at startup via `register_render_controls`, and adds zero
//! per-frame gameplay or tick hooks (`screen_render_post` early-returns unless Video+ is the
//! active screen).

pub mod presets;
pub mod screen;

use mod_api::client::widgets::Button;
use mod_api::{
    ClientHost, Hooks, RegisterRenderControlsEvent, RegistrationContext, ScreenInitPostEvent,
    ScreenRenderPostEvent, Text,
};
use screen::ScreenState;
use std::sync::{Arc, Mutex};

/// Mod identifier matching `sunrise-mod.toml`.
pub const MOD_ID: &str = "sunrise_video_plus";

/// Embedded manifest consumed by `sunrise-official`'s built-in discovery.
pub const MANIFEST_TOML: &str = include_str!("../sunrise-mod.toml");

/// Construct the mod's hook listener for `sunrise-official`'s built-in discovery.
pub fn mod_hooks() -> Box<dyn Hooks> {
    Box::new(VideoPlusMod::default())
}

#[derive(Default)]
pub struct VideoPlusMod {
    state: Arc<Mutex<ScreenState>>,
}

/// Layout of the `Video+...` button on vanilla Video Settings (`[x, y, w, h]`).
///
/// Sits beside vanilla's Done button (`[cx - 100, h - 27, 200, 20]`) when the footer fits both
/// without overlap, and moves to the top-right header bar (`[w - 76, 6, 70, 20]`) on narrow
/// viewports (such as 320 px wide) so it never overlaps Done or the scrolled option list.
pub fn video_plus_button_rect(screen_rect: [f32; 4]) -> [f32; 4] {
    let w = screen_rect[2].max(320.0);
    let h = screen_rect[3].max(200.0);
    let cx = (w * 0.5).floor();
    let footer_x = cx + 106.0;
    let footer_w = 98.0;
    if footer_x + footer_w <= w - 4.0 {
        [footer_x, h - 27.0, footer_w, 20.0]
    } else {
        [w - 76.0, 6.0, 70.0, 20.0]
    }
}

#[mod_api::__subscriptions]
impl Hooks for VideoPlusMod {
    fn register_render_controls(
        &self,
        _ctx: &RegistrationContext,
        event: &mut RegisterRenderControlsEvent<'_>,
    ) {
        event.providers.push(());
    }

    fn screen_init_post(&self, host: &dyn ClientHost, event: &mut ScreenInitPostEvent<'_>) {
        if event.screen.id == "video_settings" {
            event.widgets.add_button(Button::new(
                video_plus_button_rect(event.screen.rect),
                Text::translate("sunrise_video_plus.button", vec![]),
                |_, host| {
                    let _ = host.mod_screen_open_child(MOD_ID);
                },
            ));
            return;
        }
        if event.screen.mod_screen == Some(MOD_ID) {
            let in_world = host.local_player().is_some();
            screen::mount_from_init(
                host,
                event.widgets,
                &self.state,
                event.screen.rect,
                in_world,
            );
        }
    }

    fn screen_render_post(&self, _host: &dyn ClientHost, event: &mut ScreenRenderPostEvent<'_>) {
        if event.screen.mod_screen != Some(MOD_ID) {
            return;
        }
        let w = event.screen.rect[2].max(320.0);
        let title = Text::translate("sunrise_video_plus.title", vec![]);
        let _ = event
            .draw
            .scrolling_text(&title, [0.0, 6.0, w, 12.0], 0xFFFF_FFFF);
    }
}

#[cfg(test)]
mod tests {
    use super::video_plus_button_rect;

    fn overlaps(a: [f32; 4], b: [f32; 4]) -> bool {
        a[0] < b[0] + b[2] && a[0] + a[2] > b[0] && a[1] < b[1] + b[3] && a[1] + a[3] > b[1]
    }

    #[test]
    fn video_plus_button_never_overlaps_done_at_320_or_wide_viewports() {
        for (w, h) in [
            (320.0_f32, 240.0_f32),
            (400.0, 240.0),
            (427.0, 240.0),
            (640.0, 360.0),
        ] {
            let cx = (w * 0.5).floor();
            let done = [cx - 100.0, h - 27.0, 200.0, 20.0];
            let vp = video_plus_button_rect([0.0, 0.0, w, h]);
            assert!(
                !overlaps(vp, done),
                "overlap at {w}x{h}: vp={vp:?} done={done:?}"
            );
            assert!(
                vp[0] >= 0.0 && vp[0] + vp[2] <= w,
                "out of bounds at {w}x{h}: {vp:?}"
            );
            assert!(
                vp[1] >= 0.0 && vp[1] + vp[3] <= h,
                "out of bounds at {w}x{h}: {vp:?}"
            );
        }
    }
}
