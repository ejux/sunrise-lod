//! Sunrise Settings: one screen on the settings shell (`settings_shell`) for Sunrise's remaining
//! settings pages (`Shaders`, `PackOptions`, `Gameplay`, `Tools`, `Extras`). Extended graphics
//! settings and presets live in the built-in Video+ mod (`extras/mods/video-plus/`).
use crate::{
    extras::Item as ExtraItem,
    extras_ui::{self, ExtraRow, ExtrasScreen},
    lang,
    options_ui::Page,
    settings::Settings,
    settings_shell::{self as shell, Group, Output, Row, Screen, Sheet, Value},
    shader_ui::{self, ShaderScreen},
};
use sunrise_hooks::pages as added;

/// The language key of the screen's name.
const TITLE: &str = "sunrise.pages.settings";
const SHADERS: &str = "Shaders";
const SHADOW_CACHE: &str = "Shadow Cache";
const SHADOW_CACHE_ABOUT: &str =
    "Reuses the pack shadow map when sun, view and world match. Off by default.";
const PACK_OPTIONS: &str = "sunrise.settings.tab.resource_pack_options";
const PACK_OPTIONS_ABOUT: &str = "sunrise.settings.tab.resource_pack_options.about";
/// The Resource Pack Options page while no selected pack has options.
const NO_PACK_OPTIONS: &str = "sunrise.settings.pack_options.none";
/// A selected pack's row: what it opens.
const PACK_OPTIONS_ROW: &str = "sunrise.pack.optionsInfo";
const GAMEPLAY: &str = "sunrise.settings.tab.gameplay";
const TOOLS: &str = "sunrise.settings.tab.tools";
const TOOLS_ABOUT: &str = "sunrise.settings.tab.tools.about";
const EXTRAS: &str = "sunrise.settings.tab.extras";
/// The Shaders page's row to the picked pack's own settings (that page's name).
const SHADER_OPTIONS: &str = "sunrise.pages.shader_options";

/// A page of the screen, in [`TABS`]' order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    /// Shader packs (`shader_ui`) and staying shader-pack settings (`shadow_cache`).
    Shaders,
    /// The selected resource packs' Polytone options (`pack_options_ui`), a pack a row.
    PackOptions,
    /// The extras (`extras_ui`): what changes how the game plays, all off by default.
    Gameplay,
    /// The AI agent.
    Tools,
    /// The pages crates register for Sunrise Settings.
    Extras,
}

/// The pages, in order.
pub const TABS: [Tab; 5] = [
    Tab::Shaders,
    Tab::PackOptions,
    Tab::Gameplay,
    Tab::Tools,
    Tab::Extras,
];

/// A row, by the screen it comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SunriseRow {
    /// A shader pack, or the folder's row (`shader_ui`'s pack list).
    Pack(shader_ui::Item),
    /// Opens the picked shader pack's own settings (`Page::ShaderOptions`).
    ShaderOptions,
    /// Staying shadow-map cache switch (`Graphics.shadow_cache`).
    ShadowCache,
    /// An extra: Gameplay's rows, and the shader pack key on Shaders.
    Extra(ExtraRow),
    /// Opens the options of the `.0`th selected pack that has some.
    PackOptions(usize),
    /// The note while no selected pack has options.
    NoPackOptions,
    /// Opens another options page.
    Open(Page),
}

/// The screen: the screens whose rows it hosts, and what it needs from the options screen.
#[derive(Default)]
pub struct SunriseScreen {
    shader: ShaderScreen,
    extras: ExtrasScreen,
    /// The resource packs with options, by id with their title, as the options screen knows them
    /// (`OptionsUi::pack_configs`): the selected ones are listed.
    pub(crate) packs_with_options: Vec<(String, String)>,
    /// The pack whose options a row asked to open: the options screen opens them.
    opening: Option<String>,
}

impl SunriseScreen {
    /// The pack a row asked to open the options of, once.
    pub(crate) fn take_opening(&mut self) -> Option<String> {
        self.opening.take()
    }
    /// The selected packs that have options, topmost first, as the pack screen lists them.
    fn selected_with_options<'a>(&'a self, s: &'a Settings) -> Vec<&'a (String, String)> {
        let selected = s.resource_packs.iter().rev();
        selected
            .filter_map(|id| self.packs_with_options.iter().find(|(p, _)| p == id))
            .collect()
    }
    /// Resource Pack Options' rows: a row opening each selected pack with options, topmost first,
    /// or a note when none has any.
    fn pack_options_rows(&self, s: &Settings) -> Vec<Row<SunriseRow>> {
        let packs = self.selected_with_options(s);
        if packs.is_empty() {
            let note = Row::new(
                SunriseRow::NoPackOptions,
                lang::get(NO_PACK_OPTIONS),
                Value::Note,
            );
            return vec![note.live(false)];
        }
        let about = lang::get(PACK_OPTIONS_ROW);
        let rows = packs.into_iter().enumerate();
        rows.map(|(i, (_, title))| {
            Row::new(SunriseRow::PackOptions(i), title.clone(), Value::Press).about(about.clone())
        })
        .collect()
    }
    /// Shaders: the packs, the way to the picked one's settings, shadow cache, and the toggle key.
    fn shaders(&self, s: &Settings) -> Vec<Group<SunriseRow>> {
        let mut packs: Vec<_> = (shader_ui::pack_rows(s).into_iter())
            .map(|row| row.map_id(SunriseRow::Pack))
            .collect();
        let why = shader_ui::settings_blocked(s).map(lang::get);
        let name = format!("{}...", lang::get(SHADER_OPTIONS));
        let options = Row::new(SunriseRow::ShaderOptions, name, Value::Press);
        packs.push(
            options
                .about(lang::get(shader_ui::PACK_SETTINGS))
                .blocked(why),
        );
        let shadow_cache = Row::new(
            SunriseRow::ShadowCache,
            lang::get(SHADOW_CACHE),
            Value::Switch(s.sunrise.shadow_cache),
        )
        .about(lang::get(SHADOW_CACHE_ABOUT));
        let key = extras_ui::item_row(ExtraItem::ShaderPackKey, s).map_id(SunriseRow::Extra);
        vec![
            Group {
                name: shader_ui::INSTALLED,
                rows: packs,
            },
            Group {
                name: shader_ui::BUILT_IN,
                rows: vec![shadow_cache, key],
            },
        ]
    }
    /// Tools: a row for each of its pages.
    fn tools() -> Vec<Row<SunriseRow>> {
        vec![open_row(Page::Agent, lang::get("sunrise.pages.open.agent"))]
    }
    /// Extras: the pages registered for Sunrise Settings.
    fn extras() -> Vec<Row<SunriseRow>> {
        let pages = crate::options_ui::registered_pages().iter().enumerate();
        pages
            .filter(|(_, page)| page.place() == added::Place::SunriseSettings)
            .map(|(i, page)| open_row(Page::Added(i), lang::get(page.title())))
            .collect()
    }
}

/// A row that opens `page`, with what the page holds as its description.
fn open_row(page: Page, name: String) -> Row<SunriseRow> {
    let about = crate::options_ui::page_tooltip(page).map_or_else(String::new, lang::get);
    Row::new(SunriseRow::Open(page), name, Value::Press).about(about)
}

/// A page of the screen, with its groups; one group shows no name over it.
fn sheet(
    tab: Tab,
    name: String,
    about: String,
    mut groups: Vec<Group<SunriseRow>>,
) -> Sheet<Tab, SunriseRow> {
    if let [only] = groups.as_mut_slice() {
        only.name = "";
    }
    Sheet::new(tab, name, about, groups)
}

impl Screen for SunriseScreen {
    type Page = Tab;
    type Row = SunriseRow;
    fn title(&self) -> &'static str {
        TITLE
    }
    fn note_lines_on(&self, tab: Tab) -> usize {
        match tab {
            Tab::Gameplay => extras_ui::NOTE_LINES,
            Tab::Shaders => shader_ui::NOTE_LINES,
            _ => self.note_lines(),
        }
    }
    fn stamp(&self, s: &Settings) -> u64 {
        let packs = self.selected_with_options(s);
        let parts = (
            s.sunrise.shadow_cache,
            self.shader.stamp(s),
            self.extras.stamp(s),
            packs,
        );
        shell::stamp_of(&parts)
    }
    fn sheets(&self, s: &Settings) -> Vec<Sheet<Tab, SunriseRow>> {
        let mut sheets = Vec::new();
        for tab in TABS {
            let made = match tab {
                Tab::Shaders => sheet(
                    tab,
                    lang::get(SHADERS),
                    shader_ui::packs_about(s),
                    self.shaders(s),
                ),
                Tab::PackOptions => {
                    let rows = self.pack_options_rows(s);
                    let about = lang::get(PACK_OPTIONS_ABOUT);
                    sheet(tab, lang::get(PACK_OPTIONS), about, vec![group(rows)])
                }
                Tab::Gameplay => {
                    let Some(extras) = self.extras.sheets(s).into_iter().next() else {
                        continue;
                    };
                    let groups = extras.groups.into_iter();
                    let groups = groups.map(|g| g.map_id(SunriseRow::Extra)).collect();
                    sheet(tab, lang::get(GAMEPLAY), extras.about, groups)
                }
                Tab::Tools => {
                    let about = lang::get(TOOLS_ABOUT);
                    sheet(tab, lang::get(TOOLS), about, vec![group(Self::tools())])
                }
                Tab::Extras => {
                    let rows = Self::extras();
                    if rows.is_empty() {
                        continue;
                    }
                    sheet(tab, lang::get(EXTRAS), String::new(), vec![group(rows)])
                }
            };
            sheets.push(made);
        }
        sheets
    }
    fn press(&mut self, s: &mut Settings, row: SunriseRow, back: bool) -> Vec<Output> {
        match row {
            SunriseRow::Pack(item) => self.shader.press(s, item, back),
            SunriseRow::ShaderOptions if shader_ui::settings_blocked(s).is_none() => {
                vec![Output::Push(Page::ShaderOptions)]
            }
            SunriseRow::ShadowCache => {
                s.sunrise.shadow_cache = !s.sunrise.shadow_cache;
                vec![Output::Event(crate::options_ui::Event::Changed)]
            }
            SunriseRow::ShaderOptions | SunriseRow::NoPackOptions => Vec::new(),
            SunriseRow::Extra(row) => self.extras.press(s, row, back),
            SunriseRow::PackOptions(i) => {
                let pack = self.selected_with_options(s).get(i).map(|p| p.0.clone());
                match pack {
                    Some(id) => {
                        self.opening = Some(id);
                        vec![Output::Push(Page::PackOptions)]
                    }
                    None => Vec::new(),
                }
            }
            SunriseRow::Open(page) => vec![Output::Push(page)],
        }
    }
    fn slide(&mut self, s: &mut Settings, row: SunriseRow, position: f64) {
        if let SunriseRow::Extra(row) = row {
            self.extras.slide(s, row, position);
        }
    }
    fn wheel_step(&mut self, s: &mut Settings, row: SunriseRow, back: bool) -> Option<Vec<Output>> {
        match row {
            SunriseRow::Pack(item) => self.shader.wheel_step(s, item, back),
            SunriseRow::ShadowCache => {
                s.sunrise.shadow_cache = !s.sunrise.shadow_cache;
                Some(vec![Output::Event(crate::options_ui::Event::Changed)])
            }
            SunriseRow::Extra(row) => self.extras.wheel_step(s, row, back),
            _ => None,
        }
    }
    fn undoes(&self) -> bool {
        true
    }
    fn undo(&mut self, s: &mut Settings, before: &Settings) -> Vec<Output> {
        let mut outputs = self.shader.undo_pick(s, before);
        if s.sunrise.shadow_cache != before.sunrise.shadow_cache {
            s.sunrise.shadow_cache = before.sunrise.shadow_cache;
            outputs.push(Output::Event(crate::options_ui::Event::Changed));
        }
        outputs
    }
    fn differs(&self, s: &Settings, before: &Settings) -> Option<bool> {
        Some(
            ShaderScreen::pick_differs(s, before)
                || s.sunrise.shadow_cache != before.sunrise.shadow_cache,
        )
    }
    fn changes(&self, outputs: &[Output]) -> bool {
        let bound = outputs.iter().any(|o| matches!(o, Output::Bind(_)));
        !bound
            && outputs
                .iter()
                .any(|o| matches!(o, Output::Event(crate::options_ui::Event::Changed)))
    }
}

/// One group of rows, untitled.
fn group(rows: Vec<Row<SunriseRow>>) -> Group<SunriseRow> {
    Group { name: "", rows }
}

#[cfg(test)]
#[path = "sunrise_ui_tests.rs"]
mod tests;
