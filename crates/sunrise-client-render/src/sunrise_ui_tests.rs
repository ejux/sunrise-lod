use super::*;
use crate::{
    options_ui::Event,
    settings_shell::{Hosted, Shell, Target},
};

const SIZE: (f32, f32) = (854.0, 480.0);

struct ExtraPage;

impl added::Page for ExtraPage {
    fn id(&self) -> &'static str {
        "test.extra"
    }
    fn title(&self) -> &'static str {
        "test.extra.title"
    }
    fn place(&self) -> added::Place {
        added::Place::SunriseSettings
    }
    fn rows(&self, _: &mut Vec<added::Row>) {}
    fn act(&self, _: usize, _: added::Act) {}
}

static EXTRA_PAGES: [&dyn added::Page; 1] = [&ExtraPage];

fn sheet_of(s: &Settings, tab: Tab) -> Sheet<Tab, SunriseRow> {
    let sheets = SunriseScreen::default().sheets(s);
    sheets.into_iter().find(|sheet| sheet.id == tab).unwrap()
}

fn pack(file: &str) -> crate::shader_pack_list::Entry {
    crate::shader_pack_list::Entry { file: file.into() }
}

fn undo_shows(shell: &mut Shell<SunriseScreen>, s: &Settings) -> bool {
    let foot = shell.foot_at(s, SIZE);
    foot.iter().any(|(target, _)| *target == Target::Undo)
}

fn sheet_of_screen(screen: &SunriseScreen, s: &Settings) -> Vec<(SunriseRow, String)> {
    let sheets = screen.sheets(s);
    let sheet = sheets
        .into_iter()
        .find(|sheet| sheet.id == Tab::PackOptions);
    let rows = sheet.into_iter().flat_map(|sheet| sheet.groups);
    let rows = rows.flat_map(|g| g.rows);
    rows.map(|r| (r.id, r.name)).collect()
}

#[test]
fn sunrise_settings_keeps_shaders_pack_options_gameplay_and_tools() {
    let s = Settings::default();
    let ids: Vec<Tab> = SunriseScreen::default()
        .sheets(&s)
        .iter()
        .map(|sheet| sheet.id)
        .collect();
    assert_eq!(
        ids,
        [Tab::Shaders, Tab::PackOptions, Tab::Gameplay, Tab::Tools]
    );
}

#[test]
fn a_page_of_one_group_shows_no_group_name() {
    let s = Settings::default();
    let mut shell = Shell::<SunriseScreen>::default();
    crate::options_ui::TEST_PAGES.set(Some(&EXTRA_PAGES));
    for tab in [Tab::PackOptions, Tab::Tools, Tab::Extras] {
        shell.show(tab);
        let (lines, _) = shell.lines_at(&s, SIZE);
        assert_eq!(lines[0].group.map(|g| g.0), Some(""), "{tab:?}");
        assert_eq!(lines[0].h(), 0.0, "{tab:?}");
        assert_eq!((lines[1].y, lines[1].setting.is_some()), (0.0, true));
    }
    assert_eq!(
        shell.listed(&s, SIZE)[0].1,
        SunriseRow::Open(Page::Added(0))
    );
    shell.show(Tab::Shaders);
    let (lines, _) = shell.lines_at(&s, SIZE);
    assert_eq!(lines[0].group.map(|g| g.0), Some(shader_ui::INSTALLED));
    assert!(lines[1].y > 0.0);
}

#[test]
fn tools_open_the_ai_agent_page_with_no_ai_on_too() {
    let mut s = Settings::default();
    for no_ai in [false, true] {
        s.extras.no_ai = no_ai;
        let mut shell = Shell::<SunriseScreen>::default();
        shell.show(Tab::Tools);
        let rows: Vec<SunriseRow> = shell
            .listed(&s, SIZE)
            .into_iter()
            .map(|(_, row)| row)
            .collect();
        assert_eq!(rows, [SunriseRow::Open(Page::Agent)], "No AI {no_ai}");
        let at = shell.point_at(&s, SIZE, SunriseRow::Open(Page::Agent));
        let outputs = shell.click(&mut s, at, SIZE, false, false, false);
        assert!(outputs.contains(&Output::Push(Page::Agent)), "{outputs:?}");
    }
}

#[test]
fn pack_options_list_the_selected_packs_with_options() {
    let mut s = Settings::default();
    let mut shell = Shell::<SunriseScreen>::default();
    shell.show(Tab::PackOptions);
    let none = lang::get(NO_PACK_OPTIONS);
    assert_eq!(
        sheet_of_screen(&shell.screen, &s),
        [(SunriseRow::NoPackOptions, none.clone())]
    );
    shell.screen.packs_with_options = vec![
        ("file/A".into(), "Alpha".into()),
        ("file/B".into(), "Beta".into()),
        ("file/C".into(), "Gamma".into()),
    ];
    assert_eq!(
        sheet_of_screen(&shell.screen, &s),
        [(SunriseRow::NoPackOptions, none)]
    );
    s.resource_packs = vec!["file/C".into(), "vanilla".into(), "file/A".into()];
    assert_eq!(
        sheet_of_screen(&shell.screen, &s),
        [
            (SunriseRow::PackOptions(0), "Alpha".to_owned()),
            (SunriseRow::PackOptions(1), "Gamma".to_owned()),
        ]
    );
    let at = shell.point_at(&s, SIZE, SunriseRow::PackOptions(1));
    let outputs = shell.click(&mut s, at, SIZE, false, false, false);
    assert!(
        outputs.contains(&Output::Push(Page::PackOptions)),
        "{outputs:?}"
    );
    assert_eq!(shell.screen.take_opening().as_deref(), Some("file/C"));
    assert_eq!(shell.screen.take_opening(), None);
}

#[test]
fn shadow_cache_toggle_and_undo_on_shaders_tab() {
    let mut s = Settings::default();
    let before = s.clone();
    let mut screen = SunriseScreen::default();
    let initial = s.sunrise.shadow_cache;
    let out = screen.press(&mut s, SunriseRow::ShadowCache, false);
    assert_eq!(out, vec![Output::Event(crate::options_ui::Event::Changed)]);
    assert_eq!(s.sunrise.shadow_cache, !initial);
    assert_eq!(screen.differs(&s, &before), Some(true));
    let undone = screen.undo(&mut s, &before);
    assert!(undone.contains(&Output::Event(crate::options_ui::Event::Changed)));
    assert_eq!(s.sunrise.shadow_cache, initial);
    assert_eq!(screen.differs(&s, &before), Some(false));
}

#[test]
fn the_shader_pack_key_is_on_shaders_and_waits_for_a_key() {
    use crate::settings_shell::Capture;
    let mut s = Settings::default();
    let key = SunriseRow::Extra(ExtraRow::Item(ExtraItem::ShaderPackKey));
    let on = |tab| {
        let sheet = sheet_of(&Settings::default(), tab);
        let mut rows = sheet.groups.into_iter().flat_map(|g| g.rows);
        rows.any(|r| r.id == key)
    };
    assert!(on(Tab::Shaders));
    assert!(!on(Tab::Gameplay));
    let mut shell = Shell::<SunriseScreen>::default();
    shell.show(Tab::Shaders);
    let at = shell.point_at(&s, SIZE, key);
    assert_eq!(
        shell.click(&mut s, at, SIZE, false, false, false),
        vec![
            Output::Event(Event::ButtonClick),
            Output::Bind(Capture::Key(crate::extras::SHADER_PACK_KEY))
        ]
    );
    assert!(!shell.changed());
    let bound = s.extras.shader_pack_key.clone();
    shell.screen.wheel_step(&mut s, key, true);
    assert_eq!(s.extras.shader_pack_key, bound);
}

#[test]
fn the_keys_and_a_controller_go_from_the_search_field_to_gameplays_first_row() {
    use crate::settings_shell::Columns;
    use winit::keyboard::KeyCode as K;
    let atlas = crate::hud::HudAtlas::build(&crate::resource_source::ResourceSource::directory(
        "/nonexistent".into(),
    ))
    .unwrap();
    let mut s = Settings::default();
    let mut shell = Shell::<SunriseScreen>::default();
    shell.show(Tab::Gameplay);
    let mut batch = crate::hud::HudBatch::scratch([1708, 960]);
    shell.draw_test_frame(
        &s,
        &mut batch,
        &atlas,
        (0.0, 0.0),
        false,
        None,
        &mut |_, _| {},
    );
    crate::widgets::end_frame(crate::widgets::generation() + 1);
    let size = (batch.width, batch.height);
    let first = SunriseRow::Extra(ExtraRow::Item(ExtraItem::OwnNameTag));
    let at = shell.point_at(&s, size, first);
    let cols = Columns::of(size.0, size.1);
    let targets = crate::widgets::last_targets();
    let right = targets
        .iter()
        .filter(|t| t.rect[0] >= cols.list_x - 1.0)
        .min_by(|a, b| a.rect[1].total_cmp(&b.rect[1]))
        .unwrap();
    let [x, y, w, h] = right.rect;
    assert!(crate::ui::hovered(at, x, y, w, h), "{:?}", right.rect);
    let top = shell.page_places()[0].0;
    shell.set_focus(Some(Target::Search));
    shell.key(&mut s, K::ArrowDown, None, false, size);
    assert_eq!(shell.focused(), Some(Target::Page(top)));
    shell.set_focus(Some(Target::Search));
    let mut steps = 0;
    while shell.focused_row().is_none() && steps < TABS.len() + 2 {
        shell.key(&mut s, K::Tab, None, false, size);
        steps += 1;
    }
    assert_eq!(shell.focused_row(), Some(first));
    let tabs = shell.screen.sheets(&s);
    let from = tabs.iter().position(|sheet| sheet.id == top).unwrap();
    assert_eq!(steps, tabs.len() - from + 1, "every page on, then the row");
}

#[test]
fn a_pack_picked_and_unpicked_leaves_no_undo() {
    let mut s = Settings {
        shader_packs: vec![pack("A.zip")],
        ..Settings::default()
    };
    s.extras.last_shader_pack = "A.zip".into();
    let mut shell = Shell::<SunriseScreen>::default();
    shell.show(Tab::Shaders);
    let row = SunriseRow::Pack(shader_ui::Item::Pack(0));
    let at = shell.point_at(&s, SIZE, row);
    shell.click(&mut s, at, SIZE, false, false, false);
    assert_eq!(s.sunrise.shader_pack, "A.zip");
    assert!(undo_shows(&mut shell, &s));
    shell.click(&mut s, at, SIZE, false, false, false);
    assert_eq!(s.sunrise.shader_pack, "");
    assert!(!undo_shows(&mut shell, &s));
}

#[test]
fn undo_leaves_the_picks_own_options_alone() {
    let options = || {
        crate::shader_options::ShaderOptions::new(
            "A.zip".into(),
            Default::default(),
            Default::default(),
            Default::default(),
            Default::default(),
        )
    };
    let mut s = Settings {
        shader_packs: vec![pack("A.zip")],
        shader_options: Some(options()),
        ..Settings::default()
    };
    s.sunrise.shader_pack = "A.zip".into();
    let initial_shadow_cache = s.sunrise.shadow_cache;
    let mut shell = Shell::<SunriseScreen>::default();
    shell.show(Tab::Shaders);
    let at = shell.point_at(&s, SIZE, SunriseRow::ShadowCache);
    shell.click(&mut s, at, SIZE, false, false, false);
    assert_eq!(s.sunrise.shadow_cache, !initial_shadow_cache);
    let mut changed = options();
    changed.changed = true;
    s.shader_options = Some(changed);
    let foot = shell.foot_at(&s, SIZE);
    let (_, [x, y, w, h]) = foot.into_iter().find(|(t, _)| *t == Target::Undo).unwrap();
    shell.click(
        &mut s,
        (x + w / 2.0, y + h / 2.0),
        SIZE,
        false,
        false,
        false,
    );
    assert_eq!(s.sunrise.shadow_cache, initial_shadow_cache);
    assert_eq!(s.sunrise.shader_pack, "A.zip");
    assert!(
        s.shader_options.as_ref().is_some_and(|o| o.changed),
        "the options stay"
    );
}

#[test]
fn leaving_sunrise_settings_saves_or_drops_the_picks_options() {
    use crate::shader_options::ShaderOptions;
    let options = || {
        Some(ShaderOptions::new(
            "A.zip".into(),
            Default::default(),
            Default::default(),
            Default::default(),
            Default::default(),
        ))
    };
    for changed in [false, true] {
        let mut s = Settings {
            shader_options: options(),
            ..Settings::default()
        };
        if let Some(o) = s.shader_options.as_mut() {
            o.changed = changed;
        }
        let mut ui = crate::options_ui::OptionsUi::default();
        ui.show(Page::Sunrise);
        let events = ui.back(&mut s);
        assert_eq!(
            events.contains(&Event::ShaderOptions),
            changed,
            "{events:?}"
        );
        assert_eq!(s.shader_options.is_some(), changed);
    }
}

#[test]
fn each_page_gets_the_description_lines_its_rows_had() {
    let s = Settings::default();
    let mut shell = Shell::<SunriseScreen>::default();
    let mut bottom = |tab| {
        shell.show(tab);
        shell.columns_at(&s, SIZE).bottom
    };
    let tools = bottom(Tab::Tools);
    assert_eq!(tools - bottom(Tab::Gameplay), 3.0 * 10.0);
    assert_eq!(tools - bottom(Tab::Shaders), 10.0);
    crate::options_ui::TEST_PAGES.set(Some(&EXTRA_PAGES));
    for tab in [Tab::Tools, Tab::Extras, Tab::PackOptions] {
        assert_eq!(bottom(tab), tools, "{tab:?}");
    }
}

#[test]
fn shader_options_is_greyed_while_the_pick_has_no_settings() {
    let row = |s: &Settings| {
        let sheet = sheet_of(s, Tab::Shaders);
        let mut rows = sheet.groups.into_iter().flat_map(|g| g.rows);
        rows.find(|r| r.id == SunriseRow::ShaderOptions).unwrap()
    };
    let mut s = Settings {
        shader_packs: vec![pack("A.zip")],
        ..Settings::default()
    };
    let no_pick = row(&s);
    assert!(!no_pick.live);
    assert_eq!(
        no_pick.why,
        Some(lang::get("sunrise.settings.shader_options.no_pack"))
    );
    s.sunrise.shader_pack = "Gone.zip".into();
    assert_eq!(
        row(&s).why,
        Some(lang::get("sunrise.settings.shader_options.no_pack"))
    );
    s.sunrise.shader_pack = "A.zip".into();
    let blocked = row(&s);
    assert!(!blocked.live);
    assert_eq!(
        blocked.why,
        Some(lang::get("sunrise.settings.shader_options.none"))
    );
    s.shader_options = Some(crate::shader_options::ShaderOptions::new(
        "A.zip".into(),
        Default::default(),
        Default::default(),
        Default::default(),
        Default::default(),
    ));
    assert!(row(&s).live);
}
