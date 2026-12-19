use super::lifecycle::TrackClock;
use crate::store::classes_generated::{KINDS, kind_spec};
use mod_api::EntityTypeKey;
use std::sync::OnceLock;

static TEMPLATES: OnceLock<Vec<(&'static str, &'static str)>> = OnceLock::new();

// Registers content-mod entity type templates once per process.
pub fn register_templates(types: impl IntoIterator<Item = (String, String)>) -> bool {
    if TEMPLATES.get().is_some() {
        return false;
    }
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let mut types: Vec<_> = types
        .into_iter()
        .map(|(id, template)| (leak(id), leak(template)))
        .collect();
    types.sort_unstable();
    TEMPLATES.set(types).is_ok()
}

pub fn templates() -> &'static [(&'static str, &'static str)] {
    TEMPLATES.get().map_or(&[], Vec::as_slice)
}

#[cold]
#[inline(never)]
fn template(kind: &str) -> Option<&'static str> {
    let types = templates();
    let i = types.binary_search_by(|t| t.0.cmp(kind)).ok()?;
    Some(types[i].1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct General {
    pub range: i32,
    pub interval: u32,
}

impl From<&mod_api::__private::GeneralEntityTypeDeclaration> for General {
    fn from(declared: &mod_api::__private::GeneralEntityTypeDeclaration) -> Self {
        Self {
            range: declared.tracking_chunks.max(0),
            interval: match declared.update_interval {
                i32::MAX => 0,
                n => u32::try_from(n).unwrap_or(0),
            },
        }
    }
}

pub fn settings_for_kind(kind: EntityTypeKey) -> (u8, u32, bool) {
    kind_spec(kind).map_or((5, 3, true), |spec| {
        (
            spec.traits.tracking_range,
            spec.traits.update_interval,
            spec.traits.sends_velocity_updates,
        )
    })
}

pub fn clock_for_kind(kind: EntityTypeKey) -> TrackClock {
    let (tracking_range, update_interval, track_deltas) = settings_for_kind(kind);
    TrackClock {
        tick_count: 0,
        update_interval,
        tracking_range,
        track_deltas,
    }
}

pub fn kind_by_name(kind: &str) -> Option<EntityTypeKey> {
    KINDS
        .iter()
        .find(|spec| spec.id == kind)
        .map(|spec| spec.kind)
        .or_else(|| {
            template(kind).and_then(|base| {
                KINDS
                    .iter()
                    .find(|spec| spec.id == base)
                    .map(|spec| spec.kind)
            })
        })
}

pub fn settings_by_name(kind: &str) -> (u8, u32, bool) {
    kind_by_name(kind).map_or((5, 3, true), settings_for_kind)
}
