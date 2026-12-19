//! Server worldgen tables published atomically at world open and `/reload`: resolved Parts, block-state index, merged block tags, and worldgen context.
use super::api_values::block_state::Index;
use std::cell::{Cell, RefCell};
use std::sync::{Arc, PoisonError, RwLock};
use sunrise_core::fast_hash::{FxHashMap, FxHashSet};
use sunrise_core::identifier::validate as validate_identifier;
use sunrise_level::api_context::WorldgenReader;
use sunrise_world::native_load_context::WorldgenContext;
use sunrise_world::registry::BlockRegistry;

/// Pre-indexed block tags (`namespace:path` and default-namespace `path`) so lookups never allocate.
pub struct BlockTagTables {
    qualified: FxHashMap<Box<str>, Arc<FxHashSet<String>>>, // LOOKUP
    minecraft_paths: FxHashMap<Box<str>, Arc<FxHashSet<String>>>, // LOOKUP
}

impl BlockTagTables {
    /// Build borrowed lookup maps for qualified and `minecraft:` default-namespace tag reads.
    pub(crate) fn from_map<'a, M, S>(tags: M) -> Self
    where
        M: IntoIterator<Item = (&'a String, S)>,
        M::IntoIter: ExactSizeIterator,
        S: IntoIterator<Item = &'a String>,
    {
        let tags = tags.into_iter();
        let mut qualified = FxHashMap::with_capacity_and_hasher(tags.len(), Default::default()); // LOOKUP
        let mut minecraft_paths = FxHashMap::default(); // LOOKUP
        for (tag, members) in tags {
            // LOOKUP
            let members = Arc::new(members.into_iter().cloned().collect::<FxHashSet<_>>()); // ORDER-FREE: collected into a set
            if let Some(path) = tag.strip_prefix("minecraft:") {
                minecraft_paths.insert(path.into(), Arc::clone(&members));
            }
            qualified.insert(tag.as_str().into(), members);
        }
        Self {
            qualified,
            minecraft_paths,
        }
    }

    fn contains(&self, block_id: &str, tag: &str) -> bool {
        let (namespace, path) = match tag.split_once(':') {
            Some((ns, path)) => (ns, path),
            None => ("", tag),
        };
        if path.is_empty() || validate_identifier(tag).is_err() {
            return false;
        }
        let table = if namespace.is_empty() {
            self.minecraft_paths.get(path)
        } else {
            self.qualified.get(tag)
        };
        table.is_some_and(|members| members.contains(block_id))
    }
}

/// One coherent server worldgen generation: block-state index, registry, merged block tags, and context.
pub struct Published {
    pub index: Arc<Index>,
    pub registry: &'static BlockRegistry,
    pub block_tags: Option<Arc<BlockTagTables>>,
    pub context: Option<Arc<WorldgenContext>>,
}

static PUBLISHED: RwLock<Option<Arc<Published>>> = RwLock::new(None);

thread_local! {
    /// Pinned server worldgen generation for the feature currently running on this thread.
    static FEATURE_SNAPSHOT: RefCell<Option<Arc<Published>>> = const { RefCell::new(None) };
    /// Whether this thread is inside a feature scope whose reads stay pinned to one generation.
    static IN_FEATURE: Cell<bool> = const { Cell::new(false) };
}

/// Held by each test that publishes: the published tables are process-wide.
#[cfg(any(test, feature = "test-support"))]
pub static PUBLISHING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Publish one coherent server worldgen generation (Parts, block-state index, registry, merged block tags, and context).
pub(in crate::game) fn publish(
    parts: Option<&mod_api::Parts>,
    index: &Arc<Index>,
    registry: &'static BlockRegistry,
    block_tags: Option<Arc<BlockTagTables>>,
) {
    let context = sunrise_world::native_worldgen_hooks::context();
    let next = Arc::new(Published {
        index: index.clone(),
        registry,
        block_tags,
        context,
    });
    let mut slot = PUBLISHED.write().unwrap_or_else(PoisonError::into_inner);
    mod_api::__private::publish_worldgen_parts(parts.cloned());
    *slot = Some(next);
}

/// The block-state index of the active worldgen generation (pinned inside a feature, latest outside).
pub fn index() -> Option<Arc<Index>> {
    if IN_FEATURE.get() {
        return FEATURE_SNAPSHOT.with_borrow(|snap| snap.as_ref().map(|p| p.index.clone()));
    }
    PUBLISHED
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|p| p.index.clone())
}

fn current_published() -> Option<Arc<Published>> {
    if IN_FEATURE.get() {
        return FEATURE_SNAPSHOT.with_borrow(Clone::clone);
    }
    PUBLISHED
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// Runs `f` with the active worldgen generation as a `WorldgenHost` (pinned inside a feature, latest outside).
pub(in crate::game) fn with_host<R>(
    f: impl FnOnce(&mod_api::OwningWorldgen<'_>) -> R,
) -> Option<R> {
    let published = current_published();
    let context = published
        .as_ref()
        .and_then(|p| p.context.clone())
        .or_else(sunrise_world::native_worldgen_hooks::context)?;
    let reader = WorldgenReader(&context);
    let state_with_property = |state: mod_api::BlockState, key: &str, value: &str| {
        let published = published.as_ref()?;
        let engine = published.index.to_engine(state).ok()?;
        let set = super::native_hooks::with_property(published.registry, engine, key, value)?;
        published.index.to_api(set).ok()
    };
    let state_property = |state: mod_api::BlockState, key: &str| {
        let published = published.as_ref()?;
        let engine = published.index.to_engine(state).ok()?;
        published
            .registry
            .state(engine)?
            .properties
            .get(key)
            .map(|v| v.to_string())
    };
    let block_in_tag = |block: mod_api::BlockKey, tag: &str| {
        let published = published.as_ref()?;
        let tags = published.block_tags.as_ref()?;
        let block_id = published.index.block_name(published.registry, block)?;
        Some(tags.contains(block_id, tag))
    };
    Some(f(&mod_api::OwningWorldgen::new(
        &reader,
        &state_with_property,
        &state_property,
        &block_in_tag,
    )))
}

/// Runs one feature pinned to a single coherent worldgen generation (Parts, index, block tags, and context).
pub(in crate::game) fn in_feature<T>(f: impl FnOnce() -> T) -> T {
    struct Leave {
        outer: bool,
        previous: Option<Arc<Published>>,
    }
    impl Drop for Leave {
        fn drop(&mut self) {
            IN_FEATURE.set(self.outer);
            FEATURE_SNAPSHOT.with_borrow_mut(|slot| *slot = self.previous.take());
        }
    }
    let outer = IN_FEATURE.replace(true);
    let previous = FEATURE_SNAPSHOT.with_borrow(Clone::clone);
    let _leave = Leave { outer, previous };
    if !outer {
        let guard = PUBLISHED.read().unwrap_or_else(PoisonError::into_inner);
        let snap = guard.clone();
        FEATURE_SNAPSHOT.with_borrow_mut(|slot| *slot = snap);
        return mod_api::__private::worldgen_feature(|| {
            drop(guard);
            f()
        });
    }
    mod_api::__private::worldgen_feature(f)
}

/// The engine's feature callback: one feature's Part lookups and `WorldgenHost` reads stay pinned to one generation.
pub fn feature(place: &mut dyn FnMut()) {
    in_feature(place);
}

/// Test helper reading `WorldgenHost::block_in_tag` from the currently published server worldgen generation.
#[cfg(any(test, feature = "test-support"))]
pub fn block_in_tag_for_test(block: mod_api::BlockKey, tag: &str) -> Option<bool> {
    use mod_api::WorldgenHost;
    with_host(|host| host.block_in_tag(block, tag))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::api_values::block_state;
    use mod_api::{BlockKey, WorldgenHost};
    use std::collections::{BTreeMap, HashMap, HashSet};
    use sunrise_items::items::{Items, TagRegistry};
    use sunrise_world::native_load_context::{DataLoadOrigin, LoadContext, LoadInputs};

    const FACTS: &str = r#"{"defaults":{"minecraft:air":0,"minecraft:dirt":1,"minecraft:stone":2,"example:mossy_soil":3},"states":[["a",true,false,"","minecraft:air"],["s",false,false,"","minecraft:dirt"],["s",false,false,"","minecraft:stone"],["s",false,false,"","example:mossy_soil"]]}"#;

    fn test_registry() -> &'static BlockRegistry {
        static REGISTRY: std::sync::OnceLock<BlockRegistry> = std::sync::OnceLock::new();
        REGISTRY.get_or_init(|| BlockRegistry::from_facts_json(FACTS.as_bytes()).unwrap())
    }

    fn publish_context() {
        let root = std::env::temp_dir().join("sunrise-worldgen-block-in-tag-tests");
        let load = LoadContext::new(
            DataLoadOrigin::ServerDataLoad,
            Arc::new(LoadInputs::new(BTreeMap::new(), root)),
            [],
        );
        sunrise_world::native_worldgen_hooks::publish_context(Arc::new(load.worldgen_context([])));
    }

    fn tag_tables(entries: &[(&str, &[&str])]) -> Arc<BlockTagTables> {
        let map: HashMap<String, HashSet<String>> = entries
            .iter()
            .map(|(tag, members)| {
                (
                    (*tag).to_owned(),
                    members.iter().map(|m| (*m).to_owned()).collect(),
                )
            })
            .collect();
        Arc::new(BlockTagTables::from_map(&map))
    }

    #[test]
    fn worldgen_host_block_in_tag_reads_merged_tags_on_workers_and_follows_reload() {
        let _publishing = PUBLISHING.lock().unwrap_or_else(PoisonError::into_inner);
        struct RestorePublished(Option<Arc<Published>>);
        impl Drop for RestorePublished {
            fn drop(&mut self) {
                *PUBLISHED.write().unwrap_or_else(PoisonError::into_inner) = self.0.take();
            }
        }
        let _restore = RestorePublished(
            PUBLISHED
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .clone(),
        );
        let registry = test_registry();

        // Capture a stale BlockKey whose slot does not exist after the table is replaced.
        struct StaleKey(Arc<std::sync::OnceLock<BlockKey>>);
        #[mod_api::__subscriptions]
        impl mod_api::Hooks for StaleKey {
            fn register(&self, r: &mut dyn mod_api::Registrar, _: &mod_api::RegistrationContext) {
                for n in 0..8 {
                    let key = r.block_key(&format!("example:stale_{n}"));
                    if n == 7 {
                        let _ = self.0.set(key);
                    }
                }
            }
        }
        let stale_slot = Arc::new(std::sync::OnceLock::new());
        crate::game::api_values::install_parts(&[mod_api::ModEntry::new(
            "stale",
            Box::new(StaleKey(stale_slot.clone())),
        )])
        .unwrap();
        let unresolved = *stale_slot.get().expect("stale key captured");
        crate::game::api_values::install_parts(&[]).unwrap();
        crate::game::api_values::resolve_block_definitions(registry).unwrap();

        let index = block_state::prepare(registry).unwrap();
        publish_context();

        let dirt = index
            .to_api(registry.default_state("minecraft:dirt").unwrap())
            .unwrap()
            .block();
        let stone = index
            .to_api(registry.default_state("minecraft:stone").unwrap())
            .unwrap()
            .block();
        let mossy = index
            .to_api(registry.default_state("example:mossy_soil").unwrap())
            .unwrap()
            .block();
        assert_eq!(mod_api::__private::block_key_id(unresolved), None);

        // Before block tags are loaded: returns None, even for malformed tag input.
        publish(None, &index, registry, None);
        with_host(|host| {
            assert_eq!(host.block_in_tag(dirt, "minecraft:dirt"), None);
            assert_eq!(host.block_in_tag(dirt, "INVALID!"), None);
            assert_eq!(host.block_in_tag(unresolved, "minecraft:dirt"), None);
        })
        .expect("context published");

        // Loaded but empty block-tag table: resolved block returns Some(false), unresolved returns None.
        publish(None, &index, registry, Some(tag_tables(&[])));
        with_host(|host| {
            assert_eq!(host.block_in_tag(dirt, "dirt"), Some(false));
            assert_eq!(host.block_in_tag(unresolved, "dirt"), None);
        })
        .expect("context published");

        // Initial merged block tags (vanilla + content mod + >128-byte unqualified path) on a worker thread.
        let long_path = "long_worldgen_tag_path_".repeat(7);
        let long_qualified = format!("minecraft:{long_path}");
        let initial = tag_tables(&[
            ("minecraft:dirt", &["minecraft:dirt", "example:mossy_soil"]),
            ("example:custom_soil", &["example:mossy_soil"]),
            ("example:empty_tag", &[]),
            (&long_qualified, &["minecraft:dirt"]),
        ]);
        publish(None, &index, registry, Some(initial));

        let long_path_worker = long_path.clone();
        let worker_check = std::thread::spawn(move || {
            with_host(|host| {
                assert_eq!(host.block_in_tag(dirt, "minecraft:dirt"), Some(true));
                assert_eq!(host.block_in_tag(dirt, "dirt"), Some(true));
                assert_eq!(host.block_in_tag(dirt, ":dirt"), Some(true));
                assert_eq!(host.block_in_tag(dirt, &long_path_worker), Some(true));
                assert_eq!(host.block_in_tag(mossy, "dirt"), Some(true));
                assert_eq!(host.block_in_tag(mossy, "example:custom_soil"), Some(true));
                assert_eq!(host.block_in_tag(stone, "minecraft:dirt"), Some(false));
                assert_eq!(host.block_in_tag(stone, "dirt"), Some(false));
                // Missing, empty, and malformed tag names return Some(false) without panicking.
                assert_eq!(host.block_in_tag(dirt, "example:missing"), Some(false));
                assert_eq!(host.block_in_tag(dirt, "example:empty_tag"), Some(false));
                assert_eq!(host.block_in_tag(dirt, ""), Some(false));
                assert_eq!(host.block_in_tag(dirt, ":"), Some(false));
                assert_eq!(host.block_in_tag(dirt, "minecraft:"), Some(false));
                assert_eq!(host.block_in_tag(dirt, "#dirt"), Some(false));
                assert_eq!(host.block_in_tag(dirt, "#minecraft:dirt"), Some(false));
                assert_eq!(host.block_in_tag(dirt, "..:dirt"), Some(false));
                assert_eq!(host.block_in_tag(dirt, "INVALID:dirt"), Some(false));
                assert_eq!(host.block_in_tag(dirt, "minecraft:DIRT"), Some(false));
                assert_eq!(host.block_in_tag(dirt, "a:b:c"), Some(false));
                assert_eq!(host.block_in_tag(dirt, "has space"), Some(false));
                assert_eq!(host.block_in_tag(dirt, "café"), Some(false));
                assert_eq!(host.block_in_tag(dirt, "minecraft:café"), Some(false));
                // Unresolved block key returns None, even with a malformed tag.
                assert_eq!(host.block_in_tag(unresolved, "minecraft:dirt"), None);
                assert_eq!(host.block_in_tag(unresolved, "INVALID!"), None);
            })
            .expect("worker reads published worldgen host");
        });
        worker_check.join().unwrap();

        // Successful reload publishes the new tag table; a refused reload keeps the previous table.
        let mut items = Items::default();
        assert!(!items.tags_loaded(TagRegistry::Block));
        items.set_tags(
            TagRegistry::Block,
            HashMap::from([(
                "minecraft:dirt".to_owned(),
                vec!["minecraft:stone".to_owned()],
            )]),
        );
        assert!(items.tags_loaded(TagRegistry::Block));
        let reloaded = Arc::new(BlockTagTables::from_map(&items.block_tags));
        publish(None, &index, registry, Some(reloaded));
        with_host(|host| {
            assert_eq!(host.block_in_tag(dirt, "dirt"), Some(false));
            assert_eq!(host.block_in_tag(stone, "dirt"), Some(true));
            assert_eq!(host.block_in_tag(mossy, "example:custom_soil"), Some(false));
        })
        .expect("context published");

        // Refused reload (`prepare_parts` fails before publish) leaves the published tags intact.
        struct RefusedPart;
        #[mod_api::sunrise_part]
        impl mod_api::BlockPart for RefusedPart {}
        struct RefusedMod;
        #[mod_api::__subscriptions]
        impl mod_api::Hooks for RefusedMod {
            fn register(&self, r: &mut dyn mod_api::Registrar, _: &mod_api::RegistrationContext) {
                let dirt = r.block_key("minecraft:dirt");
                r.block_part(dirt, RefusedPart);
            }
        }
        crate::game::api_values::install_parts(&[mod_api::ModEntry::new(
            "refused",
            Box::new(RefusedMod),
        )])
        .unwrap();
        let refused = mod_api::__private::prepare_parts(
            &HashMap::from([(
                "minecraft:dirt".to_owned(),
                HashSet::from(["minecraft:dirt".to_owned()]),
            )]),
            &HashMap::new(),
            mod_api::__private::KnownIds {
                block: &|_| false,
                item: &|_| false,
            },
        );
        assert!(refused.is_err());
        with_host(|host| {
            assert_eq!(host.block_in_tag(dirt, "dirt"), Some(false));
            assert_eq!(host.block_in_tag(stone, "dirt"), Some(true));
        })
        .expect("context published");
    }
}
