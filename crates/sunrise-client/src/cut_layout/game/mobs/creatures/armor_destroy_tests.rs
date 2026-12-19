use sunrise_gameplay_common::game::creatures::MobEvent;
use sunrise_items::items::ItemStack;

#[test]
#[ignore = "daily"]
fn body_armor_guards_and_break_event_are_preserved() {
    use sunrise_core::equipment_slot::EquipmentSlot;
    use sunrise_core::geometry::Vec3;
    use sunrise_sim::mobs::Mob;
    use sunrise_sim::store::{
        base::{DEFAULT_MAX_AIR, EntityBase},
        cold::ColdBase,
    };
    with_game(|game| {
        game.with_turn(|game, lp| {
            let kind = game.res.mob_types().get("minecraft:horse").unwrap().clone();
            let mob = Mob::new(kind, 0.0);
            let base = EntityBase::new(
                mod_api::EntityId::new(21).unwrap(),
                mob.kind.type_key,
                [0, 0, 0, 21],
                Vec3::ZERO,
                DEFAULT_MAX_AIR,
            );
            let key = game.admit_new_mob(lp, base, ColdBase::new(), mob);
            game.start_audio_capture();
            let sword = ItemStack::new("minecraft:diamond_sword", 1);
            lp.common
                .lv
                .bodies
                .mobs
                .get_mut(key)
                .unwrap()
                .set_equipment_stack(EquipmentSlot::Body as usize, Some(sword.clone()));
            game.hurt_mob_armor(
                lp,
                21,
                4.0,
                &sunrise_sim::health::NO_ATTACK.player_source("minecraft:generic", 0),
            );
            assert_eq!(
                lp.common
                    .lv
                    .bodies
                    .mobs
                    .get(key)
                    .unwrap()
                    .item_by_slot(EquipmentSlot::Body),
                Some(sword)
            );
            let resistant = ItemStack::new("minecraft:netherite_chestplate", 1);
            assert!(
                !game
                    .stack_can_be_hurt_by(&resistant, "minecraft:lava")
                    .unwrap()
            );
            lp.common
                .lv
                .bodies
                .mobs
                .get_mut(key)
                .unwrap()
                .set_equipment_stack(EquipmentSlot::Body as usize, Some(resistant.clone()));
            game.hurt_mob_armor(
                lp,
                21,
                4.0,
                &sunrise_sim::health::NO_ATTACK.player_source("minecraft:lava", 0),
            );
            assert_eq!(
                lp.common
                    .lv
                    .bodies
                    .mobs
                    .get(key)
                    .unwrap()
                    .item_by_slot(EquipmentSlot::Body),
                Some(resistant)
            );
            let source = mod_api::ItemDamageSource {
                damage_type: mod_api::Identifier::parse("minecraft:lava").unwrap(),
                direct: None,
                causing: None,
                position: None,
            };
            let mut vulnerable = ItemStack::new("minecraft:netherite_chestplate", 1);
            vulnerable.data_mut().set_other(
                "!minecraft:damage_resistant",
                Some(sunrise_core::nbt::Tag::compound(
                    [] as [(&str, sunrise_core::nbt::Tag); 0]
                )),
            );
            assert_eq!(
                game.item_resource_can_be_hurt_by(&vulnerable, &source),
                Some(true)
            );
            lp.common
                .lv
                .bodies
                .mobs
                .get_mut(key)
                .unwrap()
                .set_equipment_stack(EquipmentSlot::Body as usize, Some(vulnerable));
            game.hurt_mob_armor(
                lp,
                21,
                4.0,
                &sunrise_sim::health::NO_ATTACK.player_source("minecraft:lava", 0),
            );
            assert_eq!(
                lp.common
                    .lv
                    .bodies
                    .mobs
                    .get(key)
                    .unwrap()
                    .item_by_slot(EquipmentSlot::Body)
                    .unwrap()
                    .damage,
                1
            );
            let mut resistant = ItemStack::new("minecraft:netherite_chestplate", 1);
            resistant.data_mut().set_other(
                "minecraft:damage_resistant",
                Some(sunrise_core::nbt::Tag::compound([(
                    "types",
                    sunrise_core::nbt::Tag::String("#minecraft:is_fire".into()),
                )])),
            );
            assert_eq!(
                game.item_resource_can_be_hurt_by(&resistant, &source),
                Some(false)
            );
            lp.common
                .lv
                .bodies
                .mobs
                .get_mut(key)
                .unwrap()
                .set_equipment_stack(EquipmentSlot::Body as usize, Some(resistant));
            game.hurt_mob_armor(
                lp,
                21,
                4.0,
                &sunrise_sim::health::NO_ATTACK.player_source("minecraft:lava", 0),
            );
            assert_eq!(
                lp.common
                    .lv
                    .bodies
                    .mobs
                    .get(key)
                    .unwrap()
                    .item_by_slot(EquipmentSlot::Body)
                    .unwrap()
                    .damage,
                0
            );
            let mut armor = ItemStack::new("minecraft:wolf_armor", 1);
            armor.damage = game.items().get(&armor.item).unwrap().max_damage - 1;
            lp.common
                .lv
                .bodies
                .mobs
                .get_mut(key)
                .unwrap()
                .set_equipment_stack(EquipmentSlot::Body as usize, Some(armor));
            game.hurt_mob_armor(
                lp,
                21,
                4.0,
                &sunrise_sim::health::NO_ATTACK.player_source("minecraft:generic", 0),
            );
            assert!(
                lp.common
                    .lv
                    .bodies
                    .mobs
                    .get(key)
                    .unwrap()
                    .item_by_slot(EquipmentSlot::Body)
                    .is_none()
            );
            assert_eq!(
                lp.lv.lan_queues.entity_events.last().map(|event| event.1),
                Some(65)
            );
        });
    });
}

#[test]
#[ignore = "daily"]
fn sun_protection_uses_mob_draw_and_broadcasts_break() {
    use sunrise_core::equipment_slot::EquipmentSlot;
    use sunrise_core::{geometry::Vec3, random::RandomSource};
    use sunrise_sim::mobs::Mob;
    use sunrise_sim::store::{
        base::{DEFAULT_MAX_AIR, EntityBase},
        cold::ColdBase,
    };
    with_game(|game| {
        game.with_turn(|game, lp| {
            let kind = game
                .res
                .mob_types()
                .get("minecraft:zombie")
                .unwrap()
                .clone();
            let mob = Mob::new(kind, 0.0);
            let base = EntityBase::new(
                mod_api::EntityId::new(21).unwrap(),
                mob.kind.type_key,
                [0, 0, 0, 21],
                Vec3::ZERO,
                DEFAULT_MAX_AIR,
            );
            let key = game.admit_new_mob(lp, base, ColdBase::new(), mob);
            let mut helmet = ItemStack::new("minecraft:diamond_helmet", 1);
            helmet.damage = game.items().get(&helmet.item).unwrap().max_damage - 1;
            lp.common
                .lv
                .bodies
                .mobs
                .get_mut(key)
                .unwrap()
                .set_equipment_stack(EquipmentSlot::Head as usize, Some(helmet));
            game.start_audio_capture();
            while lp
                .common
                .lv
                .bodies
                .mobs
                .get(key)
                .unwrap()
                .random
                .clone()
                .next_int_bound(2)
                != Ok(1)
            {
                let _ = lp
                    .common
                    .lv
                    .bodies
                    .mobs
                    .get_mut(key)
                    .unwrap()
                    .random
                    .next_int_bound(2);
            }
            game.wear_sun_protection(lp, 21);
            assert!(
                lp.common
                    .lv
                    .bodies
                    .mobs
                    .get(key)
                    .unwrap()
                    .item_by_slot(EquipmentSlot::Head)
                    .is_none()
            );
            assert_eq!(
                lp.lv.lan_queues.entity_events.last().map(|event| event.1),
                Some(49)
            );
        });
    });
}
use mod_api::EquipmentSlot;
use {
    sunrise_gameplay::game::native_entity_refs::tests::with_game,
    sunrise_gameplay_common::game::answered_wear, sunrise_gameplay_common::game::durability_damage,
};

/// The live entity `id` names in this level.
fn entity_key(
    lp: &sunrise_gameplay::game::server_side::ServerTurn,
    id: u32,
) -> Option<sunrise_sim::store::key::EntityKey> {
    lp.common
        .lv
        .store
        .by_id(mod_api::EntityId::new(id)?)?
        .entity_key()
}

fn entry(slot: EquipmentSlot, new_damage: f32) -> mod_api::ArmorHurt {
    mod_api::ArmorHurt {
        slot,
        stack: mod_api::ItemStack::new(
            mod_api::__private::item_key("minecraft:diamond_helmet").unwrap(),
            1,
        )
        .unwrap(),
        damage: 2.0,
        new_damage,
    }
}

/// A mod that clears the entries, or removes one, leaves vanilla's wear (no panic).
#[test]
fn a_cleared_armor_hurt_entry_keeps_vanilla_wear() {
    mod_platform::testing::with_mods(Vec::<mod_api::ModEntry>::new().into(), || {
        mod_api::__private::resolve_items(["minecraft:diamond_helmet"]).unwrap();
        assert_eq!(answered_wear(&[], EquipmentSlot::Body, 3), 3);
        let entries = [entry(EquipmentSlot::Head, 5.0)];
        assert_eq!(answered_wear(&entries, EquipmentSlot::Chest, 2), 2);
        assert_eq!(answered_wear(&entries, EquipmentSlot::Head, 2), 5);
        assert_eq!(
            answered_wear(&[entry(EquipmentSlot::Head, -1.0)], EquipmentSlot::Head, 2),
            0
        );
    });
}

/// `(int) Math.max(1.0F, damage / 4.0F)`.
#[test]
fn durability_damage_is_vanillas() {
    assert_eq!(durability_damage(0.5) as u32, 1);
    assert_eq!(durability_damage(8.0) as u32, 2);
    assert_eq!(durability_damage(11.9) as u32, 2);
}

/// Without a canceled break the effects play; with no break applied the
/// `otherwise` events do (a canceled break plays no sound and the ravager jumps).
#[test]
#[ignore = "daily"]
fn a_break_effect_follows_only_an_applied_break() {
    with_game(|game| {
        game.with_turn(|game, lp| {
            let id = game
                .spawn_mob(
                    lp,
                    "minecraft:ravager",
                    [0.5, 70.0, 0.5],
                    false,
                    sunrise_gameplay_common::game::creatures::SpawnSite::Plain,
                )
                .unwrap();
            let jump =
                |_game: &mut sunrise_gameplay::game::ServerGame<'_>,
                 lp: &mut sunrise_gameplay::game::server_side::ServerTurn| {
                    lp.common
                        .lv
                        .bodies
                        .mobs
                        .get(entity_key(lp, id).unwrap())
                        .unwrap()
                        .ai
                        .jumping
                };
            let ifbroke = || MobEvent::IfBroke {
                mob: id,
                effects: Vec::new(),
                otherwise: vec![MobEvent::Jump { mob: id }],
            };
            // No break of this mob in the batch: the otherwise events run.
            lp.common
                .lv
                .bodies
                .mobs
                .get_mut(entity_key(lp, id).unwrap())
                .unwrap()
                .ai
                .jumping = false;
            game.handle_mob_events(lp, vec![ifbroke()]).unwrap();
            assert!(jump(game, lp));
            // An applied break (no mod cancels): the effects run, the jump does not.
            lp.common
                .lv
                .bodies
                .mobs
                .get_mut(entity_key(lp, id).unwrap())
                .unwrap()
                .ai
                .jumping = false;
            game.handle_mob_events(
                lp,
                vec![
                    MobEvent::BreakBlock {
                        pos: [0, 200, 0],
                        drop: false,
                        by: Some(id),
                        breaker: None,
                    },
                    ifbroke(),
                ],
            )
            .unwrap();
            assert!(!jump(game, lp));
        });
    });
}

/// An enderman's pick-up is refused when the block is no longer the one decided on.
#[test]
#[ignore = "daily"]
fn an_enderman_does_not_take_a_changed_block() {
    with_game(|game| {
        game.with_turn(|game, lp| {
            let id = game
                .spawn_mob(
                    lp,
                    "minecraft:enderman",
                    [0.5, 70.0, 0.5],
                    false,
                    sunrise_gameplay_common::game::creatures::SpawnSite::Plain,
                )
                .unwrap();
            let stone = game
                .pack
                .assets
                .registry
                .default_state("minecraft:stone")
                .unwrap();
            let dirt = game
                .pack
                .assets
                .registry
                .default_state("minecraft:dirt")
                .unwrap();
            let pos = [0, 64, 0];
            lp.common.lv.world.chunks.insert(
                (0, 0),
                std::sync::Arc::new(sunrise_level::chunk::Chunk::empty(0, 0)),
            );
            lp.common.lv.world.set(0, 64, 0, dirt).unwrap();
            let key = entity_key(lp, id).unwrap();
            game.with_mob_synced(lp, key, |w| {
                w.species_mut().unwrap().set_carried(Some(
                    sunrise_sim::store::synced::types::SlotBlockState(stone.0 as i32),
                ))
            })
            .unwrap();
            game.handle_mob_events(
                lp,
                vec![MobEvent::TakeBlock {
                    mob: id,
                    pos,
                    state: stone,
                }],
            )
            .unwrap();
            assert_eq!(lp.common.lv.world.block(0, 64, 0), dirt);
            assert!(
                sunrise_sim::mobs::mob_synced_ref(&lp.common.lv.store, entity_key(lp, id).unwrap())
                    .unwrap()
                    .species()
                    .and_then(|s| s.carried())
                    .flatten()
                    .is_none()
            );
        });
    });
}

use sunrise_gameplay_common::game::tables::GameItems as _;

use sunrise_gameplay_common::game::creatures::ModGameExt1 as _;

use sunrise_gameplay_common::game::native_components::NativeComponentsGameExt1 as _;
