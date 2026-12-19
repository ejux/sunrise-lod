#![cfg(test)]
use sunrise_gameplay_common::game::native_entity_refs_common::NativeEntityRefsCommonGameExt1 as _;

#[cfg(test)]
pub(crate) mod tests {
    use std::ops::ControlFlow;
    use sunrise_gameplay_common::game::api_values::TryIntoApi;
    use {
        crate::game::native_state_shapes::*,
        sunrise_gameplay_common::game::native_state_shapes::BlockShapeKind,
    };

    fn admit_stand(
        game: &mut sunrise_gameplay::game::ServerGame<'_>,
        lp: &mut sunrise_gameplay::game::server_side::ServerTurn,
        id: u32,
        at: sunrise_core::geometry::Vec3,
        marker: bool,
    ) -> sunrise_sim::store::key::EntityKey {
        let mut stand = sunrise_sim::entities::ArmorStand::new(at, 0.0);
        stand.marker = marker;
        let base = sunrise_sim::store::base::EntityBase::new(
            mod_api::EntityId::new(id).unwrap(),
            mod_api::__private::entity_types::ARMOR_STAND,
            [0, 0, 0, id as i32],
            at,
            sunrise_sim::store::base::DEFAULT_MAX_AIR,
        );
        game.admit_new_armor_stand(lp, base, sunrise_sim::store::cold::ColdBase::new(), stand)
    }

    /// `BlockState.getVisualShape`: nothing for glass, iron bars and powder snow, a full
    /// block for soul sand and mud, the outline for a snow layer and a fence, the collision
    /// shape for any other block.
    #[test]
    #[ignore = "daily"]
    fn visual_shape_follows_vanilla_overrides() {
        sunrise_gameplay::game::native_entity_refs::tests::with_game(|game| {
            game.with_turn(|game, lp| {
                let level = game.level(lp, "minecraft:overworld").unwrap();
                for (block, expected) in [
                    ("minecraft:glass", Vec::new()),
                    ("minecraft:iron_bars", Vec::new()),
                    ("minecraft:powder_snow", Vec::new()),
                    ("minecraft:soul_sand", vec![[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]),
                    ("minecraft:mud", vec![[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]),
                    ("minecraft:snow", vec![[0.0, 0.0, 0.0, 1.0, 0.125, 1.0]]),
                    (
                        "minecraft:oak_fence",
                        vec![[0.375, 0.0, 0.375, 0.625, 1.0, 0.625]],
                    ),
                    ("minecraft:stone_slab", vec![[0.0, 0.0, 0.0, 1.0, 0.5, 1.0]]),
                ] {
                    let state = game.pack.assets.registry.default_state(block).unwrap();
                    let mut boxes = Vec::new();
                    assert_eq!(
                        level.visit_block_shape(
                            &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                            state.try_into_api().unwrap(),
                            [0, 64, 0],
                            BlockShapeKind::Visual,
                            &mut |bounds| {
                                boxes.push(bounds);
                                ControlFlow::Continue(())
                            }
                        ),
                        Some(ControlFlow::Continue(())),
                        "{block}"
                    );
                    assert_eq!(boxes, expected, "{block}");
                }
            })
        });
    }

    #[test]
    #[ignore = "daily"]
    fn supplied_shape_state_does_not_replace_world_state() {
        sunrise_gameplay::game::native_entity_refs::tests::with_game(|game| {
            game.with_turn(|game, lp| {
                let level = game.level(lp, "minecraft:overworld").unwrap();
                let pos = [0, 64, 0];
                let stone = game
                    .pack
                    .assets
                    .registry
                    .default_state("minecraft:stone")
                    .unwrap();
                let slab = game
                    .pack
                    .assets
                    .registry
                    .default_state("minecraft:stone_slab")
                    .unwrap();
                let before = lp.common.lv.world.block(pos[0], pos[1], pos[2]);
                assert_ne!(before, stone);
                for kind in [BlockShapeKind::Outline, BlockShapeKind::Collision] {
                    for (state, expected) in [
                        (stone, vec![[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]),
                        (slab, vec![[0.0, 0.0, 0.0, 1.0, 0.5, 1.0]]),
                        (before, Vec::new()),
                    ] {
                        let mut boxes = Vec::new();
                        assert_eq!(
                            level.visit_block_shape(
                                &sunrise_gameplay::game::server_side::ServerAtRef {
                                    g: game,
                                    lp: &*lp
                                },
                                state.try_into_api().unwrap(),
                                pos,
                                kind,
                                &mut |bounds| {
                                    boxes.push(bounds);
                                    ControlFlow::Continue(())
                                }
                            ),
                            Some(ControlFlow::Continue(()))
                        );
                        assert_eq!(boxes, expected);
                    }
                }
                assert_eq!(lp.common.lv.world.block(pos[0], pos[1], pos[2]), before);
            });
        });
    }

    /// `CollisionGetter.isUnobstructed(state, pos, CollisionContext.empty())`: a standing armor
    /// stand blocks a full block, does not block a slab whose top is below the stand's feet, a
    /// marker stand blocks nothing, and a state with no collision shape is never obstructed. A
    /// parked level is read, a stale handle is `Err(Stale)` and a client is `Err(Unavailable)`.
    /// Runs in its own process: `with_game` publishes process-wide game tables.
    #[test]
    #[ignore = "daily"]
    fn is_unobstructed_tests_the_supplied_states_shape_against_building_entities() {
        sunrise_gameplay_common::game::in_own_process(
            "game::native_state_shapes::tests::is_unobstructed_tests_the_supplied_states_shape_against_building_entities",
            is_unobstructed_tests_the_supplied_states_shape_isolated,
        );
    }

    fn is_unobstructed_tests_the_supplied_states_shape_isolated() {
        use mod_api::LevelReadError;
        use sunrise_core::geometry::Vec3;
        sunrise_gameplay::game::native_entity_refs::tests::with_game(|game| {
            game.with_turn(|game, lp| {
                let level = game.level(lp, "minecraft:overworld").unwrap();
                let pos = [0, 64, 0];
                let state = |name: &str| {
                    let id = game.pack.assets.registry.default_state(name).unwrap();
                    id.try_into_api().unwrap()
                };
                let (stone, slab, air) = (
                    state("minecraft:stone"),
                    state("minecraft:stone_slab"),
                    state("minecraft:air"),
                );
                for state in [stone, slab, air] {
                    assert_eq!(
                        level.is_unobstructed(
                            &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                            pos,
                            state
                        ),
                        Ok(true)
                    );
                }
                // Feet at y 64.6: above the slab's top (64.5), inside the full block.
                admit_stand(game, lp, 9101, Vec3::new(0.5, 64.6, 0.5), false);
                assert_eq!(
                    level.is_unobstructed(
                        &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                        pos,
                        stone
                    ),
                    Ok(false)
                );
                assert_eq!(
                    level.is_unobstructed(
                        &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                        pos,
                        slab
                    ),
                    Ok(true)
                );
                assert_eq!(
                    level.is_unobstructed(
                        &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                        pos,
                        air
                    ),
                    Ok(true)
                );
                assert_eq!(
                    level.is_unobstructed(
                        &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                        [4, 64, 0],
                        stone
                    ),
                    Ok(true)
                );
                // Feet at y 64.4: inside the slab's shape too.
                lp.common.lv.bodies.armor_stands = Default::default();
                admit_stand(game, lp, 9102, Vec3::new(0.5, 64.4, 0.5), false);
                assert_eq!(
                    level.is_unobstructed(
                        &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                        pos,
                        slab
                    ),
                    Ok(false)
                );
                // `Entity.blocksBuilding` is false for a marker armor stand.
                lp.common.lv.bodies.armor_stands = Default::default();
                admit_stand(game, lp, 9103, Vec3::new(0.5, 64.4, 0.5), true);
                assert_eq!(
                    level.is_unobstructed(
                        &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                        pos,
                        stone
                    ),
                    Ok(true)
                );
                lp.common.lv.bodies.armor_stands = Default::default();

                let stale = mod_api::LevelRef::new(
                    mod_api::WorldEpoch::new(level.epoch().get() + 1),
                    level.dimension(),
                );
                assert_eq!(
                    stale.is_unobstructed(
                        &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                        pos,
                        stone
                    ),
                    Err(LevelReadError::Stale)
                );
                // The Overworld stays readable while parked, its blockers with it.
                admit_stand(game, lp, 9104, Vec3::new(0.5, 64.6, 0.5), false);
                game.set_root_dim(lp, sunrise_gameplay_common::game::Dim::Nether)
                    .unwrap();
                assert_eq!(
                    level.is_unobstructed(
                        &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                        pos,
                        stone
                    ),
                    Ok(false)
                );
                assert_eq!(
                    level.is_unobstructed(
                        &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                        [4, 64, 0],
                        stone
                    ),
                    Ok(true)
                );
                game.options.execution_role =
                    sunrise_gameplay_common::game::execution_role::ExecutionRole::Client;
                assert_eq!(
                    level.is_unobstructed(
                        &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                        pos,
                        stone
                    ),
                    Err(LevelReadError::Unavailable)
                );
            });
        });
    }

    /// `ServerPlayer.die` leaves the player in the level: its body blocks building until
    /// `LivingEntity.tickDeath` removes it at death tick 20 (`EntityGetter.isUnobstructed`
    /// skips only removed entities and spectators).
    /// Runs in its own process: `with_game` publishes process-wide game tables.
    #[test]
    #[ignore = "daily"]
    fn is_unobstructed_counts_a_dead_guest_until_its_body_is_removed() {
        sunrise_gameplay_common::game::in_own_process(
            "game::native_state_shapes::tests::is_unobstructed_counts_a_dead_guest_until_its_body_is_removed",
            is_unobstructed_counts_a_dead_guest_isolated,
        );
    }

    fn is_unobstructed_counts_a_dead_guest_isolated() {
        sunrise_gameplay::game::native_entity_refs::tests::with_game(|game| {
            game.with_turn(|game, lp| {
                let level = game.level(lp, "minecraft:overworld").unwrap();
                let pos = [0, 64, 0];
                let stone = game
                    .pack
                    .assets
                    .registry
                    .default_state("minecraft:stone")
                    .unwrap()
                    .try_into_api()
                    .unwrap();
                assert_eq!(
                    level.is_unobstructed(
                        &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                        pos,
                        stone
                    ),
                    Ok(true)
                );
                sunrise_gameplay::game::native_player_death::tests::add_guest(game, lp);
                fn set(game: &mut sunrise_gameplay::game::ServerGame<'_>, death_time: u32) {
                    let key = game
                        .server
                        .lan
                        .as_mut()
                        .unwrap()
                        .hub
                        .guests
                        .update(0, |guest| {
                            guest.dimension =
                                sunrise_gameplay_common::game::Dim::Overworld.id().into();
                            guest.loaded = true;
                            guest.player
                        });
                    let mut body = game.server.players.get_mut(key).unwrap().body_parts();
                    body.body.set_position([0.5, 64.0, 0.5]);
                    body.body.set_health(0.0);
                    body.death.dead = true;
                    body.death.death_time = death_time;
                }
                for death_time in [0, 19] {
                    set(game, death_time);
                    assert_eq!(
                        level.is_unobstructed(
                            &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                            pos,
                            stone
                        ),
                        Ok(false),
                        "death tick {death_time}"
                    );
                }
                set(game, 20);
                assert_eq!(
                    level.is_unobstructed(
                        &sunrise_gameplay::game::server_side::ServerAtRef { g: game, lp: &*lp },
                        pos,
                        stone
                    ),
                    Ok(true)
                );
            });
        });
    }
}
