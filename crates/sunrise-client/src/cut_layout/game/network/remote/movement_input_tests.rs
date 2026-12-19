//! Exercise the real local-player movement caller with and without a native listener.
#![cfg(feature = "client")]
use crate::game::server_side::native_entity_refs::tests::with_client_game;
use mod_api::{ClientHost, Hooks, MovementInputUpdateEvent};
use sunrise_gameplay_common::game::remote::{Keys, Vec3};
use sunrise_sim::motion::PlayerMotion;
use winit::keyboard::KeyCode;

pub(crate) struct Native;
#[mod_api::__subscriptions]
impl Hooks for Native {
    fn movement_input_update(&self, _: &dyn ClientHost, event: &mut MovementInputUpdateEvent<'_>) {
        let input = &mut *event.input;
        let keys = &mut input.key_presses;
        if keys.right {
            keys.forward = true;
            keys.jump = false;
        } else if keys.left {
            input.move_vector = [0.25, -0.5];
        } else if keys.backward {
            keys.forward = true;
            keys.left = true;
            keys.right = true;
            keys.sprint = true;
            input.move_vector = [0.5, 0.25];
        } else if keys.jump {
            input.move_vector = [f32::MAX, 0.25];
            keys.sneak = true;
        } else if !keys.forward {
            keys.forward = true;
            keys.sprint = true;
            input.move_vector = [0.0, 1.0];
        }
    }
}

pub(crate) fn reset_player(
    game: &mut sunrise_client_gameplay::game::ClientGame<'_>,
    lp: &mut sunrise_client_gameplay::game::ClientTurn,
    food: i32,
) {
    let mut player = PlayerMotion::new(game.motion, Vec3::new(8.0, 64.0, 8.0));
    player.client_side = true;
    player.health.food.food = food;
    player.ground.on_ground = true;
    lp.common.pl.player.set_live(player);
    game.clear_device_keys();
    lp.common.pl.using = None;
    let remote = game.client.remote.as_mut().unwrap();
    remote.health = (20.0, food, 5.0);
    remote.was_sprinting = false;
    remote.last_input = 0;
}

#[allow(unused_imports)]
pub(crate) use crate::game::client_side::remote_client::movement_input_tests::connect;

pub(crate) fn tick(
    game: &mut sunrise_client_gameplay::game::ClientGame<'_>,
    lp: &mut sunrise_client_gameplay::game::ClientTurn,
) {
    if let Some(input) = game.tick_local_player(lp, Vec::new(), 7, None).unwrap() {
        game.remote_send_state(lp, input);
    }
}

#[test]
#[ignore = "daily"]
fn movement_input_passive_listener_preserves_sprint() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    struct Observe(Arc<AtomicBool>);
    #[mod_api::__subscriptions]
    impl Hooks for Observe {
        fn movement_input_update(
            &self,
            _: &dyn ClientHost,
            event: &mut MovementInputUpdateEvent<'_>,
        ) {
            if event.input.key_presses.forward && !event.input.key_presses.sprint {
                self.0.store(true, Ordering::Relaxed);
            }
        }
    }
    let saw_released_sprint = Arc::new(AtomicBool::new(false));
    let mods = vec![mod_api::ModEntry::new(
        "observer",
        Box::new(Observe(saw_released_sprint.clone())),
    )];
    mod_platform::testing::with_mods(mods.into(), || {
        with_client_game(|game| {
            game.with_here(|game, lp| {
                let server = connect(game, lp);
                reset_player(game, lp, 20);
                game.insert_device_key(KeyCode::KeyW);
                game.insert_device_key(KeyCode::ControlLeft);
                tick(game, lp);
                assert!(lp.common.pl.player.as_ref().unwrap().sprinting);
                game.remove_device_key(&KeyCode::ControlLeft);
                tick(game, lp);
                assert!(saw_released_sprint.load(Ordering::Relaxed));
                assert!(
                    lp.common.pl.player.as_ref().unwrap().sprinting,
                    "vanilla latch"
                );
                assert_eq!(game.client.remote.as_ref().unwrap().last_input, 1);
                assert!(game.client.remote.as_ref().unwrap().was_sprinting);

                reset_player(game, lp, 20);
                game.insert_device_key(KeyCode::KeyW);
                tick(game, lp);
                assert!(!lp.common.pl.player.as_ref().unwrap().sprinting);
                game.clear_device_keys();
                tick(game, lp);
                game.insert_device_key(KeyCode::KeyW);
                tick(game, lp);
                assert!(
                    lp.common.pl.player.as_ref().unwrap().sprinting,
                    "vanilla double tap"
                );
                server.shutdown();
            });
        });
    });
}

#[test]
#[ignore = "daily"]
fn movement_input_sends_auto_jump_with_the_edited_keys() {
    let mods = vec![mod_api::ModEntry::new("movement", Box::new(Native))];
    mod_platform::testing::with_mods(mods.into(), || {
        with_client_game(|game| {
            game.with_here(|game, lp| {
                let server = connect(game, lp);
                reset_player(game, lp, 20);
                // Right selects the listener's edits: add forward and clear jump.
                game.insert_device_key(KeyCode::KeyD);
                game.insert_device_key(KeyCode::Space);
                lp.common.pl.player.as_mut().unwrap().auto_jump_time = 1;
                tick(game, lp);
                let player = lp.common.pl.player.as_ref().unwrap();
                assert!(player.was_auto_jump);
                assert_eq!(player.move_vector, [-1.0, 0.0]);
                assert_eq!(game.client.remote.as_ref().unwrap().last_input, 1 | 8 | 16);
                tick(game, lp);
                assert!(!lp.common.pl.player.as_ref().unwrap().was_auto_jump);
                assert_eq!(game.client.remote.as_ref().unwrap().last_input, 1 | 8);
                server.shutdown();
            });
        });
    });
}

#[test]
#[ignore = "daily"]
fn movement_input_without_listeners_keeps_vanilla_latch_double_tap_and_controller() {
    mod_platform::testing::with_mods(Vec::new().into(), || {
        with_client_game(|game| {
            game.with_here(|game, lp| {
                let server = connect(game, lp);
                let keys = game.update_movement_input(
                    lp,
                    Keys {
                        forward: true,
                        analog: Some([0.2, 0.8]),
                        ..Keys::default()
                    },
                );
                assert_eq!(keys.direction(), [0.2, 0.8]);
                reset_player(game, lp, 20);
                game.insert_device_key(KeyCode::KeyW);
                game.insert_device_key(KeyCode::ControlLeft);
                tick(game, lp);
                assert!(lp.common.pl.player.as_ref().unwrap().sprinting);
                game.remove_device_key(&KeyCode::ControlLeft);
                tick(game, lp);
                assert!(
                    lp.common.pl.player.as_ref().unwrap().sprinting,
                    "vanilla latch"
                );
                game.clear_device_keys();
                tick(game, lp);
                assert!(!lp.common.pl.player.as_ref().unwrap().sprinting);
                reset_player(game, lp, 20);
                game.insert_device_key(KeyCode::KeyW);
                tick(game, lp);
                assert!(!lp.common.pl.player.as_ref().unwrap().sprinting);
                game.clear_device_keys();
                tick(game, lp);
                game.insert_device_key(KeyCode::KeyW);
                tick(game, lp);
                assert!(
                    lp.common.pl.player.as_ref().unwrap().sprinting,
                    "vanilla double tap"
                );
                server.shutdown();
            });
        });
    });
}

#[test]
#[ignore = "daily"]
fn movement_input_disabled_listener_keeps_vanilla_keys() {
    mod_platform::testing::with_mods(
        vec![mod_api::ModEntry::new("movement", Box::new(Native))].into(),
        || {
            assert!(mod_api::__private::set_mod_enabled("movement", false));
            with_client_game(|game| {
                game.with_here(|game, lp| {
                    let keys = game.update_movement_input(
                        lp,
                        Keys {
                            forward: true,
                            analog: Some([0.2, 0.8]),
                            ..Keys::default()
                        },
                    );
                    assert_eq!(keys.direction(), [0.2, 0.8]);
                    assert!(!keys.sprint);
                    let keys = game.update_movement_input(lp, Keys::default());
                    assert_eq!(keys.direction(), [0.0, 0.0]);
                    assert!(!keys.forward && !keys.sprint);
                    assert!(mod_api::__private::set_mod_enabled("movement", true));
                    let keys = game.update_movement_input(lp, Keys::default());
                    assert_eq!(keys.direction(), [0.0, 1.0]);
                    assert!(keys.forward && keys.sprint);
                    assert!(mod_api::__private::set_mod_enabled("movement", false));
                    let keys = game.update_movement_input(lp, Keys::default());
                    assert_eq!(keys.direction(), [0.0, 0.0]);
                    assert!(!keys.forward && !keys.sprint);
                });
            });
        },
    );
}

#[path = "local_rotation_tests.rs"]
pub(crate) mod local_rotation_tests;

/// LocalPlayer.isShiftKeyDown is the input's sneak while the player rides too, so the
/// sneak held to get off already counts on the first tick out of the vehicle.
#[test]
#[ignore = "daily"]
fn the_sneak_key_counts_while_riding() {
    mod_platform::testing::with_mods(Vec::new().into(), || {
        with_client_game(|game| {
            game.with_here(|game, lp| {
                let server = connect(game, lp);
                use sunrise_client_gameplay::game::client_side::remote_tags::built_in_damage_types;
                let damage_types = built_in_damage_types();
                let remote = game.client.remote.as_mut().unwrap();
                std::sync::Arc::make_mut(&mut remote.registries).add(damage_types);
                game.install_remote_tags(lp);
                crate::game::remote::tests::spawn_menu_test(game, lp);
                game.client.remote.as_mut().unwrap().level_load.finish();
                reset_player(game, lp, 20);
                game.spawn_entity(lp, 5, "minecraft:oak_boat", [8.0, 64.0, 8.0], [0.0; 3]);
                let boat_key = game
                    .client
                    .replicas
                    .key_by_wire_i32(5)
                    .expect("the boat replica spawned above");
                let boat = sunrise_gameplay_common::game::boats_common::Boat::new(
                    "oak".into(),
                    Vec3::new(8.0, 64.0, 8.0),
                    0.0,
                );
                lp.common.lv.bodies.boats.insert(boat_key, boat);
                game.seat_local_on(5);
                game.insert_device_key(KeyCode::ShiftLeft);
                tick(game, lp);
                assert_eq!(game.local_vehicle(), Some(5));
                assert!(lp.common.pl.player.as_ref().unwrap().shift_key_down);
                server.shutdown();
            });
        });
    });
}
