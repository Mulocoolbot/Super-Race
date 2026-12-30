use std::fs;
use std::path::Path;
use std::time::Duration;

use bevy::app::AppExit;
use bevy::input::keyboard::{Key, KeyboardInput};
use bevy::input::{ButtonState, InputPlugin};
use bevy::prelude::*;
use bevy::render::view::update_frusta;
use bevy::state::app::StatesPlugin;
use bevy::time::TimeUpdateStrategy;
use bevy::transform::TransformSystem;
use bevy::window::PrimaryWindow;
use sim_core::{
    DamageEvent, ImpactSurface, MarshalAction, MarshalState, MarshalTask, ModularPartSlot,
    PartRepairEvent, TrackHazard, NUM_CARS,
};
use super_race_client::assets_loader::{AssetManifest, ResolvedAssets};
use super_race_client::camera::{CameraMode, CameraRig, CameraRigPlugin};
use super_race_client::crash_fx::debris_solver::{ActiveDebrisInstance, RestingDebrisInstance};
use super_race_client::crash_fx::{
    CrashFxPlugin, MarshalRigVisual, WheelTetherMesh, ACTIVE_DEBRIS_POOL_MAX,
    VISIBLE_RESTING_DEBRIS_MAX,
};
use super_race_client::culling::{CullingPlugin, VisualHistoryStore};
use super_race_client::fx::{CarVisualRoot, DynamicFxPlugin};
use super_race_client::i18n::{I18nPlugin, LocalizationStore, LocalizedText};
use super_race_client::materials::{
    sync_asphalt_and_crowd_uniforms, CrowdInstancedMaterial, DynamicAsphaltMaterial,
    SharedDynamicMaterials,
};
use super_race_client::settings::{
    load_settings_from_path, AntiAliasingMode, DrawDistanceTier, GraphicsPreset, LanguageCode,
    SettingsApplied, SettingsPlugin, UserSettings, UserSettingsResource,
};
use super_race_client::sim_bridge::{SimBridgePlugin, SimFrameBridge};
use super_race_client::ui::home::HomeRoot;
use super_race_client::ui::hud::{HudRoot, PauseRoot};
use super_race_client::ui::settings_modal::SettingsModalRoot;
use super_race_client::ui::{SettingsModalState, UiPlugin};
use super_race_client::AppState;

fn assets_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("workspace root")
        .join("assets")
}

fn assert_all_finite(app: &mut App, frame_label: &str) {
    let mut tf_q = app.world_mut().query::<&Transform>();
    for tf in tf_q.iter(app.world()) {
        assert!(
            tf.translation.is_finite(),
            "{frame_label}: non-finite translation {:?}",
            tf.translation
        );
        assert!(
            tf.rotation.is_finite(),
            "{frame_label}: non-finite rotation {:?}",
            tf.rotation
        );
        assert!(
            tf.scale.is_finite(),
            "{frame_label}: non-finite scale {:?}",
            tf.scale
        );
    }
    let bridge = app.world().resource::<SimFrameBridge>();
    for (i, pose) in bridge.interpolated.iter().enumerate() {
        assert!(
            pose.position.is_finite()
                && pose.rotation.is_finite()
                && pose.velocity.is_finite()
                && pose.speed_mps.is_finite(),
            "{frame_label}: non-finite interpolated pose on car {i}"
        );
    }
    let rig = app.world().resource::<CameraRig>();
    assert!(
        rig.smoothed_pos.is_finite()
            && rig.smoothed_fov.is_finite()
            && rig.current_local_pos.is_finite()
            && rig.current_local_rot.is_finite(),
        "{frame_label}: non-finite CameraRig state"
    );
}

fn count_component<T: Component>(app: &mut App) -> usize {
    app.world_mut().query::<&T>().iter(app.world()).count()
}

fn build_headless_soak_app(settings_path: std::path::PathBuf) -> App {
    let assets_root = assets_dir();
    let manifest = AssetManifest::load(&assets_root).ok();

    let mut initial_settings = UserSettings::default();
    initial_settings.language.active = LanguageCode::Id;

    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin {
            file_path: assets_root.to_string_lossy().to_string(),
            ..default()
        },
        StatesPlugin,
        TransformPlugin,
        HierarchyPlugin,
        InputPlugin,
        bevy::audio::AudioPlugin::default(),
    ))
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
        1.0 / 60.0,
    )))
    .init_asset::<Mesh>()
    .init_asset::<StandardMaterial>()
    .init_asset::<DynamicAsphaltMaterial>()
    .init_asset::<CrowdInstancedMaterial>()
    .init_asset::<Scene>()
    .init_asset::<Font>()
    .init_asset::<Image>()
    .init_resource::<SharedDynamicMaterials>()
    .add_event::<AppExit>()
    .insert_resource(ResolvedAssets {
        root: assets_root,
        manifest,
    })
    .insert_resource(UserSettingsResource {
        settings: initial_settings,
        path: settings_path,
    })
    .init_state::<AppState>()
    .add_plugins((
        SettingsPlugin,
        I18nPlugin,
        super_race_client::session::SessionPlugin,
        SimBridgePlugin,
        CullingPlugin,
        CameraRigPlugin,
        DynamicFxPlugin,
        CrashFxPlugin,
        UiPlugin,
    ))
    .add_systems(Update, sync_asphalt_and_crowd_uniforms)
    .add_systems(
        PostUpdate,
        update_frusta::<Projection>.after(TransformSystem::TransformPropagate),
    );

    app
}

#[test]
fn headless_client_full_cycle_soak() {
    let tmp_dir =
        std::env::temp_dir().join(format!("super_race_client_soak_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).expect("mkdir temp settings dir");
    let settings_path = tmp_dir.join("settings.json");

    let mut app = build_headless_soak_app(settings_path.clone());
    let mut frames = 0usize;

    // 1. Home Phase (10 frames)
    for _ in 0..10 {
        app.update();
        frames += 1;
        assert_all_finite(&mut app, "Home");
    }
    assert!(
        count_component::<HomeRoot>(&mut app) >= 1,
        "HomeRoot should be spawned"
    );
    let id_home_label = {
        let mut q = app.world_mut().query::<(&LocalizedText, &Text)>();
        q.iter(app.world())
            .find(|(loc, _)| loc.key == "home.quick_race")
            .map(|(_, t)| t.0.clone())
            .expect("home.quick_race LocalizedText")
    };
    let expected_id = app
        .world()
        .resource::<LocalizationStore>()
        .lookup("home.quick_race")
        .to_string();
    assert_eq!(id_home_label, expected_id);

    // 2. Settings Phase (15 frames): mutate Graphics, Sounds, Language Id <-> En <-> Id, persist & reload.
    app.world_mut().resource_mut::<SettingsModalState>().open = true;
    app.update();
    frames += 1;
    assert_eq!(count_component::<SettingsModalRoot>(&mut app), 1);

    {
        let mut sr = app.world_mut().resource_mut::<UserSettingsResource>();
        sr.settings.graphics.apply_preset(GraphicsPreset::High);
        sr.settings.graphics.draw_distance = DrawDistanceTier::Near;
        sr.settings.graphics.bloom = true;
        sr.settings.graphics.far_blur_dof = true;
        sr.settings.graphics.anti_aliasing = AntiAliasingMode::Msaa4x;
        sr.settings.sounds.master_volume = 0.72;
        sr.settings.sounds.engine_race_sfx = 0.65;
        sr.settings.sounds.muted = false;
        assert!((sr.settings.effective_sfx_gain() - 0.72 * 0.65).abs() < 1e-5);
        // Mute for headless audio-device-free soak after asserting unmuted gain.
        sr.settings.sounds.muted = true;
        sr.settings.language.active = LanguageCode::En;
        sr.persist();
    }
    app.world_mut().send_event(SettingsApplied {
        graphics_dirty: true,
        sounds_dirty: true,
        language_dirty: true,
    });
    for _ in 0..5 {
        app.update();
        frames += 1;
    }

    let en_home_label = {
        let mut q = app.world_mut().query::<(&LocalizedText, &Text)>();
        q.iter(app.world())
            .find(|(loc, _)| loc.key == "home.quick_race")
            .map(|(_, t)| t.0.clone())
            .expect("home.quick_race LocalizedText in En")
    };
    assert_ne!(
        en_home_label, id_home_label,
        "language switch Id -> En did not update UI"
    );

    let reloaded = load_settings_from_path(&settings_path);
    assert_eq!(reloaded.graphics.preset, GraphicsPreset::High);
    assert_eq!(reloaded.graphics.draw_distance, DrawDistanceTier::Near);
    assert_eq!(reloaded.language.active, LanguageCode::En);
    assert!((reloaded.sounds.master_volume - 0.72).abs() < 1e-5);

    // Switch back to Id and raise draw distance to Far.
    {
        let mut sr = app.world_mut().resource_mut::<UserSettingsResource>();
        sr.settings.graphics.draw_distance = DrawDistanceTier::Far;
        sr.settings.language.active = LanguageCode::Id;
        sr.persist();
    }
    app.world_mut().send_event(SettingsApplied {
        graphics_dirty: true,
        sounds_dirty: false,
        language_dirty: true,
    });
    for _ in 0..5 {
        app.update();
        frames += 1;
    }
    let back_to_id = {
        let mut q = app.world_mut().query::<(&LocalizedText, &Text)>();
        q.iter(app.world())
            .find(|(loc, _)| loc.key == "home.quick_race")
            .map(|(_, t)| t.0.clone())
            .expect("home.quick_race LocalizedText back in Id")
    };
    assert_eq!(back_to_id, id_home_label, "language switch En -> Id failed");

    app.world_mut().resource_mut::<SettingsModalState>().open = false;
    for _ in 0..4 {
        app.update();
        frames += 1;
    }
    assert_eq!(
        count_component::<SettingsModalRoot>(&mut app),
        0,
        "SettingsModalRoot leaked after close"
    );

    // 3. Quick Race Phase (240 frames = 4s @ 60 Hz across all 4 camera modes)
    let start_seed = app.world().resource::<SimFrameBridge>().session_seed + 1;
    app.world_mut()
        .resource_mut::<SimFrameBridge>()
        .restart_quick_race(start_seed);
    app.world_mut()
        .resource_mut::<NextState<AppState>>()
        .set(AppState::Racing);
    app.update();
    frames += 1;

    assert_eq!(
        count_component::<HomeRoot>(&mut app),
        0,
        "HomeRoot should despawn"
    );
    assert_eq!(
        count_component::<HudRoot>(&mut app),
        1,
        "HudRoot should spawn"
    );

    let base_active = count_component::<ActiveDebrisInstance>(&mut app);
    let base_resting = count_component::<RestingDebrisInstance>(&mut app);
    let base_marshals = count_component::<MarshalRigVisual>(&mut app);
    let base_cars = count_component::<CarVisualRoot>(&mut app);
    let base_tethers = count_component::<WheelTetherMesh>(&mut app);
    assert_eq!(base_active, ACTIVE_DEBRIS_POOL_MAX);
    assert_eq!(base_resting, VISIBLE_RESTING_DEBRIS_MAX);
    assert_eq!(base_marshals, sim_core::MAX_ACTIVE_MARSHALS);
    assert_eq!(base_cars, NUM_CARS);
    assert_eq!(base_tethers, NUM_CARS);

    let camera_schedule = [
        (0usize, KeyCode::Digit1, CameraMode::Broadcast),
        (60usize, KeyCode::Digit2, CameraMode::ThirdPersonWide),
        (120usize, KeyCode::Digit3, CameraMode::ThirdPersonMid),
        (180usize, KeyCode::Digit4, CameraMode::FirstPersonCockpit),
    ];
    let mut saw_driver_head_hidden = false;
    let mut saw_driver_head_shown_after_cockpit = false;
    let mut repair_checked = false;
    let mut resting_before_repair = 0usize;

    // Helper to inject a real KeyboardInput press (processed by InputPlugin in PreUpdate).
    let win_entity = app
        .world_mut()
        .spawn((Window::default(), PrimaryWindow))
        .id();
    let send_key = |app: &mut App, key_code: KeyCode| {
        app.world_mut().send_event(KeyboardInput {
            key_code,
            logical_key: Key::Unidentified(bevy::input::keyboard::NativeKey::Unidentified),
            state: ButtonState::Pressed,
            repeat: false,
            window: win_entity,
        });
    };
    let release_key = |app: &mut App, key_code: KeyCode| {
        app.world_mut().send_event(KeyboardInput {
            key_code,
            logical_key: Key::Unidentified(bevy::input::keyboard::NativeKey::Unidentified),
            state: ButtonState::Released,
            repeat: false,
            window: win_entity,
        });
    };

    for race_f in 0..240usize {
        if let Some((_, key, _)) = camera_schedule.iter().find(|(f, _, _)| *f == race_f) {
            send_key(&mut app, *key);
        }
        if let Some((_, key, _)) = camera_schedule.iter().find(|(f, _, _)| f + 1 == race_f) {
            release_key(&mut app, *key);
        }
        // Test KeyH Halo toggle on frame 200.
        if race_f == 200 {
            send_key(&mut app, KeyCode::KeyH);
        } else if race_f == 201 {
            release_key(&mut app, KeyCode::KeyH);
        }

        // Inject mock DamageEvent, ImpactTelemetry, TrackHazard, and MarshalTask on frame 20.
        if race_f == 20 {
            let mut bridge = app.world_mut().resource_mut::<SimFrameBridge>();
            bridge.active_running = false;
            let cur_tick = bridge.curr_frame.tick;
            let car0_pos = bridge.curr_frame.cars[0].world_pos_xyz;
            let car0_sector = (bridge.curr_frame.cars[0].s_distance / 200.0).floor() as u16;
            bridge.curr_frame.crash.damage_events.clear();
            bridge.curr_frame.crash.damage_events.push(DamageEvent {
                tick: cur_tick,
                event_id: 9001,
                impact_pos: car0_pos,
                impact_normal: [0.0, 1.0, 0.0],
                car_vel: [18.0, 0.0, -10.0],
                impact_energy_j: 145_000.0,
                relative_speed_mps: 24.0,
                tecpro_compression_m: 0.35,
                sector_id: car0_sector,
                car_id: 0,
                team_id: 0,
                slot: ModularPartSlot::FrontWingMain.as_u8(),
                surface: ImpactSurface::TecproBarrier,
                spawn_shard_count: 5,
                flags: DamageEvent::PART_DETACHED | DamageEvent::TRIGGERS_WHEEL_TETHER,
                ..Default::default()
            });
            // Off-view sector event (sector 20) triggers fast_forward_settle immediately.
            bridge.curr_frame.crash.damage_events.push(DamageEvent {
                tick: cur_tick,
                event_id: 9002,
                impact_pos: [435.0, 1.0, 150.0],
                impact_normal: [0.0, 1.0, 0.0],
                car_vel: [12.0, 0.0, 8.0],
                impact_energy_j: 95_000.0,
                relative_speed_mps: 16.0,
                sector_id: 20,
                car_id: 1,
                team_id: 1,
                slot: ModularPartSlot::SidepodL.as_u8(),
                surface: ImpactSurface::ArmcoBarrier,
                spawn_shard_count: 4,
                flags: DamageEvent::PART_DETACHED,
                ..Default::default()
            });
            let imp = &mut bridge.curr_frame.crash.impacts[0];
            imp.blendshapes = [0.85, 0.4, 0.2, 0.5];
            imp.impact_g_local = [18.0, -4.0, 22.0];
            imp.detached_parts_mask = 1 << ModularPartSlot::FrontWingMain.as_u8();
            imp.tethered_wheels_mask = 1;
            imp.coolant_smoke_intensity = 0.7;
            imp.oil_smoke_intensity = 0.4;
            imp.floor_scrape_intensity = 0.8;

            bridge.curr_frame.crash.hazards.clear();
            bridge.curr_frame.crash.hazards.push(TrackHazard {
                id: 9001,
                sector_id: car0_sector,
                world_pos: car0_pos,
                radius_m: 1.5,
                severity: 0.7,
                origin_slot: ModularPartSlot::FrontWingMain.as_u8(),
                flags: TrackHazard::ON_ASPHALT | TrackHazard::SETTLED,
                ..Default::default()
            });

            bridge.curr_frame.crash.marshals.clear();
            bridge.curr_frame.crash.marshals.push(MarshalTask {
                target_hazard_id: 9001,
                world_pos: car0_pos,
                facing_yaw_rad: 0.4,
                move_speed_mps: 5.0,
                action_progress: 0.5,
                sector_id: car0_sector,
                marshal_id: 0,
                post_id: 0,
                state: MarshalState::ClearingHazard,
                action: MarshalAction::PickupDebris,
                carrying_slot: ModularPartSlot::FrontWingMain.as_u8(),
                carrying_team_id: 0,
            });
        }

        // Frame 25: inject PartRepairEvent & verify old resting_debris is NOT wiped.
        if race_f == 25 {
            resting_before_repair = app
                .world()
                .resource::<VisualHistoryStore>()
                .resting_debris
                .iter_active()
                .count();
            let mut bridge = app.world_mut().resource_mut::<SimFrameBridge>();
            bridge.active_running = false;
            bridge.curr_frame.crash.repair_events.clear();
            bridge.curr_frame.crash.repair_events.push(PartRepairEvent {
                repaired_parts_mask: 1 << ModularPartSlot::FrontWingMain.as_u8(),
                car_id: 0,
                flags: 0,
            });
            bridge.curr_frame.crash.impacts[0].detached_parts_mask = 0;
            bridge.curr_frame.crash.impacts[0].tethered_wheels_mask = 0;
            if let Some(m) = bridge.curr_frame.crash.marshals.as_mut_slice().first_mut() {
                m.state = MarshalState::ExitingTrack;
            }
        }

        // Frame 30: marshal clears hazard 9001.
        if race_f == 30 {
            let mut bridge = app.world_mut().resource_mut::<SimFrameBridge>();
            bridge.active_running = false;
            if let Some(h) = bridge.curr_frame.crash.hazards.as_mut_slice().first_mut() {
                h.flags |= TrackHazard::CLEARED_THIS_TICK;
            }
        }

        app.update();
        frames += 1;

        if race_f == 25 {
            let resting_after_repair = app
                .world()
                .resource::<VisualHistoryStore>()
                .resting_debris
                .iter_active()
                .count();
            assert!(
                resting_after_repair >= resting_before_repair,
                "PartRepairEvent must not delete resting debris history"
            );
            repair_checked = true;
        }
        if race_f == 20 || race_f == 25 || race_f == 30 {
            app.world_mut()
                .resource_mut::<SimFrameBridge>()
                .active_running = true;
        }

        if let Some((_, _, expected_mode)) = camera_schedule.iter().find(|(f, _, _)| *f == race_f) {
            assert_eq!(
                app.world().resource::<CameraRig>().mode,
                *expected_mode,
                "camera mode mismatch at race frame {race_f}"
            );
        }
        if race_f >= 210 && app.world().resource::<CameraRig>().driver_head_hidden {
            saw_driver_head_hidden = true;
        }
        assert_all_finite(&mut app, "Racing");
    }

    // Cycle back out of FirstPersonCockpit -> verify DRIVER_Head re-appears.
    send_key(&mut app, KeyCode::Digit2);
    for rf in 0..30 {
        if rf == 1 {
            release_key(&mut app, KeyCode::Digit2);
        }
        app.update();
        frames += 1;
        if !app.world().resource::<CameraRig>().driver_head_hidden {
            saw_driver_head_shown_after_cockpit = true;
        }
        assert_all_finite(&mut app, "Racing-PostCockpit");
    }

    assert!(repair_checked);
    assert!(
        saw_driver_head_hidden,
        "DRIVER_Head hysteresis never hid helmet in FirstPersonCockpit"
    );
    assert!(
        saw_driver_head_shown_after_cockpit,
        "DRIVER_Head hysteresis never restored helmet after leaving FirstPersonCockpit"
    );

    let max_s_moved = app
        .world()
        .resource::<SimFrameBridge>()
        .curr_frame
        .cars
        .iter()
        .map(|c| c.s_distance)
        .fold(0.0_f32, f32::max);
    assert!(
        max_s_moved > 5.0,
        "Expected 20 AI cars to advance down Monza, max_s={max_s_moved}"
    );

    // 4. Pause & Return to Home (10 frames)
    app.world_mut()
        .resource_mut::<NextState<AppState>>()
        .set(AppState::Paused);
    for _ in 0..5 {
        app.update();
        frames += 1;
    }
    assert_eq!(count_component::<PauseRoot>(&mut app), 1);

    app.world_mut()
        .resource_mut::<NextState<AppState>>()
        .set(AppState::Home);
    for _ in 0..5 {
        app.update();
        frames += 1;
    }
    assert_eq!(
        count_component::<PauseRoot>(&mut app),
        0,
        "PauseRoot leaked"
    );
    assert_eq!(count_component::<HudRoot>(&mut app), 0, "HudRoot leaked");
    assert_eq!(count_component::<HomeRoot>(&mut app), 1);

    // Zero entity leak verification across all pre-allocated pools.
    assert_eq!(
        count_component::<ActiveDebrisInstance>(&mut app),
        base_active
    );
    assert_eq!(
        count_component::<RestingDebrisInstance>(&mut app),
        base_resting
    );
    assert_eq!(count_component::<MarshalRigVisual>(&mut app), base_marshals);
    assert_eq!(count_component::<CarVisualRoot>(&mut app), base_cars);
    assert_eq!(count_component::<WheelTetherMesh>(&mut app), base_tethers);

    let _ = fs::remove_dir_all(&tmp_dir);
    println!(
        "client_soak: PASSED {frames} frames | max_s={max_s_moved:.2}m | active_pool={base_active} resting_pool={base_resting} marshals={base_marshals} cars={base_cars} tethers={base_tethers} | 4 cameras + Id<->En + settings.json round-trip OK | 0 NaN | 0 leak"
    );
}
