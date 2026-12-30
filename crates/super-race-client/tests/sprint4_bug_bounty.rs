use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use bevy::prelude::*;
use bevy::render::view::RenderLayers;
use serde_json::Value;
use sim_core::load_calendar_from_path;
use super_race_client::camera::CameraRig;
use super_race_client::cockpit::{
    setup_mirror_cameras, setup_visor_rain_overlay, setup_wheel_mfd, sync_adaptive_mirrors,
    sync_visor_rain_overlay, update_hero_cockpit, CockpitRigHandles, HeroCockpitRoot, MirrorCamera,
    MirrorRigState, VisorRainMaterial, VisorRainOverlay, VisorRainState, WheelMfdCamera,
    WheelMfdState, MIRROR_FAR_M,
};
use super_race_client::i18n::{extract_placeholders, flatten_json};
use super_race_client::session::{
    load_career_from_path, save_career_atomic, CareerSaveData, MAX_CAREER_SAVE_BYTES,
};
use super_race_client::settings::{
    load_settings_from_path, GraphicsPreset, MirrorMode, UserSettingsResource,
};
use super_race_client::sim_bridge::SimFrameBridge;

fn assets_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("workspace root")
        .join("assets")
}

#[test]
fn audit5_hero_cockpit_suspend_mirrors_stagger_and_visor_wgsl_metal() {
    let mut app = App::new();
    app.add_plugins(MinimalPlugins);
    app.init_resource::<Assets<Image>>();
    app.init_resource::<Assets<Scene>>();
    app.init_resource::<Assets<StandardMaterial>>();
    app.init_resource::<Assets<VisorRainMaterial>>();
    app.init_resource::<CockpitRigHandles>();
    app.init_resource::<WheelMfdState>();
    app.init_resource::<MirrorRigState>();
    app.init_resource::<VisorRainState>();
    app.init_resource::<CameraRig>();
    app.init_resource::<UserSettingsResource>();

    let bridge = SimFrameBridge::load_monza(&assets_root(), 909).unwrap();
    app.insert_resource(bridge);

    app.add_systems(
        Update,
        (
            update_hero_cockpit,
            sync_adaptive_mirrors,
            sync_visor_rain_overlay,
        ),
    );
    // Avoid full AssetPlugin in MinimalPlugins test: pre-spawn mock HeroCockpitRoot so update runs.
    app.world_mut()
        .spawn((Transform::default(), Visibility::Visible, HeroCockpitRoot));
    app.world_mut().resource_mut::<CockpitRigHandles>().spawned = true;
    app.world_mut()
        .resource_mut::<CockpitRigHandles>()
        .active_visible = true;

    // Step startup systems manually via update
    app.world_mut()
        .run_system_cached(setup_mirror_cameras)
        .unwrap();
    app.world_mut().run_system_cached(setup_wheel_mfd).unwrap();
    app.world_mut()
        .run_system_cached(setup_visor_rain_overlay)
        .unwrap();

    // Force WheelMfdCamera active beforehand to verify exiting cockpit suspends it (FIX #6).
    {
        let mut q = app
            .world_mut()
            .query_filtered::<&mut Camera, With<WheelMfdCamera>>();
        for mut c in q.iter_mut(app.world_mut()) {
            c.is_active = true;
        }
    }
    app.world_mut()
        .resource_mut::<CameraRig>()
        .driver_head_hidden = false;
    app.update();

    // Outside cockpit: HeroCockpitRoot hidden, Visor hidden, all MirrorCameras & WheelMfdCamera inactive.
    {
        let mut q_root = app
            .world_mut()
            .query_filtered::<&Visibility, With<HeroCockpitRoot>>();
        assert_eq!(*q_root.single(app.world()), Visibility::Hidden);

        let mut q_visor = app
            .world_mut()
            .query_filtered::<&Visibility, With<VisorRainOverlay>>();
        assert_eq!(*q_visor.single(app.world()), Visibility::Hidden);

        let mut q_mir = app
            .world_mut()
            .query::<(&MirrorCamera, &Camera, &Projection, &Msaa, &RenderLayers)>();
        for (_mc, cam, proj, msaa, layers) in q_mir.iter(app.world()) {
            assert!(!cam.is_active);
            assert!(matches!(msaa, Msaa::Off));
            assert_eq!(*layers, RenderLayers::layer(1));
            if let Projection::Perspective(p) = proj {
                assert!((p.far - MIRROR_FAR_M).abs() < 1e-4);
            }
        }

        let mut q_mfd = app
            .world_mut()
            .query_filtered::<&Camera, With<WheelMfdCamera>>();
        for cam in q_mfd.iter(app.world()) {
            assert!(
                !cam.is_active,
                "WheelMfdCamera must be deactivated (0 draw) outside FirstPersonCockpit!"
            );
        }
    }

    // Inside cockpit with MirrorMode::RealtimeLowRes: staggered 30 Hz (<=1 active per frame, alternating L/R)
    app.world_mut()
        .resource_mut::<CameraRig>()
        .driver_head_hidden = true;
    app.world_mut()
        .resource_mut::<UserSettingsResource>()
        .settings
        .graphics
        .mirror_reflections = MirrorMode::RealtimeLowRes;
    let mut left_count = 0_u32;
    let mut right_count = 0_u32;
    for _ in 0..6 {
        app.update();
        let mut active_this_frame = 0_u32;
        let mut q_mir = app.world_mut().query::<(&MirrorCamera, &Camera)>();
        for (mc, cam) in q_mir.iter(app.world()) {
            if cam.is_active {
                active_this_frame += 1;
                if mc.is_left {
                    left_count += 1;
                } else {
                    right_count += 1;
                }
            }
        }
        assert!(
            active_this_frame <= 1,
            "more than 1 mirror camera active in same frame!"
        );
    }
    assert_eq!(left_count, 3);
    assert_eq!(right_count, 3);

    // Compile visor_rain.wgsl through Naga WGSL -> Metal MSL 2.4
    let raw = fs::read_to_string(assets_root().join("shaders/visor_rain.wgsl")).unwrap();
    let stripped = raw
        .lines()
        .filter(|l| !l.trim_start().starts_with("#import"))
        .collect::<Vec<_>>()
        .join("\n");
    let stub = "struct UiVertexOutput { @location(0) uv: vec2<f32>, @builtin(position) position: vec4<f32> };\n";
    let wgsl = format!("{stub}{stripped}");
    let module = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("visor_rain.wgsl parse error:\n{}", e.emit_to_string(&wgsl)));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator
        .validate(&module)
        .expect("validate visor_rain.wgsl");
    let (msl, _) = naga::back::msl::write_string(
        &module,
        &info,
        &naga::back::msl::Options {
            lang_version: (2, 4),
            ..Default::default()
        },
        &naga::back::msl::PipelineOptions::default(),
    )
    .expect("emit MSL for visor_rain.wgsl");
    assert!(!msl.is_empty());
}

#[test]
fn audit6_settings_compat_career_save_security_and_cockpit_ui_i18n() {
    let tmp = std::env::temp_dir().join(format!("sr_s4_bb_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Backward-compat Sprint 3 settings.json WITHOUT team_radio_tts & mirror_reflections (FIX #7)
    let high_path = tmp.join("settings_high.json");
    fs::write(
        &high_path,
        r#"{
            "schema_version": 1,
            "graphics": { "preset": "High", "render_scale": 1.0 },
            "sounds": { "master_volume": 0.8 },
            "language": { "active": "En" }
        }"#,
    )
    .unwrap();
    let s_high = load_settings_from_path(&high_path);
    assert_eq!(s_high.graphics.preset, GraphicsPreset::High);
    assert!((s_high.sounds.team_radio_tts - 0.95).abs() < 1e-5);
    assert_eq!(
        s_high.graphics.mirror_reflections,
        MirrorMode::RealtimeLowRes,
        "Sprint 3 High preset without mirror_reflections should default to RealtimeLowRes!"
    );

    let med_path = tmp.join("settings_med.json");
    fs::write(
        &med_path,
        r#"{
            "schema_version": 1,
            "graphics": { "preset": "Medium", "render_scale": 0.8 },
            "sounds": { "master_volume": 0.8 },
            "language": { "active": "Id" }
        }"#,
    )
    .unwrap();
    let s_med = load_settings_from_path(&med_path);
    assert_eq!(s_med.graphics.mirror_reflections, MirrorMode::Stylized);
    assert!((s_med.sounds.team_radio_tts - 0.95).abs() < 1e-5);

    // 2. Career save security: corrupt, > 256 KB, NaN/negative, missing fields, hostile values, failed write
    let save_path = tmp.join("career_save.json");
    let mut valid = CareerSaveData {
        player_car_id: 3,
        ..Default::default()
    };
    valid.sanitize();
    save_career_atomic(&save_path, &valid).expect("initial valid save");
    let original_bytes = fs::read(&save_path).unwrap();

    // Failed write (oversized un-truncatable payload) must NOT corrupt existing valid save
    let mut huge = valid.clone();
    huge.completed_rounds
        .push(super_race_client::session::RoundResultRecord {
            round: 1,
            track_slug: "x".repeat((MAX_CAREER_SAVE_BYTES + 1024) as usize),
            winner_car_id: 0,
            fastest_lap_car_id: 0,
            points_scale_pct: 100,
            player_position: 1,
            player_points: 25,
        });
    assert!(save_career_atomic(&save_path, &huge).is_err());
    assert_eq!(fs::read(&save_path).unwrap(), original_bytes);

    // Hostile JSON: retired #17, empty name, >24 completed rounds, winner_car_id=999, round=0
    let mut rounds_json = Vec::new();
    for r in 0..30 {
        rounds_json.push(format!(
            r#"{{"round":{},"track_slug":"monza","winner_car_id":999,"fastest_lap_car_id":888,"points_scale_pct":200,"player_position":0,"player_points":255}}"#,
            r
        ));
    }
    let hostile_save = format!(
        r#"{{
            "schema_version": 1,
            "player_override": {{"archetype":"SmoothAllRounder","name":"   ","country_code":"12","preferred_number":17,"short_code":"a"}},
            "player_car_id": 99,
            "current_round": 0,
            "completed_rounds": [{}]
        }}"#,
        rounds_json.join(",")
    );
    fs::write(&save_path, hostile_save).unwrap();
    let san = load_career_from_path(&save_path).expect("sanitize hostile save");
    assert!(san.player_car_id < sim_core::NUM_CARS);
    assert_eq!(san.current_round, 1);
    assert_ne!(san.player_override.preferred_number, 17);
    assert!(!san.player_override.name.trim().is_empty());
    assert!(san.completed_rounds.len() <= 24);
    assert!(san
        .completed_rounds
        .iter()
        .all(|r| r.winner_car_id < sim_core::NUM_CARS
            && r.round >= 1
            && r.round <= 24
            && r.points_scale_pct <= 100));

    // NaN/negative JSON rejected & backed up
    fs::write(&save_path, r#"{"current_round": -5, "extra": NaN}"#).unwrap();
    assert!(load_career_from_path(&save_path).is_none());
    assert!(tmp.join("career_save.json.corrupt.bak").is_file());

    // Oversize rejected & backed up
    fs::write(
        &save_path,
        vec![b'{'; (MAX_CAREER_SAVE_BYTES + 128) as usize],
    )
    .unwrap();
    assert!(load_career_from_path(&save_path).is_none());

    // Missing fields defaults safely
    fs::write(&save_path, "{}").unwrap();
    let def_loaded = load_career_from_path(&save_path).expect("empty object defaults");
    assert_eq!(def_loaded.current_round, 1);
    assert_eq!(def_loaded.driver_points.len(), sim_core::NUM_CARS);

    let _ = fs::remove_dir_all(&tmp);

    // 3. Full i18n parity (id <-> en + all 24 GP names) + zero hardcoded UI literals across ui/ AND cockpit/
    let assets = assets_root();
    let id_val: Value =
        serde_json::from_str(&fs::read_to_string(assets.join("locales/id.json")).unwrap()).unwrap();
    let en_val: Value =
        serde_json::from_str(&fs::read_to_string(assets.join("locales/en.json")).unwrap()).unwrap();
    let mut id_flat = BTreeMap::new();
    let mut en_flat = BTreeMap::new();
    flatten_json(&id_val, "", &mut id_flat);
    flatten_json(&en_val, "", &mut en_flat);
    let id_keys: BTreeSet<_> = id_flat.keys().cloned().collect();
    let en_keys: BTreeSet<_> = en_flat.keys().cloned().collect();
    assert_eq!(id_keys, en_keys);
    for (k, v_id) in &id_flat {
        assert_eq!(
            extract_placeholders(v_id),
            extract_placeholders(&en_flat[k]),
            "placeholder mismatch {k}"
        );
    }

    let cal = load_calendar_from_path(&assets.join("calendar.json")).unwrap();
    assert_eq!(cal.rounds.len(), 24);
    for r in &cal.rounds {
        assert!(
            id_keys.contains(&r.gp_name_key),
            "missing gp_name_key {}",
            r.gp_name_key
        );
    }

    let allowed_arg_names: BTreeSet<&str> = [
        "value", "current", "total", "pos", "speed", "temp", "count", "laps", "length", "alt",
        "offset", "prob", "lap", "round", "pts", "gap", "bias", "num", "code", "scale", "sector",
    ]
    .into_iter()
    .collect();
    let allowed_cockpit_tech: BTreeSet<&str> = [
        "shaders/visor_rain.wgsl",
        "models/3d/cockpit_fpv_hero.glb#Scene0",
        "wheel_mfd_rt",
        "mirror_rt",
    ]
    .into_iter()
    .collect();

    for dir_name in ["src/ui", "src/cockpit"] {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(dir_name);
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            let src = fs::read_to_string(&path).unwrap();
            for (li, line) in src.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.starts_with("//") {
                    continue;
                }
                let mut rest = trimmed;
                while let Some(q1) = rest.find('"') {
                    let after = &rest[q1 + 1..];
                    let Some(q2) = after.find('"') else { break };
                    let lit = &after[..q2];
                    rest = &after[q2 + 1..];
                    if lit.is_empty() {
                        continue;
                    }
                    let ok = id_keys.contains(lit)
                        || allowed_arg_names.contains(lit)
                        || (dir_name == "src/cockpit" && allowed_cockpit_tech.contains(lit));
                    assert!(
                        ok,
                        "Hardcoded string '{lit}' at {}:{}",
                        path.display(),
                        li + 1
                    );
                }
            }
        }
    }
}
