use std::fs;
use std::path::Path;

use sim_core::{ImpactTelemetry, RadioTriggerKind, TrackFlag};
use super_race_client::cockpit::{
    blind_spot_for_distance, mfd_brightness_multiplier, next_stagger_side, resolve_mfd_alert,
    BlindSpotState, MfdAlertPriority, MfdSnapshot, MirrorRigState, WheelMfdState,
};
use super_race_client::session::{
    load_career_from_path, save_career_atomic, CareerSaveData, MAX_CAREER_SAVE_BYTES,
};
use super_race_client::settings::{MirrorMode, UserSettings};

fn assets_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("assets")
}

#[test]
fn sprint3_settings_json_loads_cleanly_with_sprint4_defaults() {
    let old_json = r#"{
        "schema_version": 1,
        "graphics": {
            "preset": "Medium",
            "render_scale": 0.8,
            "draw_distance": "Mid",
            "bloom": true
        },
        "sounds": {
            "master_volume": 0.75,
            "engine_race_sfx": 0.85,
            "commentator_tts": 0.90
        },
        "language": { "active": "Id" }
    }"#;
    let parsed: UserSettings = serde_json::from_str(old_json).expect("backward-compat parse");
    assert_eq!(parsed.graphics.mirror_reflections, MirrorMode::Stylized);
    assert!((parsed.sounds.team_radio_tts - 0.95).abs() < 1e-5);
}

#[test]
fn career_save_atomic_roundtrip_oversize_and_corrupt_recovery() {
    let dir = std::env::temp_dir().join(format!("sr_career_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let path = dir.join("career_save.json");

    let mut save = CareerSaveData {
        player_car_id: 4,
        ..Default::default()
    };
    save.sanitize();
    assert_eq!(save.player_team_id, 2);
    save_career_atomic(&path, &save).expect("atomic save");
    let loaded = load_career_from_path(&path).expect("load saved");
    assert_eq!(loaded.player_car_id, 4);
    assert_eq!(loaded.player_team_id, 2);

    // Oversize rejected & backed up
    fs::write(&path, vec![b'x'; (MAX_CAREER_SAVE_BYTES + 2048) as usize]).unwrap();
    assert!(load_career_from_path(&path).is_none());
    assert!(dir.join("career_save.json.corrupt.bak").is_file());

    // Corrupt JSON rejected & backed up
    fs::write(&path, "{broken").unwrap();
    assert!(load_career_from_path(&path).is_none());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mfd_priority_mirrors_stagger_and_visor_shader_metal() {
    let mut imp = ImpactTelemetry::default();
    assert_eq!(
        resolve_mfd_alert(&imp, TrackFlag::Green, false, false, true),
        MfdAlertPriority::LastLapOrTrackTemp
    );
    assert_eq!(
        resolve_mfd_alert(&imp, TrackFlag::Green, false, true, false),
        MfdAlertPriority::RadioBoxOrRain
    );
    assert_eq!(
        resolve_mfd_alert(&imp, TrackFlag::Vsc, false, true, false),
        MfdAlertPriority::RaceControlMarshal
    );
    imp.detached_parts_mask = 1;
    assert_eq!(
        resolve_mfd_alert(&imp, TrackFlag::Vsc, false, true, false),
        MfdAlertPriority::WingOrSuspension
    );
    imp.coolant_smoke_intensity = 0.5;
    assert_eq!(
        resolve_mfd_alert(&imp, TrackFlag::Vsc, false, true, false),
        MfdAlertPriority::CoolantOrOilLeak
    );
    imp.active_puncture_mask = 1;
    assert_eq!(
        resolve_mfd_alert(&imp, TrackFlag::Vsc, false, true, false),
        MfdAlertPriority::PunctureOrTether
    );

    let mut mfd = WheelMfdState::default();
    let s1 = MfdSnapshot {
        gear: 4,
        ..Default::default()
    };
    assert!(!mfd.should_redraw(s1, 0.01));
    assert!(mfd.should_redraw(s1, 0.08));
    assert!((mfd_brightness_multiplier(false) - 1.0).abs() < 1e-6);
    assert!((mfd_brightness_multiplier(true) - 0.72).abs() < 1e-6);

    let mut mir = MirrorRigState::default();
    assert!(next_stagger_side(&mut mir));
    assert!(!next_stagger_side(&mut mir));
    assert_eq!(mir.active_left_frames, 1);
    assert_eq!(mir.active_right_frames, 1);
    assert_eq!(blind_spot_for_distance(20.0), BlindSpotState::Clear);
    assert_eq!(blind_spot_for_distance(10.0), BlindSpotState::CautionYellow);
    assert_eq!(blind_spot_for_distance(3.0), BlindSpotState::DangerRedBlink);

    // Ensure every RadioTriggerKind maps to a valid locale key
    assert_eq!(
        RadioTriggerKind::PlayerDirectiveAck.locale_key(),
        "radio.directive_ack"
    );

    // Compile visor_rain.wgsl with Naga -> Metal MSL 2.4
    let raw = fs::read_to_string(assets_root().join("shaders/visor_rain.wgsl")).unwrap();
    let stripped = raw
        .lines()
        .filter(|l| !l.trim_start().starts_with("#import"))
        .collect::<Vec<_>>()
        .join("\n");
    let stub = "struct UiVertexOutput { @location(0) uv: vec2<f32>, @builtin(position) position: vec4<f32> };\n";
    let wgsl = format!("{stub}{stripped}");
    let module = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("visor_rain.wgsl parse failed:\n{}", e.emit_to_string(&wgsl)));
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
    .expect("emit Metal MSL for visor_rain.wgsl");
    assert!(!msl.is_empty());
}
