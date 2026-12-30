use std::collections::BTreeSet;
use std::path::Path;

use bevy::prelude::*;
use serde_json::Value;
use super_race_client::assets_loader::{resolve_assets_dir, AssetManifest};
use super_race_client::camera::{quintic_smootherstep, HeadGForceSpring, LocalPoseTransition};
use super_race_client::crash_fx::{
    fast_forward_settle, solve_wheel_tether_pbd, ActiveDebrisItem, WHEEL_TETHER_MAX_LEN_M,
};
use super_race_client::culling::{DebrisRecordKind, VisualHistoryStore};
use super_race_client::fx::brakes_sparks::brake_disc_emissive_hdr;
use super_race_client::i18n::{extract_placeholders, flatten_json, LocalizationStore};
use super_race_client::settings::{
    load_settings_from_path, save_settings_atomic, GraphicsPreset, LanguageCode, UserSettings,
};
use super_race_client::sim_bridge::SimFrameBridge;

fn repo_assets_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("workspace root")
        .join("assets")
}

#[test]
fn locales_have_100_percent_key_and_placeholder_parity() {
    let assets = repo_assets_dir();
    let id_val: Value = serde_json::from_str(
        &std::fs::read_to_string(assets.join("locales/id.json")).expect("read id.json"),
    )
    .expect("parse id.json");
    let en_val: Value = serde_json::from_str(
        &std::fs::read_to_string(assets.join("locales/en.json")).expect("read en.json"),
    )
    .expect("parse en.json");

    let mut id_map = std::collections::BTreeMap::new();
    let mut en_map = std::collections::BTreeMap::new();
    flatten_json(&id_val, "", &mut id_map);
    flatten_json(&en_val, "", &mut en_map);

    let id_keys: BTreeSet<_> = id_map.keys().collect();
    let en_keys: BTreeSet<_> = en_map.keys().collect();
    assert_eq!(
        id_keys, en_keys,
        "Locale key mismatch between id.json and en.json"
    );

    for (k, id_str) in &id_map {
        let en_str = &en_map[k];
        assert!(!id_str.trim().is_empty(), "Empty id.json value for {k}");
        assert!(!en_str.trim().is_empty(), "Empty en.json value for {k}");
        assert_eq!(
            extract_placeholders(id_str),
            extract_placeholders(en_str),
            "Placeholder mismatch for key '{k}'"
        );
    }

    let mut store =
        LocalizationStore::load_from_assets(&assets, LanguageCode::Id).expect("load store");
    assert_eq!(store.lookup("home.quick_race"), "Balapan Cepat");
    store.set_language(LanguageCode::En);
    assert_eq!(store.lookup("home.quick_race"), "Quick Race");
}

#[test]
fn ui_sources_contain_no_hardcoded_literal_text() {
    let ui_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/ui");
    for entry in std::fs::read_dir(&ui_dir).expect("read ui dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|s| s.to_str()) != Some("rs") {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read ui source");
        for (line_idx, line) in src.lines().enumerate() {
            let trimmed = line.trim();
            if let Some(pos) = trimmed.find("Text::new(\"") {
                let is_localized_text =
                    pos >= "Localized".len() && trimmed[..pos].ends_with("Localized");
                if !is_localized_text {
                    let after = &trimmed[pos + "Text::new(\"".len()..];
                    assert!(
                        after.starts_with('"'),
                        "Found hardcoded Text::new literal in {}:{} ({trimmed})",
                        path.display(),
                        line_idx + 1
                    );
                }
            }
            assert!(
                !trimmed.contains("Text::from("),
                "Found hardcoded Text::from in {}:{}",
                path.display(),
                line_idx + 1
            );
        }
    }
}

#[test]
fn settings_sanitize_atomic_save_and_corrupt_recovery() {
    let dir = std::env::temp_dir().join(format!("super_race_settings_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("settings.json");

    let mut s = UserSettings::default();
    s.graphics.render_scale = f32::NAN;
    s.sounds.master_volume = 5.0;
    s.sounds.engine_race_sfx = -2.0;
    s.graphics.apply_preset(GraphicsPreset::High);
    s.graphics.render_scale = 2.5;
    s.sanitize();
    assert!((s.graphics.render_scale - 1.0).abs() < 1e-6);
    assert!((s.sounds.master_volume - 1.0).abs() < 1e-6);
    assert!((s.sounds.engine_race_sfx - 0.0).abs() < 1e-6);

    save_settings_atomic(&path, &s).expect("atomic save");
    let loaded = load_settings_from_path(&path);
    assert_eq!(loaded.graphics.preset, GraphicsPreset::High);

    // Corrupt JSON recovery backs up original to settings.json.corrupt.bak.
    std::fs::write(&path, "{not valid json").expect("write corrupt");
    let recovered = load_settings_from_path(&path);
    assert_eq!(recovered, UserSettings::default());
    assert!(dir.join("settings.json.corrupt.bak").is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn camera_transitions_and_cockpit_spring_hard_clamp() {
    assert!((quintic_smootherstep(0.0) - 0.0).abs() < 1e-6);
    assert!((quintic_smootherstep(0.5) - 0.5).abs() < 1e-6);
    assert!((quintic_smootherstep(1.0) - 1.0).abs() < 1e-6);

    let mut tr = LocalPoseTransition::default();
    tr.start_from_current(Vec3::ZERO, Quat::IDENTITY, 60.0, 0.38);
    let (p, _, _) = tr.step(0.19, Vec3::new(0.0, 2.0, 6.0), Quat::IDENTITY, 70.0);
    assert!((p.z - 3.0).abs() < 0.05);

    let mut spring = HeadGForceSpring::default();
    for _ in 0..100 {
        let out = spring.step(Vec3::new(1.0, 1.0, -1.0), 0.016);
        assert!(out.x >= -0.038 && out.x <= 0.038);
        assert!(out.y >= -0.025 && out.y <= 0.025);
        assert!(out.z >= -0.040 && out.z <= 0.025);
    }
}

#[test]
fn debris_fast_forward_tether_and_history_budget() {
    let item = ActiveDebrisItem {
        active: true,
        hazard_id: 99,
        sector_id: 4,
        kind: DebrisRecordKind::ModularPart,
        slot: 0,
        team_id: 2,
        pos: Vec3::new(10.0, 2.0, -5.0),
        vel: Vec3::new(8.0, 3.0, -4.0),
        rot: Quat::IDENTITY,
        omega: Vec3::new(4.0, 2.0, 3.0),
        scale: 1.0,
        rest_timer: 0.0,
    };
    let rec = fast_forward_settle(item, 0.0);
    assert_eq!(rec.hazard_id, 99);
    assert!((rec.position[1] - 0.04).abs() < 0.01);

    let anchor = Vec3::ZERO;
    let mut wheel = Vec3::new(5.0, 0.0, 0.0);
    solve_wheel_tether_pbd(anchor, &mut wheel, WHEEL_TETHER_MAX_LEN_M);
    assert!((wheel.length() - WHEEL_TETHER_MAX_LEN_M).abs() < 1e-4);

    let history = VisualHistoryStore::default();
    assert!(history.approx_bytes() < 2 * 1024 * 1024);

    assert_eq!(brake_disc_emissive_hdr(300.0), LinearRgba::BLACK);
    assert_eq!(
        brake_disc_emissive_hdr(600.0),
        LinearRgba::rgb(2.5, 0.12, 0.02)
    );
    assert_eq!(
        brake_disc_emissive_hdr(820.0),
        LinearRgba::rgb(7.5, 1.40, 0.08)
    );
    assert_eq!(
        brake_disc_emissive_hdr(1020.0),
        LinearRgba::rgb(14.0, 6.50, 0.90)
    );
}

#[test]
fn asset_manifest_loads_and_matches_sha256() {
    let assets = repo_assets_dir();
    let manifest = AssetManifest::load(&assets).expect("load asset_manifest.json");
    assert_eq!(manifest.models.len(), 32);
    assert_eq!(manifest.liveries.len(), 10);
    manifest
        .verify_sha256(&assets)
        .expect("all 32 GLBs and 10 liveries match SHA-256");
}

#[test]
fn resolve_assets_dir_and_sim_bridge_step_real_ai_grid() {
    let assets = repo_assets_dir();
    std::env::set_var("SUPER_RACE_ASSETS_DIR", &assets);
    let resolved = resolve_assets_dir().expect("resolve assets dir");
    assert_eq!(resolved, assets);

    let mut bridge = SimFrameBridge::load_monza(&assets, 202603).expect("load SimFrameBridge");
    for _ in 0..10 {
        bridge.step_once();
    }
    bridge.recompute_interpolated(0.5);
    assert_eq!(bridge.curr_frame.tick, 10);
    for car in &bridge.curr_frame.cars {
        assert!(car.world_pos_xyz[0].is_finite());
        assert!(car.world_pos_xyz[1].is_finite());
        assert!(car.world_pos_xyz[2].is_finite());
        assert!(car.speed_mps.is_finite());
    }
}
