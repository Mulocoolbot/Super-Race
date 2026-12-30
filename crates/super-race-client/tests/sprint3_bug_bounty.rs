use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use bevy::prelude::*;
use serde_json::Value;
use sim_core::{DamageEvent, ImpactSurface, ModularPartSlot};
use super_race_client::assets_loader::AssetManifest;
use super_race_client::camera::{
    quintic_smootherstep, update_driver_head_hysteresis, HeadGForceSpring, LocalPoseTransition,
};
use super_race_client::crash_fx::debris_solver::{ActiveDebrisInstance, RestingDebrisInstance};
use super_race_client::crash_fx::{
    fast_forward_settle, ingest_damage_events_two_speed, setup_debris_and_tether_pools,
    solve_wheel_tether_pbd, step_active_debris_pool, step_debris_analytical, sync_on_view_debris,
    ActiveDebrisItem, ActiveDebrisPool, ImpactSfxTrigger, ACTIVE_DEBRIS_POOL_MAX,
    VISIBLE_RESTING_DEBRIS_MAX, WHEEL_TETHER_MAX_LEN_M,
};
use super_race_client::culling::{
    DebrisRecord, DebrisRecordKind, SkidmarkSegment, TrackSectorChunk, VisualHistoryStore,
    RESTING_DEBRIS_MAX_PARTS, RESTING_DEBRIS_MAX_RECORDS, RESTING_DEBRIS_MAX_SHARDS,
    SKIDMARK_MAX_SEGMENTS,
};
use super_race_client::i18n::{extract_placeholders, flatten_json};
use super_race_client::settings::{
    load_settings_from_path, save_settings_atomic, UserSettings, MAX_SETTINGS_FILE_BYTES,
};
use super_race_client::sim_bridge::SimFrameBridge;

fn repo_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn repo_assets_dir() -> std::path::PathBuf {
    repo_root().join("assets")
}

// ---------- Category 2: On-View & Debris Memory/Pool Safety ----------

#[test]
fn audit_debris_and_skidmark_pool_flood_no_leaks_and_oob_sector() {
    let mut history = VisualHistoryStore::default();
    for sid in 0..29_u16 {
        history.sector_index.insert(
            sid,
            TrackSectorChunk {
                sector_id: sid,
                s_start: sid as f32 * 200.0,
                s_end: (sid + 1) as f32 * 200.0,
                aabb_min: Vec3::ZERO,
                aabb_max: Vec3::splat(10.0),
                in_view: sid < 5,
            },
        );
    }

    // Out-of-bounds sector_id must NOT pretend to be in-view when sector_index is populated.
    assert!(
        !history.is_sector_in_view(u16::MAX),
        "OOB sector_id u16::MAX must be treated as off-view"
    );

    // Flood skidmarks with > 4000 valid + NaN/Inf segments.
    for i in 0..(SKIDMARK_MAX_SEGMENTS + 1_000) {
        history.skidmarks.push(SkidmarkSegment {
            p0: [i as f32, 0.0, 0.0],
            p1: [i as f32 + 1.0, 0.0, 0.0],
            width: 0.35,
            intensity: 0.5,
            is_wet_clear: false,
        });
    }
    history.skidmarks.push(SkidmarkSegment {
        p0: [f32::NAN, 0.0, 0.0],
        p1: [1.0, f32::INFINITY, 0.0],
        width: f32::NAN,
        intensity: f32::NAN,
        is_wet_clear: false,
    });
    assert!(history.skidmarks.len <= SKIDMARK_MAX_SEGMENTS);
    for seg in history.skidmarks.items.iter() {
        assert!(seg.p0.iter().all(|v| v.is_finite()));
        assert!(seg.p1.iter().all(|v| v.is_finite()));
        assert!(seg.width.is_finite());
        assert!(seg.intensity.is_finite());
    }

    // Flood debris solver with NaN/Inf & zero quaternion.
    let poisoned = ActiveDebrisItem {
        active: true,
        hazard_id: 7,
        sector_id: u16::MAX,
        kind: DebrisRecordKind::ModularPart,
        slot: ModularPartSlot::FrontWingMain.as_u8(),
        team_id: 0,
        pos: Vec3::new(f32::NAN, f32::INFINITY, f32::NEG_INFINITY),
        vel: Vec3::new(f32::INFINITY, f32::NAN, 10.0),
        rot: Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
        omega: Vec3::new(f32::NAN, 5.0, f32::INFINITY),
        scale: f32::NAN,
        rest_timer: f32::NAN,
    };
    let mut stepped = poisoned;
    let _ = step_debris_analytical(&mut stepped, f32::NAN, false, f32::NAN);
    assert!(
        stepped.pos.is_finite(),
        "stepped pos became NaN: {:?}",
        stepped.pos
    );
    assert!(
        stepped.vel.is_finite(),
        "stepped vel became NaN: {:?}",
        stepped.vel
    );
    assert!(
        stepped.rot.is_finite() && stepped.rot.is_normalized(),
        "stepped rot invalid: {:?}",
        stepped.rot
    );

    let settled = fast_forward_settle(poisoned, f32::NAN);
    assert!(settled.position.iter().all(|v| v.is_finite()));
    assert!(settled.rotation.iter().all(|v| v.is_finite()));
    assert!(Quat::from_array(settled.rotation).is_normalized());
    assert!(settled.scale.is_finite());

    let mut wheel = Vec3::new(f32::NAN, f32::INFINITY, 2.0);
    solve_wheel_tether_pbd(Vec3::ZERO, &mut wheel, WHEEL_TETHER_MAX_LEN_M);
    assert!(wheel.is_finite(), "tether wheel became NaN: {wheel:?}");

    // Flood RestingDebrisRing beyond 512 records.
    for i in 0..1_200_u32 {
        history.resting_debris.push(DebrisRecord {
            hazard_id: i + 1,
            sector_id: if i % 2 == 0 { 0 } else { u16::MAX },
            kind: if i % 4 == 0 {
                DebrisRecordKind::ModularPart
            } else {
                DebrisRecordKind::CarbonShard
            },
            slot: 0,
            team_id: (i % 10) as u8,
            position: [i as f32, 0.1, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: 1.0,
            cleared: false,
        });
    }
    assert_eq!(history.resting_debris.part_count, RESTING_DEBRIS_MAX_PARTS);
    assert_eq!(
        history.resting_debris.shard_count,
        RESTING_DEBRIS_MAX_SHARDS
    );
    assert!(history.resting_debris.iter_active().count() <= RESTING_DEBRIS_MAX_RECORDS);

    // Full headless Bevy App flood: verify zero entity leak across 300 DamageEvents + session restart.
    let assets = repo_assets_dir();
    let bridge = SimFrameBridge::load_monza(&assets, 202603).expect("load SimFrameBridge");
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, AssetPlugin::default()))
        .init_asset::<Mesh>()
        .init_asset::<StandardMaterial>()
        .insert_resource(bridge)
        .insert_resource(history)
        .init_resource::<ActiveDebrisPool>()
        .add_event::<ImpactSfxTrigger>()
        .add_systems(Startup, setup_debris_and_tether_pools)
        .add_systems(
            Update,
            (
                ingest_damage_events_two_speed,
                step_active_debris_pool,
                sync_on_view_debris,
            )
                .chain(),
        );

    app.update();
    let initial_active_ents = app
        .world_mut()
        .query::<&ActiveDebrisInstance>()
        .iter(app.world())
        .count();
    let initial_resting_ents = app
        .world_mut()
        .query::<&RestingDebrisInstance>()
        .iter(app.world())
        .count();
    assert_eq!(initial_active_ents, ACTIVE_DEBRIS_POOL_MAX);
    assert_eq!(initial_resting_ents, VISIBLE_RESTING_DEBRIS_MAX);

    for batch in 0..30_u32 {
        {
            let mut b = app.world_mut().resource_mut::<SimFrameBridge>();
            let cur_tick = (batch + 1) as u64;
            b.curr_frame.tick = cur_tick;
            b.curr_frame.crash.damage_events.clear();
            for k in 0..10_u32 {
                let ev_id = batch * 10 + k + 1;
                b.curr_frame.crash.damage_events.push(DamageEvent {
                    tick: cur_tick,
                    event_id: ev_id,
                    impact_pos: if k == 0 {
                        [f32::NAN, f32::INFINITY, 0.0]
                    } else {
                        [k as f32 * 2.0, 0.5, -(k as f32)]
                    },
                    impact_normal: [0.0, 1.0, 0.0],
                    car_vel: [12.0, 0.0, -8.0],
                    impact_energy_j: 80_000.0,
                    relative_speed_mps: 18.0,
                    sector_id: if k % 3 == 0 { u16::MAX } else { (k % 8) as u16 },
                    car_id: 0,
                    team_id: 0,
                    slot: ModularPartSlot::FrontWingMain.as_u8(),
                    surface: ImpactSurface::TecproBarrier,
                    spawn_shard_count: 4,
                    flags: DamageEvent::PART_DETACHED,
                    ..Default::default()
                });
            }
        }
        // Flip sector visibility halfway to simulate Broadcast hard cuts.
        if batch == 15 {
            let mut h = app.world_mut().resource_mut::<VisualHistoryStore>();
            for c in h.sector_index.values_mut() {
                c.in_view = !c.in_view;
            }
        }
        app.update();
    }

    // Simulate session restart resetting tick and event_id back to 1.
    {
        let mut b = app.world_mut().resource_mut::<SimFrameBridge>();
        b.curr_frame.tick = 1;
        b.curr_frame.crash.damage_events.clear();
        b.curr_frame.crash.damage_events.push(DamageEvent {
            tick: 1,
            event_id: 1,
            impact_pos: [1.0, 0.5, -1.0],
            impact_normal: [0.0, 1.0, 0.0],
            sector_id: 0,
            flags: DamageEvent::PART_DETACHED,
            spawn_shard_count: 2,
            ..Default::default()
        });
    }
    app.update();
    assert_eq!(
        app.world().resource::<ActiveDebrisPool>().last_event_id,
        1,
        "ActiveDebrisPool did not reset last_event_id after session restart!"
    );

    let final_active_ents = app
        .world_mut()
        .query::<&ActiveDebrisInstance>()
        .iter(app.world())
        .count();
    let final_resting_ents = app
        .world_mut()
        .query::<&RestingDebrisInstance>()
        .iter(app.world())
        .count();
    assert_eq!(final_active_ents, ACTIVE_DEBRIS_POOL_MAX);
    assert_eq!(final_resting_ents, VISIBLE_RESTING_DEBRIS_MAX);

    let mut q_tf = app.world_mut().query::<&Transform>();
    for tf in q_tf.iter(app.world()) {
        assert!(
            tf.translation.is_finite(),
            "NaN translation leaked: {:?}",
            tf.translation
        );
        assert!(
            tf.rotation.is_finite(),
            "NaN rotation leaked: {:?}",
            tf.rotation
        );
        assert!(tf.scale.is_finite(), "NaN scale leaked: {:?}", tf.scale);
    }
}

// ---------- Category 3: Camera & G-Force Anti-Clipping ----------

#[test]
fn audit_cockpit_gforce_spring_extreme_nan_inf_clamped() {
    let mut spring = HeadGForceSpring::default();
    let extremes = [
        (Vec3::new(50.0, -50.0, 50.0), 0.016),
        (Vec3::new(-50.0, 50.0, -50.0), 0.05),
        (Vec3::new(f32::NAN, f32::INFINITY, f32::NEG_INFINITY), 0.016),
        (Vec3::new(0.01, -0.01, 0.01), f32::NAN),
        (Vec3::new(10.0, 10.0, 10.0), 10.0),
        (Vec3::ZERO, 0.016),
    ];
    for (target, dt) in extremes {
        for _ in 0..20 {
            let out = spring.step(target, dt);
            assert!(out.is_finite(), "G-force spring produced NaN/Inf: {out:?}");
            assert!(
                out.x >= -0.038 && out.x <= 0.038,
                "X out of cockpit clamp: {}",
                out.x
            );
            assert!(
                out.y >= -0.025 && out.y <= 0.025,
                "Y out of cockpit clamp: {}",
                out.y
            );
            assert!(
                out.z >= -0.040 && out.z <= 0.025,
                "Z out of cockpit clamp: {}",
                out.z
            );
        }
    }
}

#[test]
fn audit_rapid_camera_retrigger_and_driver_head_hysteresis() {
    assert_eq!(quintic_smootherstep(f32::NAN), 0.0);
    assert_eq!(quintic_smootherstep(f32::INFINITY), 1.0);
    assert_eq!(quintic_smootherstep(f32::NEG_INFINITY), 0.0);

    let mut tr = LocalPoseTransition::default();
    let mut cur_pos = Vec3::new(0.0, 2.6, 7.2);
    let mut cur_rot = Quat::IDENTITY;
    let mut cur_fov = 66.0;

    for i in 0..100 {
        let dur = match i % 4 {
            0 => 0.38,
            1 => 0.28,
            2 => 0.38,
            _ => 0.0,
        };
        if i == 17 {
            tr.start_from_current(
                Vec3::new(f32::NAN, 1.0, f32::INFINITY),
                Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
                f32::NAN,
                0.38,
            );
        } else {
            tr.start_from_current(cur_pos, cur_rot, cur_fov, dur);
        }
        let target_pos = match i % 4 {
            0 => Vec3::new(0.0, 2.6, 7.2),
            1 => Vec3::new(0.0, 1.45, 3.6),
            2 => Vec3::new(0.0, 0.78, 0.02),
            _ => Vec3::new(0.0, 1.12, 0.34),
        };
        let target_rot = Quat::from_rotation_y((i as f32 * 0.3).sin() * 0.2);
        let (p, r, f) = tr.step(0.05, target_pos, target_rot, 60.0);
        assert!(p.is_finite(), "transition pos NaN at iter {i}: {p:?}");
        assert!(
            r.is_finite() && r.is_normalized(),
            "transition rot invalid at iter {i}: {r:?}"
        );
        assert!(
            f.is_finite() && (18.0..=110.0).contains(&f),
            "transition fov invalid at iter {i}: {f}"
        );
        cur_pos = p;
        cur_rot = r;
        cur_fov = f;
    }

    // DRIVER_Head hysteresis: hide >= 0.72, show <= 0.28, hold state in deadband and on NaN.
    assert!(update_driver_head_hysteresis(false, 0.72));
    assert!(update_driver_head_hysteresis(false, 0.95));
    assert!(!update_driver_head_hysteresis(true, 0.28));
    assert!(!update_driver_head_hysteresis(true, 0.05));
    assert!(update_driver_head_hysteresis(true, 0.50));
    assert!(!update_driver_head_hysteresis(false, 0.50));
    assert!(update_driver_head_hysteresis(true, f32::NAN));
    assert!(!update_driver_head_hysteresis(false, f32::NAN));
}

// ---------- Category 4: Settings Security & Tampering ----------

#[test]
fn audit_settings_security_corrupt_oversize_nan_missing_readonly() {
    let dir = std::env::temp_dir().join(format!("super_race_bb_settings_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("settings.json");

    // 1. Truncated/corrupt JSON -> backup to .corrupt.bak + restore default.
    fs::write(&path, "{\"graphics\": {\"render_scale\": 0.9").expect("write truncated");
    let loaded = load_settings_from_path(&path);
    assert_eq!(loaded, UserSettings::default());
    assert!(dir.join("settings.json.corrupt.bak").is_file());
    let _ = fs::remove_file(dir.join("settings.json.corrupt.bak"));

    // 2. Oversize file (> 64 KB) -> rejected safely without parsing payload.
    let huge = vec![b' '; (MAX_SETTINGS_FILE_BYTES + 1024) as usize];
    fs::write(&path, &huge).expect("write huge");
    let loaded_huge = load_settings_from_path(&path);
    assert_eq!(loaded_huge, UserSettings::default());
    assert!(dir.join("settings.json.corrupt.bak").is_file());
    let _ = fs::remove_file(dir.join("settings.json.corrupt.bak"));

    // 3. Extreme values via JSON (-5.0, 999.0) + NaN/Inf via struct sanitize().
    fs::write(
        &path,
        r#"{"graphics":{"render_scale":-5.0},"sounds":{"master_volume":999.0,"engine_race_sfx":-5.0,"commentator_tts":999.0,"crowd_weather_ambient":-1.0,"ui_sfx":42.0}}"#,
    )
    .expect("write extremes");
    let ext = load_settings_from_path(&path);
    assert!((ext.graphics.render_scale - 0.65).abs() < 1e-6);
    assert!((ext.sounds.master_volume - 1.0).abs() < 1e-6);
    assert!((ext.sounds.engine_race_sfx - 0.0).abs() < 1e-6);
    assert!((ext.sounds.commentator_tts - 1.0).abs() < 1e-6);
    assert!((ext.sounds.crowd_weather_ambient - 0.0).abs() < 1e-6);
    assert!((ext.sounds.ui_sfx - 1.0).abs() < 1e-6);

    let mut nan_s = UserSettings::default();
    nan_s.graphics.render_scale = f32::NAN;
    nan_s.sounds.master_volume = f32::INFINITY;
    nan_s.sounds.engine_race_sfx = f32::NEG_INFINITY;
    nan_s.sounds.commentator_tts = f32::NAN;
    nan_s.sounds.crowd_weather_ambient = f32::INFINITY;
    nan_s.sounds.ui_sfx = f32::NEG_INFINITY;
    nan_s.sanitize();
    assert!(nan_s.graphics.render_scale.is_finite());
    assert!(nan_s.sounds.master_volume.is_finite());
    assert!(nan_s.sounds.engine_race_sfx.is_finite());
    assert!(nan_s.sounds.commentator_tts.is_finite());
    assert!(nan_s.sounds.crowd_weather_ambient.is_finite());
    assert!(nan_s.sounds.ui_sfx.is_finite());

    // 4. Missing fields JSON -> populated via #[serde(default)].
    fs::write(&path, r#"{"graphics":{"bloom":false}}"#).expect("write partial");
    let partial = load_settings_from_path(&path);
    assert!(!partial.graphics.bloom);
    assert_eq!(
        partial.graphics.draw_distance,
        UserSettings::default().graphics.draw_distance
    );
    assert_eq!(
        partial.sounds.master_volume,
        UserSettings::default().sounds.master_volume
    );

    // 5. Read-only directory -> save_settings_atomic fails cleanly, preserves old settings.json.
    let valid_bytes = fs::read(&path).expect("read valid partial");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).expect("chmod ro");
        let mut modified = UserSettings::default();
        modified.sounds.muted = true;
        let res = save_settings_atomic(&path, &modified);
        // Restore write permission immediately before asserting so cleanup always runs.
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).expect("chmod rw");
        assert!(
            res.is_err(),
            "expected Err writing into read-only directory"
        );
        let preserved = fs::read(&path).expect("read preserved");
        assert_eq!(
            preserved, valid_bytes,
            "old settings.json was corrupted on failed write!"
        );
        assert!(
            !dir.join("settings.json.tmp").exists(),
            "orphan .tmp file left behind"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

// ---------- Category 5: i18n Hardcode & Parity ----------

#[test]
fn audit_i18n_zero_hardcoded_ui_and_full_parity() {
    let assets = repo_assets_dir();
    let id_val: Value =
        serde_json::from_str(&fs::read_to_string(assets.join("locales/id.json")).unwrap()).unwrap();
    let en_val: Value =
        serde_json::from_str(&fs::read_to_string(assets.join("locales/en.json")).unwrap()).unwrap();

    let mut id_map = std::collections::BTreeMap::new();
    let mut en_map = std::collections::BTreeMap::new();
    flatten_json(&id_val, "", &mut id_map);
    flatten_json(&en_val, "", &mut en_map);

    let id_keys: BTreeSet<_> = id_map.keys().cloned().collect();
    let en_keys: BTreeSet<_> = en_map.keys().cloned().collect();
    assert_eq!(id_keys, en_keys, "dot-notation key parity mismatch");

    for (k, v_id) in &id_map {
        let v_en = &en_map[k];
        assert!(
            !v_id.trim().is_empty() && !v_en.trim().is_empty(),
            "empty value for {k}"
        );
        assert_eq!(
            extract_placeholders(v_id),
            extract_placeholders(v_en),
            "placeholder mismatch for {k}"
        );
        // Ensure no decorative emoji characters.
        for s in [v_id, v_en] {
            assert!(
                s.chars().all(|c| (c as u32) < 0x1F300),
                "unexpected decorative emoji in key {k}: {s}"
            );
        }
    }

    let allowed_arg_names: BTreeSet<&str> = [
        "value", "current", "total", "pos", "speed", "temp", "count", "laps", "length", "alt",
        "offset", "prob", "lap", "round", "pts", "gap", "bias", "num", "code", "scale", "sector",
    ]
    .into_iter()
    .collect();
    let ui_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/ui");
    for entry in fs::read_dir(&ui_dir).expect("read ui dir") {
        let path = entry.expect("entry").path();
        if path.extension().and_then(|s| s.to_str()) != Some("rs") {
            continue;
        }
        let src = fs::read_to_string(&path).expect("read ui rs");
        for (line_idx, line) in src.lines().enumerate() {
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
                assert!(
                    id_keys.contains(lit) || allowed_arg_names.contains(lit),
                    "Potentially hardcoded UI literal '{lit}' at {}:{}",
                    path.display(),
                    line_idx + 1
                );
            }
        }
    }
}

// ---------- Category 6: Blender .glb Manifest & WGSL Naga/Metal Validation ----------

#[test]
fn audit_glb_manifest_sha256_and_all_contract_nodes() {
    let assets = repo_assets_dir();
    let manifest = AssetManifest::load(&assets).expect("load asset_manifest.json");
    assert_eq!(manifest.models.len(), 32);
    assert_eq!(manifest.liveries.len(), 10);
    manifest
        .verify_sha256(&assets)
        .expect("SHA-256 verification passed");

    let check_prefix = |model: &str, prefix: &str, min_count: usize| {
        let entry = manifest
            .models
            .get(model)
            .unwrap_or_else(|| panic!("missing {model}"));
        let found = entry.nodes.iter().filter(|n| n.starts_with(prefix)).count();
        assert!(
            found >= min_count,
            "{model} expected >= {min_count} nodes starting with {prefix}, found {found}"
        );
    };
    let check_exact = |model: &str, name: &str| {
        let entry = manifest
            .models
            .get(model)
            .unwrap_or_else(|| panic!("missing {model}"));
        assert!(
            entry.nodes.iter().any(|n| n == name),
            "{model} missing contract node {name}"
        );
    };

    check_prefix("track_monza.glb", "SECTOR_", 20);
    check_prefix("track_monza.glb", "CAM_Trackside_", 8);
    check_prefix("car_f1_modular.glb", "PART_", 9);
    check_prefix("car_f1_modular.glb", "WHEEL_", 4);
    check_prefix("car_f1_modular.glb", "BRAKE_DISC_", 4);
    check_prefix("car_f1_modular.glb", "ANCHOR_", 3);
    check_exact("driver_f1.glb", "DRIVER_Head");
    check_exact("driver_f1.glb", "MARSHAL_Rig");
    check_prefix("props_race_pack.glb", "LIGHT_Start_", 5);
    check_prefix("pit_and_debris.glb", "PIT_Gantry_", 10);
    check_prefix("pit_and_debris.glb", "DEBRIS_", 6);
}

fn preprocess_bevy_wgsl(src: &str, defines: &[&str], stubs: &str) -> String {
    let mut out = String::from(stubs);
    out.push('\n');
    let mut stack: Vec<(bool, bool)> = Vec::new(); // (parent_active, branch_active)
    let is_active = |st: &[(bool, bool)]| st.iter().all(|(p, b)| *p && *b);
    let mut import_depth: usize = 0;

    for line in src.lines() {
        let t = line.trim();
        if import_depth > 0 {
            for ch in t.chars() {
                if ch == '{' {
                    import_depth += 1;
                } else if ch == '}' {
                    import_depth = import_depth.saturating_sub(1);
                }
            }
            continue;
        }
        if t.starts_with("#import") {
            let opens = t.chars().filter(|&c| c == '{').count();
            let closes = t.chars().filter(|&c| c == '}').count();
            import_depth = opens.saturating_sub(closes);
            continue;
        }
        if let Some(flag) = t.strip_prefix("#ifdef ") {
            let parent = is_active(&stack);
            let active = defines.contains(&flag.trim());
            stack.push((parent, active));
            continue;
        }
        if t == "#else" {
            if let Some((parent, active)) = stack.pop() {
                stack.push((parent, !active));
            }
            continue;
        }
        if t == "#endif" {
            stack.pop();
            continue;
        }
        if is_active(&stack) {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn validate_wgsl_to_msl(name: &str, wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(wgsl)));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e:?}"));

    // Ensure @group(2) @binding(100) uniform binding exists.
    let has_binding_100 = module.global_variables.iter().any(|(_, gv)| {
        gv.binding
            .as_ref()
            .map(|b| b.group == 2 && b.binding == 100)
            .unwrap_or(false)
    });
    assert!(
        has_binding_100,
        "{name} missing @group(2) @binding(100) uniform"
    );

    let msl_opts = naga::back::msl::Options {
        lang_version: (2, 4),
        ..Default::default()
    };
    let pipe_opts = naga::back::msl::PipelineOptions::default();
    let (msl, _) = naga::back::msl::write_string(&module, &info, &msl_opts, &pipe_opts)
        .unwrap_or_else(|e| panic!("Metal MSL emission failed for {name}: {e:?}"));
    assert!(!msl.is_empty(), "Empty Metal MSL emitted for {name}");
}

#[test]
fn audit_wgsl_shaders_compile_with_naga_and_metal() {
    let assets = repo_assets_dir();
    let asphalt_src = fs::read_to_string(assets.join("shaders/dynamic_asphalt.wgsl")).unwrap();
    let crowd_src = fs::read_to_string(assets.join("shaders/crowd_instanced.wgsl")).unwrap();

    let asphalt_stubs = r#"
struct StandardMaterial {
    base_color: vec4<f32>,
    perceptual_roughness: f32,
    reflectance: f32,
    alpha_cutoff: f32,
};
struct PbrInput {
    material: StandardMaterial,
    N: vec3<f32>,
};
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(5) color: vec4<f32>,
};
struct FragmentOutput {
    @location(0) color: vec4<f32>,
};
fn pbr_input_from_standard_material(in: VertexOutput, is_front: bool) -> PbrInput {
    var p: PbrInput;
    p.material.base_color = vec4<f32>(0.2, 0.2, 0.2, 1.0);
    p.material.perceptual_roughness = 0.8;
    p.material.reflectance = 0.5;
    p.material.alpha_cutoff = 0.5;
    p.N = select(-in.world_normal, in.world_normal, is_front);
    return p;
}
fn alpha_discard(mat: StandardMaterial, color: vec4<f32>) -> vec4<f32> { return color; }
fn apply_pbr_lighting(p: PbrInput) -> vec4<f32> { return p.material.base_color; }
fn main_pass_post_lighting_processing(p: PbrInput, c: vec4<f32>) -> vec4<f32> { return c; }
fn deferred_output(in: VertexOutput, p: PbrInput) -> FragmentOutput {
    var o: FragmentOutput;
    o.color = p.material.base_color;
    return o;
}
"#;

    let crowd_stubs = r#"
struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) uv_b: vec2<f32>,
    @location(4) tangent: vec4<f32>,
    @location(5) color: vec4<f32>,
};
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) uv_b: vec2<f32>,
    @location(4) world_tangent: vec4<f32>,
    @location(5) color: vec4<f32>,
    @location(6) @interpolate(flat) instance_index: u32,
};
fn get_world_from_local(instance_index: u32) -> mat4x4<f32> { return mat4x4<f32>(vec4(1.0,0.0,0.0,0.0), vec4(0.0,1.0,0.0,0.0), vec4(0.0,0.0,1.0,0.0), vec4(0.0,0.0,0.0,1.0)); }
fn mesh_position_local_to_world(m: mat4x4<f32>, p: vec4<f32>) -> vec4<f32> { return m * p; }
fn mesh_normal_local_to_world(n: vec3<f32>, i: u32) -> vec3<f32> { return n; }
fn mesh_tangent_local_to_world(m: mat4x4<f32>, t: vec4<f32>, i: u32) -> vec4<f32> { return t; }
fn position_world_to_clip(p: vec3<f32>) -> vec4<f32> { return vec4<f32>(p, 1.0); }
"#;

    // Validate forward (with/without VERTEX_COLORS) and prepass/deferred pipelines.
    for defs in [
        &["VERTEX_COLORS"][..],
        &[][..],
        &["VERTEX_COLORS", "PREPASS_PIPELINE"][..],
    ] {
        let code = preprocess_bevy_wgsl(&asphalt_src, defs, asphalt_stubs);
        validate_wgsl_to_msl("dynamic_asphalt.wgsl", &code);
    }

    let crowd_stubs_fixed = crowd_stubs.replace(
        "fn get_world_from_local",
        "fn mesh_functions_unused_marker() {}\nfn get_world_from_local",
    );
    for defs in [
        &[
            "VERTEX_POSITIONS",
            "VERTEX_NORMALS",
            "VERTEX_UVS_A",
            "VERTEX_UVS_B",
            "VERTEX_TANGENTS",
            "VERTEX_COLORS",
            "VERTEX_OUTPUT_INSTANCE_INDEX",
        ][..],
        &[][..],
    ] {
        let code = preprocess_bevy_wgsl(&crowd_src, defs, &crowd_stubs_fixed)
            .replace("mesh_functions::", "");
        validate_wgsl_to_msl("crowd_instanced.wgsl", &code);
    }
}
