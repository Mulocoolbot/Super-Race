use std::path::Path;
use std::time::Instant;

use bevy::math::Affine3A;
use bevy::prelude::*;
use bevy::render::primitives::{Aabb, Frustum, Sphere};
use bevy::render::view::update_frusta;
use bevy::transform::TransformSystem;
use sim_core::{
    load_roster_from_path, load_track_from_path, CarAction, Difficulty, DriverPolicy,
    DriverScratch, LapPreset, ModularPartSlot, PreRaceStrategist, RaceEngineer, SimWorld,
    SurrogateModel, SurrogateScratch, TelemetryFrame, NUM_CARS,
};
use super_race_client::assets_loader::AssetManifest;
use super_race_client::crash_fx::{fast_forward_settle, ActiveDebrisItem};
use super_race_client::culling::{
    update_on_view_visibility, CullCategory, DebrisRecordKind, OnViewCullable, TrackSectorChunk,
    VisualHistoryStore,
};
use super_race_client::settings::{MainRaceCamera, UserSettingsResource};

fn assets_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("workspace root")
        .join("assets")
}

#[test]
fn bench_sim_world_step_into_and_ai_into() {
    let assets = assets_dir();
    let track = load_track_from_path(&assets.join("tracks/monza.json")).expect("load monza");
    let manager = load_roster_from_path(&assets.join("roster.json")).expect("load roster");
    let resolved = manager.resolve_grid(Some(0), None).expect("resolve grid");
    let policy = DriverPolicy::load_from_path(&assets.join("models/driver_policy.json"))
        .expect("load policy");
    let surrogate = SurrogateModel::load_from_path(&assets.join("models/surrogate_model.json"))
        .expect("load surrogate");

    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| resolved[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);

    let mut world = SimWorld::new(track.clone(), 4242);
    let plans = PreRaceStrategist::plan_grid(
        Difficulty::Hard,
        &track,
        35.0,
        0.0,
        &world.weather().radar,
        LapPreset::Laps10,
        10,
        &styles,
        &grid_pos,
        Some(&surrogate),
        4242,
    );
    let mut engineer = RaceEngineer::new(Difficulty::Hard, plans, 0, track.pit_loss_sec);
    let mut d_scratch = DriverScratch::default();
    let mut s_scratch = SurrogateScratch::default();
    let mut out_frame = world.snapshot_telemetry();

    // Warm-up.
    for _ in 0..300 {
        world.step_ai_into(
            &policy,
            &mut d_scratch,
            Some(&mut engineer),
            Some(&surrogate),
            Some(&mut s_scratch),
            &mut out_frame,
        );
    }

    let steps = if cfg!(debug_assertions) {
        300usize
    } else {
        5_000usize
    };

    // 1. Measure step_into (pure physics + telemetry copy into pre-allocated frame).
    let actions = [CarAction {
        throttle: 0.9,
        brake: 0.0,
        steer: 0.0,
        drs_request: true,
    }; NUM_CARS];
    let mut world_fixed = SimWorld::new(track.clone(), 4242);
    let mut frame_fixed: TelemetryFrame = world_fixed.snapshot_telemetry();
    for _ in 0..100 {
        world_fixed.step_into(&actions, &mut frame_fixed);
    }
    let t0 = Instant::now();
    let mut chk_fixed = 0u64;
    for _ in 0..steps {
        world_fixed.step_into(&actions, &mut frame_fixed);
        chk_fixed ^= frame_fixed.cars[0].speed_mps.to_bits() as u64 ^ frame_fixed.tick;
    }
    let fixed_us = (t0.elapsed().as_secs_f64() * 1_000_000.0) / steps as f64;
    let fixed_ms = fixed_us / 1_000.0;

    // 2. Measure step_ai_into (full Sprint 2 20-car MLP + Surrogate + RaceEngineer).
    let t1 = Instant::now();
    let mut chk_ai = 0u64;
    for _ in 0..steps {
        world.step_ai_into(
            &policy,
            &mut d_scratch,
            Some(&mut engineer),
            Some(&surrogate),
            Some(&mut s_scratch),
            &mut out_frame,
        );
        chk_ai ^= out_frame.cars[0].speed_mps.to_bits() as u64 ^ out_frame.tick;
    }
    let ai_us = (t1.elapsed().as_secs_f64() * 1_000_000.0) / steps as f64;
    let ai_ms = ai_us / 1_000.0;

    println!(
        "BENCH step_into:    {steps} steps | avg {fixed_us:.2} us/step ({fixed_ms:.4} ms/step) | chk={chk_fixed:#x}"
    );
    println!(
        "BENCH step_ai_into: {steps} steps | avg {ai_us:.2} us/step ({ai_ms:.4} ms/step) | chk={chk_ai:#x}"
    );

    if cfg!(not(debug_assertions)) {
        assert!(
            fixed_ms < 0.75,
            "step_into exceeded 0.75 ms budget: {fixed_ms:.4} ms"
        );
        assert!(
            ai_ms < 1.0,
            "step_ai_into exceeded 1.0 ms budget: {ai_ms:.4} ms"
        );
    }
}

#[test]
fn bench_fast_forward_settle() {
    let iters = if cfg!(debug_assertions) {
        1_000usize
    } else {
        10_000usize
    };
    let sample = ActiveDebrisItem {
        active: true,
        hazard_id: 42,
        sector_id: 7,
        kind: DebrisRecordKind::ModularPart,
        slot: ModularPartSlot::FrontWingMain.as_u8(),
        team_id: 3,
        pos: Vec3::new(12.0, 1.4, -30.0),
        vel: Vec3::new(9.5, 3.2, -6.4),
        rot: Quat::IDENTITY,
        omega: Vec3::new(4.1, 3.3, 2.7),
        scale: 1.8,
        rest_timer: 0.0,
    };

    let t0 = Instant::now();
    let mut checksum = 0u64;
    for i in 0..iters {
        let mut item = sample;
        item.vel.x += (i & 7) as f32 * 0.2;
        let rec = fast_forward_settle(item, 0.0);
        checksum ^= rec.position[0].to_bits() as u64 ^ rec.rotation[1].to_bits() as u64;
    }
    let avg_us = (t0.elapsed().as_secs_f64() * 1_000_000.0) / iters as f64;
    let avg_ms = avg_us / 1_000.0;

    println!(
        "BENCH fast_forward_settle: {iters} calls | avg {avg_us:.3} us/call ({avg_ms:.5} ms/call) | chk={checksum:#x}"
    );
    if cfg!(not(debug_assertions)) {
        assert!(
            avg_ms < 0.04,
            "fast_forward_settle exceeded 0.04 ms budget: {avg_ms:.5} ms"
        );
    }
}

#[test]
fn bench_update_on_view_visibility() {
    let assets = assets_dir();
    let manifest = AssetManifest::load(&assets).expect("load asset_manifest.json");
    let mut history = VisualHistoryStore::default();
    for sec in &manifest.models["track_monza.glb"].sectors {
        history.sector_index.insert(
            sec.sector_id,
            TrackSectorChunk {
                sector_id: sec.sector_id,
                s_start: sec.s_start,
                s_end: sec.s_end,
                aabb_min: Vec3::from_array(sec.aabb_min),
                aabb_max: Vec3::from_array(sec.aabb_max),
                in_view: true,
            },
        );
    }

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, TransformPlugin, HierarchyPlugin))
        .insert_resource(UserSettingsResource {
            settings: Default::default(),
            path: std::env::temp_dir().join("super_race_bench_unused_settings.json"),
        })
        .insert_resource(history)
        .add_systems(
            PostUpdate,
            update_frusta::<Projection>.after(TransformSystem::TransformPropagate),
        )
        .add_systems(Update, update_on_view_visibility);

    // Spawn MainRaceCamera with Frustum.
    let cam_ent = app
        .world_mut()
        .spawn((
            Camera3d::default(),
            Transform::from_xyz(0.0, 12.0, 26.0).looking_at(Vec3::new(0.0, 0.0, -200.0), Vec3::Y),
            GlobalTransform::default(),
            Projection::Perspective(PerspectiveProjection {
                fov: 62.0_f32.to_radians(),
                near: 0.15,
                far: 1200.0,
                ..default()
            }),
            Frustum::default(),
            MainRaceCamera,
        ))
        .id();

    // 20 cars + 48 crowd + 64 props = 132 OnViewCullable entities.
    for i in 0..20_u16 {
        app.world_mut().spawn((
            Transform::from_xyz((i as f32 - 10.0) * 3.0, 0.5, -(i as f32) * 18.0),
            GlobalTransform::default(),
            Visibility::Visible,
            Aabb::from_min_max(Vec3::splat(-2.0), Vec3::splat(2.0)),
            OnViewCullable::new(CullCategory::CarsAsphaltLandmarks, i % 29),
        ));
    }
    for i in 0..48_u16 {
        app.world_mut().spawn((
            Transform::from_xyz((i as f32 % 8.0) * 15.0, 1.0, -(i as f32) * 25.0),
            GlobalTransform::default(),
            Visibility::Visible,
            OnViewCullable::new(CullCategory::PropsDebrisCrowd, i % 29),
        ));
    }
    for i in 0..64_u16 {
        app.world_mut().spawn((
            Transform::from_xyz((i as f32 % 12.0) * 22.0, 2.0, -(i as f32) * 22.0),
            GlobalTransform::default(),
            Visibility::Visible,
            OnViewCullable::new(CullCategory::Environment, i % 29),
        ));
    }

    // Warm-up transform + frustum.
    let _ = (Sphere::default(), Affine3A::IDENTITY);
    app.update();

    let iters = if cfg!(debug_assertions) {
        300usize
    } else {
        5_000usize
    };
    let t0 = Instant::now();
    for i in 0..iters {
        let z = -((i % 200) as f32) * 2.0;
        if let Some(mut tf) = app.world_mut().get_mut::<Transform>(cam_ent) {
            tf.translation.z = z + 26.0;
        }
        app.update();
    }
    let avg_us = (t0.elapsed().as_secs_f64() * 1_000_000.0) / iters as f64;
    let avg_ms = avg_us / 1_000.0;
    let visible_sectors = app
        .world()
        .resource::<VisualHistoryStore>()
        .sector_index
        .values()
        .filter(|s| s.in_view)
        .count();

    println!(
        "BENCH update_on_view_visibility: {iters} frames (29 sectors + 132 cullables) | avg {avg_us:.2} us/frame ({avg_ms:.4} ms/frame) | last_visible_sectors={visible_sectors}"
    );
    if cfg!(not(debug_assertions)) {
        assert!(
            avg_ms < 0.50,
            "update_on_view_visibility exceeded 0.50 ms budget: {avg_ms:.4} ms"
        );
    }
}

#[test]
fn verify_asset_manifest_budgets_report() {
    let assets = assets_dir();
    let manifest = AssetManifest::load(&assets).expect("load asset_manifest.json");
    manifest.verify_sha256(&assets).expect("verify SHA-256");

    assert_eq!(manifest.models.len(), 32);
    assert_eq!(manifest.liveries.len(), 10);

    let budgets: &[(&str, u32)] = &[
        ("track_monza.glb", 80_000),
        ("car_f1_modular.glb", 35_500),
        ("driver_f1.glb", 10_000),
        ("podium_gp.glb", 6_000),
        ("trophy_gp.glb", 10_000),
        ("crowd_pack.glb", 960),
        ("props_race_pack.glb", 10_000),
        ("pit_and_debris.glb", 10_000),
    ];

    let mut total_bytes = 0u64;
    let mut total_tris = 0u64;
    println!(
        "ASSET_MANIFEST_REPORT (blender={}):",
        manifest.blender_version
    );
    for (name, max_tris) in budgets {
        let entry = &manifest.models[*name];
        assert!(
            entry.triangles <= *max_tris,
            "{name} triangles {} exceeded budget {max_tris}",
            entry.triangles
        );
        total_bytes += entry.bytes;
        total_tris += entry.triangles as u64;
        println!(
            "  {name:<22} | bytes={:>9} | tris={:>6} (budget <={:>6}) | nodes={:>2} | sha256={}",
            entry.bytes, entry.triangles, max_tris, entry.node_count, entry.sha256
        );
    }
    println!(
        "  TOTAL 8 GLB: bytes={total_bytes} ({:.2} MB) | tris={total_tris}",
        total_bytes as f64 / (1024.0 * 1024.0)
    );
}
