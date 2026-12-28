mod common;

use std::path::Path;

use common::{load_monza_track, SimpleTestController};
use sim_core::{
    load_track_from_path, load_track_from_str, CarAction, SimError, SimWorld, SurfaceZone, Track,
    TrackData, TyreCompound, TyreState, VehicleState, WeatherState, DEFAULT_FUEL_KG, NUM_CARS,
};

#[test]
fn repro_bug1_numerical_stability_nan_dt_and_extreme_inputs() {
    let track = load_monza_track();

    // Non-finite dt must not poison VehicleState.
    let mut v = VehicleState::new([0.0, 0.0], 0.0, TyreCompound::Soft, DEFAULT_FUEL_KG);
    v.step_substep(
        CarAction {
            throttle: 1.0,
            brake: 0.0,
            steer: 0.5,
            drs_request: false,
        },
        f32::NAN,
        SurfaceZone::CleanAsphalt,
        0.2,
        0.8,
        24.0,
        36.0,
    );
    v.step_substep(
        CarAction::default(),
        f32::INFINITY,
        SurfaceZone::CleanAsphalt,
        0.2,
        0.8,
        24.0,
        36.0,
    );
    assert!(
        v.pos[0].is_finite()
            && v.pos[1].is_finite()
            && v.vel[0].is_finite()
            && v.vel[1].is_finite()
            && v.yaw.is_finite()
            && v.speed_mps.is_finite()
            && v.fuel_kg.is_finite()
            && v.tyres.temp_c.is_finite()
            && v.tyres.wear.is_finite(),
        "VehicleState poisoned by non-finite dt"
    );

    // Non-finite dt / temps must not poison TyreState.
    let mut tyre = TyreState::new(TyreCompound::Medium, 95.0);
    tyre.update(f32::NAN, 10.0, 5000.0, 0.2, 0.0, 50.0, 25.0, 35.0, 0.0);
    tyre.update(
        1.0 / 60.0,
        10.0,
        5000.0,
        0.2,
        0.0,
        50.0,
        f32::NAN,
        f32::INFINITY,
        f32::NAN,
    );
    assert!(
        tyre.temp_c.is_finite() && tyre.wear.is_finite(),
        "TyreState poisoned by non-finite inputs: {tyre:?}"
    );

    // Non-finite dt must not poison WeatherState.
    let mut weather = WeatherState::new(42);
    weather.step(f32::NAN, 1.0, 5);
    weather.step(1.0 / 60.0, f64::NAN, 5);
    assert!(
        weather.rain_intensity.is_finite()
            && weather.track_wetness.is_finite()
            && weather.track_temp_c.is_finite()
            && weather.forecast_wetness.iter().all(|f| f.is_finite()),
        "WeatherState poisoned by non-finite dt/time"
    );

    // Non-finite coordinates must not produce NaN in Track::project_point.
    let proj = track.project_point(f32::NAN, 0.0, None);
    assert!(
        proj.s.is_finite() && proj.lateral_offset.is_finite() && proj.heading_rad.is_finite(),
        "Track::project_point returned non-finite projection: {proj:?}"
    );

    // Extreme actions and zero-speed full steer/brake in SimWorld.
    let mut world = SimWorld::new(track, 101);
    let extremes = [
        CarAction {
            throttle: 0.0,
            brake: 1.0,
            steer: 1.0,
            drs_request: false,
        },
        CarAction {
            throttle: 0.0,
            brake: 1.0,
            steer: -1.0,
            drs_request: false,
        },
        CarAction {
            throttle: f32::NAN,
            brake: f32::INFINITY,
            steer: -999.0,
            drs_request: true,
        },
    ];
    for action in extremes {
        let frame = world.step(&[action; NUM_CARS]);
        for c in &frame.cars {
            assert!(c.speed_mps.is_finite() && c.speed_mps >= 0.0);
            assert!(c.slip_angle_rad.is_finite() && c.world_yaw_rad.is_finite());
            assert!(c.world_pos_xyz.iter().all(|v| v.is_finite()));
        }
        for obs in world.observe_all() {
            assert!(obs.is_valid(), "invalid observation: {:?}", obs.values);
        }
    }
}

#[test]
fn repro_bug2_reverse_braking_and_360_spin_on_wet_gravel() {
    // 1. Verify braking actively decelerates a backward slide on dry asphalt.
    let mut braked_rev = VehicleState::new([0.0, 0.0], 0.0, TyreCompound::Soft, DEFAULT_FUEL_KG);
    braked_rev.vel = [-40.0, 0.0];
    braked_rev.speed_mps = 40.0;
    let mut coast_rev = braked_rev.clone();

    let brake_action = CarAction {
        throttle: 0.0,
        brake: 1.0,
        steer: 0.0,
        drs_request: false,
    };
    let coast_action = CarAction::default();
    for _ in 0..60 {
        braked_rev.step_substep(
            brake_action,
            1.0 / 240.0,
            SurfaceZone::CleanAsphalt,
            0.0,
            1.0,
            22.0,
            32.0,
        );
        coast_rev.step_substep(
            coast_action,
            1.0 / 240.0,
            SurfaceZone::CleanAsphalt,
            0.0,
            1.0,
            22.0,
            32.0,
        );
    }
    assert!(
        braked_rev.speed_mps < coast_rev.speed_mps - 2.0,
        "braking did not decelerate backward slide: braked={} coast={}",
        braked_rev.speed_mps,
        coast_rev.speed_mps
    );

    // 2. Verify full 360-degree spin at slip_angle ~ +/- PI/2 on wet gravel trap stays stable.
    let mut spin = VehicleState::new([0.0, 0.0], 0.0, TyreCompound::Soft, DEFAULT_FUEL_KG);
    spin.vel = [-35.0, 28.0];
    spin.speed_mps = (35.0_f32 * 35.0 + 28.0 * 28.0).sqrt();
    spin.yaw_rate = 4.0;
    let spin_action = CarAction {
        throttle: 0.0,
        brake: 1.0,
        steer: 1.0,
        drs_request: false,
    };
    for _ in 0..480 {
        spin.step_substep(
            spin_action,
            1.0 / 240.0,
            SurfaceZone::GravelTrap,
            0.9,
            0.0,
            18.0,
            20.0,
        );
        assert!(
            spin.pos[0].is_finite()
                && spin.pos[1].is_finite()
                && spin.vel[0].is_finite()
                && spin.vel[1].is_finite()
                && spin.slip_angle_rad.is_finite()
                && spin.yaw.is_finite()
                && spin.speed_mps <= 60.0
        );
    }
}

#[test]
fn repro_bug3_high_speed_rettifilo_barrier_and_side_by_side_300kmh() {
    let track = load_monza_track();

    // Subtest A: 352.8 km/h (98 m/s) straight into Variante del Rettifilo barrier.
    let mut world = SimWorld::new(track.clone(), 303);
    let s0 = 460.0_f32;
    let sample0 = track.sample_at_s(s0);
    {
        let c0 = &mut world.cars_mut()[0];
        c0.vehicle.pos = sample0.pos;
        c0.vehicle.yaw = sample0.tangent[1].atan2(sample0.tangent[0]);
        c0.vehicle.vel = [sample0.tangent[0] * 98.0, sample0.tangent[1] * 98.0];
        c0.vehicle.speed_mps = 98.0;
        c0.projection = track.project_point(sample0.pos[0], sample0.pos[1], Some(s0));
    }

    let mut actions = [CarAction::default(); NUM_CARS];
    actions[0].throttle = 1.0;

    let mut impacted = false;
    let mut ticks_since_impact = 0_u32;
    let mut max_speed_post_impact = 0.0_f32;
    let mut speed_after_60_ticks = None;

    for tick in 0..300 {
        let frame = world.step(&actions);
        let c = &frame.cars[0];
        let s_now = track.sample_at_s(c.s_distance);
        assert!(c.speed_mps.is_finite(), "NaN speed at tick {tick}");
        assert!(
            world.observe_car(0).is_valid(),
            "invalid obs at tick {tick}"
        );
        assert!(
            c.lateral_offset >= -s_now.barrier_left - 1e-3
                && c.lateral_offset <= s_now.barrier_right + 1e-3,
            "barrier tunneling at tick {tick}: lat={} bounds=[{}, {}]",
            c.lateral_offset,
            -s_now.barrier_left,
            s_now.barrier_right
        );

        if c.damage_flags != 0 && !impacted {
            impacted = true;
        }
        if impacted {
            ticks_since_impact += 1;
            max_speed_post_impact = max_speed_post_impact.max(c.speed_mps);
            if ticks_since_impact == 60 {
                speed_after_60_ticks = Some(c.speed_mps);
            }
        }
    }

    assert!(impacted, "expected high-speed Rettifilo barrier impact");
    assert!(
        max_speed_post_impact <= 105.0,
        "energy explosion after barrier hit: {max_speed_post_impact}"
    );
    if let Some(v60) = speed_after_60_ticks {
        assert!(
            v60 < 50.0,
            "barrier friction failed to shed speed: 60 ticks post-impact speed = {v60:.2} m/s"
        );
    }

    // Subtest B: Side-by-side car-to-car collision at > 300 km/h (88 m/s).
    let mut world2 = SimWorld::new(track.clone(), 404);
    let sp = track.sample_at_s(200.0);
    let yaw = sp.tangent[1].atan2(sp.tangent[0]);
    for (idx, lat) in [(0_usize, -1.2_f32), (1_usize, 1.2_f32)] {
        let pos = [
            sp.pos[0] + sp.normal[0] * lat,
            sp.pos[1] + sp.normal[1] * lat,
        ];
        let c = &mut world2.cars_mut()[idx];
        c.vehicle.pos = pos;
        c.vehicle.yaw = yaw;
        c.vehicle.vel = [sp.tangent[0] * 88.0, sp.tangent[1] * 88.0];
        c.vehicle.speed_mps = 88.0;
        c.projection = track.project_point(pos[0], pos[1], Some(200.0));
    }

    let mut clash_actions = [CarAction::default(); NUM_CARS];
    clash_actions[0] = CarAction {
        throttle: 1.0,
        brake: 0.0,
        steer: -0.35, // right toward car 1
        drs_request: false,
    };
    clash_actions[1] = CarAction {
        throttle: 1.0,
        brake: 0.0,
        steer: 0.35, // left toward car 0
        drs_request: false,
    };

    let mut max_damage = 0_u16;
    let mut min_dist = f32::INFINITY;
    for tick in 0..35 {
        let frame = world2.step(&clash_actions);
        let p0 = world2.cars()[0].vehicle.pos;
        let p1 = world2.cars()[1].vehicle.pos;
        let d = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2)).sqrt();
        min_dist = min_dist.min(d);
        max_damage |= frame.cars[0].damage_flags | frame.cars[1].damage_flags;
        for idx in [0_usize, 1_usize] {
            let v = &world2.cars()[idx].vehicle;
            let vel_mag = (v.vel[0] * v.vel[0] + v.vel[1] * v.vel[1]).sqrt();
            assert!(
                (v.speed_mps - vel_mag).abs() < 1e-3,
                "stale speed_mps after collision at tick {tick}: speed_mps={} hypot={vel_mag}",
                v.speed_mps
            );
            assert!(frame.cars[idx].speed_mps.is_finite() && frame.cars[idx].speed_mps < 110.0);
        }
    }
    assert!(
        min_dist < 2.2,
        "cars never actually collided in Subtest B: min_dist={min_dist}"
    );
    assert!(
        world2.cars()[0].vehicle.pos[0].is_finite() && world2.cars()[1].vehicle.pos[0].is_finite()
    );
    let _ = max_damage;

    let straight = [CarAction {
        throttle: 0.5,
        brake: 0.0,
        steer: 0.0,
        drs_request: false,
    }; NUM_CARS];
    for _ in 0..60 {
        world2.step(&straight);
    }
    let p0 = world2.cars()[0].vehicle.pos;
    let p1 = world2.cars()[1].vehicle.pos;
    let dist = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2)).sqrt();
    assert!(
        dist >= 2.0,
        "cars stuck together after high-speed collision: dist={dist}"
    );
}

#[test]
fn repro_bug4_lap_wrap_reverse_exploit_and_chicane_cut() {
    let track = load_monza_track();
    let len = track.total_length;
    let idle = [CarAction::default(); NUM_CARS];

    let place_car = |world: &mut SimWorld, s: f32, lat: f32| {
        let sp = track.sample_at_s(s);
        let pos = [
            sp.pos[0] + sp.normal[0] * lat,
            sp.pos[1] + sp.normal[1] * lat,
        ];
        let c = &mut world.cars_mut()[0];
        c.vehicle.pos = pos;
        c.vehicle.vel = [0.0, 0.0];
        c.vehicle.speed_mps = 0.0;
        c.vehicle.yaw = sp.tangent[1].atan2(sp.tangent[0]);
        // Do NOT overwrite c.projection here so SimWorld::step observes the transition prev_s -> new_s.
    };

    // 1. Reverse across start/finish then forward across start/finish must NOT add a lap.
    let mut world = SimWorld::new(track.clone(), 11);
    place_car(&mut world, 5.0, 0.0);
    world.step(&idle);
    place_car(&mut world, len - 5.0, 0.0);
    world.step(&idle);
    place_car(&mut world, 15.0, 0.0);
    let f = world.step(&idle);
    assert_eq!(f.cars[0].lap, 1, "reverse S/F exploit incremented lap");

    // 2. Out-of-order sector exploit (S1 -> S3 -> S2 -> S3 -> S1 -> S2 -> S/F) must NOT add a lap.
    let mut w_ooo = SimWorld::new(track.clone(), 12);
    place_car(&mut w_ooo, 50.0, 0.0);
    w_ooo.step(&idle);
    place_car(&mut w_ooo, len - 50.0, 0.0);
    w_ooo.step(&idle);
    place_car(&mut w_ooo, 3000.0, 0.0);
    w_ooo.step(&idle);
    place_car(&mut w_ooo, 3800.0, 0.0); // S2 -> S3 forward first
    w_ooo.step(&idle);
    place_car(&mut w_ooo, 1800.0, 0.0); // back to S1
    w_ooo.step(&idle);
    place_car(&mut w_ooo, 2000.0, 0.0); // S1 -> S2 forward second
    w_ooo.step(&idle);
    place_car(&mut w_ooo, len - 10.0, 0.0);
    w_ooo.step(&idle);
    place_car(&mut w_ooo, 10.0, 0.0);
    let f_ooo = w_ooo.step(&idle);
    assert_eq!(
        f_ooo.cars[0].lap, 1,
        "out-of-order S2->S3 then S1->S2 exploit incremented lap"
    );

    // 3. Valid sequential S1 -> S2 -> S3 -> S/F increments exactly +1, and second wrap does not double-count.
    let mut w_ok = SimWorld::new(track.clone(), 13);
    place_car(&mut w_ok, len - 10.0, 0.0);
    w_ok.step(&idle);
    place_car(&mut w_ok, 100.0, 0.0); // S3 -> S1 across S/F (starts lap 1 progress)
    w_ok.step(&idle);
    place_car(&mut w_ok, 1800.0, 0.0);
    w_ok.step(&idle);
    place_car(&mut w_ok, 2100.0, 0.0); // S1 -> S2
    w_ok.step(&idle);
    place_car(&mut w_ok, 3600.0, 0.0);
    w_ok.step(&idle);
    place_car(&mut w_ok, 3900.0, 0.0); // S2 -> S3
    w_ok.step(&idle);
    place_car(&mut w_ok, len - 10.0, 0.0);
    w_ok.step(&idle);
    place_car(&mut w_ok, 20.0, 0.0); // S3 -> S1 valid lap completion
    let f_ok = w_ok.step(&idle);
    assert_eq!(
        f_ok.cars[0].lap, 2,
        "valid sequential lap did not increment to 2"
    );

    place_car(&mut w_ok, len - 10.0, 0.0);
    w_ok.step(&idle);
    place_car(&mut w_ok, 20.0, 0.0);
    let f_re = w_ok.step(&idle);
    assert_eq!(f_re.cars[0].lap, 2, "second S/F cross double-counted lap");

    // 4. Chicane cut triggers track limits warning and does not grant a lap.
    let mut w_cut = SimWorld::new(track.clone(), 14);
    place_car(&mut w_cut, 645.0, 10.0);
    let f_cut = w_cut.step(&idle);
    assert!(
        f_cut.cars[0].track_limits_warnings >= 1,
        "expected track limit warning when cutting Rettifilo chicane"
    );
    assert_eq!(f_cut.cars[0].lap, 1);
}

#[test]
fn repro_bug5_drs_reverse_and_self_qualification_exploit() {
    let track = load_monza_track();
    let det = track.drs_zones[0].detection_s_m;
    let idle = [CarAction::default(); NUM_CARS];

    let set_car =
        |world: &mut SimWorld, idx: usize, s: f32, lap: u16, dist: f32, sync_proj: bool| {
            let sp = track.sample_at_s(s);
            let c = &mut world.cars_mut()[idx];
            c.lap = lap;
            c.total_distance_m = dist;
            c.vehicle.pos = sp.pos;
            c.vehicle.vel = [0.0, 0.0];
            c.vehicle.speed_mps = 0.0;
            c.vehicle.yaw = sp.tangent[1].atan2(sp.tangent[0]);
            if sync_proj {
                c.projection = track.project_point(sp.pos[0], sp.pos[1], Some(s));
            }
        };

    // Put car 0 far ahead as leader on lap 3.
    let mut world = SimWorld::new(track.clone(), 505);
    set_car(
        &mut world,
        0,
        100.0,
        3,
        2.0 * track.total_length + 100.0,
        true,
    );
    // Start car 1 just past detection point and reverse backward across it.
    set_car(
        &mut world,
        1,
        det + 15.0,
        3,
        2.0 * track.total_length + 50.0,
        true,
    );
    world.step(&idle);
    set_car(
        &mut world,
        1,
        det - 5.0,
        3,
        2.0 * track.total_length + 30.0,
        false,
    );
    world.step(&idle);
    assert_eq!(
        world.cars()[1].drs_qualified_zone,
        None,
        "car qualified for DRS simply by reversing past detection point"
    );

    // Self-qualification exploit: car 1 crosses forward twice within 0.5 s with no other car nearby.
    let mut world2 = SimWorld::new(track.clone(), 506);
    set_car(
        &mut world2,
        0,
        100.0,
        3,
        2.0 * track.total_length + 100.0,
        true,
    );
    set_car(
        &mut world2,
        1,
        det - 5.0,
        3,
        2.0 * track.total_length + 50.0,
        true,
    );
    world2.step(&idle);
    set_car(
        &mut world2,
        1,
        det + 5.0,
        3,
        2.0 * track.total_length + 60.0,
        false,
    );
    world2.step(&idle);
    set_car(
        &mut world2,
        1,
        det - 5.0,
        3,
        2.0 * track.total_length + 50.0,
        false,
    );
    world2.step(&idle);
    set_car(
        &mut world2,
        1,
        det + 5.0,
        3,
        2.0 * track.total_length + 60.0,
        false,
    );
    world2.step(&idle);
    assert_eq!(
        world2.cars()[1].drs_qualified_zone,
        None,
        "car self-qualified for DRS against its own previous detection timestamp"
    );
}

#[test]
fn repro_bug6_determinism_3600_ticks_and_hash_completeness() {
    let track = load_monza_track();
    let controller = SimpleTestController::new();

    let mut w1 = SimWorld::new(track.clone(), 202604);
    let mut w2 = SimWorld::new(track.clone(), 202604);

    for tick in 1..=3600 {
        let a1 = controller.compute_actions(&w1);
        let a2 = controller.compute_actions(&w2);
        let f1 = w1.step(&a1);
        let f2 = w2.step(&a2);
        if tick == 1800 || tick == 3600 {
            assert_eq!(
                w1.state_hash(),
                w2.state_hash(),
                "hash diverged at tick {tick}"
            );
            assert_eq!(
                serde_json::to_string(&f1).unwrap(),
                serde_json::to_string(&f2).unwrap(),
                "TelemetryFrame JSON diverged at tick {tick}"
            );
        }
    }

    // Mutating drs_available and sectors_visited_mask must change state_hash().
    let h_before = w1.state_hash();
    w1.cars_mut()[0].vehicle.drs_available = !w1.cars()[0].vehicle.drs_available;
    let h_after_drs = w1.state_hash();
    assert_ne!(
        h_before, h_after_drs,
        "state_hash missed drs_available mutation"
    );

    w1.cars_mut()[0].sectors_visited_mask ^= 0b010;
    let h_after_mask = w1.state_hash();
    assert_ne!(
        h_after_drs, h_after_mask,
        "state_hash missed sectors_visited_mask mutation"
    );
}

#[test]
fn repro_bug7_track_loader_security_and_oom_guard() {
    // Path traversal, empty path, and NUL byte must return SimError::InvalidPath.
    assert!(matches!(
        load_track_from_path(Path::new("../../etc/passwd")),
        Err(SimError::InvalidPath(_))
    ));
    assert!(matches!(
        load_track_from_path(Path::new("")),
        Err(SimError::InvalidPath(_))
    ));
    assert!(matches!(
        load_track_from_path(Path::new("assets/tracks/monza\0.json")),
        Err(SimError::InvalidPath(_))
    ));

    // Malformed JSON containing literal NaN must return Err without panic.
    let nan_json = r#"{"name":"Bad","control_points":[{"x":NaN,"y":0,"elevation":0,"width_left":5,"width_right":5,"barrier_offset_left":10,"barrier_offset_right":10}]}"#;
    assert!(load_track_from_str(nan_json).is_err());

    // Finite base data helper.
    let base_json = serde_json::json!({
        "name": "Test Circuit",
        "control_points": [
            {"x": 0.0, "y": 0.0, "elevation": 0.0, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0},
            {"x": 0.0, "y": 100.0, "elevation": 0.0, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0},
            {"x": 100.0, "y": 150.0, "elevation": 1.0, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0},
            {"x": 200.0, "y": 100.0, "elevation": 1.0, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0},
            {"x": 200.0, "y": 0.0, "elevation": 0.5, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0},
            {"x": 150.0, "y": -80.0, "elevation": 0.0, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0},
            {"x": 60.0, "y": -100.0, "elevation": 0.0, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0},
            {"x": 10.0, "y": -50.0, "elevation": 0.0, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0}
        ],
        "sector_splits_m": [200.0, 420.0],
        "drs_zones": [
            {"detection_s_m": 500.0, "activation_start_s_m": 10.0, "activation_end_s_m": 90.0}
        ],
        "pit_lane": {
            "pit_entry_s_m": 520.0,
            "pit_exit_s_m": 80.0,
            "pit_speed_limit_mps": 22.0,
            "pit_lane_points": [
                {"x": 10.0, "y": -40.0, "elevation": 0.0},
                {"x": 10.0, "y": 80.0, "elevation": 0.0}
            ]
        }
    });

    // < 8 control points.
    let mut less_cp = base_json.clone();
    less_cp["control_points"].as_array_mut().unwrap().pop();
    assert!(matches!(
        load_track_from_str(&less_cp.to_string()),
        Err(SimError::InvalidTrack(_))
    ));

    // width_left = 0.0, width_right = -2.5.
    let mut bad_w = base_json.clone();
    bad_w["control_points"][0]["width_left"] = serde_json::json!(0.0);
    bad_w["control_points"][1]["width_right"] = serde_json::json!(-2.5);
    assert!(matches!(
        load_track_from_str(&bad_w.to_string()),
        Err(SimError::InvalidTrack(_))
    ));

    // barrier_offset < width.
    let mut bad_b = base_json.clone();
    bad_b["control_points"][0]["barrier_offset_left"] = serde_json::json!(3.0);
    assert!(matches!(
        load_track_from_str(&bad_b.to_string()),
        Err(SimError::InvalidTrack(_))
    ));

    // Unsorted / out-of-range sector splits.
    let mut bad_sec = base_json.clone();
    bad_sec["sector_splits_m"] = serde_json::json!([420.0, 200.0]);
    assert!(matches!(
        load_track_from_str(&bad_sec.to_string()),
        Err(SimError::InvalidTrack(_))
    ));
    let mut oob_sec = base_json.clone();
    oob_sec["sector_splits_m"] = serde_json::json!([200.0, 99999.0]);
    assert!(matches!(
        load_track_from_str(&oob_sec.to_string()),
        Err(SimError::InvalidTrack(_))
    ));

    // Finite huge coordinate must be rejected without OOM/panic.
    let mut huge_data: TrackData = serde_json::from_value(base_json).unwrap();
    huge_data.control_points[2].x = 1e12;
    assert!(matches!(
        Track::from_data(huge_data),
        Err(SimError::InvalidTrack(_))
    ));
}
