mod common;

use common::{load_monza_track, SimpleTestController};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sim_core::{
    CarAction, SimWorld, TCamColor, TelemetryFrame, TyreCompound, WeatherCondition,
    BLUE_FLAG_GAP_SEC, CARS_PER_TEAM, FIXED_DT, NUM_CARS, NUM_TEAMS, OBS_DIM, RAYCAST_ANGLES_DEG,
    RAYCAST_MAX_DIST_M,
};

#[test]
fn test_monza_geometry_and_metadata() {
    let track = load_monza_track();
    assert_eq!(track.name, "Autodromo Nazionale Monza");
    assert!(
        (5700.0..=5900.0).contains(&track.total_length),
        "unexpected Monza length: {}",
        track.total_length
    );
    assert!(track.lut_step_m() <= 2.0);
    assert_eq!(track.drs_zones.len(), 2);
    assert!(track.sector_splits_m[0] < track.sector_splits_m[1]);
    assert!(track.pit_lane.pit_lane_points.len() >= 2);
    assert!(!track.kerbs.is_empty());
    assert!(!track.gravel_traps.is_empty());

    assert_eq!(track.grid_slots.len(), NUM_CARS);
    assert_eq!(track.pit_lane.pit_boxes.len(), NUM_TEAMS);
    for (i, slot) in track.grid_slots.iter().enumerate() {
        assert_eq!(slot.position, (i + 1) as u8);
        assert!(slot.s_m > 5236.0 && slot.s_m < track.total_length);
        let sp = track.sample_at_s(slot.s_m);
        assert!(slot.lateral_offset_m - 1.0 >= -sp.width_left);
        assert!(slot.lateral_offset_m + 1.0 <= sp.width_right);
        if i > 0 {
            let prev = &track.grid_slots[i - 1];
            assert!((prev.s_m - slot.s_m - 8.0).abs() < 1e-3);
        }
    }
    for (t, pb) in track.pit_lane.pit_boxes.iter().enumerate() {
        assert_eq!(pb.team_id, t);
        if t > 0 {
            let prev = &track.pit_lane.pit_boxes[t - 1];
            let spacing = ((pb.x - prev.x).powi(2) + (pb.y - prev.y).powi(2)).sqrt();
            assert!(
                (spacing - 45.0).abs() < 1e-2,
                "uneven pit box spacing: {spacing}"
            );
        }
    }

    // Sample entire circuit and confirm finite orthonormal frames.
    let mut s = 0.0;
    while s < track.total_length {
        let sample = track.sample_at_s(s);
        assert!(sample.pos[0].is_finite() && sample.pos[1].is_finite());
        assert!(sample.curvature.is_finite() && sample.curvature.abs() < 0.1);
        let dot = sample.tangent[0] * sample.normal[0] + sample.tangent[1] * sample.normal[1];
        assert!(dot.abs() < 1e-4);
        let proj = track.project_point(
            sample.pos[0] + sample.normal[0] * 1.5,
            sample.pos[1] + sample.normal[1] * 1.5,
            Some(s),
        );
        assert!((proj.lateral_offset - 1.5).abs() < 0.25);
        s += 10.0;
    }
}

#[test]
fn test_bit_exact_determinism() {
    let track = load_monza_track();
    let controller = SimpleTestController::new();

    let mut w1 = SimWorld::new(track.clone(), 2026);
    let mut w2 = SimWorld::new(track.clone(), 2026);
    let mut w_other = SimWorld::new(track, 9999);

    let mut last1 = None;
    let mut last2 = None;
    for _ in 0..1800 {
        let a1 = controller.compute_actions(&w1);
        let a2 = controller.compute_actions(&w2);
        let ao = controller.compute_actions(&w_other);
        last1 = Some(w1.step(&a1));
        last2 = Some(w2.step(&a2));
        w_other.step(&ao);
    }

    let h1 = w1.state_hash();
    let h2 = w2.state_hash();
    let h_other = w_other.state_hash();
    println!(
        "determinism_proof: seed=2026 run1={h1:#018x} run2={h2:#018x} other_seed={h_other:#018x}"
    );
    assert_eq!(h1, h2);
    assert_ne!(h1, h_other);

    let j1 = serde_json::to_string(&last1.unwrap()).unwrap();
    let j2 = serde_json::to_string(&last2.unwrap()).unwrap();
    assert_eq!(j1, j2);
}

#[test]
fn test_20_car_monza_soak_and_observations() {
    let track = load_monza_track();
    let controller = SimpleTestController::new();
    let mut world = SimWorld::new(track, 1337);

    let mut max_speed = 0.0_f32;
    let mut max_lap = 1_u16;
    let mut final_frame = None;
    // 13,500 ticks = 225s (~2.5 laps of Monza)
    for tick in 0..13_500 {
        let actions = controller.compute_actions(&world);
        let frame = world.step(&actions);

        for c in &frame.cars {
            assert!(c.speed_mps.is_finite() && c.speed_mps >= 0.0);
            assert!(c.s_distance.is_finite() && c.lateral_offset.is_finite());
            assert!(c.slip_angle_rad.is_finite() && c.tyre_temp_c.is_finite());
            assert!((0.0..=1.0).contains(&c.tyre_wear));
            assert!(c.fuel_kg.is_finite() && (0.0..=110.0).contains(&c.fuel_kg));
            assert!(c.world_pos_xyz.iter().all(|v| v.is_finite()));
            assert!(c.world_yaw_rad.is_finite());
            max_speed = max_speed.max(c.speed_mps);
            max_lap = max_lap.max(c.lap);
        }

        if tick % 120 == 0 {
            let obs_all = world.observe_all();
            for obs in &obs_all {
                assert!(
                    obs.is_valid(),
                    "invalid observation at tick {tick}: {:?}",
                    obs.values
                );
            }
        }
        final_frame = Some(frame);
    }

    let final_frame = final_frame.unwrap();
    let avg_fuel: f32 = final_frame.cars.iter().map(|c| c.fuel_kg).sum::<f32>() / NUM_CARS as f32;
    let avg_life: f32 = final_frame.cars.iter().map(|c| c.tyre_wear).sum::<f32>() / NUM_CARS as f32;

    assert!(
        max_speed > 75.0,
        "expected realistic Monza speed, got {max_speed:.2} m/s"
    );
    assert!(
        max_lap >= 2,
        "expected at least 2 laps completed, got max lap {max_lap}"
    );
    assert!(
        avg_fuel < 99.0,
        "expected fuel consumption, avg fuel = {avg_fuel:.2}"
    );
    assert!(
        avg_life < 0.995,
        "expected tyre wear progression, avg life = {avg_life:.4}"
    );
}

#[test]
fn test_observation_rigid_transform_invariance() {
    let base_track = load_monza_track();
    let xform_track = base_track.transformed([4250.0, -3100.0], 1.17);
    let controller = SimpleTestController::new();

    let mut w_base = SimWorld::new(base_track, 777);
    let mut w_xform = SimWorld::new(xform_track, 777);

    // Feed identical action sequences derived from the base world to isolate coordinate invariance.
    for _ in 0..300 {
        let actions = controller.compute_actions(&w_base);
        w_base.step(&actions);
        w_xform.step(&actions);
    }

    let obs_base = w_base.observe_all();
    let obs_xform = w_xform.observe_all();

    let mut max_non_ray_diff = 0.0_f32;
    let mut max_ray_diff = 0.0_f32;
    let mut grazing_exceptions = 0_usize;
    let base_cars = w_base.cars();

    for car_idx in 0..NUM_CARS {
        for feat_idx in 0..OBS_DIM {
            let vb = obs_base[car_idx].values[feat_idx];
            let vx = obs_xform[car_idx].values[feat_idx];
            let diff = (vb - vx).abs();

            if feat_idx >= RAYCAST_ANGLES_DEG.len() {
                max_non_ray_diff = max_non_ray_diff.max(diff);
                assert!(
                    diff < 5e-3,
                    "non-raycast observation diverged: car={car_idx} feat={feat_idx} base={vb} xform={vx} diff={diff}"
                );
                continue;
            }

            if diff >= 5e-3 {
                let origin = base_cars[car_idx].vehicle.pos;
                let angle =
                    base_cars[car_idx].vehicle.yaw + RAYCAST_ANGLES_DEG[feat_idx].to_radians();
                let (sin_a, cos_a) = angle.sin_cos();
                let dir = [cos_a, sin_a];
                let is_grazing = base_cars.iter().enumerate().any(|(j, other)| {
                    if j == car_idx {
                        return false;
                    }
                    let ocx = other.vehicle.pos[0] - origin[0];
                    let ocy = other.vehicle.pos[1] - origin[1];
                    let proj = ocx * dir[0] + ocy * dir[1];
                    if proj <= 0.0 || proj >= RAYCAST_MAX_DIST_M {
                        return false;
                    }
                    let perp = ((ocx * ocx + ocy * ocy) - proj * proj).max(0.0).sqrt();
                    (perp - 1.8).abs() < 0.05
                });
                if is_grazing {
                    grazing_exceptions += 1;
                } else {
                    panic!(
                        "non-grazing raycast diverged under rigid world transform: car={car_idx} feat={feat_idx} base={vb} xform={vx} diff={diff}"
                    );
                }
            } else {
                max_ray_diff = max_ray_diff.max(diff);
            }
        }
    }
    assert!(
        grazing_exceptions <= 2,
        "too many grazing raycast exceptions ({grazing_exceptions}), possible coordinate leak"
    );
    let _ = (max_non_ray_diff, max_ray_diff);
}

#[test]
fn test_drs_rules_and_wet_disable() {
    let track = load_monza_track();
    let mut world = SimWorld::new(track.clone(), 55);
    let idle = [CarAction::default(); NUM_CARS];

    // Lap 1 dry: DRS must stay globally disabled.
    let f1 = world.step(&idle);
    assert!(!f1.race_control.drs_globally_enabled);

    // Advance leader to lap 3 and position cars 0 & 1 before zone 0 detection point (4980 m).
    let det_s = track.drs_zones[0].detection_s_m;
    let pre_s = det_s - 4.0;
    let p0 = track.sample_at_s(pre_s + 2.5);
    let p1 = track.sample_at_s(pre_s - 2.5);

    {
        let cars = world.cars_mut();
        cars[0].lap = 3;
        cars[0].vehicle.pos = p0.pos;
        cars[0].vehicle.yaw = p0.tangent[1].atan2(p0.tangent[0]);
        cars[0].vehicle.vel = [p0.tangent[0] * 60.0, p0.tangent[1] * 60.0];
        cars[0].vehicle.speed_mps = 60.0;
        cars[0].projection = track.project_point(p0.pos[0], p0.pos[1], Some(pre_s));
        cars[0].total_distance_m = 2.0 * track.total_length + pre_s + 2.5;

        cars[1].lap = 3;
        cars[1].vehicle.pos = p1.pos;
        cars[1].vehicle.yaw = p1.tangent[1].atan2(p1.tangent[0]);
        cars[1].vehicle.vel = [p1.tangent[0] * 60.0, p1.tangent[1] * 60.0];
        cars[1].vehicle.speed_mps = 60.0;
        cars[1].projection = track.project_point(p1.pos[0], p1.pos[1], Some(pre_s));
        cars[1].total_distance_m = 2.0 * track.total_length + pre_s - 2.5;
    }

    let mut throttle_all = [CarAction::default(); NUM_CARS];
    throttle_all[0].throttle = 1.0;
    throttle_all[1].throttle = 1.0;
    for _ in 0..12 {
        world.step(&throttle_all);
    }
    assert!(world.cars()[1].drs_qualified_zone == Some(0));

    // Place car 1 inside DRS activation zone 0 and request DRS.
    let act_s = track.drs_zones[0].activation_start_s_m + 30.0;
    let sa = track.sample_at_s(act_s);
    {
        let c1 = &mut world.cars_mut()[1];
        c1.vehicle.pos = sa.pos;
        c1.vehicle.yaw = sa.tangent[1].atan2(sa.tangent[0]);
        c1.vehicle.vel = [sa.tangent[0] * 70.0, sa.tangent[1] * 70.0];
        c1.vehicle.speed_mps = 70.0;
        c1.projection = track.project_point(sa.pos[0], sa.pos[1], Some(act_s));
    }
    throttle_all[1].drs_request = true;
    world.step(&throttle_all);
    let dry_frame = world.step(&throttle_all);
    assert!(dry_frame.race_control.drs_globally_enabled);
    assert!(dry_frame.cars[1].drs_available);
    assert!(dry_frame.cars[1].drs_active);

    // Rain disables DRS globally.
    world
        .weather_mut()
        .force_condition(WeatherCondition::HeavyRain, 0.85);
    let wet_frame = world.step(&throttle_all);
    assert!(wet_frame.race_control.wet_race_declared);
    assert!(!wet_frame.race_control.drs_globally_enabled);
    assert!(!wet_frame.cars[1].drs_active);
}

#[test]
fn test_track_limits_penalties() {
    let track = load_monza_track();
    let mut world = SimWorld::new(track.clone(), 123);
    let idle = [CarAction::default(); NUM_CARS];

    let sample = track.sample_at_s(200.0);
    let on_track = sample.pos;
    let off_track = [
        sample.pos[0] + sample.normal[0] * (sample.width_right + 2.5),
        sample.pos[1] + sample.normal[1] * (sample.width_right + 2.5),
    ];

    for excursion in 1..=5_u8 {
        world.cars_mut()[0].vehicle.pos = off_track;
        world.cars_mut()[0].vehicle.vel = [0.0, 0.0];
        world.cars_mut()[0].projection =
            track.project_point(off_track[0], off_track[1], Some(200.0));
        let frame_off = world.step(&idle);
        assert_eq!(frame_off.cars[0].track_limits_warnings, excursion);

        let expected_penalty = if excursion >= 4 {
            (excursion - 3) as f32 * 5.0
        } else {
            0.0
        };
        assert!((frame_off.cars[0].penalty_sec - expected_penalty).abs() < 1e-4);

        world.cars_mut()[0].vehicle.pos = on_track;
        world.cars_mut()[0].vehicle.vel = [0.0, 0.0];
        world.cars_mut()[0].projection = track.project_point(on_track[0], on_track[1], Some(200.0));
        world.step(&idle);
    }
}

#[test]
fn test_tyre_and_telemetry_json_roundtrip() {
    let track = load_monza_track();
    let mut world = SimWorld::new(track, 99);
    world.set_car_compound(0, TyreCompound::Soft).unwrap();
    world
        .set_car_compound(1, TyreCompound::Intermediate)
        .unwrap();
    world.set_car_compound(2, TyreCompound::FullWet).unwrap();

    let mut actions = [CarAction::default(); NUM_CARS];
    actions[0].throttle = 1.0;
    let frame = world.step(&actions);
    assert!((frame.race_time_sec - FIXED_DT as f64).abs() < 1e-9);

    let json = serde_json::to_string(&frame).unwrap();
    let decoded: TelemetryFrame = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.tick, frame.tick);
    assert_eq!(decoded.cars.len(), NUM_CARS);
    assert_eq!(decoded.cars[0].tyre_compound, TyreCompound::Soft);
    assert_eq!(decoded.cars[1].tyre_compound, TyreCompound::Intermediate);
    assert_eq!(decoded.cars[2].tyre_compound, TyreCompound::FullWet);
}

#[test]
fn test_20_car_monza_20_lap_multi_seed_soak_and_drying_line() {
    let track = load_monza_track();
    let controller = SimpleTestController::new();
    let seeds = [101_u64, 202, 303, 404, 505];
    // Release runs full 5 seeds x ~5+ leader laps (>= 20 completed laps total, >= 300 car-laps).
    let ticks_per_seed = if cfg!(not(debug_assertions)) {
        36_000_u32
    } else {
        2_400_u32
    };

    let mut total_leader_laps_completed = 0_u32;
    let mut total_car_laps_completed = 0_u32;
    let mut global_max_speed = 0.0_f32;
    let mut rain_peak_wetness = 0.0_f32;
    let mut post_rain_min_drying = 1.0_f32;
    let mut post_rain_max_drying = 0.0_f32;

    for &seed in &seeds {
        let mut world = SimWorld::new(track.clone(), seed);
        // Use Hard compounds for long multi-lap soak without pit stops so grip stays realistic.
        for car_idx in 0..NUM_CARS {
            let compound = if seed == 303 {
                TyreCompound::Intermediate
            } else {
                TyreCompound::Hard
            };
            world.set_car_compound(car_idx, compound).unwrap();
        }

        let mut max_speed_seed = 0.0_f32;
        let mut final_frame = None;
        for tick in 0..ticks_per_seed {
            // Seed 303 explicitly exercises Clear -> HeavyRain -> Clear transition for drying line
            // with simulated pit-window compound swaps (Medium -> Intermediate -> Medium).
            if seed == 303 {
                if tick == 0 {
                    world
                        .weather_mut()
                        .force_condition(WeatherCondition::Clear, 0.0);
                    for car_idx in 0..NUM_CARS {
                        world
                            .set_car_compound(car_idx, TyreCompound::Medium)
                            .unwrap();
                    }
                } else if tick == 1_200 {
                    world
                        .weather_mut()
                        .force_condition(WeatherCondition::HeavyRain, 0.45);
                    for car_idx in 0..NUM_CARS {
                        world
                            .set_car_compound(car_idx, TyreCompound::Intermediate)
                            .unwrap();
                    }
                } else if tick == 3_600 {
                    let cur_w = world.weather().track_wetness;
                    world
                        .weather_mut()
                        .force_condition(WeatherCondition::Clear, cur_w);
                    post_rain_min_drying = world.weather().drying_line_dryness;
                } else if tick > 3_600
                    && world.weather().track_wetness < 0.25
                    && world.cars()[0].vehicle.tyres.compound != TyreCompound::Medium
                {
                    for car_idx in 0..NUM_CARS {
                        world
                            .set_car_compound(car_idx, TyreCompound::Medium)
                            .unwrap();
                    }
                }
            }

            // Simulate a pit-stop tyre refresh every 12,000 ticks (~2 laps) so cars stay off the tyre cliff.
            if tick > 0 && tick.is_multiple_of(12_000) {
                let target_compound = if world.weather().track_wetness > 0.35 {
                    TyreCompound::Intermediate
                } else {
                    TyreCompound::Hard
                };
                for car_idx in 0..NUM_CARS {
                    world.set_car_compound(car_idx, target_compound).unwrap();
                }
            }

            let actions = controller.compute_actions(&world);
            let frame = world.step(&actions);

            if seed == 303 {
                rain_peak_wetness = rain_peak_wetness.max(frame.weather.track_wetness);
                if tick >= 3_600 {
                    post_rain_max_drying =
                        post_rain_max_drying.max(frame.weather.drying_line_factor);
                }
            }

            for c in &frame.cars {
                assert!(c.speed_mps.is_finite() && c.speed_mps >= 0.0 && c.speed_mps <= 130.0);
                assert!(c.s_distance.is_finite() && c.lateral_offset.is_finite());
                assert!(c.slip_angle_rad.is_finite() && c.tyre_temp_c.is_finite());
                assert!((0.0..=1.0).contains(&c.tyre_wear));
                assert!(c.fuel_kg.is_finite() && (0.0..=110.0).contains(&c.fuel_kg));
                assert!(c.world_pos_xyz.iter().all(|v| v.is_finite()));
                assert!(c.world_yaw_rad.is_finite());
                max_speed_seed = max_speed_seed.max(c.speed_mps);
            }

            if tick % 300 == 0 {
                for obs in world.observe_all() {
                    assert!(
                        obs.is_valid(),
                        "invalid observation seed={seed} tick={tick}: {:?}",
                        obs.values
                    );
                }
            }
            final_frame = Some(frame);
        }

        let ff = final_frame.unwrap();
        let leader_done = ff
            .cars
            .iter()
            .map(|c| c.lap.saturating_sub(1) as u32)
            .max()
            .unwrap_or(0);
        let car_done: u32 = ff.cars.iter().map(|c| c.lap.saturating_sub(1) as u32).sum();
        total_leader_laps_completed += leader_done;
        total_car_laps_completed += car_done;
        global_max_speed = global_max_speed.max(max_speed_seed);
        println!(
            "soak_seed={seed}: ticks={ticks_per_seed} leader_laps_done={leader_done} car_laps_done={car_done} max_speed={max_speed_seed:.2} m/s final_wetness={:.3} final_drying={:.3}",
            ff.weather.track_wetness, ff.weather.drying_line_factor
        );
    }

    if cfg!(not(debug_assertions)) {
        assert!(
            total_leader_laps_completed >= 20,
            "expected >= 20 completed leader laps across 5 seeds, got {total_leader_laps_completed}"
        );
        assert!(
            rain_peak_wetness > 0.35,
            "expected Clear->HeavyRain transition to raise wetness > 0.35, got {rain_peak_wetness:.3}"
        );
        assert!(
            post_rain_max_drying > post_rain_min_drying + 0.15,
            "expected drying line recovery after rain: min={post_rain_min_drying:.3} max={post_rain_max_drying:.3}"
        );
    }
    println!(
        "soak_summary: total_leader_laps={total_leader_laps_completed} total_car_laps={total_car_laps_completed} max_speed={global_max_speed:.2} m/s rain_peak_wetness={rain_peak_wetness:.3} drying_line={post_rain_min_drying:.3}->{post_rain_max_drying:.3}"
    );
}

#[test]
fn test_extreme_random_fuzz_inputs() {
    let track = load_monza_track();
    let mut world = SimWorld::new(track.clone(), 0xF022_5EED);
    let mut rng = ChaCha8Rng::seed_from_u64(0xCAFE_BABE);
    let ticks = 5_000_u32;

    for tick in 0..ticks {
        let actions: [CarAction; NUM_CARS] = std::array::from_fn(|i| {
            let mode = rng.gen_range(0..8_u8);
            match mode {
                0 => CarAction {
                    throttle: f32::NAN,
                    brake: f32::INFINITY,
                    steer: f32::NEG_INFINITY,
                    drs_request: true,
                },
                1 => CarAction {
                    throttle: -999.0,
                    brake: 999.0,
                    steer: if (tick + i as u32).is_multiple_of(2) {
                        999.0
                    } else {
                        -999.0
                    },
                    drs_request: true,
                },
                2 => CarAction {
                    throttle: 1.0,
                    brake: 1.0,
                    steer: if tick.is_multiple_of(2) { 1.0 } else { -1.0 },
                    drs_request: true,
                },
                _ => CarAction {
                    throttle: rng.gen_range(-0.2..1.2),
                    brake: rng.gen_range(-0.2..1.2),
                    steer: rng.gen_range(-1.5..1.5),
                    drs_request: rng.gen_bool(0.5),
                },
            }
        });

        let frame = world.step(&actions);
        for c in &frame.cars {
            let s_now = track.sample_at_s(c.s_distance);
            assert!(c.speed_mps.is_finite() && c.speed_mps >= 0.0 && c.speed_mps <= 130.0);
            assert!(c.s_distance.is_finite() && c.lateral_offset.is_finite());
            assert!(c.slip_angle_rad.is_finite() && c.world_yaw_rad.is_finite());
            assert!(c.world_pos_xyz.iter().all(|v| v.is_finite()));
            assert!(
                c.lateral_offset >= -s_now.barrier_left - 1e-2
                    && c.lateral_offset <= s_now.barrier_right + 1e-2,
                "fuzz barrier tunnel tick={tick} car={} lat={}",
                c.car_id,
                c.lateral_offset
            );
        }
        if tick % 50 == 0 {
            for obs in world.observe_all() {
                assert!(
                    obs.is_valid(),
                    "fuzz invalid obs at tick {tick}: {:?}",
                    obs.values
                );
            }
        }
    }
    println!("fuzz_summary: {ticks} ticks x {NUM_CARS} cars completed with 0 panics, 0 NaN/Inf, 0 barrier tunnels");
}

#[test]
fn test_20_car_10_team_identity_and_standings() {
    assert_eq!(NUM_CARS, 20);
    assert_eq!(NUM_TEAMS, 10);
    assert_eq!(CARS_PER_TEAM, 2);

    let track = load_monza_track();
    let mut world = SimWorld::new(track, 2026);
    let mut seen_numbers = [false; 256];

    for car in world.cars() {
        assert!(car.car_id < NUM_CARS);
        assert!(car.team_id < NUM_TEAMS);
        assert_ne!(car.teammate_car_id, car.car_id);
        let mate = &world.cars()[car.teammate_car_id];
        assert_eq!(mate.teammate_car_id, car.car_id);
        assert_eq!(mate.team_id, car.team_id);
        assert_ne!(mate.tcam_color, car.tcam_color);
        assert!(
            !seen_numbers[car.car_number as usize],
            "duplicate car_number {}",
            car.car_number
        );
        seen_numbers[car.car_number as usize] = true;
    }

    for team_id in 0..NUM_TEAMS {
        let c0 = &world.cars()[team_id * CARS_PER_TEAM];
        let c1 = &world.cars()[team_id * CARS_PER_TEAM + 1];
        assert_eq!(c0.tcam_color, TCamColor::Primary);
        assert_eq!(c1.tcam_color, TCamColor::Secondary);
    }

    let idle = [CarAction::default(); NUM_CARS];
    let frame = world.step(&idle);
    assert_eq!(frame.cars.len(), NUM_CARS);
    assert_eq!(frame.pit_boxes.len(), NUM_TEAMS);

    let mut positions = [false; NUM_CARS];
    for c in &frame.cars {
        assert!((1..=NUM_CARS as u8).contains(&c.position));
        positions[c.position as usize - 1] = true;
        if c.position == 1 {
            assert_eq!(c.gap_to_leader_sec, 0.0);
            assert_eq!(c.interval_ahead_sec, 0.0);
        } else {
            assert!(c.gap_to_leader_sec >= 0.0 && c.gap_to_leader_sec.is_finite());
            assert!(c.interval_ahead_sec >= 0.0 && c.interval_ahead_sec.is_finite());
        }
    }
    assert!(positions.iter().all(|&p| p));
}

#[test]
fn test_pre_start_grid_crossing_no_false_lap() {
    let track = load_monza_track();
    let mut world = SimWorld::new(track, 321);

    for car in world.cars() {
        assert!(
            !car.crossed_start_line,
            "car {} should start pre-start",
            car.car_id
        );
        assert_eq!(car.lap, 1);
    }
    assert!(world.cars()[18].projection.s > 5600.0);
    assert!(world.cars()[19].projection.s > 5600.0);

    let mut full_throttle = [CarAction::default(); NUM_CARS];
    for a in &mut full_throttle {
        a.throttle = 1.0;
    }

    let mut p19_crossed = false;
    let mut p20_crossed = false;
    for _ in 0..600 {
        let frame = world.step(&full_throttle);
        if world.cars()[18].crossed_start_line {
            p19_crossed = true;
        }
        if world.cars()[19].crossed_start_line {
            p20_crossed = true;
        }
        for c in &frame.cars {
            assert_eq!(
                c.lap, 1,
                "false lap increment on start crossing for car {}",
                c.car_id
            );
        }
        if p19_crossed && p20_crossed {
            break;
        }
    }
    assert!(
        p19_crossed && p20_crossed,
        "P19/P20 did not cross S/F within 10s"
    );
}

#[test]
fn test_pit_boxes_and_double_stack_state() {
    let track = load_monza_track();
    let mut world = SimWorld::new(track, 654);
    let idle = [CarAction::default(); NUM_CARS];

    let team = 3_usize;
    let c0 = team * CARS_PER_TEAM;
    let c1 = c0 + 1;

    world.set_car_in_pit(c0, true).unwrap();
    let f1 = world.step(&idle);
    assert_eq!(f1.pit_boxes[team].occupied_by_car_id, Some(c0));
    assert!(!f1.cars[c0].is_teammate_in_pit);
    assert!(f1.cars[c1].is_teammate_in_pit);
    assert!(!f1.is_double_stack_active(team));
    assert!(f1.is_pit_box_occupied_by_teammate(c1));

    // Teammate enters pit behind car 0 -> double-stack active, box stays occupied by car 0.
    world.set_car_in_pit(c1, true).unwrap();
    let f2 = world.step(&idle);
    assert_eq!(f2.pit_boxes[team].occupied_by_car_id, Some(c0));
    assert!(f2.cars[c0].is_teammate_in_pit);
    assert!(f2.cars[c1].is_teammate_in_pit);
    assert!(f2.is_double_stack_active(team));
    assert!(f2.is_pit_box_occupied_by_teammate(c1));

    // Car 0 exits -> ownership hands off cleanly to car 1.
    world.set_car_in_pit(c0, false).unwrap();
    let f3 = world.step(&idle);
    assert_eq!(f3.pit_boxes[team].occupied_by_car_id, Some(c1));
    assert!(f3.cars[c0].is_teammate_in_pit);
    assert!(!f3.cars[c1].is_teammate_in_pit);
    assert!(!f3.is_double_stack_active(team));
}

#[test]
fn test_blue_flag_backmarker_rules() {
    let track = load_monza_track();
    let mut world = SimWorld::new(track.clone(), 888);
    let idle = [CarAction::default(); NUM_CARS];

    let place = |world: &mut SimWorld, idx: usize, s: f32, speed: f32, total_dist: f32| {
        let sp = track.sample_at_s(s);
        let c = &mut world.cars_mut()[idx];
        c.vehicle.pos = sp.pos;
        c.vehicle.yaw = sp.tangent[1].atan2(sp.tangent[0]);
        c.vehicle.vel = [sp.tangent[0] * speed, sp.tangent[1] * speed];
        c.vehicle.speed_mps = speed;
        c.projection = track.project_point(sp.pos[0], sp.pos[1], Some(s));
        c.total_distance_m = total_dist;
    };

    // Lead car 0 on lap 2 is 50 m behind backmarker car 19 on lap 1 at 70 m/s (~0.71 s <= 1.2 s).
    place(&mut world, 0, 150.0, 70.0, track.total_length + 150.0);
    place(&mut world, 19, 200.0, 50.0, 200.0);
    let f_near = world.step(&idle);
    const {
        assert!(BLUE_FLAG_GAP_SEC > 1.0);
    };
    assert!(f_near.cars[19].blue_flag_active);
    assert!(!f_near.cars[0].blue_flag_active);

    // Same lapped pair but 120 m apart at 70 m/s (~1.71 s > 1.2 s) -> blue flag off.
    place(&mut world, 0, 80.0, 70.0, track.total_length + 80.0);
    place(&mut world, 19, 200.0, 50.0, 200.0);
    let f_far = world.step(&idle);
    assert!(!f_far.cars[19].blue_flag_active);

    // Same-lap battle at 40 m gap -> blue flag must stay off.
    place(&mut world, 0, 160.0, 70.0, 160.0);
    place(&mut world, 19, 200.0, 68.0, 200.0);
    let f_same_lap = world.step(&idle);
    assert!(!f_same_lap.cars[19].blue_flag_active);

    // Lead car already ahead of backmarker -> blue flag off.
    place(&mut world, 0, 220.0, 70.0, track.total_length + 220.0);
    place(&mut world, 19, 200.0, 50.0, 200.0);
    let f_passed = world.step(&idle);
    assert!(!f_passed.cars[19].blue_flag_active);
}

#[test]
fn test_190_pair_collision_tail_of_grid() {
    let track = load_monza_track();
    let mut world = SimWorld::new(track.clone(), 909);
    let sp = track.sample_at_s(250.0);
    let yaw = sp.tangent[1].atan2(sp.tangent[0]);

    for (idx, lat) in [(18_usize, -1.1_f32), (19_usize, 1.1_f32)] {
        let pos = [
            sp.pos[0] + sp.normal[0] * lat,
            sp.pos[1] + sp.normal[1] * lat,
        ];
        let c = &mut world.cars_mut()[idx];
        c.vehicle.pos = pos;
        c.vehicle.yaw = yaw;
        c.vehicle.vel = [sp.tangent[0] * 75.0, sp.tangent[1] * 75.0];
        c.vehicle.speed_mps = 75.0;
        c.projection = track.project_point(pos[0], pos[1], Some(250.0));
    }

    let mut actions = [CarAction::default(); NUM_CARS];
    actions[18] = CarAction {
        throttle: 1.0,
        brake: 0.0,
        steer: -0.35,
        drs_request: false,
    };
    actions[19] = CarAction {
        throttle: 1.0,
        brake: 0.0,
        steer: 0.35,
        drs_request: false,
    };

    let mut min_dist = f32::INFINITY;
    for _ in 0..40 {
        let frame = world.step(&actions);
        let p0 = world.cars()[18].vehicle.pos;
        let p1 = world.cars()[19].vehicle.pos;
        let d = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2)).sqrt();
        min_dist = min_dist.min(d);
        assert!(frame.cars[18].speed_mps.is_finite());
        assert!(frame.cars[19].speed_mps.is_finite());
    }
    assert!(
        min_dist < 2.2,
        "tail cars 18 & 19 never collided: min_dist={min_dist}"
    );
}

#[test]
fn test_sprint16_multi_lap_multi_weather_soak_and_determinism() {
    use sim_core::{
        Difficulty, GameMode, LapPreset, PreRaceStrategy, RosterManager, SessionConfig,
        TacticalDirective, WeatherConfig, WeatherPreset, MAX_TYRE_TEMP_C, MIN_TYRE_TEMP_C,
    };

    let track = load_monza_track();
    let controller = SimpleTestController::new();
    let roster = RosterManager::default_f1_roster()
        .resolve_grid(Some(0), None)
        .expect("resolve default roster");

    let scenarios: [(LapPreset, WeatherConfig, u64); 7] = [
        (
            LapPreset::Laps5,
            WeatherConfig::QuickRace {
                preset: WeatherPreset::Rain,
                dynamic_weather: false,
            },
            1101,
        ),
        (
            LapPreset::Laps5,
            WeatherConfig::QuickRace {
                preset: WeatherPreset::Hot,
                dynamic_weather: true,
            },
            1102,
        ),
        (
            LapPreset::Laps10,
            WeatherConfig::QuickRace {
                preset: WeatherPreset::Normal,
                dynamic_weather: true,
            },
            1103,
        ),
        (
            LapPreset::Laps10,
            WeatherConfig::QuickRace {
                preset: WeatherPreset::Cold,
                dynamic_weather: false,
            },
            1104,
        ),
        (LapPreset::Full, WeatherConfig::CareerAuto, 1105),
        (LapPreset::Laps10, WeatherConfig::CareerAuto, 1106),
        (LapPreset::Laps5, WeatherConfig::CareerAuto, 1107),
    ];

    for (lap_preset, weather_config, seed) in scenarios {
        let starting_tyre = match weather_config {
            WeatherConfig::QuickRace {
                preset: WeatherPreset::Rain,
                ..
            } => TyreCompound::Intermediate,
            WeatherConfig::QuickRace {
                preset: WeatherPreset::Hot,
                ..
            } => TyreCompound::Hard,
            _ => TyreCompound::Medium,
        };
        let cfg = SessionConfig {
            game_mode: if matches!(weather_config, WeatherConfig::CareerAuto) {
                GameMode::Career
            } else {
                GameMode::QuickRace
            },
            difficulty: Difficulty::Hard,
            lap_preset,
            weather_config,
            player_car_id: 0,
            race_seed: seed,
            strategies: [PreRaceStrategy {
                starting_tyre,
                directive: TacticalDirective::Auto,
            }; NUM_CARS],
        };

        let mut w1 =
            SimWorld::from_session_config(track.clone(), cfg.clone(), &roster).expect("world 1");
        let mut w2 = SimWorld::from_session_config(track.clone(), cfg, &roster).expect("world 2");

        let mut last_f1 = None;
        let mut last_f2 = None;
        for tick in 0..1800_u32 {
            let a1 = controller.compute_actions(&w1);
            let a2 = controller.compute_actions(&w2);
            let f1 = w1.step(&a1);
            let f2 = w2.step(&a2);
            for c in &f1.cars {
                assert!(c.speed_mps.is_finite() && c.speed_mps >= 0.0 && c.speed_mps <= 130.0);
                assert!(
                    c.tyre_temp_c.is_finite()
                        && (MIN_TYRE_TEMP_C..=MAX_TYRE_TEMP_C).contains(&c.tyre_temp_c)
                );
                assert!(c.tyre_wear.is_finite() && (0.0..=1.0).contains(&c.tyre_wear));
            }
            if tick % 180 == 0 {
                for obs in w1.observe_all() {
                    assert!(obs.is_valid());
                }
            }
            last_f1 = Some(f1);
            last_f2 = Some(f2);
        }

        let h1 = w1.state_hash();
        let h2 = w2.state_hash();
        assert_eq!(h1, h2, "state_hash mismatch on seed={seed}");
        assert_eq!(
            serde_json::to_string(&last_f1.unwrap()).unwrap(),
            serde_json::to_string(&last_f2.unwrap()).unwrap(),
            "TelemetryFrame JSON mismatch on seed={seed}"
        );
        println!(
            "sprint16_soak_ok: preset={lap_preset:?} weather={weather_config:?} seed={seed} hash={h1:#018x}"
        );
    }
}
