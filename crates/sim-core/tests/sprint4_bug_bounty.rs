use std::path::Path;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use sim_core::{
    compute_aero_full, compute_air_density_rel, contact_torque_delta_omega, evaluate_car_hazards,
    load_track_from_path, wheel_launch_delta_vy, CarAction, CrashTelemetrySnapshot, DamageEvent,
    FixedBuf, HazardCooldownRing, HazardKind, ImpactSurface, ImpactTelemetry,
    LegalStrategyValidator, ModularPartSlot, PlannedStop, ProceduralTrackGenerator,
    RadioTriggerBuffer, RuleShield, RuleShieldState, ShieldContext, SimWorld, StintPlan,
    StrategyValidationError, StructuralDamageState, TacticalDirective, TeamRadioTrigger, TrackFlag,
    TrackHazard, TrackValidator, TyreCompound, MAX_DAMAGE_EVENTS_PER_TICK, MAX_TRACK_HAZARDS,
    NUM_CARS,
};

fn assets_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .join("assets")
}

fn load_slug(slug: &str) -> sim_core::Track {
    load_track_from_path(&assets_root().join(format!("tracks/{slug}.json"))).expect(slug)
}

#[test]
fn audit1_size_guards_and_multi_track_replay_determinism() {
    // Compile-time size guards
    const _: () = {
        assert!(std::mem::size_of::<TeamRadioTrigger>() == 40);
        assert!(std::mem::size_of::<RadioTriggerBuffer>() == 328);
        assert!(std::mem::size_of::<CrashTelemetrySnapshot>() < 8192);
    };
    assert_eq!(std::mem::size_of::<TeamRadioTrigger>(), 40);
    assert_eq!(std::mem::size_of::<RadioTriggerBuffer>(), 328);
    assert!(std::mem::size_of::<CrashTelemetrySnapshot>() < 8192);

    // State hash MUST detect Sprint 4 hazard/damage divergence (FIX #1).
    let w_a = SimWorld::new(load_slug("monza"), 4242);
    let mut w_b = SimWorld::new(load_slug("monza"), 4242);
    assert_eq!(w_a.state_hash(), w_b.state_hash());
    // Trigger a real barrier impact on w_b to spawn a TrackHazard + detach FrontWingMain.
    let s0 = w_b.cars_mut()[0].projection.s;
    let samp0 = load_slug("monza").sample_at_s(s0);
    w_b.cars_mut()[0].vehicle.pos = [
        samp0.pos[0] + samp0.normal[0] * (samp0.barrier_right - 0.96),
        samp0.pos[1] + samp0.normal[1] * (samp0.barrier_right - 0.96),
    ];
    w_b.cars_mut()[0].vehicle.vel = [samp0.normal[0] * 35.0, samp0.normal[1] * 35.0];
    let mut fb_tmp = w_b.snapshot_telemetry();
    w_b.step_into(&[CarAction::default(); NUM_CARS], &mut fb_tmp);
    assert!(
        !fb_tmp.crash.hazards.as_slice().is_empty(),
        "expected real barrier hit to spawn a TrackHazard"
    );
    // Align w_a's tick/cars/weather/rng to w_b by stepping once and copying car state via reset,
    // or directly compare ImpactTelemetry via reset_car_crash_state on w_a vs w_b after identical hits:
    let mut w_c = SimWorld::new(load_slug("monza"), 4242);
    let sc0 = w_c.cars_mut()[0].projection.s;
    let sampc = load_slug("monza").sample_at_s(sc0);
    w_c.cars_mut()[0].vehicle.pos = [
        sampc.pos[0] + sampc.normal[0] * (sampc.barrier_right - 0.96),
        sampc.pos[1] + sampc.normal[1] * (sampc.barrier_right - 0.96),
    ];
    w_c.cars_mut()[0].vehicle.vel = [sampc.normal[0] * 35.0, sampc.normal[1] * 35.0];
    let mut fc_tmp = w_c.snapshot_telemetry();
    w_c.step_into(&[CarAction::default(); NUM_CARS], &mut fc_tmp);
    w_c.reset_car_crash_state(0);
    assert_ne!(
        w_b.state_hash(),
        w_c.state_hash(),
        "state_hash() missed Sprint 4 ImpactTelemetry divergence!"
    );

    // Bit-exact replay determinism across monza, monaco, mexico, spa, and procedural seed 4242
    // with injected collisions, hazards, and Marshal FSM.
    let mut tracks = vec![
        ("monza", load_slug("monza")),
        ("monaco", load_slug("monaco")),
        ("mexico", load_slug("mexico")),
        ("spa", load_slug("spa")),
        (
            "proc_4242",
            ProceduralTrackGenerator::generate_track(4242).expect("proc track"),
        ),
    ];

    for (name, track) in tracks.drain(..) {
        let mut wa = SimWorld::new(track.clone(), 777001);
        let mut wb = SimWorld::new(track.clone(), 777001);
        // Inject close contact & barrier hit to exercise crash + hazard + Marshal FSM.
        for w in [&mut wa, &mut wb] {
            w.reset_car_on_track(0, 120.0, 0.0, 75.0, TyreCompound::Soft, 0.3, 95.0, 35.0)
                .expect("reset 0");
            w.reset_car_on_track(1, 123.5, 0.2, 40.0, TyreCompound::Soft, 0.3, 95.0, 35.0)
                .expect("reset 1");
            let samp = track.sample_at_s(160.0);
            w.reset_car_on_track(2, 160.0, 4.0, 65.0, TyreCompound::Soft, 0.3, 95.0, 35.0)
                .expect("reset 2");
            w.cars_mut()[2].vehicle.pos = [
                samp.pos[0] + samp.normal[0] * (samp.barrier_right - 0.96),
                samp.pos[1] + samp.normal[1] * (samp.barrier_right - 0.96),
            ];
            w.cars_mut()[2].vehicle.vel = [samp.normal[0] * 30.0, samp.normal[1] * 30.0];
        }
        let mut fa = wa.snapshot_telemetry();
        let mut fb = wb.snapshot_telemetry();
        for tick in 0..180 {
            let actions: [CarAction; NUM_CARS] = std::array::from_fn(|i| CarAction {
                throttle: if tick % 60 < 50 { 0.9 } else { 0.0 },
                brake: if tick % 60 >= 50 { 0.5 } else { 0.0 },
                steer: ((tick as f32 * 0.08) + i as f32 * 0.3).sin() * 0.2,
                drs_request: false,
            });
            wa.step_into(&actions, &mut fa);
            wb.step_into(&actions, &mut fb);
            assert_eq!(
                wa.state_hash(),
                wb.state_hash(),
                "replay divergence on {name} at tick {tick}"
            );
            assert_eq!(
                fa.crash, fb.crash,
                "crash divergence on {name} at tick {tick}"
            );
            assert_eq!(
                fa.radio_triggers, fb.radio_triggers,
                "radio divergence on {name} at tick {tick}"
            );
        }
    }
}

#[test]
fn audit2_350kph_14zone_crash_restitution_nan_and_hit3_disintegration() {
    let track = load_slug("monza");

    // 1. Non-finite input guards on physics/crash helpers (FIX #2)
    let tau_nan = contact_torque_delta_omega([f32::NAN, 1.0], [f32::INFINITY, 5000.0]);
    assert!(
        tau_nan.is_finite(),
        "contact_torque_delta_omega returned non-finite: {tau_nan}"
    );
    let tau_huge = contact_torque_delta_omega([1000.0, 0.0], [0.0, 1.0e12]);
    assert!(
        tau_huge.is_finite() && tau_huge.abs() <= 25.0,
        "unbounded torque: {tau_huge}"
    );

    let launch_nan = wheel_launch_delta_vy(ImpactSurface::CarWheel, f32::NAN);
    assert!(launch_nan.is_finite() && launch_nan == 0.0);
    let launch_inf = wheel_launch_delta_vy(ImpactSurface::CarWheel, f32::INFINITY);
    assert!(launch_inf.is_finite() && launch_inf <= 6.2);

    let mut sd = StructuralDamageState::new();
    let mut imp = ImpactTelemetry::default();
    let res_nan = sd.apply_impact(
        &mut imp,
        ModularPartSlot::FrontWingMain.as_u8() as usize,
        f32::NAN,
        ImpactSurface::ConcreteBarrier,
        f32::INFINITY,
        f32::NAN,
        f32::NAN,
    );
    assert!(res_nan.effective_restitution.is_finite());
    assert!(res_nan.wheel_launch_delta_vy.is_finite());
    assert!(sd.cooling_penalty.is_finite());
    assert!(imp.steering_pull_rad.is_finite());
    assert!(imp.blendshapes.iter().all(|b| b.is_finite()));

    // 2. Live 350 km/h (97.22 m/s) Tecpro/Concrete barrier hit: e_eff <= 0.14 when PART_DETACHED! (FIX #2)
    let mut w = SimWorld::new(track.clone(), 12345);
    w.reset_car_on_track(0, 150.0, 6.0, 97.22, TyreCompound::Soft, 0.1, 95.0, 40.0)
        .expect("reset");
    // Steer diagonally into right barrier at ~350 km/h (use Tecpro/Armco/Concrete sample)
    let s = w.cars_mut()[0].projection.s;
    let sample = track.sample_at_s(s);
    let dir_x = sample.tangent[0] * 0.8 + sample.normal[0] * 0.6;
    let dir_y = sample.tangent[1] * 0.8 + sample.normal[1] * 0.6;
    let vn_before = (dir_x * 97.22) * sample.normal[0] + (dir_y * 97.22) * sample.normal[1];
    w.cars_mut()[0].vehicle.vel = [dir_x * 97.22, dir_y * 97.22];
    w.cars_mut()[0].vehicle.pos = [
        sample.pos[0] + sample.normal[0] * (sample.barrier_right - 0.96),
        sample.pos[1] + sample.normal[1] * (sample.barrier_right - 0.96),
    ];
    let mut frame = w.snapshot_telemetry();
    let act = [CarAction::default(); NUM_CARS];
    w.step_into(&act, &mut frame);
    let ev = frame
        .crash
        .damage_events
        .as_slice()
        .iter()
        .find(|e| e.car_id == 0 && (e.flags & DamageEvent::PART_DETACHED) != 0);
    assert!(
        ev.is_some(),
        "expected PART_DETACHED on 350 km/h barrier impact"
    );
    // Compute post-impact inward rebound ratio along inward normal (-sample.normal)
    let v_after = w.cars_mut()[0].vehicle.vel;
    let vn_rebound = v_after[0] * (-sample.normal[0]) + v_after[1] * (-sample.normal[1]);
    let ratio = vn_rebound / vn_before.abs().max(1.0);
    assert!(
        ratio <= 0.141,
        "barrier rebound ratio {ratio:.4} exceeded BeamNG PART_DETACHED cap 0.14 (vn_rebound={vn_rebound:.2}, vn_before={vn_before:.2})"
    );
    assert!(
        w.cars_mut()[0].vehicle.vel[0].is_finite() && w.cars_mut()[0].vehicle.vel[1].is_finite()
    );

    // 3. 350 km/h car-to-car wheel-to-wheel hit stays finite and obeys <= 0.14 rebound on detach.
    let mut w2 = SimWorld::new(track.clone(), 54321);
    w2.reset_car_on_track(0, 200.0, -1.0, 97.22, TyreCompound::Soft, 0.1, 95.0, 40.0)
        .unwrap();
    w2.reset_car_on_track(1, 202.0, 1.0, 97.22, TyreCompound::Soft, 0.1, 95.0, 40.0)
        .unwrap();
    let p0 = w2.cars_mut()[0].vehicle.pos;
    let n0 = track.sample_at_s(200.0).normal;
    w2.cars_mut()[1].vehicle.pos = [p0[0] + n0[0] * 1.4, p0[1] + n0[1] * 1.4];
    w2.cars_mut()[0].vehicle.vel[0] += n0[0] * 25.0;
    w2.cars_mut()[0].vehicle.vel[1] += n0[1] * 25.0;
    w2.cars_mut()[1].vehicle.vel[0] -= n0[0] * 25.0;
    w2.cars_mut()[1].vehicle.vel[1] -= n0[1] * 25.0;
    let mut f2 = w2.snapshot_telemetry();
    for _ in 0..5 {
        w2.step_into(&act, &mut f2);
    }
    for imp_i in f2.crash.impacts.iter().take(2) {
        assert!(imp_i.steering_pull_rad.is_finite());
        assert!(imp_i.blendshapes.iter().all(|v| v.is_finite()));
        assert!(imp_i.impact_g_local.iter().all(|v| v.is_finite()));
    }

    // 4. hit_count == 3 disintegrates DetachedWingOrBody cleanly into SharpCarbonField at capacity.
    let mut hazards: FixedBuf<TrackHazard, MAX_TRACK_HAZARDS> = FixedBuf::new_zeroed();
    for k in 0..MAX_TRACK_HAZARDS {
        hazards.push(TrackHazard {
            id: (k + 1) as u32,
            spline_s: if k == 0 {
                100.0
            } else {
                2000.0 + k as f32 * 50.0
            },
            world_pos: if k == 0 {
                [0.0, 0.05, -100.0]
            } else {
                [999.0 + k as f32 * 10.0, 0.05, 999.0]
            },
            radius_m: 1.5,
            severity: 0.7,
            sector_id: if k == 0 { 0 } else { 10 },
            kind: HazardKind::DetachedWingOrBody,
            flags: TrackHazard::ON_ASPHALT | TrackHazard::SETTLED,
            ..Default::default()
        });
    }
    let mut sd_h = StructuralDamageState::new();
    let mut imp_h = ImpactTelemetry::default();
    let mut evs: FixedBuf<DamageEvent, MAX_DAMAGE_EVENTS_PER_TICK> = FixedBuf::new_zeroed();
    let mut cds = [HazardCooldownRing::default(); NUM_CARS];
    let mut rng = ChaCha8Rng::seed_from_u64(99);
    let mut next_ev = 1;
    let mut next_hz = 500;
    for hit in 0..3 {
        let out = evaluate_car_hazards(
            hit + 1,
            hit as usize,
            0,
            [0.0, 0.05, -100.0],
            [60.0, 0.0],
            60.0,
            0,
            100.0,
            0.0,
            0.2,
            30,
            &track,
            &mut hazards,
            &mut sd_h,
            &mut imp_h,
            &mut evs,
            &mut cds,
            &mut rng,
            &mut next_ev,
            &mut next_hz,
        );
        assert!(out.is_some());
    }
    assert!(hazards.len() <= MAX_TRACK_HAZARDS);
    assert_eq!(hazards.items[0].kind, HazardKind::SharpCarbonField);
    assert_eq!(hazards.items[0].hit_count, 3);
    assert!(hazards.items[0].world_pos.iter().all(|v| v.is_finite()));
}

#[test]
fn audit3_rule_shield_bypass_and_legal_strategy_enforcement() {
    let track = load_slug("monza");
    let hostile = CarAction {
        throttle: 1.0,
        brake: 0.0,
        steer: -1.0,
        drs_request: true,
    };

    // 1. Pit Lane limiter enforcement under live SimWorld stepping (FIX #3)
    let mut w_pit = SimWorld::new(track.clone(), 111);
    w_pit
        .reset_car_on_track(0, 100.0, 10.0, 28.0, TyreCompound::Medium, 0.1, 90.0, 40.0)
        .unwrap();
    w_pit.cars_mut()[0].in_pit = true;
    let limit = track.pit_lane.pit_speed_limit_mps;
    let mut f_pit = w_pit.snapshot_telemetry();
    for _ in 0..180 {
        let mut acts = [CarAction::default(); NUM_CARS];
        acts[0] = w_pit.apply_rule_shield(0, hostile);
        w_pit.step_into(&acts, &mut f_pit);
        assert!(
            f_pit.cars[0].speed_mps <= limit + 0.01,
            "pit speed limit bypassed: {:.2} m/s > {:.2} m/s",
            f_pit.cars[0].speed_mps,
            limit
        );
        assert!(!f_pit.cars[0].drs_active);
    }

    // 2. VSC & Safety Car speed cap + No-Overtake Lock (FIX #3)
    let mut st = RuleShieldState::default();
    let vsc_act = RuleShield::filter_action(
        &mut st,
        hostile,
        &ShieldContext {
            speed_mps: 40.5,
            lateral_offset: 0.0,
            s_distance: 500.0,
            heading_err_rad: 0.0,
            in_pit: false,
            pit_requested: false,
            blue_flag_active: false,
            global_flag: TrackFlag::Vsc,
            sector_yellow: false,
            car_ahead_dist_m: 50.0,
            min_traffic_dist_m: 50.0,
            v_ref_mps: 65.0,
            active_marshal_on_sector: None,
        },
        &track,
        1.0 / 60.0,
    );
    assert_eq!(vsc_act.throttle, 0.0);
    assert!(vsc_act.brake > 0.0);
    assert!(!vsc_act.drs_request);

    let sc_queue_act = RuleShield::filter_action(
        &mut st,
        hostile,
        &ShieldContext {
            speed_mps: 25.0,
            lateral_offset: 0.0,
            s_distance: 500.0,
            heading_err_rad: 0.0,
            in_pit: false,
            pit_requested: false,
            blue_flag_active: false,
            global_flag: TrackFlag::SafetyCar,
            sector_yellow: false,
            car_ahead_dist_m: 10.0,
            min_traffic_dist_m: 10.0,
            v_ref_mps: 65.0,
            active_marshal_on_sector: None,
        },
        &track,
        1.0 / 60.0,
    );
    assert_eq!(sc_queue_act.throttle, 0.0);
    assert!(sc_queue_act.brake >= 0.45);

    let yellow_no_overtake = RuleShield::filter_action(
        &mut st,
        hostile,
        &ShieldContext {
            speed_mps: 35.0,
            lateral_offset: 0.0,
            s_distance: 500.0,
            heading_err_rad: 0.0,
            in_pit: false,
            pit_requested: false,
            blue_flag_active: false,
            global_flag: TrackFlag::Yellow,
            sector_yellow: true,
            car_ahead_dist_m: 9.5,
            min_traffic_dist_m: 9.5,
            v_ref_mps: 65.0,
            active_marshal_on_sector: None,
        },
        &track,
        1.0 / 60.0,
    );
    assert_eq!(
        yellow_no_overtake.throttle, 0.0,
        "no-overtake lock allowed throttle on Yellow"
    );
    assert!(yellow_no_overtake.brake >= 0.45);

    // 3. Active Marshal sector: speed <= 32.0 m/s AND steer dodges AWAY from marshal on RIGHT (+lat) -> LEFT (+steer)
    let m_act = RuleShield::filter_action(
        &mut st,
        hostile, // hostile steer = -1.0 (toward right / marshal!)
        &ShieldContext {
            speed_mps: 31.8,
            lateral_offset: 1.0,
            s_distance: 500.0,
            heading_err_rad: 0.0,
            in_pit: false,
            pit_requested: false,
            blue_flag_active: false,
            global_flag: TrackFlag::Yellow,
            sector_yellow: true,
            car_ahead_dist_m: 50.0,
            min_traffic_dist_m: 50.0,
            v_ref_mps: 65.0,
            active_marshal_on_sector: Some(2.5),
        },
        &track,
        1.0 / 60.0,
    );
    assert_eq!(m_act.throttle, 0.0);
    assert!(
        m_act.steer > 0.3,
        "marshal dodge must override hostile steer toward LEFT (+steer) when marshal is on RIGHT (+lat); got {}",
        m_act.steer
    );

    // 4. Blue Flag Yield: throttle <= 0.55 & steer pushes OFF racing line (car on right +lat -> steer negative right)
    let bf_act = RuleShield::filter_action(
        &mut st,
        CarAction {
            throttle: 1.0,
            brake: 0.0,
            steer: 0.0,
            drs_request: true,
        },
        &ShieldContext {
            speed_mps: 65.0,
            lateral_offset: 2.0,
            s_distance: 500.0,
            heading_err_rad: 0.0,
            in_pit: false,
            pit_requested: false,
            blue_flag_active: true,
            global_flag: TrackFlag::Green,
            sector_yellow: false,
            car_ahead_dist_m: 80.0,
            min_traffic_dist_m: 80.0,
            v_ref_mps: 65.0,
            active_marshal_on_sector: None,
        },
        &track,
        1.0 / 60.0,
    );
    assert!(bf_act.throttle <= 0.55);
    assert!(!bf_act.drs_request);
    assert!(
        bf_act.steer < 0.0,
        "blue flag on right side (+lat) must yield further right (-steer); got {}",
        bf_act.steer
    );

    // 5. Stall > 14.0 s in live SimWorld marks DNF and spawns HazardKind::StrandedCar (FIX #3)
    let mut w_stall = SimWorld::new(track.clone(), 222);
    w_stall
        .reset_car_on_track(5, 800.0, 0.0, 0.0, TyreCompound::Medium, 0.1, 90.0, 40.0)
        .unwrap();
    for _ in 0..1020 {
        let _ = w_stall.apply_rule_shield(5, CarAction::default());
    }
    assert!(
        w_stall.cars_mut()[5].dnf,
        "stalled car > 14s must become DNF StrandedCar"
    );
    let stall_frame = w_stall.snapshot_telemetry();
    assert!(
        stall_frame
            .crash
            .hazards
            .as_slice()
            .iter()
            .any(|h| h.kind == HazardKind::StrandedCar),
        "stranded DNF must spawn HazardKind::StrandedCar for Marshal/SC"
    );

    // 6. LegalStrategyValidator bypass tests (FIX #4)
    let zero_stop = StintPlan {
        starting_tyre: TyreCompound::Medium,
        initial_directive: TacticalDirective::default(),
        planned_stops: [None; 3],
        stop_count: 0,
    };
    assert_eq!(
        LegalStrategyValidator::validate_pre_race(&zero_stop, 0.0, 53),
        Err(StrategyValidationError::TwoDryCompoundsRequired)
    );
    let same_compound = StintPlan {
        starting_tyre: TyreCompound::Medium,
        initial_directive: TacticalDirective::default(),
        planned_stops: [
            Some(PlannedStop {
                target_lap: 25,
                target_tyre: TyreCompound::Medium,
            }),
            None,
            None,
        ],
        stop_count: 1,
    };
    assert_eq!(
        LegalStrategyValidator::validate_pre_race(&same_compound, 0.0, 53),
        Err(StrategyValidationError::TwoDryCompoundsRequired)
    );
    let out_of_range_stop = StintPlan {
        starting_tyre: TyreCompound::Soft,
        initial_directive: TacticalDirective::default(),
        planned_stops: [
            Some(PlannedStop {
                target_lap: 60,
                target_tyre: TyreCompound::Hard,
            }),
            None,
            None,
        ],
        stop_count: 1,
    };
    assert!(
        LegalStrategyValidator::validate_pre_race(&out_of_range_stop, 0.0, 53).is_err(),
        "out-of-range target_lap >= total_laps must be rejected!"
    );
    assert!(LegalStrategyValidator::must_force_mandatory_pit(
        0b010, 52, 53, false
    ));
    assert!(!LegalStrategyValidator::must_force_mandatory_pit(
        0b011, 52, 53, false
    ));
}

#[test]
fn audit4_24_tracks_procedural_50_seeds_and_mexico_altitude_cooling() {
    // 1. TrackValidator across all 24 official circuits
    TrackValidator::validate_all_assets(&assets_root()).expect("all 24 tracks valid");

    // 2. 50 consecutive ProceduralTrackGenerator seeds + pit elevation Y-Up check (FIX #5)
    for seed in 1..=50_u64 {
        let data = ProceduralTrackGenerator::generate(seed).expect("proc generate");
        TrackValidator::validate_track_data(&data, None)
            .unwrap_or_else(|e| panic!("seed {seed} failed TrackValidator: {e:?}"));
        for pb in &data.pit_lane.pit_boxes {
            assert!(
                pb.y.abs() <= 100.0,
                "seed {seed} pit_box {} y={:.2} looks like -pz instead of Y-Up elevation!",
                pb.team_id,
                pb.y
            );
        }
    }

    // 3. Mexico altitude rho_rel & measurable downforce + brake cooling drop vs Monza (FIX #5)
    let monza = load_slug("monza");
    let mexico = load_slug("mexico");
    let rho_mex = compute_air_density_rel(mexico.altitude_m);
    let expected_isa = (1.0_f32 - 2.25577e-5 * 2240.0).powf(4.25588); // 0.8019815
    assert!(
        (rho_mex - expected_isa).abs() < 1e-5 && (0.77..=0.805).contains(&rho_mex),
        "mexico rho_rel={rho_mex} (expected exact ISA {expected_isa})"
    );
    let aero_monza = compute_aero_full(85.0, false, 0, monza.air_density_rel, 1.0, 1.0, 0.0);
    let aero_mex = compute_aero_full(85.0, false, 0, mexico.air_density_rel, 1.0, 1.0, 0.0);
    assert!(aero_mex.downforce_n < aero_monza.downforce_n * 0.82);

    assert!(
        mexico.cooling_density_factor < monza.cooling_density_factor * 0.86,
        "Mexico cooling_density_factor ({:.4}) must be measurably lower than Monza ({:.4})",
        mexico.cooling_density_factor,
        monza.cooling_density_factor
    );
    // Live brake_temp_c cooling verification under identical braking + cooling run.
    let mut wm = SimWorld::new(monza, 555);
    let mut wx = SimWorld::new(mexico, 555);
    wm.reset_car_on_track(0, 300.0, 0.0, 85.0, TyreCompound::Medium, 0.1, 90.0, 40.0)
        .unwrap();
    wx.reset_car_on_track(0, 300.0, 0.0, 85.0, TyreCompound::Medium, 0.1, 90.0, 40.0)
        .unwrap();
    wm.cars_mut()[0].vehicle.brake_temp_c = 700.0;
    wx.cars_mut()[0].vehicle.brake_temp_c = 700.0;
    let mut fm = wm.snapshot_telemetry();
    let mut fx = wx.snapshot_telemetry();
    for tick in 0..240 {
        let mut acts = [CarAction::default(); NUM_CARS];
        acts[0] = CarAction {
            throttle: if tick < 60 { 0.0 } else { 0.6 },
            brake: if tick < 60 { 0.9 } else { 0.0 },
            steer: 0.0,
            drs_request: false,
        };
        wm.step_into(&acts, &mut fm);
        wx.step_into(&acts, &mut fx);
    }
    assert!(
        wx.cars_mut()[0].vehicle.brake_temp_c > wm.cars_mut()[0].vehicle.brake_temp_c,
        "Mexico brake temp ({:.2}) must stay hotter than Monza ({:.2}) due to thinner air cooling!",
        wx.cars_mut()[0].vehicle.brake_temp_c,
        wm.cars_mut()[0].vehicle.brake_temp_c
    );
}
