use std::path::Path;

use sim_core::{
    apply_grid_penalties, compute_pit_service_duration, compute_red_flag_points_scale,
    contact_torque_delta_omega, effective_restitution, execute_pit_service, load_track_from_path,
    scale_points_for_rank, sharp_carbon_puncture_prob, should_wait_double_stack, surface_stiffness,
    tecpro_compression_m, wheel_launch_delta_vy, CarAction, DriverPolicy, DriverScratch, FixedBuf,
    GridPenalty, HazardKind, ImpactSurface, ImpactTelemetry, LegalStrategyValidator, MarshalAction,
    MarshalState, MarshalTask, ModularPartSlot, PitStopRequest, PlannedStop, RaceControlFsm,
    RaceControlPhase, RadioTriggerBuffer, RecoveryPhase, RosterManager, RuleShield,
    RuleShieldState, ShieldContext, SimWorld, StintPlan, StrategyValidationError,
    StructuralDamageState, TacticalDirective, TeamRadioTrigger, TrackFlag, TrackHazard,
    TyreCompound, WeekendManager, WeekendPhase, MAX_ACTIVE_MARSHALS, MAX_TRACK_HAZARDS, NUM_CARS,
};

fn monza() -> sim_core::Track {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("assets/tracks/monza.json");
    load_track_from_path(&p).expect("load monza")
}

#[test]
fn radio_trigger_sizes_and_14_zone_crash_physics() {
    assert_eq!(std::mem::size_of::<TeamRadioTrigger>(), 40);
    assert_eq!(std::mem::size_of::<RadioTriggerBuffer>(), 328);

    assert!((surface_stiffness(ImpactSurface::TecproBarrier) - 0.62).abs() < 1e-6);
    assert!((surface_stiffness(ImpactSurface::ArmcoBarrier) - 0.84).abs() < 1e-6);
    assert!((surface_stiffness(ImpactSurface::CarBody) - 0.90).abs() < 1e-6);
    assert!((surface_stiffness(ImpactSurface::CarWheel) - 0.95).abs() < 1e-6);
    assert!((surface_stiffness(ImpactSurface::ConcreteBarrier) - 1.00).abs() < 1e-6);
    assert!(tecpro_compression_m(300_000.0) <= 0.65);

    let mut sd = StructuralDamageState::new();
    let mut imp = ImpactTelemetry::default();
    let res = sd.apply_impact(
        &mut imp,
        ModularPartSlot::FrontWingMain.as_u8() as usize,
        55_000.0,
        ImpactSurface::ConcreteBarrier,
        22.0,
        0.30,
        0.85,
    );
    assert!(res.part_detached);
    assert!(res.effective_restitution <= 0.14);
    assert!(effective_restitution(0.30, 0.8, true) <= 0.14);
    assert!(sd.k_df_front < 1.0);
    assert!(sd.extra_drag_cd > 0.0);
    assert!(contact_torque_delta_omega([1.5, 0.0], [0.0, 12_000.0]).abs() > 1.0);
    assert!(wheel_launch_delta_vy(ImpactSurface::CarWheel, 18.0) > 2.0);
    assert_eq!(wheel_launch_delta_vy(ImpactSurface::CarBody, 18.0), 0.0);

    // Sidepod radiator leak + PU damage
    let _ = sd.apply_impact(
        &mut imp,
        ModularPartSlot::SidepodL.as_u8() as usize,
        40_000.0,
        ImpactSurface::CarBody,
        15.0,
        0.25,
        0.80,
    );
    assert!(sd.radiator_leak > 0.0);
    assert!(imp.coolant_smoke_intensity > 0.0);

    // Suspension bend & pit nose change leaves suspension/radiator damaged!
    let _ = sd.apply_impact(
        &mut imp,
        ModularPartSlot::WheelFL.as_u8() as usize,
        35_000.0,
        ImpactSurface::ArmcoBarrier,
        16.0,
        0.25,
        0.80,
    );
    assert!(imp.wheel_camber_offset_rad[0].abs() > 0.01);
    assert!(imp.steering_pull_rad.abs() > 0.0);

    let pit_out = execute_pit_service(
        PitStopRequest {
            target_compound: TyreCompound::Hard,
            change_nose: true,
        },
        &mut sd,
        &mut imp,
        compute_pit_service_duration(2.5, true, 0.0),
    );
    assert!((pit_out.duration_sec - 9.7).abs() < 1e-4);
    assert_eq!(
        imp.detached_parts_mask & ModularPartSlot::FrontWingMain.mask_bit(),
        0
    );
    assert!(imp.wheel_camber_offset_rad[0].abs() > 0.01);
    assert!(imp.coolant_smoke_intensity > 0.0);
    assert!(should_wait_double_stack(true, 2.0, 5.0));
    assert!(!should_wait_double_stack(true, 4.5, 5.0));
}

#[test]
fn marshal_fsm_rule_shield_weekend_strategy_and_policy_compat() {
    let track = monza();
    assert!(sharp_carbon_puncture_prob(0.8, 0.5, 80.0) > 0.1);

    // Marshal FSM transitions: Green -> RedFlag on extreme wetness
    let mut fsm = RaceControlFsm::new();
    let mut hazards: FixedBuf<TrackHazard, MAX_TRACK_HAZARDS> = FixedBuf::new_zeroed();
    let mut marshals: FixedBuf<MarshalTask, MAX_ACTIVE_MARSHALS> = FixedBuf::new_zeroed();
    let mut flags = sim_core::RaceFlags::default();
    let mut sc = false;
    let mut vsc = 0.0;
    fsm.step_flags(
        1.0 / 60.0,
        &track,
        &hazards,
        0.97,
        false,
        &mut flags,
        &mut sc,
        &mut vsc,
    );
    assert_eq!(fsm.phase, RaceControlPhase::RedFlag);
    assert_eq!(flags.global, TrackFlag::RedFlag);

    // Add hazard & marshal; verify clear cycle
    hazards.push(TrackHazard {
        id: 7,
        spline_s: 300.0,
        lateral_u: 0.0,
        world_pos: [0.0, 0.0, -300.0],
        radius_m: 1.5,
        severity: 0.6,
        sector_id: 1,
        kind: HazardKind::DetachedWingOrBody,
        flags: TrackHazard::ON_ASPHALT | TrackHazard::SETTLED,
        ..Default::default()
    });
    marshals.push(MarshalTask {
        target_hazard_id: 7,
        world_pos: [10.0, 0.0, -300.0],
        sector_id: 1,
        marshal_id: 0,
        state: MarshalState::WaitingSafeGap,
        action: MarshalAction::PickupDebris,
        ..Default::default()
    });
    let far_cars = [(4000.0, 60.0, false); NUM_CARS];
    for _ in 0..300 {
        fsm.step_marshals(1.0 / 60.0, &track, &mut hazards, &mut marshals, &far_cars);
        if (hazards.items[0].flags & TrackHazard::CLEARED_THIS_TICK) != 0 {
            break;
        }
    }
    assert_ne!(hazards.items[0].flags & TrackHazard::CLEARED_THIS_TICK, 0);

    // Rule Shield blue flag + VSC + stall recovery
    let mut st = RuleShieldState::default();
    let act_bf = RuleShield::filter_action(
        &mut st,
        CarAction {
            throttle: 1.0,
            brake: 0.0,
            steer: 0.0,
            drs_request: true,
        },
        &ShieldContext {
            speed_mps: 70.0,
            lateral_offset: 0.0,
            s_distance: 100.0,
            heading_err_rad: 0.0,
            in_pit: false,
            pit_requested: false,
            blue_flag_active: true,
            global_flag: TrackFlag::Green,
            sector_yellow: false,
            car_ahead_dist_m: 200.0,
            min_traffic_dist_m: 200.0,
            v_ref_mps: 65.0,
            active_marshal_on_sector: None,
        },
        &track,
        1.0 / 60.0,
    );
    assert!(act_bf.throttle <= 0.55);
    assert!(!act_bf.drs_request);

    let mut stall_st = RuleShieldState::default();
    for _ in 0..150 {
        let _ = RuleShield::filter_action(
            &mut stall_st,
            CarAction::default(),
            &ShieldContext {
                speed_mps: 0.0,
                lateral_offset: 2.0,
                s_distance: 100.0,
                heading_err_rad: 0.1,
                in_pit: false,
                pit_requested: false,
                blue_flag_active: false,
                global_flag: TrackFlag::Green,
                sector_yellow: false,
                car_ahead_dist_m: 200.0,
                min_traffic_dist_m: 200.0,
                v_ref_mps: 65.0,
                active_marshal_on_sector: None,
            },
            &track,
            1.0 / 60.0,
        );
    }
    assert_ne!(stall_st.recovery_phase, RecoveryPhase::None);

    // LegalStrategyValidator
    let bad_plan = StintPlan {
        starting_tyre: TyreCompound::Medium,
        initial_directive: TacticalDirective::default(),
        planned_stops: [
            Some(PlannedStop {
                target_lap: 5,
                target_tyre: TyreCompound::Medium,
            }),
            None,
            None,
        ],
        stop_count: 1,
    };
    assert_eq!(
        LegalStrategyValidator::validate_pre_race(&bad_plan, 0.0, 10),
        Err(StrategyValidationError::TwoDryCompoundsRequired)
    );
    assert!(
        LegalStrategyValidator::validate_pre_race(&bad_plan, 0.5, 10)
            == Err(StrategyValidationError::DryTyreOnWetTrack)
    );
    assert!(LegalStrategyValidator::must_force_mandatory_pit(
        0b001, 9, 10, false
    ));
    assert!(!LegalStrategyValidator::must_force_mandatory_pit(
        0b011, 9, 10, false
    ));
    assert!(!LegalStrategyValidator::must_force_mandatory_pit(
        0b001, 9, 10, true
    ));

    // WeekendManager Q1->Q2->Q3 + Grid Penalties + Red Flag Points Scale
    let roster = RosterManager::default_f1_roster()
        .resolve_grid(Some(0), None)
        .unwrap();
    let mut wm = WeekendManager::new("monza", 42);
    wm.simulate_practice(&track, 10);
    assert_eq!(wm.phase, WeekendPhase::QualifyingQ1);
    wm.grid_penalties.push(GridPenalty {
        car_id: 0,
        drop_places: 5,
    });
    let qr = wm.simulate_full_qualifying(&track, &roster, 0.0);
    assert_eq!(qr.q1_order.len(), 20);
    assert_eq!(qr.q2_order.len(), 15);
    assert_eq!(qr.q3_order.len(), 10);
    let pen_grid = apply_grid_penalties(
        &std::array::from_fn(|i| i),
        &[GridPenalty {
            car_id: 0,
            drop_places: 5,
        }],
    );
    assert_eq!(pen_grid.iter().position(|&c| c == 0), Some(5));
    assert_eq!(compute_red_flag_points_scale(5, 50), 0);
    assert_eq!(compute_red_flag_points_scale(15, 50), 25);
    assert_eq!(compute_red_flag_points_scale(30, 50), 50);
    assert_eq!(compute_red_flag_points_scale(45, 50), 100);
    assert_eq!(scale_points_for_rank(1, 50), 13);

    // Sprint 2 DriverPolicy backward-compatible feature projection over ExtendedCarObservation
    let pol_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("assets/models/driver_policy.json");
    let policy = DriverPolicy::load_from_path(&pol_path).expect("load Sprint 2 policy");
    let mut world = SimWorld::new(track, 999);
    world
        .set_car_directive_with_ack(0, TacticalDirective::Auto)
        .expect("ack");
    let ext = world.observe_extended_car(0);
    assert!(ext.is_valid());
    let mut scratch = DriverScratch::default();
    let act = policy.infer_extended(&ext, &mut scratch);
    assert!(act.throttle.is_finite() && act.steer.is_finite());
}
