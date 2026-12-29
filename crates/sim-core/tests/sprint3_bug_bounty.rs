use std::path::Path;

use sim_core::{
    load_track_from_path, CarAction, CrashTelemetrySnapshot, DamageEvent, Difficulty, DriverPolicy,
    DriverScratch, FixedBuf, GameMode, ImpactTelemetry, LapPreset, MarshalTask, ModularPartSlot,
    PartRepairEvent, PreRaceStrategist, PreRaceStrategy, RaceEngineer, RosterManager,
    SessionConfig, SimWorld, SurrogateModel, SurrogateScratch, TrackHazard, TyreCompound,
    WeatherConfig, MAX_DAMAGE_EVENTS_PER_TICK, NUM_CARS,
};

fn monza_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .join("assets")
        .join("tracks")
        .join("monza.json")
}

fn assert_copy<T: Copy>() {}

#[test]
fn audit_crash_snapshot_is_copy_and_size_guarded() {
    assert_copy::<CrashTelemetrySnapshot>();
    assert_copy::<ImpactTelemetry>();
    assert_copy::<DamageEvent>();
    assert_copy::<PartRepairEvent>();
    assert_copy::<TrackHazard>();
    assert_copy::<MarshalTask>();

    assert_eq!(std::mem::size_of::<ImpactTelemetry>(), 84);
    assert_eq!(std::mem::size_of::<DamageEvent>(), 80);
    assert_eq!(std::mem::size_of::<PartRepairEvent>(), 4);
    assert_eq!(std::mem::size_of::<TrackHazard>(), 52);
    assert_eq!(std::mem::size_of::<MarshalTask>(), 36);
    assert!(std::mem::size_of::<CrashTelemetrySnapshot>() < 8192);
}

#[test]
fn audit_fixed_buf_overflow_never_panics() {
    let mut buf: FixedBuf<DamageEvent, MAX_DAMAGE_EVENTS_PER_TICK> = FixedBuf::new_zeroed();
    for i in 0..(MAX_DAMAGE_EVENTS_PER_TICK + 100) {
        let pushed = buf.push(DamageEvent {
            event_id: (i + 1) as u32,
            ..Default::default()
        });
        assert_eq!(pushed, i < MAX_DAMAGE_EVENTS_PER_TICK);
    }
    assert_eq!(buf.len(), MAX_DAMAGE_EVENTS_PER_TICK);
    assert_eq!(buf.dropped_count, 100);

    let json = serde_json::to_string(&buf).expect("serialize overflowed FixedBuf");
    let decoded: FixedBuf<DamageEvent, MAX_DAMAGE_EVENTS_PER_TICK> =
        serde_json::from_str(&json).expect("deserialize overflowed FixedBuf");
    assert_eq!(decoded.len(), MAX_DAMAGE_EVENTS_PER_TICK);
    assert_eq!(decoded.dropped_count, 100);
}

#[test]
fn audit_step_into_matches_step_bit_exact_determinism() {
    let track_a = load_track_from_path(&monza_path()).expect("load monza a");
    let track_b = load_track_from_path(&monza_path()).expect("load monza b");
    let mut world_a = SimWorld::new(track_a, 991122);
    let mut world_b = SimWorld::new(track_b, 991122);
    let mut frame_b = world_b.snapshot_telemetry();

    for tick in 0..300 {
        let actions: [CarAction; NUM_CARS] = std::array::from_fn(|i| CarAction {
            throttle: 0.75,
            brake: if tick % 80 > 65 { 0.4 } else { 0.0 },
            steer: ((tick as f32 * 0.05) + i as f32 * 0.2).sin() * 0.15,
            drs_request: tick % 40 < 10,
        });
        let frame_a = world_a.step(&actions);
        world_b.step_into(&actions, &mut frame_b);

        assert_eq!(
            world_a.state_hash(),
            world_b.state_hash(),
            "hash mismatch at tick {tick}"
        );
        assert_eq!(frame_a.tick, frame_b.tick);
        assert_eq!(
            frame_a.crash, frame_b.crash,
            "crash mismatch at tick {tick}"
        );
        for i in 0..NUM_CARS {
            assert_eq!(
                frame_a.cars[i].world_pos_xyz.map(f32::to_bits),
                frame_b.cars[i].world_pos_xyz.map(f32::to_bits),
                "pos mismatch car {i} tick {tick}"
            );
        }
    }
}

#[test]
fn audit_step_ai_into_syncs_repaired_impacts_same_tick() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root");
    let track = load_track_from_path(&monza_path()).expect("load monza");
    let roster = RosterManager::default_f1_roster()
        .resolve_grid(Some(0), None)
        .expect("resolve roster");
    let policy = DriverPolicy::load_from_path(&root.join("assets/models/driver_policy.json"))
        .expect("load policy");
    let surrogate =
        SurrogateModel::load_from_path(&root.join("assets/models/surrogate_model.json"))
            .expect("load surrogate");

    let cfg = SessionConfig {
        game_mode: GameMode::QuickRace,
        difficulty: Difficulty::Hard,
        lap_preset: LapPreset::Laps5,
        weather_config: WeatherConfig::CareerAuto,
        player_car_id: 0,
        race_seed: 202699,
        strategies: [PreRaceStrategy {
            starting_tyre: TyreCompound::Soft,
            directive: sim_core::TacticalDirective::default(),
        }; NUM_CARS],
    };
    let mut world = SimWorld::from_session_config(track.clone(), cfg, &roster).expect("world");
    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| roster[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);
    let plans = PreRaceStrategist::plan_grid(
        Difficulty::Hard,
        &track,
        35.0,
        0.0,
        &world.weather().radar,
        LapPreset::Laps5,
        5,
        &styles,
        &grid_pos,
        Some(&surrogate),
        202699,
    );
    let mut engineer = RaceEngineer::new(Difficulty::Hard, plans, 0, track.pit_loss_sec);
    let mut d_scratch = DriverScratch::default();
    let mut s_scratch = SurrogateScratch::default();

    // Force a front-wing detachment on car 0 via barrier hit, then wear tyres down to trigger BoxThisLap.
    world
        .reset_car_on_track(0, 120.0, 12.0, 45.0, TyreCompound::Soft, 0.92, 115.0, 40.0)
        .expect("reset car 0");
    world.cars_mut()[0].vehicle.yaw = -0.35;
    world.cars_mut()[0].vehicle.vel = [35.0, 22.0];
    world.cars_mut()[0].lap = 3;

    let mut frame = world.snapshot_telemetry();
    let mut checked_same_tick_sync = false;
    for _ in 0..240 {
        world.step_ai_into(
            &policy,
            &mut d_scratch,
            Some(&mut engineer),
            Some(&surrogate),
            Some(&mut s_scratch),
            &mut frame,
        );
        // Trigger heavy tyre wear after wing detaches so BoxThisLap fires in a known state.
        if (frame.crash.impacts[0].detached_parts_mask & ModularPartSlot::FrontWingMain.mask_bit())
            != 0
        {
            world.cars_mut()[0].vehicle.tyres.wear = 0.96;
            world.cars_mut()[0].lap = 4;
        }
        if let Some(rep) = frame.crash.repair_events.as_slice().iter().find(|r| {
            r.car_id == 0
                && (r.repaired_parts_mask & ModularPartSlot::FrontWingMain.mask_bit()) != 0
        }) {
            checked_same_tick_sync = true;
            assert_eq!(
                frame.crash.impacts[0].detached_parts_mask & rep.repaired_parts_mask,
                0,
                "out.crash.impacts[0].detached_parts_mask was stale on the exact tick repair_events fired!"
            );
            break;
        }
    }
    assert!(
        checked_same_tick_sync,
        "test setup failed to produce a same-tick BoxThisLap front-wing repair"
    );
}
