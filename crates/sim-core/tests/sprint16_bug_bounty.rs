mod common;

use std::path::Path;

use common::{load_monza_track, SimpleTestController};
use sim_core::{
    compute_effective_style_vec, load_roster_from_path, load_roster_from_str, AutoDirectiveContext,
    CarAction, ClimateProfile, ClimateZone, Difficulty, DriverArchetype, GameMode, LapPreset,
    PlayerCharacterOverride, PreRaceStrategy, RosterManager, SessionConfig, SessionTime, SimError,
    SimWorld, TacticalDirective, TacticalFocus, TempoMode, TyreCompound, TyreState,
    WeatherCondition, WeatherConfig, WeatherPreset, WeatherRegime, WeatherState,
    DEFAULT_CAR_NUMBERS, FIXED_DT, MAX_TYRE_TEMP_C, MIN_RAIN_EVENT_PROB_FLOOR, MIN_TYRE_TEMP_C,
    NUM_CARS, OBS_DIM, RETIRED_CAR_NUMBER,
};

fn roster_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .join("assets")
        .join("roster.json")
}

#[test]
fn audit1_roster_collision_all_20_numbers_and_illegal_inputs() {
    let roster = load_roster_from_path(&roster_path()).expect("load assets/roster.json");

    // Player claims EVERY single one of the 20 default preferred numbers one by one.
    for &claimed_num in &DEFAULT_CAR_NUMBERS {
        let ov = PlayerCharacterOverride {
            archetype: DriverArchetype::LateBraker,
            name: "Audit Player".into(),
            country_code: "IDN".into(),
            preferred_number: claimed_num,
            short_code: "AUD".into(),
        };
        let grid_a = roster
            .resolve_grid(Some(0), Some(&ov))
            .expect("resolve grid a");
        let grid_b = roster
            .resolve_grid(Some(0), Some(&ov))
            .expect("resolve grid b");
        assert_eq!(
            grid_a, grid_b,
            "non-deterministic resolution for #{claimed_num}"
        );
        assert_eq!(grid_a[0].car_number, claimed_num);
        assert!(grid_a[0].is_player);

        let mut seen = [false; 100];
        for d in &grid_a {
            assert_ne!(d.car_number, RETIRED_CAR_NUMBER);
            assert!((1..=99).contains(&d.car_number));
            assert!(
                !seen[d.car_number as usize],
                "duplicate number {} when player claims #{claimed_num}",
                d.car_number
            );
            seen[d.car_number as usize] = true;
        }
    }

    // Illegal numbers (#0, #17, #100, #255).
    for bad_num in [0_u8, 17, 100, 255] {
        let ov = PlayerCharacterOverride {
            archetype: DriverArchetype::ApexQualifier,
            name: "Valid Name".into(),
            country_code: "ITA".into(),
            preferred_number: bad_num,
            short_code: "VAL".into(),
        };
        assert!(matches!(
            roster.resolve_grid(Some(0), Some(&ov)),
            Err(SimError::InvalidRoster(_))
        ));
    }

    // Illegal short codes.
    for bad_code in ["A B", "A1C", "mor", "AB", "ABCD"] {
        let ov = PlayerCharacterOverride {
            archetype: DriverArchetype::ApexQualifier,
            name: "Valid Name".into(),
            country_code: "ITA".into(),
            preferred_number: 44,
            short_code: bad_code.into(),
        };
        assert!(
            matches!(
                roster.resolve_grid(Some(0), Some(&ov)),
                Err(SimError::InvalidRoster(_))
            ),
            "accepted illegal short_code '{bad_code}'"
        );
    }

    // Illegal names including embedded control characters (TEMUAN 3).
    let long_name = "X".repeat(49);
    for bad_name in [
        "",
        "   ",
        long_name.as_str(),
        "Alex\nDriver",
        "Alex\0Driver",
        "Alex\tDriver",
        "Alex\x1bDriver",
    ] {
        let ov = PlayerCharacterOverride {
            archetype: DriverArchetype::SmoothAllRounder,
            name: bad_name.into(),
            country_code: "GBR".into(),
            preferred_number: 44,
            short_code: "ALX".into(),
        };
        assert!(
            matches!(
                roster.resolve_grid(Some(0), Some(&ov)),
                Err(SimError::InvalidRoster(_))
            ),
            "accepted illegal name {bad_name:?}"
        );
    }

    // Out-of-bounds player_car_id >= 20.
    assert!(matches!(
        roster.resolve_grid(Some(NUM_CARS), None),
        Err(SimError::InvalidCarIndex(_))
    ));
    assert!(matches!(
        roster.resolve_grid(Some(99), None),
        Err(SimError::InvalidCarIndex(_))
    ));

    // Path traversal & corrupt JSON payloads.
    assert!(matches!(
        load_roster_from_path(Path::new("../../etc/passwd")),
        Err(SimError::InvalidPath(_))
    ));

    let raw = std::fs::read_to_string(roster_path()).expect("read roster.json");
    let base: serde_json::Value = serde_json::from_str(&raw).expect("parse roster.json");

    let mut only_9_teams = base.clone();
    only_9_teams["teams"].as_array_mut().unwrap().pop();
    assert!(matches!(
        load_roster_from_str(&only_9_teams.to_string()),
        Err(SimError::InvalidRoster(_))
    ));

    let mut only_19_drivers = base.clone();
    only_19_drivers["drivers"].as_array_mut().unwrap().pop();
    assert!(matches!(
        load_roster_from_str(&only_19_drivers.to_string()),
        Err(SimError::InvalidRoster(_))
    ));

    let mut bad_hex = base;
    bad_hex["teams"][0]["livery"]["accent_hex"] = serde_json::json!("#ZZZ");
    assert!(matches!(
        load_roster_from_str(&bad_hex.to_string()),
        Err(SimError::InvalidRoster(_))
    ));
}

#[test]
fn audit2_thermal_runaway_extreme_heat_and_extreme_cold() {
    let track = load_monza_track();
    let roster = RosterManager::default_f1_roster()
        .resolve_grid(Some(0), None)
        .expect("resolve grid");

    // Scenario A: Extreme Heat (55 C asphalt, Hot preset, FullWet on dry, Aggressive, extreme steer/brake).
    let mut hot_strategies = [PreRaceStrategy {
        starting_tyre: TyreCompound::FullWet,
        directive: TacticalDirective::Manual {
            tempo: TempoMode::Aggressive,
            focus: TacticalFocus::Attacking,
        },
    }; NUM_CARS];
    hot_strategies[1].starting_tyre = TyreCompound::Soft;
    hot_strategies[2].starting_tyre = TyreCompound::Hard;

    let hot_cfg = SessionConfig {
        game_mode: GameMode::QuickRace,
        difficulty: Difficulty::Hard,
        lap_preset: LapPreset::Laps10,
        weather_config: WeatherConfig::QuickRace {
            preset: WeatherPreset::Hot,
            dynamic_weather: false,
        },
        player_car_id: 0,
        race_seed: 6060,
        strategies: hot_strategies,
    };
    let mut hot_world = SimWorld::from_session_config(track.clone(), hot_cfg, &roster).unwrap();
    hot_world.weather_mut().track_wetness = 0.0;
    hot_world.weather_mut().track_temp_c = 55.0;

    for tick in 0..1800_u32 {
        let steer = if tick % 2 == 0 { 1.0 } else { -1.0 };
        let actions = [CarAction {
            throttle: 1.0,
            brake: 1.0,
            steer,
            drs_request: true,
        }; NUM_CARS];
        let frame = hot_world.step(&actions);
        for c in &frame.cars {
            assert!(c.tyre_temp_c.is_finite() && c.tyre_temp_c >= 0.0);
            assert!(
                (MIN_TYRE_TEMP_C..=MAX_TYRE_TEMP_C).contains(&c.tyre_temp_c),
                "extreme heat temp out of bounds on car {}: {}",
                c.car_id,
                c.tyre_temp_c
            );
            assert!(c.tyre_wear.is_finite() && (0.0..=1.0).contains(&c.tyre_wear));
            let tyre = &hot_world.cars()[c.car_id].vehicle.tyres;
            assert!(tyre.effective_grip(0.0, c.speed_mps) > 0.15);
            assert!(tyre.thermal_grip_multiplier() > 0.15);
        }
    }

    // Scenario B: Extreme Cold (5 C asphalt, Cold preset, Hard, Conservative, low speed).
    let cold_cfg = SessionConfig {
        game_mode: GameMode::QuickRace,
        difficulty: Difficulty::Medium,
        lap_preset: LapPreset::Laps10,
        weather_config: WeatherConfig::QuickRace {
            preset: WeatherPreset::Cold,
            dynamic_weather: false,
        },
        player_car_id: 0,
        race_seed: 7070,
        strategies: [PreRaceStrategy {
            starting_tyre: TyreCompound::Hard,
            directive: TacticalDirective::Manual {
                tempo: TempoMode::Conservative,
                focus: TacticalFocus::Defensive,
            },
        }; NUM_CARS],
    };
    let mut cold_world = SimWorld::from_session_config(track, cold_cfg, &roster).unwrap();
    cold_world.weather_mut().track_temp_c = 5.0;

    for _ in 0..1800_u32 {
        let actions = [CarAction {
            throttle: 0.12,
            brake: 0.0,
            steer: 0.0,
            drs_request: false,
        }; NUM_CARS];
        let frame = cold_world.step(&actions);
        for c in &frame.cars {
            assert!(c.tyre_temp_c.is_finite() && c.tyre_temp_c >= 0.0);
            assert!((MIN_TYRE_TEMP_C..=MAX_TYRE_TEMP_C).contains(&c.tyre_temp_c));
            assert!(c.tyre_wear.is_finite() && (0.0..=1.0).contains(&c.tyre_wear));
            let tyre = &cold_world.cars()[c.car_id].vehicle.tyres;
            assert!(tyre.effective_grip(0.0, c.speed_mps) > 0.15);
            assert!(tyre.thermal_grip_multiplier() > 0.15);
        }
    }

    // Comparative compound checks: Soft at 50 C heats & wears faster than Hard; Hard at 15 C grains harder.
    let mut soft_50 = TyreState::new(TyreCompound::Soft, 90.0);
    let mut hard_50 = TyreState::new(TyreCompound::Hard, 90.0);
    for _ in 0..3600 {
        soft_50.update(FIXED_DT, 1.1, 10_000.0, 0.10, 0.0, 65.0, 34.0, 50.0, 0.0);
        hard_50.update(FIXED_DT, 1.1, 10_000.0, 0.10, 0.0, 65.0, 34.0, 50.0, 0.0);
    }
    assert!(soft_50.temp_c > hard_50.temp_c);
    assert!(soft_50.wear > hard_50.wear * 2.0);

    let mut soft_15 = TyreState::new(TyreCompound::Soft, 40.0);
    let mut hard_15 = TyreState::new(TyreCompound::Hard, 40.0);
    for _ in 0..1800 {
        soft_15.update(FIXED_DT, 0.9, 6_000.0, 0.08, 0.0, 50.0, 10.0, 15.0, 0.0);
        hard_15.update(FIXED_DT, 0.9, 6_000.0, 0.08, 0.0, 50.0, 10.0, 15.0, 0.0);
    }
    assert!(
        hard_15.thermal_grip_multiplier() < soft_15.thermal_grip_multiplier(),
        "Hard should suffer steeper cold-graining penalty at 15 C: hard={} soft={}",
        hard_15.thermal_grip_multiplier(),
        soft_15.thermal_grip_multiplier()
    );
}

#[test]
fn audit3_weather_scaling_override_leakage_and_desert_floor() {
    let track = load_monza_track();

    // 1. Desert ClimateProfile must normalize and enforce rain floor >= 0.02 (TEMUAN 1).
    let mut desert = ClimateProfile {
        calendar_month: 3,
        season_round: 1,
        climate_zone: ClimateZone::Desert,
        session_time: SessionTime::Night,
        full_race_laps: 57,
        ambient_temp_range_c: [24.0, 32.0],
        solar_heating_delta_c: [2.0, 6.0],
        prob_dry_stable: 1.0,
        prob_dry_to_wet: 0.0,
        prob_wet_to_dry: 0.0,
        prob_changeable: 0.0,
    };
    desert
        .validate_and_normalize()
        .expect("desert ClimateProfile must normalize with rain floor >= 0.02");
    let rain_total = desert.prob_dry_to_wet + desert.prob_wet_to_dry + desert.prob_changeable;
    let total_prob = desert.prob_dry_stable + rain_total;
    assert!(rain_total + 1e-6 >= MIN_RAIN_EVENT_PROB_FLOOR);
    assert!((total_prob - 1.0).abs() < 1e-5);

    // 2. DryToWet and WetToDry across Laps5, Laps10, Full (53).
    for preset in [LapPreset::Laps5, LapPreset::Laps10, LapPreset::Full] {
        let laps = preset.resolve_laps(track.climate_profile.full_race_laps);
        let mut saw_d2w = false;
        let mut saw_w2d = false;
        for seed in 0..80_u64 {
            let mut ws = WeatherState::from_climate(
                seed,
                track.climate_profile,
                WeatherConfig::CareerAuto,
                laps,
            );
            if ws.regime == WeatherRegime::DryToWet && !saw_d2w {
                let onset = ws
                    .keyframes()
                    .iter()
                    .find(|(_, c, _)| c.is_rain())
                    .map(|(p, _, _)| *p)
                    .expect("DryToWet must contain rain keyframe");
                assert!(
                    (0.25..=0.80).contains(&onset),
                    "invalid DryToWet onset {onset}"
                );
                let total_sim_sec = laps as f32 * 82.0;
                let steps = 1000_usize;
                let dt = total_sim_sec / steps as f32;
                for step in 0..steps {
                    let p = step as f32 / steps as f32;
                    ws.step_with_progress(dt, step as f64 * dt as f64, p, 10);
                }
                assert!(
                    ws.track_wetness > 0.25,
                    "DryToWet failed to wet track for laps={laps}"
                );
                saw_d2w = true;
            }
            if ws.regime == WeatherRegime::WetToDry && !saw_w2d {
                let start_w = ws.track_wetness;
                let stop = ws
                    .keyframes()
                    .iter()
                    .find(|(p, c, _)| *p > 0.0 && !c.is_rain())
                    .map(|(p, _, _)| *p)
                    .expect("WetToDry must contain dry keyframe");
                assert!(
                    (0.20..=0.65).contains(&stop),
                    "invalid WetToDry stop {stop}"
                );
                let total_sim_sec = laps as f32 * 82.0;
                let steps = 1000_usize;
                let dt = total_sim_sec / steps as f32;
                for step in 0..steps {
                    let p = step as f32 / steps as f32;
                    ws.step_with_progress(dt, step as f64 * dt as f64, p, 10);
                }
                assert!(
                    ws.track_wetness < start_w - 0.15,
                    "WetToDry failed to dry track for laps={laps}: start={start_w} end={}",
                    ws.track_wetness
                );
                saw_w2d = true;
            }
            if saw_d2w && saw_w2d {
                break;
            }
        }
        assert!(saw_d2w && saw_w2d, "missing regimes for laps={laps}");
    }

    // 3. QuickRace dynamic_weather: false must lock condition & radar on all 4 presets even on Night tracks (TEMUAN 2b).
    let night_climate = desert;
    for (preset, expected_cond) in [
        (WeatherPreset::Rain, WeatherCondition::LightRain),
        (WeatherPreset::Normal, WeatherCondition::Clear),
        (WeatherPreset::Hot, WeatherCondition::Clear),
        (WeatherPreset::Cold, WeatherCondition::Overcast),
    ] {
        let mut ws = WeatherState::from_climate(
            1234,
            night_climate,
            WeatherConfig::QuickRace {
                preset,
                dynamic_weather: false,
            },
            10,
        );
        if preset == WeatherPreset::Hot {
            assert!(
                ws.track_temp_c > 45.0,
                "WeatherPreset::Hot leaked Night track solar envelope: track_temp_c={}",
                ws.track_temp_c
            );
        }
        for tick in 0..1800_u32 {
            let p = tick as f32 / 1800.0;
            ws.step_with_progress(FIXED_DT, tick as f64 * FIXED_DT as f64, p, 10);
            assert_eq!(
                ws.condition, expected_cond,
                "locked preset {preset:?} leaked at tick {tick}"
            );
            if !expected_cond.is_rain() {
                assert_eq!(ws.track_wetness, 0.0);
                for step in &ws.radar.steps {
                    assert!(
                        !step.predicted_condition.is_rain(),
                        "locked dry preset {preset:?} leaked phantom rain on radar: {step:?}"
                    );
                }
            }
        }
    }

    // 4. QuickRace dry presets with dynamic_weather: true MUST start dry at tick 0 (TEMUAN 2a).
    for preset in [
        WeatherPreset::Normal,
        WeatherPreset::Cold,
        WeatherPreset::Hot,
    ] {
        for seed in 0..200_u64 {
            let ws = WeatherState::from_climate(
                seed,
                track.climate_profile,
                WeatherConfig::QuickRace {
                    preset,
                    dynamic_weather: true,
                },
                10,
            );
            assert!(
                !ws.condition.is_rain() && ws.track_wetness == 0.0,
                "QuickRace {preset:?} dynamic_weather=true started wet on seed={seed}: cond={:?} w={}",
                ws.condition,
                ws.track_wetness
            );
        }
    }
}

#[test]
fn audit4_observation_and_strategy_integrity() {
    let archetypes = [
        DriverArchetype::ApexQualifier,
        DriverArchetype::LateBraker,
        DriverArchetype::TyreWhisperer,
        DriverArchetype::RainMaster,
        DriverArchetype::IronDefender,
        DriverArchetype::SmoothAllRounder,
    ];
    let mut directives = Vec::new();
    for tempo in [
        TempoMode::Conservative,
        TempoMode::Balanced,
        TempoMode::Aggressive,
    ] {
        for focus in [TacticalFocus::Attacking, TacticalFocus::Defensive] {
            directives.push(TacticalDirective::Manual { tempo, focus });
        }
    }
    directives.push(TacticalDirective::Auto);

    let ctx = AutoDirectiveContext {
        tyre_remaining_life: 0.40,
        tyre_temp_c: 118.0,
        tyre_optimal_max_c: 115.0,
        position: 4,
        race_progress: 0.72,
        track_wetness: 0.15,
    };

    for arch in archetypes {
        let base = arch.style_vec_for_car(0);
        for &dir in &directives {
            let eff = compute_effective_style_vec(base, dir, Some(ctx));
            for v in eff {
                assert!(v.is_finite() && (0.0..=1.0).contains(&v));
            }
        }
    }

    // Switching directive mutates CarObservation cleanly.
    let track = load_monza_track();
    let roster = RosterManager::default_f1_roster()
        .resolve_grid(Some(0), None)
        .unwrap();
    let mut world = SimWorld::new(track.clone(), 5151);
    world
        .set_car_directive(
            0,
            TacticalDirective::Manual {
                tempo: TempoMode::Conservative,
                focus: TacticalFocus::Defensive,
            },
        )
        .unwrap();
    let obs_cons = world.observe_car(0);
    world
        .set_car_directive(
            0,
            TacticalDirective::Manual {
                tempo: TempoMode::Aggressive,
                focus: TacticalFocus::Attacking,
            },
        )
        .unwrap();
    let obs_agg = world.observe_car(0);
    assert!(obs_cons.is_valid() && obs_agg.is_valid());
    assert!(obs_agg.effective_style_vec()[0] > obs_cons.effective_style_vec()[0] + 0.15);
    assert!(obs_agg.effective_style_vec()[1] < obs_cons.effective_style_vec()[1] - 0.15);

    // Rigid transform invariance on full 31-dim CarObservation.
    let xform = track.transformed([-2400.0, 1850.0], 1.42);
    let cfg = SessionConfig {
        game_mode: GameMode::Career,
        difficulty: Difficulty::Hard,
        lap_preset: LapPreset::Laps10,
        weather_config: WeatherConfig::CareerAuto,
        player_car_id: 0,
        race_seed: 9191,
        strategies: [PreRaceStrategy::default(); NUM_CARS],
    };
    let w_a = SimWorld::from_session_config(track, cfg.clone(), &roster).unwrap();
    let w_b = SimWorld::from_session_config(xform, cfg, &roster).unwrap();
    let oa = w_a.observe_car(0);
    let ob = w_b.observe_car(0);
    assert_eq!(oa.values.len(), OBS_DIM);
    for i in 0..OBS_DIM {
        assert!(oa.values[i].is_finite() && ob.values[i].is_finite());
        assert!(
            (oa.values[i] - ob.values[i]).abs() < 5e-3,
            "OBS_DIM feature {i} leaked world coords: {} vs {}",
            oa.values[i],
            ob.values[i]
        );
    }
}

#[test]
fn audit5_determinism_3600_ticks_and_hash_completeness() {
    let track = load_monza_track();
    let controller = SimpleTestController::new();
    let ov = PlayerCharacterOverride {
        archetype: DriverArchetype::RainMaster,
        name: "Raka Wijaya".into(),
        country_code: "IDN".into(),
        preferred_number: 1,
        short_code: "WIJ".into(),
    };
    let roster = load_roster_from_path(&roster_path())
        .unwrap()
        .resolve_grid(Some(0), Some(&ov))
        .unwrap();

    let cfg = SessionConfig {
        game_mode: GameMode::Career,
        difficulty: Difficulty::Hard,
        lap_preset: LapPreset::Laps15,
        weather_config: WeatherConfig::CareerAuto,
        player_car_id: 0,
        race_seed: 202616,
        strategies: [PreRaceStrategy {
            starting_tyre: TyreCompound::Medium,
            directive: TacticalDirective::Auto,
        }; NUM_CARS],
    };

    let mut w1 = SimWorld::from_session_config(track.clone(), cfg.clone(), &roster).unwrap();
    let mut w2 = SimWorld::from_session_config(track.clone(), cfg.clone(), &roster).unwrap();

    for tick in 1..=3600_u32 {
        let a1 = controller.compute_actions(&w1);
        let a2 = controller.compute_actions(&w2);
        let f1 = w1.step(&a1);
        let f2 = w2.step(&a2);
        if tick == 1800 || tick == 3600 {
            assert_eq!(
                w1.state_hash(),
                w2.state_hash(),
                "state_hash diverged at tick {tick}"
            );
            assert_eq!(
                serde_json::to_string(&f1).unwrap(),
                serde_json::to_string(&f2).unwrap(),
                "TelemetryFrame JSON diverged at tick {tick}"
            );
        }
    }

    // Verify state_hash distinguishes game_mode, lap_preset, and player_car_id (TEMUAN 4).
    let mut cfg_quick = cfg.clone();
    cfg_quick.game_mode = GameMode::QuickRace;
    let w_quick = SimWorld::from_session_config(track.clone(), cfg_quick, &roster).unwrap();
    let w_career = SimWorld::from_session_config(track.clone(), cfg.clone(), &roster).unwrap();
    assert_ne!(
        w_quick.state_hash(),
        w_career.state_hash(),
        "state_hash collided across game_mode"
    );

    let mut cfg_full = cfg.clone();
    cfg_full.lap_preset = LapPreset::Full;
    let w_full = SimWorld::from_session_config(track.clone(), cfg_full, &roster).unwrap();
    assert_ne!(
        w_career.state_hash(),
        w_full.state_hash(),
        "state_hash collided across lap_preset"
    );

    let mut cfg_pid = cfg;
    cfg_pid.player_car_id = 5;
    let w_pid = SimWorld::from_session_config(track, cfg_pid, &roster).unwrap();
    assert_ne!(
        w_career.state_hash(),
        w_pid.state_hash(),
        "state_hash collided across player_car_id"
    );
}
