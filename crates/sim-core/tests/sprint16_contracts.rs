mod common;

use std::path::Path;

use common::load_monza_track;
use sim_core::{
    compute_effective_style_vec, generate_ai_strategies, generate_ai_strategies_with_temp,
    load_roster_from_path, load_roster_from_str, load_track_from_str, AutoDirectiveContext,
    CarAction, ClimateZone, Difficulty, DriverArchetype, GameMode, LapPreset,
    PlayerCharacterOverride, PreRaceStrategy, RadarForecastStep, RosterManager, SessionConfig,
    SessionTime, SimError, SimWorld, TCamColor, TacticalDirective, TacticalFocus, TelemetryFrame,
    TempoMode, TyreCompound, TyreState, WeatherCondition, WeatherConfig, WeatherPreset,
    WeatherRadar, WeatherRegime, WeatherState, FIXED_DT, MAX_TYRE_TEMP_C, MIN_TYRE_TEMP_C,
    NUM_CARS, NUM_TEAMS, OBS_DIM, RETIRED_CAR_NUMBER,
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
fn roster_asset_matches_specification_and_loader_rejects_bad_inputs() {
    let roster = load_roster_from_path(&roster_path()).expect("load assets/roster.json");
    let default_roster = RosterManager::default_f1_roster();

    assert_eq!(roster.teams().len(), NUM_TEAMS);
    assert_eq!(roster.drivers().len(), NUM_CARS);
    assert_eq!(roster.tcam_colors().primary_hex, "#111111");
    assert_eq!(roster.tcam_colors().secondary_hex, "#E8FF00");
    assert_eq!(roster.teams(), default_roster.teams());
    assert_eq!(roster.drivers(), default_roster.drivers());

    // Path traversal & unsafe path checks.
    assert!(matches!(
        load_roster_from_path(Path::new("../assets/roster.json")),
        Err(SimError::InvalidPath(_))
    ));
    assert!(matches!(
        load_roster_from_path(Path::new("")),
        Err(SimError::InvalidPath(_))
    ));
    assert!(matches!(
        load_roster_from_path(Path::new("assets/roster\0.json")),
        Err(SimError::InvalidPath(_))
    ));

    let raw = std::fs::read_to_string(roster_path()).expect("read roster.json");
    let base: serde_json::Value = serde_json::from_str(&raw).expect("parse roster.json");

    // Wrong team count.
    let mut bad_teams = base.clone();
    bad_teams["teams"].as_array_mut().unwrap().pop();
    assert!(matches!(
        load_roster_from_str(&bad_teams.to_string()),
        Err(SimError::InvalidRoster(_))
    ));

    // Wrong driver count.
    let mut bad_drivers = base.clone();
    bad_drivers["drivers"].as_array_mut().unwrap().pop();
    assert!(matches!(
        load_roster_from_str(&bad_drivers.to_string()),
        Err(SimError::InvalidRoster(_))
    ));

    // Invalid hex color.
    let mut bad_hex = base.clone();
    bad_hex["teams"][0]["livery"]["primary_hex"] = serde_json::json!("#D91E2");
    assert!(matches!(
        load_roster_from_str(&bad_hex.to_string()),
        Err(SimError::InvalidRoster(_))
    ));

    // Retired #17 and out-of-range numbers.
    for illegal_num in [0_u8, RETIRED_CAR_NUMBER, 100_u8] {
        let mut bad_num = base.clone();
        bad_num["drivers"][0]["preferred_number"] = serde_json::json!(illegal_num);
        assert!(matches!(
            load_roster_from_str(&bad_num.to_string()),
            Err(SimError::InvalidRoster(_))
        ));
    }

    // Illegal short code.
    let mut bad_code = base;
    bad_code["drivers"][0]["short_code"] = serde_json::json!("mo1");
    assert!(matches!(
        load_roster_from_str(&bad_code.to_string()),
        Err(SimError::InvalidRoster(_))
    ));
}

#[test]
fn roster_resolve_grid_validates_override_and_resolves_conflicts_deterministically() {
    let roster = load_roster_from_path(&roster_path()).expect("load assets/roster.json");

    for bad_num in [0_u8, RETIRED_CAR_NUMBER, 100_u8] {
        let ov = PlayerCharacterOverride {
            archetype: DriverArchetype::ApexQualifier,
            name: "Alex Driver".into(),
            country_code: "ITA".into(),
            preferred_number: bad_num,
            short_code: "ALX".into(),
        };
        assert!(matches!(
            roster.resolve_grid(Some(0), Some(&ov)),
            Err(SimError::InvalidRoster(_))
        ));
    }

    for bad_code in ["ab", "ABCD", "a1b", "ab!"] {
        let ov = PlayerCharacterOverride {
            archetype: DriverArchetype::LateBraker,
            name: "Alex Driver".into(),
            country_code: "ITA".into(),
            preferred_number: 44,
            short_code: bad_code.into(),
        };
        assert!(matches!(
            roster.resolve_grid(Some(0), Some(&ov)),
            Err(SimError::InvalidRoster(_))
        ));
    }

    let bad_name = PlayerCharacterOverride {
        archetype: DriverArchetype::RainMaster,
        name: "   ".into(),
        country_code: "IDN".into(),
        preferred_number: 44,
        short_code: "ALX".into(),
    };
    assert!(roster.resolve_grid(Some(0), Some(&bad_name)).is_err());

    let long_name = PlayerCharacterOverride {
        archetype: DriverArchetype::RainMaster,
        name: "A".repeat(49),
        country_code: "IDN".into(),
        preferred_number: 44,
        short_code: "ALX".into(),
    };
    assert!(roster.resolve_grid(Some(0), Some(&long_name)).is_err());

    // Force conflict: player on car_id=0 takes car_id=4's preferred number (#1).
    let ov = PlayerCharacterOverride {
        archetype: DriverArchetype::RainMaster,
        name: "Bima Kusuma".into(),
        country_code: "IDN".into(),
        preferred_number: 1,
        short_code: "KUS".into(),
    };
    let grid1 = roster
        .resolve_grid(Some(0), Some(&ov))
        .expect("resolve grid");
    let grid2 = roster
        .resolve_grid(Some(0), Some(&ov))
        .expect("resolve grid");
    assert_eq!(grid1, grid2);

    assert_eq!(grid1[0].car_number, 1);
    assert_eq!(grid1[0].short_code, "KUS");
    assert_eq!(grid1[0].country_code, "IDN");
    assert_eq!(grid1[0].archetype, DriverArchetype::RainMaster);
    assert!(grid1[0].is_player);
    // NPC car_id=4 (#1) shifts to smallest unused in 2..=99 skipping #17 -> #2.
    assert_eq!(grid1[4].car_number, 2);

    let mut seen = [false; 100];
    for d in &grid1 {
        assert_ne!(d.car_number, RETIRED_CAR_NUMBER);
        assert!((1..=99).contains(&d.car_number));
        assert!(!seen[d.car_number as usize]);
        seen[d.car_number as usize] = true;
        assert_eq!(grid1[d.teammate_car_id].teammate_car_id, d.car_id);
        let expected_tcam = if d.car_id % 2 == 0 {
            TCamColor::Primary
        } else {
            TCamColor::Secondary
        };
        assert_eq!(d.tcam_color, expected_tcam);
    }
}

#[test]
fn monza_climate_profile_and_validator_rules() {
    let track = load_monza_track();
    let cp = track.climate_profile;
    assert_eq!(cp.calendar_month, 9);
    assert_eq!(cp.season_round, 16);
    assert_eq!(cp.climate_zone, ClimateZone::Mediterranean);
    assert_eq!(cp.session_time, SessionTime::Afternoon);
    assert_eq!(cp.full_race_laps, 53);
    assert_eq!(cp.ambient_temp_range_c, [22.0, 30.0]);
    assert_eq!(cp.solar_heating_delta_c, [12.0, 20.0]);
    let rain_sum = cp.prob_dry_to_wet + cp.prob_wet_to_dry + cp.prob_changeable;
    assert!((rain_sum - 0.18).abs() < 1e-4);

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .join("assets")
        .join("tracks")
        .join("monza.json");
    let raw = std::fs::read_to_string(path).expect("read monza.json");
    let base: serde_json::Value = serde_json::from_str(&raw).expect("parse monza.json");

    let mut bad_sum = base.clone();
    bad_sum["climate_profile"]["prob_dry_stable"] = serde_json::json!(0.95);
    assert!(matches!(
        load_track_from_str(&bad_sum.to_string()),
        Err(SimError::InvalidTrack(_))
    ));

    let mut low_rain_floor = base.clone();
    low_rain_floor["climate_profile"]["prob_dry_stable"] = serde_json::json!(0.99);
    low_rain_floor["climate_profile"]["prob_dry_to_wet"] = serde_json::json!(0.005);
    low_rain_floor["climate_profile"]["prob_wet_to_dry"] = serde_json::json!(0.003);
    low_rain_floor["climate_profile"]["prob_changeable"] = serde_json::json!(0.002);
    let normalized_track =
        load_track_from_str(&low_rain_floor.to_string()).expect("normalize rain floor");
    let np = normalized_track.climate_profile;
    let np_rain = np.prob_dry_to_wet + np.prob_wet_to_dry + np.prob_changeable;
    assert!(np_rain + 1e-6 >= sim_core::MIN_RAIN_EVENT_PROB_FLOOR);
    assert!((np.prob_dry_stable + np_rain - 1.0).abs() < 1e-5);

    let mut bad_range = base;
    bad_range["climate_profile"]["ambient_temp_range_c"] = serde_json::json!([35.0, 20.0]);
    assert!(matches!(
        load_track_from_str(&bad_range.to_string()),
        Err(SimError::InvalidTrack(_))
    ));
}

#[test]
fn tyre_thermal_curves_differentiate_cool_hot_and_drying_line() {
    let dt = 1.0 / 60.0;

    // 1. Cool asphalt (< 28 C): Soft warms faster and outperforms cold-graining Hard.
    let mut soft_cool = TyreState::new(TyreCompound::Soft, 55.0);
    let mut hard_cool = TyreState::new(TyreCompound::Hard, 55.0);
    for _ in 0..3600 {
        soft_cool.update(dt, 1.1, 10_000.0, 0.10, 0.0, 65.0, 16.0, 22.0, 0.0);
        hard_cool.update(dt, 1.1, 10_000.0, 0.10, 0.0, 65.0, 16.0, 22.0, 0.0);
    }
    assert!(soft_cool.temp_c > hard_cool.temp_c + 10.0);
    assert!(hard_cool.temp_c < TyreCompound::Hard.spec().cold_graining_threshold_c);
    assert!(soft_cool.effective_grip(0.0, 65.0) > hard_cool.effective_grip(0.0, 65.0) + 0.12);

    // 2. Hot asphalt (> 45 C): Soft overheats & blisters, Hard stays durable.
    let mut soft_hot = TyreState::new(TyreCompound::Soft, 100.0);
    let mut hard_hot = TyreState::new(TyreCompound::Hard, 100.0);
    for _ in 0..5400 {
        soft_hot.update(dt, 1.1, 10_000.0, 0.10, 0.0, 65.0, 35.0, 52.0, 0.0);
        hard_hot.update(dt, 1.1, 10_000.0, 0.10, 0.0, 65.0, 35.0, 52.0, 0.0);
    }
    assert!(soft_hot.temp_c > TyreCompound::Soft.spec().overheat_blister_threshold_c);
    assert!(soft_hot.wear > hard_hot.wear * 2.5);
    assert!((TyreCompound::Hard.spec().optimal_temp_min_c
        ..=TyreCompound::Hard.spec().optimal_temp_max_c)
        .contains(&hard_hot.temp_c));

    // 3. Intermediate & FullWet overheat rapidly on drying line (track_wetness < 0.15).
    for compound in [TyreCompound::Intermediate, TyreCompound::FullWet] {
        let mut wet_on_dry = TyreState::new(compound, compound.optimal_temp_midpoint_c());
        let mut wet_in_rain = TyreState::new(compound, compound.optimal_temp_midpoint_c());
        for _ in 0..1800 {
            wet_on_dry.update(dt, 1.1, 9_000.0, 0.09, 0.0, 68.0, 24.0, 38.0, 0.05);
            wet_in_rain.update(dt, 1.1, 9_000.0, 0.09, 0.0, 68.0, 18.0, 20.0, 0.65);
        }
        assert!(
            wet_on_dry.temp_c > compound.spec().overheat_blister_threshold_c,
            "{compound:?} failed to overheat on drying line: {} C",
            wet_on_dry.temp_c
        );
        assert!(wet_on_dry.wear > wet_in_rain.wear * 2.0);
        assert!(wet_on_dry.temp_c <= MAX_TYRE_TEMP_C && wet_on_dry.temp_c >= MIN_TYRE_TEMP_C);
        assert!(wet_on_dry.effective_grip(0.05, 68.0) > 0.15);
    }
}

#[test]
fn lap_presets_quick_race_overrides_and_radar_accuracy() {
    let track = load_monza_track();
    let full = track.climate_profile.full_race_laps;
    assert_eq!(LapPreset::Laps5.resolve_laps(full), 5);
    assert_eq!(LapPreset::Laps7.resolve_laps(full), 7);
    assert_eq!(LapPreset::Laps10.resolve_laps(full), 10);
    assert_eq!(LapPreset::Laps15.resolve_laps(full), 15);
    assert_eq!(LapPreset::Full.resolve_laps(full), 53);

    // QuickRace dynamic_weather == false locks condition & wetness.
    let mut locked = WeatherState::from_climate(
        42,
        track.climate_profile,
        WeatherConfig::QuickRace {
            preset: WeatherPreset::Hot,
            dynamic_weather: false,
        },
        10,
    );
    assert_eq!(locked.regime, WeatherRegime::StaticLocked);
    assert_eq!(locked.condition, WeatherCondition::Clear);
    let init_track_temp = locked.track_temp_c;
    assert!(init_track_temp > 45.0);
    for tick in 0..3600 {
        let p = tick as f32 / 3600.0;
        locked.step_with_progress(FIXED_DT, tick as f64 * FIXED_DT as f64, p, 10);
    }
    assert_eq!(locked.condition, WeatherCondition::Clear);
    assert_eq!(locked.track_wetness, 0.0);

    // QuickRace Cold stays cool.
    let cold = WeatherState::from_climate(
        42,
        track.climate_profile,
        WeatherConfig::QuickRace {
            preset: WeatherPreset::Cold,
            dynamic_weather: false,
        },
        5,
    );
    assert!(cold.track_temp_c < 25.0);

    // Dynamic weather scales across Laps5 and Full so DryToWet/WetToDry actually transition.
    for laps in [5_u16, 53_u16] {
        let mut saw_wet = false;
        for seed in 0..40_u64 {
            let mut ws = WeatherState::from_climate(
                seed,
                track.climate_profile,
                WeatherConfig::CareerAuto,
                laps,
            );
            if ws.regime == WeatherRegime::DryToWet {
                for step in 0..240 {
                    let p = step as f32 / 240.0;
                    ws.step_with_progress(0.5, step as f64 * 0.5, p, 10);
                }
                if ws.track_wetness > 0.25 {
                    saw_wet = true;
                    break;
                }
            }
        }
        assert!(saw_wet, "expected DryToWet to wet track for laps={laps}");
    }

    // WeatherRadar accuracy decays monotonically from ~85% at +2 laps to ~55% at +5 laps.
    let samples = 500_usize;
    let mut hits = [0_usize; 5];
    for seed in 0..samples as u64 {
        let ws = WeatherState::from_climate(
            seed * 17 + 3,
            track.climate_profile,
            WeatherConfig::CareerAuto,
            20,
        );
        for i in 0..5 {
            let offset = (i + 1) as f32 / 20.0;
            let (truth, _) = ws.scheduled_target_at_progress(offset);
            if ws.radar.steps[i].predicted_condition == truth {
                hits[i] += 1;
            }
        }
    }
    let acc2 = hits[1] as f32 / samples as f32;
    let acc5 = hits[4] as f32 / samples as f32;
    assert!(
        (0.75..=0.95).contains(&acc2),
        "unexpected +2 lap radar accuracy: {acc2:.3}"
    );
    assert!(
        (0.45..=0.68).contains(&acc5),
        "unexpected +5 lap radar accuracy: {acc5:.3}"
    );
    assert!(acc2 > acc5);
}

#[test]
fn strategy_contracts_and_session_world_telemetry_integration() {
    let track = load_monza_track();
    let roster = load_roster_from_path(&roster_path())
        .expect("load roster.json")
        .resolve_grid(Some(0), None)
        .expect("resolve grid");

    // Auto directive adapts deterministically to hot/worn tyres.
    let base = [0.60, 0.50, 0.60, 0.60, 0.55];
    let auto_cool = compute_effective_style_vec(
        base,
        TacticalDirective::Auto,
        Some(AutoDirectiveContext {
            tyre_remaining_life: 0.70,
            tyre_temp_c: 100.0,
            tyre_optimal_max_c: 115.0,
            position: 8,
            race_progress: 0.90,
            track_wetness: 0.0,
        }),
    );
    let auto_hot = compute_effective_style_vec(
        base,
        TacticalDirective::Auto,
        Some(AutoDirectiveContext {
            tyre_remaining_life: 0.25,
            tyre_temp_c: 132.0,
            tyre_optimal_max_c: 115.0,
            position: 3,
            race_progress: 0.70,
            track_wetness: 0.0,
        }),
    );
    assert!(auto_hot[1] > auto_cool[1]);
    assert!(auto_hot[0] < auto_cool[0]);

    // Difficulty strategist differentiation on hot asphalt and light rain.
    let clear_radar = WeatherRadar::default();
    let easy_hot = generate_ai_strategies_with_temp(Difficulty::Easy, 50.0, &clear_radar, 20, 99);
    let hard_hot = generate_ai_strategies_with_temp(Difficulty::Hard, 50.0, &clear_radar, 20, 99);
    assert_eq!(easy_hot[0].starting_tyre, TyreCompound::Soft);
    assert_eq!(hard_hot[0].starting_tyre, TyreCompound::Hard);

    let rain_radar = WeatherRadar {
        steps: std::array::from_fn(|i| RadarForecastStep {
            lap_offset: (i + 1) as u8,
            predicted_condition: WeatherCondition::LightRain,
            rain_probability: 0.80,
            confidence: 0.85,
        }),
    };
    let easy_wet = generate_ai_strategies(Difficulty::Easy, &track, &rain_radar, 10, 77);
    let hard_wet = generate_ai_strategies(Difficulty::Hard, &track, &rain_radar, 10, 77);
    assert_eq!(easy_wet[0].starting_tyre, TyreCompound::Soft);
    assert_eq!(hard_wet[0].starting_tyre, TyreCompound::Intermediate);

    // Full SessionConfig -> SimWorld -> TelemetryFrame & CarObservation (OBS_DIM = 31).
    let mut strategies = hard_hot;
    strategies[0] = PreRaceStrategy {
        starting_tyre: TyreCompound::Soft,
        directive: TacticalDirective::Manual {
            tempo: TempoMode::Aggressive,
            focus: TacticalFocus::Attacking,
        },
    };
    strategies[1] = PreRaceStrategy {
        starting_tyre: TyreCompound::Medium,
        directive: TacticalDirective::Auto,
    };

    let cfg = SessionConfig {
        game_mode: GameMode::QuickRace,
        difficulty: Difficulty::Hard,
        lap_preset: LapPreset::Laps10,
        weather_config: WeatherConfig::QuickRace {
            preset: WeatherPreset::Normal,
            dynamic_weather: true,
        },
        player_car_id: 0,
        race_seed: 202606,
        strategies,
    };

    let mut w1 =
        SimWorld::from_session_config(track.clone(), cfg.clone(), &roster).expect("build world 1");
    let mut w2 = SimWorld::from_session_config(track, cfg, &roster).expect("build world 2");

    let idle = [CarAction::default(); NUM_CARS];
    let f1 = w1.step(&idle);
    let f2 = w2.step(&idle);

    assert_eq!(w1.state_hash(), w2.state_hash());
    assert_eq!(f1.difficulty, Difficulty::Hard);
    assert_eq!(f1.lap_preset, LapPreset::Laps10);
    assert_eq!(f1.total_laps, 10);
    assert_eq!(f1.ambient_temp_c, f1.weather.ambient_temp_c);
    assert_eq!(f1.track_temp_c, f1.weather.track_temp_c);
    assert_eq!(f1.weather_state, f1.weather.weather_condition);
    assert_eq!(f1.weather_radar, f2.weather_radar);
    assert_eq!(f1.cars[0].car_number, 12);
    assert_eq!(f1.cars[0].tyre_compound, TyreCompound::Soft);
    assert_eq!(
        f1.cars[0].tactical_directive,
        TacticalDirective::Manual {
            tempo: TempoMode::Aggressive,
            focus: TacticalFocus::Attacking,
        }
    );

    let obs0 = w1.observe_car(0);
    assert_eq!(obs0.values.len(), OBS_DIM);
    assert!(obs0.is_valid());
    assert_eq!(obs0.effective_style_vec(), f1.cars[0].effective_style_vec);
    assert!((obs0.track_temp_norm() - f1.track_temp_c / 65.0).abs() < 1e-5);
    assert!((obs0.ambient_temp_norm() - f1.ambient_temp_c / 50.0).abs() < 1e-5);

    let json = serde_json::to_string(&f1).expect("serialize TelemetryFrame");
    let decoded: TelemetryFrame = serde_json::from_str(&json).expect("deserialize TelemetryFrame");
    assert_eq!(decoded.lap_preset, LapPreset::Laps10);
    assert_eq!(decoded.difficulty, Difficulty::Hard);
    assert_eq!(decoded.weather_radar, f1.weather_radar);
}
