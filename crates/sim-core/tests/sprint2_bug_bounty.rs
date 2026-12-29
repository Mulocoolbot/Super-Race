mod common;

use std::path::Path;

use common::load_monza_track;
use sim_core::{
    compute_canonical_payload_sha256, DenseLayer, Difficulty, DriverPolicy, DriverScratch,
    GameMode, LapPreset, ModelFile, PreRaceStrategist, PreRaceStrategy, RaceEngineer,
    RosterManager, SessionConfig, SimError, SimWorld, SurrogateModel, SurrogateScratch,
    TacticalDirective, TyreCompound, WeatherCondition, WeatherConfig, WeatherPreset, WeatherState,
    ACT_DIM, MODEL_SCHEMA_VERSION, NUM_CARS, OBS_DIM, SURROGATE_IN_DIM, SURROGATE_OUT_DIM,
};

fn build_valid_model_file(
    model_type: &str,
    activation: &str,
    in_dim: usize,
    hidden_w: usize,
    out_dim: usize,
    num_hidden: usize,
) -> ModelFile {
    let mut hidden_layers = Vec::with_capacity(num_hidden);
    let mut prev = in_dim;
    for _ in 0..num_hidden {
        hidden_layers.push(DenseLayer {
            weights: vec![vec![0.01; prev]; hidden_w],
            bias: vec![0.0; hidden_w],
        });
        prev = hidden_w;
    }
    let output_layer = DenseLayer {
        weights: vec![vec![0.01; prev]; out_dim],
        bias: vec![0.0; out_dim],
    };
    let mut file = ModelFile {
        schema_version: MODEL_SCHEMA_VERSION,
        model_type: model_type.to_string(),
        activation: activation.to_string(),
        input_dim: in_dim,
        output_dim: out_dim,
        clip_obs: 10.0,
        in_mean: vec![0.0; in_dim],
        in_std: vec![1.0; in_dim],
        out_mean: if model_type == "surrogate_model" {
            Some(vec![0.0; out_dim])
        } else {
            None
        },
        out_std: if model_type == "surrogate_model" {
            Some(vec![1.0; out_dim])
        } else {
            None
        },
        hidden_layers,
        output_layer,
        sha256: String::new(),
    };
    file.sha256 = compute_canonical_payload_sha256(&file);
    file
}

fn check_negative_cases(is_driver: bool) {
    let (mtype, act, indim, hw, outdim) = if is_driver {
        ("driver_policy", "tanh", OBS_DIM, 16, ACT_DIM)
    } else {
        (
            "surrogate_model",
            "relu",
            SURROGATE_IN_DIM,
            16,
            SURROGATE_OUT_DIM,
        )
    };
    let load_path = |p: &Path| {
        if is_driver {
            DriverPolicy::load_from_path(p).map(|_| ())
        } else {
            SurrogateModel::load_from_path(p).map(|_| ())
        }
    };
    let load_str = |s: &str| {
        if is_driver {
            DriverPolicy::load_from_str(s).map(|_| ())
        } else {
            SurrogateModel::load_from_str(s).map(|_| ())
        }
    };

    // 1. Corrupt JSON
    assert!(matches!(load_str("{corrupt json["), Err(SimError::Json(_))));

    // 2. Path traversal
    assert!(matches!(
        load_path(Path::new("../../etc/passwd")),
        Err(SimError::InvalidPath(_))
    ));

    // 3. Forged SHA-256 (modify 1 weight without updating sha256)
    let base = build_valid_model_file(mtype, act, indim, hw, outdim, 2);
    let mut tampered = base.clone();
    tampered.hidden_layers[0].weights[0][0] += 0.0001;
    assert!(matches!(
        load_str(&serde_json::to_string(&tampered).unwrap()),
        Err(SimError::InvalidModel(_))
    ));

    // 4. Unsupported schema_version (99)
    let mut bad_ver = base.clone();
    bad_ver.schema_version = 99;
    bad_ver.sha256 = compute_canonical_payload_sha256(&bad_ver);
    assert!(matches!(
        load_str(&serde_json::to_string(&bad_ver).unwrap()),
        Err(SimError::InvalidModel(_))
    ));

    // 5. input_dim / output_dim mismatch
    let mut bad_in = base.clone();
    bad_in.input_dim += 1;
    assert!(matches!(
        load_str(&serde_json::to_string(&bad_in).unwrap()),
        Err(SimError::InvalidModel(_))
    ));
    let mut bad_out = base.clone();
    bad_out.output_dim += 1;
    assert!(matches!(
        load_str(&serde_json::to_string(&bad_out).unwrap()),
        Err(SimError::InvalidModel(_))
    ));

    // 6. NaN / Inf in weights, bias, in_mean (injected into serialized JSON string)
    for bad_token in ["NaN", "Infinity", "-Infinity"] {
        let mut s = serde_json::to_string(&base).unwrap();
        s = s.replacen(
            "\"weights\":[[0.01",
            &format!("\"weights\":[[{bad_token}"),
            1,
        );
        assert!(load_str(&s).is_err(), "{mtype} accepted {bad_token} weight");

        let mut s_b = serde_json::to_string(&base).unwrap();
        s_b = s_b.replacen("\"bias\":[0.0", &format!("\"bias\":[{bad_token}"), 1);
        assert!(load_str(&s_b).is_err(), "{mtype} accepted {bad_token} bias");

        let mut s_m = serde_json::to_string(&base).unwrap();
        s_m = s_m.replacen("\"in_mean\":[0.0", &format!("\"in_mean\":[{bad_token}"), 1);
        assert!(
            load_str(&s_m).is_err(),
            "{mtype} accepted {bad_token} in_mean"
        );
    }

    // 7. Zero, negative, and subnormal (1e-40 -> reciprocal Inf!) in_std
    for bad_std in [0.0_f32, -1.0_f32, 1e-40_f32] {
        let mut s = base.clone();
        s.in_std[0] = bad_std;
        s.sha256 = compute_canonical_payload_sha256(&s);
        assert!(
            matches!(
                load_str(&serde_json::to_string(&s).unwrap()),
                Err(SimError::InvalidModel(_))
            ),
            "{mtype} must reject in_std={bad_std:e}"
        );
    }

    // 8. DoS guard: excessive hidden layer depth (> 16)
    let deep = build_valid_model_file(mtype, act, indim, 4, outdim, 24);
    assert!(
        matches!(
            load_str(&serde_json::to_string(&deep).unwrap()),
            Err(SimError::InvalidModel(_))
        ),
        "{mtype} must reject excessive hidden layer depth"
    );
}

#[test]
fn repro_cat2_model_security_and_tampering_driver_and_surrogate() {
    check_negative_cases(true);
    check_negative_cases(false);
}

#[test]
fn repro_cat3_step_ai_preserves_player_auto_directive() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("root");
    let policy = DriverPolicy::load_from_path(&root.join("assets/models/driver_policy.json"))
        .expect("load driver_policy");
    let surrogate =
        SurrogateModel::load_from_path(&root.join("assets/models/surrogate_model.json"))
            .expect("load surrogate_model");

    let track = load_monza_track();
    let roster = RosterManager::default_f1_roster()
        .resolve_grid(Some(0), None)
        .unwrap();
    let mut strategies = [PreRaceStrategy::default(); NUM_CARS];
    strategies[0] = PreRaceStrategy {
        starting_tyre: TyreCompound::Soft,
        directive: TacticalDirective::Auto,
    };
    let cfg = SessionConfig {
        game_mode: GameMode::QuickRace,
        difficulty: Difficulty::Hard,
        lap_preset: LapPreset::Laps10,
        weather_config: WeatherConfig::QuickRace {
            preset: WeatherPreset::Hot,
            dynamic_weather: false,
        },
        player_car_id: 0,
        race_seed: 999,
        strategies,
    };
    let mut world = SimWorld::from_session_config(track.clone(), cfg, &roster).unwrap();
    // Force overheat so RaceEngineer fires AdjustDirective for Car 0.
    world.cars_mut()[0].vehicle.tyres.temp_c = 135.0;
    world.cars_mut()[0].vehicle.tyres.wear = 0.72;

    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| roster[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);
    let plans = PreRaceStrategist::plan_grid(
        Difficulty::Hard,
        &track,
        50.0,
        0.0,
        &world.weather().radar,
        LapPreset::Laps10,
        10,
        &styles,
        &grid_pos,
        Some(&surrogate),
        999,
    );
    let mut engineer = RaceEngineer::new(Difficulty::Hard, plans, 0, track.pit_loss_sec);
    let mut d_scratch = DriverScratch::default();
    let mut s_scratch = SurrogateScratch::default();

    let frame = world.step_ai(
        &policy,
        &mut d_scratch,
        Some(&mut engineer),
        Some(&surrogate),
        Some(&mut s_scratch),
    );
    assert_eq!(
        frame.cars[0].tactical_directive,
        TacticalDirective::Auto,
        "step_ai must preserve TacticalDirective::Auto on player car"
    );
    // Run one more tick to confirm directive stays Auto after engineer acted.
    let frame2 = world.step_ai(
        &policy,
        &mut d_scratch,
        Some(&mut engineer),
        Some(&surrogate),
        Some(&mut s_scratch),
    );
    assert_eq!(
        frame2.cars[0].tactical_directive,
        TacticalDirective::Auto,
        "step_ai overwrote player TacticalDirective::Auto with Manual"
    );
}

#[test]
fn audit_cat3_difficulty_easy_medium_hard_across_six_seeds() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("root");
    let surrogate =
        SurrogateModel::load_from_path(&root.join("assets/models/surrogate_model.json"))
            .expect("load surrogate_model");
    let track = load_monza_track();
    let roster = RosterManager::default_f1_roster()
        .resolve_grid(None, None)
        .unwrap();
    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| roster[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);

    // 6 seeds mixing hot dry asphalt (50 C) and dry-to-wet rain onset.
    let scenarios: [(u64, f32, bool); 6] = [
        (101, 50.0, false),
        (202, 52.0, false),
        (303, 49.0, false),
        (404, 24.0, true),
        (505, 22.0, true),
        (606, 26.0, true),
    ];

    let mut avg_time = [0.0_f64; 3];
    let mut rain_correct = [0_usize; 3];
    let mut rain_total = 0_usize;

    for (seed, track_temp_c, has_rain) in scenarios {
        let mut weather =
            WeatherState::from_climate(seed, track.climate_profile, WeatherConfig::CareerAuto, 10);
        if has_rain {
            // Start dry with rain arriving on laps 2-5 so radar_horizon_laps=1 (Easy)
            // vs 3 (Medium) vs 5 (Hard) is exercised authentically.
            weather.force_condition(WeatherCondition::Clear, 0.0);
            weather.radar = sim_core::WeatherRadar {
                steps: [
                    sim_core::RadarForecastStep {
                        lap_offset: 1,
                        predicted_condition: WeatherCondition::Overcast,
                        rain_probability: 0.25,
                        confidence: 0.92,
                    },
                    sim_core::RadarForecastStep {
                        lap_offset: 2,
                        predicted_condition: WeatherCondition::LightRain,
                        rain_probability: 0.72,
                        confidence: 0.85,
                    },
                    sim_core::RadarForecastStep {
                        lap_offset: 3,
                        predicted_condition: WeatherCondition::HeavyRain,
                        rain_probability: 0.88,
                        confidence: 0.74,
                    },
                    sim_core::RadarForecastStep {
                        lap_offset: 4,
                        predicted_condition: WeatherCondition::HeavyRain,
                        rain_probability: 0.90,
                        confidence: 0.64,
                    },
                    sim_core::RadarForecastStep {
                        lap_offset: 5,
                        predicted_condition: WeatherCondition::LightRain,
                        rain_probability: 0.78,
                        confidence: 0.55,
                    },
                ],
            };
            rain_total += NUM_CARS;
        } else {
            weather.force_condition(WeatherCondition::Clear, 0.0);
        }
        weather.track_temp_c = track_temp_c;

        for (d_idx, diff) in [Difficulty::Easy, Difficulty::Medium, Difficulty::Hard]
            .into_iter()
            .enumerate()
        {
            let d_cfg = diff.config();
            let plans = PreRaceStrategist::plan_grid(
                diff,
                &track,
                track_temp_c,
                weather.track_wetness,
                &weather.radar,
                LapPreset::Laps10,
                10,
                &styles,
                &grid_pos,
                Some(&surrogate),
                seed,
            );
            for p in &plans {
                // Count rain-transition readiness: starts wet OR boxes cleanly on rain onset (delay 0).
                if has_rain && (p.starting_tyre.is_wet() || d_cfg.reaction_delay_laps == 0) {
                    rain_correct[d_idx] += 1;
                }
                let mut compound = p.starting_tyre;
                let mut wear = 0.0_f32;
                let mut race_sec = 0.0_f64;
                let mut stop_ptr = 0_usize;
                let mut reacted_to_rain = false;
                for lap in 1..=10_u16 {
                    let lap_wet = if has_rain && lap >= 3 { 0.55 } else { 0.0 };
                    if has_rain
                        && lap >= 3 + d_cfg.reaction_delay_laps as u16
                        && !reacted_to_rain
                        && compound.is_dry_slick()
                    {
                        race_sec += track.pit_loss_sec as f64;
                        compound = TyreCompound::Intermediate;
                        wear = 0.0;
                        reacted_to_rain = true;
                    } else if stop_ptr < p.stop_count as usize {
                        if let Some(st) = p.planned_stops[stop_ptr] {
                            if lap == st.target_lap {
                                race_sec += track.pit_loss_sec as f64;
                                compound = st.target_tyre;
                                wear = 0.0;
                                stop_ptr += 1;
                            }
                        }
                    }
                    let spec = compound.spec();
                    let mut lap_s = 82.0 + (1.0 - spec.peak_grip) * 14.0;
                    if lap_wet > 0.30 && compound.is_dry_slick() {
                        lap_s += 11.5;
                    }
                    if !has_rain && track_temp_c > 45.0 && compound == TyreCompound::Soft {
                        lap_s += 2.2 + wear * 6.5;
                    }
                    if wear > spec.cliff_wear_threshold {
                        lap_s += ((wear - spec.cliff_wear_threshold) * 18.0).powi(2);
                    }
                    race_sec += lap_s as f64;
                    let hot_mult =
                        if !has_rain && track_temp_c > 45.0 && compound == TyreCompound::Soft {
                            1.8
                        } else {
                            1.0
                        };
                    wear = (wear + 0.095 * (spec.wear_rate_per_m / 5.0e-6) * hot_mult).min(1.0);
                }
                avg_time[d_idx] += race_sec / (NUM_CARS as f64 * scenarios.len() as f64);
            }
        }
    }

    let acc_easy = rain_correct[0] as f64 / rain_total as f64;
    let acc_med = rain_correct[1] as f64 / rain_total as f64;
    let acc_hard = rain_correct[2] as f64 / rain_total as f64;
    println!(
        "DIFFICULTY AUDIT (6 seeds): avg_race_sec Easy={:.2} Med={:.2} Hard={:.2} | rain_acc Easy={:.2} Med={:.2} Hard={:.2}",
        avg_time[0], avg_time[1], avg_time[2], acc_easy, acc_med, acc_hard
    );
    assert!(
        avg_time[2] < avg_time[0],
        "expected Hard ({:.2}s) faster than Easy ({:.2}s)",
        avg_time[2],
        avg_time[0]
    );
    assert!(
        acc_hard > acc_easy,
        "expected Hard rain accuracy ({acc_hard:.2}) > Easy ({acc_easy:.2})"
    );
}

#[test]
fn audit_cat4_full_20_car_ai_bit_exact_determinism() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("root");
    let policy = DriverPolicy::load_from_path(&root.join("assets/models/driver_policy.json"))
        .expect("load driver_policy");
    let surrogate =
        SurrogateModel::load_from_path(&root.join("assets/models/surrogate_model.json"))
            .expect("load surrogate_model");
    let track = load_monza_track();
    let roster = RosterManager::default_f1_roster()
        .resolve_grid(Some(0), None)
        .unwrap();
    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| roster[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);

    let run_once = |seed: u64| {
        let mut init_weather =
            WeatherState::from_climate(seed, track.climate_profile, WeatherConfig::CareerAuto, 10);
        init_weather.track_temp_c = 36.0;
        let plans = PreRaceStrategist::plan_grid(
            Difficulty::Hard,
            &track,
            init_weather.track_temp_c,
            init_weather.track_wetness,
            &init_weather.radar,
            LapPreset::Laps10,
            10,
            &styles,
            &grid_pos,
            Some(&surrogate),
            seed,
        );
        let strategies: [PreRaceStrategy; NUM_CARS] = std::array::from_fn(|i| PreRaceStrategy {
            starting_tyre: plans[i].starting_tyre,
            directive: if i == 0 {
                TacticalDirective::Auto
            } else {
                plans[i].initial_directive
            },
        });
        let cfg = SessionConfig {
            game_mode: GameMode::Career,
            difficulty: Difficulty::Hard,
            lap_preset: LapPreset::Laps10,
            weather_config: WeatherConfig::CareerAuto,
            player_car_id: 0,
            race_seed: seed,
            strategies,
        };
        let mut world = SimWorld::from_session_config(track.clone(), cfg, &roster).unwrap();
        let mut engineer = RaceEngineer::new(Difficulty::Hard, plans, 0, track.pit_loss_sec);
        let mut d_scratch = DriverScratch::default();
        let mut s_scratch = SurrogateScratch::default();

        let mut last_frame = world.step_ai(
            &policy,
            &mut d_scratch,
            Some(&mut engineer),
            Some(&surrogate),
            Some(&mut s_scratch),
        );
        for _ in 1..600 {
            last_frame = world.step_ai(
                &policy,
                &mut d_scratch,
                Some(&mut engineer),
                Some(&surrogate),
                Some(&mut s_scratch),
            );
        }
        let positions: [u8; NUM_CARS] = std::array::from_fn(|i| last_frame.cars[i].position);
        (world.state_hash(), positions)
    };

    let (hash_a, pos_a) = run_once(20260420);
    let (hash_b, pos_b) = run_once(20260420);
    assert_eq!(
        hash_a, hash_b,
        "state_hash diverged between identical AI runs"
    );
    assert_eq!(
        pos_a, pos_b,
        "final standings diverged between identical AI runs"
    );
}

#[test]
fn repro_cat3_observation_no_chicane_blind_spot() {
    let track = load_monza_track();
    let mut world = SimWorld::new(track, 2026);
    // Approach Variante del Rettifilo from s = 460 m to s = 580 m in 2 m steps.
    let mut s = 460.0_f32;
    while s <= 580.0 {
        world
            .reset_car_on_track(0, s, 0.0, 88.0, TyreCompound::Medium, 0.0, 105.0, 80.0)
            .unwrap();
        let obs = world.observe_car(0);
        let peak_k = obs.values[11]
            .abs()
            .max(obs.values[12].abs())
            .max(obs.values[13].abs());
        assert!(
            peak_k > 0.25,
            "chicane blind spot detected at s={s:.1} m: k_bands={:?}",
            &obs.values[11..14]
        );
        s += 2.0;
    }
}
