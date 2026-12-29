mod common;

use std::time::Instant;

use common::load_monza_track;
use sim_core::{
    compute_canonical_payload_sha256, encode_surrogate_features, CarAction, DenseLayer, Difficulty,
    DifficultyConfig, DriverPolicy, DriverScratch, EngineerDecision, LapPreset, ModelFile,
    PreRaceStrategist, RaceEngineer, RadarForecastStep, RosterManager, SimError, SimWorld,
    SurrogateModel, SurrogateScratch, TacticalDirective, TacticalFocus, TempoMode, TrackFlag,
    TyreCompound, WeatherCondition, WeatherRadar, ACT_DIM, MODEL_SCHEMA_VERSION, NUM_CARS, OBS_DIM,
    SURROGATE_IN_DIM, SURROGATE_OUT_DIM,
};

fn build_signed_model(
    model_type: &str,
    activation: &str,
    in_dim: usize,
    hidden_w: usize,
    out_dim: usize,
) -> ModelFile {
    let h0 = DenseLayer {
        weights: (0..hidden_w)
            .map(|r| {
                (0..in_dim)
                    .map(|c| ((r + c) as f32 * 0.003).sin() * 0.05)
                    .collect()
            })
            .collect(),
        bias: (0..hidden_w).map(|r| (r as f32) * 0.001).collect(),
    };
    let h1 = DenseLayer {
        weights: (0..hidden_w)
            .map(|r| {
                (0..hidden_w)
                    .map(|c| ((r * 3 + c) as f32 * 0.002).cos() * 0.04)
                    .collect()
            })
            .collect(),
        bias: vec![0.0; hidden_w],
    };
    let out = DenseLayer {
        weights: (0..out_dim)
            .map(|r| {
                (0..hidden_w)
                    .map(|c| ((r + c * 2) as f32 * 0.005).sin() * 0.05)
                    .collect()
            })
            .collect(),
        bias: if model_type == "driver_policy" {
            vec![0.65, 0.0, 0.0, 0.5]
        } else {
            vec![86.0, 0.06, 2.0]
        },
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
        hidden_layers: vec![h0, h1],
        output_layer: out,
        sha256: String::new(),
    };
    file.sha256 = compute_canonical_payload_sha256(&file);
    file
}

#[test]
fn model_loader_validates_schema_sha_bounds_and_path_traversal() {
    let err =
        DriverPolicy::load_from_path(std::path::Path::new("../assets/models/driver_policy.json"))
            .unwrap_err();
    assert!(matches!(err, SimError::InvalidPath(_)));

    let valid_driver = build_signed_model("driver_policy", "tanh", OBS_DIM, 128, ACT_DIM);
    let json = serde_json::to_string(&valid_driver).expect("serialize");
    let policy = DriverPolicy::load_from_str(&json).expect("load valid driver");
    assert_eq!(policy.sha256(), valid_driver.sha256);

    let mut bad_sha = valid_driver.clone();
    bad_sha.sha256 = "0".repeat(64);
    assert!(matches!(
        DriverPolicy::load_from_str(&serde_json::to_string(&bad_sha).unwrap()),
        Err(SimError::InvalidModel(_))
    ));

    let mut bad_ver = valid_driver.clone();
    bad_ver.schema_version = 99;
    bad_ver.sha256 = compute_canonical_payload_sha256(&bad_ver);
    assert!(matches!(
        DriverPolicy::load_from_str(&serde_json::to_string(&bad_ver).unwrap()),
        Err(SimError::InvalidModel(_))
    ));

    let mut zero_std = valid_driver.clone();
    zero_std.in_std[0] = 0.0;
    zero_std.sha256 = compute_canonical_payload_sha256(&zero_std);
    assert!(matches!(
        DriverPolicy::load_from_str(&serde_json::to_string(&zero_std).unwrap()),
        Err(SimError::InvalidModel(_))
    ));

    let mut bad_dim = valid_driver;
    bad_dim.input_dim = 20;
    assert!(matches!(
        DriverPolicy::load_from_str(&serde_json::to_string(&bad_dim).unwrap()),
        Err(SimError::InvalidModel(_))
    ));

    let valid_surrogate = build_signed_model(
        "surrogate_model",
        "relu",
        SURROGATE_IN_DIM,
        64,
        SURROGATE_OUT_DIM,
    );
    let s_json = serde_json::to_string(&valid_surrogate).expect("serialize surrogate");
    let model = SurrogateModel::load_from_str(&s_json).expect("load valid surrogate");
    let mut s_scratch = SurrogateScratch::default();
    let feat = encode_surrogate_features(TyreCompound::Medium, 36.0, 0.0, 0.1, 80.0, [0.6; 5]);
    let pred = model.predict(&feat, &mut s_scratch);
    assert!(pred.expected_lap_time_sec.is_finite());
    assert!(pred.expected_wear_delta.is_finite());
    assert!(pred.expected_tyre_temp_delta.is_finite());
}

#[test]
fn pure_rust_20_car_inference_meets_1ms_budget() {
    let track = load_monza_track();
    let mut world = SimWorld::new(track, 777);
    let driver_json = serde_json::to_string(&build_signed_model(
        "driver_policy",
        "tanh",
        OBS_DIM,
        128,
        ACT_DIM,
    ))
    .unwrap();
    let policy = DriverPolicy::load_from_str(&driver_json).unwrap();
    let mut scratch = DriverScratch::default();

    let obs = world.observe_all();
    let warm_iters = 50;
    for _ in 0..warm_iters {
        for o in &obs {
            let _ = policy.infer(o, &mut scratch);
        }
    }

    let iters = 500;
    let start = Instant::now();
    let mut acc = 0.0_f32;
    for _ in 0..iters {
        for o in &obs {
            let a = policy.infer(o, &mut scratch);
            acc += a.throttle + a.steer;
        }
    }
    let ms_per_frame = (start.elapsed().as_secs_f64() * 1000.0) / iters as f64;
    println!("driver_policy 20-car inference: {ms_per_frame:.4} ms/frame (acc={acc:.2})");
    if cfg!(not(debug_assertions)) {
        assert!(
            ms_per_frame < 1.0,
            "20-car release inference exceeded 1.0 ms/frame: {ms_per_frame:.4} ms"
        );
    }

    // Verify SimWorld::step_ai runs end-to-end cleanly.
    let frame = world.step_ai(&policy, &mut scratch, None, None, None);
    assert!(frame.cars.iter().all(|c| c.speed_mps.is_finite()));
}

#[test]
fn difficulty_config_constants_and_pre_race_strategist_rules() {
    let easy = Difficulty::Easy.config();
    let med = Difficulty::Medium.config();
    let hard = Difficulty::Hard.config();
    assert_eq!(easy, DifficultyConfig::EASY);
    assert_eq!(med, DifficultyConfig::MEDIUM);
    assert_eq!(hard, DifficultyConfig::HARD);
    assert_eq!(easy.eval_noise_sec, 4.5);
    assert_eq!(easy.softmax_temp, 0.85);
    assert_eq!(easy.radar_horizon_laps, 1);
    assert_eq!(easy.reaction_delay_laps, 1);
    assert_eq!(easy.thermal_blindness_bias, 0.65);
    assert_eq!(med.eval_noise_sec, 1.5);
    assert_eq!(med.radar_horizon_laps, 3);
    assert_eq!(hard.eval_noise_sec, 0.25);
    assert_eq!(hard.softmax_temp, 0.05);
    assert_eq!(hard.radar_horizon_laps, 5);
    assert!(hard.enable_undercut_logic);

    let track = load_monza_track();
    assert!((track.pit_loss_sec - 23.5).abs() < 1e-4);
    assert!((track.wear_severity - 0.45).abs() < 1e-4);
    assert!((track.overtaking_difficulty - 0.30).abs() < 1e-4);

    let roster = RosterManager::default_f1_roster()
        .resolve_grid(None, None)
        .unwrap();
    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| roster[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);
    let dry_radar = WeatherRadar::default();

    // Hot track dry race: Hard picks durable compound; Easy suffers thermal blindness.
    let easy_hot = PreRaceStrategist::plan_grid(
        Difficulty::Easy,
        &track,
        52.0,
        0.0,
        &dry_radar,
        LapPreset::Laps15,
        15,
        &styles,
        &grid_pos,
        None,
        42,
    );
    let hard_hot = PreRaceStrategist::plan_grid(
        Difficulty::Hard,
        &track,
        52.0,
        0.0,
        &dry_radar,
        LapPreset::Laps15,
        15,
        &styles,
        &grid_pos,
        None,
        42,
    );
    let easy_soft_agg = easy_hot
        .iter()
        .filter(|p| {
            p.starting_tyre == TyreCompound::Soft
                && matches!(
                    p.initial_directive,
                    TacticalDirective::Manual {
                        tempo: TempoMode::Aggressive,
                        ..
                    }
                )
        })
        .count();
    assert!(
        easy_soft_agg >= 5,
        "expected Easy thermal blindness picks, got {easy_soft_agg}"
    );

    for p in &hard_hot {
        assert!(p.stop_count >= 1, "dry Laps15 requires mandatory stop");
        let s0 = p.planned_stops[0].expect("first planned stop");
        assert_ne!(
            p.starting_tyre, s0.target_tyre,
            "dry race requires 2 distinct compounds"
        );
    }

    // Wet radar unlocks Intermediate/FullWet candidates.
    let wet_radar = WeatherRadar {
        steps: std::array::from_fn(|i| RadarForecastStep {
            lap_offset: (i + 1) as u8,
            predicted_condition: WeatherCondition::HeavyRain,
            rain_probability: 0.92,
            confidence: 0.85,
        }),
    };
    let hard_wet = PreRaceStrategist::plan_grid(
        Difficulty::Hard,
        &track,
        24.0,
        0.70,
        &wet_radar,
        LapPreset::Laps10,
        10,
        &styles,
        &grid_pos,
        None,
        99,
    );
    assert!(hard_wet[0].starting_tyre.is_wet());
}

#[test]
fn race_engineer_double_stack_vsc_undercut_and_weather_crossover() {
    let track = load_monza_track();
    let mut world = SimWorld::new(track.clone(), 1234);
    let roster = RosterManager::default_f1_roster()
        .resolve_grid(None, None)
        .unwrap();
    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| roster[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);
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
        None,
        1234,
    );

    let mut frame = world.step(&[CarAction::default(); NUM_CARS]);

    // 1. Double-stack check: teammate in pit within <= 3.5s forces Hold.
    let mut eng = RaceEngineer::new(Difficulty::Hard, plans, 0, track.pit_loss_sec);
    frame.cars[0].lap = 5;
    frame.cars[0].tyre_wear = 0.18;
    frame.cars[0].is_teammate_in_pit = true;
    frame.cars[0].gap_to_leader_sec = 5.0;
    frame.cars[1].gap_to_leader_sec = 2.5;
    frame.pit_boxes[0].occupied_by_car_id = Some(1);
    assert_eq!(eng.evaluate_car(&frame, 0), EngineerDecision::Hold);

    // Gap > 3.5s permits double-stack.
    frame.cars[0].gap_to_leader_sec = 7.0;
    assert!(matches!(
        eng.evaluate_car(&frame, 0),
        EngineerDecision::BoxThisLap { .. }
    ));

    // 2. Weather crossover triggers Intermediate.
    let mut eng_wet = RaceEngineer::new(Difficulty::Hard, plans, 0, track.pit_loss_sec);
    frame.cars[2].lap = 3;
    frame.cars[2].tyre_compound = TyreCompound::Medium;
    frame.cars[2].tyre_wear = 0.85;
    frame.weather.track_wetness = 0.45;
    assert!(matches!(
        eng_wet.evaluate_car(&frame, 2),
        EngineerDecision::BoxThisLap {
            target_tyre: TyreCompound::Intermediate,
            ..
        }
    ));

    // 3. VSC triggers opportunistic pit stop when wear is below threshold.
    let mut eng_vsc = RaceEngineer::new(Difficulty::Medium, plans, 0, track.pit_loss_sec);
    frame.weather.track_wetness = 0.0;
    frame.race_control.flags.global = TrackFlag::Vsc;
    frame.cars[4].lap = 4;
    frame.cars[4].tyre_wear = 0.50;
    assert!(matches!(
        eng_vsc.evaluate_car(&frame, 4),
        EngineerDecision::BoxThisLap { .. }
    ));

    // 4. Hard undercut triggers after 2 laps stuck < 1.3s inside pit window.
    let mut eng_uc = RaceEngineer::new(Difficulty::Hard, plans, 0, track.pit_loss_sec);
    frame.race_control.flags.global = TrackFlag::Green;
    frame.cars[6].position = 4;
    frame.cars[6].interval_ahead_sec = 0.85;
    frame.cars[6].tyre_wear = 0.52;
    frame.cars[6].tactical_directive = TacticalDirective::Manual {
        tempo: TempoMode::Balanced,
        focus: TacticalFocus::Attacking,
    };
    frame.cars[6].lap = 2;
    let _ = eng_uc.evaluate_car(&frame, 6);
    frame.cars[6].lap = 3;
    let _ = eng_uc.evaluate_car(&frame, 6);
    frame.cars[6].lap = 4;
    assert!(matches!(
        eng_uc.evaluate_car(&frame, 6),
        EngineerDecision::BoxThisLap { .. }
    ));
}

#[test]
fn trained_assets_models_load_and_drive_20_cars() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root");
    let driver_path = root.join("assets/models/driver_policy.json");
    let surrogate_path = root.join("assets/models/surrogate_model.json");

    let policy = DriverPolicy::load_from_path(&driver_path).expect("load trained driver_policy");
    let surrogate =
        SurrogateModel::load_from_path(&surrogate_path).expect("load trained surrogate_model");

    let track = load_monza_track();
    let mut world = SimWorld::new(track.clone(), 202602);
    let roster = RosterManager::default_f1_roster()
        .resolve_grid(None, None)
        .unwrap();
    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| roster[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);
    let plans = PreRaceStrategist::plan_grid(
        Difficulty::Hard,
        &track,
        36.0,
        0.0,
        &world.weather().radar,
        LapPreset::Laps10,
        10,
        &styles,
        &grid_pos,
        Some(&surrogate),
        202602,
    );
    let mut engineer = RaceEngineer::new(Difficulty::Hard, plans, 0, track.pit_loss_sec);
    let mut d_scratch = DriverScratch::default();
    let mut s_scratch = SurrogateScratch::default();

    let mut frame = world.step_ai(
        &policy,
        &mut d_scratch,
        Some(&mut engineer),
        Some(&surrogate),
        Some(&mut s_scratch),
    );
    for _ in 1..240 {
        frame = world.step_ai(
            &policy,
            &mut d_scratch,
            Some(&mut engineer),
            Some(&surrogate),
            Some(&mut s_scratch),
        );
    }

    let moving = frame.cars.iter().filter(|c| c.speed_mps > 1.0).count();
    let max_speed = frame
        .cars
        .iter()
        .map(|c| c.speed_mps)
        .fold(0.0_f32, f32::max);
    // On a tight standing grid start, cars behind close rivals may hold brake for learned collision avoidance.
    assert!(
        moving >= 8 && max_speed > 15.0,
        "expected trained policy to accelerate cars, moving={moving}, max_speed={max_speed:.2}"
    );
    assert!(frame
        .cars
        .iter()
        .all(|c| c.speed_mps.is_finite() && c.tyre_temp_c.is_finite()));
}
