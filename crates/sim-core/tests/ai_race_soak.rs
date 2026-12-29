mod common;

use std::path::Path;

use common::load_monza_track;
use sim_core::{
    Difficulty, DriverPolicy, DriverScratch, GameMode, LapPreset, PreRaceStrategist,
    PreRaceStrategy, RaceEngineer, RosterManager, SessionConfig, SimWorld, SurrogateModel,
    SurrogateScratch, TacticalDirective, TacticalFocus, TempoMode, TyreCompound, WeatherConfig,
    WeatherPreset, WeatherRadar, WeatherRegime, WeatherState, FIXED_DT, NUM_CARS,
};

fn load_models() -> (DriverPolicy, SurrogateModel) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root");
    let policy = DriverPolicy::load_from_path(&root.join("assets/models/driver_policy.json"))
        .expect("load driver_policy.json");
    let surrogate =
        SurrogateModel::load_from_path(&root.join("assets/models/surrogate_model.json"))
            .expect("load surrogate_model.json");
    (policy, surrogate)
}

fn find_regime_seed(track: &sim_core::Track, target: WeatherRegime, laps: u16) -> u64 {
    for seed in 1..500_u64 {
        let ws = WeatherState::from_climate(
            seed * 13 + 7,
            track.climate_profile,
            WeatherConfig::CareerAuto,
            laps,
        );
        if ws.regime == target {
            return seed * 13 + 7;
        }
    }
    panic!("could not locate seed for regime {target:?}");
}

struct SoakContext<'a> {
    track: &'a sim_core::Track,
    roster: &'a [sim_core::ResolvedDriver; NUM_CARS],
    policy: &'a DriverPolicy,
    surrogate: &'a SurrogateModel,
}

fn run_soak_scenario(
    label: &str,
    ctx: &SoakContext<'_>,
    difficulty: Difficulty,
    game_mode: GameMode,
    weather_config: WeatherConfig,
    seed: u64,
    ticks: usize,
) -> (u64, [u8; NUM_CARS], f32, f32, u32) {
    let SoakContext {
        track,
        roster,
        policy,
        surrogate,
    } = *ctx;
    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| roster[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);
    let init_weather = WeatherState::from_climate(seed, track.climate_profile, weather_config, 10);
    let plans = PreRaceStrategist::plan_grid(
        difficulty,
        track,
        init_weather.track_temp_c,
        init_weather.track_wetness,
        &init_weather.radar,
        LapPreset::Laps10,
        10,
        &styles,
        &grid_pos,
        Some(surrogate),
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
        game_mode,
        difficulty,
        lap_preset: LapPreset::Laps10,
        weather_config,
        player_car_id: 0,
        race_seed: seed,
        strategies,
    };

    let mut world = SimWorld::from_session_config(track.clone(), cfg, roster).expect("build world");
    let mut engineer = RaceEngineer::new(difficulty, plans, 0, track.pit_loss_sec);
    let mut d_scratch = DriverScratch::default();
    let mut s_scratch = SurrogateScratch::default();

    let mut last_frame = world.step_ai(
        policy,
        &mut d_scratch,
        Some(&mut engineer),
        Some(surrogate),
        Some(&mut s_scratch),
    );
    let mut saw_wet = last_frame.weather.track_wetness > 0.25;
    let mut saw_dry = last_frame.weather.track_wetness < 0.20;
    for _ in 1..ticks {
        last_frame = world.step_ai(
            policy,
            &mut d_scratch,
            Some(&mut engineer),
            Some(surrogate),
            Some(&mut s_scratch),
        );
        if last_frame.weather.track_wetness > 0.25 {
            saw_wet = true;
        }
        if last_frame.weather.track_wetness < 0.20 {
            saw_dry = true;
        }
    }

    for car in &last_frame.cars {
        assert!(
            car.speed_mps.is_finite()
                && car.tyre_temp_c.is_finite()
                && car.tyre_wear.is_finite()
                && car.fuel_kg.is_finite()
                && car.world_pos_xyz.iter().all(|v| v.is_finite())
                && car.world_yaw_rad.is_finite(),
            "non-finite telemetry on {label} car_id={}",
            car.car_id
        );
    }
    let obs = world.observe_all();
    for (idx, o) in obs.iter().enumerate() {
        assert!(o.is_valid(), "invalid observation on {label} car_id={idx}");
    }

    let avg_speed = last_frame.cars.iter().map(|c| c.speed_mps).sum::<f32>() / NUM_CARS as f32;
    let avg_pen_sec = last_frame.cars.iter().map(|c| c.penalty_sec).sum::<f32>() / NUM_CARS as f32;
    let total_warnings: u32 = last_frame
        .cars
        .iter()
        .map(|c| c.track_limits_warnings as u32)
        .sum();
    let total_pits: u32 = last_frame.cars.iter().map(|c| c.pit_stops as u32).sum();
    let standings: [u8; NUM_CARS] = std::array::from_fn(|i| last_frame.cars[i].position);
    let max_dist = world
        .cars()
        .iter()
        .map(|c| c.total_distance_m)
        .fold(0.0_f32, f32::max);
    let min_dist = if ticks >= 300 { 100.0 } else { 0.0 };
    assert!(
        max_dist > min_dist,
        "{label}: expected positive forward race progression, max_dist={max_dist:.1}"
    );
    println!(
        "SOAK [{label:24}] avg_spd={avg_speed:5.2} m/s max_dist={max_dist:6.1} m avg_pen={avg_pen_sec:4.2}s warn={total_warnings:2} pits={total_pits:2} saw_dry={saw_dry} saw_wet={saw_wet}"
    );
    (
        world.state_hash(),
        standings,
        avg_speed,
        avg_pen_sec,
        total_warnings,
    )
}

#[test]
fn tc03_full_20_car_ai_soak_matrix_and_determinism() {
    let track = load_monza_track();
    let roster = RosterManager::default_f1_roster()
        .resolve_grid(Some(0), None)
        .expect("resolve roster");
    let (policy, surrogate) = load_models();

    let dry_to_wet_seed = find_regime_seed(&track, WeatherRegime::DryToWet, 10);
    let wet_to_dry_seed = find_regime_seed(&track, WeatherRegime::WetToDry, 10);

    let scenarios: Vec<(&str, GameMode, WeatherConfig, u64)> = vec![
        (
            "QR_Hot",
            GameMode::QuickRace,
            WeatherConfig::QuickRace {
                preset: WeatherPreset::Hot,
                dynamic_weather: false,
            },
            1001,
        ),
        (
            "QR_Cold",
            GameMode::QuickRace,
            WeatherConfig::QuickRace {
                preset: WeatherPreset::Cold,
                dynamic_weather: false,
            },
            1002,
        ),
        (
            "QR_Rain",
            GameMode::QuickRace,
            WeatherConfig::QuickRace {
                preset: WeatherPreset::Rain,
                dynamic_weather: false,
            },
            1003,
        ),
        (
            "QR_Normal",
            GameMode::QuickRace,
            WeatherConfig::QuickRace {
                preset: WeatherPreset::Normal,
                dynamic_weather: false,
            },
            1004,
        ),
        (
            "Career_DryToWet",
            GameMode::Career,
            WeatherConfig::CareerAuto,
            dry_to_wet_seed,
        ),
        (
            "Career_WetToDry",
            GameMode::Career,
            WeatherConfig::CareerAuto,
            wet_to_dry_seed,
        ),
    ];

    let ctx = SoakContext {
        track: &track,
        roster: &roster,
        policy: &policy,
        surrogate: &surrogate,
    };
    let soak_ticks = if cfg!(debug_assertions) { 120 } else { 600 };
    for diff in [Difficulty::Easy, Difficulty::Medium, Difficulty::Hard] {
        for (name, mode, wcfg, seed) in &scenarios {
            let label = format!("{diff:?}_{name}");
            let _ = run_soak_scenario(&label, &ctx, diff, *mode, *wcfg, *seed, soak_ticks);
        }
    }

    // Bit-exact determinism check on full 20-car CareerAuto Hard race.
    let det_ticks = if cfg!(debug_assertions) { 180 } else { 1200 };
    let (h1, s1, _, _, _) = run_soak_scenario(
        "Det_Run_A",
        &ctx,
        Difficulty::Hard,
        GameMode::Career,
        WeatherConfig::CareerAuto,
        dry_to_wet_seed,
        det_ticks,
    );
    let (h2, s2, _, _, _) = run_soak_scenario(
        "Det_Run_B",
        &ctx,
        Difficulty::Hard,
        GameMode::Career,
        WeatherConfig::CareerAuto,
        dry_to_wet_seed,
        det_ticks,
    );
    assert_eq!(h1, h2, "state_hash mismatch on identical 20-car AI soak");
    assert_eq!(s1, s2, "standings mismatch on identical 20-car AI soak");

    // Empirical flying-lap evaluation across cars on Monza (full 8x9000 in --release).
    let mut lap_times = Vec::new();
    let mut warn_sum = 0_u32;
    let mut scratch = DriverScratch::default();
    let eval_envs: u64 = if cfg!(debug_assertions) { 1 } else { 8 };
    let eval_ticks: u32 = if cfg!(debug_assertions) { 600 } else { 9000 };
    for env_seed in 0..eval_envs {
        let mut w = SimWorld::new(track.clone(), 5000 + env_seed);
        for i in 1..NUM_CARS {
            let _ = w.set_car_dnf(i, true);
        }
        let s0 = (env_seed as f32) * 700.0;
        w.reset_car_on_track(0, s0, 0.0, 50.0, TyreCompound::Medium, 0.0, 105.0, 80.0)
            .unwrap();
        w.set_car_effective_style_vec(0, [0.5, 0.5, 0.5, 0.5, 0.5])
            .unwrap();
        let mut lap_start_tick = 0_u32;
        for t in 1..=eval_ticks {
            let obs = w.observe_car(0);
            let mut acts = [sim_core::CarAction::default(); NUM_CARS];
            acts[0] = policy.infer(&obs, &mut scratch);
            let _ = w.step(&acts);
            if w.last_step_events()[0].completed_lap {
                lap_times.push((t - lap_start_tick) as f32 * FIXED_DT);
                lap_start_tick = t;
            }
        }
        warn_sum += w.cars()[0].track_limits_warnings as u32;
    }
    let avg_lap = if lap_times.is_empty() {
        0.0
    } else {
        lap_times.iter().sum::<f32>() / lap_times.len() as f32
    };
    let avg_warn = warn_sum as f32 / eval_envs as f32;
    println!(
        "MONZA_AI_METRICS: completed_laps={} avg_lap_time_sec={avg_lap:.2} avg_track_limit_warnings={avg_warn:.2}",
        lap_times.len()
    );

    // Conservative/Defensive vs Aggressive/Attacking comparison (equal seed & starting state).
    let mut style_stats = [(0.0_f32, 0.0_f32, 0.0_f32); 2];
    let directives = [
        (
            "Conservative_Defensive",
            TacticalDirective::Manual {
                tempo: TempoMode::Conservative,
                focus: TacticalFocus::Defensive,
            },
        ),
        (
            "Aggressive_Attacking",
            TacticalDirective::Manual {
                tempo: TempoMode::Aggressive,
                focus: TacticalFocus::Attacking,
            },
        ),
    ];
    let style_ticks = if cfg!(debug_assertions) { 400 } else { 1800 };
    for (idx, (label, dir)) in directives.iter().enumerate() {
        let mut w = SimWorld::new(track.clone(), 8888);
        for i in 1..NUM_CARS {
            let _ = w.set_car_dnf(i, true);
        }
        w.reset_car_on_track(0, 1200.0, 0.0, 45.0, TyreCompound::Soft, 0.0, 100.0, 80.0)
            .unwrap();
        let eff = sim_core::compute_effective_style_vec([0.5, 0.5, 0.5, 0.5, 0.5], *dir, None);
        w.set_car_effective_style_vec(0, eff).unwrap();
        let mut spd_acc = 0.0_f32;
        for _ in 0..style_ticks {
            let obs = w.observe_car(0);
            let mut acts = [sim_core::CarAction::default(); NUM_CARS];
            acts[0] = policy.infer(&obs, &mut scratch);
            let f = w.step(&acts);
            spd_acc += f.cars[0].speed_mps;
        }
        let avg_s = spd_acc / style_ticks as f32;
        let wear = 1.0 - w.cars()[0].vehicle.tyres.remaining_life();
        let temp = w.cars()[0].vehicle.tyres.temp_c;
        style_stats[idx] = (avg_s, wear, temp);
        println!(
            "STYLE_COMPARE [{label:22}] avg_spd={avg_s:5.2} m/s wear={wear:.4} temp={temp:6.2} C"
        );
    }
    assert!(
        (style_stats[1].0 - style_stats[0].0).abs() > 0.5
            || (style_stats[1].1 - style_stats[0].1).abs() > 0.002
            || (style_stats[1].2 - style_stats[0].2).abs() > 1.0,
        "expected measurable difference between Conservative and Aggressive"
    );

    // Difficulty strategy comparison (6 seeds: 3 hot + 3 dry-to-wet).
    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| roster[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);
    let mut avg_race = [0.0_f64; 3];
    for (seed, temp_c, has_rain) in [
        (101_u64, 50.0_f32, false),
        (202, 52.0, false),
        (303, 49.0, false),
        (404, 24.0, true),
        (505, 22.0, true),
        (606, 26.0, true),
    ] {
        let radar = if has_rain {
            WeatherRadar {
                steps: std::array::from_fn(|i| sim_core::RadarForecastStep {
                    lap_offset: (i + 1) as u8,
                    predicted_condition: if i == 0 {
                        sim_core::WeatherCondition::Overcast
                    } else {
                        sim_core::WeatherCondition::HeavyRain
                    },
                    rain_probability: if i == 0 { 0.25 } else { 0.88 },
                    confidence: 0.80,
                }),
            }
        } else {
            WeatherRadar::default()
        };
        for (d_idx, diff) in [Difficulty::Easy, Difficulty::Medium, Difficulty::Hard]
            .into_iter()
            .enumerate()
        {
            let d_cfg = diff.config();
            let plans = PreRaceStrategist::plan_grid(
                diff,
                &track,
                temp_c,
                0.0,
                &radar,
                LapPreset::Laps10,
                10,
                &styles,
                &grid_pos,
                Some(&surrogate),
                seed,
            );
            for p in &plans {
                let mut compound = p.starting_tyre;
                let mut wear = 0.0_f32;
                let mut sec = 0.0_f64;
                let mut stop_i = 0_usize;
                let mut pitted_wet = false;
                for lap in 1..=10_u16 {
                    let wet = has_rain && lap >= 3;
                    if wet
                        && lap >= 3 + d_cfg.reaction_delay_laps as u16
                        && !pitted_wet
                        && compound.is_dry_slick()
                    {
                        sec += track.pit_loss_sec as f64;
                        compound = TyreCompound::Intermediate;
                        wear = 0.0;
                        pitted_wet = true;
                    } else if stop_i < p.stop_count as usize {
                        if let Some(st) = p.planned_stops[stop_i] {
                            if lap == st.target_lap {
                                sec += track.pit_loss_sec as f64;
                                compound = st.target_tyre;
                                wear = 0.0;
                                stop_i += 1;
                            }
                        }
                    }
                    let spec = compound.spec();
                    let mut ls = 82.0 + (1.0 - spec.peak_grip) * 14.0;
                    if wet && compound.is_dry_slick() {
                        ls += 11.5;
                    }
                    if !has_rain && temp_c > 45.0 && compound == TyreCompound::Soft {
                        ls += 2.2 + wear * 6.5;
                    }
                    if wear > spec.cliff_wear_threshold {
                        ls += ((wear - spec.cliff_wear_threshold) * 18.0).powi(2);
                    }
                    sec += ls as f64;
                    let hm = if !has_rain && temp_c > 45.0 && compound == TyreCompound::Soft {
                        1.8
                    } else {
                        1.0
                    };
                    wear = (wear + 0.095 * (spec.wear_rate_per_m / 5.0e-6) * hm).min(1.0);
                }
                avg_race[d_idx] += sec / (NUM_CARS as f64 * 6.0);
            }
        }
    }
    println!(
        "DIFFICULTY_COMPARE (6 seeds): Easy={:.2}s Med={:.2}s Hard={:.2}s",
        avg_race[0], avg_race[1], avg_race[2]
    );
    assert!(avg_race[2] < avg_race[0], "Hard must beat Easy overall");
}
