use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::ai::{encode_surrogate_features, SurrogateModel, SurrogateScratch};
use crate::strategy::difficulty::{Difficulty, DifficultyConfig};
use crate::strategy::{TacticalDirective, TacticalFocus, TempoMode};
use crate::track::Track;
use crate::tyres::{TyreCompound, TyreState};
use crate::weather::{LapPreset, WeatherCondition, WeatherRadar};
use crate::{CARS_PER_TEAM, NUM_CARS, NUM_TEAMS};

const MAX_CANDIDATES: usize = 36;
const BASE_DRY_LAP_SEC: f32 = 82.0;
const BASE_FULL_FUEL_KG: f32 = 100.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PlannedStop {
    pub target_lap: u16,
    pub target_tyre: TyreCompound,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StintPlan {
    pub starting_tyre: TyreCompound,
    pub initial_directive: TacticalDirective,
    pub planned_stops: [Option<PlannedStop>; 3],
    pub stop_count: u8,
}

impl Default for StintPlan {
    fn default() -> Self {
        Self {
            starting_tyre: TyreCompound::Medium,
            initial_directive: TacticalDirective::default(),
            planned_stops: [None; 3],
            stop_count: 0,
        }
    }
}

pub struct PreRaceStrategist;

impl PreRaceStrategist {
    #[allow(clippy::too_many_arguments)]
    pub fn plan_grid(
        difficulty: Difficulty,
        track: &Track,
        track_temp_c: f32,
        track_wetness: f32,
        weather_radar: &WeatherRadar,
        lap_preset: LapPreset,
        total_laps: u16,
        style_vecs: &[[f32; 5]; NUM_CARS],
        grid_positions: &[u8; NUM_CARS],
        surrogate: Option<&SurrogateModel>,
        seed: u64,
    ) -> [StintPlan; NUM_CARS] {
        let mut scratch = SurrogateScratch::default();
        let mut plans = [StintPlan::default(); NUM_CARS];

        for car_id in 0..NUM_CARS {
            let car_seed = seed.wrapping_add((car_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((difficulty.as_u8() as u64) << 40);
            plans[car_id] = Self::plan_car(
                difficulty,
                track,
                track_temp_c,
                track_wetness,
                weather_radar,
                lap_preset,
                total_laps,
                style_vecs[car_id],
                grid_positions[car_id],
                surrogate,
                Some(&mut scratch),
                car_seed,
            );
        }

        // Coordinate 10 teams x 2 cars: offset teammate pit windows to reduce double-stack conflicts.
        let min_pit_lap = 2_u16.min(total_laps.max(1));
        let max_pit_lap = total_laps.saturating_sub(1).max(min_pit_lap);
        for team_id in 0..NUM_TEAMS {
            let c0 = team_id * CARS_PER_TEAM;
            let c1 = c0 + 1;
            if plans[c0].stop_count > 0 && plans[c1].stop_count > 0 {
                if let (Some(s0), Some(s1)) =
                    (plans[c0].planned_stops[0], plans[c1].planned_stops[0])
                {
                    if s0.target_lap.abs_diff(s1.target_lap) <= 1 && max_pit_lap > min_pit_lap {
                        let shifted = if s1.target_lap + 2 <= max_pit_lap {
                            s1.target_lap + 2
                        } else {
                            s1.target_lap.saturating_sub(2).max(min_pit_lap)
                        };
                        if shifted != s0.target_lap {
                            plans[c1].planned_stops[0] = Some(PlannedStop {
                                target_lap: shifted,
                                target_tyre: s1.target_tyre,
                            });
                        }
                    }
                }
            }
        }

        plans
    }

    #[allow(clippy::too_many_arguments)]
    pub fn plan_car(
        difficulty: Difficulty,
        track: &Track,
        track_temp_c: f32,
        track_wetness: f32,
        weather_radar: &WeatherRadar,
        lap_preset: LapPreset,
        total_laps: u16,
        style_vec: [f32; 5],
        grid_position: u8,
        surrogate: Option<&SurrogateModel>,
        surrogate_scratch: Option<&mut SurrogateScratch>,
        seed: u64,
    ) -> StintPlan {
        let cfg = difficulty.config();
        let laps = total_laps.max(1);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut local_scratch = SurrogateScratch::default();
        let scratch = match surrogate_scratch {
            Some(s) => s,
            None => &mut local_scratch,
        };

        let mut candidates = [StintPlan::default(); MAX_CANDIDATES];
        let count = generate_candidates(
            &mut candidates,
            lap_preset,
            laps,
            track_wetness,
            weather_radar,
            &cfg,
            grid_position,
        );
        if count == 0 {
            return StintPlan::default();
        }

        let mut costs = [0.0_f32; MAX_CANDIDATES];
        let mut min_cost = f32::INFINITY;
        for idx in 0..count {
            let mut cost = evaluate_plan_cost(
                &candidates[idx],
                &cfg,
                track,
                track_temp_c,
                track_wetness,
                weather_radar,
                laps,
                style_vec,
                grid_position,
                surrogate,
                scratch,
            );
            let noise = rng.gen_range(-cfg.eval_noise_sec..=cfg.eval_noise_sec);
            cost += noise;
            costs[idx] = cost;
            if cost < min_cost {
                min_cost = cost;
            }
        }

        let temp = cfg.softmax_temp.max(1e-3);
        let mut weights = [0.0_f32; MAX_CANDIDATES];
        let mut weight_sum = 0.0_f32;
        for idx in 0..count {
            let scaled = (-(costs[idx] - min_cost) / temp).clamp(-40.0, 0.0);
            let w = scaled.exp();
            weights[idx] = w;
            weight_sum += w;
        }

        if !weight_sum.is_finite() || weight_sum <= 0.0 {
            let mut best_idx = 0;
            for idx in 1..count {
                if costs[idx] < costs[best_idx] {
                    best_idx = idx;
                }
            }
            return candidates[best_idx];
        }

        let mut draw = rng.gen::<f32>() * weight_sum;
        let mut chosen = count - 1;
        for (idx, &w) in weights.iter().enumerate().take(count) {
            draw -= w;
            if draw <= 0.0 {
                chosen = idx;
                break;
            }
        }
        candidates[chosen]
    }
}

fn generate_candidates(
    out: &mut [StintPlan; MAX_CANDIDATES],
    lap_preset: LapPreset,
    total_laps: u16,
    track_wetness: f32,
    weather_radar: &WeatherRadar,
    cfg: &DifficultyConfig,
    grid_position: u8,
) -> usize {
    let mut n = 0_usize;
    let push = |out: &mut [StintPlan; MAX_CANDIDATES], n: &mut usize, plan: StintPlan| {
        if *n < MAX_CANDIDATES {
            out[*n] = plan;
            *n += 1;
        }
    };

    let focus = if grid_position >= 14 {
        TacticalFocus::Attacking
    } else if grid_position <= 4 {
        TacticalFocus::Defensive
    } else {
        TacticalFocus::Attacking
    };

    let horizon = (cfg.radar_horizon_laps as usize).clamp(1, weather_radar.steps.len());
    let mut max_radar_rain = 0.0_f32;
    let mut heavy_rain_seen = false;
    for step in &weather_radar.steps[..horizon] {
        max_radar_rain = max_radar_rain.max(step.rain_probability);
        if step.predicted_condition == WeatherCondition::HeavyRain {
            heavy_rain_seen = true;
        }
    }
    let wet_allowed = track_wetness > 0.15 || max_radar_rain >= 0.55;
    let allow_zero_stop =
        matches!(lap_preset, LapPreset::Laps5 | LapPreset::Laps7) || total_laps <= 7;
    let split_mid = (total_laps / 2)
        .max(2)
        .min(total_laps.saturating_sub(1).max(2));
    let split_early = ((total_laps * 38) / 100)
        .max(2)
        .min(total_laps.saturating_sub(1).max(2));
    let split_late = ((total_laps * 62) / 100)
        .max(2)
        .min(total_laps.saturating_sub(1).max(2));

    let make_directive = |tempo: TempoMode| TacticalDirective::Manual { tempo, focus };

    if wet_allowed {
        let primary_wet = if track_wetness >= 0.55 || heavy_rain_seen {
            TyreCompound::FullWet
        } else {
            TyreCompound::Intermediate
        };
        let secondary_wet = if primary_wet == TyreCompound::FullWet {
            TyreCompound::Intermediate
        } else {
            TyreCompound::FullWet
        };
        push(
            out,
            &mut n,
            StintPlan {
                starting_tyre: primary_wet,
                initial_directive: make_directive(TempoMode::Balanced),
                planned_stops: [None; 3],
                stop_count: 0,
            },
        );
        push(
            out,
            &mut n,
            StintPlan {
                starting_tyre: secondary_wet,
                initial_directive: make_directive(TempoMode::Balanced),
                planned_stops: [
                    Some(PlannedStop {
                        target_lap: split_mid,
                        target_tyre: primary_wet,
                    }),
                    None,
                    None,
                ],
                stop_count: 1,
            },
        );
        if total_laps >= 8 {
            push(
                out,
                &mut n,
                StintPlan {
                    starting_tyre: primary_wet,
                    initial_directive: make_directive(TempoMode::Balanced),
                    planned_stops: [
                        Some(PlannedStop {
                            target_lap: split_late,
                            target_tyre: TyreCompound::Medium,
                        }),
                        None,
                        None,
                    ],
                    stop_count: 1,
                },
            );
        }
        // Keep slick candidate visible on Easy so thermal/wet blindness can trigger naturally.
        if cfg.thermal_blindness_bias > 0.3 {
            push(
                out,
                &mut n,
                StintPlan {
                    starting_tyre: TyreCompound::Soft,
                    initial_directive: TacticalDirective::Manual {
                        tempo: TempoMode::Aggressive,
                        focus: TacticalFocus::Attacking,
                    },
                    planned_stops: [
                        Some(PlannedStop {
                            target_lap: split_early,
                            target_tyre: TyreCompound::Medium,
                        }),
                        None,
                        None,
                    ],
                    stop_count: 1,
                },
            );
        }
        return n;
    }

    if allow_zero_stop {
        for (tyre, tempo) in [
            (TyreCompound::Soft, TempoMode::Aggressive),
            (TyreCompound::Soft, TempoMode::Balanced),
            (TyreCompound::Medium, TempoMode::Balanced),
            (TyreCompound::Hard, TempoMode::Conservative),
        ] {
            push(
                out,
                &mut n,
                StintPlan {
                    starting_tyre: tyre,
                    initial_directive: make_directive(tempo),
                    planned_stops: [None; 3],
                    stop_count: 0,
                },
            );
        }
    }

    // Legal dry 1-stop plans using two distinct dry compounds (mandatory on Laps10/15/Full).
    let one_stop_pairs: [(TyreCompound, TyreCompound, u16, TempoMode); 8] = [
        (
            TyreCompound::Soft,
            TyreCompound::Medium,
            split_early,
            TempoMode::Aggressive,
        ),
        (
            TyreCompound::Soft,
            TyreCompound::Medium,
            split_early,
            TempoMode::Balanced,
        ),
        (
            TyreCompound::Soft,
            TyreCompound::Hard,
            split_early,
            TempoMode::Balanced,
        ),
        (
            TyreCompound::Medium,
            TyreCompound::Hard,
            split_mid,
            TempoMode::Balanced,
        ),
        (
            TyreCompound::Medium,
            TyreCompound::Hard,
            split_mid,
            TempoMode::Conservative,
        ),
        (
            TyreCompound::Medium,
            TyreCompound::Soft,
            split_late,
            TempoMode::Balanced,
        ),
        (
            TyreCompound::Hard,
            TyreCompound::Medium,
            split_late,
            TempoMode::Conservative,
        ),
        (
            TyreCompound::Hard,
            TyreCompound::Soft,
            split_late,
            TempoMode::Conservative,
        ),
    ];
    for (s_tyre, e_tyre, pit_lap, tempo) in one_stop_pairs {
        push(
            out,
            &mut n,
            StintPlan {
                starting_tyre: s_tyre,
                initial_directive: make_directive(tempo),
                planned_stops: [
                    Some(PlannedStop {
                        target_lap: pit_lap,
                        target_tyre: e_tyre,
                    }),
                    None,
                    None,
                ],
                stop_count: 1,
            },
        );
    }

    if total_laps >= 12 {
        let s1 = ((total_laps * 30) / 100).max(2);
        let s2 = ((total_laps * 64) / 100)
            .max(s1 + 2)
            .min(total_laps.saturating_sub(1));
        for (t0, t1, t2, tempo) in [
            (
                TyreCompound::Soft,
                TyreCompound::Medium,
                TyreCompound::Soft,
                TempoMode::Aggressive,
            ),
            (
                TyreCompound::Soft,
                TyreCompound::Hard,
                TyreCompound::Medium,
                TempoMode::Balanced,
            ),
            (
                TyreCompound::Medium,
                TyreCompound::Soft,
                TyreCompound::Medium,
                TempoMode::Aggressive,
            ),
            (
                TyreCompound::Hard,
                TyreCompound::Medium,
                TyreCompound::Soft,
                TempoMode::Conservative,
            ),
        ] {
            push(
                out,
                &mut n,
                StintPlan {
                    starting_tyre: t0,
                    initial_directive: make_directive(tempo),
                    planned_stops: [
                        Some(PlannedStop {
                            target_lap: s1,
                            target_tyre: t1,
                        }),
                        Some(PlannedStop {
                            target_lap: s2,
                            target_tyre: t2,
                        }),
                        None,
                    ],
                    stop_count: 2,
                },
            );
        }
    }

    n
}

#[allow(clippy::too_many_arguments)]
fn evaluate_plan_cost(
    plan: &StintPlan,
    cfg: &DifficultyConfig,
    track: &Track,
    track_temp_c: f32,
    track_wetness: f32,
    weather_radar: &WeatherRadar,
    total_laps: u16,
    style_vec: [f32; 5],
    grid_position: u8,
    surrogate: Option<&SurrogateModel>,
    scratch: &mut SurrogateScratch,
) -> f32 {
    let mut total_cost = 0.0_f32;
    let mut compound = plan.starting_tyre;
    let mut wear = 0.0_f32;
    let mut tyre_temp = compound.optimal_temp_midpoint_c() - 8.0;
    let mut next_stop_idx = 0_usize;

    let horizon = (cfg.radar_horizon_laps as usize).clamp(1, weather_radar.steps.len());
    let fuel_burn_per_lap = BASE_FULL_FUEL_KG / total_laps.max(1) as f32;
    let effective_style =
        crate::strategy::compute_effective_style_vec(style_vec, plan.initial_directive, None);

    for lap in 1..=total_laps {
        if next_stop_idx < plan.stop_count as usize {
            if let Some(stop) = plan.planned_stops[next_stop_idx] {
                if lap == stop.target_lap {
                    total_cost += track.pit_loss_sec;
                    if cfg.enable_traffic_projection {
                        total_cost += track.overtaking_difficulty * 2.2;
                    }
                    compound = stop.target_tyre;
                    wear = 0.0;
                    tyre_temp = compound.optimal_temp_midpoint_c() - 10.0;
                    next_stop_idx += 1;
                }
            }
        }

        let lap_wetness = if (lap as usize) <= horizon {
            let step = &weather_radar.steps[lap as usize - 1];
            match step.predicted_condition {
                WeatherCondition::HeavyRain => 0.85,
                WeatherCondition::LightRain => 0.42,
                _ => track_wetness * 0.85,
            }
        } else {
            track_wetness
        };
        let fuel_kg = (BASE_FULL_FUEL_KG - fuel_burn_per_lap * (lap as f32 - 1.0)).max(2.0);

        let (lap_time, d_wear, d_temp) = match surrogate {
            Some(model) => {
                let feat = encode_surrogate_features(
                    compound,
                    track_temp_c,
                    lap_wetness,
                    wear,
                    fuel_kg,
                    effective_style,
                );
                let pred = model.predict(&feat, scratch);
                // Blend surrogate output with analytical physical penalties so unseen regimes remain ordered.
                let (ana_t, ana_w, _) = analytical_lap_estimate(
                    compound,
                    track_temp_c,
                    lap_wetness,
                    wear,
                    tyre_temp,
                    fuel_kg,
                    track.wear_severity,
                    effective_style,
                );
                (
                    0.55 * pred.expected_lap_time_sec + 0.45 * ana_t,
                    0.50 * pred.expected_wear_delta + 0.50 * ana_w,
                    pred.expected_tyre_temp_delta,
                )
            }
            None => analytical_lap_estimate(
                compound,
                track_temp_c,
                lap_wetness,
                wear,
                tyre_temp,
                fuel_kg,
                track.wear_severity,
                effective_style,
            ),
        };

        let spec = compound.spec();
        let cliff_penalty = if wear > spec.cliff_wear_threshold {
            let excess =
                (wear - spec.cliff_wear_threshold) / (1.0 - spec.cliff_wear_threshold).max(0.05);
            14.0 * excess * excess
        } else {
            0.0
        };

        let weather_penalty = if (lap as usize) <= horizon {
            if compound.is_dry_slick() && lap_wetness > 0.30 {
                18.0 * (lap_wetness - 0.25)
            } else if compound.is_wet() && lap_wetness < 0.12 {
                9.0 * (0.15 - lap_wetness)
            } else {
                0.0
            }
        } else {
            0.0
        };

        total_cost += lap_time + cliff_penalty + weather_penalty;
        wear = (wear + d_wear.max(0.0)).clamp(0.0, 1.0);
        tyre_temp = (tyre_temp + d_temp).clamp(5.0, 165.0);
    }

    // Easy thermal blindness: underestimate overheat cost of Soft + Aggressive on hot asphalt.
    if cfg.thermal_blindness_bias > 0.0 && track_temp_c > 42.0 {
        if plan.starting_tyre == TyreCompound::Soft {
            total_cost -= cfg.thermal_blindness_bias * 26.0;
        }
        if matches!(
            plan.initial_directive,
            TacticalDirective::Manual {
                tempo: TempoMode::Aggressive,
                ..
            }
        ) {
            total_cost -= cfg.thermal_blindness_bias * 14.0;
        }
    }

    // Contrarian offset reward for back-of-grid starters (P14..=P20).
    if grid_position >= 14 && plan.starting_tyre == TyreCompound::Hard && track_wetness <= 0.15 {
        total_cost -= 1.8;
    }

    total_cost
}

#[allow(clippy::too_many_arguments)]
fn analytical_lap_estimate(
    compound: TyreCompound,
    track_temp_c: f32,
    wetness: f32,
    wear: f32,
    tyre_temp_c: f32,
    fuel_kg: f32,
    wear_severity: f32,
    style_vec: [f32; 5],
) -> (f32, f32, f32) {
    let spec = compound.spec();
    let mut ts = TyreState::new(compound, tyre_temp_c);
    ts.wear = wear;
    let grip = ts.effective_grip(wetness, 65.0);
    let grip_delta = (1.0 - grip) * 14.5;
    let fuel_penalty = fuel_kg * 0.032;
    let agg_push = (style_vec[0] - 0.5) * -0.9;
    let lap_time = BASE_DRY_LAP_SEC + grip_delta + fuel_penalty + agg_push;

    let temp_stress = if track_temp_c > 40.0 && compound == TyreCompound::Soft {
        1.0 + (track_temp_c - 40.0) * 0.08
    } else if track_temp_c < 24.0 && compound == TyreCompound::Hard {
        1.25
    } else {
        1.0
    };
    let dry_wet_stress = if compound.is_wet() && wetness < 0.15 {
        2.1
    } else {
        1.0
    };
    let style_wear = 1.0 + 0.35 * (style_vec[0] - 0.5) - 0.35 * (style_vec[1] - 0.5);
    let d_wear = (0.045 + 0.065 * wear_severity)
        * (spec.wear_rate_per_m / 5.0e-6)
        * temp_stress
        * dry_wet_stress
        * style_wear.clamp(0.75, 1.35);

    let target_temp = track_temp_c + 64.0 * spec.heat_up_rate
        - 42.0 * wetness * spec.water_cooling_factor / 0.045;
    let d_temp = (target_temp - tyre_temp_c) * 0.25;
    (lap_time, d_wear, d_temp)
}
