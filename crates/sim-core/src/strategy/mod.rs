use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::track::Track;
use crate::tyres::TyreCompound;
use crate::weather::{LapPreset, WeatherCondition, WeatherConfig, WeatherRadar};
use crate::NUM_CARS;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GameMode {
    QuickRace,
    Career,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Difficulty {
    Easy,
    Medium,
    Hard,
}

impl Difficulty {
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Easy => 0,
            Self::Medium => 1,
            Self::Hard => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TempoMode {
    Conservative,
    Balanced,
    Aggressive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TacticalFocus {
    Attacking,
    Defensive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TacticalDirective {
    Manual {
        tempo: TempoMode,
        focus: TacticalFocus,
    },
    Auto,
}

impl Default for TacticalDirective {
    fn default() -> Self {
        Self::Manual {
            tempo: TempoMode::Balanced,
            focus: TacticalFocus::Attacking,
        }
    }
}

impl TacticalDirective {
    pub fn hash_code(self) -> u64 {
        match self {
            Self::Auto => 0xFF,
            Self::Manual { tempo, focus } => {
                let t = match tempo {
                    TempoMode::Conservative => 1,
                    TempoMode::Balanced => 2,
                    TempoMode::Aggressive => 3,
                };
                let f = match focus {
                    TacticalFocus::Attacking => 1,
                    TacticalFocus::Defensive => 2,
                };
                (t << 4) | f
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PreRaceStrategy {
    pub starting_tyre: TyreCompound,
    pub directive: TacticalDirective,
}

impl Default for PreRaceStrategy {
    fn default() -> Self {
        Self {
            starting_tyre: TyreCompound::Medium,
            directive: TacticalDirective::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AutoDirectiveContext {
    pub tyre_remaining_life: f32,
    pub tyre_temp_c: f32,
    pub tyre_optimal_max_c: f32,
    pub position: u8,
    pub race_progress: f32,
    pub track_wetness: f32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionConfig {
    pub game_mode: GameMode,
    pub difficulty: Difficulty,
    pub lap_preset: LapPreset,
    pub weather_config: WeatherConfig,
    pub player_car_id: usize,
    pub race_seed: u64,
    pub strategies: [PreRaceStrategy; NUM_CARS],
}

/// Computes effective 5D style vector `[aggression, tyre_care, wet_skill, late_brake, defence]`
/// from the driver's base style vector and active `TacticalDirective`, clamped to `[0.0, 1.0]`.
pub fn compute_effective_style_vec(
    base_style_vec: [f32; 5],
    directive: TacticalDirective,
    context_hint: Option<AutoDirectiveContext>,
) -> [f32; 5] {
    let (tempo, focus) = match directive {
        TacticalDirective::Manual { tempo, focus } => (tempo, focus),
        TacticalDirective::Auto => match context_hint {
            Some(ctx) => choose_auto_directive(ctx),
            None => (TempoMode::Balanced, TacticalFocus::Attacking),
        },
    };

    let mut out = base_style_vec;
    match tempo {
        TempoMode::Conservative => {
            out[0] -= 0.15; // aggression
            out[1] += 0.18; // tyre_care
            out[3] -= 0.12; // late_brake
        }
        TempoMode::Balanced => {}
        TempoMode::Aggressive => {
            out[0] += 0.18; // aggression
            out[1] -= 0.18; // tyre_care
            out[3] += 0.15; // late_brake
        }
    }

    match focus {
        TacticalFocus::Attacking => {
            out[0] += 0.10; // aggression
            out[3] += 0.08; // late_brake
            out[4] -= 0.06; // defence
        }
        TacticalFocus::Defensive => {
            out[0] -= 0.06; // aggression
            out[4] += 0.18; // defence
        }
    }

    std::array::from_fn(|i| {
        if out[i].is_finite() {
            out[i].clamp(0.0, 1.0)
        } else {
            0.5
        }
    })
}

fn choose_auto_directive(ctx: AutoDirectiveContext) -> (TempoMode, TacticalFocus) {
    let tempo = if ctx.tyre_temp_c > ctx.tyre_optimal_max_c + 4.0 || ctx.tyre_remaining_life < 0.35
    {
        TempoMode::Conservative
    } else if ctx.race_progress > 0.80 && ctx.tyre_remaining_life > 0.45 && ctx.track_wetness < 0.45
    {
        TempoMode::Aggressive
    } else {
        TempoMode::Balanced
    };

    let focus = if ctx.position <= 5 && ctx.race_progress > 0.50 {
        TacticalFocus::Defensive
    } else if ctx.tyre_remaining_life > 0.55 {
        TacticalFocus::Attacking
    } else {
        TacticalFocus::Defensive
    };

    (tempo, focus)
}

/// Deterministic baseline pre-race AI strategist contract before Sprint 2's ML Race Engineer.
pub fn generate_ai_strategies(
    difficulty: Difficulty,
    track: &Track,
    weather_radar: &WeatherRadar,
    lap_count: u16,
    seed: u64,
) -> [PreRaceStrategy; NUM_CARS] {
    let amb_mid = 0.5
        * (track.climate_profile.ambient_temp_range_c[0]
            + track.climate_profile.ambient_temp_range_c[1]);
    let sol_mid = 0.5
        * (track.climate_profile.solar_heating_delta_c[0]
            + track.climate_profile.solar_heating_delta_c[1]);
    let est_track_temp_c = amb_mid + sol_mid;
    generate_ai_strategies_with_temp(difficulty, est_track_temp_c, weather_radar, lap_count, seed)
}

pub fn generate_ai_strategies_with_temp(
    difficulty: Difficulty,
    track_temp_c: f32,
    weather_radar: &WeatherRadar,
    lap_count: u16,
    seed: u64,
) -> [PreRaceStrategy; NUM_CARS] {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ ((difficulty.as_u8() as u64) << 40));
    let near_cond = weather_radar.steps[0].predicted_condition;
    let rain_prob_early = weather_radar.steps[0]
        .rain_probability
        .max(weather_radar.steps[1].rain_probability);
    let is_heavy_rain = near_cond == WeatherCondition::HeavyRain;
    let is_light_rain = near_cond == WeatherCondition::LightRain || rain_prob_early >= 0.60;
    let is_hot = track_temp_c > 42.0;
    let is_cold = track_temp_c < 25.0;
    let is_sprint = lap_count <= 7;

    std::array::from_fn(|car_id| {
        let focus = if car_id % 2 == 0 {
            TacticalFocus::Attacking
        } else {
            TacticalFocus::Defensive
        };

        match difficulty {
            Difficulty::Easy => {
                // Intentionally suboptimal blind spots: aggressive Soft on hot track or slick in light rain.
                if is_heavy_rain {
                    PreRaceStrategy {
                        starting_tyre: if rng.gen_bool(0.5) {
                            TyreCompound::Intermediate
                        } else {
                            TyreCompound::FullWet
                        },
                        directive: TacticalDirective::Manual {
                            tempo: TempoMode::Balanced,
                            focus,
                        },
                    }
                } else if is_light_rain || is_hot {
                    PreRaceStrategy {
                        starting_tyre: TyreCompound::Soft,
                        directive: TacticalDirective::Manual {
                            tempo: TempoMode::Aggressive,
                            focus: TacticalFocus::Attacking,
                        },
                    }
                } else {
                    PreRaceStrategy {
                        starting_tyre: if rng.gen_bool(0.6) {
                            TyreCompound::Hard
                        } else {
                            TyreCompound::Soft
                        },
                        directive: TacticalDirective::Manual {
                            tempo: TempoMode::Balanced,
                            focus,
                        },
                    }
                }
            }
            Difficulty::Medium => {
                let tyre = if is_heavy_rain {
                    TyreCompound::FullWet
                } else if is_light_rain {
                    TyreCompound::Intermediate
                } else if is_sprint || is_cold {
                    TyreCompound::Soft
                } else {
                    TyreCompound::Medium
                };
                PreRaceStrategy {
                    starting_tyre: tyre,
                    directive: TacticalDirective::Manual {
                        tempo: TempoMode::Balanced,
                        focus,
                    },
                }
            }
            Difficulty::Hard => {
                if is_heavy_rain {
                    PreRaceStrategy {
                        starting_tyre: TyreCompound::FullWet,
                        directive: TacticalDirective::Manual {
                            tempo: TempoMode::Balanced,
                            focus,
                        },
                    }
                } else if is_light_rain {
                    PreRaceStrategy {
                        starting_tyre: TyreCompound::Intermediate,
                        directive: TacticalDirective::Manual {
                            tempo: TempoMode::Balanced,
                            focus: TacticalFocus::Attacking,
                        },
                    }
                } else if is_hot && !is_sprint {
                    PreRaceStrategy {
                        starting_tyre: if lap_count >= 15 {
                            TyreCompound::Hard
                        } else {
                            TyreCompound::Medium
                        },
                        directive: TacticalDirective::Manual {
                            tempo: TempoMode::Conservative,
                            focus,
                        },
                    }
                } else if is_cold || is_sprint {
                    PreRaceStrategy {
                        starting_tyre: TyreCompound::Soft,
                        directive: TacticalDirective::Manual {
                            tempo: if is_sprint {
                                TempoMode::Aggressive
                            } else {
                                TempoMode::Balanced
                            },
                            focus: TacticalFocus::Attacking,
                        },
                    }
                } else {
                    PreRaceStrategy {
                        starting_tyre: if car_id % 3 == 0 {
                            TyreCompound::Soft
                        } else {
                            TyreCompound::Medium
                        },
                        directive: TacticalDirective::Manual {
                            tempo: TempoMode::Balanced,
                            focus,
                        },
                    }
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_style_vec_deltas_and_clamping() {
        let base = [0.5, 0.5, 0.5, 0.5, 0.5];
        let cons_def = compute_effective_style_vec(
            base,
            TacticalDirective::Manual {
                tempo: TempoMode::Conservative,
                focus: TacticalFocus::Defensive,
            },
            None,
        );
        assert!((cons_def[0] - 0.29).abs() < 1e-5);
        assert!((cons_def[1] - 0.68).abs() < 1e-5);
        assert!((cons_def[2] - 0.50).abs() < 1e-5);
        assert!((cons_def[3] - 0.38).abs() < 1e-5);
        assert!((cons_def[4] - 0.68).abs() < 1e-5);

        let agg_atk = compute_effective_style_vec(
            [0.95, 0.05, 0.5, 0.95, 0.02],
            TacticalDirective::Manual {
                tempo: TempoMode::Aggressive,
                focus: TacticalFocus::Attacking,
            },
            None,
        );
        assert_eq!(agg_atk[0], 1.0);
        assert_eq!(agg_atk[1], 0.0);
        assert_eq!(agg_atk[3], 1.0);
        assert_eq!(agg_atk[4], 0.0);
    }

    #[test]
    fn all_manual_and_auto_directives_map_all_archetypes_within_unit_bounds() {
        use crate::roster::DriverArchetype;

        let archetypes = [
            DriverArchetype::ApexQualifier,
            DriverArchetype::LateBraker,
            DriverArchetype::TyreWhisperer,
            DriverArchetype::RainMaster,
            DriverArchetype::IronDefender,
            DriverArchetype::SmoothAllRounder,
        ];
        let ctx = AutoDirectiveContext {
            tyre_remaining_life: 0.42,
            tyre_temp_c: 112.0,
            tyre_optimal_max_c: 115.0,
            position: 6,
            race_progress: 0.65,
            track_wetness: 0.1,
        };
        for arch in archetypes {
            let base = arch.base_style_vec();
            for tempo in [
                TempoMode::Conservative,
                TempoMode::Balanced,
                TempoMode::Aggressive,
            ] {
                for focus in [TacticalFocus::Attacking, TacticalFocus::Defensive] {
                    let eff = compute_effective_style_vec(
                        base,
                        TacticalDirective::Manual { tempo, focus },
                        None,
                    );
                    assert!(eff.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
                }
            }
            let auto_eff = compute_effective_style_vec(base, TacticalDirective::Auto, Some(ctx));
            assert!(auto_eff
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        }
    }
}
