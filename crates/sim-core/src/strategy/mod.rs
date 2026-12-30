pub mod difficulty;
pub mod in_race;
pub mod pre_race;
pub mod validator;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

pub use difficulty::{Difficulty, DifficultyConfig};
pub use in_race::{
    EngineerDecision, RaceEngineer, DOUBLE_STACK_MIN_GAP_SEC, UNDERCUT_GAP_THRESHOLD_SEC,
    UNDERCUT_MIN_STUCK_LAPS, VSC_SC_PIT_LOSS_DISCOUNT,
};
pub use pre_race::{PlannedStop, PreRaceStrategist, StintPlan};
pub use validator::{
    compound_dry_bit, distinct_dry_count, LegalStrategyValidator, StrategyValidationError,
};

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
            out[0] -= 0.15;
            out[1] += 0.18;
            out[3] -= 0.12;
        }
        TempoMode::Balanced => {}
        TempoMode::Aggressive => {
            out[0] += 0.18;
            out[1] -= 0.18;
            out[3] += 0.15;
        }
    }

    match focus {
        TacticalFocus::Attacking => {
            out[0] += 0.10;
            out[3] += 0.08;
            out[4] -= 0.06;
        }
        TacticalFocus::Defensive => {
            out[0] -= 0.06;
            out[4] += 0.18;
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

/// Deterministic baseline pre-race AI strategist contract preserved from Sprint 1.6.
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
