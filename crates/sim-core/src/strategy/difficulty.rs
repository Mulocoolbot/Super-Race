use serde::{Deserialize, Serialize};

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

    pub fn config(self) -> DifficultyConfig {
        DifficultyConfig::for_difficulty(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DifficultyConfig {
    pub eval_noise_sec: f32,
    pub softmax_temp: f32,
    pub radar_horizon_laps: u8,
    pub reaction_delay_laps: u8,
    pub enable_traffic_projection: bool,
    pub enable_undercut_logic: bool,
    pub dynamic_thermal_directive: bool,
    pub thermal_blindness_bias: f32,
}

impl DifficultyConfig {
    pub const EASY: Self = Self {
        eval_noise_sec: 4.5,
        softmax_temp: 0.85,
        radar_horizon_laps: 1,
        reaction_delay_laps: 1,
        enable_traffic_projection: false,
        enable_undercut_logic: false,
        dynamic_thermal_directive: false,
        thermal_blindness_bias: 0.65,
    };

    pub const MEDIUM: Self = Self {
        eval_noise_sec: 1.5,
        softmax_temp: 0.35,
        radar_horizon_laps: 3,
        reaction_delay_laps: 0,
        enable_traffic_projection: true,
        enable_undercut_logic: false,
        dynamic_thermal_directive: true,
        thermal_blindness_bias: 0.15,
    };

    pub const HARD: Self = Self {
        eval_noise_sec: 0.25,
        softmax_temp: 0.05,
        radar_horizon_laps: 5,
        reaction_delay_laps: 0,
        enable_traffic_projection: true,
        enable_undercut_logic: true,
        dynamic_thermal_directive: true,
        thermal_blindness_bias: 0.0,
    };

    pub fn for_difficulty(difficulty: Difficulty) -> Self {
        match difficulty {
            Difficulty::Easy => Self::EASY,
            Difficulty::Medium => Self::MEDIUM,
            Difficulty::Hard => Self::HARD,
        }
    }
}
