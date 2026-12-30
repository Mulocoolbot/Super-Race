use std::fs;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};

use crate::error::{SimError, SimResult};

pub const CALENDAR_SCHEMA_VERSION: u32 = 1;
pub const NUM_CALENDAR_ROUNDS: usize = 24;

pub const OFFICIAL_CALENDAR_SLUGS: [&str; NUM_CALENDAR_ROUNDS] = [
    "melbourne",
    "shanghai",
    "suzuka",
    "sakhir",
    "jeddah",
    "miami",
    "imola",
    "monaco",
    "barcelona",
    "montreal",
    "spielberg",
    "silverstone",
    "spa",
    "hungaroring",
    "zandvoort",
    "monza",
    "baku",
    "singapore",
    "cota",
    "mexico",
    "interlagos",
    "las_vegas",
    "lusail",
    "yas_marina",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LapPresetCounts {
    pub laps5: u16,
    pub laps7: u16,
    pub laps10: u16,
    pub laps15: u16,
    pub full: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarRound {
    pub round: u8,
    pub slug: String,
    pub gp_name_key: String,
    pub country_code: String,
    pub track_file: String,
    pub glb_file: String,
    pub biome_id: String,
    pub lighting_profile: String,
    pub lap_presets: LapPresetCounts,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarData {
    pub schema_version: u32,
    pub points_table: [u8; 10],
    pub fastest_lap_bonus: u8,
    pub rounds: Vec<CalendarRound>,
}

pub fn load_calendar_from_path(path: &Path) -> SimResult<CalendarData> {
    let raw = path.to_string_lossy();
    if raw.is_empty()
        || raw.contains('\0')
        || raw.contains("..")
        || path.components().any(|c| matches!(c, Component::ParentDir))
    {
        return Err(SimError::InvalidPath(format!(
            "invalid or unsafe calendar path: {}",
            path.display()
        )));
    }
    let json = fs::read_to_string(path)?;
    load_calendar_from_str(&json)
}

pub fn load_calendar_from_str(json: &str) -> SimResult<CalendarData> {
    let data: CalendarData = serde_json::from_str(json)?;
    if data.schema_version != CALENDAR_SCHEMA_VERSION {
        return Err(SimError::InvalidTrack(format!(
            "unsupported calendar schema_version {}, expected {CALENDAR_SCHEMA_VERSION}",
            data.schema_version
        )));
    }
    if data.rounds.len() != NUM_CALENDAR_ROUNDS {
        return Err(SimError::InvalidTrack(format!(
            "calendar must contain exactly {NUM_CALENDAR_ROUNDS} rounds, got {}",
            data.rounds.len()
        )));
    }
    for (idx, r) in data.rounds.iter().enumerate() {
        let expected_round = (idx + 1) as u8;
        if r.round != expected_round {
            return Err(SimError::InvalidTrack(format!(
                "calendar round order mismatch at index {idx}: expected {expected_round}, got {}",
                r.round
            )));
        }
        if r.slug != OFFICIAL_CALENDAR_SLUGS[idx] {
            return Err(SimError::InvalidTrack(format!(
                "calendar round {expected_round} slug mismatch: expected '{}', got '{}'",
                OFFICIAL_CALENDAR_SLUGS[idx], r.slug
            )));
        }
    }
    Ok(data)
}
