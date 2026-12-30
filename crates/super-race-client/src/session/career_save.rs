use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sim_core::{Difficulty, PlayerCharacterOverride, RaceClassification, NUM_CARS, NUM_TEAMS};

pub const CAREER_SAVE_SCHEMA_VERSION: u32 = 1;
pub const MAX_CAREER_SAVE_BYTES: u64 = 256 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoundResultRecord {
    pub round: u8,
    pub track_slug: String,
    pub winner_car_id: usize,
    pub fastest_lap_car_id: usize,
    pub points_scale_pct: u8,
    pub player_position: u8,
    pub player_points: u8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CareerSaveData {
    pub schema_version: u32,
    pub player_override: PlayerCharacterOverride,
    pub player_car_id: usize,
    pub player_team_id: u8,
    pub difficulty: Difficulty,
    pub current_round: u8,
    pub completed_rounds: Vec<RoundResultRecord>,
    pub driver_points: Vec<u16>,
    pub constructor_points: Vec<u16>,
    pub season_complete: bool,
}

impl Default for CareerSaveData {
    fn default() -> Self {
        Self {
            schema_version: CAREER_SAVE_SCHEMA_VERSION,
            player_override: PlayerCharacterOverride {
                archetype: sim_core::DriverArchetype::SmoothAllRounder,
                name: "Raka Pratama".to_string(),
                country_code: "IDN".to_string(),
                preferred_number: 27,
                short_code: "RAK".to_string(),
            },
            player_car_id: 0,
            player_team_id: 0,
            difficulty: Difficulty::Medium,
            current_round: 1,
            completed_rounds: Vec::new(),
            driver_points: vec![0; NUM_CARS],
            constructor_points: vec![0; NUM_TEAMS],
            season_complete: false,
        }
    }
}

impl CareerSaveData {
    pub fn sanitize(&mut self) {
        self.schema_version = CAREER_SAVE_SCHEMA_VERSION;
        self.player_car_id = self.player_car_id.min(NUM_CARS - 1);
        self.player_team_id = (self.player_car_id / sim_core::CARS_PER_TEAM) as u8;
        self.current_round = self.current_round.clamp(1, 24);
        if self.player_override.name.trim().is_empty() {
            self.player_override.name = "Raka Pratama".to_string();
        } else if self.player_override.name.chars().count() > 32 {
            self.player_override.name = self.player_override.name.chars().take(32).collect();
        }
        if self.player_override.short_code.len() != 3
            || !self
                .player_override
                .short_code
                .chars()
                .all(|c| c.is_ascii_alphabetic())
        {
            self.player_override.short_code = "RAK".to_string();
        } else {
            self.player_override.short_code = self.player_override.short_code.to_ascii_uppercase();
        }
        if self.player_override.country_code.len() != 3
            || !self
                .player_override
                .country_code
                .chars()
                .all(|c| c.is_ascii_alphabetic())
        {
            self.player_override.country_code = "IDN".to_string();
        } else {
            self.player_override.country_code =
                self.player_override.country_code.to_ascii_uppercase();
        }
        if self.player_override.preferred_number < 2
            || self.player_override.preferred_number > 99
            || self.player_override.preferred_number == sim_core::RETIRED_CAR_NUMBER
        {
            self.player_override.preferred_number = 27;
        }
        self.completed_rounds.truncate(24);
        for rec in &mut self.completed_rounds {
            rec.round = rec.round.clamp(1, 24);
            rec.winner_car_id = rec.winner_car_id.min(NUM_CARS - 1);
            rec.fastest_lap_car_id = rec.fastest_lap_car_id.min(NUM_CARS - 1);
            rec.points_scale_pct = rec.points_scale_pct.min(100);
            rec.player_position = rec.player_position.clamp(1, NUM_CARS as u8);
            rec.player_points = rec.player_points.min(26);
        }
        if self.driver_points.len() != NUM_CARS {
            self.driver_points.resize(NUM_CARS, 0);
        }
        if self.constructor_points.len() != NUM_TEAMS {
            self.constructor_points.resize(NUM_TEAMS, 0);
        }
    }

    pub fn record_round(&mut self, round: u8, track_slug: &str, class: &RaceClassification) {
        let mut player_pos = 20_u8;
        let mut player_pts = 0_u8;
        for entry in &class.entries {
            if entry.car_id < self.driver_points.len() {
                self.driver_points[entry.car_id] =
                    self.driver_points[entry.car_id].saturating_add(entry.points_awarded as u16);
            }
            if entry.team_id < self.constructor_points.len() {
                self.constructor_points[entry.team_id] = self.constructor_points[entry.team_id]
                    .saturating_add(entry.points_awarded as u16);
            }
            if entry.car_id == self.player_car_id {
                player_pos = entry.position;
                player_pts = entry.points_awarded;
            }
        }
        self.completed_rounds.push(RoundResultRecord {
            round,
            track_slug: track_slug.to_string(),
            winner_car_id: class.entries[0].car_id,
            fastest_lap_car_id: class.fastest_lap_car_id,
            points_scale_pct: class.points_scale_pct,
            player_position: player_pos,
            player_points: player_pts,
        });
        if round >= 24 {
            self.season_complete = true;
            self.current_round = 24;
        } else {
            self.current_round = (round + 1).min(24);
        }
    }
}

pub fn default_career_save_path() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("SuperRace")
            .join("career_save.json")
    } else {
        PathBuf::from("career_save.json")
    }
}

/// Atomically persists `career_save.json` via `.tmp` -> `sync_all()` -> `rename()`.
pub fn save_career_atomic(path: &Path, data: &CareerSaveData) -> std::io::Result<()> {
    let mut sanitized = data.clone();
    sanitized.sanitize();
    let json = serde_json::to_string_pretty(&sanitized)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    if json.len() as u64 > MAX_CAREER_SAVE_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "career save exceeds 256 KB limit",
        ));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        "{}.tmp",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("career_save.json")
    );
    let tmp_path = path.with_file_name(tmp_name);
    let res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(json.as_bytes())?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

/// Loads `career_save.json` with `<= 256 KB` bounded read and `.corrupt.bak` recovery.
pub fn load_career_from_path(path: &Path) -> Option<CareerSaveData> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    if meta.len() > MAX_CAREER_SAVE_BYTES {
        backup_corrupt_career(path);
        return None;
    }
    let file = File::open(path).ok()?;
    let mut bytes = Vec::with_capacity(meta.len().min(MAX_CAREER_SAVE_BYTES) as usize);
    if file
        .take(MAX_CAREER_SAVE_BYTES + 1)
        .read_to_end(&mut bytes)
        .is_err()
        || bytes.len() as u64 > MAX_CAREER_SAVE_BYTES
    {
        backup_corrupt_career(path);
        return None;
    }
    let raw = match std::str::from_utf8(&bytes) {
        Ok(s) => s,
        Err(_) => {
            backup_corrupt_career(path);
            return None;
        }
    };
    match serde_json::from_str::<CareerSaveData>(raw) {
        Ok(mut parsed) => {
            parsed.sanitize();
            Some(parsed)
        }
        Err(_) => {
            backup_corrupt_career(path);
            None
        }
    }
}

fn backup_corrupt_career(path: &Path) {
    let bak_name = format!(
        "{}.corrupt.bak",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("career_save.json")
    );
    let _ = fs::rename(path, path.with_file_name(bak_name));
}
