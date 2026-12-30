pub mod career_save;

use bevy::prelude::*;
use sim_core::{
    load_calendar_from_path, CalendarData, Difficulty, DriverArchetype, LapPreset, PlannedStop,
    StintPlan, TyreCompound, WeatherConfig, WeatherPreset, WeekendManager, CARS_PER_TEAM,
};

pub use career_save::{
    default_career_save_path, load_career_from_path, save_career_atomic, CareerSaveData,
    RoundResultRecord, CAREER_SAVE_SCHEMA_VERSION, MAX_CAREER_SAVE_BYTES,
};

use crate::assets_loader::ResolvedAssets;

pub const DEFAULT_PLAYER_COUNTRY_CODE: &str = "IDN";

pub const CAREER_NAME_PRESETS: [&str; 6] = [
    "Raka Pratama",
    "Bima Saputra",
    "Arya Kusuma",
    "Daniel Hartono",
    "Lucas Meyer",
    "Soren Lind",
];

pub const CAREER_CODE_PRESETS: [&str; 6] = ["RAK", "BIM", "ARY", "DAN", "LUC", "SOR"];

pub const ALL_ARCHETYPES: [DriverArchetype; 6] = [
    DriverArchetype::ApexQualifier,
    DriverArchetype::LateBraker,
    DriverArchetype::TyreWhisperer,
    DriverArchetype::RainMaster,
    DriverArchetype::IronDefender,
    DriverArchetype::SmoothAllRounder,
];

#[derive(Resource, Debug, Clone)]
pub struct SessionState {
    pub calendar: CalendarData,
    pub selected_round_idx: usize,
    pub player_car_id: usize,
    pub player_team_id: u8,
    pub lap_preset: LapPreset,
    pub difficulty: Difficulty,
    pub full_weekend: bool,
    pub weather_preset: Option<WeatherPreset>,
    pub dynamic_weather: bool,
    pub planned_strategy: StintPlan,
    pub active_weekend: Option<WeekendManager>,
    pub is_career_session: bool,
    pub career: Option<CareerSaveData>,
    pub career_save_path: std::path::PathBuf,
    pub career_name_idx: usize,
    pub career_number: u8,
    pub career_archetype_idx: usize,
    pub box_target_tyre: TyreCompound,
    pub box_change_nose: bool,
    pub director_tempo: sim_core::TempoMode,
    pub director_focus: sim_core::TacticalFocus,
    pub last_radio_key: Option<&'static str>,
    pub last_radio_speaker_key: &'static str,
    pub last_radio_ttl_sec: f32,
}

impl SessionState {
    pub fn load(assets_root: &std::path::Path) -> Result<Self, String> {
        let calendar = load_calendar_from_path(&assets_root.join("calendar.json"))
            .map_err(|e| format!("load calendar.json: {e}"))?;
        let career_save_path = default_career_save_path();
        let career = load_career_from_path(&career_save_path);
        let default_plan = StintPlan {
            starting_tyre: TyreCompound::Medium,
            initial_directive: sim_core::TacticalDirective::default(),
            planned_stops: [
                Some(PlannedStop {
                    target_lap: 5,
                    target_tyre: TyreCompound::Hard,
                }),
                None,
                None,
            ],
            stop_count: 1,
        };
        Ok(Self {
            calendar,
            selected_round_idx: 15, // Monza default (Round 16)
            player_car_id: 0,
            player_team_id: 0,
            lap_preset: LapPreset::Laps10,
            difficulty: Difficulty::Hard,
            full_weekend: false,
            weather_preset: None,
            dynamic_weather: true,
            planned_strategy: default_plan,
            active_weekend: None,
            is_career_session: false,
            career,
            career_save_path,
            career_name_idx: 0,
            career_number: 27,
            career_archetype_idx: 5,
            box_target_tyre: TyreCompound::Medium,
            box_change_nose: false,
            director_tempo: sim_core::TempoMode::Balanced,
            director_focus: sim_core::TacticalFocus::Attacking,
            last_radio_key: None,
            last_radio_speaker_key: "radio.speaker_engineer",
            last_radio_ttl_sec: 0.0,
        })
    }

    pub fn set_player_car(&mut self, car_id: usize) {
        let clamped = car_id.min(sim_core::NUM_CARS - 1);
        self.player_car_id = clamped;
        self.player_team_id = (clamped / CARS_PER_TEAM) as u8;
    }

    pub fn active_weather_config(&self) -> WeatherConfig {
        match self.weather_preset {
            None => WeatherConfig::CareerAuto,
            Some(preset) => WeatherConfig::QuickRace {
                preset,
                dynamic_weather: self.dynamic_weather,
            },
        }
    }

    pub fn current_round(&self) -> &sim_core::CalendarRound {
        &self.calendar.rounds[self.selected_round_idx.min(self.calendar.rounds.len() - 1)]
    }

    pub fn resolved_laps(&self) -> u16 {
        self.lap_preset
            .resolve_laps(self.current_round().lap_presets.full)
    }

    pub fn save_career(&self) -> std::io::Result<()> {
        if let Some(c) = &self.career {
            save_career_atomic(&self.career_save_path, c)?;
        }
        Ok(())
    }
}

pub struct SessionPlugin;

impl Plugin for SessionPlugin {
    fn build(&self, app: &mut App) {
        let assets_root = app
            .world()
            .get_resource::<ResolvedAssets>()
            .map(|r| r.root.clone())
            .unwrap_or_else(|| std::path::PathBuf::from("assets"));
        let state = SessionState::load(&assets_root)
            .unwrap_or_else(|e| panic!("Failed to load SessionState: {e}"));
        app.insert_resource(state);
    }
}
