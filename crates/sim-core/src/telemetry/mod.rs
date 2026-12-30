pub mod crash;
pub mod drama;
pub mod radio;

use serde::{Deserialize, Serialize};

pub use crash::{
    CrashTelemetrySnapshot, DamageEvent, FixedBuf, HazardKind, ImpactSurface, ImpactTelemetry,
    MarshalAction, MarshalState, MarshalTask, ModularPartSlot, PartRepairEvent, TrackHazard,
    MAX_ACTIVE_MARSHALS, MAX_CARS, MAX_DAMAGE_EVENTS_PER_TICK, MAX_REPAIR_EVENTS_PER_TICK,
    MAX_TRACK_HAZARDS, NO_CAR, NO_HAZARD, NO_MARSHAL, NO_SLOT,
};
pub use drama::{
    BroadcastDramaFocus, DRAMA_CHANNEL_BATTLE, DRAMA_CHANNEL_CONTROL, DRAMA_CHANNEL_INCIDENT,
    DRAMA_CHANNEL_NONE, DRAMA_CHANNEL_STRATEGY, W_BATTLE, W_CONTROL, W_INCIDENT, W_STRATEGY,
};
pub use radio::{
    RadioSpeakerHint, RadioTriggerBuffer, RadioTriggerKind, RadioUrgency, TeamRadioTrigger,
    MAX_RADIO_TRIGGERS_PER_TICK,
};

use crate::strategy::{Difficulty, TacticalDirective};
use crate::track::SurfaceZone;
use crate::tyres::TyreCompound;
use crate::weather::{LapPreset, WeatherCondition, WeatherRadar};
use crate::{NUM_CARS, NUM_TEAMS};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TCamColor {
    /// Car #1 of a team (black T-Cam).
    Primary,
    /// Car #2 of a team (fluorescent yellow T-Cam).
    Secondary,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PitBox {
    pub team_id: usize,
    pub s_m: f32,
    pub pos: [f32; 2],
    pub occupied_by_car_id: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SessionPhase {
    Practice,
    Q1,
    Q2,
    Q3,
    Race,
    Podium,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrackFlag {
    Green,
    Yellow,
    Vsc,
    SafetyCar,
    RedFlag,
    Checkered,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SectorFlag {
    Clear,
    Yellow,
    DoubleYellow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RaceFlags {
    pub global: TrackFlag,
    pub sectors: [SectorFlag; 3],
}

impl Default for RaceFlags {
    fn default() -> Self {
        Self {
            global: TrackFlag::Green,
            sectors: [SectorFlag::Clear; 3],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeatherTelemetry {
    pub weather_condition: WeatherCondition,
    pub track_wetness: f32,
    pub rain_intensity: f32,
    pub drying_line_factor: f32,
    pub track_temp_c: f32,
    pub ambient_temp_c: f32,
    pub forecast_wetness: [f32; 5],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaceControlTelemetry {
    pub flags: RaceFlags,
    pub start_lights_lit: u8,
    pub wet_race_declared: bool,
    pub drs_globally_enabled: bool,
    pub safety_car_active: bool,
    pub vsc_delta_target_sec: f32,
}

impl Default for RaceControlTelemetry {
    fn default() -> Self {
        Self {
            flags: RaceFlags::default(),
            start_lights_lit: 0,
            wet_race_declared: false,
            drs_globally_enabled: false,
            safety_car_active: false,
            vsc_delta_target_sec: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CarTelemetry {
    pub car_id: usize,
    pub team_id: usize,
    pub teammate_car_id: usize,
    pub car_number: u8,
    pub tcam_color: TCamColor,
    pub position: u8,
    pub lap: u16,
    pub sector: u8,
    pub s_distance: f32,
    pub lateral_offset: f32,
    pub speed_mps: f32,
    pub throttle: f32,
    pub brake: f32,
    pub steer: f32,
    pub gear: u8,
    pub rpm: f32,
    pub drs_available: bool,
    pub drs_active: bool,
    pub tyre_compound: TyreCompound,
    pub tyre_wear: f32,
    pub tyre_temp_c: f32,
    pub tactical_directive: TacticalDirective,
    pub effective_style_vec: [f32; 5],
    pub fuel_kg: f32,
    pub surface_zone: SurfaceZone,
    pub slip_angle_rad: f32,
    pub track_limits_warnings: u8,
    pub penalty_sec: f32,
    pub gap_to_leader_sec: f32,
    pub interval_ahead_sec: f32,
    pub in_pit: bool,
    pub is_teammate_in_pit: bool,
    pub blue_flag_active: bool,
    pub pit_stops: u8,
    pub damage_flags: u16,
    pub dnf: bool,
    /// Bevy Y-up world coordinates `[x, elevation, -y]`. Never exposed to `CarObservation`.
    pub world_pos_xyz: [f32; 3],
    /// Absolute world yaw in radians (`-PI..=PI`). Never exposed to `CarObservation`.
    pub world_yaw_rad: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryFrame {
    pub tick: u64,
    pub race_time_sec: f64,
    pub session_phase: SessionPhase,
    pub difficulty: Difficulty,
    pub lap_preset: LapPreset,
    pub total_laps: u16,
    pub ambient_temp_c: f32,
    pub track_temp_c: f32,
    pub weather_state: WeatherCondition,
    pub weather_radar: WeatherRadar,
    pub weather: WeatherTelemetry,
    pub race_control: RaceControlTelemetry,
    pub cars: [CarTelemetry; NUM_CARS],
    pub pit_boxes: [PitBox; NUM_TEAMS],
    pub crash: CrashTelemetrySnapshot,
    #[serde(default)]
    pub radio_triggers: RadioTriggerBuffer,
}

impl TelemetryFrame {
    pub fn is_double_stack_active(&self, team_id: usize) -> bool {
        if team_id >= NUM_TEAMS {
            return false;
        }
        let mut active_in_pit = 0_usize;
        for car in &self.cars {
            if car.team_id == team_id && car.in_pit && !car.dnf {
                active_in_pit += 1;
            }
        }
        active_in_pit >= 2
    }

    pub fn is_pit_box_occupied_by_teammate(&self, car_id: usize) -> bool {
        let Some(car) = self.cars.get(car_id) else {
            return false;
        };
        let Some(pit_box) = self.pit_boxes.get(car.team_id) else {
            return false;
        };
        pit_box.occupied_by_car_id == Some(car.teammate_car_id)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::physics::CarAction;
    use crate::roster::RosterManager;
    use crate::strategy::{GameMode, PreRaceStrategy};
    use crate::track::load_track_from_path;
    use crate::weather::WeatherConfig;
    use crate::world::SimWorld;
    use crate::OBS_DIM;

    #[test]
    fn telemetry_frame_json_roundtrip_and_observation_bounds() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates dir")
            .parent()
            .expect("workspace root")
            .join("assets")
            .join("tracks")
            .join("monza.json");
        let track = load_track_from_path(&path).expect("load monza.json");
        let roster = RosterManager::default_f1_roster()
            .resolve_grid(Some(0), None)
            .expect("resolve grid");
        let cfg = crate::strategy::SessionConfig {
            game_mode: GameMode::QuickRace,
            difficulty: Difficulty::Hard,
            lap_preset: LapPreset::Laps10,
            weather_config: WeatherConfig::CareerAuto,
            player_car_id: 0,
            race_seed: 202616,
            strategies: [PreRaceStrategy::default(); NUM_CARS],
        };
        let mut world = SimWorld::from_session_config(track, cfg, &roster).expect("build world");
        let frame = world.step(&[CarAction::default(); NUM_CARS]);

        let obs = world.observe_all();
        for o in &obs {
            assert_eq!(o.values.len(), OBS_DIM);
            assert!(o.is_valid());
        }

        let json = serde_json::to_string(&frame).expect("serialize TelemetryFrame");
        let decoded: TelemetryFrame =
            serde_json::from_str(&json).expect("deserialize TelemetryFrame");
        assert_eq!(decoded.difficulty, Difficulty::Hard);
        assert_eq!(decoded.lap_preset, LapPreset::Laps10);
        assert_eq!(decoded.total_laps, 10);
        assert_eq!(decoded.ambient_temp_c, frame.ambient_temp_c);
        assert_eq!(decoded.track_temp_c, frame.track_temp_c);
        assert_eq!(decoded.weather_state, frame.weather_state);
        assert_eq!(decoded.weather_radar, frame.weather_radar);
        assert_eq!(
            decoded.cars[0].tactical_directive,
            frame.cars[0].tactical_directive
        );
        assert_eq!(
            decoded.cars[0].effective_style_vec,
            frame.cars[0].effective_style_vec
        );
    }
}
