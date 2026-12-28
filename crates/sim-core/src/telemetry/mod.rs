use serde::{Deserialize, Serialize};

use crate::track::SurfaceZone;
use crate::tyres::TyreCompound;
use crate::weather::WeatherCondition;

pub const TELEMETRY_NUM_CARS: usize = 15;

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
    pub air_temp_c: f32,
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
    pub car_id: u8,
    pub team_id: u8,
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
    pub fuel_kg: f32,
    pub surface_zone: SurfaceZone,
    pub slip_angle_rad: f32,
    pub track_limits_warnings: u8,
    pub penalty_sec: f32,
    pub gap_to_leader_sec: f32,
    pub interval_ahead_sec: f32,
    pub in_pit: bool,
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
    pub total_laps: u16,
    pub weather: WeatherTelemetry,
    pub race_control: RaceControlTelemetry,
    pub cars: [CarTelemetry; TELEMETRY_NUM_CARS],
}
