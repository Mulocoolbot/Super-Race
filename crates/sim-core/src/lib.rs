pub mod error;
pub mod observation;
pub mod physics;
pub mod telemetry;
pub mod track;
pub mod tyres;
pub mod weather;
pub mod world;

pub const NUM_CARS: usize = 20;
pub const NUM_TEAMS: usize = 10;
pub const CARS_PER_TEAM: usize = 2;
const _: () = assert!(NUM_TEAMS * CARS_PER_TEAM == NUM_CARS);

pub use error::{SimError, SimResult};
pub use observation::{
    CarObservation, LOOKAHEAD_DISTANCES_M, OBS_DIM, RAYCAST_ANGLES_DEG, RAYCAST_MAX_DIST_M,
};
pub use physics::{
    compute_aero, AeroForces, CarAction, VehicleState, ACT_DIM, BASE_MASS_KG, DAMAGE_FRONT_WING,
    DAMAGE_REAR_WING, DAMAGE_SUSPENSION, DEFAULT_FUEL_KG, FIXED_DT, SUBSTEPS,
};
pub use telemetry::{
    CarTelemetry, PitBox, RaceControlTelemetry, RaceFlags, SectorFlag, SessionPhase, TCamColor,
    TelemetryFrame, TrackFlag, WeatherTelemetry,
};
pub use track::{
    load_track_from_path, load_track_from_str, ControlPoint, DrsZone, GridSlot, PitBoxSpec,
    PitLaneData, SurfaceZone, Track, TrackData, TrackProjection, TrackSample, TrackSide,
};
pub use tyres::{TyreCompound, TyreSpec, TyreState};
pub use weather::{WeatherCondition, WeatherState};
pub use world::{
    CarRuntimeState, SimWorld, BLUE_FLAG_GAP_SEC, DEFAULT_CAR_NUMBERS, DEFAULT_TOTAL_LAPS,
};
