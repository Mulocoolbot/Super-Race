pub mod ai;
pub mod error;
pub mod observation;
pub mod physics;
pub mod roster;
pub mod strategy;
pub mod telemetry;
pub mod track;
pub mod tyres;
pub mod weather;
pub mod world;

pub const NUM_CARS: usize = 20;
pub const NUM_TEAMS: usize = 10;
pub const CARS_PER_TEAM: usize = 2;
const _: () = assert!(NUM_TEAMS * CARS_PER_TEAM == NUM_CARS);

pub use ai::{
    compute_canonical_payload_sha256, compute_step_reward, encode_surrogate_features,
    f1_points_for_rank, DenseLayer, DriverPolicy, DriverScratch, MlpActivation, MlpNetwork,
    MlpScratch, ModelFile, RewardInput, RewardOutput, RewardPrevState, SurrogateModel,
    SurrogatePrediction, SurrogateScratch, F1_POINTS_TABLE, KAPPA_CORNER, MAX_HIDDEN_WIDTH,
    MODEL_SCHEMA_VERSION, REWARD_DT, STALL_GRACE_TICKS, STALL_TRUNCATE_TICKS, SURROGATE_IN_DIM,
    SURROGATE_OUT_DIM, V_REF_MPS,
};
pub use error::{SimError, SimResult};
pub use observation::{
    CarObservation, LOOKAHEAD_DISTANCES_M, OBS_DIM, OBS_IDX_AMBIENT_TEMP_NORM,
    OBS_IDX_STYLE_VEC_START, OBS_IDX_TRACK_TEMP_NORM, RAYCAST_ANGLES_DEG, RAYCAST_MAX_DIST_M,
};
pub use physics::{
    compute_aero, AeroForces, CarAction, VehicleState, ACT_DIM, BASE_MASS_KG, DAMAGE_FRONT_WING,
    DAMAGE_REAR_WING, DAMAGE_SUSPENSION, DEFAULT_FUEL_KG, FIXED_DT, SUBSTEPS,
};
pub use roster::{
    load_roster_from_path, load_roster_from_str, DriverArchetype, DriverSpec,
    PlayerCharacterOverride, ResolvedDriver, RosterData, RosterManager, TCamColors, TeamLivery,
    TeamSpec, RETIRED_CAR_NUMBER, TCAM_PRIMARY_HEX, TCAM_SECONDARY_HEX,
};
pub use strategy::{
    compute_effective_style_vec, generate_ai_strategies, generate_ai_strategies_with_temp,
    AutoDirectiveContext, Difficulty, DifficultyConfig, EngineerDecision, GameMode, PlannedStop,
    PreRaceStrategist, PreRaceStrategy, RaceEngineer, SessionConfig, StintPlan, TacticalDirective,
    TacticalFocus, TempoMode, DOUBLE_STACK_MIN_GAP_SEC, UNDERCUT_GAP_THRESHOLD_SEC,
    UNDERCUT_MIN_STUCK_LAPS, VSC_SC_PIT_LOSS_DISCOUNT,
};
pub use telemetry::{
    CarTelemetry, CrashTelemetrySnapshot, DamageEvent, FixedBuf, HazardKind, ImpactSurface,
    ImpactTelemetry, MarshalAction, MarshalState, MarshalTask, ModularPartSlot, PartRepairEvent,
    PitBox, RaceControlTelemetry, RaceFlags, SectorFlag, SessionPhase, TCamColor, TelemetryFrame,
    TrackFlag, TrackHazard, WeatherTelemetry, MAX_ACTIVE_MARSHALS, MAX_CARS,
    MAX_DAMAGE_EVENTS_PER_TICK, MAX_REPAIR_EVENTS_PER_TICK, MAX_TRACK_HAZARDS, NO_CAR, NO_HAZARD,
    NO_MARSHAL, NO_SLOT,
};
pub use track::{
    load_track_from_path, load_track_from_str, ClimateProfile, ClimateZone, ControlPoint, DrsZone,
    GridSlot, PitBoxSpec, PitLaneData, SessionTime, SurfaceZone, Track, TrackData, TrackProjection,
    TrackSample, TrackSide, MIN_RAIN_EVENT_PROB_FLOOR,
};
pub use tyres::{
    TyreCompound, TyreSpec, TyreState, MAX_TYRE_TEMP_C, MIN_EFFECTIVE_GRIP, MIN_TYRE_TEMP_C,
};
pub use weather::{
    LapPreset, RadarForecastStep, WeatherCondition, WeatherConfig, WeatherPreset, WeatherRadar,
    WeatherRegime, WeatherState, RADAR_CONFIDENCE_BY_OFFSET, RADAR_HORIZON_LAPS,
};
pub use world::{
    CarRuntimeState, CarStepEvents, SimWorld, BLUE_FLAG_GAP_SEC, DEFAULT_CAR_NUMBERS,
    DEFAULT_TOTAL_LAPS,
};
