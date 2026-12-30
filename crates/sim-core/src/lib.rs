pub mod ai;
pub mod error;
pub mod observation;
pub mod physics;
pub mod race_control;
pub mod roster;
pub mod rules;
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
    CarObservation, ExtendedCarObservation, EXT_OBS_DIM, HAZARD_LOOKAHEAD_MAX_M,
    LOOKAHEAD_DISTANCES_M, OBS_DIM, OBS_IDX_AIR_DENSITY_NORM, OBS_IDX_AMBIENT_TEMP_NORM,
    OBS_IDX_DAMAGE_DOWNFORCE_RATIO, OBS_IDX_HAZARD_DIST_NORM, OBS_IDX_HAZARD_KIND_NORM,
    OBS_IDX_HAZARD_LAT_OFFSET, OBS_IDX_HAZARD_RADIUS_NORM, OBS_IDX_STEERING_PULL_NORM,
    OBS_IDX_STYLE_VEC_START, OBS_IDX_TRACK_TEMP_NORM, RAYCAST_ANGLES_DEG, RAYCAST_MAX_DIST_M,
};
pub use physics::{
    compute_aero, compute_aero_full, compute_impact_impulses, contact_torque_delta_omega,
    effective_restitution, surface_stiffness, tecpro_compression_m, wheel_launch_delta_vy,
    AeroForces, CarAction, ImpactResolution, StructuralDamageState, SubstepEnvModifiers,
    VehicleState, ACT_DIM, BASE_MASS_KG, CRASH_SLIDING_MU, CRASH_YAW_INERTIA_KG_M2,
    DAMAGE_FRONT_WING, DAMAGE_REAR_WING, DAMAGE_SUSPENSION, DEFAULT_FUEL_KG, FIXED_DT,
    MAX_IMPACT_G_LOCAL, MAX_STEERING_PULL_RAD, NUM_DAMAGE_ZONES, SUBSTEPS, ZONE_ENERGY_THRESHOLDS,
    ZONE_MONOCOQUE_CORE, ZONE_POWER_UNIT_GEARBOX,
};
pub use race_control::{
    evaluate_car_hazards, sector_distance, sharp_carbon_puncture_prob, step_ballistic_hazards,
    HazardCooldownRing, HazardHitOutcome, RaceControlFsm, RaceControlPhase, DETACHED_PART_MAX_HITS,
    HAZARD_COOLDOWN_SEC, HAZARD_COOLDOWN_SLOTS, MARSHAL_ABORT_GAP_SEC, MARSHAL_ENTER_SPEED_MPS,
    MARSHAL_EXIT_SPEED_MPS, MARSHAL_SAFE_GAP_VSC_SEC, MARSHAL_SAFE_GAP_YELLOW_SEC,
    RED_FLAG_WETNESS_THRESHOLD, SECONDARY_DEBRIS_MASS_KG, VSC_ENDING_DURATION_SEC,
};
pub use roster::{
    load_roster_from_path, load_roster_from_str, DriverArchetype, DriverSpec,
    PlayerCharacterOverride, ResolvedDriver, RosterData, RosterManager, TCamColors, TeamLivery,
    TeamSpec, RETIRED_CAR_NUMBER, TCAM_PRIMARY_HEX, TCAM_SECONDARY_HEX,
};
pub use rules::{
    apply_grid_penalties, compute_pit_service_duration, compute_red_flag_points_scale,
    execute_pit_service, scale_points_for_rank, should_wait_double_stack, CarPitState,
    ClassificationEntry, GridPenalty, LapTimeEntry, PitPhase, PitServiceOutcome, PitStopRequest,
    QualifyingResults, RaceClassification, RecoveryPhase, RuleShield, RuleShieldState,
    ShieldContext, StartProcedure, WeekendManager, WeekendPhase, BLUE_FLAG_THROTTLE_CAP,
    DOUBLE_STACK_CLEAR_DIST_M, DOUBLE_STACK_HOLD_DIST_M, FASTEST_LAP_BONUS_PTS, FULL_POINTS_TABLE,
    MARSHAL_ZONE_SPEED_CAP_MPS, PIT_LIMITER_APPROACH_M, PIT_NOSE_CHANGE_PENALTY_SEC,
    PIT_TYRE_CHANGE_MAX_SEC, PIT_TYRE_CHANGE_MIN_SEC, SAFE_REJOIN_SCAN_M, SC_MIN_QUEUE_GAP_M,
    STALL_ACTIVATE_SEC, STALL_STRANDED_DNF_SEC, VSC_MIN_SPEED_MPS, VSC_SPEED_RATIO,
};
pub use strategy::{
    compound_dry_bit, compute_effective_style_vec, distinct_dry_count, generate_ai_strategies,
    generate_ai_strategies_with_temp, AutoDirectiveContext, Difficulty, DifficultyConfig,
    EngineerDecision, GameMode, LegalStrategyValidator, PlannedStop, PreRaceStrategist,
    PreRaceStrategy, RaceEngineer, SessionConfig, StintPlan, StrategyValidationError,
    TacticalDirective, TacticalFocus, TempoMode, DOUBLE_STACK_MIN_GAP_SEC,
    UNDERCUT_GAP_THRESHOLD_SEC, UNDERCUT_MIN_STUCK_LAPS, VSC_SC_PIT_LOSS_DISCOUNT,
};
pub use telemetry::{
    BroadcastDramaFocus, CarTelemetry, CrashTelemetrySnapshot, DamageEvent, FixedBuf, HazardKind,
    ImpactSurface, ImpactTelemetry, MarshalAction, MarshalState, MarshalTask, ModularPartSlot,
    PartRepairEvent, PitBox, RaceControlTelemetry, RaceFlags, RadioSpeakerHint, RadioTriggerBuffer,
    RadioTriggerKind, RadioUrgency, SectorFlag, SessionPhase, TCamColor, TeamRadioTrigger,
    TelemetryFrame, TrackFlag, TrackHazard, WeatherTelemetry, DRAMA_CHANNEL_BATTLE,
    DRAMA_CHANNEL_CONTROL, DRAMA_CHANNEL_INCIDENT, DRAMA_CHANNEL_NONE, DRAMA_CHANNEL_STRATEGY,
    MAX_ACTIVE_MARSHALS, MAX_CARS, MAX_DAMAGE_EVENTS_PER_TICK, MAX_RADIO_TRIGGERS_PER_TICK,
    MAX_REPAIR_EVENTS_PER_TICK, MAX_TRACK_HAZARDS, NO_CAR, NO_HAZARD, NO_MARSHAL, NO_SLOT,
    W_BATTLE, W_CONTROL, W_INCIDENT, W_STRATEGY,
};
pub use track::{
    compute_air_density_rel, load_calendar_from_path, load_calendar_from_str, load_track_from_path,
    load_track_from_str, BarrierKind, BiomeId, BroadcastCorner, BroadcastMetadata, BroadcastSector,
    CalendarData, CalendarRound, ClimateProfile, ClimateZone, ControlNodeV2, ControlPoint, DrsZone,
    GridSlot, LapPresetCounts, LightingProfile, MarshalPost, PitBoxSpec, PitLaneData,
    ProceduralTrackGenerator, RaceParameters, SegmentArchetype, SessionTime, SplineV2,
    StartingGridV2, SurfaceZone, Track, TrackData, TrackEnvironment, TrackMeta, TrackProjection,
    TrackSample, TrackSide, TrackValidator, CALENDAR_SCHEMA_VERSION, MAX_VALID_ALTITUDE_M,
    MAX_VALID_LAP_LENGTH_M, MIN_RAIN_EVENT_PROB_FLOOR, MIN_VALID_ALTITUDE_M,
    MIN_VALID_LAP_LENGTH_M, NUM_CALENDAR_ROUNDS, OFFICIAL_CALENDAR_SLUGS,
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
