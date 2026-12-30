pub mod pit;
pub mod shield;
pub mod weekend;

pub use pit::{
    compute_pit_service_duration, execute_pit_service, should_wait_double_stack, CarPitState,
    PitPhase, PitServiceOutcome, PitStopRequest, DOUBLE_STACK_CLEAR_DIST_M,
    DOUBLE_STACK_HOLD_DIST_M, PIT_NOSE_CHANGE_PENALTY_SEC, PIT_TYRE_CHANGE_MAX_SEC,
    PIT_TYRE_CHANGE_MIN_SEC,
};
pub use shield::{
    RecoveryPhase, RuleShield, RuleShieldState, ShieldContext, BLUE_FLAG_THROTTLE_CAP,
    MARSHAL_ZONE_SPEED_CAP_MPS, PIT_LIMITER_APPROACH_M, SAFE_REJOIN_SCAN_M, SC_MIN_QUEUE_GAP_M,
    STALL_ACTIVATE_SEC, STALL_STRANDED_DNF_SEC, VSC_MIN_SPEED_MPS, VSC_SPEED_RATIO,
};
pub use weekend::{
    apply_grid_penalties, compute_red_flag_points_scale, scale_points_for_rank,
    ClassificationEntry, GridPenalty, LapTimeEntry, QualifyingResults, RaceClassification,
    StartProcedure, WeekendManager, WeekendPhase, FASTEST_LAP_BONUS_PTS, FULL_POINTS_TABLE,
};
