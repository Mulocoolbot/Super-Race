pub mod hazards;
pub mod marshal_fsm;

pub use hazards::{
    evaluate_car_hazards, sector_distance, sharp_carbon_puncture_prob, step_ballistic_hazards,
    HazardCooldownRing, HazardHitOutcome, DETACHED_PART_MAX_HITS, HAZARD_COOLDOWN_SEC,
    HAZARD_COOLDOWN_SLOTS, SECONDARY_DEBRIS_MASS_KG,
};
pub use marshal_fsm::{
    RaceControlFsm, RaceControlPhase, MARSHAL_ABORT_GAP_SEC, MARSHAL_ENTER_SPEED_MPS,
    MARSHAL_EXIT_SPEED_MPS, MARSHAL_SAFE_GAP_VSC_SEC, MARSHAL_SAFE_GAP_YELLOW_SEC,
    RED_FLAG_WETNESS_THRESHOLD, VSC_ENDING_DURATION_SEC,
};
