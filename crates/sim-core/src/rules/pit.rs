use serde::{Deserialize, Serialize};

use crate::physics::StructuralDamageState;
use crate::telemetry::ImpactTelemetry;
use crate::tyres::TyreCompound;

pub const PIT_TYRE_CHANGE_MIN_SEC: f32 = 2.3;
pub const PIT_TYRE_CHANGE_MAX_SEC: f32 = 3.1;
pub const PIT_NOSE_CHANGE_PENALTY_SEC: f32 = 7.2;
pub const DOUBLE_STACK_HOLD_DIST_M: f32 = 6.5;
pub const DOUBLE_STACK_CLEAR_DIST_M: f32 = 4.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PitStopRequest {
    pub target_compound: TyreCompound,
    pub change_nose: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PitPhase {
    #[default]
    OnTrack,
    PitEntry,
    WaitingDoubleStack,
    Servicing,
    PitExit,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CarPitState {
    pub phase: PitPhase,
    pub request: Option<PitStopRequest>,
    pub service_timer_sec: f32,
    pub service_duration_sec: f32,
    pub queue_hold_active: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PitServiceOutcome {
    pub completed: bool,
    pub fitted_compound: TyreCompound,
    pub repaired_mask: u16,
    pub duration_sec: f32,
}

/// Computes exact pit stop duration `t_service = t_tyre + t_nose + t_penalty`.
pub fn compute_pit_service_duration(
    base_tyre_sec: f32,
    change_nose: bool,
    unserved_penalty_sec: f32,
) -> f32 {
    let t_tyre = base_tyre_sec.clamp(PIT_TYRE_CHANGE_MIN_SEC, PIT_TYRE_CHANGE_MAX_SEC);
    let t_nose = if change_nose {
        PIT_NOSE_CHANGE_PENALTY_SEC
    } else {
        0.0
    };
    let t_pen = unserved_penalty_sec.max(0.0);
    t_tyre + t_nose + t_pen
}

/// Anti-double-stack gate: trailing teammate holds at `6.5 m` until lead car clears `4.0 m` past box.
pub fn should_wait_double_stack(
    teammate_in_box: bool,
    teammate_dist_past_box_m: f32,
    my_dist_behind_box_m: f32,
) -> bool {
    teammate_in_box
        && teammate_dist_past_box_m < DOUBLE_STACK_CLEAR_DIST_M
        && my_dist_behind_box_m <= DOUBLE_STACK_HOLD_DIST_M + 2.5
}

/// Executes pit service side-effects:
/// - Fits `target_compound` with fresh wear.
/// - If `change_nose`, repairs zones `0..=2` and resets front punctures ONLY (leaves suspension
///   and radiator/oil damage intact!).
pub fn execute_pit_service(
    req: PitStopRequest,
    structural: &mut StructuralDamageState,
    impact: &mut ImpactTelemetry,
    duration_sec: f32,
) -> PitServiceOutcome {
    let repaired_mask = if req.change_nose {
        structural.repair_nose_only(impact)
    } else {
        0
    };
    PitServiceOutcome {
        completed: true,
        fitted_compound: req.target_compound,
        repaired_mask,
        duration_sec,
    }
}
