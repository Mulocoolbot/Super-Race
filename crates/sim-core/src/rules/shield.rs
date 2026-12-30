use crate::physics::CarAction;
use crate::telemetry::{FixedBuf, MarshalState, MarshalTask, TrackFlag, MAX_ACTIVE_MARSHALS};
use crate::track::Track;

pub const PIT_LIMITER_APPROACH_M: f32 = 15.0;
pub const VSC_SPEED_RATIO: f32 = 0.62;
pub const VSC_MIN_SPEED_MPS: f32 = 22.0;
pub const SC_MIN_QUEUE_GAP_M: f32 = 12.0;
pub const MARSHAL_ZONE_SPEED_CAP_MPS: f32 = 32.0;
pub const BLUE_FLAG_THROTTLE_CAP: f32 = 0.55;
pub const STALL_ACTIVATE_SEC: f32 = 2.0;
pub const STALL_STRANDED_DNF_SEC: f32 = 14.0;
pub const SAFE_REJOIN_SCAN_M: f32 = 65.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RecoveryPhase {
    #[default]
    None,
    Stabilize,
    BackOff,
    SafeRejoinWait,
    AlignForward,
    StrandedDnf,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RuleShieldState {
    pub stall_timer_sec: f32,
    pub recovery_phase: RecoveryPhase,
    pub recovery_total_sec: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct ShieldContext {
    pub speed_mps: f32,
    pub lateral_offset: f32,
    pub s_distance: f32,
    pub heading_err_rad: f32,
    pub in_pit: bool,
    pub pit_requested: bool,
    pub blue_flag_active: bool,
    pub global_flag: TrackFlag,
    pub sector_yellow: bool,
    pub car_ahead_dist_m: f32,
    pub min_traffic_dist_m: f32,
    pub v_ref_mps: f32,
    pub active_marshal_on_sector: Option<f32>,
}

/// Deterministic Safety & Rule Shield filtering every `CarAction` prior to physics integration.
pub struct RuleShield;

impl RuleShield {
    pub fn filter_action(
        state: &mut RuleShieldState,
        raw: CarAction,
        ctx: &ShieldContext,
        track: &Track,
        dt: f32,
    ) -> CarAction {
        let mut action = raw.sanitized();

        // 1. Stall / Spin Auto-Recovery FSM
        let stuck = ctx.speed_mps < 2.2 && !ctx.in_pit;
        if stuck {
            state.stall_timer_sec += dt;
            if state.stall_timer_sec >= STALL_ACTIVATE_SEC {
                state.recovery_total_sec += dt;
                if state.recovery_total_sec > STALL_STRANDED_DNF_SEC {
                    state.recovery_phase = RecoveryPhase::StrandedDnf;
                    return CarAction {
                        throttle: 0.0,
                        brake: 1.0,
                        steer: 0.0,
                        drs_request: false,
                    };
                }
                state.recovery_phase = if ctx.heading_err_rad.abs() > 1.2 {
                    RecoveryPhase::Stabilize
                } else if ctx.lateral_offset.abs() > 7.0
                    && ctx.min_traffic_dist_m < SAFE_REJOIN_SCAN_M
                {
                    RecoveryPhase::SafeRejoinWait
                } else if ctx.speed_mps < 0.8 && state.recovery_total_sec < 5.0 {
                    RecoveryPhase::BackOff
                } else {
                    RecoveryPhase::AlignForward
                };

                return match state.recovery_phase {
                    RecoveryPhase::Stabilize => CarAction {
                        throttle: 0.0,
                        brake: 0.85,
                        steer: -ctx.heading_err_rad.clamp(-1.0, 1.0),
                        drs_request: false,
                    },
                    RecoveryPhase::BackOff => CarAction {
                        throttle: 0.25,
                        brake: 0.0,
                        steer: (-ctx.lateral_offset * 0.1).clamp(-0.6, 0.6),
                        drs_request: false,
                    },
                    RecoveryPhase::SafeRejoinWait => CarAction {
                        throttle: 0.0,
                        brake: 0.9,
                        steer: 0.0,
                        drs_request: false,
                    },
                    RecoveryPhase::AlignForward => CarAction {
                        throttle: 0.35,
                        brake: 0.0,
                        steer: (-ctx.heading_err_rad * 0.8).clamp(-1.0, 1.0),
                        drs_request: false,
                    },
                    RecoveryPhase::StrandedDnf | RecoveryPhase::None => action,
                };
            }
        } else {
            state.stall_timer_sec = 0.0;
            state.recovery_total_sec = 0.0;
            state.recovery_phase = RecoveryPhase::None;
        }

        // 2. Pit Lane Speed Limiter (engages 15.0 m prior to pit entry line + braking ramp)
        let dist_to_pit_entry =
            (track.pit_lane.pit_entry_s_m - ctx.s_distance).rem_euclid(track.total_length);
        let approaching_pit = ctx.pit_requested && dist_to_pit_entry <= PIT_LIMITER_APPROACH_M;
        if ctx.in_pit || approaching_pit {
            let limit = track.pit_lane.pit_speed_limit_mps;
            action.drs_request = false;
            if ctx.speed_mps > limit - 0.2 {
                action.throttle = 0.0;
                action.brake = action
                    .brake
                    .max(((ctx.speed_mps - (limit - 0.2)) / 6.0).clamp(0.35, 1.0));
            } else if ctx.speed_mps > limit - 0.8 {
                let frac = ((limit - 0.2) - ctx.speed_mps) / 0.6;
                action.throttle = action.throttle.min((frac * 0.35).clamp(0.0, 0.35));
            }
        }

        // 3. VSC delta speed cap & SC queue spacing
        match ctx.global_flag {
            TrackFlag::Vsc => {
                let vsc_cap = (VSC_SPEED_RATIO * ctx.v_ref_mps).max(VSC_MIN_SPEED_MPS);
                action.drs_request = false;
                if ctx.speed_mps >= vsc_cap - 0.3 {
                    action.throttle = 0.0;
                    action.brake = action
                        .brake
                        .max(((ctx.speed_mps - (vsc_cap - 0.3)) / 10.0).clamp(0.25, 0.85));
                } else if ctx.speed_mps > vsc_cap - 1.0 {
                    action.throttle = action.throttle.min(0.25);
                }
            }
            TrackFlag::SafetyCar => {
                action.drs_request = false;
                let sc_cap = 36.0_f32;
                if ctx.car_ahead_dist_m < SC_MIN_QUEUE_GAP_M || ctx.speed_mps >= sc_cap {
                    action.throttle = 0.0;
                    action.brake = action.brake.max(0.55);
                }
            }
            TrackFlag::RedFlag => {
                action.drs_request = false;
                action.throttle = 0.0;
                action.brake = 0.75;
            }
            _ => {}
        }

        // 4. Active Marshal Zone Speed Cap + lateral dodge away from marshal
        if let Some(marshal_lat) = ctx.active_marshal_on_sector {
            action.drs_request = false;
            if ctx.speed_mps >= MARSHAL_ZONE_SPEED_CAP_MPS - 0.5 {
                action.throttle = 0.0;
                action.brake = action.brake.max(0.45);
            } else if ctx.speed_mps > MARSHAL_ZONE_SPEED_CAP_MPS - 1.0 {
                action.throttle = action.throttle.min(0.25);
            }
            let delta_lat = ctx.lateral_offset - marshal_lat;
            if delta_lat.abs() < 4.0 {
                // Positive steer turns left (-normal); negative steer turns right (+normal).
                if marshal_lat >= 0.0 {
                    action.steer = action.steer.max(0.55);
                } else {
                    action.steer = action.steer.min(-0.55);
                }
            }
        }

        // 5. No-Overtake Lock in Yellow / VSC / SC zones
        if (ctx.sector_yellow || matches!(ctx.global_flag, TrackFlag::Vsc | TrackFlag::SafetyCar))
            && ctx.car_ahead_dist_m < SC_MIN_QUEUE_GAP_M
        {
            action.throttle = 0.0;
            action.brake = action.brake.max(0.50);
            action.drs_request = false;
        }

        // 6. Blue Flag Yielding (move off racing line + cap throttle at 0.55)
        if ctx.blue_flag_active {
            action.throttle = action.throttle.min(BLUE_FLAG_THROTTLE_CAP);
            action.drs_request = false;
            // Positive lateral_offset is right side of track; negative steer moves further right.
            let yield_side = if ctx.lateral_offset >= 0.0 {
                -0.32
            } else {
                0.32
            };
            action.steer = (action.steer * 0.4 + yield_side).clamp(-1.0, 1.0);
        }

        action.sanitized()
    }

    pub fn active_marshal_lat_for_sector(
        marshals: &FixedBuf<MarshalTask, MAX_ACTIVE_MARSHALS>,
        sector_id: u16,
        track: &Track,
    ) -> Option<f32> {
        for m in marshals.as_slice() {
            if m.sector_id == sector_id
                && matches!(
                    m.state,
                    MarshalState::EnteringTrack
                        | MarshalState::ClearingHazard
                        | MarshalState::ExitingTrack
                )
            {
                let proj = track.project_point(m.world_pos[0], -m.world_pos[2], None);
                return Some(proj.lateral_offset);
            }
        }
        None
    }
}
