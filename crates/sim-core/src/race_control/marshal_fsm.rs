use crate::telemetry::{
    FixedBuf, HazardKind, MarshalAction, MarshalState, MarshalTask, RaceFlags, SectorFlag,
    TrackFlag, TrackHazard, MAX_ACTIVE_MARSHALS, MAX_TRACK_HAZARDS, NO_HAZARD, NO_SLOT,
};
use crate::track::Track;
use crate::NUM_CARS;

pub const MARSHAL_SAFE_GAP_YELLOW_SEC: f32 = 8.0;
pub const MARSHAL_SAFE_GAP_VSC_SEC: f32 = 6.0;
pub const MARSHAL_ABORT_GAP_SEC: f32 = 4.0;
pub const MARSHAL_ENTER_SPEED_MPS: f32 = 5.5;
pub const MARSHAL_EXIT_SPEED_MPS: f32 = 4.5;
pub const VSC_ENDING_DURATION_SEC: f32 = 10.0;
pub const RED_FLAG_WETNESS_THRESHOLD: f32 = 0.95;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RaceControlPhase {
    #[default]
    Green,
    LocalYellow,
    Vsc,
    VscEnding,
    SafetyCar,
    ScInThisLap,
    RedFlag,
}

#[derive(Debug, Clone)]
pub struct RaceControlFsm {
    pub phase: RaceControlPhase,
    pub sector_danger: [f32; 3],
    pub vsc_ending_timer_sec: f32,
    pub sc_laps_remaining: u8,
    pub critical_tecpro_hits: u8,
    pub red_flag_reason_wet: bool,
    pub red_flag_reason_blockage: bool,
}

impl Default for RaceControlFsm {
    fn default() -> Self {
        Self::new()
    }
}

impl RaceControlFsm {
    pub fn new() -> Self {
        Self {
            phase: RaceControlPhase::Green,
            sector_danger: [0.0; 3],
            vsc_ending_timer_sec: 0.0,
            sc_laps_remaining: 0,
            critical_tecpro_hits: 0,
            red_flag_reason_wet: false,
            red_flag_reason_blockage: false,
        }
    }

    pub fn record_critical_tecpro_hit(&mut self) {
        self.critical_tecpro_hits = self.critical_tecpro_hits.saturating_add(1);
    }

    /// Evaluates sector hazard score `Q_S = sum(sev * w_pos * w_kind)` and updates Race Control FSM.
    #[allow(clippy::too_many_arguments)]
    pub fn step_flags(
        &mut self,
        dt: f32,
        track: &Track,
        hazards: &FixedBuf<TrackHazard, MAX_TRACK_HAZARDS>,
        track_wetness: f32,
        leader_completed_lap: bool,
        flags: &mut RaceFlags,
        safety_car_active: &mut bool,
        vsc_delta_target_sec: &mut f32,
    ) {
        let mut q = [0.0_f32; 3];
        let mut max_blockage = 0.0_f32;
        let mut has_stranded_car = false;

        for h in hazards.as_slice() {
            if h.id == NO_HAZARD || (h.flags & TrackHazard::CLEARED_THIS_TICK) != 0 {
                continue;
            }
            let sec_idx = (track.sector_at_s(h.spline_s).saturating_sub(1) as usize).min(2);
            let w_pos = if (h.flags & TrackHazard::ON_ASPHALT) != 0 {
                1.0
            } else {
                0.35
            };
            let w_kind = match h.kind {
                HazardKind::DetachedWingOrBody => 1.0,
                HazardKind::SharpCarbonField => 1.25,
                HazardKind::StrandedCar => {
                    has_stranded_car = true;
                    3.0
                }
            };
            q[sec_idx] += h.severity * w_pos * w_kind;
            if matches!(h.kind, HazardKind::StrandedCar) {
                let sample = track.sample_at_s(h.spline_s);
                let width = (sample.width_left + sample.width_right).max(1.0);
                max_blockage = max_blockage.max((h.radius_m * 2.0 / width).clamp(0.0, 1.0));
            }
        }
        self.sector_danger = q;
        let peak_q = q[0].max(q[1]).max(q[2]);

        // Check Red Flag triggers: >= 70% track blockage, repeated critical Tecpro hits, or wetness > 0.95.
        let red_wet = track_wetness > RED_FLAG_WETNESS_THRESHOLD;
        let red_block = max_blockage >= 0.70 || self.critical_tecpro_hits >= 3;
        self.red_flag_reason_wet = red_wet;
        self.red_flag_reason_blockage = red_block;

        if red_wet || red_block {
            self.phase = RaceControlPhase::RedFlag;
        } else {
            match self.phase {
                RaceControlPhase::RedFlag => {
                    if !red_wet && !red_block && peak_q < 2.0 {
                        self.phase = RaceControlPhase::Green;
                    }
                }
                RaceControlPhase::Green => {
                    if has_stranded_car || peak_q >= 3.2 {
                        self.phase = RaceControlPhase::SafetyCar;
                        self.sc_laps_remaining = 2;
                    } else if peak_q >= 1.8 {
                        self.phase = RaceControlPhase::Vsc;
                    } else if peak_q >= 0.35 {
                        self.phase = RaceControlPhase::LocalYellow;
                    }
                }
                RaceControlPhase::LocalYellow => {
                    if has_stranded_car || peak_q >= 3.2 {
                        self.phase = RaceControlPhase::SafetyCar;
                        self.sc_laps_remaining = 2;
                    } else if peak_q >= 1.8 {
                        self.phase = RaceControlPhase::Vsc;
                    } else if peak_q < 0.25 {
                        self.phase = RaceControlPhase::Green;
                    }
                }
                RaceControlPhase::Vsc => {
                    if has_stranded_car || peak_q >= 3.2 {
                        self.phase = RaceControlPhase::SafetyCar;
                        self.sc_laps_remaining = 2;
                    } else if peak_q < 0.6 {
                        self.phase = RaceControlPhase::VscEnding;
                        self.vsc_ending_timer_sec = VSC_ENDING_DURATION_SEC;
                    }
                }
                RaceControlPhase::VscEnding => {
                    self.vsc_ending_timer_sec = (self.vsc_ending_timer_sec - dt).max(0.0);
                    if peak_q >= 1.8 {
                        self.phase = RaceControlPhase::Vsc;
                    } else if self.vsc_ending_timer_sec <= 0.0 {
                        self.phase = if peak_q >= 0.35 {
                            RaceControlPhase::LocalYellow
                        } else {
                            RaceControlPhase::Green
                        };
                    }
                }
                RaceControlPhase::SafetyCar => {
                    if !has_stranded_car && peak_q < 0.8 && leader_completed_lap {
                        self.sc_laps_remaining = self.sc_laps_remaining.saturating_sub(1);
                        if self.sc_laps_remaining == 0 {
                            self.phase = RaceControlPhase::ScInThisLap;
                        }
                    }
                }
                RaceControlPhase::ScInThisLap => {
                    if leader_completed_lap {
                        self.phase = RaceControlPhase::Green;
                    }
                }
            }
        }

        // Write sector flags & global flag telemetry
        for s in 0..3 {
            flags.sectors[s] = if q[s] >= 1.8 {
                SectorFlag::DoubleYellow
            } else if q[s] >= 0.35 {
                SectorFlag::Yellow
            } else {
                SectorFlag::Clear
            };
        }

        flags.global = match self.phase {
            RaceControlPhase::Green => TrackFlag::Green,
            RaceControlPhase::LocalYellow => TrackFlag::Yellow,
            RaceControlPhase::Vsc | RaceControlPhase::VscEnding => TrackFlag::Vsc,
            RaceControlPhase::SafetyCar | RaceControlPhase::ScInThisLap => TrackFlag::SafetyCar,
            RaceControlPhase::RedFlag => TrackFlag::RedFlag,
        };
        *safety_car_active = matches!(
            self.phase,
            RaceControlPhase::SafetyCar | RaceControlPhase::ScInThisLap
        );
        *vsc_delta_target_sec = if matches!(self.phase, RaceControlPhase::Vsc) {
            1.4
        } else if matches!(self.phase, RaceControlPhase::VscEnding) {
            0.6
        } else {
            0.0
        };
    }

    pub fn step_marshals(
        &self,
        dt: f32,
        track: &Track,
        hazards: &mut FixedBuf<TrackHazard, MAX_TRACK_HAZARDS>,
        marshals: &mut FixedBuf<MarshalTask, MAX_ACTIVE_MARSHALS>,
        car_s_and_spd: &[(f32, f32, bool); NUM_CARS],
    ) {
        let m_len = marshals.len();
        let req_gap = match self.phase {
            RaceControlPhase::Vsc | RaceControlPhase::VscEnding => MARSHAL_SAFE_GAP_VSC_SEC,
            RaceControlPhase::SafetyCar | RaceControlPhase::ScInThisLap => 2.5,
            RaceControlPhase::RedFlag => 0.0,
            _ => MARSHAL_SAFE_GAP_YELLOW_SEC,
        };

        for i in 0..m_len {
            let mut m = marshals.items[i];
            if m.target_hazard_id == NO_HAZARD {
                m.state = MarshalState::IdleAtPost;
                m.move_speed_mps = 0.0;
                marshals.items[i] = m;
                continue;
            }
            let Some(h_idx) = hazards
                .as_slice()
                .iter()
                .position(|h| h.id == m.target_hazard_id)
            else {
                m.state = MarshalState::IdleAtPost;
                m.target_hazard_id = NO_HAZARD;
                m.move_speed_mps = 0.0;
                m.carrying_slot = NO_SLOT;
                marshals.items[i] = m;
                continue;
            };
            let h = &mut hazards.items[h_idx];
            let t_gap = min_time_gap_to_s(track, h.spline_s, car_s_and_spd);
            let sample = track.sample_at_s(h.spline_s);
            let post_lat = sample.barrier_right + 1.5;
            let post_x = sample.pos[0] + sample.normal[0] * post_lat;
            let post_z = -(sample.pos[1] + sample.normal[1] * post_lat);

            match m.state {
                MarshalState::IdleAtPost => {}
                MarshalState::WaitingSafeGap => {
                    if t_gap >= req_gap {
                        m.state = MarshalState::EnteringTrack;
                        m.move_speed_mps = MARSHAL_ENTER_SPEED_MPS;
                        m.action_progress = 0.0;
                    }
                }
                MarshalState::EnteringTrack => {
                    if t_gap < MARSHAL_ABORT_GAP_SEC
                        && !matches!(
                            self.phase,
                            RaceControlPhase::SafetyCar
                                | RaceControlPhase::ScInThisLap
                                | RaceControlPhase::RedFlag
                        )
                    {
                        // Abort safety retreat immediately back to post.
                        m.state = MarshalState::ExitingTrack;
                        m.move_speed_mps = MARSHAL_EXIT_SPEED_MPS;
                        m.action_progress = 0.0;
                    } else {
                        let dx = h.world_pos[0] - m.world_pos[0];
                        let dz = h.world_pos[2] - m.world_pos[2];
                        let dist = (dx * dx + dz * dz).sqrt();
                        if dist <= 1.1 {
                            m.state = MarshalState::ClearingHazard;
                            m.move_speed_mps = 0.0;
                            m.action_progress = 0.0;
                        } else {
                            let step = (MARSHAL_ENTER_SPEED_MPS * dt).min(dist);
                            m.world_pos[0] += (dx / dist) * step;
                            m.world_pos[2] += (dz / dist) * step;
                            m.facing_yaw_rad = (-dz).atan2(dx);
                        }
                    }
                }
                MarshalState::ClearingHazard => {
                    let clear_duration = match m.action {
                        MarshalAction::PickupDebris => 1.8_f32,
                        MarshalAction::SweepCarbon => {
                            let n = count_marshals_on_sector(marshals, m.sector_id).max(1) as f32;
                            4.5 / n.powf(0.7)
                        }
                        MarshalAction::EvacuateCar => 12.0_f32,
                        MarshalAction::WaveYellowFlag => 2.5_f32,
                    };
                    m.action_progress = (m.action_progress + dt / clear_duration).min(1.0);
                    if m.action_progress >= 0.5 && m.carrying_slot == NO_SLOT {
                        m.carrying_slot = h.origin_slot;
                        m.carrying_team_id = h.origin_team_id;
                    }
                    if m.action_progress >= 1.0 {
                        h.flags |= TrackHazard::CLEARED_THIS_TICK;
                        m.state = MarshalState::ExitingTrack;
                        m.move_speed_mps = MARSHAL_EXIT_SPEED_MPS;
                        m.action_progress = 0.0;
                    }
                }
                MarshalState::ExitingTrack => {
                    let dx = post_x - m.world_pos[0];
                    let dz = post_z - m.world_pos[2];
                    let dist = (dx * dx + dz * dz).sqrt();
                    if dist <= 0.6 {
                        m.state = MarshalState::IdleAtPost;
                        m.move_speed_mps = 0.0;
                        m.carrying_slot = NO_SLOT;
                        if (h.flags & TrackHazard::CLEARED_THIS_TICK) != 0 {
                            m.target_hazard_id = NO_HAZARD;
                        } else {
                            // Aborted entry: wait for next safe gap.
                            m.state = MarshalState::WaitingSafeGap;
                        }
                    } else {
                        let step = (MARSHAL_EXIT_SPEED_MPS * dt).min(dist);
                        m.world_pos[0] += (dx / dist) * step;
                        m.world_pos[2] += (dz / dist) * step;
                        m.facing_yaw_rad = (-dz).atan2(dx);
                    }
                }
            }
            marshals.items[i] = m;
        }
    }
}

fn count_marshals_on_sector(
    marshals: &FixedBuf<MarshalTask, MAX_ACTIVE_MARSHALS>,
    sector_id: u16,
) -> usize {
    let mut count = 0_usize;
    for m in marshals.as_slice() {
        if m.sector_id == sector_id && m.state == MarshalState::ClearingHazard {
            count += 1;
        }
    }
    count
}

fn min_time_gap_to_s(track: &Track, hazard_s: f32, cars: &[(f32, f32, bool); NUM_CARS]) -> f32 {
    let len = track.total_length.max(1.0);
    let mut min_gap = f32::INFINITY;
    for &(car_s, spd, dnf) in cars {
        if dnf {
            continue;
        }
        let dist_behind = (hazard_s - car_s).rem_euclid(len);
        if dist_behind < len * 0.5 {
            let eff_spd = spd.max(15.0);
            let gap = dist_behind / eff_spd;
            if gap < min_gap {
                min_gap = gap;
            }
        }
    }
    if min_gap.is_finite() {
        min_gap
    } else {
        30.0
    }
}
