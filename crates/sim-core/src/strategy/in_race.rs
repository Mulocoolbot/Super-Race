use crate::strategy::difficulty::{Difficulty, DifficultyConfig};
use crate::strategy::pre_race::StintPlan;
use crate::strategy::{TacticalDirective, TacticalFocus, TempoMode};
use crate::telemetry::{TelemetryFrame, TrackFlag};
use crate::tyres::TyreCompound;
use crate::NUM_CARS;

pub const DOUBLE_STACK_MIN_GAP_SEC: f32 = 3.5;
pub const UNDERCUT_GAP_THRESHOLD_SEC: f32 = 1.3;
pub const UNDERCUT_MIN_STUCK_LAPS: u8 = 2;
pub const VSC_SC_PIT_LOSS_DISCOUNT: f32 = 0.40;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngineerDecision {
    Hold,
    AdjustDirective(TacticalDirective),
    BoxThisLap {
        target_tyre: TyreCompound,
        outlap_directive: TacticalDirective,
    },
}

#[derive(Debug, Clone, Copy, Default)]
struct CarEngineerState {
    last_sector: u8,
    last_lap: u16,
    stuck_behind_laps: u8,
    crossover_delay_laps: u8,
    pending_crossover_tyre: Option<TyreCompound>,
    next_stop_idx: u8,
}

#[derive(Debug, Clone)]
pub struct RaceEngineer {
    difficulty: Difficulty,
    config: DifficultyConfig,
    plans: [StintPlan; NUM_CARS],
    states: [CarEngineerState; NUM_CARS],
    player_car_id: usize,
    pit_loss_sec: f32,
}

impl RaceEngineer {
    pub fn new(
        difficulty: Difficulty,
        plans: [StintPlan; NUM_CARS],
        player_car_id: usize,
        pit_loss_sec: f32,
    ) -> Self {
        Self {
            difficulty,
            config: difficulty.config(),
            plans,
            states: [CarEngineerState::default(); NUM_CARS],
            player_car_id,
            pit_loss_sec: pit_loss_sec.clamp(5.0, 60.0),
        }
    }

    pub fn difficulty(&self) -> Difficulty {
        self.difficulty
    }

    pub fn config(&self) -> DifficultyConfig {
        self.config
    }

    pub fn plan_for(&self, car_id: usize) -> Option<&StintPlan> {
        self.plans.get(car_id)
    }

    /// Returns true only on initial tick, sector/lap boundary, or non-Green race control flag
    /// so `SimWorld::step_ai` avoids redundant per-tick strategy work on the 60 Hz hot loop.
    #[inline]
    pub fn should_evaluate(&self, frame: &TelemetryFrame, car_id: usize) -> bool {
        if car_id >= NUM_CARS {
            return false;
        }
        let car = &frame.cars[car_id];
        if car.dnf || car.in_pit {
            return false;
        }
        let st = &self.states[car_id];
        st.last_lap == 0
            || car.lap != st.last_lap
            || car.sector != st.last_sector
            || frame.race_control.flags.global != TrackFlag::Green
    }

    /// Evaluates one car's race strategy. Zero heap allocations on the hot loop.
    pub fn evaluate_car(&mut self, frame: &TelemetryFrame, car_id: usize) -> EngineerDecision {
        if car_id >= NUM_CARS {
            return EngineerDecision::Hold;
        }
        let car = &frame.cars[car_id];
        if car.dnf || car.in_pit {
            return EngineerDecision::Hold;
        }

        let is_player_auto = car_id == self.player_car_id
            && matches!(car.tactical_directive, TacticalDirective::Auto);
        let cfg = if is_player_auto && matches!(self.difficulty, Difficulty::Easy) {
            // Player Auto directive is calibrated at Medium-Hard level regardless of opponent Easy.
            DifficultyConfig::MEDIUM
        } else {
            self.config
        };

        let is_new_lap = car.lap > self.states[car_id].last_lap;
        if is_new_lap {
            self.states[car_id].last_lap = car.lap;
            if car.interval_ahead_sec > 0.0
                && car.interval_ahead_sec < UNDERCUT_GAP_THRESHOLD_SEC
                && car.position > 1
            {
                self.states[car_id].stuck_behind_laps =
                    self.states[car_id].stuck_behind_laps.saturating_add(1);
            } else {
                self.states[car_id].stuck_behind_laps = 0;
            }
        }
        self.states[car_id].last_sector = car.sector;

        let wetness = frame.weather.track_wetness;
        let current_tyre = car.tyre_compound;
        let life = car.tyre_wear;
        let spec = current_tyre.spec();
        let remaining_laps = frame.total_laps.saturating_sub(car.lap);

        // 1. Weather crossover & drying-line wet-tyre overheat detection.
        let desired_weather_tyre = detect_weather_crossover(current_tyre, wetness, car.tyre_temp_c);
        if let Some(target_tyre) = desired_weather_tyre {
            if self.states[car_id].pending_crossover_tyre == Some(target_tyre) {
                if is_new_lap {
                    self.states[car_id].crossover_delay_laps =
                        self.states[car_id].crossover_delay_laps.saturating_add(1);
                }
            } else {
                self.states[car_id].pending_crossover_tyre = Some(target_tyre);
                self.states[car_id].crossover_delay_laps = 0;
            }

            if self.states[car_id].crossover_delay_laps >= cfg.reaction_delay_laps
                && remaining_laps >= 1
            {
                if can_pit_with_double_stack_check(frame, car_id) {
                    self.states[car_id].pending_crossover_tyre = None;
                    self.states[car_id].crossover_delay_laps = 0;
                    return EngineerDecision::BoxThisLap {
                        target_tyre,
                        outlap_directive: TacticalDirective::Manual {
                            tempo: TempoMode::Balanced,
                            focus: TacticalFocus::Attacking,
                        },
                    };
                }
                return EngineerDecision::Hold;
            }
        } else {
            self.states[car_id].pending_crossover_tyre = None;
            self.states[car_id].crossover_delay_laps = 0;
        }

        // 2. VSC / Safety Car opportunistic pit stop with 35%-45% pit loss discount.
        let vsc_or_sc = matches!(
            frame.race_control.flags.global,
            TrackFlag::Vsc | TrackFlag::SafetyCar
        );
        let discounted_loss = self.pit_loss_sec * (1.0 - VSC_SC_PIT_LOSS_DISCOUNT);
        if vsc_or_sc
            && remaining_laps >= 2
            && discounted_loss < self.pit_loss_sec * 0.66
            && life < 0.68
        {
            if let Some(target_tyre) = select_next_stop_tyre(
                &self.plans[car_id],
                self.states[car_id].next_stop_idx,
                current_tyre,
                wetness,
                remaining_laps,
            ) {
                if can_pit_with_double_stack_check(frame, car_id) {
                    self.states[car_id].next_stop_idx =
                        self.states[car_id].next_stop_idx.saturating_add(1);
                    return EngineerDecision::BoxThisLap {
                        target_tyre,
                        outlap_directive: TacticalDirective::Manual {
                            tempo: TempoMode::Aggressive,
                            focus: TacticalFocus::Attacking,
                        },
                    };
                }
                return EngineerDecision::Hold;
            }
        }

        // 3. Scheduled pit window, undercut logic & cliff protection.
        let stop_idx = self.states[car_id].next_stop_idx as usize;
        let scheduled_stop = if stop_idx < self.plans[car_id].stop_count as usize {
            self.plans[car_id].planned_stops[stop_idx]
        } else {
            None
        };

        let in_undercut_window = cfg.enable_undercut_logic
            && self.states[car_id].stuck_behind_laps >= UNDERCUT_MIN_STUCK_LAPS
            && scheduled_stop
                .map(|s| car.lap + 2 >= s.target_lap)
                .unwrap_or(life < 0.55)
            && remaining_laps >= 2;

        let scheduled_due = scheduled_stop
            .map(|s| car.lap >= s.target_lap)
            .unwrap_or(false);
        let cliff_critical = life < 0.24 && remaining_laps >= 1;

        if (scheduled_due || in_undercut_window || cliff_critical) && remaining_laps >= 1 {
            let clean_air_ok = if cfg.enable_traffic_projection && !cliff_critical {
                has_clean_pit_exit_air(frame, car_id, self.pit_loss_sec)
            } else {
                true
            };
            if clean_air_ok || cliff_critical || scheduled_due {
                if can_pit_with_double_stack_check(frame, car_id) {
                    let target_tyre = select_next_stop_tyre(
                        &self.plans[car_id],
                        self.states[car_id].next_stop_idx,
                        current_tyre,
                        wetness,
                        remaining_laps,
                    )
                    .unwrap_or_else(|| next_legal_compound(current_tyre, wetness, remaining_laps));
                    if scheduled_stop.is_some() {
                        self.states[car_id].next_stop_idx =
                            self.states[car_id].next_stop_idx.saturating_add(1);
                    }
                    self.states[car_id].stuck_behind_laps = 0;
                    return EngineerDecision::BoxThisLap {
                        target_tyre,
                        outlap_directive: TacticalDirective::Manual {
                            tempo: if in_undercut_window {
                                TempoMode::Aggressive
                            } else {
                                TempoMode::Balanced
                            },
                            focus: TacticalFocus::Attacking,
                        },
                    };
                }
                return EngineerDecision::Hold;
            }
        }

        // 4. Dynamic thermal directive shifts (Easy disabled, Medium major moments, Hard per-sector).
        if cfg.dynamic_thermal_directive {
            let overheated = car.tyre_temp_c > spec.overheat_blister_threshold_c;
            let warm_warn = car.tyre_temp_c > spec.optimal_temp_max_c + 4.0;
            let major_moment = overheated || life < 0.30 || remaining_laps <= 2;

            let should_evaluate = if is_player_auto || matches!(self.difficulty, Difficulty::Hard) {
                true
            } else {
                major_moment
            };

            if should_evaluate {
                let desired = if overheated || (life < 0.32 && remaining_laps >= 2) {
                    Some(TacticalDirective::Manual {
                        tempo: TempoMode::Conservative,
                        focus: if car.position <= 5 {
                            TacticalFocus::Defensive
                        } else {
                            TacticalFocus::Attacking
                        },
                    })
                } else if warm_warn && life < 0.55 {
                    Some(TacticalDirective::Manual {
                        tempo: TempoMode::Balanced,
                        focus: TacticalFocus::Defensive,
                    })
                } else if remaining_laps <= 2 && life > 0.40 && wetness < 0.45 {
                    Some(TacticalDirective::Manual {
                        tempo: TempoMode::Aggressive,
                        focus: TacticalFocus::Attacking,
                    })
                } else {
                    None
                };

                if let Some(next_dir) = desired {
                    if !is_player_auto && next_dir != car.tactical_directive {
                        return EngineerDecision::AdjustDirective(next_dir);
                    }
                    if is_player_auto {
                        return EngineerDecision::AdjustDirective(next_dir);
                    }
                }
            }
        }

        EngineerDecision::Hold
    }
}

fn detect_weather_crossover(
    current: TyreCompound,
    wetness: f32,
    tyre_temp_c: f32,
) -> Option<TyreCompound> {
    if current.is_dry_slick() {
        if wetness >= 0.62 {
            return Some(TyreCompound::FullWet);
        }
        if wetness >= 0.30 {
            return Some(TyreCompound::Intermediate);
        }
    } else if current == TyreCompound::Intermediate {
        if wetness >= 0.68 {
            return Some(TyreCompound::FullWet);
        }
        if wetness <= 0.14
            || (wetness <= 0.20 && tyre_temp_c > current.spec().overheat_blister_threshold_c)
        {
            return Some(TyreCompound::Medium);
        }
    } else if current == TyreCompound::FullWet {
        if wetness <= 0.14 {
            return Some(TyreCompound::Medium);
        }
        if wetness <= 0.42
            || (wetness <= 0.52 && tyre_temp_c > current.spec().overheat_blister_threshold_c)
        {
            return Some(TyreCompound::Intermediate);
        }
    }
    None
}

fn can_pit_with_double_stack_check(frame: &TelemetryFrame, car_id: usize) -> bool {
    let car = &frame.cars[car_id];
    let mate_id = car.teammate_car_id;
    let mate = &frame.cars[mate_id];
    let box_occupied_by_mate = frame.pit_boxes[car.team_id].occupied_by_car_id == Some(mate_id);

    if !box_occupied_by_mate && !car.is_teammate_in_pit {
        return true;
    }

    // Double-stack allowed only when teammate gap strictly exceeds 3.5 seconds.
    let gap_sec = (mate.gap_to_leader_sec - car.gap_to_leader_sec).abs();
    gap_sec > DOUBLE_STACK_MIN_GAP_SEC
}

fn has_clean_pit_exit_air(frame: &TelemetryFrame, car_id: usize, pit_loss_sec: f32) -> bool {
    let projected_gap = frame.cars[car_id].gap_to_leader_sec + pit_loss_sec;
    for (idx, other) in frame.cars.iter().enumerate() {
        if idx == car_id || other.dnf || other.in_pit {
            continue;
        }
        let exit_delta = projected_gap - other.gap_to_leader_sec;
        if (-0.8..=0.5).contains(&exit_delta) {
            return false;
        }
    }
    true
}

fn select_next_stop_tyre(
    plan: &StintPlan,
    stop_idx: u8,
    current_tyre: TyreCompound,
    wetness: f32,
    remaining_laps: u16,
) -> Option<TyreCompound> {
    if wetness >= 0.62 {
        return Some(TyreCompound::FullWet);
    }
    if wetness >= 0.30 {
        return Some(TyreCompound::Intermediate);
    }
    if (stop_idx as usize) < plan.stop_count as usize {
        if let Some(stop) = plan.planned_stops[stop_idx as usize] {
            if stop.target_tyre != current_tyre {
                return Some(stop.target_tyre);
            }
        }
    }
    Some(next_legal_compound(current_tyre, wetness, remaining_laps))
}

fn next_legal_compound(current: TyreCompound, wetness: f32, remaining_laps: u16) -> TyreCompound {
    if wetness >= 0.62 {
        TyreCompound::FullWet
    } else if wetness >= 0.30 {
        TyreCompound::Intermediate
    } else if remaining_laps <= 8 && current != TyreCompound::Soft {
        TyreCompound::Soft
    } else if current != TyreCompound::Medium {
        TyreCompound::Medium
    } else {
        TyreCompound::Hard
    }
}
