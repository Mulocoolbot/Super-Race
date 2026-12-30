use crate::telemetry::crash::{DamageEvent, MarshalState, TrackHazard, NO_CAR, NO_HAZARD};
use crate::telemetry::radio::{RadioTriggerKind, RadioUrgency, TeamRadioTrigger};
use crate::telemetry::{SectorFlag, TelemetryFrame, TrackFlag};
use crate::{NUM_CARS, NUM_TEAMS};

pub const DRAMA_CHANNEL_NONE: u8 = 0;
pub const DRAMA_CHANNEL_BATTLE: u8 = 1;
pub const DRAMA_CHANNEL_INCIDENT: u8 = 2;
pub const DRAMA_CHANNEL_CONTROL: u8 = 3;
pub const DRAMA_CHANNEL_STRATEGY: u8 = 4;

// Noisy-OR channel weights: invariant W_* in [0.0, 1.0] keeps each factor in [0.0, 1.0].
pub const W_INCIDENT: f32 = 1.00;
pub const W_CONTROL: f32 = 0.92;
pub const W_BATTLE: f32 = 0.88;
pub const W_STRATEGY: f32 = 0.78;

const HAZARD_LOOKAHEAD_M: f32 = 65.0;
const HAZARD_CORRIDOR_HALF_MARGIN_M: f32 = 2.2;
const MIN_HAZARD_SPEED_MPS: f32 = 5.0;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadcastDramaFocus {
    pub score: f32,
    pub primary_car_id: u8,
    pub secondary_car_id: u8,
    pub dominant_channel: u8,
    pub sector_id: u16,
}

impl Default for BroadcastDramaFocus {
    fn default() -> Self {
        Self {
            score: 0.0,
            primary_car_id: NO_CAR,
            secondary_car_id: NO_CAR,
            dominant_channel: DRAMA_CHANNEL_NONE,
            sector_id: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct ChannelSignal {
    score: f32,
    primary_car_id: u8,
    secondary_car_id: u8,
    sector_id: u16,
}

impl ChannelSignal {
    const fn zero() -> Self {
        Self {
            score: 0.0,
            primary_car_id: NO_CAR,
            secondary_car_id: NO_CAR,
            sector_id: 0,
        }
    }

    fn raise(&mut self, score: f32, primary_car_id: u8, secondary_car_id: u8, sector_id: u16) {
        let clamped = clamp01(score);
        if clamped > self.score {
            self.score = clamped;
            self.primary_car_id = primary_car_id;
            self.secondary_car_id = secondary_car_id;
            self.sector_id = sector_id;
        }
    }
}

#[inline]
fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

#[inline]
fn clamp01(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn position_stakes(ahead_position: u8) -> f32 {
    match ahead_position {
        1..=2 => 0.92,
        3 => 0.86,
        4..=10 => 0.66,
        _ => 0.46,
    }
}

fn compute_battle_channel(frame: &TelemetryFrame) -> ChannelSignal {
    let mut sig = ChannelSignal::zero();
    let mut active = [0_usize; NUM_CARS];
    let mut active_len = 0_usize;

    for (idx, car) in frame.cars.iter().enumerate() {
        if !car.dnf && !car.in_pit {
            active[active_len] = idx;
            active_len += 1;
        }
    }

    // Insertion sort on stack array preserves determinism without allocation.
    for i in 1..active_len {
        let key_idx = active[i];
        let key_pos = frame.cars[key_idx].position;
        let key_id = frame.cars[key_idx].car_id;
        let mut j = i;
        while j > 0 {
            let prev = &frame.cars[active[j - 1]];
            if prev.position > key_pos || (prev.position == key_pos && prev.car_id > key_id) {
                active[j] = active[j - 1];
                j -= 1;
            } else {
                break;
            }
        }
        active[j] = key_idx;
    }

    if active_len < 2 {
        return sig;
    }

    for k in 1..active_len {
        let ahead = &frame.cars[active[k - 1]];
        let chaser = &frame.cars[active[k]];

        let gap_diff_opt = if ahead.gap_to_leader_sec.is_finite()
            && chaser.gap_to_leader_sec.is_finite()
            && chaser.gap_to_leader_sec >= ahead.gap_to_leader_sec
        {
            Some(chaser.gap_to_leader_sec - ahead.gap_to_leader_sec)
        } else {
            None
        };

        let dt = if chaser.position == ahead.position.saturating_add(1)
            && chaser.interval_ahead_sec.is_finite()
            && chaser.interval_ahead_sec >= 0.0
        {
            if chaser.interval_ahead_sec == 0.0 {
                gap_diff_opt.unwrap_or(0.0)
            } else {
                chaser.interval_ahead_sec
            }
        } else if let Some(diff) = gap_diff_opt {
            diff
        } else {
            let ds =
                (sanitize_f32(ahead.s_distance, 0.0) - sanitize_f32(chaser.s_distance, 0.0)).abs();
            let spd = sanitize_f32(chaser.speed_mps, 30.0).max(25.0);
            ds / spd
        };
        let dt = sanitize_f32(dt, 999.0).max(0.0);

        let r = dt / 0.55;
        let prox = 1.0 / (1.0 + r * r);
        let stakes = position_stakes(ahead.position);

        let ds_abs =
            (sanitize_f32(ahead.s_distance, 0.0) - sanitize_f32(chaser.s_distance, 0.0)).abs();
        let dlat_abs = (sanitize_f32(ahead.lateral_offset, 0.0)
            - sanitize_f32(chaser.lateral_offset, 0.0))
        .abs();
        let close_w2w = dt <= 0.40 || (ds_abs <= 12.0 && dlat_abs <= 5.0);
        let rw = dt / 0.20;
        let w2w_bonus = if close_w2w {
            (0.12 / (1.0 + rw * rw)) * stakes
        } else {
            0.0
        };

        let drs_bonus = if chaser.drs_active { 0.18 * prox } else { 0.0 };
        let pair_score = clamp01(prox * stakes + w2w_bonus + drs_bonus).min(0.96);

        sig.raise(
            pair_score,
            chaser.car_id as u8,
            ahead.car_id as u8,
            chaser.sector as u16,
        );
    }

    sig
}

fn compute_incident_channel(frame: &TelemetryFrame) -> ChannelSignal {
    let mut sig = ChannelSignal::zero();

    for ev in frame.crash.damage_events.as_slice() {
        let e_kj = sanitize_f32(ev.impact_energy_j, 0.0).max(0.0) * 0.001;
        let mut s = e_kj / (e_kj + 28.0);
        if (ev.flags & DamageEvent::WHEEL_LAUNCH_IMPULSE) != 0 {
            s = s.max(0.98);
        }
        if (ev.flags & DamageEvent::TRIGGERS_WHEEL_TETHER) != 0 {
            s = s.max(0.95);
        }
        if (ev.flags & DamageEvent::SECONDARY_DEBRIS_HIT) != 0 {
            s = s.max(0.86);
        }
        if (ev.flags & DamageEvent::PART_DETACHED) != 0 {
            s = s.max(0.80);
        }
        if (ev.flags & DamageEvent::CAUSED_PUNCTURE) != 0 {
            s = s.max(0.78);
        }
        sig.raise(s, ev.car_id, ev.other_car_id, ev.sector_id);
    }

    for (idx, car) in frame.cars.iter().enumerate() {
        if car.dnf || car.in_pit {
            continue;
        }
        let imp = &frame.crash.impacts[idx];
        let smoke = clamp01(imp.coolant_smoke_intensity).max(clamp01(imp.oil_smoke_intensity));
        let smoke_score = if smoke > 0.05 {
            0.25 + 0.45 * smoke
        } else {
            0.0
        };
        let puncture_score = if imp.active_puncture_mask != 0 {
            0.62
        } else {
            0.0
        };
        let tether_score = if imp.tethered_wheels_mask != 0 {
            0.85
        } else {
            0.0
        };
        let detached_score = if imp.detached_parts_mask != 0 {
            0.35
        } else {
            0.0
        };
        let wounded = smoke_score
            .max(puncture_score)
            .max(tether_score)
            .max(detached_score);
        if wounded > 0.0 {
            sig.raise(wounded, car.car_id as u8, NO_CAR, car.sector as u16);
        }
    }

    sig
}

fn compute_control_channel(frame: &TelemetryFrame) -> ChannelSignal {
    let mut sig = ChannelSignal::zero();

    let flag_score = match frame.race_control.flags.global {
        TrackFlag::RedFlag => 0.95,
        TrackFlag::SafetyCar => 0.82,
        TrackFlag::Vsc => 0.68,
        TrackFlag::Yellow => 0.48,
        TrackFlag::Checkered => 0.55,
        TrackFlag::Green => {
            let mut sector_max = 0.0_f32;
            for sf in frame.race_control.flags.sectors {
                let s = match sf {
                    SectorFlag::DoubleYellow => 0.58,
                    SectorFlag::Yellow => 0.42,
                    SectorFlag::Clear => 0.0,
                };
                if s > sector_max {
                    sector_max = s;
                }
            }
            sector_max
        }
    };
    let flag_score = if frame.race_control.safety_car_active {
        flag_score.max(0.82)
    } else {
        flag_score
    };
    if flag_score > 0.0 {
        let sector_id = frame
            .race_control
            .flags
            .sectors
            .iter()
            .position(|&s| s != SectorFlag::Clear)
            .map(|i| (i + 1) as u16)
            .unwrap_or(0);
        sig.raise(flag_score, NO_CAR, NO_CAR, sector_id);
    }

    for m in frame.crash.marshals.as_slice() {
        let ms = match m.state {
            MarshalState::ClearingHazard => 0.72,
            MarshalState::EnteringTrack => 0.62,
            MarshalState::ExitingTrack => 0.38,
            MarshalState::WaitingSafeGap => 0.25,
            MarshalState::IdleAtPost => 0.0,
        };
        if ms > 0.0 {
            sig.raise(ms, NO_CAR, NO_CAR, m.sector_id);
        }
    }

    for hz in frame.crash.hazards.as_slice() {
        if hz.id == NO_HAZARD || (hz.flags & TrackHazard::CLEARED_THIS_TICK) != 0 {
            continue;
        }
        let hz_s = sanitize_f32(hz.spline_s, -1.0);
        if hz_s < 0.0 {
            continue;
        }
        let hz_lat = sanitize_f32(hz.lateral_u, 0.0);
        let corridor = sanitize_f32(hz.radius_m, 1.0).max(0.5) + HAZARD_CORRIDOR_HALF_MARGIN_M;
        let kind_base = match hz.kind {
            crate::telemetry::HazardKind::StrandedCar => 0.85,
            crate::telemetry::HazardKind::DetachedWingOrBody => 0.72,
            crate::telemetry::HazardKind::SharpCarbonField => 0.65,
        };
        let sev = sanitize_f32(hz.severity, 0.5).clamp(0.2, 1.0);

        for car in &frame.cars {
            if car.dnf || car.in_pit {
                continue;
            }
            let speed = sanitize_f32(car.speed_mps, 0.0);
            if speed < MIN_HAZARD_SPEED_MPS {
                continue;
            }
            let car_s = sanitize_f32(car.s_distance, -1.0);
            if car_s < 0.0 {
                continue;
            }
            let ds = hz_s - car_s;
            if !(0.0..=HAZARD_LOOKAHEAD_M).contains(&ds) {
                continue;
            }
            let dlat = (hz_lat - sanitize_f32(car.lateral_offset, 0.0)).abs();
            if dlat <= corridor {
                let prox = clamp01(1.0 - ds / HAZARD_LOOKAHEAD_M);
                let h_score = (0.35 + 0.65 * prox) * kind_base * (0.70 + 0.30 * sev);
                sig.raise(h_score, car.car_id as u8, NO_CAR, hz.sector_id);
            }
        }
    }

    sig
}

fn compute_strategy_channel(frame: &TelemetryFrame) -> ChannelSignal {
    let mut sig = ChannelSignal::zero();

    for p in &frame.cars {
        if !p.in_pit || p.dnf || sanitize_f32(p.speed_mps, 0.0) <= 5.0 {
            continue;
        }
        let p_s = sanitize_f32(p.s_distance, 0.0);
        for r in &frame.cars {
            if r.dnf || r.in_pit || r.car_id == p.car_id {
                continue;
            }
            let ds = (sanitize_f32(r.s_distance, 0.0) - p_s).abs();
            if ds <= 45.0 {
                let rd = ds / 18.0;
                let merge_score = 0.25 + 0.55 / (1.0 + rd * rd);
                sig.raise(merge_score, p.car_id as u8, r.car_id as u8, p.sector as u16);
            }
        }
    }

    for team_id in 0..NUM_TEAMS {
        if frame.is_double_stack_active(team_id) {
            let mut primary = NO_CAR;
            let mut secondary = NO_CAR;
            let mut sector_id = 0_u16;
            for car in &frame.cars {
                if car.team_id == team_id && car.in_pit && !car.dnf {
                    if primary == NO_CAR {
                        primary = car.car_id as u8;
                        sector_id = car.sector as u16;
                    } else if secondary == NO_CAR {
                        secondary = car.car_id as u8;
                    }
                }
            }
            sig.raise(0.72, primary, secondary, sector_id);
        }
    }

    let wet = clamp01(frame.weather.track_wetness);
    let mut active_count = 0_u32;
    let mut mismatch_count = 0_u32;
    let mut first_mismatch_car = NO_CAR;
    let mut first_mismatch_sector = 0_u16;
    for car in &frame.cars {
        if car.dnf || car.in_pit {
            continue;
        }
        active_count += 1;
        let mismatch = (wet >= 0.25 && car.tyre_compound.is_dry_slick())
            || (wet <= 0.08 && car.tyre_compound.is_wet());
        if mismatch {
            if first_mismatch_car == NO_CAR {
                first_mismatch_car = car.car_id as u8;
                first_mismatch_sector = car.sector as u16;
            }
            mismatch_count += 1;
        }
    }
    if active_count > 0 && mismatch_count > 0 {
        let ratio = mismatch_count as f32 / active_count as f32;
        sig.raise(
            0.40 + 0.45 * ratio,
            first_mismatch_car,
            NO_CAR,
            first_mismatch_sector,
        );
    }
    for &fw in &frame.weather.forecast_wetness {
        if fw.is_finite() && (fw - wet).abs() >= 0.30 {
            sig.raise(0.38, NO_CAR, NO_CAR, 0);
            break;
        }
    }

    for tr in frame.radio_triggers.as_slice() {
        let base = match tr.urgency {
            RadioUrgency::Critical => 0.85,
            RadioUrgency::High => 0.62,
            RadioUrgency::Medium => 0.35,
            RadioUrgency::Low => 0.12,
        };
        let bonus = if (tr.radio_flags
            & (TeamRadioTrigger::FLAG_SAFETY_CRITICAL | TeamRadioTrigger::FLAG_WET_CALL))
            != 0
            || tr.kind == RadioTriggerKind::PunctureOrBlowoutAlert
        {
            0.08
        } else {
            0.0
        };
        sig.raise(base + bonus, tr.car_id, tr.subject_car_id, tr.sector_id);
    }

    sig
}

fn resolve_leader_lap(frame: &TelemetryFrame) -> u16 {
    let mut fallback = 1_u16;
    for car in &frame.cars {
        if !car.dnf {
            if car.position == 1 {
                return car.lap.max(1);
            }
            if car.lap > fallback {
                fallback = car.lap;
            }
        }
    }
    fallback
}

impl TelemetryFrame {
    pub fn compute_broadcast_drama(&self) -> BroadcastDramaFocus {
        let battle = compute_battle_channel(self);
        let incident = compute_incident_channel(self);
        let control = compute_control_channel(self);
        let strategy = compute_strategy_channel(self);

        let w_inc = W_INCIDENT * incident.score;
        let w_ctl = W_CONTROL * control.score;
        let w_bat = W_BATTLE * battle.score;
        let w_str = W_STRATEGY * strategy.score;

        // Noisy-OR invariant: each factor stays in [0.0, 1.0], preventing additive saturation.
        let p_raw = 1.0 - (1.0 - w_inc) * (1.0 - w_ctl) * (1.0 - w_bat) * (1.0 - w_str);

        let leader_lap = resolve_leader_lap(self);
        let phase_mult = if self.total_laps >= 2 && leader_lap.saturating_add(2) > self.total_laps {
            1.18
        } else if leader_lap <= 1 {
            1.12
        } else {
            1.0
        };
        let score = clamp01(p_raw * phase_mult);

        let mut dominant_channel = DRAMA_CHANNEL_NONE;
        let mut best_contrib = 0.0_f32;
        let mut focus = ChannelSignal::zero();

        if w_inc > best_contrib {
            best_contrib = w_inc;
            dominant_channel = DRAMA_CHANNEL_INCIDENT;
            focus = incident;
        }
        if w_ctl > best_contrib {
            best_contrib = w_ctl;
            dominant_channel = DRAMA_CHANNEL_CONTROL;
            focus = control;
        }
        if w_bat > best_contrib {
            best_contrib = w_bat;
            dominant_channel = DRAMA_CHANNEL_BATTLE;
            focus = battle;
        }
        if w_str > best_contrib {
            dominant_channel = DRAMA_CHANNEL_STRATEGY;
            focus = strategy;
        }

        BroadcastDramaFocus {
            score,
            primary_car_id: focus.primary_car_id,
            secondary_car_id: focus.secondary_car_id,
            dominant_channel,
            sector_id: focus.sector_id,
        }
    }

    pub fn compute_broadcast_drama_score(&self) -> f32 {
        self.compute_broadcast_drama().score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strategy::{Difficulty, TacticalDirective};
    use crate::telemetry::crash::{
        CrashTelemetrySnapshot, HazardKind, ImpactSurface, MarshalAction, MarshalTask,
        ModularPartSlot,
    };
    use crate::telemetry::radio::RadioSpeakerHint;
    use crate::telemetry::{
        CarTelemetry, PitBox, RaceControlTelemetry, RaceFlags, SessionPhase, TCamColor,
        WeatherTelemetry,
    };
    use crate::track::SurfaceZone;
    use crate::tyres::TyreCompound;
    use crate::weather::{LapPreset, WeatherCondition, WeatherRadar};

    fn make_base_frame() -> TelemetryFrame {
        let cars: [CarTelemetry; NUM_CARS] = std::array::from_fn(|i| {
            let team_id = i / 2;
            let teammate = team_id * 2 + (1 - (i % 2));
            CarTelemetry {
                car_id: i,
                team_id,
                teammate_car_id: teammate,
                car_number: (i + 1) as u8,
                tcam_color: if i % 2 == 0 {
                    TCamColor::Primary
                } else {
                    TCamColor::Secondary
                },
                position: (i + 1) as u8,
                lap: 10,
                sector: 1,
                s_distance: 2500.0 - (i as f32) * 120.0,
                lateral_offset: 0.0,
                speed_mps: 75.0,
                throttle: 0.9,
                brake: 0.0,
                steer: 0.0,
                gear: 7,
                rpm: 11_500.0,
                drs_available: false,
                drs_active: false,
                tyre_compound: TyreCompound::Medium,
                tyre_wear: 0.25,
                tyre_temp_c: 102.0,
                tactical_directive: TacticalDirective::default(),
                effective_style_vec: [0.5; 5],
                fuel_kg: 50.0,
                surface_zone: SurfaceZone::RubberedLine,
                slip_angle_rad: 0.0,
                track_limits_warnings: 0,
                penalty_sec: 0.0,
                gap_to_leader_sec: (i as f32) * 4.5,
                interval_ahead_sec: if i == 0 { 0.0 } else { 4.5 },
                in_pit: false,
                is_teammate_in_pit: false,
                blue_flag_active: false,
                pit_stops: 0,
                damage_flags: 0,
                dnf: false,
                world_pos_xyz: [0.0; 3],
                world_yaw_rad: 0.0,
            }
        });
        let pit_boxes: [PitBox; NUM_TEAMS] = std::array::from_fn(|t| PitBox {
            team_id: t,
            s_m: 100.0 + (t as f32) * 18.0,
            pos: [0.0, 0.0],
            occupied_by_car_id: None,
        });
        TelemetryFrame {
            tick: 1000,
            race_time_sec: 800.0,
            session_phase: SessionPhase::Race,
            difficulty: Difficulty::Hard,
            lap_preset: LapPreset::Full,
            total_laps: 53,
            ambient_temp_c: 24.0,
            track_temp_c: 36.0,
            weather_state: WeatherCondition::Clear,
            weather_radar: WeatherRadar::default(),
            weather: WeatherTelemetry {
                weather_condition: WeatherCondition::Clear,
                track_wetness: 0.0,
                rain_intensity: 0.0,
                drying_line_factor: 1.0,
                track_temp_c: 36.0,
                ambient_temp_c: 24.0,
                forecast_wetness: [0.0; 5],
            },
            race_control: RaceControlTelemetry {
                flags: RaceFlags::default(),
                start_lights_lit: 0,
                wet_race_declared: false,
                drs_globally_enabled: true,
                safety_car_active: false,
                vsc_delta_target_sec: 0.0,
            },
            cars,
            pit_boxes,
            crash: CrashTelemetrySnapshot::new_zeroed(),
            radio_triggers: Default::default(),
        }
    }

    #[test]
    fn test_cruising_below_0_15() {
        let frame = make_base_frame();
        let focus = frame.compute_broadcast_drama();
        assert!(
            focus.score < 0.15,
            "cruising drama should be < 0.15, got {}",
            focus.score
        );
    }

    #[test]
    fn test_midfield_drs_chase_calibration() {
        let mut frame = make_base_frame();
        frame.cars[7].interval_ahead_sec = 0.45;
        frame.cars[7].gap_to_leader_sec = frame.cars[6].gap_to_leader_sec + 0.45;
        frame.cars[7].s_distance = frame.cars[6].s_distance - 30.0;
        frame.cars[7].drs_available = true;
        frame.cars[7].drs_active = true;
        frame.cars[7].sector = 2;

        let focus = frame.compute_broadcast_drama();
        assert_eq!(focus.dominant_channel, DRAMA_CHANNEL_BATTLE);
        assert_eq!(focus.primary_car_id, 7);
        assert_eq!(focus.secondary_car_id, 6);
        assert_eq!(focus.sector_id, 2);
        assert!(
            focus.score > 0.35 && focus.score < 0.72,
            "midfield DRS chase out of range: {}",
            focus.score
        );
    }

    #[test]
    fn test_p1_p2_wheel_to_wheel_above_0_70() {
        let mut frame = make_base_frame();
        frame.cars[1].interval_ahead_sec = 0.12;
        frame.cars[1].gap_to_leader_sec = 0.12;
        frame.cars[1].s_distance = frame.cars[0].s_distance - 4.0;
        frame.cars[1].lateral_offset = 2.0;

        let focus = frame.compute_broadcast_drama();
        assert_eq!(focus.dominant_channel, DRAMA_CHANNEL_BATTLE);
        assert_eq!(focus.primary_car_id, 1);
        assert_eq!(focus.secondary_car_id, 0);
        assert!(
            focus.score > 0.70,
            "P1/P2 wheel-to-wheel should exceed 0.70, got {}",
            focus.score
        );
    }

    #[test]
    fn test_wheel_launch_above_0_95() {
        let mut frame = make_base_frame();
        frame.crash.damage_events.push(DamageEvent {
            tick: 1000,
            event_id: 99,
            car_id: 4,
            other_car_id: 5,
            sector_id: 3,
            slot: ModularPartSlot::WheelFL.as_u8(),
            surface: ImpactSurface::CarWheel,
            impact_energy_j: 240_000.0,
            flags: DamageEvent::WHEEL_LAUNCH_IMPULSE | DamageEvent::TRIGGERS_WHEEL_TETHER,
            ..Default::default()
        });

        let focus = frame.compute_broadcast_drama();
        assert_eq!(focus.dominant_channel, DRAMA_CHANNEL_INCIDENT);
        assert_eq!(focus.primary_car_id, 4);
        assert_eq!(focus.secondary_car_id, 5);
        assert_eq!(focus.sector_id, 3);
        assert!(
            focus.score > 0.95,
            "wheel launch should exceed 0.95, got {}",
            focus.score
        );
    }

    #[test]
    fn test_anti_saturation_noisy_or_headroom() {
        let mut frame = make_base_frame();
        frame.cars[1].interval_ahead_sec = 0.10;
        frame.cars[1].gap_to_leader_sec = 0.10;
        frame.cars[1].s_distance = frame.cars[0].s_distance - 3.0;
        let battle_only = frame.compute_broadcast_drama_score();

        frame.radio_triggers.push(TeamRadioTrigger {
            tick: 1000,
            trigger_id: 1,
            car_id: 0,
            subject_car_id: 1,
            sector_id: 1,
            kind: RadioTriggerKind::UndercutOrOvercutPush,
            urgency: RadioUrgency::High,
            speaker_hint: RadioSpeakerHint::RaceEngineer,
            ..Default::default()
        });
        let battle_plus_radio = frame.compute_broadcast_drama_score();

        frame.race_control.flags.global = TrackFlag::Vsc;
        let plus_vsc = frame.compute_broadcast_drama_score();

        frame.crash.damage_events.push(DamageEvent {
            tick: 1000,
            event_id: 7,
            car_id: 3,
            other_car_id: NO_CAR,
            sector_id: 2,
            impact_energy_j: 180_000.0,
            flags: DamageEvent::WHEEL_LAUNCH_IMPULSE,
            ..Default::default()
        });
        let with_crash = frame.compute_broadcast_drama_score();

        assert!(battle_only < battle_plus_radio);
        assert!(battle_plus_radio < plus_vsc);
        assert!(plus_vsc < with_crash);
        assert!(with_crash <= 1.0);
    }

    #[test]
    fn test_pre_incident_hazard_lookahead_signal() {
        let mut frame = make_base_frame();
        frame.crash.hazards.push(TrackHazard {
            id: 42,
            spline_s: frame.cars[2].s_distance + 25.0,
            lateral_u: frame.cars[2].lateral_offset + 0.5,
            radius_m: 1.5,
            severity: 0.9,
            sector_id: 2,
            kind: HazardKind::DetachedWingOrBody,
            flags: TrackHazard::ON_ASPHALT | TrackHazard::SETTLED,
            ..Default::default()
        });
        frame.crash.marshals.push(MarshalTask {
            target_hazard_id: 42,
            sector_id: 2,
            marshal_id: 1,
            state: MarshalState::EnteringTrack,
            action: MarshalAction::PickupDebris,
            ..Default::default()
        });

        let focus_near = frame.compute_broadcast_drama();
        assert_eq!(focus_near.dominant_channel, DRAMA_CHANNEL_CONTROL);
        assert!(focus_near.score > 0.50);

        frame.crash.marshals.clear();
        let focus_lookahead_only = frame.compute_broadcast_drama();
        assert!(focus_lookahead_only.score > 0.35);

        frame.crash.hazards.items[0].spline_s = frame.cars[0].s_distance + 120.0;
        let focus_far = frame.compute_broadcast_drama();
        assert!(focus_lookahead_only.score > focus_far.score);
    }

    #[test]
    fn test_phase_multipliers_start_and_final_laps() {
        let mut mid = make_base_frame();
        mid.cars[3].interval_ahead_sec = 0.50;
        mid.cars[3].gap_to_leader_sec = mid.cars[2].gap_to_leader_sec + 0.50;
        mid.cars[3].s_distance = mid.cars[2].s_distance - 32.0;
        mid.total_laps = 53;
        for c in &mut mid.cars {
            c.lap = 25;
        }
        let s_mid = mid.compute_broadcast_drama_score();

        let mut lap1 = mid.clone();
        for c in &mut lap1.cars {
            c.lap = 1;
        }
        let s_lap1 = lap1.compute_broadcast_drama_score();

        let mut final_lap = mid.clone();
        for c in &mut final_lap.cars {
            c.lap = 52;
        }
        let s_final = final_lap.compute_broadcast_drama_score();

        assert!(s_lap1 > s_mid, "lap1={s_lap1} should beat mid={s_mid}");
        assert!(
            s_final > s_lap1,
            "final={s_final} should beat lap1={s_lap1}"
        );
        assert!((s_lap1 - (s_mid * 1.12).min(1.0)).abs() < 1e-5);
        assert!((s_final - (s_mid * 1.18).min(1.0)).abs() < 1e-5);
    }

    #[test]
    fn test_monotonicity_and_dnf_pit_isolation() {
        let mut close_battle = make_base_frame();
        close_battle.cars[1].interval_ahead_sec = 0.15;
        close_battle.cars[1].gap_to_leader_sec = 0.15;
        let mut wide_battle = close_battle.clone();
        wide_battle.cars[1].interval_ahead_sec = 0.95;
        wide_battle.cars[1].gap_to_leader_sec = 0.95;
        assert!(
            close_battle.compute_broadcast_drama_score()
                > wide_battle.compute_broadcast_drama_score()
        );

        let mut dnf_pair = close_battle.clone();
        dnf_pair.cars[0].dnf = true;
        dnf_pair.crash.impacts[0].coolant_smoke_intensity = 1.0;
        let mut pit_pair = close_battle.clone();
        pit_pair.cars[1].in_pit = true;
        pit_pair.cars[1].speed_mps = 0.0;

        assert!(dnf_pair.compute_broadcast_drama_score() < 0.15);
        assert!(pit_pair.compute_broadcast_drama_score() < 0.15);
    }

    #[test]
    fn test_bit_deterministic_and_extreme_edge_cases() {
        let mut frame = make_base_frame();
        frame.cars[1].interval_ahead_sec = 0.28;
        frame.cars[1].gap_to_leader_sec = 0.28;
        frame.cars[1].drs_active = true;
        frame.crash.damage_events.push(DamageEvent {
            tick: 1000,
            event_id: 1,
            car_id: 8,
            other_car_id: 9,
            sector_id: 1,
            impact_energy_j: 45_000.0,
            flags: DamageEvent::PART_DETACHED,
            ..Default::default()
        });

        let a = frame.compute_broadcast_drama();
        let b = frame.compute_broadcast_drama();
        assert_eq!(a.score.to_bits(), b.score.to_bits());
        assert_eq!(a.primary_car_id, b.primary_car_id);
        assert_eq!(a.secondary_car_id, b.secondary_car_id);
        assert_eq!(a.dominant_channel, b.dominant_channel);
        assert_eq!(a.sector_id, b.sector_id);

        let mut extreme = make_base_frame();
        for c in &mut extreme.cars {
            c.s_distance = f32::NAN;
            c.lateral_offset = f32::INFINITY;
            c.speed_mps = f32::NEG_INFINITY;
            c.interval_ahead_sec = f32::NAN;
            c.gap_to_leader_sec = f32::INFINITY;
        }
        extreme.weather.track_wetness = f32::NAN;
        extreme.weather.forecast_wetness = [f32::INFINITY; 5];
        extreme.crash.impacts[0].coolant_smoke_intensity = f32::NAN;
        extreme.crash.impacts[0].oil_smoke_intensity = f32::INFINITY;
        extreme.crash.damage_events.push(DamageEvent {
            impact_energy_j: f32::NAN,
            car_id: 0,
            ..Default::default()
        });
        extreme.crash.hazards.push(TrackHazard {
            id: 5,
            spline_s: f32::NAN,
            lateral_u: f32::INFINITY,
            radius_m: f32::NEG_INFINITY,
            severity: f32::NAN,
            ..Default::default()
        });

        let res = extreme.compute_broadcast_drama();
        assert!(res.score.is_finite());
        assert!((0.0..=1.0).contains(&res.score));
    }

    #[test]
    fn test_extreme_all_dnf_all_pit_and_zero_laps() {
        let mut all_dnf = make_base_frame();
        for c in &mut all_dnf.cars {
            c.dnf = true;
        }
        let r_dnf = all_dnf.compute_broadcast_drama();
        assert!(r_dnf.score.is_finite());
        assert_eq!(r_dnf.score, 0.0);

        let mut all_pit = make_base_frame();
        for c in &mut all_pit.cars {
            c.in_pit = true;
            c.speed_mps = 15.0;
        }
        let r_pit = all_pit.compute_broadcast_drama();
        assert!(r_pit.score.is_finite());
        assert!((0.0..=1.0).contains(&r_pit.score));

        let mut bounds = make_base_frame();
        bounds.total_laps = 0;
        for c in &mut bounds.cars {
            c.lap = u16::MAX;
            c.s_distance = f32::MAX;
            c.lateral_offset = f32::MIN;
        }
        let r_bounds = bounds.compute_broadcast_drama();
        assert!(r_bounds.score.is_finite());
        assert!((0.0..=1.0).contains(&r_bounds.score));
    }
}
