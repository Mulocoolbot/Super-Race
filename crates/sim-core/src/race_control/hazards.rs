use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::physics::StructuralDamageState;
use crate::telemetry::{
    DamageEvent, FixedBuf, HazardKind, ImpactSurface, ImpactTelemetry, ModularPartSlot,
    TrackHazard, MAX_DAMAGE_EVENTS_PER_TICK, MAX_TRACK_HAZARDS, NO_CAR, NO_HAZARD, NO_SLOT,
};
use crate::track::Track;
use crate::NUM_CARS;

pub const HAZARD_COOLDOWN_SLOTS: usize = 4;
pub const HAZARD_COOLDOWN_SEC: f32 = 2.0;
pub const SECONDARY_DEBRIS_MASS_KG: f32 = 22.0;
pub const DETACHED_PART_MAX_HITS: u8 = 3;

/// Fixed-capacity zero-heap per-car cooldown ring preventing duplicate hazard hits within `2.0 s`.
#[derive(Debug, Clone, Copy, Default)]
pub struct HazardCooldownRing {
    ids: [u32; HAZARD_COOLDOWN_SLOTS],
    timers: [f32; HAZARD_COOLDOWN_SLOTS],
    cursor: usize,
}

impl HazardCooldownRing {
    pub fn tick(&mut self, dt: f32) {
        for i in 0..HAZARD_COOLDOWN_SLOTS {
            if self.timers[i] > 0.0 {
                self.timers[i] = (self.timers[i] - dt).max(0.0);
                if self.timers[i] <= 0.0 {
                    self.ids[i] = NO_HAZARD;
                }
            }
        }
    }

    pub fn is_on_cooldown(&self, hazard_id: u32) -> bool {
        for i in 0..HAZARD_COOLDOWN_SLOTS {
            if self.ids[i] == hazard_id && self.timers[i] > 0.0 {
                return true;
            }
        }
        false
    }

    pub fn record(&mut self, hazard_id: u32) {
        self.ids[self.cursor] = hazard_id;
        self.timers[self.cursor] = HAZARD_COOLDOWN_SEC;
        self.cursor = (self.cursor + 1) % HAZARD_COOLDOWN_SLOTS;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HazardHitOutcome {
    pub hazard_id: u32,
    pub caused_puncture: bool,
    pub sudden_blowout: bool,
    pub secondary_debris_hit: bool,
    pub spawn_carbon_field: bool,
}

#[inline]
pub fn sector_distance(a: u16, b: u16, num_sectors: u16) -> u16 {
    let diff = a.abs_diff(b);
    if num_sectors <= 2 {
        diff
    } else {
        diff.min(num_sectors.saturating_sub(diff))
    }
}

#[inline]
pub fn sharp_carbon_puncture_prob(severity: f32, tyre_wear: f32, speed_mps: f32) -> f32 {
    let sev = severity.clamp(0.0, 1.0);
    let wear = tyre_wear.clamp(0.0, 1.0);
    let v_term = (speed_mps.max(0.0) / 75.0).powf(0.6);
    (0.18 * sev * (1.0 + 1.4 * wear) * v_term).clamp(0.02, 0.85)
}

/// Integrates ballistic motion for deflected hazards until they settle back on the track.
pub fn step_ballistic_hazards(hazards: &mut FixedBuf<TrackHazard, MAX_TRACK_HAZARDS>, dt: f32) {
    let len = hazards.len();
    for h in hazards.items.iter_mut().take(len) {
        if (h.flags & TrackHazard::SETTLED) != 0 {
            continue;
        }
        h.world_pos[0] += h.world_vel[0] * dt;
        h.world_pos[1] += h.world_vel[1] * dt;
        h.world_pos[2] += h.world_vel[2] * dt;
        for c in 0..3 {
            if !h.world_pos[c].is_finite() {
                h.world_pos[c] = 0.0;
                h.world_vel[c] = 0.0;
            }
            if !h.world_vel[c].is_finite() {
                h.world_vel[c] = 0.0;
            }
        }
        h.world_vel[1] -= 9.81 * dt;
        h.world_vel[0] *= (1.0 - 1.8 * dt).max(0.0);
        h.world_vel[2] *= (1.0 - 1.8 * dt).max(0.0);

        if h.world_pos[1] <= 0.05 {
            h.world_pos[1] = 0.05;
            if h.world_vel[1].abs() > 1.2 {
                h.world_vel[1] = -h.world_vel[1] * 0.25;
            } else {
                h.world_vel = [0.0; 3];
                h.flags |= TrackHazard::SETTLED;
            }
        }
    }
}

/// Evaluates local-sector `TrackHazard` interactions for a single car ("It Affects Others").
#[allow(clippy::too_many_arguments)]
pub fn evaluate_car_hazards(
    tick: u64,
    car_id: usize,
    team_id: u8,
    car_pos_xyz: [f32; 3],
    car_vel_xy: [f32; 2],
    car_speed_mps: f32,
    car_sector_id: u16,
    car_spline_s: f32,
    car_lat_u: f32,
    tyre_wear: f32,
    num_sectors: u16,
    track: &Track,
    hazards: &mut FixedBuf<TrackHazard, MAX_TRACK_HAZARDS>,
    damage: &mut StructuralDamageState,
    impact_tel: &mut ImpactTelemetry,
    damage_events: &mut FixedBuf<DamageEvent, MAX_DAMAGE_EVENTS_PER_TICK>,
    cooldowns: &mut [HazardCooldownRing; NUM_CARS],
    rng: &mut ChaCha8Rng,
    next_event_id: &mut u32,
    next_hazard_id: &mut u32,
) -> Option<HazardHitOutcome> {
    let h_len = hazards.len();
    let mut spawn_carbon_at: Option<([f32; 3], f32, f32, u16, u8, u8)> = None;
    let mut outcome: Option<HazardHitOutcome> = None;

    for h in hazards.items.iter_mut().take(h_len) {
        if h.id == NO_HAZARD || (h.flags & TrackHazard::CLEARED_THIS_TICK) != 0 {
            continue;
        }
        if sector_distance(h.sector_id, car_sector_id, num_sectors) > 1 {
            continue;
        }
        if cooldowns[car_id].is_on_cooldown(h.id) {
            continue;
        }
        let dx = car_pos_xyz[0] - h.world_pos[0];
        let dz = car_pos_xyz[2] - h.world_pos[2];
        let hit_r = h.radius_m + 1.05;
        if dx * dx + dz * dz > hit_r * hit_r {
            continue;
        }

        cooldowns[car_id].record(h.id);
        match h.kind {
            HazardKind::SharpCarbonField => {
                let p_punc = sharp_carbon_puncture_prob(h.severity, tyre_wear, car_speed_mps);
                if rng.gen::<f32>() < p_punc {
                    let wheel_idx = rng.gen_range(0..4);
                    let sudden = rng.gen_bool(0.35) || (h.severity > 0.78 && car_speed_mps > 70.0);
                    impact_tel.active_puncture_mask |= 1 << wheel_idx;
                    if sudden {
                        impact_tel.wheel_puncture_severity[wheel_idx] = 255;
                        impact_tel.floor_scrape_intensity =
                            impact_tel.floor_scrape_intensity.max(0.85);
                        damage.puncture_growth_per_sec[wheel_idx] = 0.0;
                    } else {
                        impact_tel.wheel_puncture_severity[wheel_idx] =
                            impact_tel.wheel_puncture_severity[wheel_idx].max(35);
                        // Slow puncture reaches 255 within ~0.6..1.2 laps (~55..100 s)
                        damage.puncture_growth_per_sec[wheel_idx] = rng.gen_range(2.2..=4.0);
                    }
                    let ev_id = *next_event_id;
                    *next_event_id = next_event_id.wrapping_add(1).max(1);
                    damage_events.push(DamageEvent {
                        tick,
                        event_id: ev_id,
                        deflected_hazard_id: NO_HAZARD,
                        impact_pos: h.world_pos,
                        impact_normal: [0.0, 1.0, 0.0],
                        car_vel: [car_vel_xy[0], 0.0, -car_vel_xy[1]],
                        impact_energy_j: 4_500.0 * h.severity,
                        relative_speed_mps: car_speed_mps,
                        tecpro_compression_m: 0.0,
                        sector_id: car_sector_id,
                        car_id: car_id as u8,
                        other_car_id: NO_CAR,
                        team_id,
                        slot: (ModularPartSlot::WheelFL.as_u8() + wheel_idx as u8),
                        surface: ImpactSurface::TrackDebris,
                        spawn_shard_count: 1,
                        flags: DamageEvent::CAUSED_PUNCTURE,
                        _pad: [0; 7],
                    });
                    outcome = Some(HazardHitOutcome {
                        hazard_id: h.id,
                        caused_puncture: true,
                        sudden_blowout: sudden,
                        secondary_debris_hit: false,
                        spawn_carbon_field: false,
                    });
                    break;
                }
            }
            HazardKind::DetachedWingOrBody => {
                // Secondary collision with equivalent mass 22 kg
                let e_sec = 0.5 * SECONDARY_DEBRIS_MASS_KG * car_speed_mps * car_speed_mps;
                let zone = if rng.gen_bool(0.65) {
                    ModularPartSlot::FrontWingMain.as_u8() as usize
                } else if rng.gen_bool(0.5) {
                    ModularPartSlot::FloorEdgeL.as_u8() as usize
                } else {
                    ModularPartSlot::FloorEdgeR.as_u8() as usize
                };
                let res = damage.apply_impact(
                    impact_tel,
                    zone,
                    e_sec,
                    ImpactSurface::TrackDebris,
                    car_speed_mps,
                    0.20,
                    track.cooling_density_factor,
                );
                h.hit_count = h.hit_count.saturating_add(1);
                h.flags |= TrackHazard::DEFLECTED_THIS_TICK;
                h.flags &= !TrackHazard::SETTLED;

                let speed_dir_x = if car_speed_mps > 1.0 {
                    car_vel_xy[0] / car_speed_mps
                } else {
                    1.0
                };
                let speed_dir_z = if car_speed_mps > 1.0 {
                    -car_vel_xy[1] / car_speed_mps
                } else {
                    0.0
                };
                let lat_kick = if dx >= 0.0 { -1.0 } else { 1.0 } * rng.gen_range(3.5..=6.5);
                let safe_spd = if car_speed_mps.is_finite() {
                    car_speed_mps.clamp(0.0, 120.0)
                } else {
                    0.0
                };
                h.world_vel = [
                    (speed_dir_x * safe_spd * 0.45 + lat_kick * 0.6).clamp(-45.0, 45.0),
                    rng.gen_range(2.2..=4.8),
                    (speed_dir_z * safe_spd * 0.45 + lat_kick * 0.6).clamp(-45.0, 45.0),
                ];

                let mut flags = DamageEvent::SECONDARY_DEBRIS_HIT;
                if res.part_detached {
                    flags |= DamageEvent::PART_DETACHED;
                }
                if res.caused_puncture {
                    flags |= DamageEvent::CAUSED_PUNCTURE;
                }
                let ev_id = *next_event_id;
                *next_event_id = next_event_id.wrapping_add(1).max(1);
                damage_events.push(DamageEvent {
                    tick,
                    event_id: ev_id,
                    deflected_hazard_id: h.id,
                    impact_pos: h.world_pos,
                    impact_normal: [0.0, 1.0, 0.0],
                    car_vel: [car_vel_xy[0], 0.0, -car_vel_xy[1]],
                    impact_energy_j: e_sec,
                    relative_speed_mps: car_speed_mps,
                    tecpro_compression_m: 0.0,
                    sector_id: car_sector_id,
                    car_id: car_id as u8,
                    other_car_id: NO_CAR,
                    team_id,
                    slot: zone as u8,
                    surface: ImpactSurface::TrackDebris,
                    spawn_shard_count: res.shard_count.max(2),
                    flags,
                    _pad: [0; 7],
                });

                // At hit_count == 3, the detached wing/body disintegrates into a SharpCarbonField.
                if h.hit_count >= DETACHED_PART_MAX_HITS {
                    h.kind = HazardKind::SharpCarbonField;
                    h.radius_m = 2.1;
                    h.severity = 0.85;
                    h.origin_slot = NO_SLOT;
                    h.world_vel = [0.0; 3];
                    h.flags |= TrackHazard::SETTLED;
                } else {
                    spawn_carbon_at = Some((
                        car_pos_xyz,
                        car_spline_s,
                        car_lat_u,
                        car_sector_id,
                        h.origin_team_id,
                        h.origin_slot,
                    ));
                }

                outcome = Some(HazardHitOutcome {
                    hazard_id: h.id,
                    caused_puncture: res.caused_puncture,
                    sudden_blowout: false,
                    secondary_debris_hit: true,
                    spawn_carbon_field: spawn_carbon_at.is_some(),
                });
                break;
            }
            HazardKind::StrandedCar => {}
        }
    }

    if let Some((pos, s_m, lat_u, sec_id, orig_team, orig_slot)) = spawn_carbon_at {
        let new_id = *next_hazard_id;
        *next_hazard_id = next_hazard_id.wrapping_add(1).max(1);
        let _ = hazards.push(TrackHazard {
            id: new_id,
            spline_s: s_m,
            lateral_u: lat_u,
            world_pos: [pos[0], 0.05, pos[2]],
            world_vel: [0.0; 3],
            radius_m: 1.9,
            severity: 0.65,
            sector_id: sec_id,
            kind: HazardKind::SharpCarbonField,
            origin_team_id: orig_team,
            origin_slot: orig_slot,
            hit_count: 0,
            assigned_marshal_id: crate::telemetry::NO_MARSHAL,
            flags: TrackHazard::ON_ASPHALT | TrackHazard::SETTLED,
        });
    }

    outcome
}
