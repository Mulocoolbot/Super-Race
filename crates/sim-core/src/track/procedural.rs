use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::error::{SimError, SimResult};
use crate::track::climate::{ClimateProfile, ClimateZone, SessionTime};
use crate::track::spline::{
    BiomeId, BroadcastCorner, BroadcastMetadata, BroadcastSector, ControlNodeV2, DrsZone, GridSlot,
    LightingProfile, MarshalPost, PitBoxSpec, PitLaneData, PitPoint, RaceParameters, SplineV2,
    StartingGridV2, Track, TrackData, TrackEnvironment, TrackMeta,
};
use crate::track::surface::TrackSide;
use crate::track::validator::TrackValidator;
use crate::{NUM_CARS, NUM_TEAMS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentArchetype {
    Straight,
    Hairpin,
    Chicane,
    DoubleApex,
    HighSpeedS,
}

/// Deterministic seeded closed-spline generator for Sprint 4.5 zero-shot RL training.
pub struct ProceduralTrackGenerator;

impl ProceduralTrackGenerator {
    pub fn generate(seed: u64) -> SimResult<TrackData> {
        for attempt in 0..32_u64 {
            let candidate_seed = seed.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let data = build_candidate(candidate_seed, attempt as usize);
            if !has_self_intersection(&data)
                && TrackValidator::validate_track_data(&data, None).is_ok()
                && Track::from_data(data.clone()).is_ok()
            {
                return Ok(data);
            }
        }
        Err(SimError::InvalidTrack(format!(
            "ProceduralTrackGenerator exhausted retries for seed {seed}"
        )))
    }

    pub fn generate_track(seed: u64) -> SimResult<Track> {
        let data = Self::generate(seed)?;
        Track::from_data(data)
    }
}

fn build_candidate(seed: u64, attempt: usize) -> TrackData {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let node_count = 64_usize;
    let target_len: f32 = rng.gen_range(3800.0..=6200.0);
    let altitude_m: f32 = rng.gen_range(0.0..=2300.0);
    let elev_amp: f32 = rng.gen_range(4.0..=26.0);

    // Choose segment archetypes to modulate radial curvature safely without self-intersection.
    let mut archetypes = [SegmentArchetype::Straight; 5];
    let pool = [
        SegmentArchetype::Straight,
        SegmentArchetype::Hairpin,
        SegmentArchetype::Chicane,
        SegmentArchetype::DoubleApex,
        SegmentArchetype::HighSpeedS,
    ];
    for slot in &mut archetypes {
        *slot = pool[rng.gen_range(0..pool.len())];
    }

    let a2 = rng.gen_range(0.10..=0.26_f32);
    let a3 = rng.gen_range(0.04..=0.14_f32);
    let a4 = rng.gen_range(0.02..=0.09_f32);
    let a5 = rng.gen_range(0.01..=0.05_f32);
    let p2 = rng.gen_range(0.0..std::f32::consts::TAU);
    let p3 = rng.gen_range(0.0..std::f32::consts::TAU);
    let p4 = rng.gen_range(0.0..std::f32::consts::TAU);
    let p5 = rng.gen_range(0.0..std::f32::consts::TAU);
    let dir_sign = if rng.gen_bool(0.5) { 1.0_f32 } else { -1.0_f32 };

    let mut raw: Vec<(f32, f32, f32)> = Vec::with_capacity(node_count);
    for i in 0..node_count {
        let theta = dir_sign * (std::f32::consts::TAU * i as f32 / node_count as f32);
        let seg_idx = (i * 5) / node_count;
        let mod_amp = match archetypes[seg_idx.min(4)] {
            SegmentArchetype::Straight => 0.0,
            SegmentArchetype::Hairpin => -0.08 * (theta * 6.0).sin().abs(),
            SegmentArchetype::Chicane => 0.045 * (theta * 12.0).sin(),
            SegmentArchetype::DoubleApex => -0.06 * (theta * 4.0 + 0.5).cos(),
            SegmentArchetype::HighSpeedS => 0.05 * (theta * 8.0).cos(),
        };
        let r = (1.0
            + a2 * (2.0 * theta + p2).cos()
            + a3 * (3.0 * theta + p3).cos()
            + a4 * (4.0 * theta + p4).cos()
            + a5 * (5.0 * theta + p5).cos()
            + mod_amp)
            .max(0.45);
        let x = r * theta.cos();
        let z = -r * theta.sin();
        let d_zero = (i.min(node_count - i) as f32) / node_count as f32;
        let mut y =
            0.5 * elev_amp * (1.0 - (2.0 * theta).cos()) + 0.2 * elev_amp * (3.0 * theta).sin();
        if d_zero < 0.09 {
            let b = d_zero / 0.09;
            y *= b * b;
        }
        raw.push((x, y, z));
    }

    // Approximate closed polyline length and scale to target_len
    let mut unit_len = 0.0_f32;
    for i in 0..node_count {
        let a = raw[i];
        let b = raw[(i + 1) % node_count];
        unit_len += ((b.0 - a.0).powi(2) + (b.2 - a.2).powi(2)).sqrt();
    }
    let scale = (target_len / unit_len.max(1e-4)) * (1.0 + attempt as f32 * 0.01);
    let scaled: Vec<(f32, f32, f32)> = raw
        .iter()
        .map(|p| (p.0 * scale, p.1, p.2 * scale))
        .collect();

    let mut cum_s = vec![0.0_f32; node_count];
    let mut total_len = 0.0_f32;
    for i in 0..node_count {
        let a = scaled[i];
        let b = scaled[(i + 1) % node_count];
        total_len += ((b.0 - a.0).powi(2) + (b.2 - a.2).powi(2)).sqrt();
        if i + 1 < node_count {
            cum_s[i + 1] = total_len;
        }
    }

    let base_half_w: f32 = rng.gen_range(5.2..=7.3); // total track width 10.4..=14.6 m
    let mut control_nodes = Vec::with_capacity(node_count);
    for (i, &(x, y, z)) in scaled.iter().enumerate() {
        let prev = scaled[(i + node_count - 1) % node_count];
        let next = scaled[(i + 1) % node_count];
        let dx1 = x - prev.0;
        let dz1 = z - prev.2;
        let dx2 = next.0 - x;
        let dz2 = next.2 - z;
        let turn = (dx1 * dz2 - dz1 * dx2).atan2(dx1 * dx2 + dz1 * dz2);
        let is_corner = turn.abs() > 0.14;
        let w_var: f32 = (i as f32 * 0.31).sin() * 0.25;
        let half_w = (base_half_w + w_var).clamp(5.0, 7.5);
        control_nodes.push(ControlNodeV2 {
            s: cum_s[i],
            x,
            y,
            z,
            width_l: half_w,
            width_r: half_w,
            banking_rad: if is_corner {
                (turn * 0.15).clamp(-0.14, 0.14)
            } else {
                0.0
            },
            grip_mul: rng.gen_range(0.94..=1.04),
            kerb_l: is_corner && turn < 0.0,
            kerb_r: is_corner && turn > 0.0,
            barrier_l: if is_corner {
                "Tecpro".to_string()
            } else {
                "Armco".to_string()
            },
            barrier_r: if is_corner {
                "Tecpro".to_string()
            } else {
                "Armco".to_string()
            },
            runoff_l_m: if is_corner { 12.0 } else { 8.5 },
            runoff_r_m: if is_corner { 12.0 } else { 8.5 },
            puddle_bias: rng.gen_range(0.1..=0.5),
        });
    }

    let sample_at = |sq: f32| -> (f32, f32, f32, f32, f32) {
        let s = sq.rem_euclid(total_len);
        let mut idx = 0_usize;
        for (k, &cs) in cum_s.iter().enumerate() {
            if cs <= s {
                idx = k;
            }
        }
        let nxt = (idx + 1) % node_count;
        let s0 = cum_s[idx];
        let s1 = if nxt == 0 { total_len } else { cum_s[nxt] };
        let t = ((s - s0) / (s1 - s0).max(1e-6)).clamp(0.0, 1.0);
        let a = scaled[idx];
        let b = scaled[nxt];
        let px = a.0 + (b.0 - a.0) * t;
        let py = a.1 + (b.1 - a.1) * t;
        let pz = a.2 + (b.2 - a.2) * t;
        let tx = b.0 - a.0;
        let tz = b.2 - a.2;
        let ln = (tx * tx + tz * tz).sqrt().max(1e-6);
        let nx = -tz / ln;
        let nz = tx / ln;
        (px, py, pz, nx, nz)
    };

    let pit_off = base_half_w + 5.2;
    let pit_entry = total_len - 260.0;
    let pit_exit = 240.0;
    let mut pit_lane_points = Vec::with_capacity(11);
    for k in 0..=10 {
        let sp = (pit_entry + (k as f32 / 10.0) * 500.0).rem_euclid(total_len);
        let off = if (1..=9).contains(&k) {
            pit_off
        } else {
            pit_off * 0.65
        };
        let (px, py, pz, nx, nz) = sample_at(sp);
        pit_lane_points.push(PitPoint {
            x: px + nx * off,
            y: py,
            z: Some(pz + nz * off),
            elevation: py,
        });
    }
    let mut pit_boxes = Vec::with_capacity(NUM_TEAMS);
    for t in 0..NUM_TEAMS {
        let sb = (total_len - 170.0 + t as f32 * 32.0).rem_euclid(total_len);
        let (px, py, pz, nx, nz) = sample_at(sb);
        pit_boxes.push(PitBoxSpec {
            team_id: t,
            s_m: sb,
            x: px + nx * pit_off,
            y: py,
            z: Some(pz + nz * pit_off),
            elevation: py,
        });
    }

    let slots: Vec<GridSlot> = (0..NUM_CARS)
        .map(|i| GridSlot {
            position: (i + 1) as u8,
            s_m: (total_len - 18.0 - i as f32 * 8.0).rem_euclid(total_len),
            lateral_offset_m: if i % 2 == 0 { -2.2 } else { 2.2 },
        })
        .collect();

    let s1 = total_len / 3.0;
    let s2 = 2.0 * total_len / 3.0;
    let marshal_posts: Vec<MarshalPost> = (0..10)
        .map(|idx| {
            let sp = (idx as f32 + 0.5) * (total_len / 10.0);
            MarshalPost {
                post_id: idx,
                s_m: sp,
                side: if idx % 2 == 0 {
                    TrackSide::Right
                } else {
                    TrackSide::Left
                },
                offset_m: base_half_w + 3.5,
                sector: if sp < s1 {
                    1
                } else if sp < s2 {
                    2
                } else {
                    3
                },
            }
        })
        .collect();

    let biomes = [
        BiomeId::EuropeanParkland,
        BiomeId::AlpineElevation,
        BiomeId::ModernStadium,
        BiomeId::DesertNight,
    ];
    let biome_id = biomes[(seed as usize) % biomes.len()];

    TrackData {
        schema_version: 2,
        name: format!("Procedural Circuit {seed}"),
        pit_loss_sec: 21.5,
        wear_severity: rng.gen_range(0.4..=0.8),
        overtaking_difficulty: rng.gen_range(0.3..=0.75),
        meta: Some(TrackMeta {
            slug: format!("proc_{seed}"),
            official_name: format!("Procedural Circuit {seed}"),
            name_key: "track.name_monza".to_string(),
            country_code: "FIA".to_string(),
            direction: if dir_sign > 0.0 {
                "clockwise".to_string()
            } else {
                "counterclockwise".to_string()
            },
            lap_length_m: total_len,
            full_race_laps: 53,
            altitude_m,
            is_street_circuit: false,
        }),
        environment: Some(TrackEnvironment {
            biome_id,
            lighting_profile: LightingProfile::Afternoon,
            sun_azimuth_deg: 145.0,
            sun_elevation_start_deg: 46.0,
            sun_elevation_end_deg: 36.0,
            floodlights_enabled: false,
            ambient_sky_tint_hex: "#8EB4DE".to_string(),
            prop_density: 0.70,
            sector_chunk_length_m: 200.0,
        }),
        climate_profile: ClimateProfile {
            calendar_month: 7,
            season_round: 1,
            climate_zone: ClimateZone::Mediterranean,
            session_time: SessionTime::Afternoon,
            full_race_laps: 53,
            ambient_temp_range_c: [18.0, 28.0],
            solar_heating_delta_c: [10.0, 18.0],
            prob_dry_stable: 0.72,
            prob_dry_to_wet: 0.12,
            prob_wet_to_dry: 0.08,
            prob_changeable: 0.08,
        },
        race_parameters: Some(RaceParameters {
            pit_loss_sec: 21.5,
            pit_speed_limit_kph: 80.0,
            wear_severity: 0.55,
            abrasion_level: 0.55,
            brake_severity: 0.60,
            overtaking_difficulty: 0.50,
            safety_car_prob: 0.45,
            tyre_stress_mul: 0.60,
        }),
        spline: Some(SplineV2 {
            resample_spacing_m: 4.0,
            closed: true,
            control_nodes,
        }),
        control_points: Vec::new(),
        sector_splits_m: [s1, s2],
        drs_zones: vec![DrsZone {
            detection_s_m: total_len * 0.85,
            activation_start_s_m: total_len * 0.94,
            activation_end_s_m: total_len * 0.08,
        }],
        pit_lane: PitLaneData {
            pit_entry_s_m: pit_entry,
            pit_exit_s_m: pit_exit,
            pit_speed_limit_mps: 22.222,
            pit_lane_points,
            pit_boxes,
        },
        starting_grid: Some(StartingGridV2 {
            slot_count: NUM_CARS,
            slots: slots.clone(),
        }),
        grid_slots: slots,
        marshal_posts,
        broadcast_metadata: Some(BroadcastMetadata {
            speed_trap_s: total_len * 0.15,
            sectors: vec![
                BroadcastSector {
                    sector: 1,
                    start_s: 0.0,
                    end_s: s1,
                },
                BroadcastSector {
                    sector: 2,
                    start_s: s1,
                    end_s: s2,
                },
                BroadcastSector {
                    sector: 3,
                    start_s: s2,
                    end_s: total_len,
                },
            ],
            corners: vec![BroadcastCorner {
                name: "T1".to_string(),
                s_apex: total_len * 0.12,
                kind: "HeavyBraking".to_string(),
                camera_fov_hint: 28.0,
            }],
        }),
        kerbs: Vec::new(),
        gravel_traps: Vec::new(),
    }
}

fn has_self_intersection(data: &TrackData) -> bool {
    let Some(spline) = &data.spline else {
        return false;
    };
    let n = spline.control_nodes.len();
    if n < 4 {
        return true;
    }
    let seg_intersect = |ax: f32, az: f32, bx: f32, bz: f32, cx: f32, cz: f32, dx: f32, dz: f32| {
        let orient = |px: f32, pz: f32, qx: f32, qz: f32, rx: f32, rz: f32| {
            (qx - px) * (rz - pz) - (qz - pz) * (rx - px)
        };
        let o1 = orient(ax, az, bx, bz, cx, cz);
        let o2 = orient(ax, az, bx, bz, dx, dz);
        let o3 = orient(cx, cz, dx, dz, ax, az);
        let o4 = orient(cx, cz, dx, dz, bx, bz);
        (o1 * o2 < 0.0) && (o3 * o4 < 0.0)
    };
    for i in 0..n {
        let a = &spline.control_nodes[i];
        let b = &spline.control_nodes[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let c = &spline.control_nodes[j];
            let d = &spline.control_nodes[(j + 1) % n];
            if seg_intersect(a.x, a.z, b.x, b.z, c.x, c.z, d.x, d.z) {
                return true;
            }
        }
    }
    false
}
