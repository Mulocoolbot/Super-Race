use serde::{Deserialize, Serialize};

use crate::physics::{wrap_pi, VehicleState};
use crate::track::{Track, TrackProjection};

pub const OBS_DIM: usize = 31;
pub const EXT_OBS_DIM: usize = 38;
pub const OBS_IDX_HAZARD_DIST_NORM: usize = 31;
pub const OBS_IDX_HAZARD_LAT_OFFSET: usize = 32;
pub const OBS_IDX_HAZARD_RADIUS_NORM: usize = 33;
pub const OBS_IDX_HAZARD_KIND_NORM: usize = 34;
pub const OBS_IDX_STEERING_PULL_NORM: usize = 35;
pub const OBS_IDX_DAMAGE_DOWNFORCE_RATIO: usize = 36;
pub const OBS_IDX_AIR_DENSITY_NORM: usize = 37;
pub const HAZARD_LOOKAHEAD_MAX_M: f32 = 150.0;
pub const RAYCAST_COUNT: usize = 11;
pub const RAYCAST_ANGLES_DEG: [f32; RAYCAST_COUNT] = [
    -90.0, -60.0, -35.0, -20.0, -10.0, 0.0, 10.0, 20.0, 35.0, 60.0, 90.0,
];
pub const RAYCAST_MAX_DIST_M: f32 = 120.0;
pub const LOOKAHEAD_DISTANCES_M: [f32; 3] = [30.0, 80.0, 150.0];

pub const OBS_IDX_TRACK_TEMP_NORM: usize = 24;
pub const OBS_IDX_AMBIENT_TEMP_NORM: usize = 25;
pub const OBS_IDX_STYLE_VEC_START: usize = 26;

const CURVATURE_NORM: f32 = 0.05;
const SPEED_NORM_MPS: f32 = 105.0;
const SLIP_NORM_RAD: f32 = 0.5;
const TEMP_NORM_DELTA_C: f32 = 45.0;
const GRIP_NORM: f32 = 1.15;
const TRACK_TEMP_NORM_MAX_C: f32 = 65.0;
const AMBIENT_TEMP_NORM_MAX_C: f32 = 50.0;
const RIVAL_COLLISION_RADIUS_M: f32 = 1.8;
const RAY_COARSE_STEP_M: f32 = 6.0;

/// Relative-only observation vector for one RL driver agent.
/// Feature layout (31 elements, zero world coordinates or absolute track `s`):
/// - `0..11`: normalized raycast distances `[0, 1]` to nearest track edge or rival car
/// - `11..14`: normalized lookahead curvatures `[-1, 1]` at `30 m`, `80 m`, `150 m`
/// - `14`: normalized speed `[0, 1]`
/// - `15`: normalized slip angle `[-1, 1]`
/// - `16`: normalized lateral offset `[-1, 1]`
/// - `17`: normalized heading error `[-1, 1]`
/// - `18`: tyre remaining life (`tyre_wear`) `[0, 1]`
/// - `19`: tyre temperature delta from compound optimum `[-1, 1]`
/// - `20`: effective grip `[0, 1]`
/// - `21`: track wetness `[0, 1]`
/// - `22`: drs available (`0.0` or `1.0`)
/// - `23`: drs active (`0.0` or `1.0`)
/// - `24`: `track_temp_norm` `[0, 1]` (`0.0..=65.0 C`)
/// - `25`: `ambient_temp_norm` `[0, 1]` (`0.0..=50.0 C`)
/// - `26..31`: `effective_style_vec` `[0, 1]` (`[aggression, tyre_care, wet_skill, late_brake, defence]`)
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CarObservation {
    pub values: [f32; OBS_DIM],
}

impl CarObservation {
    pub fn track_temp_norm(&self) -> f32 {
        self.values[OBS_IDX_TRACK_TEMP_NORM]
    }

    pub fn ambient_temp_norm(&self) -> f32 {
        self.values[OBS_IDX_AMBIENT_TEMP_NORM]
    }

    pub fn effective_style_vec(&self) -> [f32; 5] {
        [
            self.values[OBS_IDX_STYLE_VEC_START],
            self.values[OBS_IDX_STYLE_VEC_START + 1],
            self.values[OBS_IDX_STYLE_VEC_START + 2],
            self.values[OBS_IDX_STYLE_VEC_START + 3],
            self.values[OBS_IDX_STYLE_VEC_START + 4],
        ]
    }

    pub fn is_valid(&self) -> bool {
        for (idx, &v) in self.values.iter().enumerate() {
            if !v.is_finite() {
                return false;
            }
            let signed = matches!(idx, 11..=13 | 15..=17 | 19);
            let ok = if signed {
                (-1.0..=1.0).contains(&v)
            } else {
                (0.0..=1.0).contains(&v)
            };
            if !ok {
                return false;
            }
        }
        true
    }
}

/// Extended 38-feature observation vector for Sprint 4 / 4.5 including nearest hazard (150 m),
/// steering pull, damage downforce ratio, and altitude air density.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtendedCarObservation {
    pub values: [f32; EXT_OBS_DIM],
}

impl ExtendedCarObservation {
    #[allow(clippy::too_many_arguments)]
    pub fn from_base_and_context(
        base: &CarObservation,
        nearest_hazard_dist_m: Option<f32>,
        nearest_hazard_lat_offset: f32,
        nearest_hazard_radius_m: f32,
        nearest_hazard_kind_norm: f32,
        steering_pull_rad: f32,
        damage_downforce_ratio: f32,
        air_density_rel: f32,
    ) -> Self {
        let mut values = [0.0_f32; EXT_OBS_DIM];
        values[..OBS_DIM].copy_from_slice(&base.values);
        values[OBS_IDX_HAZARD_DIST_NORM] = match nearest_hazard_dist_m {
            Some(d) => sanitize_unit(d / HAZARD_LOOKAHEAD_MAX_M, 0.0, 1.0),
            None => 1.0,
        };
        values[OBS_IDX_HAZARD_LAT_OFFSET] = sanitize_unit(nearest_hazard_lat_offset, -1.0, 1.0);
        values[OBS_IDX_HAZARD_RADIUS_NORM] = sanitize_unit(nearest_hazard_radius_m / 4.0, 0.0, 1.0);
        values[OBS_IDX_HAZARD_KIND_NORM] = sanitize_unit(nearest_hazard_kind_norm, 0.0, 1.0);
        values[OBS_IDX_STEERING_PULL_NORM] = sanitize_unit(steering_pull_rad / 0.18, -1.0, 1.0);
        values[OBS_IDX_DAMAGE_DOWNFORCE_RATIO] = sanitize_unit(damage_downforce_ratio, 0.0, 1.0);
        values[OBS_IDX_AIR_DENSITY_NORM] = sanitize_unit(air_density_rel, 0.0, 1.0);
        Self { values }
    }

    pub fn base_obs(&self) -> CarObservation {
        let mut base = [0.0_f32; OBS_DIM];
        base.copy_from_slice(&self.values[..OBS_DIM]);
        CarObservation { values: base }
    }

    pub fn is_valid(&self) -> bool {
        self.values.iter().all(|v| v.is_finite())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_observation(
    track: &Track,
    car_idx: usize,
    car: &VehicleState,
    proj: &TrackProjection,
    rivals_pos: &[[f32; 2]],
    track_wetness: f32,
    drying_line_dryness: f32,
    ambient_temp_c: f32,
    track_temp_c: f32,
    effective_style_vec: [f32; 5],
) -> CarObservation {
    let mut values = [0.0_f32; OBS_DIM];

    for (i, &deg) in RAYCAST_ANGLES_DEG.iter().enumerate() {
        let angle = car.yaw + deg.to_radians();
        let (sin_a, cos_a) = angle.sin_cos();
        let dir = [cos_a, sin_a];
        let dist = cast_ray_distance(track, car.pos, dir, proj.s, car_idx, rivals_pos);
        values[i] = sanitize_unit(dist / RAYCAST_MAX_DIST_M, 0.0, 1.0);
    }

    const CURVATURE_BANDS_M: [[f32; 5]; 3] = [
        [10.0, 20.0, 30.0, 40.0, 50.0],
        [55.0, 70.0, 85.0, 100.0, 115.0],
        [120.0, 140.0, 160.0, 180.0, 200.0],
    ];
    for (i, band) in CURVATURE_BANDS_M.iter().enumerate() {
        let mut peak_k = 0.0_f32;
        for &look_m in band {
            let k = track.lookahead_curvature(proj.s, look_m);
            if k.abs() > peak_k.abs() {
                peak_k = k;
            }
        }
        values[11 + i] = sanitize_unit(peak_k / CURVATURE_NORM, -1.0, 1.0);
    }

    let sample = track.sample_at_s(proj.s);
    let half_width = if proj.lateral_offset < 0.0 {
        sample.width_left
    } else {
        sample.width_right
    }
    .max(1.0);
    let heading_err = wrap_pi(car.yaw - proj.heading_rad);
    let opt_mid = car.tyres.compound.optimal_temp_midpoint_c();
    let eff_grip = car.effective_grip(proj.surface_zone, track_wetness, drying_line_dryness);

    values[14] = sanitize_unit(car.speed_mps / SPEED_NORM_MPS, 0.0, 1.0);
    values[15] = sanitize_unit(car.slip_angle_rad / SLIP_NORM_RAD, -1.0, 1.0);
    values[16] = sanitize_unit(proj.lateral_offset / half_width, -1.0, 1.0);
    values[17] = sanitize_unit(heading_err / std::f32::consts::PI, -1.0, 1.0);
    values[18] = sanitize_unit(car.tyres.remaining_life(), 0.0, 1.0);
    values[19] = sanitize_unit((car.tyres.temp_c - opt_mid) / TEMP_NORM_DELTA_C, -1.0, 1.0);
    values[20] = sanitize_unit(eff_grip / GRIP_NORM, 0.0, 1.0);
    values[21] = sanitize_unit(track_wetness, 0.0, 1.0);
    values[22] = if car.drs_available { 1.0 } else { 0.0 };
    values[23] = if car.drs_active { 1.0 } else { 0.0 };
    values[OBS_IDX_TRACK_TEMP_NORM] = sanitize_unit(track_temp_c / TRACK_TEMP_NORM_MAX_C, 0.0, 1.0);
    values[OBS_IDX_AMBIENT_TEMP_NORM] =
        sanitize_unit(ambient_temp_c / AMBIENT_TEMP_NORM_MAX_C, 0.0, 1.0);
    for dim in 0..5 {
        values[OBS_IDX_STYLE_VEC_START + dim] = sanitize_unit(effective_style_vec[dim], 0.0, 1.0);
    }

    CarObservation { values }
}

fn cast_ray_distance(
    track: &Track,
    origin: [f32; 2],
    dir: [f32; 2],
    start_s: f32,
    car_idx: usize,
    rivals_pos: &[[f32; 2]],
) -> f32 {
    let mut best_dist = RAYCAST_MAX_DIST_M;

    // Analytical ray-circle test against rival cars.
    let r2 = RIVAL_COLLISION_RADIUS_M * RIVAL_COLLISION_RADIUS_M;
    for (j, &rp) in rivals_pos.iter().enumerate() {
        if j == car_idx {
            continue;
        }
        let ocx = rp[0] - origin[0];
        let ocy = rp[1] - origin[1];
        let proj = ocx * dir[0] + ocy * dir[1];
        if proj <= 0.0 || proj >= best_dist {
            continue;
        }
        let perp2 = (ocx * ocx + ocy * ocy) - proj * proj;
        if perp2 < r2 {
            let hit = (proj - (r2 - perp2).max(0.0).sqrt()).max(0.0);
            if hit < best_dist {
                best_dist = hit;
            }
        }
    }

    // Fast Newton-refined march to track white-line edge.
    let mut s_hint = start_s;
    let mut d = RAY_COARSE_STEP_M;
    let mut prev_d = 0.0_f32;

    if is_outside_edge_fast(track, origin, &mut s_hint) {
        return 0.0;
    }

    while d <= best_dist {
        let p = [origin[0] + dir[0] * d, origin[1] + dir[1] * d];
        if is_outside_edge_fast(track, p, &mut s_hint) {
            let mut lo = prev_d;
            let mut hi = d;
            for _ in 0..5 {
                let mid = 0.5 * (lo + hi);
                let mp = [origin[0] + dir[0] * mid, origin[1] + dir[1] * mid];
                let mut ms = s_hint;
                if is_outside_edge_precise(track, mp, &mut ms) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return hi.min(best_dist);
        }
        prev_d = d;
        d += RAY_COARSE_STEP_M;
    }

    best_dist
}

fn is_outside_edge_fast(track: &Track, p: [f32; 2], s_hint: &mut f32) -> bool {
    let s0 = *s_hint;
    let base = track.lut_nearest_at_s(s0);
    let ds = (p[0] - base.pos[0]) * base.tangent[0] + (p[1] - base.pos[1]) * base.tangent[1];
    let s = track.wrap_s(base.s + ds);
    let sample = track.lut_nearest_at_s(s);
    *s_hint = sample.s;
    let dx = p[0] - sample.pos[0];
    let dy = p[1] - sample.pos[1];
    let lat = dx * sample.normal[0] + dy * sample.normal[1];
    lat < -sample.width_left || lat > sample.width_right
}

fn is_outside_edge_precise(track: &Track, p: [f32; 2], s_hint: &mut f32) -> bool {
    let mut s = *s_hint;
    for _ in 0..2 {
        let sample = track.sample_at_s(s);
        let dx = p[0] - sample.pos[0];
        let dy = p[1] - sample.pos[1];
        let ds = dx * sample.tangent[0] + dy * sample.tangent[1];
        s = track.wrap_s(s + ds);
    }
    let sample = track.sample_at_s(s);
    *s_hint = s;
    let dx = p[0] - sample.pos[0];
    let dy = p[1] - sample.pos[1];
    let lat = dx * sample.normal[0] + dy * sample.normal[1];
    lat < -sample.width_left || lat > sample.width_right
}

fn sanitize_unit(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::track::load_track_from_path;
    use crate::tyres::TyreCompound;

    #[test]
    fn observation_dim_bounds_and_coordinate_invariance() {
        assert_eq!(OBS_DIM, 31);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates dir")
            .parent()
            .expect("workspace root")
            .join("assets")
            .join("tracks")
            .join("monza.json");
        let base_track = load_track_from_path(&path).expect("load monza.json");
        let xform_track = base_track.transformed([3000.0, -2500.0], 0.95);

        let s_test = 650.0;
        let sb = base_track.sample_at_s(s_test);
        let sx = xform_track.sample_at_s(s_test);

        let car_b = VehicleState::new(
            [
                sb.pos[0] + sb.normal[0] * 1.1,
                sb.pos[1] + sb.normal[1] * 1.1,
            ],
            sb.tangent[1].atan2(sb.tangent[0]) + 0.08,
            TyreCompound::Medium,
            90.0,
        );
        let car_x = VehicleState::new(
            [
                sx.pos[0] + sx.normal[0] * 1.1,
                sx.pos[1] + sx.normal[1] * 1.1,
            ],
            sx.tangent[1].atan2(sx.tangent[0]) + 0.08,
            TyreCompound::Medium,
            90.0,
        );
        let pb = base_track.project_point(car_b.pos[0], car_b.pos[1], Some(s_test));
        let px = xform_track.project_point(car_x.pos[0], car_x.pos[1], Some(s_test));
        let style = [0.75, 0.45, 0.55, 0.70, 0.50];

        let obs_b = extract_observation(
            &base_track,
            0,
            &car_b,
            &pb,
            &[car_b.pos],
            0.1,
            0.9,
            25.0,
            39.0,
            style,
        );
        let obs_x = extract_observation(
            &xform_track,
            0,
            &car_x,
            &px,
            &[car_x.pos],
            0.1,
            0.9,
            25.0,
            39.0,
            style,
        );
        assert!(obs_b.is_valid());
        assert!(obs_x.is_valid());
        assert!((obs_b.track_temp_norm() - 39.0 / 65.0).abs() < 1e-5);
        assert!((obs_b.ambient_temp_norm() - 25.0 / 50.0).abs() < 1e-5);
        assert_eq!(obs_b.effective_style_vec(), style);

        let mut max_diff = 0.0_f32;
        for i in 0..OBS_DIM {
            max_diff = max_diff.max((obs_b.values[i] - obs_x.values[i]).abs());
        }
        assert!(
            max_diff < 5e-3,
            "CarObservation leaked world coordinates: max_diff={max_diff}"
        );
    }
}
