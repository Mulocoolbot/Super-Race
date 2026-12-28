use std::path::Path;

use sim_core::physics::wrap_pi;
use sim_core::{CarAction, SimWorld, Track, NUM_CARS};

pub fn load_monza_track() -> Track {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .join("assets")
        .join("tracks")
        .join("monza.json");
    sim_core::load_track_from_path(&path).expect("failed to load assets/tracks/monza.json")
}

/// Pure-pursuit spline-following controller used ONLY inside integration tests for soak testing.
pub struct SimpleTestController {
    lane_offsets: [f32; NUM_CARS],
}

impl Default for SimpleTestController {
    fn default() -> Self {
        Self::new()
    }
}

impl SimpleTestController {
    pub fn new() -> Self {
        let lane_offsets = std::array::from_fn(|i| match i % 3 {
            0 => -1.0,
            1 => 0.0,
            _ => 1.0,
        });
        Self { lane_offsets }
    }

    pub fn compute_actions(&self, world: &SimWorld) -> [CarAction; NUM_CARS] {
        let track = world.track();
        let cars = world.cars();
        let wetness = world.weather().track_wetness;

        std::array::from_fn(|i| {
            let car = &cars[i];
            let v = &car.vehicle;
            let s = car.projection.s;
            let speed = v.speed_mps;

            let lookahead = (10.0 + 0.22 * speed).clamp(10.0, 28.0);
            let target_sample = track.sample_at_s(s + lookahead);
            let target_lat = self.lane_offsets[i] * 0.45;
            let tx = target_sample.pos[0] + target_sample.normal[0] * target_lat;
            let ty = target_sample.pos[1] + target_sample.normal[1] * target_lat;

            let desired_yaw = (ty - v.pos[1]).atan2(tx - v.pos[0]);
            let yaw_err = wrap_pi(desired_yaw - v.yaw);
            let lat_err = car.projection.lateral_offset - target_lat;
            // Positive lateral offset is to the right of tangent; steer > 0 turns left.
            let steer_gain = if speed > 55.0 { 2.5 } else { 2.2 };
            let steer =
                (yaw_err * steer_gain + lat_err * 0.04 - v.yaw_rate * 0.14).clamp(-1.0, 1.0);

            // Kinematics-based braking envelope over 280 m lookahead to avoid gravel-trap runoffs.
            let wet_scale = (1.0 - 0.35 * wetness).clamp(0.45, 1.0);
            let grip_scale = (v.tyres.effective_grip(wetness, speed) / 0.94).clamp(0.45, 1.05);
            let lat_accel_cap = 13.5 * wet_scale * grip_scale;
            let brake_decel = 16.0 * wet_scale * grip_scale;
            let mut target_speed = 92.0_f32;
            for step in 0..=28 {
                let d = step as f32 * 10.0;
                let k = track.lookahead_curvature(s, d).abs();
                if k > 1e-4 {
                    let v_corner = (lat_accel_cap / k).sqrt().clamp(15.0, 92.0);
                    let d_eff = (d - 16.0).max(0.0);
                    let v_allow = (v_corner * v_corner + 2.0 * brake_decel * d_eff).sqrt();
                    target_speed = target_speed.min(v_allow);
                }
            }

            if yaw_err.abs() > 0.25 {
                target_speed = target_speed.min(18.0);
            }

            // Simple longitudinal gap guard against cars immediately ahead in the same lane.
            for (j, other) in cars.iter().enumerate() {
                if j == i {
                    continue;
                }
                let mut ds = other.projection.s - s;
                if ds < -0.5 * track.total_length {
                    ds += track.total_length;
                } else if ds > 0.5 * track.total_length {
                    ds -= track.total_length;
                }
                let dlat = (other.projection.lateral_offset - car.projection.lateral_offset).abs();
                if ds > 0.0 && ds < 16.0 && dlat < 2.2 {
                    let safe_v = (other.vehicle.speed_mps - (16.0 - ds) * 1.1).max(8.0);
                    target_speed = target_speed.min(safe_v);
                }
            }

            let err_v = target_speed - speed;
            // Bleed brake pressure down with speed and steering angle to avoid front lock-up.
            let brake_cap = (0.30 + 0.65 * (speed / 85.0).clamp(0.0, 1.0))
                * wet_scale
                * (1.0 - 0.80 * steer.abs()).max(0.15);
            let slip_damp = (1.0 - (v.slip_angle_rad.abs() / 0.22).clamp(0.0, 0.85)).max(0.15);
            let (throttle, brake) = if err_v >= 0.0 {
                let t_cap = (if steer.abs() > 0.45 { 0.55 } else { 1.0 }) * slip_damp;
                let t = (0.25 + err_v * 0.16).clamp(0.0, t_cap);
                (t, 0.0)
            } else {
                let b = ((-err_v) * 0.16).clamp(0.0, brake_cap);
                (0.0, b)
            };

            CarAction {
                throttle,
                brake,
                steer,
                drs_request: v.drs_available && brake < 0.05 && yaw_err.abs() < 0.08,
            }
        })
    }
}
