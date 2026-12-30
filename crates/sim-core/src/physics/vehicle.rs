use serde::{Deserialize, Serialize};

use crate::physics::aero::{compute_aero_full, DAMAGE_SUSPENSION};
use crate::track::SurfaceZone;
use crate::tyres::{TyreCompound, TyreState};

pub const BASE_MASS_KG: f32 = 798.0;
pub const DEFAULT_FUEL_KG: f32 = 100.0;
pub const MAX_FUEL_KG: f32 = 110.0;
pub const GRAVITY_MPS2: f32 = 9.81;

pub const CAR_HALF_LENGTH: f32 = 2.65;
pub const CAR_HALF_WIDTH: f32 = 1.00;
// Modern F1 weight balance: ~45% front / 55% rear (wheelbase 3.60 m).
const FRONT_AXLE_DIST_M: f32 = 1.98;
const REAR_AXLE_DIST_M: f32 = 1.62;
const WHEELBASE_M: f32 = FRONT_AXLE_DIST_M + REAR_AXLE_DIST_M;
const CG_HEIGHT_M: f32 = 0.30;
const YAW_INERTIA_KG_M2: f32 = 1600.0;

const MAX_STEER_ANGLE_RAD: f32 = 0.42;
const MAX_ENGINE_POWER_W: f32 = 735_000.0;
const MAX_BRAKE_FORCE_N: f32 = 34_000.0;
const FRONT_BRAKE_BIAS: f32 = 0.56;
const FUEL_BURN_KG_PER_SEC_FULL_THROTTLE: f32 = 0.030;
const WHEEL_RADIUS_M: f32 = 0.36;
const FINAL_DRIVE_RATIO: f32 = 3.90;
const GEAR_RATIOS: [f32; 8] = [3.10, 2.38, 1.92, 1.58, 1.33, 1.14, 0.98, 0.84];
const GEAR_UPSHIFT_RPM: f32 = 12_800.0;
const GEAR_DOWNSHIFT_RPM: f32 = 8_200.0;
const IDLE_RPM: f32 = 4_000.0;
const MAX_RPM: f32 = 15_000.0;

const BASE_TYRE_MU: f32 = 1.85;
const PACEJKA_B: f32 = 8.4;
const PACEJKA_C: f32 = 1.32;

pub const ACT_DIM: usize = 4;

/// Control input for one car. `steer > 0` steers left (CCW, positive yaw rate).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CarAction {
    pub throttle: f32,
    pub brake: f32,
    pub steer: f32,
    pub drs_request: bool,
}

impl CarAction {
    pub fn from_array(values: [f32; ACT_DIM]) -> Self {
        Self {
            throttle: values[0],
            brake: values[1],
            steer: values[2],
            drs_request: values[3].is_finite() && values[3] > 0.5,
        }
        .sanitized()
    }

    pub fn to_array(self) -> [f32; ACT_DIM] {
        [
            self.throttle,
            self.brake,
            self.steer,
            if self.drs_request { 1.0 } else { 0.0 },
        ]
    }

    pub fn sanitized(self) -> Self {
        let clamp_finite = |v: f32, lo: f32, hi: f32| -> f32 {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                0.0
            }
        };
        Self {
            throttle: clamp_finite(self.throttle, 0.0, 1.0),
            brake: clamp_finite(self.brake, 0.0, 1.0),
            steer: clamp_finite(self.steer, -1.0, 1.0),
            drs_request: self.drs_request,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubstepEnvModifiers {
    pub air_density_rel: f32,
    pub cooling_density_factor: f32,
    pub k_df_front: f32,
    pub k_df_rear: f32,
    pub extra_drag_cd: f32,
    pub engine_power_mul: f32,
    pub steering_pull_rad: f32,
    pub tyre_wear_mul: f32,
    pub puncture_grip_mul: f32,
    pub track_grip_mul: f32,
}

impl Default for SubstepEnvModifiers {
    fn default() -> Self {
        Self {
            air_density_rel: 1.0,
            cooling_density_factor: 1.0,
            k_df_front: 1.0,
            k_df_rear: 1.0,
            extra_drag_cd: 0.0,
            engine_power_mul: 1.0,
            steering_pull_rad: 0.0,
            tyre_wear_mul: 1.0,
            puncture_grip_mul: 1.0,
            track_grip_mul: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubstepMetrics {
    pub distance_m: f32,
    pub lockup_intensity: f32,
    pub effective_grip: f32,
}

#[derive(Debug, Clone)]
pub struct VehicleState {
    pub pos: [f32; 2],
    pub vel: [f32; 2],
    pub yaw: f32,
    pub yaw_rate: f32,
    pub speed_mps: f32,
    pub slip_angle_rad: f32,
    pub gear: u8,
    pub rpm: f32,
    pub fuel_kg: f32,
    pub tyres: TyreState,
    pub brake_temp_c: f32,
    pub drs_available: bool,
    pub drs_active: bool,
    pub damage_flags: u16,
    pub last_action: CarAction,
    prev_long_accel: f32,
}

impl VehicleState {
    pub fn new(pos: [f32; 2], yaw: f32, compound: TyreCompound, fuel_kg: f32) -> Self {
        let initial_temp = compound.optimal_temp_midpoint_c() - 12.0;
        Self {
            pos,
            vel: [0.0, 0.0],
            yaw: wrap_pi(yaw),
            yaw_rate: 0.0,
            speed_mps: 0.0,
            slip_angle_rad: 0.0,
            gear: 1,
            rpm: IDLE_RPM,
            fuel_kg: fuel_kg.clamp(0.0, MAX_FUEL_KG),
            tyres: TyreState::new(compound, initial_temp),
            brake_temp_c: 300.0,
            drs_available: false,
            drs_active: false,
            damage_flags: 0,
            last_action: CarAction::default(),
            prev_long_accel: 0.0,
        }
    }

    pub fn mass_kg(&self) -> f32 {
        BASE_MASS_KG + self.fuel_kg.max(0.0)
    }

    pub fn forward_vec(&self) -> [f32; 2] {
        let (s, c) = self.yaw.sin_cos();
        [c, s]
    }

    pub fn left_vec(&self) -> [f32; 2] {
        let (s, c) = self.yaw.sin_cos();
        [-s, c]
    }

    pub fn effective_grip(
        &self,
        surface: SurfaceZone,
        track_wetness: f32,
        drying_line_dryness: f32,
    ) -> f32 {
        let tyre_grip = self.tyres.effective_grip(track_wetness, self.speed_mps);
        let surface_grip = surface.effective_grip_multiplier(track_wetness, drying_line_dryness);
        let susp_penalty = if (self.damage_flags & DAMAGE_SUSPENSION) != 0 {
            0.85
        } else {
            1.0
        };
        (tyre_grip * surface_grip * susp_penalty).clamp(0.06, 1.25)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_substep(
        &mut self,
        raw_action: CarAction,
        dt: f32,
        surface: SurfaceZone,
        track_wetness: f32,
        drying_line_dryness: f32,
        ambient_temp_c: f32,
        track_temp_c: f32,
    ) -> SubstepMetrics {
        self.step_substep_with_env(
            raw_action,
            dt,
            surface,
            track_wetness,
            drying_line_dryness,
            ambient_temp_c,
            track_temp_c,
            SubstepEnvModifiers::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_substep_with_env(
        &mut self,
        raw_action: CarAction,
        dt: f32,
        surface: SurfaceZone,
        track_wetness: f32,
        drying_line_dryness: f32,
        ambient_temp_c: f32,
        track_temp_c: f32,
        env: SubstepEnvModifiers,
    ) -> SubstepMetrics {
        if !dt.is_finite() || dt <= 0.0 {
            return SubstepMetrics {
                distance_m: 0.0,
                lockup_intensity: 0.0,
                effective_grip: 0.0,
            };
        }
        let track_wetness = if track_wetness.is_finite() {
            track_wetness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let drying_line_dryness = if drying_line_dryness.is_finite() {
            drying_line_dryness.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let ambient_temp_c = if ambient_temp_c.is_finite() {
            ambient_temp_c.clamp(-40.0, 70.0)
        } else {
            22.0
        };
        let track_temp_c = if track_temp_c.is_finite() {
            track_temp_c.clamp(-40.0, 90.0)
        } else {
            32.0
        };
        let action = raw_action.sanitized();
        self.last_action = action;

        let forward = self.forward_vec();
        let left = self.left_vec();

        let vx = self.vel[0] * forward[0] + self.vel[1] * forward[1];
        let vy = self.vel[0] * left[0] + self.vel[1] * left[1];
        let speed = (vx * vx + vy * vy).sqrt();

        // DRS closes immediately when braking or when not eligible.
        self.drs_active =
            self.drs_available && action.drs_request && action.brake < 0.05 && vx > 15.0;

        let mass = self.mass_kg();
        let aero = compute_aero_full(
            speed,
            self.drs_active,
            self.damage_flags,
            env.air_density_rel,
            env.k_df_front,
            env.k_df_rear,
            env.extra_drag_cd,
        );
        let eff_grip = (self.effective_grip(surface, track_wetness, drying_line_dryness)
            * env.puncture_grip_mul.clamp(0.25, 1.0)
            * env.track_grip_mul.clamp(0.70, 1.25))
        .clamp(0.06, 1.25);
        let mu = BASE_TYRE_MU * eff_grip;

        let static_front = mass * GRAVITY_MPS2 * (REAR_AXLE_DIST_M / WHEELBASE_M);
        let static_rear = mass * GRAVITY_MPS2 * (FRONT_AXLE_DIST_M / WHEELBASE_M);
        let weight_transfer = (mass * self.prev_long_accel * CG_HEIGHT_M / WHEELBASE_M)
            .clamp(-0.35 * mass * GRAVITY_MPS2, 0.35 * mass * GRAVITY_MPS2);

        let fz_front = (static_front - weight_transfer + aero.front_downforce_n).max(600.0);
        let fz_rear = (static_rear + weight_transfer + aero.rear_downforce_n).max(600.0);
        let fz_total = fz_front + fz_rear;

        let speed_ratio = ((speed / 75.0).clamp(0.0, 1.0)).powi(2);
        let max_steer = MAX_STEER_ANGLE_RAD * (1.0 - 0.62 * speed_ratio);
        let delta = action.steer * max_steer + env.steering_pull_rad.clamp(-0.18, 0.18);

        // Automatic 8-speed gearbox & RPM curve.
        self.update_gearbox(vx.max(0.0), action.throttle);

        // Engine longitudinal force with torque curve and rear-axle traction limit.
        let drive_force_raw = if self.fuel_kg > 0.0 && action.throttle > 0.0 {
            let rpm_norm = ((self.rpm - IDLE_RPM) / (MAX_RPM - IDLE_RPM)).clamp(0.0, 1.0);
            let torque_curve =
                (0.72 + 0.28 * (1.0 - (rpm_norm - 0.62).powi(2) * 2.2)).clamp(0.60, 1.0);
            let wheel_speed = vx.abs().max(11.0);
            let power_limited =
                (MAX_ENGINE_POWER_W * env.engine_power_mul.clamp(0.50, 1.0) * torque_curve)
                    / wheel_speed;
            let gear_idx = (self.gear.saturating_sub(1) as usize).min(7);
            let peak_gear_force =
                5_800.0 * GEAR_RATIOS[gear_idx] * FINAL_DRIVE_RATIO / (WHEEL_RADIUS_M * 3.1);
            action.throttle * power_limited.min(peak_gear_force)
        } else {
            0.0
        };

        let rear_traction_limit = mu * fz_rear;
        let wheelspin_excess = (drive_force_raw - rear_traction_limit).max(0.0);
        let drive_force = if wheelspin_excess > 0.0 {
            // Excess throttle breaks rear traction and lowers usable longitudinal push.
            rear_traction_limit * 0.90
        } else {
            drive_force_raw
        };
        let drive_slip_ratio = if rear_traction_limit > 1.0 {
            (wheelspin_excess / rear_traction_limit).clamp(0.0, 2.5)
        } else {
            0.0
        };

        // Braking force with lock-up detection when brake demand exceeds tyre grip budget.
        let brake_demand = action.brake * MAX_BRAKE_FORCE_N;
        let brake_front_limit = mu * fz_front;
        let brake_rear_limit = mu * fz_rear;
        let demand_f = brake_demand * FRONT_BRAKE_BIAS;
        let demand_r = brake_demand * (1.0 - FRONT_BRAKE_BIAS);

        let (brake_f, lock_f) = if demand_f > brake_front_limit {
            let excess =
                ((demand_f - brake_front_limit) / brake_front_limit.max(1.0)).clamp(0.0, 1.0);
            (brake_front_limit * 0.78, excess)
        } else {
            (demand_f, 0.0)
        };
        let (brake_r, lock_r) = if demand_r > brake_rear_limit {
            let excess =
                ((demand_r - brake_rear_limit) / brake_rear_limit.max(1.0)).clamp(0.0, 1.0);
            (brake_rear_limit * 0.78, excess)
        } else {
            (demand_r, 0.0)
        };
        let lockup_intensity = lock_f.max(lock_r);
        let brake_mag = brake_f + brake_r;
        // Apply braking symmetrically against both forward and backward longitudinal motion.
        let total_brake_force = if vx > 0.05 {
            brake_mag
        } else if vx < -0.05 {
            -brake_mag
        } else {
            0.0
        };

        let rolling_res = surface.rolling_resistance_coeff() * fz_total;
        let drag_sign = if vx >= 0.0 { 1.0 } else { -1.0 };
        let f_long_body = drive_force
            - total_brake_force
            - drag_sign * (aero.drag_n + rolling_res) * if speed > 1e-3 { 1.0 } else { 0.0 };

        // Lateral Pacejka-inspired bicycle model with friction-circle coupling.
        let (f_lat_body, yaw_moment, lat_load_total, lat_slip_mag) = if vx < -1.5 {
            // During a high-speed backward slide/spin, apply damped isotropic friction opposing
            // lateral velocity and strong yaw damping instead of inverted forward-axle slip angles.
            let f_lat_safe = if vy.abs() > 0.05 {
                let cap = mu * fz_total * 0.65;
                (-vy * mass * 4.0).clamp(-cap, cap)
            } else {
                0.0
            };
            let tau_damp = -self.yaw_rate * 950.0;
            (
                f_lat_safe,
                tau_damp,
                f_lat_safe.abs(),
                (vy / speed.max(1e-3)).abs(),
            )
        } else if vx.abs() < 1.5 {
            // Smooth kinematic transition at very low speeds to prevent slip-angle singularities.
            let target_omega = (vx / WHEELBASE_M) * delta.tan();
            self.yaw_rate += (target_omega - self.yaw_rate) * (dt * 12.0).min(1.0);
            let damp_lat = -vy * mass * 6.0;
            (damp_lat, 0.0, damp_lat.abs(), 0.0)
        } else {
            let vx_safe = vx.abs().max(1.5);
            let alpha_f = (delta - ((vy + self.yaw_rate * FRONT_AXLE_DIST_M) / vx_safe).atan())
                .clamp(-0.65, 0.65);
            let alpha_r =
                (-((vy - self.yaw_rate * REAR_AXLE_DIST_M) / vx_safe).atan()).clamp(-0.65, 0.65);

            // Friction-circle coupling shrinks lateral grip budget during heavy braking or acceleration.
            let front_long_ratio = (brake_f / (mu * fz_front).max(1.0)).clamp(0.0, 0.96);
            let rear_long_force = drive_force.max(brake_r);
            let rear_long_ratio = (rear_long_force / (mu * fz_rear).max(1.0)).clamp(0.0, 0.96);

            let front_lat_mu =
                mu * (1.0 - front_long_ratio * front_long_ratio).sqrt() * (1.0 - 0.35 * lock_f);
            let rear_lat_mu =
                mu * (1.0 - rear_long_ratio * rear_long_ratio).sqrt() * (1.0 - 0.35 * lock_r);

            let fy_f = pacejka_lateral(alpha_f, front_lat_mu * fz_front);
            let fy_r = pacejka_lateral(alpha_r, rear_lat_mu * fz_rear);

            let cos_d = delta.cos();
            let f_lat = fy_f * cos_d + fy_r;
            let tau_z =
                FRONT_AXLE_DIST_M * fy_f * cos_d - REAR_AXLE_DIST_M * fy_r - self.yaw_rate * 260.0;
            let lat_slip = 0.5 * (alpha_f.abs() + alpha_r.abs());
            (f_lat, tau_z, fy_f.abs() + fy_r.abs(), lat_slip)
        };

        // Integrate in world frame so Coriolis terms emerge naturally without drift.
        let fx_world = forward[0] * f_long_body + left[0] * f_lat_body;
        let fy_world = forward[1] * f_long_body + left[1] * f_lat_body;

        let new_vx_world = self.vel[0] + (fx_world / mass) * dt;
        let new_vy_world = self.vel[1] + (fy_world / mass) * dt;

        // Prevent braking from reversing direction across zero when nearly stopped.
        let new_vx_local = new_vx_world * forward[0] + new_vy_world * forward[1];
        if action.brake > 0.05
            && action.throttle < 0.05
            && ((vx >= 0.0 && new_vx_local < 0.0) || (vx <= 0.0 && new_vx_local > 0.0))
        {
            self.vel = [0.0, 0.0];
            self.yaw_rate = 0.0;
        } else {
            self.vel = [new_vx_world, new_vy_world];
        }

        // Enforce finite velocity and physical speed ceiling to guard against numerical blow-ups.
        if !self.vel[0].is_finite() || !self.vel[1].is_finite() {
            self.vel = [0.0, 0.0];
        }
        let vel_mag = (self.vel[0] * self.vel[0] + self.vel[1] * self.vel[1]).sqrt();
        const MAX_VEL_MPS: f32 = 130.0;
        if vel_mag > MAX_VEL_MPS {
            let s = MAX_VEL_MPS / vel_mag;
            self.vel[0] *= s;
            self.vel[1] *= s;
        }

        if vx.abs() >= 1.5 {
            self.yaw_rate =
                (self.yaw_rate + (yaw_moment / YAW_INERTIA_KG_M2) * dt).clamp(-4.5, 4.5);
        }
        self.yaw = wrap_pi(self.yaw + self.yaw_rate * dt);

        let dx = self.vel[0] * dt;
        let dy = self.vel[1] * dt;
        self.pos[0] += dx;
        self.pos[1] += dy;
        let distance_m = (dx * dx + dy * dy).sqrt();

        let fwd_after = self.forward_vec();
        let left_after = self.left_vec();
        let vx_after = self.vel[0] * fwd_after[0] + self.vel[1] * fwd_after[1];
        let vy_after = self.vel[0] * left_after[0] + self.vel[1] * left_after[1];
        let speed_after = (vx_after * vx_after + vy_after * vy_after).sqrt();

        self.speed_mps = speed_after;
        self.slip_angle_rad = if speed_after < 1e-3 {
            0.0
        } else {
            vy_after.atan2(vx_after.abs().max(1e-3))
        };
        self.prev_long_accel = (f_long_body / mass).clamp(-55.0, 25.0);

        if self.fuel_kg > 0.0 {
            self.fuel_kg =
                (self.fuel_kg - action.throttle * FUEL_BURN_KG_PER_SEC_FULL_THROTTLE * dt).max(0.0);
        }

        let total_slip = drive_slip_ratio + lat_slip_mag * 2.2;
        let wear_before = self.tyres.wear;
        self.tyres.update(
            dt,
            distance_m,
            lat_load_total,
            total_slip,
            lockup_intensity,
            speed_after,
            ambient_temp_c,
            track_temp_c,
            track_wetness,
        );
        if env.tyre_wear_mul > 1.0 {
            let dw = (self.tyres.wear - wear_before).max(0.0);
            self.tyres.wear =
                (wear_before + dw * env.tyre_wear_mul.clamp(1.0, 3.0)).clamp(0.0, 1.0);
        }

        // Brake thermal model: braking heat input minus altitude-scaled convective cooling.
        let cool_fac = if env.cooling_density_factor.is_finite() {
            env.cooling_density_factor.clamp(0.65, 1.05)
        } else {
            1.0
        };
        let brake_heat = action.brake * speed_after * 1.45;
        let brake_cool =
            cool_fac * (0.045 + 0.0022 * speed_after) * (self.brake_temp_c - ambient_temp_c);
        self.brake_temp_c =
            (self.brake_temp_c + (brake_heat - brake_cool) * dt).clamp(ambient_temp_c, 1150.0);

        SubstepMetrics {
            distance_m,
            lockup_intensity,
            effective_grip: eff_grip,
        }
    }

    fn update_gearbox(&mut self, forward_speed: f32, throttle: f32) {
        if forward_speed < 0.5 && throttle < 0.05 {
            self.gear = 1;
            self.rpm = IDLE_RPM;
            return;
        }
        let mut gear = self.gear.clamp(1, 8) as usize;
        let wheel_omega = forward_speed / WHEEL_RADIUS_M;
        let calc_rpm = |g: usize| -> f32 {
            let ratio = GEAR_RATIOS[g - 1] * FINAL_DRIVE_RATIO;
            (wheel_omega * ratio * 60.0 / std::f32::consts::TAU).clamp(IDLE_RPM, MAX_RPM)
        };

        let mut rpm = calc_rpm(gear);
        while gear < 8 && rpm > GEAR_UPSHIFT_RPM {
            gear += 1;
            rpm = calc_rpm(gear);
        }
        while gear > 1 && rpm < GEAR_DOWNSHIFT_RPM {
            let candidate = calc_rpm(gear - 1);
            if candidate < GEAR_UPSHIFT_RPM - 600.0 {
                gear -= 1;
                rpm = candidate;
            } else {
                break;
            }
        }
        self.gear = gear as u8;
        self.rpm = rpm;
    }
}

fn pacejka_lateral(slip_angle_rad: f32, peak_force: f32) -> f32 {
    if peak_force <= 0.0 {
        return 0.0;
    }
    let bx = PACEJKA_B * slip_angle_rad;
    peak_force * (PACEJKA_C * (bx - 0.15 * (bx - bx.atan())).atan()).sin()
}

pub fn wrap_pi(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    let pi = std::f32::consts::PI;
    (angle + pi).rem_euclid(std::f32::consts::TAU) - pi
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stationary_car_stays_finite() {
        let mut v = VehicleState::new([0.0, 0.0], 0.0, TyreCompound::Soft, DEFAULT_FUEL_KG);
        for _ in 0..120 {
            v.step_substep(
                CarAction::default(),
                1.0 / 240.0,
                SurfaceZone::CleanAsphalt,
                0.0,
                1.0,
                24.0,
                36.0,
            );
        }
        assert!(v.speed_mps.is_finite() && v.slip_angle_rad.is_finite() && v.yaw.is_finite());
        assert!(v.speed_mps < 1e-3);
    }

    #[test]
    fn drs_increases_straight_line_top_speed() {
        let mut no_drs = VehicleState::new([0.0, 0.0], 0.0, TyreCompound::Soft, DEFAULT_FUEL_KG);
        let mut with_drs = VehicleState::new([0.0, 0.0], 0.0, TyreCompound::Soft, DEFAULT_FUEL_KG);
        no_drs.drs_available = false;
        with_drs.drs_available = true;
        let act = CarAction {
            throttle: 1.0,
            brake: 0.0,
            steer: 0.0,
            drs_request: true,
        };
        for _ in 0..(240 * 14) {
            no_drs.step_substep(
                act,
                1.0 / 240.0,
                SurfaceZone::RubberedLine,
                0.0,
                1.0,
                24.0,
                38.0,
            );
            with_drs.step_substep(
                act,
                1.0 / 240.0,
                SurfaceZone::RubberedLine,
                0.0,
                1.0,
                24.0,
                38.0,
            );
        }
        assert!(no_drs.speed_mps > 85.0);
        assert!(with_drs.speed_mps > no_drs.speed_mps + 4.0);
        assert!(with_drs.fuel_kg < DEFAULT_FUEL_KG);
    }

    #[test]
    fn heavy_braking_lockup_heats_and_wears_tyres() {
        let mut lockup_car =
            VehicleState::new([0.0, 0.0], 0.0, TyreCompound::Soft, DEFAULT_FUEL_KG);
        let mut threshold_car =
            VehicleState::new([0.0, 0.0], 0.0, TyreCompound::Soft, DEFAULT_FUEL_KG);
        lockup_car.vel = [85.0, 0.0];
        threshold_car.vel = [85.0, 0.0];
        lockup_car.speed_mps = 85.0;
        threshold_car.speed_mps = 85.0;

        let mut max_lock = 0.0_f32;
        for _ in 0..180 {
            let m = lockup_car.step_substep(
                CarAction {
                    throttle: 0.0,
                    brake: 1.0,
                    steer: 0.0,
                    drs_request: false,
                },
                1.0 / 240.0,
                SurfaceZone::CleanAsphalt,
                0.7,
                0.0,
                22.0,
                28.0,
            );
            max_lock = max_lock.max(m.lockup_intensity);
            threshold_car.step_substep(
                CarAction {
                    throttle: 0.0,
                    brake: 0.35,
                    steer: 0.0,
                    drs_request: false,
                },
                1.0 / 240.0,
                SurfaceZone::CleanAsphalt,
                0.7,
                0.0,
                22.0,
                28.0,
            );
        }
        assert!(max_lock > 0.1);
        assert!(lockup_car.tyres.wear > threshold_car.tyres.wear);
        assert!(lockup_car.tyres.temp_c > threshold_car.tyres.temp_c);
    }
}
