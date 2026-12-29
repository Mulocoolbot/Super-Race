use bevy::prelude::*;

/// Quintic smootherstep: zero first and second derivatives at endpoints (`0.0` and `1.0`).
pub fn quintic_smootherstep(t: f32) -> f32 {
    if !t.is_finite() {
        return if t.is_sign_positive() && t.is_infinite() {
            1.0
        } else {
            0.0
        };
    }
    let x = t.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

fn sanitize_pos(p: Vec3) -> Vec3 {
    if p.is_finite() {
        p
    } else {
        Vec3::ZERO
    }
}

fn sanitize_quat(q: Quat) -> Quat {
    if q.is_finite() && q.length_squared() > 1e-6 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

fn sanitize_fov(fov: f32) -> f32 {
    if fov.is_finite() {
        fov.clamp(18.0, 110.0)
    } else {
        60.0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LocalPoseTransition {
    pub active: bool,
    pub elapsed_sec: f32,
    pub duration_sec: f32,
    pub from_local_pos: Vec3,
    pub from_local_rot: Quat,
    pub from_fov_deg: f32,
    pub blend_u: f32,
}

impl Default for LocalPoseTransition {
    fn default() -> Self {
        Self {
            active: false,
            elapsed_sec: 0.0,
            duration_sec: 0.38,
            from_local_pos: Vec3::ZERO,
            from_local_rot: Quat::IDENTITY,
            from_fov_deg: 60.0,
            blend_u: 1.0,
        }
    }
}

impl LocalPoseTransition {
    /// Starts (or safely retriggers mid-flight) a local-space quintic smootherstep transition.
    pub fn start_from_current(
        &mut self,
        current_local_pos: Vec3,
        current_local_rot: Quat,
        current_fov_deg: f32,
        duration_sec: f32,
    ) {
        let dur = if duration_sec.is_finite() {
            duration_sec
        } else {
            0.0
        };
        self.active = dur > 0.001;
        self.elapsed_sec = 0.0;
        self.duration_sec = dur.max(0.001);
        self.from_local_pos = sanitize_pos(current_local_pos);
        self.from_local_rot = sanitize_quat(current_local_rot);
        self.from_fov_deg = sanitize_fov(current_fov_deg);
        self.blend_u = if self.active { 0.0 } else { 1.0 };
    }

    pub fn cancel_hard_cut(&mut self) {
        self.active = false;
        self.blend_u = 1.0;
    }

    pub fn step(
        &mut self,
        dt: f32,
        target_pos: Vec3,
        target_rot: Quat,
        target_fov: f32,
    ) -> (Vec3, Quat, f32) {
        let tp = sanitize_pos(target_pos);
        let tr = sanitize_quat(target_rot);
        let tf = sanitize_fov(target_fov);
        if !self.active {
            self.blend_u = 1.0;
            return (tp, tr, tf);
        }
        // Non-negative bounded step; `t` is clamped to [0.0, 1.0] so transitions never overshoot.
        let h = if dt.is_finite() {
            dt.clamp(0.0, 0.5)
        } else {
            0.0
        };
        self.elapsed_sec += h;
        let t = (self.elapsed_sec / self.duration_sec.max(0.001)).clamp(0.0, 1.0);
        let u = quintic_smootherstep(t);
        self.blend_u = u;
        if t >= 1.0 {
            self.active = false;
        }
        (
            sanitize_pos(self.from_local_pos.lerp(tp, u)),
            sanitize_quat(self.from_local_rot.slerp(tr, u)),
            sanitize_fov(self.from_fov_deg + (tf - self.from_fov_deg) * u),
        )
    }
}

/// 2nd-order critically damped spring-damper for 3-axis cockpit G-force head motion.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeadGForceSpring {
    pub offset: Vec3,
    pub velocity: Vec3,
}

impl HeadGForceSpring {
    pub const OMEGA_N: f32 = 14.0;
    pub const ZETA: f32 = 0.85;

    pub fn step(&mut self, target_offset: Vec3, dt: f32) -> Vec3 {
        if !self.offset.is_finite() {
            self.offset = Vec3::ZERO;
        }
        if !self.velocity.is_finite() {
            self.velocity = Vec3::ZERO;
        }
        let safe_target = Vec3::new(
            if target_offset.x.is_finite() {
                target_offset.x.clamp(-0.038, 0.038)
            } else {
                0.0
            },
            if target_offset.y.is_finite() {
                target_offset.y.clamp(-0.025, 0.025)
            } else {
                0.0
            },
            if target_offset.z.is_finite() {
                target_offset.z.clamp(-0.040, 0.025)
            } else {
                0.0
            },
        );
        let h = if dt.is_finite() {
            dt.clamp(0.0, 0.05)
        } else {
            0.0
        };
        let disp = self.offset - safe_target;
        let accel = -2.0 * Self::ZETA * Self::OMEGA_N * self.velocity
            - (Self::OMEGA_N * Self::OMEGA_N) * disp;
        self.velocity += accel * h;
        if !self.velocity.is_finite() {
            self.velocity = Vec3::ZERO;
        } else {
            self.velocity = self.velocity.clamp(Vec3::splat(-5.0), Vec3::splat(5.0));
        }
        self.offset += self.velocity * h;
        if !self.offset.is_finite() {
            self.offset = Vec3::ZERO;
        }
        // Hard anti-clip clamp matching cockpit interior envelope.
        self.offset.x = self.offset.x.clamp(-0.038, 0.038);
        self.offset.y = self.offset.y.clamp(-0.025, 0.025);
        self.offset.z = self.offset.z.clamp(-0.040, 0.025);
        self.offset
    }
}

/// Hysteresis for hiding `DRIVER_Head` in 1st-person cockpit (`>= 0.72` hidden, `<= 0.28` visible).
pub fn update_driver_head_hysteresis(currently_hidden: bool, cockpit_blend_u: f32) -> bool {
    if !cockpit_blend_u.is_finite() {
        return currently_hidden;
    }
    if cockpit_blend_u >= 0.72 {
        true
    } else if cockpit_blend_u <= 0.28 {
        false
    } else {
        currently_hidden
    }
}
