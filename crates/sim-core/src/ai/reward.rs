pub const REWARD_DT: f32 = 1.0 / 60.0;
pub const V_REF_MPS: f32 = 95.0;
pub const KAPPA_CORNER: f32 = 0.008;
pub const STALL_GRACE_TICKS: u32 = 180;
pub const STALL_TRUNCATE_TICKS: u32 = 180;
pub const F1_POINTS_TABLE: [f32; 10] = [25.0, 18.0, 15.0, 12.0, 10.0, 8.0, 6.0, 4.0, 2.0, 1.0];

#[derive(Debug, Clone, Copy, Default)]
pub struct RewardPrevState {
    pub steer: f32,
    pub tyre_wear: f32,
    pub rank: u8,
    pub episode_ticks: u32,
    pub consecutive_stall_ticks: u32,
    pub defensive_moves_window: u8,
    pub last_defensive_dir: i8,
    pub finished_bonus_awarded: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct RewardInput {
    pub stage: u8,
    pub style_vec: [f32; 5],
    pub delta_s_m: f32,
    pub heading_err_rad: f32,
    pub rho: f32,
    pub cut_violation: bool,
    pub wall_hit: bool,
    pub wall_impact_speed_mps: f32,
    pub throttle: f32,
    pub brake: f32,
    pub steer: f32,
    pub speed_mps: f32,
    pub slip_angle_rad: f32,
    pub tyre_wear: f32,
    pub tyre_temp_c: f32,
    pub tyre_opt_min_c: f32,
    pub tyre_opt_max_c: f32,
    pub lockup: f32,
    pub kappa_30m: f32,
    pub kappa_80m: f32,
    pub track_wetness: f32,
    pub is_slick: bool,
    pub on_kerb: bool,
    pub rank: u8,
    pub rival_ahead_dist_m: Option<f32>,
    pub rival_ahead_speed_mps: f32,
    pub rival_behind_dist_m: Option<f32>,
    pub inside_lane: bool,
    pub car_hit: bool,
    pub hit_teammate: bool,
    pub car_impact_rel_speed_mps: f32,
    pub min_rival_clearance_m: f32,
    pub race_finished: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RewardOutput {
    pub total: f32,
    pub r_stage1: f32,
    pub r_stage2: f32,
    pub r_stage3: f32,
    pub stall_truncated: bool,
}

#[inline]
pub fn f1_points_for_rank(rank: u8) -> f32 {
    if (1..=10).contains(&rank) {
        F1_POINTS_TABLE[(rank - 1) as usize]
    } else {
        0.0
    }
}

#[inline]
fn phi_rank(rank: u8) -> f32 {
    let r = rank.clamp(1, 20) as f32;
    (20.0 - r) / 19.0
}

pub fn compute_step_reward(inp: &RewardInput, prev: &mut RewardPrevState) -> RewardOutput {
    let stage = inp.stage.clamp(1, 3);
    let [z_agg, z_tyre, z_wet, z_brk, z_def] = if stage == 1 {
        [0.5, 0.5, 0.5, 0.5, 0.5]
    } else {
        inp.style_vec
    };

    let progress_norm = inp.delta_s_m / (V_REF_MPS * REWARD_DT);
    let cos_alpha = inp.heading_err_rad.cos().max(0.0);
    let rho = inp.rho.max(0.0);

    // Stage 1 — Solo Pace & Track Keeping
    let w_prog = if stage == 1 {
        1.0
    } else {
        (1.0 + 0.35 * z_agg - 0.15 * z_tyre).clamp(0.85, 1.35)
    };
    let prog_term = if rho <= 1.05 {
        w_prog * progress_norm * cos_alpha
    } else {
        0.0
    };
    let track_excess = (rho - 0.95).max(0.0);
    let track_term = -0.8 * track_excess * track_excess - if inp.cut_violation { 1.5 } else { 0.0 };
    let wall_term = if inp.wall_hit {
        -4.0 * (0.5 + inp.wall_impact_speed_mps.max(0.0) / V_REF_MPS)
    } else {
        0.0
    };
    let steer_delta = inp.steer - prev.steer;
    let smoothness_term = -0.05 * steer_delta * steer_delta - 0.10 * (inp.throttle * inp.brake);

    prev.episode_ticks = prev.episode_ticks.saturating_add(1);
    let mut stall_term = 0.0_f32;
    let mut stall_truncated = false;
    if prev.episode_ticks > STALL_GRACE_TICKS && inp.speed_mps < 5.0 {
        prev.consecutive_stall_ticks = prev.consecutive_stall_ticks.saturating_add(1);
        stall_term = -0.25;
        if prev.consecutive_stall_ticks >= STALL_TRUNCATE_TICKS {
            stall_truncated = true;
        }
    } else {
        prev.consecutive_stall_ticks = 0;
    }

    let r_stage1 = prog_term + track_term + wall_term + smoothness_term + stall_term;

    // Stage 2 — Thermal, Weather & style_vec Conditioning
    let mut r_stage2 = 0.0_f32;
    if stage >= 2 {
        let delta_wear = (inp.tyre_wear - prev.tyre_wear).max(0.0);
        let e_hot = ((inp.tyre_temp_c - inp.tyre_opt_max_c) / 25.0).max(0.0);
        let e_cold = ((inp.tyre_opt_min_c - inp.tyre_temp_c) / 25.0).max(0.0);
        let beta_abs = inp.slip_angle_rad.abs();
        let beta_excess_dry = (beta_abs - 0.10).max(0.0);

        let thermal_term = -(0.20 + 1.40 * z_tyre)
            * (35.0 * delta_wear + 0.45 * e_hot * e_hot + 0.30 * beta_excess_dry * beta_excess_dry)
            - if inp.speed_mps > 10.0 {
                0.12 * e_cold * e_cold
            } else {
                0.0
            };

        let mut braking_term = 0.0_f32;
        if inp.kappa_30m.abs() > KAPPA_CORNER {
            let lock_excess = (inp.lockup - 0.15).max(0.0);
            let corner_bonus = if inp.lockup <= 0.15 && rho <= 1.0 {
                0.25 * z_brk * progress_norm
            } else {
                0.0
            };
            let lock_pen = -(1.20 - 0.45 * z_brk) * lock_excess * lock_excess;
            braking_term = corner_bonus + lock_pen;
        }

        let mut wet_term = 0.0_f32;
        if inp.track_wetness > 0.10 {
            let w_track = inp.track_wetness.clamp(0.0, 1.0);
            let aqua = inp.is_slick && w_track > 0.35 && inp.speed_mps > 25.0;
            let wet_bonus = if rho <= 1.0 && !aqua {
                0.40 * z_wet * w_track * progress_norm
            } else {
                0.0
            };
            let beta_excess_wet = (beta_abs - 0.06).max(0.0);
            let wet_pen = -(0.50 + 1.00 * z_wet)
                * w_track
                * (0.60 * beta_excess_wet * beta_excess_wet
                    + if aqua { 1.20 } else { 0.0 }
                    + if inp.on_kerb { 0.35 } else { 0.0 });
            wet_term = wet_bonus + wet_pen;
        }

        r_stage2 = thermal_term + braking_term + wet_term;
    }

    // Stage 3 — 20-Car Multi-Agent Self-Play & League Pool
    let mut r_stage3 = 0.0_f32;
    if stage == 3 {
        let prev_rank = prev.rank.clamp(1, 20);
        let curr_rank = inp.rank.clamp(1, 20);
        let delta_phi = phi_rank(curr_rank) - phi_rank(prev_rank);
        let rank_term = if delta_phi > 0.0 {
            3.0 * delta_phi
        } else if delta_phi < 0.0 {
            // w_loss >= w_gain prevents overtake farming under gamma = 0.995.
            (3.0 + 1.8 * z_def) * delta_phi
        } else {
            0.0
        };

        let mut attack_term = 0.0_f32;
        if let Some(d_ahead) = inp.rival_ahead_dist_m {
            if (0.0..=25.0).contains(&d_ahead) && !inp.car_hit {
                let slipstream_bonus = 0.22 * z_agg * progress_norm;
                let closing_bonus = if inp.speed_mps > 0.65 * V_REF_MPS {
                    let closing =
                        ((inp.speed_mps - inp.rival_ahead_speed_mps) / 15.0).clamp(0.0, 1.0);
                    0.15 * z_agg * closing
                } else {
                    0.0
                };
                attack_term = slipstream_bonus + closing_bonus;
            }
        }

        let mut defense_term = 0.0_f32;
        let rival_behind_close = inp
            .rival_behind_dist_m
            .map(|d| (0.0..=20.0).contains(&d))
            .unwrap_or(false);
        if rival_behind_close && inp.kappa_80m.abs() > KAPPA_CORNER {
            if inp.inside_lane {
                defense_term += 0.18 * z_def * progress_norm;
            }
            let dir: i8 = if inp.steer > 0.25 {
                1
            } else if inp.steer < -0.25 {
                -1
            } else {
                0
            };
            if dir != 0 && prev.last_defensive_dir != 0 && dir != prev.last_defensive_dir {
                prev.defensive_moves_window = prev.defensive_moves_window.saturating_add(1);
            }
            if dir != 0 {
                prev.last_defensive_dir = dir;
            }
            if prev.defensive_moves_window >= 2 {
                defense_term -= 0.80;
            }
        } else {
            prev.defensive_moves_window = 0;
            prev.last_defensive_dir = 0;
        }

        let m_team = if inp.hit_teammate { 1.5 } else { 1.0 };
        let coll_term = if inp.car_hit {
            -5.0 * m_team * (0.5 + inp.car_impact_rel_speed_mps.max(0.0) / 30.0)
        } else {
            0.0
        };
        let proximity_excess = (1.0 - inp.min_rival_clearance_m.max(0.0) / 0.40).max(0.0);
        let prox_term = -0.15 * proximity_excess * proximity_excess;

        let finish_bonus = if inp.race_finished && !prev.finished_bonus_awarded {
            prev.finished_bonus_awarded = true;
            2.0 + 0.30 * f1_points_for_rank(curr_rank)
        } else {
            0.0
        };

        r_stage3 = rank_term + attack_term + defense_term + coll_term + prox_term + finish_bonus;
    }

    prev.steer = inp.steer;
    prev.tyre_wear = inp.tyre_wear;
    prev.rank = inp.rank.clamp(1, 20);

    let raw_total = r_stage1 + r_stage2 + r_stage3;
    let total = if raw_total.is_finite() {
        raw_total.clamp(-10.0, 10.0)
    } else {
        -10.0
    };

    RewardOutput {
        total,
        r_stage1,
        r_stage2,
        r_stage3,
        stall_truncated,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_input(stage: u8) -> RewardInput {
        RewardInput {
            stage,
            style_vec: [0.6, 0.5, 0.7, 0.5, 0.8],
            delta_s_m: 1.4,
            heading_err_rad: 0.0,
            rho: 0.2,
            cut_violation: false,
            wall_hit: false,
            wall_impact_speed_mps: 0.0,
            throttle: 1.0,
            brake: 0.0,
            steer: 0.0,
            speed_mps: 84.0,
            slip_angle_rad: 0.02,
            tyre_wear: 0.05,
            tyre_temp_c: 105.0,
            tyre_opt_min_c: 95.0,
            tyre_opt_max_c: 120.0,
            lockup: 0.0,
            kappa_30m: 0.0,
            kappa_80m: 0.0,
            track_wetness: 0.0,
            is_slick: true,
            on_kerb: false,
            rank: 10,
            rival_ahead_dist_m: None,
            rival_ahead_speed_mps: 0.0,
            rival_behind_dist_m: None,
            inside_lane: false,
            car_hit: false,
            hit_teammate: false,
            car_impact_rel_speed_mps: 0.0,
            min_rival_clearance_m: 5.0,
            race_finished: false,
        }
    }

    #[test]
    fn track_limit_cuts_progress_reward_and_clips_range() {
        let mut prev = RewardPrevState {
            rank: 10,
            tyre_wear: 0.05,
            ..Default::default()
        };
        let mut inp = base_input(1);
        inp.rho = 1.20;
        inp.cut_violation = true;
        let out = compute_step_reward(&inp, &mut prev);
        assert!(out.r_stage1 < -1.5);
        assert!((-10.0..=10.0).contains(&out.total));

        let mut extreme = base_input(3);
        extreme.wall_hit = true;
        extreme.wall_impact_speed_mps = 100.0;
        extreme.car_hit = true;
        extreme.hit_teammate = true;
        extreme.car_impact_rel_speed_mps = 60.0;
        let ext_out = compute_step_reward(&extreme, &mut prev);
        assert_eq!(ext_out.total, -10.0);
    }

    #[test]
    fn stall_penalizes_after_grace_and_truncates_at_180() {
        let mut prev = RewardPrevState {
            rank: 1,
            ..Default::default()
        };
        let mut inp = base_input(1);
        inp.speed_mps = 0.5;
        inp.delta_s_m = 0.0;

        for _ in 0..STALL_GRACE_TICKS {
            let out = compute_step_reward(&inp, &mut prev);
            assert!(!out.stall_truncated);
            assert!(out.r_stage1.abs() < 1e-6);
        }

        let mut last = compute_step_reward(&inp, &mut prev);
        assert!((last.r_stage1 - (-0.25)).abs() < 1e-5);
        for _ in 1..STALL_TRUNCATE_TICKS {
            last = compute_step_reward(&inp, &mut prev);
        }
        assert!(last.stall_truncated);
    }

    #[test]
    fn asymmetric_rank_shaping_prevents_overtake_farming() {
        let gamma = 0.995_f32;
        let mut prev = RewardPrevState {
            rank: 10,
            tyre_wear: 0.05,
            ..Default::default()
        };
        let mut inp_gain = base_input(3);
        inp_gain.delta_s_m = 0.0;
        inp_gain.rank = 9;
        let r_gain = compute_step_reward(&inp_gain, &mut prev).r_stage3;

        let mut inp_loss = base_input(3);
        inp_loss.delta_s_m = 0.0;
        inp_loss.rank = 10;
        let r_loss = compute_step_reward(&inp_loss, &mut prev).r_stage3;

        assert!(r_gain > 0.0);
        assert!(r_loss < 0.0);
        assert!(
            r_gain + gamma * r_loss < 0.0,
            "cycle gain+loss must be strictly negative: gain={r_gain}, loss={r_loss}"
        );
    }

    #[test]
    fn finish_bonus_uses_f1_points_once() {
        let mut prev = RewardPrevState {
            rank: 1,
            tyre_wear: 0.05,
            ..Default::default()
        };
        let mut inp = base_input(3);
        inp.delta_s_m = 0.0;
        inp.rank = 1;
        inp.race_finished = true;
        let first = compute_step_reward(&inp, &mut prev);
        let second = compute_step_reward(&inp, &mut prev);
        assert!((first.r_stage3 - (2.0 + 0.30 * 25.0)).abs() < 1e-4);
        assert!(second.r_stage3.abs() < 1e-5);
        assert_eq!(f1_points_for_rank(10), 1.0);
        assert_eq!(f1_points_for_rank(11), 0.0);
    }
}
