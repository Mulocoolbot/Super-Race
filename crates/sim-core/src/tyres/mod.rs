use serde::{Deserialize, Serialize};

pub const BASE_WEAR_PER_M: f32 = 5.0e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TyreCompound {
    Soft,
    Medium,
    Hard,
    Intermediate,
    FullWet,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TyreSpec {
    pub peak_grip: f32,
    pub wear_rate_per_m: f32,
    pub cliff_wear_threshold: f32,
    pub optimal_temp_min_c: f32,
    pub optimal_temp_max_c: f32,
    pub dry_overheat_factor: f32,
    pub optimal_wetness_min: f32,
    pub optimal_wetness_max: f32,
}

impl TyreCompound {
    pub fn spec(self) -> TyreSpec {
        match self {
            Self::Soft => TyreSpec {
                peak_grip: 1.00,
                wear_rate_per_m: BASE_WEAR_PER_M * 1.45,
                cliff_wear_threshold: 0.70,
                optimal_temp_min_c: 90.0,
                optimal_temp_max_c: 115.0,
                dry_overheat_factor: 1.0,
                optimal_wetness_min: 0.0,
                optimal_wetness_max: 0.12,
            },
            Self::Medium => TyreSpec {
                peak_grip: 0.94,
                wear_rate_per_m: BASE_WEAR_PER_M * 1.00,
                cliff_wear_threshold: 0.75,
                optimal_temp_min_c: 95.0,
                optimal_temp_max_c: 120.0,
                dry_overheat_factor: 1.0,
                optimal_wetness_min: 0.0,
                optimal_wetness_max: 0.15,
            },
            Self::Hard => TyreSpec {
                peak_grip: 0.88,
                wear_rate_per_m: BASE_WEAR_PER_M * 0.68,
                cliff_wear_threshold: 0.80,
                optimal_temp_min_c: 100.0,
                optimal_temp_max_c: 130.0,
                dry_overheat_factor: 1.0,
                optimal_wetness_min: 0.0,
                optimal_wetness_max: 0.18,
            },
            Self::Intermediate => TyreSpec {
                peak_grip: 0.82,
                wear_rate_per_m: BASE_WEAR_PER_M * 1.15,
                cliff_wear_threshold: 0.72,
                optimal_temp_min_c: 65.0,
                optimal_temp_max_c: 95.0,
                dry_overheat_factor: 1.60,
                optimal_wetness_min: 0.15,
                optimal_wetness_max: 0.65,
            },
            Self::FullWet => TyreSpec {
                peak_grip: 0.74,
                wear_rate_per_m: BASE_WEAR_PER_M * 1.30,
                cliff_wear_threshold: 0.68,
                optimal_temp_min_c: 50.0,
                optimal_temp_max_c: 80.0,
                dry_overheat_factor: 2.20,
                optimal_wetness_min: 0.50,
                optimal_wetness_max: 1.00,
            },
        }
    }

    pub fn is_dry_slick(self) -> bool {
        matches!(self, Self::Soft | Self::Medium | Self::Hard)
    }

    pub fn is_wet(self) -> bool {
        !self.is_dry_slick()
    }

    pub fn optimal_temp_midpoint_c(self) -> f32 {
        let s = self.spec();
        0.5 * (s.optimal_temp_min_c + s.optimal_temp_max_c)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TyreState {
    pub compound: TyreCompound,
    /// Accumulated wear in `0.0` (fresh) ..= `1.0` (fully depleted).
    pub wear: f32,
    pub temp_c: f32,
}

impl TyreState {
    pub fn new(compound: TyreCompound, initial_temp_c: f32) -> Self {
        Self {
            compound,
            wear: 0.0,
            temp_c: initial_temp_c.clamp(10.0, 180.0),
        }
    }

    /// Remaining tyre life in `1.0` (fresh) ..= `0.0` (worn out) for `CarTelemetry::tyre_wear`.
    pub fn remaining_life(&self) -> f32 {
        (1.0 - self.wear).clamp(0.0, 1.0)
    }

    pub fn effective_grip(&self, track_wetness: f32, speed_mps: f32) -> f32 {
        let spec = self.compound.spec();
        let w = if track_wetness.is_finite() {
            track_wetness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let speed = if speed_mps.is_finite() {
            speed_mps.max(0.0)
        } else {
            0.0
        };

        let base_grip = self.compound_wetness_grip(w, speed);
        let temp_factor = self.temperature_grip_factor(&spec);
        let wear_factor = self.wear_grip_factor(&spec);

        (base_grip * temp_factor * wear_factor).clamp(0.08, 1.15)
    }

    fn compound_wetness_grip(&self, wetness: f32, speed_mps: f32) -> f32 {
        let spec = self.compound.spec();
        match self.compound {
            TyreCompound::Soft | TyreCompound::Medium | TyreCompound::Hard => {
                // Slick tyres lose mechanical contact rapidly above 0.35 wetness due to hydrodynamic aquaplaning.
                let damp_loss = (wetness / 0.35).min(1.0) * 0.24;
                let mut grip = spec.peak_grip * (1.0 - damp_loss);
                if wetness > 0.35 {
                    let excess_w = ((wetness - 0.35) / 0.65).clamp(0.0, 1.0);
                    let speed_factor = ((speed_mps - 15.0) / 55.0).clamp(0.25, 1.35);
                    let aqua_penalty = (excess_w * 0.72 * speed_factor).clamp(0.0, 0.80);
                    grip *= 1.0 - aqua_penalty;
                }
                grip
            }
            TyreCompound::Intermediate => {
                if wetness < 0.15 {
                    let dry_ratio = wetness / 0.15;
                    spec.peak_grip * (0.96 + 0.08 * dry_ratio)
                } else if wetness <= 0.65 {
                    0.86
                } else {
                    let excess_w = (wetness - 0.65) / 0.35;
                    let speed_factor = ((speed_mps - 25.0) / 60.0).clamp(0.2, 1.2);
                    (0.86 * (1.0 - 0.36 * excess_w * speed_factor)).max(0.40)
                }
            }
            TyreCompound::FullWet => {
                if wetness < 0.50 {
                    let wet_ratio = wetness / 0.50;
                    spec.peak_grip + (0.80 - spec.peak_grip) * wet_ratio
                } else {
                    0.80
                }
            }
        }
    }

    fn temperature_grip_factor(&self, spec: &TyreSpec) -> f32 {
        if self.temp_c < spec.optimal_temp_min_c {
            let deficit = (spec.optimal_temp_min_c - self.temp_c).min(70.0);
            (1.0 - 0.0045 * deficit).max(0.68)
        } else if self.temp_c > spec.optimal_temp_max_c {
            let excess = (self.temp_c - spec.optimal_temp_max_c).min(80.0);
            (1.0 - 0.0055 * excess).max(0.60)
        } else {
            1.0
        }
    }

    fn wear_grip_factor(&self, spec: &TyreSpec) -> f32 {
        let wear = self.wear.clamp(0.0, 1.0);
        let cliff = spec.cliff_wear_threshold;
        if wear <= cliff {
            let ratio = wear / cliff.max(1e-3);
            1.0 - 0.14 * ratio
        } else {
            let post_cliff = (wear - cliff) / (1.0 - cliff).max(1e-3);
            (0.86 - 0.46 * post_cliff.powf(1.35)).max(0.35)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        dt: f32,
        distance_m: f32,
        lateral_load_n: f32,
        slip_ratio: f32,
        lockup: f32,
        speed_mps: f32,
        ambient_temp_c: f32,
        track_temp_c: f32,
        track_wetness: f32,
    ) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let spec = self.compound.spec();
        let finite_or = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let w = finite_or(track_wetness, 0.0).clamp(0.0, 1.0);
        let slip = finite_or(slip_ratio, 0.0).clamp(0.0, 4.0);
        let lock = finite_or(lockup, 0.0).clamp(0.0, 1.0);
        let dist = finite_or(distance_m, 0.0).max(0.0);
        let speed = finite_or(speed_mps, 0.0).max(0.0);
        let lat_kn = (finite_or(lateral_load_n, 0.0).abs() * 0.001).min(45.0);
        let ambient_temp_c = finite_or(ambient_temp_c, 22.0).clamp(-40.0, 70.0);
        let track_temp_c = finite_or(track_temp_c, 32.0).clamp(-40.0, 90.0);

        let mut heat_rate_c_per_s = 0.08 * lat_kn + 2.8 * slip + 14.0 * lock + 0.025 * speed;

        let is_wet_tyre_on_dry = self.compound.is_wet() && w < 0.15;
        if is_wet_tyre_on_dry {
            let dryness = (0.15 - w) / 0.15;
            heat_rate_c_per_s *= 1.0 + (spec.dry_overheat_factor - 0.6) * dryness;
            heat_rate_c_per_s += 3.2 * (spec.dry_overheat_factor - 1.0) * dryness;
        }

        let target_base = 0.45 * ambient_temp_c + 0.55 * track_temp_c;
        let air_cool_coeff = 0.018 + 0.0012 * speed;
        let water_cool_coeff = 0.055 * w * (0.4 + 0.02 * speed);
        let cool_rate_c_per_s = (self.temp_c - target_base) * (air_cool_coeff + water_cool_coeff);

        self.temp_c =
            (self.temp_c + (heat_rate_c_per_s - cool_rate_c_per_s) * dt).clamp(10.0, 190.0);

        let overheat_excess = (self.temp_c - spec.optimal_temp_max_c).max(0.0);
        let overheat_mult = 1.0 + 0.025 * overheat_excess;
        let slip_mult = 1.0 + 1.8 * slip;
        let lock_mult = 1.0 + 6.5 * lock;
        let dry_wet_mult = if is_wet_tyre_on_dry {
            let dryness = (0.15 - w) / 0.15;
            1.0 + (spec.dry_overheat_factor - 1.0) * (0.8 + 1.2 * dryness)
        } else {
            1.0
        };

        let wear_delta =
            dist * spec.wear_rate_per_m * overheat_mult * slip_mult * lock_mult * dry_wet_mult
                + lock * 0.0018 * dt;
        self.wear = (self.wear + wear_delta.max(0.0)).clamp(0.0, 1.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dry_peak_grip_ordering_matches_spec() {
        let s = TyreState::new(TyreCompound::Soft, 102.0).effective_grip(0.0, 50.0);
        let m = TyreState::new(TyreCompound::Medium, 108.0).effective_grip(0.0, 50.0);
        let h = TyreState::new(TyreCompound::Hard, 115.0).effective_grip(0.0, 50.0);
        let i = TyreState::new(TyreCompound::Intermediate, 80.0).effective_grip(0.0, 50.0);
        let w = TyreState::new(TyreCompound::FullWet, 65.0).effective_grip(0.0, 50.0);

        assert!(s > m);
        assert!(m > h);
        assert!(h > i);
        assert!(i > w);
    }

    #[test]
    fn tyre_cliff_causes_steep_grip_drop() {
        let mut tyre = TyreState::new(TyreCompound::Soft, 100.0);
        tyre.wear = 0.0;
        let fresh = tyre.effective_grip(0.0, 50.0);
        tyre.wear = 0.68;
        let pre_cliff = tyre.effective_grip(0.0, 50.0);
        tyre.wear = 0.95;
        let post_cliff = tyre.effective_grip(0.0, 50.0);

        assert!(fresh - pre_cliff < pre_cliff - post_cliff);
        assert!(post_cliff < fresh * 0.55);
    }

    #[test]
    fn slick_aquaplaning_and_wet_dry_overheat() {
        let slick_dry = TyreState::new(TyreCompound::Soft, 102.0).effective_grip(0.0, 80.0);
        let slick_wet = TyreState::new(TyreCompound::Soft, 102.0).effective_grip(0.85, 80.0);
        let full_wet = TyreState::new(TyreCompound::FullWet, 65.0).effective_grip(0.85, 80.0);

        assert!(slick_wet < slick_dry * 0.35);
        assert!(full_wet > slick_wet);

        let mut wet_on_dry = TyreState::new(TyreCompound::FullWet, 65.0);
        let mut slick_on_dry = TyreState::new(TyreCompound::Hard, 105.0);
        for _ in 0..600 {
            wet_on_dry.update(1.0 / 60.0, 1.2, 8000.0, 0.08, 0.0, 72.0, 24.0, 38.0, 0.0);
            slick_on_dry.update(1.0 / 60.0, 1.2, 8000.0, 0.08, 0.0, 72.0, 24.0, 38.0, 0.0);
        }
        assert!(wet_on_dry.temp_c > 100.0);
        assert!(wet_on_dry.wear > slick_on_dry.wear * 2.5);
    }

    #[test]
    fn all_five_compounds_degrade_and_hit_tyre_cliff() {
        let compounds = [
            TyreCompound::Soft,
            TyreCompound::Medium,
            TyreCompound::Hard,
            TyreCompound::Intermediate,
            TyreCompound::FullWet,
        ];
        for compound in compounds {
            let spec = compound.spec();
            let opt_temp = compound.optimal_temp_midpoint_c();
            let mut tyre = TyreState::new(compound, opt_temp);
            let wet = match compound {
                TyreCompound::Intermediate => 0.35,
                TyreCompound::FullWet => 0.80,
                _ => 0.0,
            };

            let fresh_grip = tyre.effective_grip(wet, 55.0);
            tyre.wear = (spec.cliff_wear_threshold - 0.05).clamp(0.0, 1.0);
            let pre_cliff_grip = tyre.effective_grip(wet, 55.0);
            tyre.wear = 0.96;
            let post_cliff_grip = tyre.effective_grip(wet, 55.0);

            assert!(fresh_grip > pre_cliff_grip);
            assert!(
                pre_cliff_grip - post_cliff_grip > fresh_grip - pre_cliff_grip,
                "{compound:?} did not show a steeper post-cliff grip drop"
            );

            // Confirm natural wear accumulates over driving steps.
            let mut running = TyreState::new(compound, opt_temp);
            for _ in 0..300 {
                running.update(1.0 / 60.0, 1.1, 7000.0, 0.12, 0.0, 65.0, 22.0, 34.0, wet);
            }
            assert!(running.wear > 0.0 && running.wear < 1.0);
            assert!(running.temp_c.is_finite());
        }

        // Slick aquaplaning at track_wetness == 0.6 vs dry.
        let slick_dry = TyreState::new(TyreCompound::Medium, 108.0).effective_grip(0.0, 75.0);
        let slick_aqua = TyreState::new(TyreCompound::Medium, 108.0).effective_grip(0.6, 75.0);
        assert!(slick_aqua < slick_dry * 0.55);

        // FullWet rapid overheating at track_wetness == 0.0.
        let mut full_wet_dry = TyreState::new(TyreCompound::FullWet, 65.0);
        for _ in 0..600 {
            full_wet_dry.update(1.0 / 60.0, 1.2, 8000.0, 0.08, 0.0, 70.0, 24.0, 38.0, 0.0);
        }
        assert!(full_wet_dry.temp_c > 105.0);
    }
}
