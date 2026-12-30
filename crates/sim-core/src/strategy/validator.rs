use serde::{Deserialize, Serialize};

use crate::strategy::pre_race::StintPlan;
use crate::tyres::TyreCompound;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StrategyValidationError {
    TwoDryCompoundsRequired,
    WetTyreOnDryTrack,
    DryTyreOnWetTrack,
    InvalidStopLap,
}

impl StrategyValidationError {
    pub const fn locale_key(self) -> &'static str {
        match self {
            Self::TwoDryCompoundsRequired => "strategy.invalid_two_dry_required",
            Self::WetTyreOnDryTrack => "strategy.invalid_wet_on_dry",
            Self::DryTyreOnWetTrack => "strategy.invalid_dry_on_wet",
            Self::InvalidStopLap => "strategy.invalid_two_dry_required",
        }
    }
}

#[inline]
pub const fn compound_dry_bit(compound: TyreCompound) -> u8 {
    match compound {
        TyreCompound::Soft => 1 << 0,
        TyreCompound::Medium => 1 << 1,
        TyreCompound::Hard => 1 << 2,
        TyreCompound::Intermediate | TyreCompound::FullWet => 0,
    }
}

#[inline]
pub const fn distinct_dry_count(used_dry_mask: u8) -> u32 {
    (used_dry_mask & 0b0000_0111).count_ones()
}

/// Guarantees F1 tyre compound legality (2 distinct dry compounds on dry races; waived on wet/Red Flag <75%).
pub struct LegalStrategyValidator;

impl LegalStrategyValidator {
    pub fn validate_pre_race(
        plan: &StintPlan,
        track_wetness: f32,
        total_laps: u16,
    ) -> Result<(), StrategyValidationError> {
        let stop_count = plan.stop_count as usize;
        if stop_count > plan.planned_stops.len() {
            return Err(StrategyValidationError::InvalidStopLap);
        }
        let mut prev_lap = 0_u16;
        for stop_opt in plan.planned_stops.iter().take(stop_count) {
            let Some(stop) = stop_opt else {
                return Err(StrategyValidationError::InvalidStopLap);
            };
            if stop.target_lap == 0 || stop.target_lap >= total_laps || stop.target_lap <= prev_lap
            {
                return Err(StrategyValidationError::InvalidStopLap);
            }
            prev_lap = stop.target_lap;
        }

        let is_wet = track_wetness >= 0.30;
        if is_wet {
            if plan.starting_tyre.is_dry_slick() {
                return Err(StrategyValidationError::DryTyreOnWetTrack);
            }
            return Ok(());
        }

        if plan.starting_tyre.is_wet() {
            return Err(StrategyValidationError::WetTyreOnDryTrack);
        }

        let mut dry_mask = compound_dry_bit(plan.starting_tyre);
        for stop in plan.planned_stops.iter().take(stop_count).flatten() {
            if stop.target_tyre.is_wet() {
                return Err(StrategyValidationError::WetTyreOnDryTrack);
            }
            dry_mask |= compound_dry_bit(stop.target_tyre);
        }
        if distinct_dry_count(dry_mask) < 2 {
            return Err(StrategyValidationError::TwoDryCompoundsRequired);
        }
        Ok(())
    }

    pub fn enforce_legal_next_compound(
        used_dry_mask: u8,
        current: TyreCompound,
        desired: TyreCompound,
        wet_or_red_flag_waived: bool,
    ) -> TyreCompound {
        if wet_or_red_flag_waived {
            return desired;
        }
        if desired.is_wet() {
            return desired;
        }
        let next_mask = used_dry_mask | compound_dry_bit(desired);
        if distinct_dry_count(next_mask) >= 2 {
            desired
        } else {
            // Switch to a different dry compound to satisfy the two-compound mandate.
            match current {
                TyreCompound::Soft => TyreCompound::Medium,
                TyreCompound::Medium => TyreCompound::Hard,
                TyreCompound::Hard => TyreCompound::Medium,
                TyreCompound::Intermediate | TyreCompound::FullWet => TyreCompound::Medium,
            }
        }
    }

    /// Forces a mandatory pit stop on lap `(total_laps - 1)` when fewer than 2 dry compounds were used.
    pub fn must_force_mandatory_pit(
        used_dry_mask: u8,
        current_lap: u16,
        total_laps: u16,
        wet_or_red_flag_waived: bool,
    ) -> bool {
        if wet_or_red_flag_waived || total_laps < 2 {
            return false;
        }
        distinct_dry_count(used_dry_mask) < 2 && current_lap >= total_laps.saturating_sub(1)
    }
}
