use serde::{Deserialize, Serialize};

use crate::error::{SimError, SimResult};

pub const MIN_RAIN_EVENT_PROB_FLOOR: f32 = 0.02;
const PROB_SUM_TOLERANCE: f32 = 1e-3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ClimateZone {
    Desert,
    Mediterranean,
    Alpine,
    ForestValley,
    Tropical,
    SubtropicalCoastal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SessionTime {
    Afternoon,
    Twilight,
    Night,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClimateProfile {
    pub calendar_month: u8,
    pub season_round: u8,
    pub climate_zone: ClimateZone,
    pub session_time: SessionTime,
    pub full_race_laps: u16,
    pub ambient_temp_range_c: [f32; 2],
    pub solar_heating_delta_c: [f32; 2],
    pub prob_dry_stable: f32,
    pub prob_dry_to_wet: f32,
    pub prob_wet_to_dry: f32,
    pub prob_changeable: f32,
}

impl Default for ClimateProfile {
    fn default() -> Self {
        Self::monza_september()
    }
}

impl ClimateProfile {
    pub fn monza_september() -> Self {
        Self {
            calendar_month: 9,
            season_round: 16,
            climate_zone: ClimateZone::Mediterranean,
            session_time: SessionTime::Afternoon,
            full_race_laps: 53,
            ambient_temp_range_c: [22.0, 30.0],
            solar_heating_delta_c: [12.0, 20.0],
            prob_dry_stable: 0.82,
            prob_dry_to_wet: 0.08,
            prob_wet_to_dry: 0.05,
            prob_changeable: 0.05,
        }
    }

    pub fn validate_and_normalize(&mut self) -> SimResult<()> {
        if !(1..=12).contains(&self.calendar_month) {
            return Err(SimError::InvalidTrack(format!(
                "climate_profile.calendar_month {} must be in 1..=12",
                self.calendar_month
            )));
        }
        if self.season_round == 0 {
            return Err(SimError::InvalidTrack(
                "climate_profile.season_round must be >= 1".into(),
            ));
        }
        if self.full_race_laps == 0 {
            return Err(SimError::InvalidTrack(
                "climate_profile.full_race_laps must be >= 1".into(),
            ));
        }

        let [amb_lo, amb_hi] = self.ambient_temp_range_c;
        let [sol_lo, sol_hi] = self.solar_heating_delta_c;
        if !amb_lo.is_finite() || !amb_hi.is_finite() || !sol_lo.is_finite() || !sol_hi.is_finite()
        {
            return Err(SimError::InvalidTrack(
                "climate_profile temperatures must be finite".into(),
            ));
        }
        if amb_lo < -20.0 || amb_hi > 60.0 || amb_lo > amb_hi {
            return Err(SimError::InvalidTrack(format!(
                "invalid ambient_temp_range_c [{amb_lo}, {amb_hi}]"
            )));
        }
        if sol_lo < 0.0 || sol_hi > 40.0 || sol_lo > sol_hi {
            return Err(SimError::InvalidTrack(format!(
                "invalid solar_heating_delta_c [{sol_lo}, {sol_hi}]"
            )));
        }

        let probs = [
            self.prob_dry_stable,
            self.prob_dry_to_wet,
            self.prob_wet_to_dry,
            self.prob_changeable,
        ];
        for p in probs {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(SimError::InvalidTrack(format!(
                    "climate_profile probability {p} must be finite within [0.0, 1.0]"
                )));
            }
        }

        let sum = self.prob_dry_stable
            + self.prob_dry_to_wet
            + self.prob_wet_to_dry
            + self.prob_changeable;
        if (sum - 1.0).abs() > PROB_SUM_TOLERANCE {
            return Err(SimError::InvalidTrack(format!(
                "climate_profile weather probabilities must sum to 1.0 (tol {PROB_SUM_TOLERANCE}), got {sum}"
            )));
        }

        self.prob_dry_stable /= sum;
        self.prob_dry_to_wet /= sum;
        self.prob_wet_to_dry /= sum;
        self.prob_changeable /= sum;

        let rain_total = self.prob_dry_to_wet + self.prob_wet_to_dry + self.prob_changeable;
        if rain_total + 1e-6 < MIN_RAIN_EVENT_PROB_FLOOR {
            if rain_total > 0.0 {
                let scale = MIN_RAIN_EVENT_PROB_FLOOR / rain_total;
                self.prob_dry_to_wet *= scale;
                self.prob_wet_to_dry *= scale;
                self.prob_changeable *= scale;
            } else {
                self.prob_dry_to_wet = 0.01;
                self.prob_wet_to_dry = 0.005;
                self.prob_changeable = 0.005;
            }
            self.prob_dry_stable = 1.0 - MIN_RAIN_EVENT_PROB_FLOOR;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monza_climate_profile_is_valid() {
        let mut p = ClimateProfile::monza_september();
        assert!(p.validate_and_normalize().is_ok());
        assert_eq!(p.calendar_month, 9);
        assert_eq!(p.full_race_laps, 53);
        let rain_total = p.prob_dry_to_wet + p.prob_wet_to_dry + p.prob_changeable;
        assert!((rain_total - 0.18).abs() < 1e-4);
    }

    #[test]
    fn rejects_invalid_month_sum_and_rain_floor() {
        let mut bad_month = ClimateProfile::monza_september();
        bad_month.calendar_month = 13;
        assert!(bad_month.validate_and_normalize().is_err());

        let mut bad_sum = ClimateProfile::monza_september();
        bad_sum.prob_dry_stable = 0.90;
        assert!(bad_sum.validate_and_normalize().is_err());

        let mut desert = ClimateProfile {
            prob_dry_stable: 1.0,
            prob_dry_to_wet: 0.0,
            prob_wet_to_dry: 0.0,
            prob_changeable: 0.0,
            ..ClimateProfile::monza_september()
        };
        assert!(desert.validate_and_normalize().is_ok());
        let rain_total = desert.prob_dry_to_wet + desert.prob_wet_to_dry + desert.prob_changeable;
        assert!(rain_total + 1e-6 >= MIN_RAIN_EVENT_PROB_FLOOR);
        assert!((desert.prob_dry_stable + rain_total - 1.0).abs() < 1e-5);

        let mut low_rain = ClimateProfile {
            prob_dry_stable: 0.99,
            prob_dry_to_wet: 0.004,
            prob_wet_to_dry: 0.003,
            prob_changeable: 0.003,
            ..ClimateProfile::monza_september()
        };
        assert!(low_rain.validate_and_normalize().is_ok());
        let low_total =
            low_rain.prob_dry_to_wet + low_rain.prob_wet_to_dry + low_rain.prob_changeable;
        assert!((low_total - MIN_RAIN_EVENT_PROB_FLOOR).abs() < 1e-5);
        assert!((low_rain.prob_dry_stable + low_total - 1.0).abs() < 1e-5);
    }
}
