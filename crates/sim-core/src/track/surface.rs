use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SurfaceZone {
    CleanAsphalt,
    RubberedLine,
    WetLine,
    Kerb,
    Grass,
    GravelTrap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrackSide {
    Left,
    Right,
    Both,
}

impl SurfaceZone {
    pub fn base_grip_multiplier(self) -> f32 {
        match self {
            Self::RubberedLine => 1.06,
            Self::CleanAsphalt => 1.00,
            Self::WetLine => 0.88,
            Self::Kerb => 0.85,
            Self::Grass => 0.42,
            Self::GravelTrap => 0.35,
        }
    }

    pub fn effective_grip_multiplier(self, track_wetness: f32, drying_line_dryness: f32) -> f32 {
        let w = track_wetness.clamp(0.0, 1.0);
        let dry_line = drying_line_dryness.clamp(0.0, 1.0);
        match self {
            Self::RubberedLine => {
                // Laid rubber increases dry grip, but seals aggregate pores and turns slicker in standing water.
                let effective_wet = (w * (1.0 - 0.65 * dry_line)).clamp(0.0, 1.0);
                let dry_grip = 1.06;
                let wet_grip = 0.72;
                dry_grip + (wet_grip - dry_grip) * effective_wet
            }
            Self::CleanAsphalt => {
                let dry_grip = 1.00;
                let wet_grip = 0.82;
                dry_grip + (wet_grip - dry_grip) * w
            }
            Self::WetLine => {
                let dry_grip = 0.94;
                let wet_grip = 0.88;
                dry_grip + (wet_grip - dry_grip) * w
            }
            Self::Kerb => {
                let dry_grip = 0.85;
                let wet_grip = 0.62;
                dry_grip + (wet_grip - dry_grip) * w
            }
            Self::Grass => {
                let dry_grip = 0.42;
                let wet_grip = 0.28;
                dry_grip + (wet_grip - dry_grip) * w
            }
            Self::GravelTrap => {
                let dry_grip = 0.35;
                let wet_grip = 0.27;
                dry_grip + (wet_grip - dry_grip) * w
            }
        }
    }

    pub fn rolling_resistance_coeff(self) -> f32 {
        match self {
            Self::RubberedLine => 0.014,
            Self::CleanAsphalt => 0.015,
            Self::WetLine => 0.018,
            Self::Kerb => 0.028,
            Self::Grass => 0.12,
            Self::GravelTrap => 0.45,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dry_vs_wet_surface_ordering() {
        assert!(
            SurfaceZone::RubberedLine.base_grip_multiplier()
                > SurfaceZone::CleanAsphalt.base_grip_multiplier()
        );
        assert!(
            SurfaceZone::CleanAsphalt.base_grip_multiplier()
                > SurfaceZone::Kerb.base_grip_multiplier()
        );
        assert!(
            SurfaceZone::Kerb.base_grip_multiplier() > SurfaceZone::Grass.base_grip_multiplier()
        );
        assert!(
            SurfaceZone::GravelTrap.rolling_resistance_coeff()
                > SurfaceZone::Grass.rolling_resistance_coeff()
        );

        let wet_rubber = SurfaceZone::RubberedLine.effective_grip_multiplier(0.9, 0.0);
        let wet_clean = SurfaceZone::CleanAsphalt.effective_grip_multiplier(0.9, 0.0);
        assert!(wet_rubber < wet_clean);

        let drying_rubber = SurfaceZone::RubberedLine.effective_grip_multiplier(0.6, 0.9);
        assert!(drying_rubber > SurfaceZone::RubberedLine.effective_grip_multiplier(0.6, 0.0));
    }
}
