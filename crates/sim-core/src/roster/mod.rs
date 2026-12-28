use std::fs;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};

use crate::error::{SimError, SimResult};
use crate::telemetry::TCamColor;
use crate::{CARS_PER_TEAM, NUM_CARS, NUM_TEAMS};

pub const RETIRED_CAR_NUMBER: u8 = 17;
pub const MIN_CAR_NUMBER: u8 = 1;
pub const MAX_CAR_NUMBER: u8 = 99;
pub const MAX_DRIVER_NAME_LEN: usize = 48;
pub const MAX_TEAM_NAME_LEN: usize = 64;
pub const TCAM_PRIMARY_HEX: &str = "#111111";
pub const TCAM_SECONDARY_HEX: &str = "#E8FF00";

/// Six canonical driver personality archetypes defining the 5D `style_vec`:
/// `[aggression, tyre_care, wet_skill, late_brake, defence]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DriverArchetype {
    ApexQualifier,
    LateBraker,
    TyreWhisperer,
    RainMaster,
    IronDefender,
    SmoothAllRounder,
}

impl DriverArchetype {
    pub fn base_style_vec(self) -> [f32; 5] {
        match self {
            Self::ApexQualifier => [0.75, 0.45, 0.55, 0.70, 0.50],
            Self::LateBraker => [0.95, 0.30, 0.50, 0.95, 0.45],
            Self::TyreWhisperer => [0.45, 0.95, 0.60, 0.40, 0.55],
            Self::RainMaster => [0.65, 0.70, 0.95, 0.60, 0.60],
            Self::IronDefender => [0.60, 0.60, 0.55, 0.55, 0.95],
            Self::SmoothAllRounder => [0.60, 0.75, 0.70, 0.60, 0.65],
        }
    }

    /// Applies a deterministic per-car offset within `[-0.05, +0.05]` clamped to `[0.0, 1.0]`.
    pub fn style_vec_for_car(self, car_id: usize) -> [f32; 5] {
        let base = self.base_style_vec();
        std::array::from_fn(|dim| {
            let offset = deterministic_style_offset(car_id, dim);
            (base[dim] + offset).clamp(0.0, 1.0)
        })
    }
}

fn deterministic_style_offset(car_id: usize, dim: usize) -> f32 {
    let mut z = (car_id as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((dim as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(0x517C_C1B7_2722_0A95);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let unit = (z as f64) / (u64::MAX as f64);
    ((unit * 2.0 - 1.0) * 0.05) as f32
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TCamColors {
    pub primary_hex: String,
    pub secondary_hex: String,
}

impl Default for TCamColors {
    fn default() -> Self {
        Self {
            primary_hex: TCAM_PRIMARY_HEX.to_string(),
            secondary_hex: TCAM_SECONDARY_HEX.to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamLivery {
    pub primary_hex: String,
    pub secondary_hex: String,
    pub accent_hex: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamSpec {
    pub team_id: usize,
    pub name: String,
    pub code: String,
    pub country_code: String,
    pub livery: TeamLivery,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriverSpec {
    pub car_id: usize,
    pub team_id: usize,
    pub preferred_number: u8,
    pub name: String,
    pub short_code: String,
    pub country_code: String,
    pub archetype: DriverArchetype,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RosterData {
    #[serde(default)]
    pub tcam_colors: TCamColors,
    pub teams: Vec<TeamSpec>,
    pub drivers: Vec<DriverSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlayerCharacterOverride {
    pub archetype: DriverArchetype,
    pub name: String,
    pub country_code: String,
    pub preferred_number: u8,
    pub short_code: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedDriver {
    pub car_id: usize,
    pub team_id: usize,
    pub teammate_car_id: usize,
    pub car_number: u8,
    pub tcam_color: TCamColor,
    pub tcam_hex: String,
    pub name: String,
    pub short_code: String,
    pub country_code: String,
    pub archetype: DriverArchetype,
    pub base_style_vec: [f32; 5],
    pub is_player: bool,
}

#[derive(Debug, Clone)]
pub struct RosterManager {
    tcam_colors: TCamColors,
    teams: Vec<TeamSpec>,
    drivers: Vec<DriverSpec>,
}

impl RosterManager {
    pub fn from_data(mut data: RosterData) -> SimResult<Self> {
        validate_hex_color(&data.tcam_colors.primary_hex, "tcam_colors.primary_hex")?;
        validate_hex_color(&data.tcam_colors.secondary_hex, "tcam_colors.secondary_hex")?;

        if data.teams.len() != NUM_TEAMS {
            return Err(SimError::InvalidRoster(format!(
                "expected exactly {NUM_TEAMS} teams, got {}",
                data.teams.len()
            )));
        }
        if data.drivers.len() != NUM_CARS {
            return Err(SimError::InvalidRoster(format!(
                "expected exactly {NUM_CARS} drivers, got {}",
                data.drivers.len()
            )));
        }

        let mut seen_teams = [false; NUM_TEAMS];
        for team in &data.teams {
            if team.team_id >= NUM_TEAMS {
                return Err(SimError::InvalidRoster(format!(
                    "team_id {} out of range 0..{NUM_TEAMS}",
                    team.team_id
                )));
            }
            if seen_teams[team.team_id] {
                return Err(SimError::InvalidRoster(format!(
                    "duplicate team_id {}",
                    team.team_id
                )));
            }
            seen_teams[team.team_id] = true;

            validate_name(&team.name, MAX_TEAM_NAME_LEN, "team.name")?;
            validate_code3(&team.code, "team.code")?;
            validate_code3(&team.country_code, "team.country_code")?;
            validate_hex_color(&team.livery.primary_hex, "team.livery.primary_hex")?;
            validate_hex_color(&team.livery.secondary_hex, "team.livery.secondary_hex")?;
            validate_hex_color(&team.livery.accent_hex, "team.livery.accent_hex")?;
        }
        data.teams.sort_unstable_by_key(|t| t.team_id);

        let mut seen_cars = [false; NUM_CARS];
        for driver in &data.drivers {
            if driver.car_id >= NUM_CARS {
                return Err(SimError::InvalidRoster(format!(
                    "car_id {} out of range 0..{NUM_CARS}",
                    driver.car_id
                )));
            }
            if seen_cars[driver.car_id] {
                return Err(SimError::InvalidRoster(format!(
                    "duplicate car_id {}",
                    driver.car_id
                )));
            }
            seen_cars[driver.car_id] = true;

            let expected_team = driver.car_id / CARS_PER_TEAM;
            if driver.team_id != expected_team {
                return Err(SimError::InvalidRoster(format!(
                    "driver car_id {} must belong to team_id {expected_team}, got {}",
                    driver.car_id, driver.team_id
                )));
            }
            validate_car_number(driver.preferred_number)?;
            validate_name(&driver.name, MAX_DRIVER_NAME_LEN, "driver.name")?;
            validate_code3(&driver.short_code, "driver.short_code")?;
            validate_code3(&driver.country_code, "driver.country_code")?;
        }
        data.drivers.sort_unstable_by_key(|d| d.car_id);

        Ok(Self {
            tcam_colors: data.tcam_colors,
            teams: data.teams,
            drivers: data.drivers,
        })
    }

    pub fn default_f1_roster() -> Self {
        let team_rows: [(usize, &str, &str, &str, &str, &str, &str); NUM_TEAMS] = [
            (
                0,
                "Scuderia Valenti",
                "VAL",
                "ITA",
                "#D91E2A",
                "#141416",
                "#D4AF37",
            ),
            (
                1,
                "Nordstern Racing",
                "NOR",
                "GER",
                "#BFC5CC",
                "#121518",
                "#00D2BE",
            ),
            (
                2,
                "Apex Dynamics GP",
                "APX",
                "AUT",
                "#0B1B3D",
                "#1A2233",
                "#F5C400",
            ),
            (
                3,
                "Westbrook Motorsport",
                "WST",
                "GBR",
                "#FF6B00",
                "#1E1F22",
                "#F4F6F8",
            ),
            (
                4,
                "Kurogane Works F1",
                "KUR",
                "JPN",
                "#F5F5F0",
                "#2B2E34",
                "#E1251B",
            ),
            (
                5,
                "Veloce-Aurelia Racing",
                "VEL",
                "FRA",
                "#0057E7",
                "#1B2028",
                "#FF3B8D",
            ),
            (
                6,
                "Helvetia Motorsport",
                "HLV",
                "SUI",
                "#39FF14",
                "#101214",
                "#E2E6EA",
            ),
            (
                7,
                "Caledonia Grand Prix",
                "CAL",
                "GBR",
                "#00594C",
                "#181C1B",
                "#C8A96B",
            ),
            (
                8,
                "Pacifico Corsa",
                "PAC",
                "USA",
                "#2B6CB0",
                "#1C2536",
                "#FF5A36",
            ),
            (
                9,
                "Boreal Motorsport",
                "BOR",
                "FIN",
                "#00A8E8",
                "#162044",
                "#F0F4F8",
            ),
        ];

        let driver_rows: [(usize, usize, u8, &str, &str, &str, DriverArchetype); NUM_CARS] = [
            (
                0,
                0,
                12,
                "Lorenzo Moretti",
                "MOR",
                "ITA",
                DriverArchetype::ApexQualifier,
            ),
            (
                1,
                0,
                48,
                "Matteo Bellini",
                "BEL",
                "ITA",
                DriverArchetype::SmoothAllRounder,
            ),
            (
                2,
                1,
                7,
                "Lukas Weber",
                "WEB",
                "GER",
                DriverArchetype::TyreWhisperer,
            ),
            (
                3,
                1,
                64,
                "Oliver Vance",
                "VAN",
                "GBR",
                DriverArchetype::ApexQualifier,
            ),
            (
                4,
                2,
                1,
                "Bram van Dijk",
                "VDJ",
                "NED",
                DriverArchetype::RainMaster,
            ),
            (
                5,
                2,
                25,
                "Diego Salazar",
                "SAL",
                "MEX",
                DriverArchetype::IronDefender,
            ),
            (
                6,
                3,
                5,
                "Callum Brooks",
                "BRK",
                "GBR",
                DriverArchetype::LateBraker,
            ),
            (
                7,
                3,
                79,
                "Liam Mercer",
                "MER",
                "AUS",
                DriverArchetype::SmoothAllRounder,
            ),
            (
                8,
                4,
                21,
                "Renji Takahashi",
                "TAK",
                "JPN",
                DriverArchetype::LateBraker,
            ),
            (
                9,
                4,
                86,
                "Arya Pratama",
                "PRA",
                "IDN",
                DriverArchetype::RainMaster,
            ),
            (
                10,
                5,
                9,
                "Julien Laurent",
                "LAU",
                "FRA",
                DriverArchetype::IronDefender,
            ),
            (
                11,
                5,
                37,
                "Theo Marchand",
                "MAR",
                "FRA",
                DriverArchetype::LateBraker,
            ),
            (
                12,
                6,
                28,
                "Fabian Keller",
                "KEL",
                "SUI",
                DriverArchetype::TyreWhisperer,
            ),
            (
                13,
                6,
                42,
                "Rafael Mendes",
                "MEN",
                "BRA",
                DriverArchetype::ApexQualifier,
            ),
            (
                14,
                7,
                15,
                "Javier Navarro",
                "NAV",
                "ESP",
                DriverArchetype::IronDefender,
            ),
            (
                15,
                7,
                52,
                "Noah Tremblay",
                "TRE",
                "CAN",
                DriverArchetype::SmoothAllRounder,
            ),
            (
                16,
                8,
                19,
                "Ethan Carter",
                "CAR",
                "USA",
                DriverArchetype::LateBraker,
            ),
            (
                17,
                8,
                33,
                "Narong Chaiyaporn",
                "CHA",
                "THA",
                DriverArchetype::TyreWhisperer,
            ),
            (
                18,
                9,
                71,
                "Mikko Korhonen",
                "KOR",
                "FIN",
                DriverArchetype::RainMaster,
            ),
            (
                19,
                9,
                94,
                "Emil Lindholm",
                "LIN",
                "DEN",
                DriverArchetype::IronDefender,
            ),
        ];

        let teams = team_rows
            .into_iter()
            .map(|(team_id, name, code, country_code, p, s, a)| TeamSpec {
                team_id,
                name: name.to_string(),
                code: code.to_string(),
                country_code: country_code.to_string(),
                livery: TeamLivery {
                    primary_hex: p.to_string(),
                    secondary_hex: s.to_string(),
                    accent_hex: a.to_string(),
                },
            })
            .collect();

        let drivers = driver_rows
            .into_iter()
            .map(
                |(car_id, team_id, preferred_number, name, short_code, country_code, archetype)| {
                    DriverSpec {
                        car_id,
                        team_id,
                        preferred_number,
                        name: name.to_string(),
                        short_code: short_code.to_string(),
                        country_code: country_code.to_string(),
                        archetype,
                    }
                },
            )
            .collect();

        Self {
            tcam_colors: TCamColors::default(),
            teams,
            drivers,
        }
    }

    pub fn tcam_colors(&self) -> &TCamColors {
        &self.tcam_colors
    }

    pub fn teams(&self) -> &[TeamSpec] {
        &self.teams
    }

    pub fn drivers(&self) -> &[DriverSpec] {
        &self.drivers
    }

    pub fn resolve_grid(
        &self,
        player_car_id: Option<usize>,
        override_opt: Option<&PlayerCharacterOverride>,
    ) -> SimResult<[ResolvedDriver; NUM_CARS]> {
        if let Some(pid) = player_car_id {
            if pid >= NUM_CARS {
                return Err(SimError::InvalidCarIndex(pid));
            }
        }
        if override_opt.is_some() && player_car_id.is_none() {
            return Err(SimError::InvalidRoster(
                "player_car_id must be Some when PlayerCharacterOverride is supplied".into(),
            ));
        }

        if let Some(ov) = override_opt {
            validate_car_number(ov.preferred_number)?;
            validate_name(&ov.name, MAX_DRIVER_NAME_LEN, "override.name")?;
            validate_code3(&ov.short_code, "override.short_code")?;
            validate_code3(&ov.country_code, "override.country_code")?;
        }

        let mut used = [false; 100];
        used[0] = true;
        used[RETIRED_CAR_NUMBER as usize] = true;

        let mut assigned_numbers = [0_u8; NUM_CARS];

        if let Some(pid) = player_car_id {
            let player_num = override_opt
                .map(|ov| ov.preferred_number)
                .unwrap_or(self.drivers[pid].preferred_number);
            assigned_numbers[pid] = player_num;
            used[player_num as usize] = true;
        }

        for car_id in 0..NUM_CARS {
            if Some(car_id) == player_car_id {
                continue;
            }
            let pref = self.drivers[car_id].preferred_number;
            if !used[pref as usize] {
                assigned_numbers[car_id] = pref;
                used[pref as usize] = true;
            } else {
                let mut fallback = None;
                for candidate in 2..=MAX_CAR_NUMBER {
                    if candidate == RETIRED_CAR_NUMBER {
                        continue;
                    }
                    if !used[candidate as usize] {
                        fallback = Some(candidate);
                        break;
                    }
                }
                let chosen = fallback.ok_or_else(|| {
                    SimError::InvalidRoster("exhausted unique car number pool".into())
                })?;
                assigned_numbers[car_id] = chosen;
                used[chosen as usize] = true;
            }
        }

        let grid = std::array::from_fn(|car_id| {
            let base = &self.drivers[car_id];
            let team_id = car_id / CARS_PER_TEAM;
            let slot_in_team = car_id % CARS_PER_TEAM;
            let teammate_car_id = team_id * CARS_PER_TEAM + (1 - slot_in_team);
            let (tcam_color, tcam_hex) = if slot_in_team == 0 {
                (TCamColor::Primary, self.tcam_colors.primary_hex.clone())
            } else {
                (TCamColor::Secondary, self.tcam_colors.secondary_hex.clone())
            };
            let is_player = Some(car_id) == player_car_id;

            let (name, short_code, country_code, archetype) = if is_player {
                if let Some(ov) = override_opt {
                    (
                        ov.name.trim().to_string(),
                        ov.short_code.clone(),
                        ov.country_code.clone(),
                        ov.archetype,
                    )
                } else {
                    (
                        base.name.clone(),
                        base.short_code.clone(),
                        base.country_code.clone(),
                        base.archetype,
                    )
                }
            } else {
                (
                    base.name.clone(),
                    base.short_code.clone(),
                    base.country_code.clone(),
                    base.archetype,
                )
            };

            ResolvedDriver {
                car_id,
                team_id,
                teammate_car_id,
                car_number: assigned_numbers[car_id],
                tcam_color,
                tcam_hex,
                name,
                short_code,
                country_code,
                archetype,
                base_style_vec: archetype.style_vec_for_car(car_id),
                is_player,
            }
        });

        Ok(grid)
    }
}

pub fn load_roster_from_path(path: &Path) -> SimResult<RosterManager> {
    let raw = path.to_string_lossy();
    if raw.is_empty()
        || raw.contains('\0')
        || raw.contains("..")
        || path.components().any(|c| matches!(c, Component::ParentDir))
    {
        return Err(SimError::InvalidPath(format!(
            "invalid or unsafe roster path: {}",
            path.display()
        )));
    }
    let json = fs::read_to_string(path)?;
    load_roster_from_str(&json)
}

pub fn load_roster_from_str(json: &str) -> SimResult<RosterManager> {
    let data: RosterData = serde_json::from_str(json)?;
    RosterManager::from_data(data)
}

fn validate_car_number(number: u8) -> SimResult<()> {
    if !(MIN_CAR_NUMBER..=MAX_CAR_NUMBER).contains(&number) {
        return Err(SimError::InvalidRoster(format!(
            "car number {number} out of valid range {MIN_CAR_NUMBER}..={MAX_CAR_NUMBER}"
        )));
    }
    if number == RETIRED_CAR_NUMBER {
        return Err(SimError::InvalidRoster(format!(
            "car number {RETIRED_CAR_NUMBER} is retired and cannot be assigned"
        )));
    }
    Ok(())
}

fn validate_code3(code: &str, field: &str) -> SimResult<()> {
    let bytes = code.as_bytes();
    if bytes.len() != 3 || !bytes.iter().all(|b| b.is_ascii_uppercase()) {
        return Err(SimError::InvalidRoster(format!(
            "{field} '{code}' must be exactly 3 uppercase ASCII letters"
        )));
    }
    Ok(())
}

fn validate_name(name: &str, max_len: usize, field: &str) -> SimResult<()> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.chars().count() > max_len
        || trimmed.chars().any(|c| c.is_control())
    {
        return Err(SimError::InvalidRoster(format!(
            "{field} must be non-empty, contain no control characters, and be at most {max_len} characters"
        )));
    }
    Ok(())
}

fn validate_hex_color(hex: &str, field: &str) -> SimResult<()> {
    let bytes = hex.as_bytes();
    if bytes.len() != 7 || bytes[0] != b'#' || !bytes[1..].iter().all(|b| b.is_ascii_hexdigit()) {
        return Err(SimError::InvalidRoster(format!(
            "{field} '{hex}' must be a valid #RRGGBB hex color"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_roster_resolves_20_unique_drivers() {
        let roster = RosterManager::default_f1_roster();
        let grid = roster
            .resolve_grid(None, None)
            .expect("resolve default grid");
        let mut seen = [false; 100];
        for d in &grid {
            assert_ne!(d.car_number, RETIRED_CAR_NUMBER);
            assert!((1..=99).contains(&d.car_number));
            assert!(!seen[d.car_number as usize]);
            seen[d.car_number as usize] = true;
            assert!(d.base_style_vec.iter().all(|v| (0.0..=1.0).contains(v)));
            assert_eq!(grid[d.teammate_car_id].teammate_car_id, d.car_id);
        }
    }

    #[test]
    fn deterministic_style_vec_within_bounds() {
        let a = DriverArchetype::LateBraker.style_vec_for_car(6);
        let b = DriverArchetype::LateBraker.style_vec_for_car(6);
        assert_eq!(a, b);
        let base = DriverArchetype::LateBraker.base_style_vec();
        for i in 0..5 {
            assert!((a[i] - base[i]).abs() <= 0.05 + 1e-6);
            assert!((0.0..=1.0).contains(&a[i]));
        }
    }

    #[test]
    fn roster_asset_validates_10_teams_20_drivers_and_20_collision_cases() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates dir")
            .parent()
            .expect("workspace root")
            .join("assets")
            .join("roster.json");
        let roster = load_roster_from_path(&path).expect("load assets/roster.json");
        assert_eq!(roster.teams().len(), NUM_TEAMS);
        assert_eq!(roster.drivers().len(), NUM_CARS);
        assert_eq!(roster.tcam_colors().primary_hex, TCAM_PRIMARY_HEX);
        assert_eq!(roster.tcam_colors().secondary_hex, TCAM_SECONDARY_HEX);

        // Verify all 6 archetype base vectors match specification.
        assert_eq!(
            DriverArchetype::ApexQualifier.base_style_vec(),
            [0.75, 0.45, 0.55, 0.70, 0.50]
        );
        assert_eq!(
            DriverArchetype::LateBraker.base_style_vec(),
            [0.95, 0.30, 0.50, 0.95, 0.45]
        );
        assert_eq!(
            DriverArchetype::TyreWhisperer.base_style_vec(),
            [0.45, 0.95, 0.60, 0.40, 0.55]
        );
        assert_eq!(
            DriverArchetype::RainMaster.base_style_vec(),
            [0.65, 0.70, 0.95, 0.60, 0.60]
        );
        assert_eq!(
            DriverArchetype::IronDefender.base_style_vec(),
            [0.60, 0.60, 0.55, 0.55, 0.95]
        );
        assert_eq!(
            DriverArchetype::SmoothAllRounder.base_style_vec(),
            [0.60, 0.75, 0.70, 0.60, 0.65]
        );

        // Verify all 20 NPC number collision cases resolve deterministically to 20 unique numbers.
        let default_nums: Vec<u8> = roster
            .drivers()
            .iter()
            .map(|d| d.preferred_number)
            .collect();
        for num in default_nums {
            let ov = PlayerCharacterOverride {
                archetype: DriverArchetype::ApexQualifier,
                name: "Player Test".into(),
                country_code: "ITA".into(),
                preferred_number: num,
                short_code: "PLY".into(),
            };
            let g1 = roster.resolve_grid(Some(0), Some(&ov)).expect("resolve g1");
            let g2 = roster.resolve_grid(Some(0), Some(&ov)).expect("resolve g2");
            assert_eq!(g1, g2);
            assert_eq!(g1[0].car_number, num);
            let mut seen = [false; 100];
            for d in &g1 {
                assert_ne!(d.car_number, RETIRED_CAR_NUMBER);
                assert!(!seen[d.car_number as usize]);
                seen[d.car_number as usize] = true;
            }
        }

        // Reject #0, #17, #100, illegal short_code, and invalid name.
        for bad_num in [0_u8, 17, 100] {
            let ov = PlayerCharacterOverride {
                archetype: DriverArchetype::LateBraker,
                name: "Player Test".into(),
                country_code: "ITA".into(),
                preferred_number: bad_num,
                short_code: "PLY".into(),
            };
            assert!(roster.resolve_grid(Some(0), Some(&ov)).is_err());
        }
        let bad_code = PlayerCharacterOverride {
            archetype: DriverArchetype::LateBraker,
            name: "Player Test".into(),
            country_code: "ITA".into(),
            preferred_number: 44,
            short_code: "pl1".into(),
        };
        assert!(roster.resolve_grid(Some(0), Some(&bad_code)).is_err());
        let bad_name = PlayerCharacterOverride {
            archetype: DriverArchetype::LateBraker,
            name: "Bad\nName".into(),
            country_code: "ITA".into(),
            preferred_number: 44,
            short_code: "PLY".into(),
        };
        assert!(roster.resolve_grid(Some(0), Some(&bad_name)).is_err());
    }
}
