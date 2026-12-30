use serde::{Deserialize, Serialize};

use crate::error::{SimError, SimResult};
use crate::physics::{CAR_HALF_LENGTH, CAR_HALF_WIDTH};
use crate::track::climate::ClimateProfile;
use crate::track::surface::{SurfaceZone, TrackSide};
use crate::{NUM_CARS, NUM_TEAMS};

pub const MAX_LUT_STEP_M: f32 = 1.5;
pub const MAX_TRACK_LENGTH_M: f32 = 50_000.0;
const MAX_COORD_ABS_M: f32 = 1_000_000.0;
const DENSE_SAMPLES_PER_SEGMENT: usize = 32;
const GRID_LONGITUDINAL_CLEARANCE_M: f32 = 2.0 * CAR_HALF_LENGTH + 0.5;
const GRID_LATERAL_CLEARANCE_M: f32 = 2.0 * CAR_HALF_WIDTH + 0.5;
const PIT_BOX_MIN_SPACING_M: f32 = 2.0 * CAR_HALF_LENGTH + 0.7;
const PIT_BOX_MAX_DIST_FROM_LANE_M: f32 = 6.0;
const MAX_GRID_SLOTS: usize = 255;
const MAX_PIT_BOXES: usize = 128;

fn default_pit_loss_sec() -> f32 {
    22.0
}

fn default_wear_severity() -> f32 {
    0.50
}

fn default_overtaking_difficulty() -> f32 {
    0.50
}

fn default_schema_version() -> u32 {
    1
}

fn default_true() -> bool {
    true
}

fn default_one() -> f32 {
    1.0
}

fn default_chunk_len() -> f32 {
    200.0
}

fn default_barrier_str() -> String {
    "Armco".to_string()
}

pub fn compute_air_density_rel(altitude_m: f32) -> f32 {
    let h = altitude_m.clamp(0.0, 3500.0);
    (1.0 - 2.25577e-5 * h).powf(4.25588)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BiomeId {
    #[default]
    EuropeanParkland,
    AlpineElevation,
    UrbanStreet,
    DesertNight,
    TropicalNight,
    ModernStadium,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightingProfile {
    #[default]
    Afternoon,
    TwilightToNight,
    Night,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BarrierKind {
    #[default]
    Armco,
    Tecpro,
    Concrete,
}

impl BarrierKind {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "tecpro" => Self::Tecpro,
            "concrete" => Self::Concrete,
            _ => Self::Armco,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackMeta {
    pub slug: String,
    pub official_name: String,
    pub name_key: String,
    pub country_code: String,
    pub direction: String,
    pub lap_length_m: f32,
    pub full_race_laps: u16,
    #[serde(default)]
    pub altitude_m: f32,
    #[serde(default)]
    pub is_street_circuit: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackEnvironment {
    pub biome_id: BiomeId,
    pub lighting_profile: LightingProfile,
    pub sun_azimuth_deg: f32,
    pub sun_elevation_start_deg: f32,
    pub sun_elevation_end_deg: f32,
    pub floodlights_enabled: bool,
    pub ambient_sky_tint_hex: String,
    pub prop_density: f32,
    pub sector_chunk_length_m: f32,
}

impl Default for TrackEnvironment {
    fn default() -> Self {
        Self {
            biome_id: BiomeId::EuropeanParkland,
            lighting_profile: LightingProfile::Afternoon,
            sun_azimuth_deg: 145.0,
            sun_elevation_start_deg: 48.0,
            sun_elevation_end_deg: 38.0,
            floodlights_enabled: false,
            ambient_sky_tint_hex: "#8EB4DE".to_string(),
            prop_density: 0.75,
            sector_chunk_length_m: default_chunk_len(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct RaceParameters {
    pub pit_loss_sec: f32,
    pub pit_speed_limit_kph: f32,
    pub wear_severity: f32,
    pub abrasion_level: f32,
    pub brake_severity: f32,
    pub overtaking_difficulty: f32,
    pub safety_car_prob: f32,
    pub tyre_stress_mul: f32,
}

impl Default for RaceParameters {
    fn default() -> Self {
        Self {
            pit_loss_sec: default_pit_loss_sec(),
            pit_speed_limit_kph: 80.0,
            wear_severity: default_wear_severity(),
            abrasion_level: 0.50,
            brake_severity: 0.50,
            overtaking_difficulty: default_overtaking_difficulty(),
            safety_car_prob: 0.40,
            tyre_stress_mul: 0.55,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlNodeV2 {
    pub s: f32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub width_l: f32,
    pub width_r: f32,
    #[serde(default)]
    pub banking_rad: f32,
    #[serde(default = "default_one")]
    pub grip_mul: f32,
    #[serde(default)]
    pub kerb_l: bool,
    #[serde(default)]
    pub kerb_r: bool,
    #[serde(default = "default_barrier_str")]
    pub barrier_l: String,
    #[serde(default = "default_barrier_str")]
    pub barrier_r: String,
    #[serde(default)]
    pub runoff_l_m: f32,
    #[serde(default)]
    pub runoff_r_m: f32,
    #[serde(default)]
    pub puddle_bias: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplineV2 {
    #[serde(default = "default_one")]
    pub resample_spacing_m: f32,
    #[serde(default = "default_true")]
    pub closed: bool,
    pub control_nodes: Vec<ControlNodeV2>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StartingGridV2 {
    pub slot_count: usize,
    pub slots: Vec<GridSlot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarshalPost {
    pub post_id: u8,
    pub s_m: f32,
    pub side: TrackSide,
    pub offset_m: f32,
    pub sector: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BroadcastSector {
    pub sector: u8,
    pub start_s: f32,
    pub end_s: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BroadcastCorner {
    pub name: String,
    pub s_apex: f32,
    pub kind: String,
    pub camera_fov_hint: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BroadcastMetadata {
    pub speed_trap_s: f32,
    pub sectors: Vec<BroadcastSector>,
    #[serde(default)]
    pub corners: Vec<BroadcastCorner>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlPoint {
    pub x: f32,
    pub y: f32,
    pub elevation: f32,
    pub width_left: f32,
    pub width_right: f32,
    pub barrier_offset_left: f32,
    pub barrier_offset_right: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrsZone {
    pub detection_s_m: f32,
    pub activation_start_s_m: f32,
    pub activation_end_s_m: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PitPoint {
    pub x: f32,
    pub y: f32,
    #[serde(default)]
    pub z: Option<f32>,
    #[serde(default)]
    pub elevation: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridSlot {
    pub position: u8,
    pub s_m: f32,
    pub lateral_offset_m: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PitBoxSpec {
    #[serde(alias = "team_index")]
    pub team_id: usize,
    pub s_m: f32,
    pub x: f32,
    pub y: f32,
    #[serde(default)]
    pub z: Option<f32>,
    #[serde(default)]
    pub elevation: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PitLaneData {
    pub pit_entry_s_m: f32,
    pub pit_exit_s_m: f32,
    pub pit_speed_limit_mps: f32,
    pub pit_lane_points: Vec<PitPoint>,
    pub pit_boxes: Vec<PitBoxSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KerbSegment {
    pub start_s_m: f32,
    pub end_s_m: f32,
    pub side: TrackSide,
    pub width_m: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GravelTrapSegment {
    pub start_s_m: f32,
    pub end_s_m: f32,
    pub side: TrackSide,
    pub inner_offset_m: f32,
    pub outer_offset_m: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackData {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_pit_loss_sec")]
    pub pit_loss_sec: f32,
    #[serde(default = "default_wear_severity")]
    pub wear_severity: f32,
    #[serde(default = "default_overtaking_difficulty")]
    pub overtaking_difficulty: f32,
    #[serde(default)]
    pub meta: Option<TrackMeta>,
    #[serde(default)]
    pub environment: Option<TrackEnvironment>,
    #[serde(default)]
    pub climate_profile: ClimateProfile,
    #[serde(default)]
    pub race_parameters: Option<RaceParameters>,
    #[serde(default)]
    pub spline: Option<SplineV2>,
    #[serde(default)]
    pub control_points: Vec<ControlPoint>,
    pub sector_splits_m: [f32; 2],
    pub drs_zones: Vec<DrsZone>,
    pub pit_lane: PitLaneData,
    #[serde(default)]
    pub starting_grid: Option<StartingGridV2>,
    #[serde(default)]
    pub grid_slots: Vec<GridSlot>,
    #[serde(default)]
    pub marshal_posts: Vec<MarshalPost>,
    #[serde(default)]
    pub broadcast_metadata: Option<BroadcastMetadata>,
    #[serde(default)]
    pub kerbs: Vec<KerbSegment>,
    #[serde(default)]
    pub gravel_traps: Vec<GravelTrapSegment>,
}

/// Sample evaluated on the track centerline.
/// `normal` points to the right of `tangent` so `lateral_offset < 0` is left and `> 0` is right.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackSample {
    pub s: f32,
    pub pos: [f32; 2],
    pub elevation: f32,
    pub tangent: [f32; 2],
    pub normal: [f32; 2],
    pub curvature: f32,
    pub width_left: f32,
    pub width_right: f32,
    pub barrier_left: f32,
    pub barrier_right: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackProjection {
    pub s: f32,
    pub lateral_offset: f32,
    pub heading_rad: f32,
    pub surface_zone: SurfaceZone,
    pub is_off_track: bool,
}

#[derive(Debug, Clone)]
pub struct Track {
    pub name: String,
    pub slug: String,
    pub altitude_m: f32,
    pub air_density_rel: f32,
    pub cooling_density_factor: f32,
    pub environment: TrackEnvironment,
    pub race_parameters: RaceParameters,
    pub marshal_posts: Vec<MarshalPost>,
    pub broadcast_metadata: Option<BroadcastMetadata>,
    pub pit_loss_sec: f32,
    pub wear_severity: f32,
    pub overtaking_difficulty: f32,
    pub climate_profile: ClimateProfile,
    pub total_length: f32,
    pub sector_splits_m: [f32; 2],
    pub drs_zones: Vec<DrsZone>,
    pub pit_lane: PitLaneData,
    pub grid_slots: Vec<GridSlot>,
    pub kerbs: Vec<KerbSegment>,
    pub gravel_traps: Vec<GravelTrapSegment>,
    control_points: Vec<ControlPoint>,
    node_barriers: Vec<(BarrierKind, BarrierKind)>,
    node_grips: Vec<f32>,
    lut: Vec<TrackSample>,
    lut_step_m: f32,
}

impl Track {
    pub fn from_data(mut data: TrackData) -> SimResult<Self> {
        let is_v2 = data.schema_version >= 2
            && data
                .spline
                .as_ref()
                .map(|s| !s.control_nodes.is_empty())
                .unwrap_or(false);

        if data.name.trim().is_empty() {
            if let Some(meta) = &data.meta {
                data.name = meta.official_name.clone();
            }
        }
        let slug = data
            .meta
            .as_ref()
            .map(|m| m.slug.clone())
            .unwrap_or_else(|| "custom".to_string());
        let altitude_m = data.meta.as_ref().map(|m| m.altitude_m).unwrap_or(0.0);
        if !altitude_m.is_finite() || !(0.0..=3500.0).contains(&altitude_m) {
            return Err(SimError::InvalidTrack(format!(
                "altitude_m {altitude_m} must be finite in 0.0..=3500.0"
            )));
        }
        let air_density_rel = compute_air_density_rel(altitude_m);
        let cooling_density_factor = air_density_rel.powf(0.75);
        let environment = data.environment.clone().unwrap_or_default();
        let race_parameters = data.race_parameters.unwrap_or_default();

        // Map v2 Bevy Y-Up (x, y, z) -> sim 2D (x, -z) with elevation = y.
        let mut node_barriers: Vec<(BarrierKind, BarrierKind)> = Vec::new();
        let mut node_grips: Vec<f32> = Vec::new();
        if is_v2 {
            let spline = data.spline.as_ref().expect("v2 spline");
            data.control_points = spline
                .control_nodes
                .iter()
                .map(|nd| {
                    node_barriers.push((
                        BarrierKind::from_str_lossy(&nd.barrier_l),
                        BarrierKind::from_str_lossy(&nd.barrier_r),
                    ));
                    node_grips.push(if nd.grip_mul.is_finite() {
                        nd.grip_mul.clamp(0.70, 1.25)
                    } else {
                        1.0
                    });
                    ControlPoint {
                        x: nd.x,
                        y: -nd.z,
                        elevation: nd.y,
                        width_left: nd.width_l,
                        width_right: nd.width_r,
                        barrier_offset_left: nd.width_l + nd.runoff_l_m.max(1.5),
                        barrier_offset_right: nd.width_r + nd.runoff_r_m.max(1.5),
                    }
                })
                .collect();

            for pp in &mut data.pit_lane.pit_lane_points {
                if let Some(z) = pp.z {
                    pp.elevation = pp.y;
                    pp.y = -z;
                    pp.z = None;
                }
            }
            for pb in &mut data.pit_lane.pit_boxes {
                if let Some(z) = pb.z {
                    pb.elevation = pb.y;
                    pb.y = -z;
                    pb.z = None;
                }
            }
            if data.grid_slots.is_empty() {
                if let Some(sg) = &data.starting_grid {
                    data.grid_slots = sg.slots.clone();
                }
            }
        }

        if data.name.trim().is_empty() {
            return Err(SimError::InvalidTrack(
                "track name must not be empty".into(),
            ));
        }
        data.climate_profile.validate_and_normalize()?;
        if !data.pit_loss_sec.is_finite() || !(5.0..=60.0).contains(&data.pit_loss_sec) {
            return Err(SimError::InvalidTrack(format!(
                "pit_loss_sec {} must be finite in 5.0..=60.0",
                data.pit_loss_sec
            )));
        }
        if !data.wear_severity.is_finite() || !(0.0..=1.0).contains(&data.wear_severity) {
            return Err(SimError::InvalidTrack(format!(
                "wear_severity {} must be finite in 0.0..=1.0",
                data.wear_severity
            )));
        }
        if !data.overtaking_difficulty.is_finite()
            || !(0.0..=1.0).contains(&data.overtaking_difficulty)
        {
            return Err(SimError::InvalidTrack(format!(
                "overtaking_difficulty {} must be finite in 0.0..=1.0",
                data.overtaking_difficulty
            )));
        }
        if data.control_points.len() < 8 {
            return Err(SimError::InvalidTrack(format!(
                "expected at least 8 control points, got {}",
                data.control_points.len()
            )));
        }

        for (i, cp) in data.control_points.iter().enumerate() {
            if !cp.x.is_finite()
                || !cp.y.is_finite()
                || !cp.elevation.is_finite()
                || !cp.width_left.is_finite()
                || !cp.width_right.is_finite()
                || !cp.barrier_offset_left.is_finite()
                || !cp.barrier_offset_right.is_finite()
            {
                return Err(SimError::InvalidTrack(format!(
                    "non-finite value in control point {i}"
                )));
            }
            if cp.x.abs() > MAX_COORD_ABS_M || cp.y.abs() > MAX_COORD_ABS_M {
                return Err(SimError::InvalidTrack(format!(
                    "control point {i} coordinates exceed safe range +/-{MAX_COORD_ABS_M} m"
                )));
            }
            if cp.width_left <= 0.0 || cp.width_right <= 0.0 {
                return Err(SimError::InvalidTrack(format!(
                    "control point {i} has non-positive track width"
                )));
            }
            if cp.barrier_offset_left <= cp.width_left || cp.barrier_offset_right <= cp.width_right
            {
                return Err(SimError::InvalidTrack(format!(
                    "control point {i} barrier offset must exceed track width"
                )));
            }
        }

        let (lut, total_length, lut_step_m) = build_arc_length_lut(&data.control_points)?;

        let [s1, s2] = data.sector_splits_m;
        if !s1.is_finite() || !s2.is_finite() || !(0.0 < s1 && s1 < s2 && s2 < total_length) {
            return Err(SimError::InvalidTrack(format!(
                "sector_splits_m [{s1}, {s2}] must be strictly increasing within (0, {total_length})"
            )));
        }

        for (i, drs) in data.drs_zones.iter().enumerate() {
            if !drs.detection_s_m.is_finite()
                || !drs.activation_start_s_m.is_finite()
                || !drs.activation_end_s_m.is_finite()
            {
                return Err(SimError::InvalidTrack(format!(
                    "non-finite value in DRS zone {i}"
                )));
            }
            let same_pos = (drs.activation_start_s_m - drs.activation_end_s_m).abs() < 1e-3;
            let wrap_allowed = is_v2;
            if drs.detection_s_m < 0.0
                || drs.detection_s_m >= total_length + 1.0
                || drs.activation_start_s_m < 0.0
                || drs.activation_start_s_m > total_length + 1.0
                || drs.activation_end_s_m < 0.0
                || drs.activation_end_s_m > total_length + 1.0
                || same_pos
                || (!wrap_allowed && drs.activation_start_s_m >= drs.activation_end_s_m)
            {
                return Err(SimError::InvalidTrack(format!(
                    "DRS zone {i} out of bounds for track length {total_length}"
                )));
            }
        }

        let pit = &data.pit_lane;
        if !pit.pit_entry_s_m.is_finite()
            || !pit.pit_exit_s_m.is_finite()
            || !pit.pit_speed_limit_mps.is_finite()
            || pit.pit_speed_limit_mps <= 0.0
            || pit.pit_entry_s_m < 0.0
            || pit.pit_entry_s_m > total_length
            || pit.pit_exit_s_m < 0.0
            || pit.pit_exit_s_m > total_length
            || pit.pit_lane_points.len() < 2
        {
            return Err(SimError::InvalidTrack("invalid pit lane definition".into()));
        }
        for (i, pp) in pit.pit_lane_points.iter().enumerate() {
            if !pp.x.is_finite() || !pp.y.is_finite() || !pp.elevation.is_finite() {
                return Err(SimError::InvalidTrack(format!(
                    "non-finite value in pit lane point {i}"
                )));
            }
            if pp.x.abs() > MAX_COORD_ABS_M || pp.y.abs() > MAX_COORD_ABS_M {
                return Err(SimError::InvalidTrack(format!(
                    "pit lane point {i} coordinates exceed safe range +/-{MAX_COORD_ABS_M} m"
                )));
            }
        }

        for (i, k) in data.kerbs.iter().enumerate() {
            if !k.start_s_m.is_finite()
                || !k.end_s_m.is_finite()
                || !k.width_m.is_finite()
                || k.width_m <= 0.0
                || k.start_s_m < 0.0
                || k.end_s_m > total_length
                || k.start_s_m >= k.end_s_m
            {
                return Err(SimError::InvalidTrack(format!("invalid kerb segment {i}")));
            }
        }

        for (i, g) in data.gravel_traps.iter().enumerate() {
            if !g.start_s_m.is_finite()
                || !g.end_s_m.is_finite()
                || !g.inner_offset_m.is_finite()
                || !g.outer_offset_m.is_finite()
                || g.inner_offset_m < 0.0
                || g.outer_offset_m <= g.inner_offset_m
                || g.start_s_m < 0.0
                || g.end_s_m > total_length
                || g.start_s_m >= g.end_s_m
            {
                return Err(SimError::InvalidTrack(format!(
                    "invalid gravel trap segment {i}"
                )));
            }
        }

        let mut pit_lane = data.pit_lane;
        validate_pit_boxes(&mut pit_lane, total_length)?;

        let mut grid_slots = data.grid_slots;
        validate_grid_slots(&mut grid_slots, &lut, total_length, lut_step_m)?;

        Ok(Self {
            name: data.name,
            slug,
            altitude_m,
            air_density_rel,
            cooling_density_factor,
            environment,
            race_parameters,
            marshal_posts: data.marshal_posts,
            broadcast_metadata: data.broadcast_metadata,
            pit_loss_sec: data.pit_loss_sec,
            wear_severity: data.wear_severity,
            overtaking_difficulty: data.overtaking_difficulty,
            climate_profile: data.climate_profile,
            total_length,
            sector_splits_m: data.sector_splits_m,
            drs_zones: data.drs_zones,
            pit_lane,
            grid_slots,
            kerbs: data.kerbs,
            gravel_traps: data.gravel_traps,
            control_points: data.control_points,
            node_barriers,
            node_grips,
            lut,
            lut_step_m,
        })
    }

    pub fn barrier_kind_at(&self, s: f32, right_side: bool) -> BarrierKind {
        if self.node_barriers.is_empty() || self.total_length <= 0.0 {
            return BarrierKind::Armco;
        }
        let n = self.node_barriers.len();
        let ws = self.wrap_s(s);
        let idx = ((ws / self.total_length) * n as f32).floor() as usize % n;
        let (bl, br) = self.node_barriers[idx];
        if right_side {
            br
        } else {
            bl
        }
    }

    pub fn grip_mul_at(&self, s: f32) -> f32 {
        if self.node_grips.is_empty() || self.total_length <= 0.0 {
            return 1.0;
        }
        let n = self.node_grips.len();
        let ws = self.wrap_s(s);
        let idx = ((ws / self.total_length) * n as f32).floor() as usize % n;
        self.node_grips[idx]
    }

    pub fn lut_step_m(&self) -> f32 {
        self.lut_step_m
    }

    pub fn wrap_s(&self, s: f32) -> f32 {
        if !s.is_finite() || self.total_length <= 0.0 {
            return 0.0;
        }
        s.rem_euclid(self.total_length)
    }

    pub(crate) fn lut_nearest_at_s(&self, s: f32) -> &TrackSample {
        let ws = self.wrap_s(s);
        let n = self.lut.len();
        let idx = ((ws / self.lut_step_m).round() as usize) % n;
        &self.lut[idx]
    }

    pub fn sample_at_s(&self, s: f32) -> TrackSample {
        let ws = self.wrap_s(s);
        let n = self.lut.len();
        let fidx = ws / self.lut_step_m;
        let i0 = (fidx.floor() as usize).min(n - 1);
        let i1 = (i0 + 1) % n;
        let t = (fidx - i0 as f32).clamp(0.0, 1.0);

        let a = &self.lut[i0];
        let b = &self.lut[i1];

        let tx = a.tangent[0] + (b.tangent[0] - a.tangent[0]) * t;
        let ty = a.tangent[1] + (b.tangent[1] - a.tangent[1]) * t;
        let tlen = (tx * tx + ty * ty).sqrt();
        let tangent = if tlen > 1e-6 {
            [tx / tlen, ty / tlen]
        } else {
            a.tangent
        };
        let normal = [tangent[1], -tangent[0]];

        TrackSample {
            s: ws,
            pos: [
                a.pos[0] + (b.pos[0] - a.pos[0]) * t,
                a.pos[1] + (b.pos[1] - a.pos[1]) * t,
            ],
            elevation: a.elevation + (b.elevation - a.elevation) * t,
            tangent,
            normal,
            curvature: a.curvature + (b.curvature - a.curvature) * t,
            width_left: a.width_left + (b.width_left - a.width_left) * t,
            width_right: a.width_right + (b.width_right - a.width_right) * t,
            barrier_left: a.barrier_left + (b.barrier_left - a.barrier_left) * t,
            barrier_right: a.barrier_right + (b.barrier_right - a.barrier_right) * t,
        }
    }

    pub fn project_point(&self, x: f32, y: f32, hint_s: Option<f32>) -> TrackProjection {
        self.project_point_with_wetness(x, y, hint_s, 0.0)
    }

    pub fn project_point_with_wetness(
        &self,
        x: f32,
        y: f32,
        hint_s: Option<f32>,
        track_wetness: f32,
    ) -> TrackProjection {
        if !x.is_finite() || !y.is_finite() {
            let sample = self.sample_at_s(0.0);
            return TrackProjection {
                s: 0.0,
                lateral_offset: 0.0,
                heading_rad: sample.tangent[1].atan2(sample.tangent[0]),
                surface_zone: SurfaceZone::CleanAsphalt,
                is_off_track: false,
            };
        }
        let track_wetness = if track_wetness.is_finite() {
            track_wetness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let n = self.lut.len();
        let mut best_idx = 0_usize;
        let mut best_d2 = f32::INFINITY;

        if let Some(hs) = hint_s {
            let center = (self.wrap_s(hs) / self.lut_step_m).round() as isize;
            let radius = 5_isize;
            for offset in -radius..=radius {
                let idx = (center + offset).rem_euclid(n as isize) as usize;
                let p = self.lut[idx].pos;
                let dx = x - p[0];
                let dy = y - p[1];
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_idx = idx;
                }
            }
        }

        // Fall back to global scan if no hint was supplied or the point jumped far off the hint window.
        if hint_s.is_none() || best_d2 > 22.0 * 22.0 {
            best_d2 = f32::INFINITY;
            for (idx, sample) in self.lut.iter().enumerate() {
                let dx = x - sample.pos[0];
                let dy = y - sample.pos[1];
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_idx = idx;
                }
            }
        }

        let base = &self.lut[best_idx];
        let dx0 = x - base.pos[0];
        let dy0 = y - base.pos[1];
        let ds_approx = dx0 * base.tangent[0] + dy0 * base.tangent[1];
        let refined_s = self.wrap_s(base.s + ds_approx);
        let sample = self.sample_at_s(refined_s);

        let dx = x - sample.pos[0];
        let dy = y - sample.pos[1];
        let lateral_offset = dx * sample.normal[0] + dy * sample.normal[1];
        let heading_rad = sample.tangent[1].atan2(sample.tangent[0]);
        let is_off_track =
            lateral_offset < -sample.width_left || lateral_offset > sample.width_right;
        let surface_zone = self.classify_surface(refined_s, lateral_offset, &sample, track_wetness);

        TrackProjection {
            s: refined_s,
            lateral_offset,
            heading_rad,
            surface_zone,
            is_off_track,
        }
    }

    pub fn lookahead_curvature(&self, s: f32, distance_m: f32) -> f32 {
        self.sample_at_s(s + distance_m).curvature
    }

    pub fn sector_at_s(&self, s: f32) -> u8 {
        let ws = self.wrap_s(s);
        if ws < self.sector_splits_m[0] {
            1
        } else if ws < self.sector_splits_m[1] {
            2
        } else {
            3
        }
    }

    pub fn active_drs_zone(&self, s: f32) -> Option<usize> {
        let ws = self.wrap_s(s);
        self.drs_zones.iter().position(|z| {
            if z.activation_start_s_m <= z.activation_end_s_m {
                ws >= z.activation_start_s_m && ws <= z.activation_end_s_m
            } else {
                // Wrap-around DRS zone across start/finish line.
                ws >= z.activation_start_s_m || ws <= z.activation_end_s_m
            }
        })
    }

    /// Returns a rigidly transformed copy of this track for coordinate-invariance testing.
    pub fn transformed(&self, offset: [f32; 2], rotation_rad: f32) -> Self {
        let (sin_r, cos_r) = rotation_rad.sin_cos();
        let rot_shift = |x: f32, y: f32| -> (f32, f32) {
            (
                x * cos_r - y * sin_r + offset[0],
                x * sin_r + y * cos_r + offset[1],
            )
        };

        let control_points = self
            .control_points
            .iter()
            .map(|cp| {
                let (x, y) = rot_shift(cp.x, cp.y);
                ControlPoint {
                    x,
                    y,
                    elevation: cp.elevation,
                    width_left: cp.width_left,
                    width_right: cp.width_right,
                    barrier_offset_left: cp.barrier_offset_left,
                    barrier_offset_right: cp.barrier_offset_right,
                }
            })
            .collect();

        let pit_lane_points = self
            .pit_lane
            .pit_lane_points
            .iter()
            .map(|pp| {
                let (x, y) = rot_shift(pp.x, pp.y);
                PitPoint {
                    x,
                    y,
                    z: None,
                    elevation: pp.elevation,
                }
            })
            .collect();

        let pit_boxes = self
            .pit_lane
            .pit_boxes
            .iter()
            .map(|pb| {
                let (x, y) = rot_shift(pb.x, pb.y);
                PitBoxSpec {
                    team_id: pb.team_id,
                    s_m: pb.s_m,
                    x,
                    y,
                    z: None,
                    elevation: pb.elevation,
                }
            })
            .collect();

        let data = TrackData {
            schema_version: 1,
            name: self.name.clone(),
            pit_loss_sec: self.pit_loss_sec,
            wear_severity: self.wear_severity,
            overtaking_difficulty: self.overtaking_difficulty,
            meta: Some(TrackMeta {
                slug: self.slug.clone(),
                official_name: self.name.clone(),
                name_key: format!("track.name_{}", self.slug),
                country_code: "FIA".to_string(),
                direction: "clockwise".to_string(),
                lap_length_m: self.total_length,
                full_race_laps: self.climate_profile.full_race_laps,
                altitude_m: self.altitude_m,
                is_street_circuit: false,
            }),
            environment: Some(self.environment.clone()),
            climate_profile: self.climate_profile,
            race_parameters: Some(self.race_parameters),
            spline: None,
            control_points,
            sector_splits_m: self.sector_splits_m,
            drs_zones: self.drs_zones.clone(),
            pit_lane: PitLaneData {
                pit_entry_s_m: self.pit_lane.pit_entry_s_m,
                pit_exit_s_m: self.pit_lane.pit_exit_s_m,
                pit_speed_limit_mps: self.pit_lane.pit_speed_limit_mps,
                pit_lane_points,
                pit_boxes,
            },
            starting_grid: None,
            grid_slots: self.grid_slots.clone(),
            marshal_posts: self.marshal_posts.clone(),
            broadcast_metadata: self.broadcast_metadata.clone(),
            kerbs: self.kerbs.clone(),
            gravel_traps: self.gravel_traps.clone(),
        };
        Self::from_data(data).expect("rigid transform preserves valid track invariants")
    }

    fn classify_surface(
        &self,
        s: f32,
        lat: f32,
        sample: &TrackSample,
        track_wetness: f32,
    ) -> SurfaceZone {
        for trap in &self.gravel_traps {
            if s >= trap.start_s_m && s <= trap.end_s_m {
                let in_left = matches!(trap.side, TrackSide::Left | TrackSide::Both)
                    && lat <= -trap.inner_offset_m
                    && lat >= -trap.outer_offset_m;
                let in_right = matches!(trap.side, TrackSide::Right | TrackSide::Both)
                    && lat >= trap.inner_offset_m
                    && lat <= trap.outer_offset_m;
                if in_left || in_right {
                    return SurfaceZone::GravelTrap;
                }
            }
        }

        if lat < -sample.width_left || lat > sample.width_right {
            for kerb in &self.kerbs {
                if s >= kerb.start_s_m && s <= kerb.end_s_m {
                    let on_left = matches!(kerb.side, TrackSide::Left | TrackSide::Both)
                        && lat < -sample.width_left
                        && lat >= -(sample.width_left + kerb.width_m);
                    let on_right = matches!(kerb.side, TrackSide::Right | TrackSide::Both)
                        && lat > sample.width_right
                        && lat <= sample.width_right + kerb.width_m;
                    if on_left || on_right {
                        return SurfaceZone::Kerb;
                    }
                }
            }
            return SurfaceZone::Grass;
        }

        for kerb in &self.kerbs {
            if s >= kerb.start_s_m && s <= kerb.end_s_m {
                let on_left = matches!(kerb.side, TrackSide::Left | TrackSide::Both)
                    && lat <= -(sample.width_left - 0.55);
                let on_right = matches!(kerb.side, TrackSide::Right | TrackSide::Both)
                    && lat >= sample.width_right - 0.55;
                if on_left || on_right {
                    return SurfaceZone::Kerb;
                }
            }
        }

        let half_w = 0.5 * (sample.width_left + sample.width_right);
        if lat.abs() <= half_w * 0.42 {
            SurfaceZone::RubberedLine
        } else if track_wetness > 0.25 {
            SurfaceZone::WetLine
        } else {
            SurfaceZone::CleanAsphalt
        }
    }
}

fn catmull_rom_centripetal_2d(
    p0: [f32; 2],
    p1: [f32; 2],
    p2: [f32; 2],
    p3: [f32; 2],
    u: f32,
) -> [f32; 2] {
    let knot = |ti: f32, a: [f32; 2], b: [f32; 2]| -> f32 {
        let d = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        ti + d.max(1e-4).sqrt()
    };
    let t0 = 0.0;
    let t1 = knot(t0, p0, p1);
    let t2 = knot(t1, p1, p2);
    let t3 = knot(t2, p2, p3);
    let t = t1 + u * (t2 - t1);

    let lerp_pt = |a: [f32; 2], b: [f32; 2], ta: f32, tb: f32| -> [f32; 2] {
        let denom = tb - ta;
        if denom.abs() < 1e-6 {
            return a;
        }
        let w0 = (tb - t) / denom;
        let w1 = (t - ta) / denom;
        [w0 * a[0] + w1 * b[0], w0 * a[1] + w1 * b[1]]
    };

    let a1 = lerp_pt(p0, p1, t0, t1);
    let a2 = lerp_pt(p1, p2, t1, t2);
    let a3 = lerp_pt(p2, p3, t2, t3);
    let b1 = lerp_pt(a1, a2, t0, t2);
    let b2 = lerp_pt(a2, a3, t1, t3);
    lerp_pt(b1, b2, t1, t2)
}

fn catmull_rom_scalar(v0: f32, v1: f32, v2: f32, v3: f32, u: f32) -> f32 {
    let u2 = u * u;
    let u3 = u2 * u;
    0.5 * ((2.0 * v1)
        + (-v0 + v2) * u
        + (2.0 * v0 - 5.0 * v1 + 4.0 * v2 - v3) * u2
        + (-v0 + 3.0 * v1 - 3.0 * v2 + v3) * u3)
}

struct DensePoint {
    pos: [f32; 2],
    elevation: f32,
    width_left: f32,
    width_right: f32,
    barrier_left: f32,
    barrier_right: f32,
    cum_s: f32,
}

fn build_arc_length_lut(cps: &[ControlPoint]) -> SimResult<(Vec<TrackSample>, f32, f32)> {
    let n = cps.len();
    let mut dense = Vec::with_capacity(n * DENSE_SAMPLES_PER_SEGMENT);

    for i in 0..n {
        let p0 = &cps[(i + n - 1) % n];
        let p1 = &cps[i];
        let p2 = &cps[(i + 1) % n];
        let p3 = &cps[(i + 2) % n];

        for k in 0..DENSE_SAMPLES_PER_SEGMENT {
            let u = k as f32 / DENSE_SAMPLES_PER_SEGMENT as f32;
            let pos = catmull_rom_centripetal_2d(
                [p0.x, p0.y],
                [p1.x, p1.y],
                [p2.x, p2.y],
                [p3.x, p3.y],
                u,
            );
            let elevation =
                catmull_rom_scalar(p0.elevation, p1.elevation, p2.elevation, p3.elevation, u);
            dense.push(DensePoint {
                pos,
                elevation,
                width_left: p1.width_left + (p2.width_left - p1.width_left) * u,
                width_right: p1.width_right + (p2.width_right - p1.width_right) * u,
                barrier_left: p1.barrier_offset_left
                    + (p2.barrier_offset_left - p1.barrier_offset_left) * u,
                barrier_right: p1.barrier_offset_right
                    + (p2.barrier_offset_right - p1.barrier_offset_right) * u,
                cum_s: 0.0,
            });
        }
    }

    let mut total_length = 0.0_f32;
    let m = dense.len();
    for i in 1..m {
        let a = dense[i - 1].pos;
        let b = dense[i].pos;
        total_length += ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        dense[i].cum_s = total_length;
    }
    let closing = {
        let a = dense[m - 1].pos;
        let b = dense[0].pos;
        ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
    };
    total_length += closing;

    if !total_length.is_finite() || total_length <= 10.0 || total_length > MAX_TRACK_LENGTH_M {
        return Err(SimError::InvalidTrack(format!(
            "computed total track length {total_length} is outside (10, {MAX_TRACK_LENGTH_M}] m"
        )));
    }

    let lut_count = (total_length / MAX_LUT_STEP_M).ceil() as usize;
    let lut_step_m = total_length / lut_count as f32;
    let mut lut = Vec::with_capacity(lut_count);
    let mut cursor = 0_usize;

    for i in 0..lut_count {
        let target_s = i as f32 * lut_step_m;
        while cursor + 1 < m && dense[cursor + 1].cum_s < target_s {
            cursor += 1;
        }
        let next = (cursor + 1) % m;
        let s0 = dense[cursor].cum_s;
        let s1 = if next == 0 {
            total_length
        } else {
            dense[next].cum_s
        };
        let seg_len = (s1 - s0).max(1e-6);
        let t = ((target_s - s0) / seg_len).clamp(0.0, 1.0);
        let a = &dense[cursor];
        let b = &dense[next];

        lut.push(TrackSample {
            s: target_s,
            pos: [
                a.pos[0] + (b.pos[0] - a.pos[0]) * t,
                a.pos[1] + (b.pos[1] - a.pos[1]) * t,
            ],
            elevation: a.elevation + (b.elevation - a.elevation) * t,
            tangent: [0.0, 1.0],
            normal: [1.0, 0.0],
            curvature: 0.0,
            width_left: a.width_left + (b.width_left - a.width_left) * t,
            width_right: a.width_right + (b.width_right - a.width_right) * t,
            barrier_left: a.barrier_left + (b.barrier_left - a.barrier_left) * t,
            barrier_right: a.barrier_right + (b.barrier_right - a.barrier_right) * t,
        });
    }

    for i in 0..lut_count {
        let prev = lut[(i + lut_count - 1) % lut_count].pos;
        let next = lut[(i + 1) % lut_count].pos;
        let dx = next[0] - prev[0];
        let dy = next[1] - prev[1];
        let len = (dx * dx + dy * dy).sqrt().max(1e-6);
        let tangent = [dx / len, dy / len];
        lut[i].tangent = tangent;
        lut[i].normal = [tangent[1], -tangent[0]];
    }

    for i in 0..lut_count {
        let t_prev = lut[(i + lut_count - 1) % lut_count].tangent;
        let t_next = lut[(i + 1) % lut_count].tangent;
        let cross = t_prev[0] * t_next[1] - t_prev[1] * t_next[0];
        let dot = t_prev[0] * t_next[0] + t_prev[1] * t_next[1];
        let dtheta = cross.atan2(dot);
        lut[i].curvature = dtheta / (2.0 * lut_step_m);
    }

    Ok((lut, total_length, lut_step_m))
}

fn wrapped_arc_distance(a: f32, b: f32, total_length: f32) -> f32 {
    let diff = (a - b).abs().rem_euclid(total_length);
    diff.min(total_length - diff)
}

fn sample_lut_linear(
    lut: &[TrackSample],
    total_length: f32,
    lut_step_m: f32,
    s: f32,
) -> TrackSample {
    let ws = s.rem_euclid(total_length);
    let n = lut.len();
    let fidx = ws / lut_step_m;
    let i0 = (fidx.floor() as usize).min(n - 1);
    let i1 = (i0 + 1) % n;
    let t = (fidx - i0 as f32).clamp(0.0, 1.0);
    let a = &lut[i0];
    let b = &lut[i1];
    let tx = a.tangent[0] + (b.tangent[0] - a.tangent[0]) * t;
    let ty = a.tangent[1] + (b.tangent[1] - a.tangent[1]) * t;
    let tlen = (tx * tx + ty * ty).sqrt();
    let tangent = if tlen > 1e-6 {
        [tx / tlen, ty / tlen]
    } else {
        a.tangent
    };
    let normal = [tangent[1], -tangent[0]];
    TrackSample {
        s: ws,
        pos: [
            a.pos[0] + (b.pos[0] - a.pos[0]) * t,
            a.pos[1] + (b.pos[1] - a.pos[1]) * t,
        ],
        elevation: a.elevation + (b.elevation - a.elevation) * t,
        tangent,
        normal,
        curvature: a.curvature + (b.curvature - a.curvature) * t,
        width_left: a.width_left + (b.width_left - a.width_left) * t,
        width_right: a.width_right + (b.width_right - a.width_right) * t,
        barrier_left: a.barrier_left + (b.barrier_left - a.barrier_left) * t,
        barrier_right: a.barrier_right + (b.barrier_right - a.barrier_right) * t,
    }
}

fn distance_to_polyline(x: f32, y: f32, pts: &[PitPoint]) -> f32 {
    let mut best_d2 = f32::INFINITY;
    for pair in pts.windows(2) {
        let ax = pair[0].x;
        let ay = pair[0].y;
        let bx = pair[1].x;
        let by = pair[1].y;
        let abx = bx - ax;
        let aby = by - ay;
        let len2 = abx * abx + aby * aby;
        let t = if len2 > 1e-6 {
            (((x - ax) * abx + (y - ay) * aby) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let px = ax + abx * t;
        let py = ay + aby * t;
        let dx = x - px;
        let dy = y - py;
        best_d2 = best_d2.min(dx * dx + dy * dy);
    }
    best_d2.sqrt()
}

fn is_s_in_pit_span(s: f32, entry: f32, exit: f32) -> bool {
    if entry <= exit {
        s >= entry && s <= exit
    } else {
        s >= entry || s <= exit
    }
}

fn validate_grid_slots(
    slots: &mut [GridSlot],
    lut: &[TrackSample],
    total_length: f32,
    lut_step_m: f32,
) -> SimResult<()> {
    if slots.len() < NUM_CARS || slots.len() > MAX_GRID_SLOTS {
        return Err(SimError::InvalidTrack(format!(
            "expected between {NUM_CARS} and {MAX_GRID_SLOTS} grid slots, got {}",
            slots.len()
        )));
    }

    let mut seen_positions = vec![false; slots.len()];
    let mut world_positions = Vec::with_capacity(slots.len());
    let mut tangents = Vec::with_capacity(slots.len());

    for (i, slot) in slots.iter().enumerate() {
        if !slot.s_m.is_finite() || !slot.lateral_offset_m.is_finite() {
            return Err(SimError::InvalidTrack(format!(
                "non-finite value in grid slot {i}"
            )));
        }
        if slot.s_m < 0.0 || slot.s_m >= total_length {
            return Err(SimError::InvalidTrack(format!(
                "grid slot {i} s_m {} out of range [0, {total_length})",
                slot.s_m
            )));
        }
        let pos_idx = slot.position as usize;
        if pos_idx == 0 || pos_idx > slots.len() {
            return Err(SimError::InvalidTrack(format!(
                "grid slot {i} position {} out of range 1..={}",
                slot.position,
                slots.len()
            )));
        }
        if seen_positions[pos_idx - 1] {
            return Err(SimError::InvalidTrack(format!(
                "duplicate grid slot position {}",
                slot.position
            )));
        }
        seen_positions[pos_idx - 1] = true;

        let sample = sample_lut_linear(lut, total_length, lut_step_m, slot.s_m);
        if slot.lateral_offset_m - CAR_HALF_WIDTH < -sample.width_left
            || slot.lateral_offset_m + CAR_HALF_WIDTH > sample.width_right
        {
            return Err(SimError::InvalidTrack(format!(
                "grid slot P{} lateral_offset_m {} exceeds track width [-{}, {}] accounting for car width",
                slot.position, slot.lateral_offset_m, sample.width_left, sample.width_right
            )));
        }
        world_positions.push([
            sample.pos[0] + sample.normal[0] * slot.lateral_offset_m,
            sample.pos[1] + sample.normal[1] * slot.lateral_offset_m,
        ]);
        tangents.push(sample.tangent);
    }

    for i in 0..slots.len() {
        for j in (i + 1)..slots.len() {
            let ds = wrapped_arc_distance(slots[i].s_m, slots[j].s_m, total_length);
            let dlat = (slots[i].lateral_offset_m - slots[j].lateral_offset_m).abs();
            let dx = world_positions[j][0] - world_positions[i][0];
            let dy = world_positions[j][1] - world_positions[i][1];
            let dist = (dx * dx + dy * dy).sqrt();
            let tangent_dot = tangents[i][0] * tangents[j][0] + tangents[i][1] * tangents[j][1];
            if (ds < GRID_LONGITUDINAL_CLEARANCE_M && dlat < GRID_LATERAL_CLEARANCE_M)
                || dist < GRID_LATERAL_CLEARANCE_M
                || (tangent_dot < 0.85 && dist < GRID_LONGITUDINAL_CLEARANCE_M)
            {
                return Err(SimError::InvalidTrack(format!(
                    "overlapping grid slots P{} and P{} (ds={ds:.2}m, dlat={dlat:.2}m, dist={dist:.2}m, tangent_dot={tangent_dot:.3})",
                    slots[i].position, slots[j].position
                )));
            }
        }
    }

    slots.sort_unstable_by_key(|s| s.position);
    Ok(())
}

fn validate_pit_boxes(pit: &mut PitLaneData, total_length: f32) -> SimResult<()> {
    if pit.pit_boxes.len() < NUM_TEAMS || pit.pit_boxes.len() > MAX_PIT_BOXES {
        return Err(SimError::InvalidTrack(format!(
            "expected between {NUM_TEAMS} and {MAX_PIT_BOXES} pit boxes, got {}",
            pit.pit_boxes.len()
        )));
    }

    let mut seen_teams = vec![false; pit.pit_boxes.len()];
    for (i, pb) in pit.pit_boxes.iter().enumerate() {
        if !pb.s_m.is_finite()
            || !pb.x.is_finite()
            || !pb.y.is_finite()
            || !pb.elevation.is_finite()
        {
            return Err(SimError::InvalidTrack(format!(
                "non-finite value in pit box {i}"
            )));
        }
        if pb.x.abs() > MAX_COORD_ABS_M || pb.y.abs() > MAX_COORD_ABS_M {
            return Err(SimError::InvalidTrack(format!(
                "pit box {i} coordinates exceed safe range +/-{MAX_COORD_ABS_M} m"
            )));
        }
        if pb.s_m < 0.0 || pb.s_m >= total_length {
            return Err(SimError::InvalidTrack(format!(
                "pit box {i} s_m {} out of range [0, {total_length})",
                pb.s_m
            )));
        }
        if pb.team_id >= pit.pit_boxes.len() {
            return Err(SimError::InvalidTrack(format!(
                "pit box {i} team_id {} out of range 0..{}",
                pb.team_id,
                pit.pit_boxes.len()
            )));
        }
        if seen_teams[pb.team_id] {
            return Err(SimError::InvalidTrack(format!(
                "duplicate pit box team_id {}",
                pb.team_id
            )));
        }
        seen_teams[pb.team_id] = true;

        if !is_s_in_pit_span(pb.s_m, pit.pit_entry_s_m, pit.pit_exit_s_m) {
            return Err(SimError::InvalidTrack(format!(
                "pit box team {} s_m {} lies outside pit lane span [{}, {}]",
                pb.team_id, pb.s_m, pit.pit_entry_s_m, pit.pit_exit_s_m
            )));
        }
        let lane_dist = distance_to_polyline(pb.x, pb.y, &pit.pit_lane_points);
        if lane_dist > PIT_BOX_MAX_DIST_FROM_LANE_M {
            return Err(SimError::InvalidTrack(format!(
                "pit box team {} is {lane_dist:.2}m from pit lane polyline (max {PIT_BOX_MAX_DIST_FROM_LANE_M:.1}m)",
                pb.team_id
            )));
        }
    }

    for i in 0..pit.pit_boxes.len() {
        for j in (i + 1)..pit.pit_boxes.len() {
            let a = &pit.pit_boxes[i];
            let b = &pit.pit_boxes[j];
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let dist = (dx * dx + dy * dy).sqrt();
            let ds = wrapped_arc_distance(a.s_m, b.s_m, total_length);
            if dist < PIT_BOX_MIN_SPACING_M || ds < PIT_BOX_MIN_SPACING_M {
                return Err(SimError::InvalidTrack(format!(
                    "overlapping pit boxes for team {} and team {} (dist={dist:.2}m, ds={ds:.2}m)",
                    a.team_id, b.team_id
                )));
            }
        }
    }

    pit.pit_boxes.sort_unstable_by_key(|pb| pb.team_id);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::track::load_track_from_path;

    #[test]
    fn monza_spline_length_wrap_continuity_and_lookahead() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates dir")
            .parent()
            .expect("workspace root")
            .join("assets")
            .join("tracks")
            .join("monza.json");
        let track = load_track_from_path(&path).expect("load monza.json");
        assert!(
            (5700.0..=5900.0).contains(&track.total_length),
            "unexpected Monza length: {}",
            track.total_length
        );

        let before = track.sample_at_s(track.total_length - 0.1);
        let after = track.sample_at_s(0.1);
        let dot = before.tangent[0] * after.tangent[0] + before.tangent[1] * after.tangent[1];
        let gap = ((after.pos[0] - before.pos[0]).powi(2) + (after.pos[1] - before.pos[1]).powi(2))
            .sqrt();
        assert!(dot > 0.999, "wrap-around tangent discontinuity: dot={dot}");
        assert!(gap < 0.5, "wrap-around position gap too large: gap={gap}");

        let mut s = 0.0;
        while s < track.total_length {
            for d in [30.0_f32, 80.0, 150.0] {
                let k = track.lookahead_curvature(s, d);
                assert!(k.is_finite() && k.abs() < 0.1);
            }
            s += 25.0;
        }
    }
}
