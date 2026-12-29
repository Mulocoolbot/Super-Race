use std::path::Path;

use crate::ai::mlp::{MlpNetwork, MlpScratch};
use crate::error::SimResult;
use crate::tyres::TyreCompound;

pub const SURROGATE_MODEL_TYPE: &str = "surrogate_model";
pub const SURROGATE_IN_DIM: usize = 14;
pub const SURROGATE_OUT_DIM: usize = 3;
pub const SURROGATE_MAX_WIDTH: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurrogatePrediction {
    pub expected_lap_time_sec: f32,
    pub expected_wear_delta: f32,
    pub expected_tyre_temp_delta: f32,
}

#[derive(Debug, Clone, Default)]
pub struct SurrogateScratch {
    inner: MlpScratch<SURROGATE_MAX_WIDTH>,
}

#[derive(Debug, Clone)]
pub struct SurrogateModel {
    net: MlpNetwork,
}

/// Encodes strategist features into the fixed 14D surrogate input vector:
/// - `0..5`: compound one-hot `[Soft, Medium, Hard, Intermediate, FullWet]`
/// - `5`: `track_temp_c / 65.0`
/// - `6`: `track_wetness`
/// - `7`: `initial_wear` (`0.0` fresh .. `1.0` depleted)
/// - `8`: `fuel_kg / 110.0`
/// - `9..14`: `style_vec[0..5]`
pub fn encode_surrogate_features(
    compound: TyreCompound,
    track_temp_c: f32,
    track_wetness: f32,
    initial_wear: f32,
    fuel_kg: f32,
    style_vec: [f32; 5],
) -> [f32; SURROGATE_IN_DIM] {
    let mut feat = [0.0_f32; SURROGATE_IN_DIM];
    let comp_idx = match compound {
        TyreCompound::Soft => 0,
        TyreCompound::Medium => 1,
        TyreCompound::Hard => 2,
        TyreCompound::Intermediate => 3,
        TyreCompound::FullWet => 4,
    };
    feat[comp_idx] = 1.0;
    let unit = |v: f32| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    feat[5] = unit(track_temp_c / 65.0);
    feat[6] = unit(track_wetness);
    feat[7] = unit(initial_wear);
    feat[8] = unit(fuel_kg / 110.0);
    for i in 0..5 {
        feat[9 + i] = unit(style_vec[i]);
    }
    feat
}

impl SurrogateModel {
    pub fn load_from_path(path: &Path) -> SimResult<Self> {
        let net = MlpNetwork::load_from_path(
            path,
            SURROGATE_MODEL_TYPE,
            SURROGATE_IN_DIM,
            SURROGATE_OUT_DIM,
            SURROGATE_MAX_WIDTH,
        )?;
        Ok(Self { net })
    }

    pub fn load_from_str(json: &str) -> SimResult<Self> {
        let net = MlpNetwork::load_from_str(
            json,
            SURROGATE_MODEL_TYPE,
            SURROGATE_IN_DIM,
            SURROGATE_OUT_DIM,
            SURROGATE_MAX_WIDTH,
        )?;
        Ok(Self { net })
    }

    pub fn sha256(&self) -> &str {
        self.net.sha256()
    }

    #[inline]
    pub fn predict_raw(
        &self,
        features: &[f32; SURROGATE_IN_DIM],
        scratch: &mut SurrogateScratch,
    ) -> [f32; SURROGATE_OUT_DIM] {
        let mut out = [0.0_f32; SURROGATE_OUT_DIM];
        self.net
            .forward_into(features, &mut out, &mut scratch.inner);
        out
    }

    #[inline]
    pub fn predict(
        &self,
        features: &[f32; SURROGATE_IN_DIM],
        scratch: &mut SurrogateScratch,
    ) -> SurrogatePrediction {
        let raw = self.predict_raw(features, scratch);
        let finite_or = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        SurrogatePrediction {
            expected_lap_time_sec: finite_or(raw[0], 90.0).clamp(60.0, 220.0),
            expected_wear_delta: finite_or(raw[1], 0.03).clamp(0.0, 0.50),
            expected_tyre_temp_delta: finite_or(raw[2], 0.0).clamp(-45.0, 65.0),
        }
    }
}
