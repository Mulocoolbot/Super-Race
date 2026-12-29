use std::path::Path;

use crate::ai::mlp::{MlpNetwork, MlpScratch, MAX_HIDDEN_WIDTH};
use crate::error::SimResult;
use crate::observation::{CarObservation, OBS_DIM};
use crate::physics::{CarAction, ACT_DIM};

pub const DRIVER_MODEL_TYPE: &str = "driver_policy";

#[derive(Debug, Clone, Default)]
pub struct DriverScratch {
    inner: MlpScratch<MAX_HIDDEN_WIDTH>,
}

#[derive(Debug, Clone)]
pub struct DriverPolicy {
    net: MlpNetwork,
}

impl DriverPolicy {
    pub fn load_from_path(path: &Path) -> SimResult<Self> {
        let net = MlpNetwork::load_from_path(
            path,
            DRIVER_MODEL_TYPE,
            OBS_DIM,
            ACT_DIM,
            MAX_HIDDEN_WIDTH,
        )?;
        Ok(Self { net })
    }

    pub fn load_from_str(json: &str) -> SimResult<Self> {
        let net =
            MlpNetwork::load_from_str(json, DRIVER_MODEL_TYPE, OBS_DIM, ACT_DIM, MAX_HIDDEN_WIDTH)?;
        Ok(Self { net })
    }

    pub fn sha256(&self) -> &str {
        self.net.sha256()
    }

    #[inline]
    pub fn infer_raw(
        &self,
        obs: &[f32; OBS_DIM],
        scratch: &mut DriverScratch,
    ) -> [f32; ACT_DIM] {
        let mut out = [0.0_f32; ACT_DIM];
        self.net.forward_into(obs, &mut out, &mut scratch.inner);
        let clamp = |v: f32, lo: f32, hi: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                0.0
            }
        };
        [
            clamp(out[0], 0.0, 1.0),
            clamp(out[1], 0.0, 1.0),
            clamp(out[2], -1.0, 1.0),
            clamp(out[3], 0.0, 1.0),
        ]
    }

    #[inline]
    pub fn infer(&self, obs: &CarObservation, scratch: &mut DriverScratch) -> CarAction {
        CarAction::from_array(self.infer_raw(&obs.values, scratch))
    }
}
