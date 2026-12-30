use std::path::Path;

use crate::ai::mlp::{MlpNetwork, MlpScratch, MAX_HIDDEN_WIDTH};
use crate::error::SimResult;
use crate::observation::{CarObservation, ExtendedCarObservation, EXT_OBS_DIM, OBS_DIM};
use crate::physics::{CarAction, ACT_DIM};

pub const DRIVER_MODEL_TYPE: &str = "driver_policy";

#[derive(Debug, Clone, Default)]
pub struct DriverScratch {
    inner: MlpScratch<MAX_HIDDEN_WIDTH>,
}

#[derive(Debug, Clone)]
pub struct DriverPolicy {
    net: MlpNetwork,
    input_dim: usize,
}

impl DriverPolicy {
    pub fn load_from_path(path: &Path) -> SimResult<Self> {
        match MlpNetwork::load_from_path(
            path,
            DRIVER_MODEL_TYPE,
            OBS_DIM,
            ACT_DIM,
            MAX_HIDDEN_WIDTH,
        ) {
            Ok(net) => Ok(Self {
                net,
                input_dim: OBS_DIM,
            }),
            Err(_) => {
                let net = MlpNetwork::load_from_path(
                    path,
                    DRIVER_MODEL_TYPE,
                    EXT_OBS_DIM,
                    ACT_DIM,
                    MAX_HIDDEN_WIDTH,
                )?;
                Ok(Self {
                    net,
                    input_dim: EXT_OBS_DIM,
                })
            }
        }
    }

    pub fn load_from_str(json: &str) -> SimResult<Self> {
        match MlpNetwork::load_from_str(json, DRIVER_MODEL_TYPE, OBS_DIM, ACT_DIM, MAX_HIDDEN_WIDTH)
        {
            Ok(net) => Ok(Self {
                net,
                input_dim: OBS_DIM,
            }),
            Err(_) => {
                let net = MlpNetwork::load_from_str(
                    json,
                    DRIVER_MODEL_TYPE,
                    EXT_OBS_DIM,
                    ACT_DIM,
                    MAX_HIDDEN_WIDTH,
                )?;
                Ok(Self {
                    net,
                    input_dim: EXT_OBS_DIM,
                })
            }
        }
    }

    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    pub fn sha256(&self) -> &str {
        self.net.sha256()
    }

    #[inline]
    pub fn infer_raw(&self, obs: &[f32; OBS_DIM], scratch: &mut DriverScratch) -> [f32; ACT_DIM] {
        let mut out = [0.0_f32; ACT_DIM];
        if self.input_dim == OBS_DIM {
            self.net.forward_into(obs, &mut out, &mut scratch.inner);
        } else {
            let mut ext = [0.0_f32; EXT_OBS_DIM];
            ext[..OBS_DIM].copy_from_slice(obs);
            ext[OBS_DIM] = 1.0; // no hazard within 150 m
            ext[36] = 1.0; // undamaged downforce ratio
            ext[37] = 1.0; // sea-level air density
            self.net.forward_into(&ext, &mut out, &mut scratch.inner);
        }
        clamp_action(out)
    }

    /// Zero-alloc inference over `ExtendedCarObservation` with backward-compatible projection
    /// for Sprint 2 (`OBS_DIM = 31`) weights.
    #[inline]
    pub fn infer_extended(
        &self,
        obs: &ExtendedCarObservation,
        scratch: &mut DriverScratch,
    ) -> CarAction {
        let mut out = [0.0_f32; ACT_DIM];
        if self.input_dim == EXT_OBS_DIM {
            self.net
                .forward_into(&obs.values, &mut out, &mut scratch.inner);
        } else {
            self.net
                .forward_into(&obs.values[..OBS_DIM], &mut out, &mut scratch.inner);
        }
        CarAction::from_array(clamp_action(out))
    }

    #[inline]
    pub fn infer(&self, obs: &CarObservation, scratch: &mut DriverScratch) -> CarAction {
        CarAction::from_array(self.infer_raw(&obs.values, scratch))
    }
}

#[inline]
fn clamp_action(out: [f32; ACT_DIM]) -> [f32; ACT_DIM] {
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
