use std::fs;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{SimError, SimResult};

pub const MODEL_SCHEMA_VERSION: u32 = 1;
pub const MAX_HIDDEN_WIDTH: usize = 128;
pub const MAX_HIDDEN_LAYERS: usize = 16;
pub const MAX_MODEL_FILE_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlpActivation {
    Tanh,
    Relu,
}

impl MlpActivation {
    fn parse(s: &str) -> SimResult<Self> {
        match s {
            "tanh" => Ok(Self::Tanh),
            "relu" => Ok(Self::Relu),
            other => Err(SimError::InvalidModel(format!(
                "unsupported activation '{other}', expected 'tanh' or 'relu'"
            ))),
        }
    }

    #[inline]
    fn apply(self, x: f32) -> f32 {
        match self {
            Self::Tanh => x.tanh(),
            Self::Relu => x.max(0.0),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DenseLayer {
    pub weights: Vec<Vec<f32>>,
    pub bias: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelFile {
    pub schema_version: u32,
    pub model_type: String,
    pub activation: String,
    pub input_dim: usize,
    pub output_dim: usize,
    pub clip_obs: f32,
    pub in_mean: Vec<f32>,
    pub in_std: Vec<f32>,
    #[serde(default)]
    pub out_mean: Option<Vec<f32>>,
    #[serde(default)]
    pub out_std: Option<Vec<f32>>,
    pub hidden_layers: Vec<DenseLayer>,
    pub output_layer: DenseLayer,
    pub sha256: String,
}

#[derive(Debug, Clone)]
struct FlatLayer {
    in_dim: usize,
    out_dim: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
}

impl FlatLayer {
    fn from_dense(layer: &DenseLayer, expected_in: usize, label: &str) -> SimResult<Self> {
        let out_dim = layer.bias.len();
        if out_dim == 0 || layer.weights.len() != out_dim {
            return Err(SimError::InvalidModel(format!(
                "{label}: weights rows ({}) must match non-zero bias len ({out_dim})",
                layer.weights.len()
            )));
        }
        let mut weights = Vec::with_capacity(out_dim * expected_in);
        for (r, row) in layer.weights.iter().enumerate() {
            if row.len() != expected_in {
                return Err(SimError::InvalidModel(format!(
                    "{label}: row {r} len ({}) != expected input dim ({expected_in})",
                    row.len()
                )));
            }
            for &w in row {
                if !w.is_finite() {
                    return Err(SimError::InvalidModel(format!(
                        "{label}: non-finite weight at row {r}"
                    )));
                }
                weights.push(w);
            }
        }
        for (r, &b) in layer.bias.iter().enumerate() {
            if !b.is_finite() {
                return Err(SimError::InvalidModel(format!(
                    "{label}: non-finite bias at index {r}"
                )));
            }
        }
        Ok(Self {
            in_dim: expected_in,
            out_dim,
            weights,
            bias: layer.bias.clone(),
        })
    }

    #[inline]
    fn forward(&self, input: &[f32], output: &mut [f32], activation: Option<MlpActivation>) {
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        for r in 0..out_dim {
            let row = &self.weights[r * in_dim..(r + 1) * in_dim];
            // 4-lane accumulator break dependency chains so LLVM auto-vectorizes cleanly.
            let mut s0 = 0.0_f32;
            let mut s1 = 0.0_f32;
            let mut s2 = 0.0_f32;
            let mut s3 = 0.0_f32;
            let mut chunks_w = row.chunks_exact(4);
            let mut chunks_x = input[..in_dim].chunks_exact(4);
            for (cw, cx) in chunks_w.by_ref().zip(chunks_x.by_ref()) {
                s0 += cw[0] * cx[0];
                s1 += cw[1] * cx[1];
                s2 += cw[2] * cx[2];
                s3 += cw[3] * cx[3];
            }
            let mut acc = self.bias[r] + ((s0 + s1) + (s2 + s3));
            for (&w, &x) in chunks_w.remainder().iter().zip(chunks_x.remainder().iter()) {
                acc += w * x;
            }
            output[r] = match activation {
                Some(act) => act.apply(acc),
                None => acc,
            };
        }
    }
}

#[derive(Debug, Clone)]
pub struct MlpScratch<const W: usize> {
    buf_a: [f32; W],
    buf_b: [f32; W],
}

impl<const W: usize> Default for MlpScratch<W> {
    fn default() -> Self {
        Self {
            buf_a: [0.0; W],
            buf_b: [0.0; W],
        }
    }
}

#[derive(Debug, Clone)]
pub struct MlpNetwork {
    model_type: String,
    activation: MlpActivation,
    input_dim: usize,
    output_dim: usize,
    clip_obs: f32,
    in_mean: Vec<f32>,
    in_inv_std: Vec<f32>,
    out_mean: Option<Vec<f32>>,
    out_std: Option<Vec<f32>>,
    hidden_layers: Vec<FlatLayer>,
    output_layer: FlatLayer,
    sha256: String,
}

impl MlpNetwork {
    pub fn load_from_path(
        path: &Path,
        expected_type: &str,
        expected_in: usize,
        expected_out: usize,
        max_width: usize,
    ) -> SimResult<Self> {
        let raw = path.to_string_lossy();
        if raw.is_empty()
            || raw.contains('\0')
            || raw.contains("..")
            || path.components().any(|c| matches!(c, Component::ParentDir))
        {
            return Err(SimError::InvalidPath(format!(
                "invalid or unsafe model path: {}",
                path.display()
            )));
        }
        let meta = fs::metadata(path)?;
        if meta.len() > MAX_MODEL_FILE_BYTES {
            return Err(SimError::InvalidModel(format!(
                "model file size {} exceeds limit {} bytes",
                meta.len(),
                MAX_MODEL_FILE_BYTES
            )));
        }
        let json = fs::read_to_string(path)?;
        Self::load_from_str(&json, expected_type, expected_in, expected_out, max_width)
    }

    pub fn load_from_str(
        json: &str,
        expected_type: &str,
        expected_in: usize,
        expected_out: usize,
        max_width: usize,
    ) -> SimResult<Self> {
        let file: ModelFile = serde_json::from_str(json)?;
        Self::from_model_file(file, expected_type, expected_in, expected_out, max_width)
    }

    pub fn from_model_file(
        file: ModelFile,
        expected_type: &str,
        expected_in: usize,
        expected_out: usize,
        max_width: usize,
    ) -> SimResult<Self> {
        if file.schema_version != MODEL_SCHEMA_VERSION {
            return Err(SimError::InvalidModel(format!(
                "unsupported schema_version {}, expected {MODEL_SCHEMA_VERSION}",
                file.schema_version
            )));
        }
        if file.model_type != expected_type {
            return Err(SimError::InvalidModel(format!(
                "model_type mismatch: got '{}', expected '{expected_type}'",
                file.model_type
            )));
        }
        let activation = MlpActivation::parse(&file.activation)?;

        if file.input_dim != expected_in || file.output_dim != expected_out {
            return Err(SimError::InvalidModel(format!(
                "dimension mismatch: got ({}, {}), expected ({expected_in}, {expected_out})",
                file.input_dim, file.output_dim
            )));
        }
        if file.input_dim > max_width || file.output_dim > max_width {
            return Err(SimError::InvalidModel(format!(
                "io dimensions ({}, {}) exceed scratch width {max_width}",
                file.input_dim, file.output_dim
            )));
        }
        if !file.clip_obs.is_finite() || file.clip_obs <= 0.0 {
            return Err(SimError::InvalidModel(format!(
                "clip_obs must be finite and > 0.0, got {}",
                file.clip_obs
            )));
        }

        validate_finite_vec(&file.in_mean, expected_in, "in_mean")?;
        validate_positive_finite_vec(&file.in_std, expected_in, "in_std")?;

        match (&file.out_mean, &file.out_std) {
            (Some(om), Some(os)) => {
                validate_finite_vec(om, expected_out, "out_mean")?;
                validate_positive_finite_vec(os, expected_out, "out_std")?;
            }
            (None, None) => {}
            _ => {
                return Err(SimError::InvalidModel(
                    "out_mean and out_std must both be present or both omitted".into(),
                ));
            }
        }

        if file.hidden_layers.is_empty() {
            return Err(SimError::InvalidModel(
                "model must define at least one hidden layer".into(),
            ));
        }
        if file.hidden_layers.len() > MAX_HIDDEN_LAYERS {
            return Err(SimError::InvalidModel(format!(
                "hidden_layers len ({}) exceeds maximum ({MAX_HIDDEN_LAYERS})",
                file.hidden_layers.len()
            )));
        }

        let mut hidden_layers = Vec::with_capacity(file.hidden_layers.len());
        let mut prev_dim = expected_in;
        for (idx, layer) in file.hidden_layers.iter().enumerate() {
            let label = format!("hidden_layers[{idx}]");
            let flat = FlatLayer::from_dense(layer, prev_dim, &label)?;
            if flat.out_dim > max_width || flat.out_dim > MAX_HIDDEN_WIDTH {
                return Err(SimError::InvalidModel(format!(
                    "{label}: width {} exceeds max scratch width {}",
                    flat.out_dim,
                    max_width.min(MAX_HIDDEN_WIDTH)
                )));
            }
            prev_dim = flat.out_dim;
            hidden_layers.push(flat);
        }

        let output_layer = FlatLayer::from_dense(&file.output_layer, prev_dim, "output_layer")?;
        if output_layer.out_dim != expected_out {
            return Err(SimError::InvalidModel(format!(
                "output_layer out_dim ({}) != expected ({expected_out})",
                output_layer.out_dim
            )));
        }

        let computed_sha = compute_canonical_payload_sha256(&file);
        if file.sha256.len() != 64 || !file.sha256.eq_ignore_ascii_case(&computed_sha) {
            return Err(SimError::InvalidModel(format!(
                "sha256 mismatch: file has '{}', computed '{computed_sha}'",
                file.sha256
            )));
        }

        let in_inv_std = file.in_std.iter().map(|&s| 1.0 / s).collect();

        Ok(Self {
            model_type: file.model_type,
            activation,
            input_dim: file.input_dim,
            output_dim: file.output_dim,
            clip_obs: file.clip_obs,
            in_mean: file.in_mean,
            in_inv_std,
            out_mean: file.out_mean,
            out_std: file.out_std,
            hidden_layers,
            output_layer,
            sha256: computed_sha,
        })
    }

    pub fn model_type(&self) -> &str {
        &self.model_type
    }

    pub fn activation(&self) -> MlpActivation {
        self.activation
    }

    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    pub fn output_dim(&self) -> usize {
        self.output_dim
    }

    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Zero-allocation forward pass using caller-provided fixed scratch buffers.
    pub fn forward_into<const W: usize>(
        &self,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut MlpScratch<W>,
    ) {
        debug_assert_eq!(input.len(), self.input_dim);
        debug_assert_eq!(output.len(), self.output_dim);
        debug_assert!(self.input_dim <= W);

        let clip = self.clip_obs;
        for i in 0..self.input_dim {
            let x = if input[i].is_finite() { input[i] } else { 0.0 };
            let z = (x - self.in_mean[i]) * self.in_inv_std[i];
            scratch.buf_a[i] = z.clamp(-clip, clip);
        }

        let mut use_a_as_src = true;
        for layer in &self.hidden_layers {
            if use_a_as_src {
                layer.forward(
                    &scratch.buf_a[..layer.in_dim],
                    &mut scratch.buf_b[..layer.out_dim],
                    Some(self.activation),
                );
            } else {
                layer.forward(
                    &scratch.buf_b[..layer.in_dim],
                    &mut scratch.buf_a[..layer.out_dim],
                    Some(self.activation),
                );
            }
            use_a_as_src = !use_a_as_src;
        }

        let last_src = if use_a_as_src {
            &scratch.buf_a[..self.output_layer.in_dim]
        } else {
            &scratch.buf_b[..self.output_layer.in_dim]
        };
        self.output_layer.forward(last_src, output, None);

        if let (Some(om), Some(os)) = (&self.out_mean, &self.out_std) {
            for i in 0..self.output_dim {
                output[i] = output[i] * os[i] + om[i];
            }
        }
    }
}

fn validate_finite_vec(v: &[f32], expected_len: usize, label: &str) -> SimResult<()> {
    if v.len() != expected_len {
        return Err(SimError::InvalidModel(format!(
            "{label}: len ({}) != expected ({expected_len})",
            v.len()
        )));
    }
    for (i, &x) in v.iter().enumerate() {
        if !x.is_finite() {
            return Err(SimError::InvalidModel(format!(
                "{label}: non-finite value at index {i}"
            )));
        }
    }
    Ok(())
}

fn validate_positive_finite_vec(v: &[f32], expected_len: usize, label: &str) -> SimResult<()> {
    validate_finite_vec(v, expected_len, label)?;
    for (i, &x) in v.iter().enumerate() {
        if x < 1e-6 || !(1.0 / x).is_finite() {
            return Err(SimError::InvalidModel(format!(
                "{label}: value at index {i} must be >= 1e-6 with finite reciprocal, got {x}"
            )));
        }
    }
    Ok(())
}

#[inline]
fn hash_u32(hasher: &mut Sha256, v: u32) {
    hasher.update(v.to_le_bytes());
}

#[inline]
fn hash_f32(hasher: &mut Sha256, v: f32) {
    let canon = if v == 0.0 { 0.0_f32 } else { v };
    hasher.update(canon.to_le_bytes());
}

fn hash_str(hasher: &mut Sha256, s: &str) {
    hash_u32(hasher, s.len() as u32);
    hasher.update(s.as_bytes());
}

fn hash_f32_slice(hasher: &mut Sha256, values: &[f32]) {
    hash_u32(hasher, values.len() as u32);
    for &v in values {
        hash_f32(hasher, v);
    }
}

fn hash_opt_f32_slice(hasher: &mut Sha256, values: &Option<Vec<f32>>) {
    match values {
        Some(v) => {
            hasher.update([1_u8]);
            hash_f32_slice(hasher, v);
        }
        None => {
            hasher.update([0_u8]);
        }
    }
}

fn hash_dense_layer(hasher: &mut Sha256, layer: &DenseLayer) {
    let rows = layer.weights.len() as u32;
    let cols = layer.weights.first().map(|r| r.len() as u32).unwrap_or(0);
    hash_u32(hasher, rows);
    hash_u32(hasher, cols);
    for row in &layer.weights {
        for &w in row {
            hash_f32(hasher, w);
        }
    }
    hash_f32_slice(hasher, &layer.bias);
}

/// Computes the deterministic canonical binary SHA-256 hex digest over all model
/// payload fields excluding `sha256`. Python `export_weights.py` uses the exact same layout.
pub fn compute_canonical_payload_sha256(file: &ModelFile) -> String {
    let mut hasher = Sha256::new();
    hash_u32(&mut hasher, file.schema_version);
    hash_str(&mut hasher, &file.model_type);
    hash_str(&mut hasher, &file.activation);
    hash_u32(&mut hasher, file.input_dim as u32);
    hash_u32(&mut hasher, file.output_dim as u32);
    hash_f32(&mut hasher, file.clip_obs);
    hash_f32_slice(&mut hasher, &file.in_mean);
    hash_f32_slice(&mut hasher, &file.in_std);
    hash_opt_f32_slice(&mut hasher, &file.out_mean);
    hash_opt_f32_slice(&mut hasher, &file.out_std);
    hash_u32(&mut hasher, file.hidden_layers.len() as u32);
    for layer in &file.hidden_layers {
        hash_dense_layer(&mut hasher, layer);
    }
    hash_dense_layer(&mut hasher, &file.output_layer);

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}
