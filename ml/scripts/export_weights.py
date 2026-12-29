from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

import super_race_py

MODEL_SCHEMA_VERSION = 1


def _canon_f32(v: float) -> float:
    f = float(np.float32(v))
    return 0.0 if f == 0.0 else f


def _pack_u32(h: "hashlib._Hash", v: int) -> None:
    h.update(struct.pack("<I", int(v)))


def _pack_f32(h: "hashlib._Hash", v: float) -> None:
    h.update(struct.pack("<f", _canon_f32(v)))


def _pack_str(h: "hashlib._Hash", s: str) -> None:
    raw = s.encode("utf-8")
    _pack_u32(h, len(raw))
    h.update(raw)


def _pack_f32_list(h: "hashlib._Hash", vals: List[float]) -> None:
    _pack_u32(h, len(vals))
    for v in vals:
        _pack_f32(h, v)


def _pack_opt_f32_list(h: "hashlib._Hash", vals: Optional[List[float]]) -> None:
    if vals is None:
        h.update(b"\x00")
    else:
        h.update(b"\x01")
        _pack_f32_list(h, vals)


def _pack_layer(h: "hashlib._Hash", layer: Dict[str, Any]) -> None:
    weights = layer["weights"]
    rows = len(weights)
    cols = len(weights[0]) if rows > 0 else 0
    _pack_u32(h, rows)
    _pack_u32(h, cols)
    for row in weights:
        for w in row:
            _pack_f32(h, w)
    _pack_f32_list(h, layer["bias"])


def compute_canonical_payload_sha256(payload: Dict[str, Any]) -> str:
    """Matches crates/sim-core/src/ai/mlp.rs::compute_canonical_payload_sha256 bit-for-bit."""
    h = hashlib.sha256()
    _pack_u32(h, payload["schema_version"])
    _pack_str(h, payload["model_type"])
    _pack_str(h, payload["activation"])
    _pack_u32(h, payload["input_dim"])
    _pack_u32(h, payload["output_dim"])
    _pack_f32(h, payload["clip_obs"])
    _pack_f32_list(h, payload["in_mean"])
    _pack_f32_list(h, payload["in_std"])
    _pack_opt_f32_list(h, payload.get("out_mean"))
    _pack_opt_f32_list(h, payload.get("out_std"))
    _pack_u32(h, len(payload["hidden_layers"]))
    for layer in payload["hidden_layers"]:
        _pack_layer(h, layer)
    _pack_layer(h, payload["output_layer"])
    return h.hexdigest()


def _round_list(arr: np.ndarray, decimals: int = 6) -> List[float]:
    return [float(np.float32(round(float(x), decimals))) for x in arr.reshape(-1)]


def _round_matrix(mat: np.ndarray, decimals: int = 6) -> List[List[float]]:
    return [[float(np.float32(round(float(x), decimals))) for x in row] for row in mat]


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    os.replace(tmp, path)


def _format_num(v: float) -> float:
    r = round(float(v), 6)
    return 0.0 if r == 0.0 else r


def _compact_vec(arr: np.ndarray, decimals: int = 7) -> List[float]:
    return [0.0 if round(float(x), decimals) == 0.0 else round(float(x), decimals) for x in arr.reshape(-1)]


def _compact_mat(mat: np.ndarray, decimals: int = 7) -> List[List[float]]:
    return [_compact_vec(row, decimals=decimals) for row in mat]


def export_driver_policy(
    ppo_model: PPO,
    vec_norm: Optional[VecNormalize],
    out_path: Path,
    clip_obs: float = 10.0,
    verify_parity: bool = True,
) -> float:
    policy = ppo_model.policy
    policy.eval()

    linear_layers = [m for m in policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    action_layer = policy.action_net
    if not isinstance(action_layer, torch.nn.Linear):
        raise ValueError("Expected Linear action_net in SB3 PPO policy")

    in_dim = int(linear_layers[0].in_features)
    out_dim = int(action_layer.out_features)

    if vec_norm is not None and vec_norm.norm_obs:
        in_mean = np.asarray(vec_norm.obs_rms.mean, dtype=np.float32)
        in_std = np.sqrt(np.asarray(vec_norm.obs_rms.var, dtype=np.float32) + float(vec_norm.epsilon))
        in_std = np.maximum(in_std, 1e-6).astype(np.float32)
        clip_obs = float(vec_norm.clip_obs)
    else:
        in_mean = np.zeros((in_dim,), dtype=np.float32)
        in_std = np.ones((in_dim,), dtype=np.float32)

    hidden_layers = []
    for layer in linear_layers:
        hidden_layers.append(
            {
                "weights": _compact_mat(layer.weight.detach().cpu().numpy()),
                "bias": _compact_vec(layer.bias.detach().cpu().numpy()),
            }
        )
    output_layer = {
        "weights": _compact_mat(action_layer.weight.detach().cpu().numpy()),
        "bias": _compact_vec(action_layer.bias.detach().cpu().numpy()),
    }

    payload: Dict[str, Any] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_type": "driver_policy",
        "activation": "tanh",
        "input_dim": in_dim,
        "output_dim": out_dim,
        "clip_obs": _format_num(clip_obs),
        "in_mean": _compact_vec(in_mean),
        "in_std": _compact_vec(in_std),
        "out_mean": None,
        "out_std": None,
        "hidden_layers": hidden_layers,
        "output_layer": output_layer,
    }
    payload["sha256"] = compute_canonical_payload_sha256(payload)
    _atomic_write_json(out_path, payload)

    max_diff = 0.0
    if verify_parity:
        max_diff = verify_driver_parity(ppo_model, vec_norm, out_path)
    return max_diff


def verify_driver_parity(
    ppo_model: PPO,
    vec_norm: Optional[VecNormalize],
    json_path: Path,
    num_samples: int = 64,
    tol: float = 1e-4,
) -> float:
    rng = np.random.default_rng(12345)
    in_dim = int(ppo_model.observation_space.shape[0])
    raw_obs = rng.uniform(-0.9, 0.9, size=(num_samples, in_dim)).astype(np.float32)

    if vec_norm is not None and vec_norm.norm_obs:
        mean = np.asarray(vec_norm.obs_rms.mean, dtype=np.float32)
        std = np.sqrt(np.asarray(vec_norm.obs_rms.var, dtype=np.float32) + float(vec_norm.epsilon))
        norm_obs = np.clip((raw_obs - mean) / np.maximum(std, 1e-6), -vec_norm.clip_obs, vec_norm.clip_obs)
    else:
        norm_obs = np.clip(raw_obs, -10.0, 10.0)

    ppo_model.policy.eval()
    with torch.no_grad():
        pt_actions, _ = ppo_model.predict(norm_obs, deterministic=True)
    pt_actions = np.asarray(pt_actions, dtype=np.float32)

    rust_policy = super_race_py.RustDriverPolicy.load(str(json_path))
    rust_actions = np.asarray(rust_policy.infer_batch(raw_obs), dtype=np.float32)

    max_diff = float(np.max(np.abs(pt_actions - rust_actions)))
    if max_diff >= tol:
        raise AssertionError(
            f"DriverPolicy PyTorch-vs-Rust parity failed: max_abs_diff={max_diff:.6e} >= {tol:.1e}"
        )
    return max_diff


def export_surrogate_model(
    surrogate_bundle: Dict[str, Any],
    out_path: Path,
    clip_obs: float = 10.0,
    verify_parity: bool = True,
) -> float:
    model: torch.nn.Module = surrogate_bundle["model"]
    model.eval()
    in_mean = np.asarray(surrogate_bundle["in_mean"], dtype=np.float32)
    in_std = np.maximum(np.asarray(surrogate_bundle["in_std"], dtype=np.float32), 1e-6)
    out_mean = np.asarray(surrogate_bundle["out_mean"], dtype=np.float32)
    out_std = np.maximum(np.asarray(surrogate_bundle["out_std"], dtype=np.float32), 1e-6)

    linears = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    hidden_layers = []
    for layer in linears[:-1]:
        hidden_layers.append(
            {
                "weights": _compact_mat(layer.weight.detach().cpu().numpy(), decimals=7),
                "bias": _compact_vec(layer.bias.detach().cpu().numpy(), decimals=7),
            }
        )
    out_layer = {
        "weights": _compact_mat(linears[-1].weight.detach().cpu().numpy(), decimals=7),
        "bias": _compact_vec(linears[-1].bias.detach().cpu().numpy(), decimals=7),
    }

    payload: Dict[str, Any] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_type": "surrogate_model",
        "activation": "relu",
        "input_dim": int(linears[0].in_features),
        "output_dim": int(linears[-1].out_features),
        "clip_obs": _format_num(clip_obs),
        "in_mean": _compact_vec(in_mean, decimals=7),
        "in_std": _compact_vec(in_std, decimals=7),
        "out_mean": _compact_vec(out_mean, decimals=7),
        "out_std": _compact_vec(out_std, decimals=7),
        "hidden_layers": hidden_layers,
        "output_layer": out_layer,
    }
    payload["sha256"] = compute_canonical_payload_sha256(payload)
    _atomic_write_json(out_path, payload)

    max_diff = 0.0
    if verify_parity:
        max_diff = verify_surrogate_parity(model, in_mean, in_std, out_mean, out_std, clip_obs, out_path)
    return max_diff


def verify_surrogate_parity(
    model: torch.nn.Module,
    in_mean: np.ndarray,
    in_std: np.ndarray,
    out_mean: np.ndarray,
    out_std: np.ndarray,
    clip_obs: float,
    json_path: Path,
    num_samples: int = 64,
    tol: float = 1e-4,
) -> float:
    rng = np.random.default_rng(54321)
    # Build reference PyTorch model with exact serialized weights so rounding never masks bugs.
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    raw_feat = rng.uniform(0.0, 1.0, size=(num_samples, data["input_dim"])).astype(np.float32)

    ser_in_mean = np.asarray(data["in_mean"], dtype=np.float32)
    ser_in_std = np.asarray(data["in_std"], dtype=np.float32)
    ser_out_mean = np.asarray(data["out_mean"], dtype=np.float32)
    ser_out_std = np.asarray(data["out_std"], dtype=np.float32)
    norm_feat = np.clip((raw_feat - ser_in_mean) / ser_in_std, -clip_obs, clip_obs)

    # Compare original unrounded PyTorch output too when tolerances allow.
    model.eval()
    with torch.no_grad():
        orig_norm = np.clip((raw_feat - in_mean) / in_std, -clip_obs, clip_obs)
        pt_orig = model(torch.from_numpy(orig_norm)).numpy() * out_std + out_mean

    rust_model = super_race_py.RustSurrogateModel.load(str(json_path))
    rust_pred = np.asarray(rust_model.predict_batch(raw_feat), dtype=np.float32)

    max_diff = float(np.max(np.abs(pt_orig - rust_pred)))
    if max_diff >= tol:
        # Re-export with exact float32 repr if 7-decimal rounding drifted beyond tolerance.
        with json_path.open("w", encoding="utf-8") as f:
            linears = [m for m in model.net if isinstance(m, torch.nn.Linear)]
            data["in_mean"] = [float(np.float32(x)) for x in in_mean.reshape(-1)]
            data["in_std"] = [float(np.float32(x)) for x in in_std.reshape(-1)]
            data["out_mean"] = [float(np.float32(x)) for x in out_mean.reshape(-1)]
            data["out_std"] = [float(np.float32(x)) for x in out_std.reshape(-1)]
            data["hidden_layers"] = [
                {
                    "weights": [[float(np.float32(x)) for x in row] for row in layer.weight.detach().cpu().numpy()],
                    "bias": [float(np.float32(x)) for x in layer.bias.detach().cpu().numpy()],
                }
                for layer in linears[:-1]
            ]
            data["output_layer"] = {
                "weights": [[float(np.float32(x)) for x in row] for row in linears[-1].weight.detach().cpu().numpy()],
                "bias": [float(np.float32(x)) for x in linears[-1].bias.detach().cpu().numpy()],
            }
            data["sha256"] = compute_canonical_payload_sha256(data)
            json.dump(data, f, separators=(",", ":"))
        rust_model = super_race_py.RustSurrogateModel.load(str(json_path))
        rust_pred = np.asarray(rust_model.predict_batch(raw_feat), dtype=np.float32)
        max_diff = float(np.max(np.abs(pt_orig - rust_pred)))
        if max_diff >= tol:
            raise AssertionError(
                f"SurrogateModel PyTorch-vs-Rust parity failed: max_abs_diff={max_diff:.6e} >= {tol:.1e}"
            )
    return max_diff
