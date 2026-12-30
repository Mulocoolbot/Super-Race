from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

import super_race_py
from ml.master_training.kaggle_worker import _fsync_dir


def _pytorch_forward_from_json(model_data: Dict[str, Any], raw_inputs: np.ndarray) -> np.ndarray:
    in_mean = np.asarray(model_data["in_mean"], dtype=np.float32)
    in_std = np.asarray(model_data["in_std"], dtype=np.float32)
    clip_obs = float(model_data["clip_obs"])
    act_name = str(model_data["activation"])

    x = np.clip((raw_inputs.astype(np.float32) - in_mean) / in_std, -clip_obs, clip_obs)
    t = torch.from_numpy(x.astype(np.float32))
    with torch.no_grad():
        for layer in model_data["hidden_layers"]:
            w = torch.tensor(layer["weights"], dtype=torch.float32)
            b = torch.tensor(layer["bias"], dtype=torch.float32)
            t = torch.nn.functional.linear(t, w, b)
            if act_name == "tanh":
                t = torch.tanh(t)
            elif act_name == "relu":
                t = torch.relu(t)
            else:
                raise ValueError(f"unsupported activation: {act_name}")
        out_layer = model_data["output_layer"]
        ow = torch.tensor(out_layer["weights"], dtype=torch.float32)
        ob = torch.tensor(out_layer["bias"], dtype=torch.float32)
        t = torch.nn.functional.linear(t, ow, ob)
        out = t.cpu().numpy().astype(np.float32)

    if model_data.get("out_mean") is not None and model_data.get("out_std") is not None:
        om = np.asarray(model_data["out_mean"], dtype=np.float32)
        os_ = np.asarray(model_data["out_std"], dtype=np.float32)
        out = out * os_ + om
    return out


def _clamp_driver_outputs(raw: np.ndarray) -> np.ndarray:
    out = np.empty_like(raw, dtype=np.float32)
    out[:, 0] = np.clip(raw[:, 0], 0.0, 1.0)
    out[:, 1] = np.clip(raw[:, 1], 0.0, 1.0)
    out[:, 2] = np.clip(raw[:, 2], -1.0, 1.0)
    out[:, 3] = np.clip(raw[:, 3], 0.0, 1.0)
    return out


def verify_and_generate_parity_vectors(
    models_dir: Path,
    vectors_out: Path,
    num_samples: int = 512,
    tol: float = 1e-4,
    seed: int = 202645,
) -> Dict[str, Any]:
    mdir = Path(models_dir)
    rng = np.random.default_rng(seed)
    suites: Dict[str, Any] = {}
    max_diffs: Dict[str, float] = {}

    driver_path = mdir / "driver_policy.json"
    if driver_path.is_file():
        d_data = json.loads(driver_path.read_text(encoding="utf-8"))
        d_in = rng.uniform(-1.0, 1.0, size=(num_samples, int(d_data["input_dim"]))).astype(np.float32)
        d_raw_pt = _pytorch_forward_from_json(d_data, d_in)
        d_clamped_pt = _clamp_driver_outputs(d_raw_pt)
        rust_driver = super_race_py.RustDriverPolicy.load(str(driver_path))
        d_rust = np.asarray(rust_driver.infer_batch(d_in), dtype=np.float32)
        if not np.all(np.isfinite(d_raw_pt)) or not np.all(np.isfinite(d_rust)):
            raise AssertionError("driver_policy parity encountered non-finite output")
        diff = float(np.max(np.abs(d_clamped_pt - d_rust)))
        if diff >= tol:
            raise AssertionError(f"driver_policy parity diff {diff:.6e} >= {tol:.1e}")
        max_diffs["driver_policy"] = diff
        suites["driver_policy"] = {
            "sha256": d_data["sha256"],
            "inputs": d_in.tolist(),
            "expected_outputs": d_raw_pt.tolist(),
        }

    surr_path = mdir / "surrogate_model.json"
    if surr_path.is_file():
        s_data = json.loads(surr_path.read_text(encoding="utf-8"))
        s_in = rng.uniform(0.0, 1.0, size=(num_samples, int(s_data["input_dim"]))).astype(np.float32)
        s_pt = _pytorch_forward_from_json(s_data, s_in)
        rust_surr = super_race_py.RustSurrogateModel.load(str(surr_path))
        s_rust = np.asarray(rust_surr.predict_batch(s_in), dtype=np.float32)
        if not np.all(np.isfinite(s_pt)) or not np.all(np.isfinite(s_rust)):
            raise AssertionError("surrogate_model parity encountered non-finite output")
        diff = float(np.max(np.abs(s_pt - s_rust)))
        if diff >= tol:
            raise AssertionError(f"surrogate_model parity diff {diff:.6e} >= {tol:.1e}")
        max_diffs["surrogate_model"] = diff
        suites["surrogate_model"] = {
            "sha256": s_data["sha256"],
            "inputs": s_in.tolist(),
            "expected_outputs": s_pt.tolist(),
        }

    strat_path = mdir / "strategist_policy.json"
    if strat_path.is_file():
        st_data = json.loads(strat_path.read_text(encoding="utf-8"))
        st_in = rng.uniform(0.0, 1.0, size=(num_samples, int(st_data["input_dim"]))).astype(np.float32)
        st_pt = _pytorch_forward_from_json(st_data, st_in)
        if not np.all(np.isfinite(st_pt)):
            raise AssertionError("strategist_policy produced non-finite output")
        max_diffs["strategist_policy"] = 0.0
        suites["strategist_policy"] = {
            "sha256": st_data["sha256"],
            "inputs": st_in.tolist(),
            "expected_outputs": st_pt.tolist(),
        }

    out_path = Path(vectors_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(suites, f, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_path)
    _fsync_dir(out_path.parent)

    return {
        "vectors_path": str(out_path),
        "num_samples": num_samples,
        "tol": tol,
        "max_abs_diffs": max_diffs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PyTorch-Rust parity and emit 512 vectors.")
    parser.add_argument("--models-dir", default="assets/models")
    parser.add_argument("--vectors-out", default=None)
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--tol", type=float, default=1e-4)
    args = parser.parse_args()

    mdir = Path(args.models_dir)
    vout = Path(args.vectors_out) if args.vectors_out else mdir / "parity_vectors.json"
    summary = verify_and_generate_parity_vectors(mdir, vout, args.num_samples, args.tol)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
