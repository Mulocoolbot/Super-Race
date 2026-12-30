from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ml.master_training.kaggle_worker import _fsync_dir
from ml.scripts.export_weights import MODEL_SCHEMA_VERSION, compute_canonical_payload_sha256


def _to_f32_list(vals: Any) -> list[float]:
    return [float(np.float32(x)) for x in vals]


def _normalize_model_payload(raw: Dict[str, Any]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_type": str(raw["model_type"]),
        "activation": str(raw["activation"]),
        "input_dim": int(raw["input_dim"]),
        "output_dim": int(raw["output_dim"]),
        "clip_obs": float(np.float32(raw.get("clip_obs", 10.0))),
        "in_mean": _to_f32_list(raw["in_mean"]),
        "in_std": _to_f32_list(raw["in_std"]),
        "out_mean": None if raw.get("out_mean") is None else _to_f32_list(raw["out_mean"]),
        "out_std": None if raw.get("out_std") is None else _to_f32_list(raw["out_std"]),
        "hidden_layers": [
            {
                "weights": [_to_f32_list(row) for row in layer["weights"]],
                "bias": _to_f32_list(layer["bias"]),
            }
            for layer in raw["hidden_layers"]
        ],
        "output_layer": {
            "weights": [_to_f32_list(row) for row in raw["output_layer"]["weights"]],
            "bias": _to_f32_list(raw["output_layer"]["bias"]),
        },
    }
    payload["sha256"] = compute_canonical_payload_sha256(payload)
    return payload


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)
    return hashlib.sha256(raw).hexdigest()


def export_all_models(
    export_dir: Path,
    driver_payload: Dict[str, Any],
    surrogate_payload: Dict[str, Any],
    strategist_payload: Dict[str, Any],
    *,
    certified: bool,
    consecutive_cert_batches: int,
    generation: int,
    difficulty_calibration: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    out_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    driver_signed = _normalize_model_payload(driver_payload)
    surrogate_signed = _normalize_model_payload(surrogate_payload)
    strategist_signed = _normalize_model_payload(strategist_payload)

    driver_file_sha = _atomic_write_json(out_dir / "driver_policy.json", driver_signed)
    surrogate_file_sha = _atomic_write_json(out_dir / "surrogate_model.json", surrogate_signed)
    strategist_file_sha = _atomic_write_json(out_dir / "strategist_policy.json", strategist_signed)

    manifest: Dict[str, Any] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "exported_at_unix": time.time(),
        "generation": int(generation),
        "certified": bool(certified),
        "consecutive_cert_batches": int(consecutive_cert_batches),
        "difficulty_calibration": difficulty_calibration
        or {
            "hard": {"tau": 0.05, "lag_laps": 0},
            "medium": {"tau": 0.45, "lag_laps": 1},
            "easy": {"tau": 1.10, "lag_laps": 2},
        },
        "models": {
            "driver_policy.json": {
                "payload_sha256": driver_signed["sha256"],
                "file_sha256": driver_file_sha,
                "input_dim": driver_signed["input_dim"],
                "output_dim": driver_signed["output_dim"],
                "activation": driver_signed["activation"],
            },
            "surrogate_model.json": {
                "payload_sha256": surrogate_signed["sha256"],
                "file_sha256": surrogate_file_sha,
                "input_dim": surrogate_signed["input_dim"],
                "output_dim": surrogate_signed["output_dim"],
                "activation": surrogate_signed["activation"],
            },
            "strategist_policy.json": {
                "payload_sha256": strategist_signed["sha256"],
                "file_sha256": strategist_file_sha,
                "input_dim": strategist_signed["input_dim"],
                "output_dim": strategist_signed["output_dim"],
                "activation": strategist_signed["activation"],
            },
        },
    }
    _atomic_write_json(out_dir / "model_manifest.json", manifest)
    return manifest


def _load_payload_from_checkpoint(checkpoint_dir: Path, name: str) -> Dict[str, Any]:
    path = checkpoint_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"missing checkpoint artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Atomically export Sprint 4.5 models.")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--export-dir", default="assets/models")
    parser.add_argument("--certified", action="store_true")
    parser.add_argument("--consecutive-batches", type=int, default=0)
    parser.add_argument("--generation", type=int, default=0)
    args = parser.parse_args()

    cdir = Path(args.checkpoint_dir)
    manifest = export_all_models(
        Path(args.export_dir),
        _load_payload_from_checkpoint(cdir, "driver_policy.json"),
        _load_payload_from_checkpoint(cdir, "surrogate_model.json"),
        _load_payload_from_checkpoint(cdir, "strategist_policy.json"),
        certified=args.certified,
        consecutive_cert_batches=args.consecutive_batches,
        generation=args.generation,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
