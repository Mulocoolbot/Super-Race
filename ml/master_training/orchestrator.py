from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pyarrow.parquet as pq
import torch
import yaml

from ml.broadcast.srr_reader import SrrFormatError, verify_srr_archive
from ml.master_training.certification_gate import run_certification_gate
from ml.master_training.checkpoint_store import CheckpointStore
from ml.master_training.export_models import export_all_models
from ml.master_training.harvest_replays import harvest_replays
from ml.master_training.kaggle_offload import run_dry_run as run_kaggle_dry_run
from ml.master_training.racer_trainer import RacerTrainer
from ml.master_training.strategist_trainer import StrategistTrainer
from ml.master_training.verify_parity import verify_and_generate_parity_vectors

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def _load_config(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _snapshot_dir_fingerprints(target: Path) -> Dict[str, Dict[str, Any]]:
    if not target.exists():
        return {}
    snap: Dict[str, Dict[str, Any]] = {}
    for p in sorted(target.rglob("*"), key=lambda x: x.relative_to(target).as_posix()):
        if not p.is_file():
            continue
        rel = p.relative_to(target).as_posix()
        st = p.stat()
        h = hashlib.sha256()
        with p.open("rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        snap[rel] = {
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "sha256": h.hexdigest(),
        }
    return snap


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _rust_env(extra: Dict[str, str] | None = None) -> Dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:/opt/homebrew/bin:{env.get('PATH', '')}"
    if extra:
        env.update(extra)
    return env


def run_dry_run_mode(config: Dict[str, Any]) -> int:
    assets_dir = REPO_ROOT / str(config["paths"]["assets_dir"])
    models_dir = REPO_ROOT / str(config["paths"]["models_dir"])
    tracks = sorted((assets_dir / "tracks").glob("*.json"))
    summary = {
        "dry_run": True,
        "schema_version": config.get("schema_version"),
        "production_run_dir": config["paths"]["production_run_dir"],
        "smoke_run_dir": config["paths"]["smoke_run_dir"],
        "assets_dir_exists": assets_dir.is_dir(),
        "models_dir_exists": models_dir.is_dir(),
        "track_count": len(tracks),
        "calendar_exists": (assets_dir / "calendar.json").is_file(),
        "driver_policy_exists": (models_dir / "driver_policy.json").is_file(),
        "surrogate_model_exists": (models_dir / "surrogate_model.json").is_file(),
        "production_dirs_modified": False,
    }
    if len(tracks) != 24 or not summary["calendar_exists"]:
        raise RuntimeError(f"dry-run validation failed: {summary}")
    print(json.dumps(summary, indent=2))
    return 0


def run_local_or_kaggle(
    config: Dict[str, Any],
    mode: str,
    device: str,
    chunk_minutes: float,
    max_threads: int,
) -> int:
    torch.set_num_threads(max(1, max_threads))
    run_dir = REPO_ROOT / str(config["paths"]["production_run_dir"])
    assets_dir = REPO_ROOT / str(config["paths"]["assets_dir"])
    models_dir = REPO_ROOT / str(config["paths"]["models_dir"])
    store = CheckpointStore(run_dir)
    prev_state, recovered = store.load_or_recover_champion()
    generation = int(prev_state.get("generation", 0)) if prev_state else 0
    consecutive = int(prev_state.get("consecutive_cert_batches", 0)) if prev_state else 0
    local_stall_gens = int(prev_state.get("local_stall_gens", 0)) if prev_state else 0
    failures: List[Dict[str, Any]] = []

    racer = RacerTrainer(config, assets_dir, device=device)
    init_driver = store.champion_dir / "driver_policy.json"
    if init_driver.is_file():
        racer.warm_start_from_json(init_driver)
    else:
        racer.warm_start_from_json(models_dir / "driver_policy.json")
    strategist = StrategistTrainer(config, assets_dir, device=device)

    stop_requested = False

    def _handle_stop(signum: int, frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    margin_min = float(config.get("runtime", {}).get("local", {}).get("flush_margin_minutes", 3))
    deadline = time.monotonic() + max(1.0, (chunk_minutes - margin_min) * 60.0)
    rounds_cap = int(config.get("coevolution", {}).get("rounds_per_chunk", 4))
    certified = False

    for _ in range(rounds_cap):
        if stop_requested or time.monotonic() >= deadline:
            break
        generation += 1
        staging = store.create_staging(generation)
        racer_out = racer.train_round(generation=generation, local_stall_gens=local_stall_gens)
        _write_json_atomic(staging / "driver_policy.json", racer_out["payload"])
        strat_out = strategist.train_round(
            generation=generation,
            driver_policy_json=staging / "driver_policy.json",
            failure_records=failures,
        )
        export_all_models(
            staging,
            racer_out["payload"],
            strat_out["surrogate_payload"],
            strat_out["strategist_payload"],
            certified=False,
            consecutive_cert_batches=consecutive,
            generation=generation,
            difficulty_calibration=strat_out["difficulty_calibration"],
        )
        cert = run_certification_gate(
            staging / "driver_policy.json",
            assets_dir,
            config,
            difficulty_calibration=strat_out["difficulty_calibration"],
            prev_consecutive_batches=consecutive,
        )
        if cert.passed:
            consecutive = cert.consecutive_cert_batches
            certified = consecutive >= int(
                config.get("coevolution", {}).get("certification", {}).get("consecutive_cert_batches", 3)
            )
            local_stall_gens = 0
            store.promote_candidate(
                staging,
                {
                    "generation": generation,
                    "mode": mode,
                    "certified": certified,
                    "consecutive_cert_batches": consecutive,
                    "local_stall_gens": local_stall_gens,
                    "recovered_on_start": recovered,
                    "metrics": cert.metrics,
                },
            )
            if certified:
                break
        else:
            failures = cert.failure_records
            local_stall_gens += 1
            store.hard_discard(staging, "certification_gate_failed", cert.metrics, generation)

    return 0


def run_smoke_test(config: Dict[str, Any], max_threads: int) -> int:
    t_total_start = time.monotonic()
    torch.set_num_threads(max(1, max_threads))

    prod_run_dir = REPO_ROOT / str(config["paths"]["production_run_dir"])
    models_dir = REPO_ROOT / str(config["paths"]["models_dir"])
    assets_dir = REPO_ROOT / str(config["paths"]["assets_dir"])
    smoke_dir = REPO_ROOT / str(config["paths"]["smoke_run_dir"])

    # Snapshot production dirs before doing anything inside smoke sandbox.
    prod_run_before = _snapshot_dir_fingerprints(prod_run_dir)
    models_before = _snapshot_dir_fingerprints(models_dir)

    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    smoke_dir.mkdir(parents=True, exist_ok=True)

    phase_results: Dict[str, Dict[str, Any]] = {}
    store = CheckpointStore(smoke_dir)

    # Phase 1: Mini-step AI Racer + fault-injected Cross-Sector Boundary Re-Projection.
    t0 = time.monotonic()
    racer = RacerTrainer(config, assets_dir, device="cpu")
    racer.warm_start_from_json(models_dir / "driver_policy.json")
    racer_out = racer.train_round(
        generation=1,
        local_stall_gens=2,
        smoke_mode=True,
        inject_cross_sector_fault=True,
    )
    assert racer_out["reprojection_triggered"] is True
    assert len(racer_out["branches"]) == 3
    phase_results["phase1_racer_cross_sector"] = {
        "passed": True,
        "duration_sec": time.monotonic() - t0,
        "best_branch": racer_out["best_branch"],
        "reprojection_event": racer_out["reprojection_event"],
    }

    # Phase 2: Mini-step Surrogate & AI Strategist + fault-injected Cross-Stint Re-Projection.
    t0 = time.monotonic()
    strategist = StrategistTrainer(config, assets_dir, device="cpu")
    strat_out = strategist.train_round(
        generation=1,
        driver_policy_json=models_dir / "driver_policy.json",
        smoke_mode=True,
        inject_cross_stint_fault=True,
    )
    assert strat_out["reprojection_triggered"] is True
    phase_results["phase2_strategist_cross_stint"] = {
        "passed": True,
        "duration_sec": time.monotonic() - t0,
        "surrogate_mae_sec": strat_out["surrogate_mae_sec"],
        "reprojection_event": strat_out["reprojection_event"],
    }

    # Phase 3: Fault-injected Hard Discard Rollback & champion corruption recovery from champion_prev/.
    t0 = time.monotonic()
    s1 = store.create_staging(1)
    export_all_models(
        s1,
        racer_out["payload"],
        strat_out["surrogate_payload"],
        strat_out["strategist_payload"],
        certified=False,
        consecutive_cert_batches=0,
        generation=1,
        difficulty_calibration=strat_out["difficulty_calibration"],
    )
    store.promote_candidate(s1, {"generation": 1, "certified": False, "consecutive_cert_batches": 0})
    s2 = store.create_staging(2)
    export_all_models(
        s2,
        racer_out["payload"],
        strat_out["surrogate_payload"],
        strat_out["strategist_payload"],
        certified=False,
        consecutive_cert_batches=1,
        generation=2,
        difficulty_calibration=strat_out["difficulty_calibration"],
    )
    store.promote_candidate(s2, {"generation": 2, "certified": False, "consecutive_cert_batches": 1})

    bad_stage = store.create_staging(3)
    (bad_stage / "bad.json").write_text("{}", encoding="utf-8")
    store.hard_discard(bad_stage, "smoke_fault_injection", {"regression": 1.0}, generation=3)
    assert not bad_stage.exists()
    assert store.discarded_log.is_file()

    # Corrupt champion/ and confirm automatic recovery from champion_prev/.
    (store.champion_dir / "driver_policy.json").write_bytes(b"CORRUPTED_BYTES")
    recovered_state, was_recovered = store.load_or_recover_champion()
    assert was_recovered is True and recovered_state is not None
    phase_results["phase3_discard_and_recovery"] = {
        "passed": True,
        "duration_sec": time.monotonic() - t0,
        "recovered_generation": recovered_state.get("generation"),
        "discarded_log_exists": store.discarded_log.is_file(),
    }

    # Phase 4: Mini certification_gate.py & failure_records ingestion into HardNegativePool.
    t0 = time.monotonic()
    cert_res = run_certification_gate(
        store.champion_dir / "driver_policy.json",
        assets_dir,
        config,
        difficulty_calibration=strat_out["difficulty_calibration"],
        smoke_mode=True,
    )
    injected_failures = cert_res.failure_records or [
        {
            "batch_idx": 0,
            "seed": 202645,
            "track_slug": "monaco",
            "category": "smoke_synthetic_check",
            "detail": "verify HardNegativePool ingestion path",
        }
    ]
    ingested = strategist.hard_negative_pool.ingest(injected_failures)
    assert ingested >= 1
    phase_results["phase4_certification_gate"] = {
        "passed": True,
        "duration_sec": time.monotonic() - t0,
        "gate_passed": cert_res.passed,
        "ingested_hard_negatives": ingested,
    }

    # Phase 5: Export 4 models to smoke sandbox, verify parity (512 vectors), run Rust release gate.
    t0 = time.monotonic()
    smoke_export_dir = smoke_dir / "export_models"
    manifest = export_all_models(
        smoke_export_dir,
        racer_out["payload"],
        strat_out["surrogate_payload"],
        strat_out["strategist_payload"],
        certified=False,
        consecutive_cert_batches=cert_res.consecutive_cert_batches,
        generation=2,
        difficulty_calibration=strat_out["difficulty_calibration"],
    )
    exported_files = sorted(p.name for p in smoke_export_dir.glob("*.json"))
    assert set(exported_files) == {
        "driver_policy.json",
        "surrogate_model.json",
        "strategist_policy.json",
        "model_manifest.json",
    }
    vectors_path = smoke_export_dir / "parity_vectors.json"
    parity_summary = verify_and_generate_parity_vectors(
        smoke_export_dir,
        vectors_path,
        num_samples=int(config.get("smoke_profile", {}).get("parity", {}).get("num_samples", 512)),
        tol=float(config.get("smoke_profile", {}).get("parity", {}).get("tol", 1e-4)),
    )
    rust_parity = subprocess.run(
        ["cargo", "test", "--release", "-p", "sim-core", "--test", "model_parity", "--", "--nocapture"],
        env=_rust_env(
            {
                "SUPER_RACE_MODELS_DIR": str(smoke_export_dir),
                "SUPER_RACE_PARITY_VECTORS": str(vectors_path),
            }
        ),
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    if rust_parity.returncode != 0:
        raise RuntimeError(f"Rust model_parity failed:\n{rust_parity.stdout}\n{rust_parity.stderr}")
    rust_parity_line = ""
    rust_metrics: Dict[str, Any] = {}
    for line in rust_parity.stdout.splitlines():
        if line.startswith("model_parity "):
            rust_parity_line = line.strip()
            for token in rust_parity_line.split()[1:]:
                if "=" in token:
                    k, v = token.split("=", 1)
                    try:
                        rust_metrics[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
                    except ValueError:
                        rust_metrics[k] = v
            break
    phase_results["phase5_export_and_parity"] = {
        "passed": True,
        "duration_sec": time.monotonic() - t0,
        "manifest_models": list(manifest["models"].keys()),
        "python_parity_max_diffs": parity_summary["max_abs_diffs"],
        "rust_parity_rc": rust_parity.returncode,
        "rust_parity_line": rust_parity_line,
        "rust_driver_diff": rust_metrics.get("driver_diff"),
        "rust_surrogate_diff": rust_metrics.get("surrogate_diff"),
        "rust_strategist_diff": rust_metrics.get("strategist_diff"),
        "rust_avg_ms_per_step": rust_metrics.get("avg_ms_per_step"),
        "rust_allocs": rust_metrics.get("allocs"),
    }

    # Phase 6: 6A pytest test_srr_reader -> 6B real 2-race harvest -> 6C live-artifact tamper probe.
    t0 = time.monotonic()
    py_exe = sys.executable
    srr_pytest = subprocess.run(
        [py_exe, "-m", "pytest", "-v", "ml/tests/test_srr_reader.py"],
        env=_rust_env({"PYTHONPATH": str(REPO_ROOT)}),
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    if srr_pytest.returncode != 0:
        raise RuntimeError(f"Phase 6A test_srr_reader.py failed:\n{srr_pytest.stdout}\n{srr_pytest.stderr}")

    harvest_dir = smoke_dir / "harvest"
    h_manifest = harvest_replays(
        config,
        smoke_export_dir,
        assets_dir,
        harvest_dir,
        smoke=True,
        max_threads=max_threads,
    )
    assert h_manifest["races_completed"] == 2
    parquet_path = Path(h_manifest["parquet_path"])
    for srr_p in h_manifest["srr_paths"]:
        verify_srr_archive(srr_p, parquet_path)

    # 6C: Live-artifact tamper probes on copies.
    tamper_dir = smoke_dir / "tamper_probe"
    tamper_dir.mkdir(parents=True, exist_ok=True)
    orig_srr = Path(h_manifest["srr_paths"][0])
    bad_srr = tamper_dir / orig_srr.name
    srr_bytes = bytearray(orig_srr.read_bytes())
    srr_bytes[min(len(srr_bytes) - 20, 100)] ^= 0x01
    bad_srr.write_bytes(bytes(srr_bytes))
    srr_tamper_caught = False
    try:
        verify_srr_archive(bad_srr)
    except SrrFormatError:
        srr_tamper_caught = True
    assert srr_tamper_caught, "live SRR 1-bit tamper probe did not raise SrrFormatError"

    bad_pq = tamper_dir / "harvest_index_tampered.parquet"
    tbl = pq.read_table(parquet_path)
    pydict = tbl.to_pydict()
    pydict["byte_offset"][0] = int(pydict["byte_offset"][0]) + 1
    import pyarrow as pa

    pq.write_table(pa.Table.from_pydict(pydict), str(bad_pq))
    pq_tamper_caught = False
    try:
        verify_srr_archive(orig_srr, bad_pq)
    except SrrFormatError:
        pq_tamper_caught = True
    assert pq_tamper_caught, "live Parquet byte_offset+1 tamper probe did not raise SrrFormatError"

    phase_results["phase6_srr_harvest_and_tamper"] = {
        "passed": True,
        "duration_sec": time.monotonic() - t0,
        "races_harvested": h_manifest["races_completed"],
        "srr_tamper_caught": srr_tamper_caught,
        "parquet_tamper_caught": pq_tamper_caught,
    }

    # Phase 7: pytest kaggle_worker + kaggle_offload + offline dry-run.
    t0 = time.monotonic()
    k_pytest = subprocess.run(
        [
            py_exe,
            "-m",
            "pytest",
            "-v",
            "ml/tests/test_kaggle_worker.py",
            "ml/tests/test_kaggle_offload.py",
        ],
        env=_rust_env({"PYTHONPATH": str(REPO_ROOT)}),
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    if k_pytest.returncode != 0:
        raise RuntimeError(f"Phase 7 kaggle pytest failed:\n{k_pytest.stdout}\n{k_pytest.stderr}")
    kaggle_dry = run_kaggle_dry_run(
        REPO_ROOT,
        smoke_dir / "kaggle_dryrun",
        dataset_slug=str(config["runtime"]["kaggle"]["dataset_slug"]),
        kernel_slug=str(config["runtime"]["kaggle"]["kernel_slug"]),
    )
    assert kaggle_dry["network_calls"] == 0
    phase_results["phase7_kaggle_tests_and_dryrun"] = {
        "passed": True,
        "duration_sec": time.monotonic() - t0,
        "network_calls": kaggle_dry["network_calls"],
    }

    # Phase 8: Anti-contamination audit & smoke report.
    t0 = time.monotonic()
    prod_run_after = _snapshot_dir_fingerprints(prod_run_dir)
    models_after = _snapshot_dir_fingerprints(models_dir)
    prod_untouched = (prod_run_before == prod_run_after) and (models_before == models_after)
    assert prod_untouched, "production directories changed during --smoke-test!"

    total_sec = time.monotonic() - t_total_start
    phase_results["phase8_anti_contamination_audit"] = {
        "passed": prod_untouched,
        "duration_sec": time.monotonic() - t0,
        "production_dirs_untouched": prod_untouched,
    }
    report = {
        "passed": True,
        "production_dirs_untouched": prod_untouched,
        "total_duration_sec": total_sec,
        "total_elapsed_sec": total_sec,
        "phases": phase_results,
    }
    _write_json_atomic(smoke_dir / "smoke_report.json", report)
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Sprint 4.5 Dual Co-Evolution Orchestrator.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--mode", choices=["local-chunked", "kaggle-worker"], default="local-chunked")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk-minutes", type=float, default=45.0)
    parser.add_argument("--max-threads", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    config = _load_config(Path(args.config))
    if args.dry_run:
        return run_dry_run_mode(config)
    if args.smoke_test:
        return run_smoke_test(config, max_threads=args.max_threads)
    return run_local_or_kaggle(
        config,
        mode=args.mode,
        device=args.device,
        chunk_minutes=args.chunk_minutes,
        max_threads=args.max_threads,
    )


if __name__ == "__main__":
    raise SystemExit(main())
