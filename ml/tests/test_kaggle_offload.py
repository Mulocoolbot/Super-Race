from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import List, Sequence

import pytest

from ml.master_training.checkpoint_store import write_manifest_sha256
from ml.master_training.kaggle_offload import (
    atomic_swap_local_champion,
    poll_kernel_until_done,
    push_dataset_auto_bootstrap,
    run_dry_run,
    sync_downloaded_wheel_cache,
)
from ml.master_training.kaggle_worker import WHEEL_META_NAME


def _make_champion(champ_dir: Path, generation: int) -> None:
    champ_dir.mkdir(parents=True, exist_ok=True)
    (champ_dir / "master_state.json").write_text(
        json.dumps({"generation": generation}), encoding="utf-8"
    )
    (champ_dir / "driver_policy.json").write_text(f'{{"gen":{generation}}}', encoding="utf-8")
    write_manifest_sha256(champ_dir)


@pytest.mark.parametrize("session_idx,expected_verb", [(1, "create"), (2, "version")])
def test_auto_bootstrap_create_vs_version(tmp_path: Path, session_idx: int, expected_verb: str) -> None:
    calls: List[List[str]] = []

    def fake_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        if "status" in cmd:
            return subprocess.CompletedProcess(list(cmd), 0, stdout="ready", stderr="")
        return subprocess.CompletedProcess(list(cmd), 0, stdout="ok", stderr="")

    verb = push_dataset_auto_bootstrap(
        tmp_path,
        session_idx=session_idx,
        dataset_ref="user/ds",
        runner=fake_runner,
    )
    assert verb == expected_verb
    assert calls[0][2] == expected_verb
    assert calls[1][2] == "status"


def test_resilient_poll_recovers_after_four_transient_errors() -> None:
    attempts = 0

    def fake_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        nonlocal attempts
        attempts += 1
        if attempts <= 4:
            return subprocess.CompletedProcess(list(cmd), 1, stdout="", stderr="network blip")
        return subprocess.CompletedProcess(list(cmd), 0, stdout="Kernel has status COMPLETE", stderr="")

    status = poll_kernel_until_done(
        "user/kernel",
        poll_interval_sec=0.0,
        max_poll_errors=5,
        runner=fake_runner,
        sleep_fn=lambda _s: None,
    )
    assert status == "complete"
    assert attempts == 5


@pytest.mark.parametrize("mode", ["fifth_error", "kernel_failed"])
def test_resilient_poll_aborts_on_fifth_error_or_kernel_failure(mode: str) -> None:
    def fake_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if mode == "fifth_error":
            return subprocess.CompletedProcess(list(cmd), 1, stdout="", stderr="timeout")
        return subprocess.CompletedProcess(list(cmd), 0, stdout="Kernel has status ERROR", stderr="")

    with pytest.raises(RuntimeError):
        poll_kernel_until_done(
            "user/kernel",
            poll_interval_sec=0.0,
            max_poll_errors=5,
            runner=fake_runner,
            sleep_fn=lambda _s: None,
        )


def test_atomic_swap_local_champion_rotates_and_rejects_corruption(tmp_path: Path) -> None:
    local_run = tmp_path / "run"
    _make_champion(local_run / "champion", generation=1)
    good_dl = tmp_path / "dl_good"
    _make_champion(good_dl, generation=2)

    res = atomic_swap_local_champion(good_dl, local_run)
    assert res["swapped"] is True
    cur_state = json.loads((local_run / "champion" / "master_state.json").read_text(encoding="utf-8"))
    prev_state = json.loads((local_run / "champion_prev" / "master_state.json").read_text(encoding="utf-8"))
    assert cur_state["generation"] == 2
    assert prev_state["generation"] == 1

    bad_dl = tmp_path / "dl_bad"
    _make_champion(bad_dl, generation=3)
    (bad_dl / "driver_policy.json").write_bytes(b"TAMPERED")
    with pytest.raises(ValueError, match="failed integrity verification"):
        atomic_swap_local_champion(bad_dl, local_run)
    still_cur = json.loads((local_run / "champion" / "master_state.json").read_text(encoding="utf-8"))
    assert still_cur["generation"] == 2


def test_sync_downloaded_wheel_cache(tmp_path: Path) -> None:
    dl_cache = tmp_path / "dl_cache"
    dl_cache.mkdir()
    whl = dl_cache / "super_race_py-0.1.0-cp310-linux_x86_64.whl"
    whl_bytes = b"VALID_WHEEL"
    whl.write_bytes(whl_bytes)
    meta = {
        "wheel_filename": whl.name,
        "wheel_sha256": hashlib.sha256(whl_bytes).hexdigest(),
        "rust_src_sha256": "abc",
        "py_abi_tag": "cp310-linux_x86_64",
    }
    (dl_cache / WHEEL_META_NAME).write_text(json.dumps(meta), encoding="utf-8")

    local_cache = tmp_path / "local_cache"
    res = sync_downloaded_wheel_cache(dl_cache, local_cache)
    assert res["synced"] is True
    assert (local_cache / whl.name).read_bytes() == whl_bytes


def test_dry_run_offline_and_preserves_production_dirs(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    prod_run = repo_root / "runs" / "sprint4_5"
    existed_before = prod_run.exists()
    sandbox = tmp_path / "kaggle_dryrun"
    report = run_dry_run(repo_root, sandbox, "ds-slug", "kr-slug")
    assert report["offline"] is True
    assert report["network_calls"] == 0
    assert (sandbox / "dataset" / "dataset-metadata.json").is_file()
    assert (sandbox / "kernel" / "kernel-metadata.json").is_file()
    assert (sandbox / "kernel" / "run_kaggle_trainer.py").is_file()
    assert prod_run.exists() == existed_before
