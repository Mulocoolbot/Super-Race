from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, List, Sequence

import pytest

from ml.master_training.checkpoint_store import write_manifest_sha256
from ml.master_training.kaggle_worker import (
    WHEEL_META_NAME,
    compute_rust_src_sha256,
    ensure_py_bridge_wheel,
    recover_and_publish_champion,
    run_orchestrator_guarded,
)


def _create_fake_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
    (root / "Cargo.lock").write_text("version = 3\n", encoding="utf-8")
    (root / "crates" / "sim-core" / "src").mkdir(parents=True, exist_ok=True)
    (root / "crates" / "sim-core" / "src" / "lib.rs").write_text("pub fn sim() {}\n", encoding="utf-8")
    (root / "crates" / "py-bridge" / "src").mkdir(parents=True, exist_ok=True)
    (root / "crates" / "py-bridge" / "src" / "lib.rs").write_text("pub fn bridge() {}\n", encoding="utf-8")
    (root / "crates" / "py-bridge" / "Cargo.toml").write_text("[package]\nname='py-bridge'\n", encoding="utf-8")
    return root


def _create_valid_champion(champ_dir: Path, generation: int) -> None:
    champ_dir.mkdir(parents=True, exist_ok=True)
    (champ_dir / "master_state.json").write_text(
        json.dumps({"generation": generation, "certified": False}), encoding="utf-8"
    )
    (champ_dir / "driver_policy.json").write_text('{"weights":[1,2,3]}', encoding="utf-8")
    write_manifest_sha256(champ_dir)


def test_rust_src_sha256_deterministic_and_noise_isolated(tmp_path: Path) -> None:
    repo = _create_fake_repo(tmp_path / "repo")
    h1 = compute_rust_src_sha256(repo, "cp310-linux_x86_64")
    h2 = compute_rust_src_sha256(repo, "cp310-linux_x86_64")
    assert h1 == h2

    (repo / "target" / "debug").mkdir(parents=True)
    (repo / "target" / "debug" / "noise.o").write_bytes(b"NOISE")
    (repo / "crates" / "sim-core" / "src" / "__pycache__").mkdir(parents=True)
    (repo / "crates" / "sim-core" / "src" / "__pycache__" / "junk.pyc").write_bytes(b"PYC")
    (repo / "runs" / "sprint4_5").mkdir(parents=True)
    (repo / "runs" / "sprint4_5" / "artifact.tmp").write_bytes(b"TMP")
    h3 = compute_rust_src_sha256(repo, "cp310-linux_x86_64")
    assert h3 == h1


@pytest.mark.parametrize(
    "rel_path",
    [
        "Cargo.toml",
        "Cargo.lock",
        "crates/sim-core/src/lib.rs",
        "crates/py-bridge/src/lib.rs",
    ],
)
def test_rust_src_sha256_detects_single_byte_mutation(tmp_path: Path, rel_path: str) -> None:
    repo = _create_fake_repo(tmp_path / "repo")
    before = compute_rust_src_sha256(repo, "cp310-linux_x86_64")
    target = repo / rel_path
    data = bytearray(target.read_bytes())
    data[0] ^= 0x01
    target.write_bytes(bytes(data))
    after = compute_rust_src_sha256(repo, "cp310-linux_x86_64")
    assert after != before


def test_wheel_cache_hit_skips_maturin(tmp_path: Path) -> None:
    repo = _create_fake_repo(tmp_path / "repo")
    cache_dir = tmp_path / "wheel_cache"
    cache_dir.mkdir(parents=True)
    abi = "cp310-linux_x86_64"
    whl = cache_dir / "super_race_py-0.1.0-cp310-linux_x86_64.whl"
    whl.write_bytes(b"WHEEL_BYTES")
    meta = {
        "rust_src_sha256": compute_rust_src_sha256(repo, abi),
        "py_abi_tag": abi,
        "wheel_filename": whl.name,
    }
    (cache_dir / WHEEL_META_NAME).write_text(json.dumps(meta), encoding="utf-8")

    calls: List[List[str]] = []

    def fake_run(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        return subprocess.CompletedProcess(list(cmd), 0, stdout="ok", stderr="")

    res = ensure_py_bridge_wheel(
        repo,
        cache_dir,
        abi,
        runner=fake_run,
        cargo_target_dir=str(tmp_path / "cargo_target"),
    )
    assert res["cache_hit"] is True
    assert all("maturin" not in c[0] for c in calls)
    assert any("pip" in c for c in calls)


@pytest.mark.parametrize(
    "miss_kind",
    ["missing_dir", "missing_meta", "invalid_json", "hash_mismatch", "missing_wheel"],
)
def test_wheel_cache_miss_triggers_maturin_fallback(tmp_path: Path, miss_kind: str) -> None:
    repo = _create_fake_repo(tmp_path / "repo")
    cache_dir = tmp_path / "wheel_cache"
    abi = "cp310-linux_x86_64"
    target_dir = tmp_path / "cargo_target"

    if miss_kind != "missing_dir":
        cache_dir.mkdir(parents=True, exist_ok=True)
    if miss_kind == "invalid_json":
        (cache_dir / WHEEL_META_NAME).write_text("{not-json", encoding="utf-8")
    elif miss_kind == "hash_mismatch":
        whl = cache_dir / "old.whl"
        whl.write_bytes(b"OLD")
        (cache_dir / WHEEL_META_NAME).write_text(
            json.dumps({"rust_src_sha256": "0" * 64, "py_abi_tag": abi, "wheel_filename": whl.name}),
            encoding="utf-8",
        )
    elif miss_kind == "missing_wheel":
        (cache_dir / WHEEL_META_NAME).write_text(
            json.dumps(
                {
                    "rust_src_sha256": compute_rust_src_sha256(repo, abi),
                    "py_abi_tag": abi,
                    "wheel_filename": "absent.whl",
                }
            ),
            encoding="utf-8",
        )

    calls: List[List[str]] = []

    def fake_run(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        if cmd[0] == "maturin":
            out_dir = Path(cmd[cmd.index("--out") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "super_race_py-0.1.0-cp310-linux_x86_64.whl").write_bytes(b"NEW_WHEEL")
        return subprocess.CompletedProcess(list(cmd), 0, stdout="ok", stderr="")

    res = ensure_py_bridge_wheel(
        repo,
        cache_dir,
        abi,
        runner=fake_run,
        cargo_target_dir=str(target_dir),
    )
    assert res["cache_hit"] is False
    assert any(c[0] == "maturin" for c in calls)


@pytest.mark.parametrize("pair", ["missing_manifest_or_artifact", "bitflip_or_truncated"])
def test_champion_corruption_falls_back_to_prev(tmp_path: Path, pair: str) -> None:
    modes = ("missing_manifest", "missing_artifact") if pair == "missing_manifest_or_artifact" else ("bitflip", "truncated")
    for mode in modes:
        work_run = tmp_path / f"work_{mode}"
        out_dir = tmp_path / f"out_{mode}"
        _create_valid_champion(work_run / "champion_prev", generation=1)
        _create_valid_champion(work_run / "champion", generation=2)
        if mode == "missing_manifest":
            (work_run / "champion" / "manifest.sha256").unlink()
        elif mode == "missing_artifact":
            (work_run / "champion" / "driver_policy.json").unlink()
        elif mode == "bitflip":
            p = work_run / "champion" / "driver_policy.json"
            b = bytearray(p.read_bytes())
            b[2] ^= 0xFF
            p.write_bytes(bytes(b))
        else:
            (work_run / "champion" / "driver_policy.json").write_bytes(b"{")

        summary = recover_and_publish_champion(work_run, out_dir)
        assert summary["recovered_from_prev"] is True
        state = json.loads((out_dir / "champion" / "master_state.json").read_text(encoding="utf-8"))
        assert state["generation"] == 1


def test_double_corruption_fails_hard(tmp_path: Path) -> None:
    work_run = tmp_path / "work"
    _create_valid_champion(work_run / "champion_prev", generation=1)
    _create_valid_champion(work_run / "champion", generation=2)
    (work_run / "champion" / "driver_policy.json").write_bytes(b"BAD1")
    (work_run / "champion_prev" / "driver_policy.json").write_bytes(b"BAD2")
    with pytest.raises(RuntimeError, match="double champion corruption"):
        recover_and_publish_champion(work_run, tmp_path / "out")


def test_watchdog_sends_sigint_on_reserve() -> None:
    script = (
        "import signal, sys, time\n"
        "def h(s, f):\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGINT, h)\n"
        "time.sleep(10)\n"
    )
    res = run_orchestrator_guarded(
        [sys.executable, "-c", script],
        wall_budget_sec=0.6,
        reserve_sec=0.35,
        sigterm_grace_sec=2.0,
        sigkill_grace_sec=1.0,
    )
    assert "SIGINT" in res["signals_sent"]
    assert res["returncode"] == 0


def test_watchdog_escalates_sigterm_on_hang() -> None:
    script = (
        "import signal, sys, time\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "signal.signal(signal.SIGTERM, lambda s, f: sys.exit(42))\n"
        "time.sleep(10)\n"
    )
    res = run_orchestrator_guarded(
        [sys.executable, "-c", script],
        wall_budget_sec=0.5,
        reserve_sec=0.3,
        sigterm_grace_sec=0.25,
        sigkill_grace_sec=1.0,
    )
    assert "SIGINT" in res["signals_sent"]
    assert "SIGTERM" in res["signals_sent"]
    assert res["returncode"] == 42


def test_watchdog_exit_error_and_short_budget() -> None:
    with pytest.raises(ValueError, match="invalid watchdog budget"):
        run_orchestrator_guarded([sys.executable, "-c", "pass"], wall_budget_sec=5.0, reserve_sec=5.0)
    res = run_orchestrator_guarded(
        [sys.executable, "-c", "import sys; sys.exit(7)"],
        wall_budget_sec=5.0,
        reserve_sec=1.0,
    )
    assert res["returncode"] == 7
    assert res["timed_out"] is False
