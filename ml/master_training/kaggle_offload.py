from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from ml.master_training.kaggle_worker import (
    WHEEL_META_NAME,
    _fsync_dir,
    _fsync_tree,
    _sha256_file,
    compute_rust_src_sha256,
    verify_champion_dir,
)

_COPY_EXCLUDE_NAMES = {
    "target",
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "sprint4_5_smoke",
}


def _ignore_copy(_dir: str, names: List[str]) -> List[str]:
    return [n for n in names if n in _COPY_EXCLUDE_NAMES or n.endswith(".pyc")]


def _copy_entry(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, ignore=_ignore_copy, dirs_exist_ok=True)
    elif src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def stage_dataset_package(
    repo_root: Path,
    stage_dir: Path,
    dataset_slug: str,
    kaggle_user: str = "superrace-offline",
    include_champion: bool = True,
    include_wheel_cache: bool = True,
    py_abi_tag: str = "cp310-linux_x86_64",
) -> Dict[str, Any]:
    root = Path(repo_root)
    dst_root = Path(stage_dir)
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    required_entries = [
        "Cargo.toml",
        "Cargo.lock",
        "crates/sim-core",
        "crates/py-bridge",
        "assets/calendar.json",
        "assets/roster.json",
        "assets/tracks",
        "ml",
    ]
    staged_paths: List[str] = []
    for rel in required_entries:
        src = root / rel
        if src.exists():
            _copy_entry(src, dst_root / rel)
            staged_paths.append(rel)

    prod_run = root / "runs" / "sprint4_5"
    if include_champion and (prod_run / "champion").is_dir() and verify_champion_dir(prod_run / "champion"):
        _copy_entry(prod_run / "champion", dst_root / "runs" / "sprint4_5" / "champion")
        staged_paths.append("runs/sprint4_5/champion")
    if include_wheel_cache and (prod_run / "wheel_cache").is_dir():
        _copy_entry(prod_run / "wheel_cache", dst_root / "runs" / "sprint4_5" / "wheel_cache")
        staged_paths.append("runs/sprint4_5/wheel_cache")

    rust_sha = compute_rust_src_sha256(root, py_abi_tag)
    metadata = {
        "title": "Super Race Sprint 4.5 Bundle",
        "id": f"{kaggle_user}/{dataset_slug}",
        "licenses": [{"name": "other"}],
        "rust_src_sha256": rust_sha,
        "py_abi_tag": py_abi_tag,
    }
    meta_path = dst_root / "dataset-metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    _fsync_tree(dst_root)
    return {
        "stage_dir": str(dst_root),
        "dataset_id": metadata["id"],
        "rust_src_sha256": rust_sha,
        "staged_paths": staged_paths,
    }


def stage_kernel_package(
    stage_dir: Path,
    kernel_slug: str,
    dataset_slug: str,
    kaggle_user: str = "superrace-offline",
    max_wall_minutes: int = 480,
    reserve_minutes: int = 12,
) -> Dict[str, Any]:
    kdir = Path(stage_dir)
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True, exist_ok=True)

    entry_script = f"""import os
import sys
from pathlib import Path

os.environ.setdefault("SUPER_RACE_WALL_MINUTES", "{int(max_wall_minutes)}")
os.environ.setdefault("SUPER_RACE_RESERVE_MINUTES", "{int(reserve_minutes)}")
input_root = Path("/kaggle/input/{dataset_slug}")
if input_root.is_dir():
    os.environ.setdefault("SUPER_RACE_REPO_ROOT", str(input_root))
    sys.path.insert(0, str(input_root))

from ml.master_training.kaggle_worker import main

if __name__ == "__main__":
    raise SystemExit(main())
"""
    script_path = kdir / "run_kaggle_trainer.py"
    script_path.write_text(entry_script, encoding="utf-8")

    metadata = {
        "id": f"{kaggle_user}/{kernel_slug}",
        "title": "Super Race Sprint 4.5 Trainer",
        "code_file": "run_kaggle_trainer.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{kaggle_user}/{dataset_slug}"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    meta_path = kdir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    _fsync_tree(kdir)
    return {
        "kernel_dir": str(kdir),
        "kernel_id": metadata["id"],
        "script_path": str(script_path),
    }


def _default_kaggle_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), text=True, capture_output=True, check=False)


def wait_dataset_ready(
    dataset_ref: str,
    timeout_sec: float = 300.0,
    poll_interval_sec: float = 10.0,
    runner: Optional[Callable[[Sequence[str]], subprocess.CompletedProcess[str]]] = None,
) -> bool:
    run = runner or _default_kaggle_runner
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        res = run(["kaggle", "datasets", "status", dataset_ref])
        out = (res.stdout or "").lower()
        if res.returncode == 0 and ("ready" in out or "complete" in out):
            return True
        time.sleep(poll_interval_sec)
    raise TimeoutError(f"dataset {dataset_ref} did not reach ready state within {timeout_sec}s")


def push_dataset_auto_bootstrap(
    stage_dir: Path,
    session_idx: int,
    dataset_ref: str,
    runner: Optional[Callable[[Sequence[str]], subprocess.CompletedProcess[str]]] = None,
    wait_ready: bool = True,
) -> str:
    run = runner or _default_kaggle_runner
    if session_idx <= 1:
        cmd = ["kaggle", "datasets", "create", "-p", str(stage_dir), "-r", "tar"]
        action = "create"
    else:
        cmd = [
            "kaggle",
            "datasets",
            "version",
            "-p",
            str(stage_dir),
            "-m",
            f"sprint4_5 session {session_idx}",
            "-r",
            "tar",
        ]
        action = "version"
    res = run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"kaggle dataset {action} failed: {res.stderr or res.stdout}")
    if wait_ready:
        wait_dataset_ready(dataset_ref, poll_interval_sec=0.05, runner=run)
    return action


def poll_kernel_until_done(
    kernel_ref: str,
    poll_interval_sec: float = 60.0,
    max_poll_errors: int = 5,
    runner: Optional[Callable[[Sequence[str]], subprocess.CompletedProcess[str]]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    run = runner or _default_kaggle_runner
    consecutive_errors = 0
    while True:
        try:
            res = run(["kaggle", "kernels", "status", kernel_ref])
        except Exception as exc:
            consecutive_errors += 1
            if consecutive_errors >= max_poll_errors:
                raise RuntimeError(
                    f"poll aborted after {consecutive_errors} consecutive errors: {exc}"
                ) from exc
            sleep_fn(poll_interval_sec)
            continue

        if res.returncode != 0:
            consecutive_errors += 1
            if consecutive_errors >= max_poll_errors:
                raise RuntimeError(
                    f"poll aborted after {consecutive_errors} consecutive errors: {res.stderr or res.stdout}"
                )
            sleep_fn(poll_interval_sec)
            continue

        consecutive_errors = 0
        status_text = (res.stdout or "").lower()
        if "complete" in status_text:
            return "complete"
        if "error" in status_text or "failed" in status_text or "cancel" in status_text:
            raise RuntimeError(f"kaggle kernel terminated with failure status: {res.stdout.strip()}")
        sleep_fn(poll_interval_sec)


def atomic_swap_local_champion(downloaded_champ_dir: Path, local_run_dir: Path) -> Dict[str, Any]:
    src = Path(downloaded_champ_dir)
    if not verify_champion_dir(src):
        raise ValueError(f"downloaded champion failed integrity verification: {src}")

    run_dir = Path(local_run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cur_champ = run_dir / "champion"
    prev_champ = run_dir / "champion_prev"
    tmp_next = run_dir / f"champion.next.{os.getpid()}"
    if tmp_next.exists():
        shutil.rmtree(tmp_next)
    shutil.copytree(src, tmp_next)
    _fsync_tree(tmp_next)

    if not verify_champion_dir(tmp_next):
        shutil.rmtree(tmp_next)
        raise RuntimeError("staged local champion failed verification after copy")

    if cur_champ.exists() and verify_champion_dir(cur_champ):
        prev_tmp = run_dir / f"champion_prev.tmp.{os.getpid()}"
        prev_old = run_dir / f"champion_prev.old.{os.getpid()}"
        if prev_tmp.exists():
            shutil.rmtree(prev_tmp)
        if prev_old.exists():
            shutil.rmtree(prev_old)
        shutil.copytree(cur_champ, prev_tmp)
        _fsync_tree(prev_tmp)
        if prev_champ.exists():
            os.replace(prev_champ, prev_old)
        os.replace(prev_tmp, prev_champ)
        if prev_old.exists():
            shutil.rmtree(prev_old)

    if cur_champ.exists():
        old_dir = run_dir / f"champion.old.{os.getpid()}"
        if old_dir.exists():
            shutil.rmtree(old_dir)
        os.replace(cur_champ, old_dir)
        os.replace(tmp_next, cur_champ)
        shutil.rmtree(old_dir)
    else:
        os.replace(tmp_next, cur_champ)
    _fsync_dir(run_dir)
    return {"swapped": True, "champion_dir": str(cur_champ)}


def sync_downloaded_wheel_cache(downloaded_cache_dir: Path, local_cache_dir: Path) -> Dict[str, Any]:
    src = Path(downloaded_cache_dir)
    meta_path = src / WHEEL_META_NAME
    if not meta_path.is_file():
        return {"synced": False, "reason": "missing_wheel_meta"}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {"synced": False, "reason": "invalid_wheel_meta"}
    whl_name = str(meta.get("wheel_filename", ""))
    whl_path = src / whl_name if whl_name else None
    if whl_path is None or not whl_path.is_file():
        return {"synced": False, "reason": "missing_wheel_file"}
    expected_sha = meta.get("wheel_sha256")
    if expected_sha and _sha256_file(whl_path) != str(expected_sha).lower():
        return {"synced": False, "reason": "wheel_sha256_mismatch"}

    dst = Path(local_cache_dir)
    tmp_dst = dst.with_name(f"{dst.name}.next.{os.getpid()}")
    if tmp_dst.exists():
        shutil.rmtree(tmp_dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, tmp_dst)
    _fsync_tree(tmp_dst)

    if dst.exists():
        old_dst = dst.with_name(f"{dst.name}.old.{os.getpid()}")
        if old_dst.exists():
            shutil.rmtree(old_dst)
        os.replace(dst, old_dst)
        os.replace(tmp_dst, dst)
        shutil.rmtree(old_dst)
    else:
        os.replace(tmp_dst, dst)
    _fsync_dir(dst.parent)
    return {"synced": True, "wheel_filename": whl_name, "local_cache_dir": str(dst)}


def run_dry_run(repo_root: Path, sandbox_dir: Path, dataset_slug: str, kernel_slug: str) -> Dict[str, Any]:
    sbox = Path(sandbox_dir)
    ds_info = stage_dataset_package(
        repo_root,
        sbox / "dataset",
        dataset_slug=dataset_slug,
        kaggle_user="dryrun-local",
        include_champion=False,
        include_wheel_cache=False,
    )
    kr_info = stage_kernel_package(
        sbox / "kernel",
        kernel_slug=kernel_slug,
        dataset_slug=dataset_slug,
        kaggle_user="dryrun-local",
    )
    report = {
        "dry_run": True,
        "offline": True,
        "network_calls": 0,
        "dataset": ds_info,
        "kernel": kr_info,
    }
    report_path = sbox / "dry_run_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _fsync_dir(sbox)
    return report


def run_auto_chain(
    repo_root: Path,
    kaggle_user: str,
    dataset_slug: str,
    kernel_slug: str,
    local_run_dir: Path,
    max_sessions: int = 8,
    poll_interval_sec: float = 60.0,
    max_poll_errors: int = 5,
) -> Dict[str, Any]:
    dataset_ref = f"{kaggle_user}/{dataset_slug}"
    kernel_ref = f"{kaggle_user}/{kernel_slug}"
    work_stage = local_run_dir / "kaggle_stage"
    dl_dir = local_run_dir / "kaggle_download"
    certified = False

    for session_idx in range(1, max_sessions + 1):
        stage_dataset_package(
            repo_root,
            work_stage / "dataset",
            dataset_slug=dataset_slug,
            kaggle_user=kaggle_user,
        )
        stage_kernel_package(
            work_stage / "kernel",
            kernel_slug=kernel_slug,
            dataset_slug=dataset_slug,
            kaggle_user=kaggle_user,
        )
        push_dataset_auto_bootstrap(work_stage / "dataset", session_idx, dataset_ref)
        push_res = _default_kaggle_runner(["kaggle", "kernels", "push", "-p", str(work_stage / "kernel")])
        if push_res.returncode != 0:
            raise RuntimeError(f"kaggle kernels push failed: {push_res.stderr or push_res.stdout}")
        poll_kernel_until_done(kernel_ref, poll_interval_sec, max_poll_errors)

        if dl_dir.exists():
            shutil.rmtree(dl_dir)
        dl_dir.mkdir(parents=True, exist_ok=True)
        out_res = _default_kaggle_runner(["kaggle", "kernels", "output", kernel_ref, "-p", str(dl_dir)])
        if out_res.returncode != 0:
            raise RuntimeError(f"kaggle kernels output failed: {out_res.stderr or out_res.stdout}")

        dl_champ = dl_dir / "out" / "champion"
        if not dl_champ.is_dir():
            dl_champ = dl_dir / "champion"
        atomic_swap_local_champion(dl_champ, local_run_dir)
        dl_cache = dl_dir / "wheel_cache"
        if dl_cache.is_dir():
            sync_downloaded_wheel_cache(dl_cache, local_run_dir / "wheel_cache")

        state_path = local_run_dir / "champion" / "master_state.json"
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if bool(state.get("certified", False)):
                certified = True
                break

    if certified:
        env = os.environ.copy()
        env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:/opt/homebrew/bin:{env.get('PATH', '')}"
        py_exe = str(repo_root / "ml" / ".venv" / "bin" / "python")
        subprocess.run(
            [
                py_exe,
                str(repo_root / "ml" / "master_training" / "export_models.py"),
                "--checkpoint-dir",
                str(local_run_dir / "champion"),
                "--export-dir",
                str(repo_root / "assets" / "models"),
                "--certified",
            ],
            check=True,
            env=env,
            cwd=str(repo_root),
        )
        subprocess.run(
            [
                py_exe,
                str(repo_root / "ml" / "master_training" / "verify_parity.py"),
                "--models-dir",
                str(repo_root / "assets" / "models"),
            ],
            check=True,
            env=env,
            cwd=str(repo_root),
        )
        subprocess.run(
            ["cargo", "test", "--release", "-p", "sim-core", "--test", "model_parity"],
            check=True,
            env=env,
            cwd=str(repo_root),
        )
        subprocess.run(
            [
                py_exe,
                str(repo_root / "ml" / "master_training" / "harvest_replays.py"),
                "--models-dir",
                str(repo_root / "assets" / "models"),
                "--assets-dir",
                str(repo_root / "assets"),
                "--output-dir",
                str(local_run_dir / "harvest"),
            ],
            check=True,
            env=env,
            cwd=str(repo_root),
        )

    return {"certified": certified}


def main() -> int:
    parser = argparse.ArgumentParser(description="Kaggle GPU offload controller for Sprint 4.5.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sandbox", default=None)
    parser.add_argument("--auto-chain", action="store_true")
    parser.add_argument("--kaggle-user", default=os.environ.get("KAGGLE_USERNAME", ""))
    parser.add_argument("--dataset-slug", default="super-race-sprint4-5-bundle")
    parser.add_argument("--kernel-slug", default="super-race-sprint4-5-trainer")
    parser.add_argument("--local-run-dir", default="runs/sprint4_5")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    if args.dry_run:
        sandbox = Path(args.sandbox) if args.sandbox else repo_root / "runs" / "sprint4_5_smoke" / "kaggle_dryrun"
        report = run_dry_run(repo_root, sandbox, args.dataset_slug, args.kernel_slug)
        print(json.dumps(report, indent=2))
        return 0

    if args.auto_chain:
        if not args.kaggle_user:
            raise ValueError("--kaggle-user or KAGGLE_USERNAME is required for --auto-chain")
        res = run_auto_chain(
            repo_root,
            args.kaggle_user,
            args.dataset_slug,
            args.kernel_slug,
            Path(args.local_run_dir),
        )
        print(json.dumps(res, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
