from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

DEFAULT_WALL_MINUTES = 480
EXPORT_RESERVE_MIN = 12
WHEEL_META_NAME = "wheel_meta.json"
MANIFEST_NAME = "manifest.sha256"

_IGNORED_PARTS = {"target", ".git", "__pycache__", "runs"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(dir_path: Path) -> None:
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        return
    finally:
        os.close(fd)


def _fsync_tree(root_dir: Path) -> None:
    if not root_dir.exists():
        return
    dirs: List[Path] = []
    for cur_root, dir_names, file_names in os.walk(root_dir, topdown=False):
        cur = Path(cur_root)
        for fname in sorted(file_names):
            fpath = cur / fname
            if fpath.is_file() and not fpath.is_symlink():
                fd = os.open(str(fpath), os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        dirs.append(cur)
    for d in dirs:
        _fsync_dir(d)


def compute_rust_src_sha256(repo_root: Path, py_abi_tag: str) -> str:
    """Deterministic cross-OS SHA-256 over Rust workspace sources plus Linux Python ABI tag."""
    root = Path(repo_root)
    rel_files: List[Path] = []

    for top in ("Cargo.toml", "Cargo.lock"):
        candidate = root / top
        if candidate.is_file():
            rel_files.append(Path(top))

    for sub in ("crates/sim-core/src", "crates/py-bridge/src"):
        base = root / sub
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            if any(part in _IGNORED_PARTS for part in rel.parts):
                continue
            rel_files.append(rel)

    for extra in (
        "crates/sim-core/Cargo.toml",
        "crates/py-bridge/Cargo.toml",
        "crates/py-bridge/build.rs",
        "crates/py-bridge/pyproject.toml",
    ):
        candidate = root / extra
        if candidate.is_file() and Path(extra) not in rel_files:
            rel_files.append(Path(extra))

    rel_files.sort(key=lambda p: p.as_posix())

    h = hashlib.sha256()
    h.update(f"abi:{py_abi_tag}\n".encode("utf-8"))
    for rel in rel_files:
        posix = rel.as_posix()
        data = (root / rel).read_bytes()
        h.update(f"file:{posix}:{len(data)}\n".encode("utf-8"))
        h.update(data)
    return h.hexdigest()


def verify_champion_dir_detailed(champ_dir: Path) -> Tuple[bool, List[str]]:
    cdir = Path(champ_dir)
    errors: List[str] = []
    if not cdir.is_dir():
        return False, [f"champion directory missing: {cdir}"]
    manifest_path = cdir / MANIFEST_NAME
    if not manifest_path.is_file():
        return False, [f"missing {MANIFEST_NAME} in {cdir}"]

    raw = manifest_path.read_text(encoding="utf-8").strip()
    if not raw:
        return False, [f"empty {MANIFEST_NAME} in {cdir}"]

    entries = 0
    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split("  ", 1)
        if len(parts) != 2:
            errors.append(f"malformed manifest line {line_no}: {stripped!r}")
            continue
        expected_sha, rel_posix = parts[0].strip().lower(), parts[1].strip()
        if len(expected_sha) != 64 or any(ch not in "0123456789abcdef" for ch in expected_sha):
            errors.append(f"invalid sha256 hex at line {line_no}: {expected_sha!r}")
            continue
        rel_path = Path(rel_posix)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            errors.append(f"unsafe manifest path at line {line_no}: {rel_posix!r}")
            continue
        target = cdir / rel_path
        if not target.is_file():
            errors.append(f"missing artifact listed in manifest: {rel_posix}")
            continue
        actual_sha = _sha256_file(target)
        if actual_sha != expected_sha:
            errors.append(
                f"sha256 mismatch for {rel_posix}: expected {expected_sha}, got {actual_sha}"
            )
        entries += 1

    if entries == 0:
        errors.append(f"{MANIFEST_NAME} contains no file entries")
    return len(errors) == 0, errors


def verify_champion_dir(champ_dir: Path) -> bool:
    ok, _ = verify_champion_dir_detailed(champ_dir)
    return ok


def _default_run_cmd(
    cmd: Sequence[str],
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[Path] = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        env=env,
        cwd=str(cwd) if cwd is not None else None,
        text=True,
        capture_output=True,
        check=False,
    )


def ensure_py_bridge_wheel(
    repo_root: Path,
    wheel_cache_dir: Path,
    py_abi_tag: str,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
    python_executable: Optional[str] = None,
    cargo_target_dir: str = "/tmp/super_race_target",
) -> Dict[str, Any]:
    run_cmd = runner or _default_run_cmd
    py_exe = python_executable or sys.executable
    cache_dir = Path(wheel_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    expected_sha = compute_rust_src_sha256(repo_root, py_abi_tag)
    meta_path = cache_dir / WHEEL_META_NAME

    cache_miss_reason = ""
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            meta = None
            cache_miss_reason = f"invalid_meta_json:{exc}"
        if isinstance(meta, dict):
            whl_name = str(meta.get("wheel_filename", ""))
            whl_path = cache_dir / whl_name if whl_name else None
            if meta.get("rust_src_sha256") != expected_sha:
                cache_miss_reason = "rust_src_sha256_mismatch"
            elif meta.get("py_abi_tag") != py_abi_tag:
                cache_miss_reason = "py_abi_tag_mismatch"
            elif whl_path is None or not whl_path.is_file():
                cache_miss_reason = "missing_wheel_file"
            else:
                res = run_cmd(
                    [py_exe, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(whl_path)],
                    env=os.environ.copy(),
                    cwd=repo_root,
                )
                if res.returncode != 0:
                    raise RuntimeError(f"cached wheel install failed: {res.stderr}")
                return {
                    "cache_hit": True,
                    "rust_src_sha256": expected_sha,
                    "wheel_path": str(whl_path),
                    "reason": "hit",
                }
    else:
        cache_miss_reason = "missing_wheel_meta"

    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = cargo_target_dir
    env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:/opt/homebrew/bin:{env.get('PATH', '')}"

    out_wheels_dir = Path(cargo_target_dir) / "wheels"
    out_wheels_dir.mkdir(parents=True, exist_ok=True)
    build_res = run_cmd(
        [
            "maturin",
            "build",
            "--release",
            "-m",
            str(repo_root / "crates" / "py-bridge" / "Cargo.toml"),
            "--out",
            str(out_wheels_dir),
        ],
        env=env,
        cwd=repo_root,
    )
    if build_res.returncode != 0:
        raise RuntimeError(f"maturin build failed: {build_res.stderr}")

    wheels = sorted(out_wheels_dir.glob("*.whl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not wheels:
        raise RuntimeError(f"maturin reported success but no .whl found in {out_wheels_dir}")
    built_whl = wheels[0]
    cached_whl = cache_dir / built_whl.name
    shutil.copy2(built_whl, cached_whl)

    new_meta = {
        "rust_src_sha256": expected_sha,
        "py_abi_tag": py_abi_tag,
        "wheel_filename": cached_whl.name,
        "wheel_sha256": _sha256_file(cached_whl),
    }
    tmp_meta = meta_path.with_name(WHEEL_META_NAME + ".tmp")
    tmp_meta.write_text(json.dumps(new_meta, indent=2), encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    _fsync_tree(cache_dir)

    install_res = run_cmd(
        [py_exe, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(cached_whl)],
        env=env,
        cwd=repo_root,
    )
    if install_res.returncode != 0:
        raise RuntimeError(f"fresh wheel install failed: {install_res.stderr}")

    return {
        "cache_hit": False,
        "rust_src_sha256": expected_sha,
        "wheel_path": str(cached_whl),
        "reason": cache_miss_reason,
    }


def run_orchestrator_guarded(
    cmd: Sequence[str],
    wall_budget_sec: float,
    reserve_sec: float,
    sigterm_grace_sec: float = 180.0,
    sigkill_grace_sec: float = 30.0,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[Path] = None,
) -> Dict[str, Any]:
    if wall_budget_sec <= 0 or reserve_sec < 0 or wall_budget_sec <= reserve_sec:
        raise ValueError(
            f"invalid watchdog budget: wall_budget_sec={wall_budget_sec}, reserve_sec={reserve_sec}"
        )

    deadline_sigint = time.monotonic() + (wall_budget_sec - reserve_sec)
    signals_sent: List[str] = []
    proc = subprocess.Popen(
        list(cmd),
        env=env,
        cwd=str(cwd) if cwd is not None else None,
        start_new_session=True,
    )

    sigint_time: Optional[float] = None
    sigterm_time: Optional[float] = None
    start = time.monotonic()

    while proc.poll() is None:
        now = time.monotonic()
        if sigint_time is None and now >= deadline_sigint:
            try:
                proc.send_signal(signal.SIGINT)
            except ProcessLookupError:
                break
            signals_sent.append("SIGINT")
            sigint_time = now
        elif sigint_time is not None and sigterm_time is None and (now - sigint_time) >= sigterm_grace_sec:
            try:
                proc.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                break
            signals_sent.append("SIGTERM")
            sigterm_time = now
        elif sigterm_time is not None and (now - sigterm_time) >= sigkill_grace_sec:
            try:
                proc.kill()
            except ProcessLookupError:
                break
            signals_sent.append("SIGKILL")
            proc.wait(timeout=10.0)
            break
        time.sleep(0.05)

    rc = proc.wait(timeout=5.0)
    return {
        "returncode": rc,
        "elapsed_sec": time.monotonic() - start,
        "signals_sent": signals_sent,
        "timed_out": len(signals_sent) > 0,
    }


def _atomic_swap_dir(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_dir.with_name(f"{dst_dir.name}.next.{os.getpid()}")
    old_dst = dst_dir.with_name(f"{dst_dir.name}.old.{os.getpid()}")
    if tmp_dst.exists():
        shutil.rmtree(tmp_dst)
    if old_dst.exists():
        shutil.rmtree(old_dst)

    shutil.copytree(src_dir, tmp_dst)
    _fsync_tree(tmp_dst)

    had_dst = dst_dir.exists()
    if had_dst:
        os.replace(dst_dir, old_dst)
    try:
        os.replace(tmp_dst, dst_dir)
    except Exception:
        if had_dst and old_dst.exists():
            os.replace(old_dst, dst_dir)
        raise
    if old_dst.exists():
        shutil.rmtree(old_dst)
    _fsync_dir(dst_dir.parent)


def recover_and_publish_champion(
    work_run_dir: Path,
    out_dir: Path,
    cleanup_work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    champ_dir = work_run_dir / "champion"
    prev_dir = work_run_dir / "champion_prev"
    recovered_from_prev = False

    ok_cur, cur_errs = verify_champion_dir_detailed(champ_dir)
    if ok_cur:
        selected = champ_dir
    else:
        ok_prev, prev_errs = verify_champion_dir_detailed(prev_dir)
        if not ok_prev:
            raise RuntimeError(
                f"double champion corruption: champion={cur_errs}; champion_prev={prev_errs}"
            )
        selected = prev_dir
        recovered_from_prev = True

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    _atomic_swap_dir(selected, out_path / "champion")

    summary = {
        "ok": True,
        "recovered_from_prev": recovered_from_prev,
        "published_champion": str(out_path / "champion"),
        "timestamp": time.time(),
    }
    summary_path = out_path / "worker_summary.json"
    tmp_summary = summary_path.with_name("worker_summary.json.tmp")
    tmp_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp_summary, summary_path)
    _fsync_dir(out_path)

    if cleanup_work_dir is not None and cleanup_work_dir.exists():
        shutil.rmtree(cleanup_work_dir)
    return summary


def compute_remaining_wall_budget(
    start_mono: float,
    now_mono: float,
    wall_minutes: float = DEFAULT_WALL_MINUTES,
    reserve_minutes: float = EXPORT_RESERVE_MIN,
) -> float:
    """Returns remaining wall budget in seconds from second 0, failing if inside reserve."""
    elapsed = max(0.0, float(now_mono) - float(start_mono))
    total_wall = float(wall_minutes) * 60.0
    reserve_sec = float(reserve_minutes) * 60.0
    remaining = total_wall - elapsed
    if remaining <= reserve_sec:
        raise ValueError(
            f"remaining wall budget ({remaining:.1f}s) already inside reserve ({reserve_sec:.1f}s)"
        )
    return remaining


def main() -> int:
    t0 = time.monotonic()
    work_root = Path(os.environ.get("SUPER_RACE_KAGGLE_WORK", "/kaggle/working/work"))
    out_root = Path(os.environ.get("SUPER_RACE_KAGGLE_OUT", "/kaggle/working/out"))
    repo_root = Path(os.environ.get("SUPER_RACE_REPO_ROOT", str(Path.cwd())))
    wall_min = float(os.environ.get("SUPER_RACE_WALL_MINUTES", str(DEFAULT_WALL_MINUTES)))
    reserve_min = float(os.environ.get("SUPER_RACE_RESERVE_MINUTES", str(EXPORT_RESERVE_MIN)))
    abi_tag = f"cp{sys.version_info.major}{sys.version_info.minor}-linux_x86_64"

    work_run_dir = work_root / "runs" / "sprint4_5"
    wheel_cache = work_run_dir / "wheel_cache"
    ensure_py_bridge_wheel(repo_root, wheel_cache, abi_tag)

    remaining_wall_sec = compute_remaining_wall_budget(t0, time.monotonic(), wall_min, reserve_min)
    cmd = [
        sys.executable,
        str(repo_root / "ml" / "master_training" / "orchestrator.py"),
        "--mode",
        "kaggle-worker",
        "--device",
        "cuda",
    ]
    res = run_orchestrator_guarded(cmd, remaining_wall_sec, reserve_min * 60.0, cwd=repo_root)
    if res["returncode"] != 0 and not res["timed_out"]:
        raise RuntimeError(f"kaggle orchestrator failed with rc={res['returncode']}")

    recover_and_publish_champion(work_run_dir, out_root, cleanup_work_dir=work_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
