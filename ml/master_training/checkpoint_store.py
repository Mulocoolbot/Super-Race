from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ml.master_training.kaggle_worker import (
    MANIFEST_NAME,
    _fsync_dir,
    _fsync_tree,
    verify_champion_dir,
    verify_champion_dir_detailed,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_manifest_sha256(target_dir: Path) -> Path:
    tdir = Path(target_dir)
    lines: List[str] = []
    for p in sorted(tdir.rglob("*"), key=lambda x: x.relative_to(tdir).as_posix()):
        if not p.is_file() or p.name == MANIFEST_NAME:
            continue
        rel = p.relative_to(tdir).as_posix()
        lines.append(f"{_sha256_file(p)}  {rel}")
    manifest_path = tdir / MANIFEST_NAME
    tmp = manifest_path.with_name(MANIFEST_NAME + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, manifest_path)
    return manifest_path


class CheckpointStore:
    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.champion_dir = self.run_dir / "champion"
        self.champion_prev_dir = self.run_dir / "champion_prev"
        self.champion_next_dir = self.run_dir / "champion_next"
        self.staging_dir = self.run_dir / "staging"
        self.telemetry_dir = self.run_dir / "telemetry"
        self.discarded_log = self.telemetry_dir / "discarded.jsonl"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.telemetry_dir.mkdir(parents=True, exist_ok=True)

    def create_staging(self, generation: int) -> Path:
        path = self.staging_dir / f"gen_{generation}"
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def promote_candidate(self, staging_dir: Path, metadata: Dict[str, Any]) -> Dict[str, Any]:
        sdir = Path(staging_dir)
        if not sdir.is_dir():
            raise FileNotFoundError(f"staging directory missing: {sdir}")

        if self.champion_next_dir.exists():
            shutil.rmtree(self.champion_next_dir)
        shutil.copytree(sdir, self.champion_next_dir)

        state_path = self.champion_next_dir / "master_state.json"
        state_tmp = state_path.with_name("master_state.json.tmp")
        with state_tmp.open("w", encoding="utf-8") as f:
            f.write(json.dumps(metadata, indent=2))
            f.flush()
            os.fsync(f.fileno())
        os.replace(state_tmp, state_path)

        write_manifest_sha256(self.champion_next_dir)
        _fsync_tree(self.champion_next_dir)

        if not verify_champion_dir(self.champion_next_dir):
            shutil.rmtree(self.champion_next_dir)
            raise RuntimeError("champion_next failed manifest verification prior to swap")

        if self.champion_dir.exists() and verify_champion_dir(self.champion_dir):
            prev_tmp = self.run_dir / f"champion_prev.tmp.{os.getpid()}"
            prev_old = self.run_dir / f"champion_prev.old.{os.getpid()}"
            if prev_tmp.exists():
                shutil.rmtree(prev_tmp)
            if prev_old.exists():
                shutil.rmtree(prev_old)
            shutil.copytree(self.champion_dir, prev_tmp)
            _fsync_tree(prev_tmp)
            if self.champion_prev_dir.exists():
                os.replace(self.champion_prev_dir, prev_old)
            os.replace(prev_tmp, self.champion_prev_dir)
            if prev_old.exists():
                shutil.rmtree(prev_old)

        if self.champion_dir.exists():
            old_cur = self.run_dir / f"champion.old.{os.getpid()}"
            if old_cur.exists():
                shutil.rmtree(old_cur)
            os.replace(self.champion_dir, old_cur)
            try:
                os.replace(self.champion_next_dir, self.champion_dir)
            except Exception:
                if old_cur.exists():
                    os.replace(old_cur, self.champion_dir)
                raise
            shutil.rmtree(old_cur)
        else:
            os.replace(self.champion_next_dir, self.champion_dir)

        _fsync_dir(self.run_dir)
        return {
            "promoted": True,
            "generation": metadata.get("generation", 0),
            "champion_dir": str(self.champion_dir),
        }

    def load_or_recover_champion(self) -> Tuple[Optional[Dict[str, Any]], bool]:
        if not self.champion_dir.exists() and not self.champion_prev_dir.exists():
            return None, False

        ok_cur, cur_errs = verify_champion_dir_detailed(self.champion_dir)
        recovered = False
        if not ok_cur:
            ok_prev, prev_errs = verify_champion_dir_detailed(self.champion_prev_dir)
            if not ok_prev:
                raise RuntimeError(
                    f"both champion and champion_prev failed integrity checks: "
                    f"champion={cur_errs}; champion_prev={prev_errs}"
                )
            restore_tmp = self.run_dir / f"champion.restore.{os.getpid()}"
            if restore_tmp.exists():
                shutil.rmtree(restore_tmp)
            shutil.copytree(self.champion_prev_dir, restore_tmp)
            _fsync_tree(restore_tmp)
            if self.champion_dir.exists():
                bad_dir = self.run_dir / f"champion.corrupt.{os.getpid()}"
                if bad_dir.exists():
                    shutil.rmtree(bad_dir)
                os.replace(self.champion_dir, bad_dir)
                os.replace(restore_tmp, self.champion_dir)
                shutil.rmtree(bad_dir)
            else:
                os.replace(restore_tmp, self.champion_dir)
            _fsync_dir(self.run_dir)
            recovered = True

        state_file = self.champion_dir / "master_state.json"
        if not state_file.is_file():
            raise RuntimeError(f"missing master_state.json in verified {self.champion_dir}")
        return json.loads(state_file.read_text(encoding="utf-8")), recovered

    def hard_discard(
        self,
        staging_dir: Path,
        reason: str,
        metrics: Dict[str, Any],
        generation: int,
    ) -> Dict[str, Any]:
        sdir = Path(staging_dir)
        if sdir.exists():
            shutil.rmtree(sdir)
        entry = {
            "timestamp": time.time(),
            "generation": int(generation),
            "reason": reason,
            "metrics": metrics,
        }
        with self.discarded_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
            f.flush()
            os.fsync(f.fileno())
        _fsync_dir(self.telemetry_dir)
        return entry
