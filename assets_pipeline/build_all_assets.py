#!/usr/bin/env python3
"""Headless Blender CLI orchestrator for all 8 Super Race .glb asset categories."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_ROOT.parent
GENERATORS_DIR = PIPELINE_ROOT / "generators"
COMMON_DIR = PIPELINE_ROOT / "common"
MODELS_3D_DIR = REPO_ROOT / "assets" / "models" / "3d"
CACHE_PATH = PIPELINE_ROOT / ".build_cache.json"

MACOS_BLENDER_BIN = Path("/Applications/Blender.app/Contents/MacOS/Blender")

GENERATOR_TARGETS = [
    ("gen_01_track.py", "track_monza.glb", [REPO_ROOT / "assets" / "tracks" / "monza.json"]),
    ("gen_02_f1_cars.py", "car_f1_modular.glb", [REPO_ROOT / "assets" / "roster.json"]),
    ("gen_03_driver_rig.py", "driver_f1.glb", []),
    ("gen_04_podium.py", "podium_gp.glb", []),
    ("gen_05_trophies.py", "trophy_gp.glb", []),
    ("gen_06_crowd.py", "crowd_pack.glb", []),
    ("gen_07_race_props.py", "props_race_pack.glb", []),
    ("gen_08_pit_debris.py", "pit_and_debris.glb", [REPO_ROOT / "assets" / "roster.json"]),
]


def find_blender() -> str:
    if MACOS_BLENDER_BIN.is_file():
        return str(MACOS_BLENDER_BIN)
    found = shutil.which("blender")
    if found:
        return found
    raise FileNotFoundError(
        "Blender CLI not found at /Applications/Blender.app/Contents/MacOS/Blender or in PATH"
    )


def hash_sources(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        if p.is_file():
            h.update(p.name.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


def load_cache() -> dict[str, str]:
    if not CACHE_PATH.is_file():
        return {}
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_cache(cache: dict[str, str]) -> None:
    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def run_blender_script(blender: str, script: Path) -> None:
    cmd = [
        blender,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(script),
    ]
    print(f"[build_all_assets] Running {script.name} ...")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Blender script {script.name} failed with exit code {res.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build all 8 Super Race .glb assets via Blender CLI.")
    parser.add_argument("--force", action="store_true", help="Rebuild all generators ignoring cache.")
    args = parser.parse_args()

    blender = find_blender()
    print(f"[build_all_assets] Using Blender: {blender}")
    MODELS_3D_DIR.mkdir(parents=True, exist_ok=True)

    common_files = sorted(COMMON_DIR.glob("*.py"))
    cache = load_cache()

    for script_name, output_glb, extra_inputs in GENERATOR_TARGETS:
        script_path = GENERATORS_DIR / script_name
        out_path = MODELS_3D_DIR / output_glb
        src_hash = hash_sources([script_path, *common_files, *extra_inputs])
        if not args.force and out_path.is_file() and cache.get(script_name) == src_hash:
            print(f"[build_all_assets] Cache hit for {script_name} -> {output_glb}")
            continue
        run_blender_script(blender, script_path)
        if not out_path.is_file():
            raise RuntimeError(f"Expected output missing after {script_name}: {out_path}")
        cache[script_name] = src_hash
        save_cache(cache)

    run_blender_script(blender, PIPELINE_ROOT / "qa_validator.py")
    print("[build_all_assets] All 8 asset categories built and validated successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
