from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

import super_race_py
from ml.broadcast.srr_reader import REQUIRED_PARQUET_COLUMNS
from ml.master_training.kaggle_worker import _fsync_dir


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _build_jobs(
    config: Dict[str, Any],
    assets_dir: Path,
    output_dir: Path,
    smoke: bool,
) -> List[super_race_py.HarvestJobSpec]:
    replays_dir = output_dir / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)
    harvest_cfg = config.get("replay_harvest_s5", {})
    smoke_cfg = config.get("smoke_profile", {}).get("replay_harvest_s5", {})

    if smoke:
        tracks = list(smoke_cfg.get("tracks", ["monaco", "mexico"]))
        lap_preset = str(smoke_cfg.get("lap_preset", "laps5"))
        jobs: List[super_race_py.HarvestJobSpec] = []
        for idx, slug in enumerate(tracks[: int(smoke_cfg.get("races_count", 2))]):
            race_id = f"smoke_{slug}_{idx:04d}"
            out_path = str(replays_dir / f"{race_id}.srr")
            jobs.append(
                super_race_py.HarvestJobSpec(
                    race_id=race_id,
                    track_slug=slug,
                    race_seed=202645 + idx * 101,
                    lap_preset=lap_preset,
                    difficulty="Hard",
                    weather_mode="dry" if idx % 2 == 0 else "dynamic",
                    output_srr_path=out_path,
                )
            )
        return jobs

    tracks = sorted(p.stem for p in (assets_dir / "tracks").glob("*.json"))
    races_per = int(harvest_cfg.get("races_per_circuit", 150))
    lap_preset = str(harvest_cfg.get("lap_preset", "laps10"))
    difficulties = list(harvest_cfg.get("difficulties", ["easy", "medium", "hard"]))
    weather_modes = list(harvest_cfg.get("weather_modes", ["dry", "dynamic", "rain", "hot", "cold"]))
    jobs = []
    global_idx = 0
    for slug in tracks:
        for r_idx in range(races_per):
            race_id = f"{slug}_{r_idx:04d}"
            diff = difficulties[global_idx % len(difficulties)]
            weather = weather_modes[global_idx % len(weather_modes)]
            out_path = str(replays_dir / slug / f"{race_id}.srr")
            jobs.append(
                super_race_py.HarvestJobSpec(
                    race_id=race_id,
                    track_slug=slug,
                    race_seed=202645 + global_idx * 97,
                    lap_preset=lap_preset,
                    difficulty=diff,
                    weather_mode=weather,
                    output_srr_path=out_path,
                )
            )
            global_idx += 1
    return jobs


def harvest_replays(
    config: Dict[str, Any],
    models_dir: Path,
    assets_dir: Path,
    output_dir: Path,
    *,
    smoke: bool = False,
    batch_size: Optional[int] = None,
    zstd_level: Optional[int] = None,
    max_threads: int = 0,
) -> Dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    harvest_cfg = config.get("replay_harvest_s5", {})
    bs = max(1, int(batch_size if batch_size is not None else harvest_cfg.get("batch_size", 32)))
    zl = int(zstd_level if zstd_level is not None else harvest_cfg.get("zstd_level", 6))
    compression = str(harvest_cfg.get("parquet_compression", "zstd"))

    jobs = _build_jobs(config, Path(assets_dir), out_dir, smoke=smoke)
    parquet_path = out_dir / "harvest_index.parquet"
    tmp_parquet = out_dir / f".harvest_index.parquet.tmp.{os.getpid()}"
    if tmp_parquet.exists():
        tmp_parquet.unlink()

    stop_requested = False

    def _on_sigint(signum: int, frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _on_sigint)

    writer: Optional[pq.ParquetWriter] = None
    total_bytes = 0
    total_chunks = 0
    total_events = 0
    total_dense = 0
    completed_races: List[str] = []
    srr_paths: List[str] = []
    tracks_covered: set[str] = set()
    errors: List[str] = []

    try:
        for offset in range(0, len(jobs), bs):
            if stop_requested:
                break
            batch = jobs[offset : offset + bs]
            res = super_race_py.harvest_races_to_srr(
                batch,
                str(models_dir),
                str(assets_dir),
                zstd_level=zl,
                max_threads=max_threads,
                fail_fast=True,
            )
            errors.extend(res.errors)
            for st in res.stats:
                total_bytes += int(st.byte_size)
                total_chunks += int(st.chunk_count)
                total_events += int(st.event_count)
                total_dense += int(st.dense_frame_count)
                completed_races.append(st.race_id)
                srr_paths.append(st.srr_path)
                tracks_covered.add(st.track_slug)

            pydict = res.index_columns.to_pydict()
            ordered = {col: pydict[col] for col in REQUIRED_PARQUET_COLUMNS}
            table = pa.Table.from_pydict(ordered)
            if writer is None:
                writer = pq.ParquetWriter(str(tmp_parquet), table.schema, compression=compression)
            writer.write_table(table)
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        if writer is not None:
            writer.close()

    if tmp_parquet.is_file():
        fd = os.open(str(tmp_parquet), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_parquet, parquet_path)
        _fsync_dir(out_dir)

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "timestamp": time.time(),
        "smoke": bool(smoke),
        "interrupted": bool(stop_requested),
        "races_completed": len(completed_races),
        "tracks_covered": sorted(tracks_covered),
        "srr_paths": srr_paths,
        "total_bytes": total_bytes,
        "total_chunks": total_chunks,
        "total_dense_frames": total_dense,
        "total_events": total_events,
        "parquet_path": str(parquet_path),
        "parquet_sha256": _sha256_file(parquet_path) if parquet_path.is_file() else "",
        "errors": errors,
    }
    manifest_path = out_dir / "harvest_manifest.json"
    tmp_manifest = manifest_path.with_name(f"harvest_manifest.json.tmp.{os.getpid()}")
    with tmp_manifest.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_manifest, manifest_path)
    _fsync_dir(out_dir)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Harvest SRR v1 replays and build harvest_index.parquet.")
    parser.add_argument("--config", default="ml/master_training/config.yaml")
    parser.add_argument("--models-dir", default="assets/models")
    parser.add_argument("--assets-dir", default="assets")
    parser.add_argument("--output-dir", default="runs/sprint4_5/harvest")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--zstd-level", type=int, default=None)
    parser.add_argument("--max-threads", type=int, default=0)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    manifest = harvest_replays(
        cfg,
        Path(args.models_dir),
        Path(args.assets_dir),
        Path(args.output_dir),
        smoke=args.smoke,
        batch_size=args.batch_size,
        zstd_level=args.zstd_level,
        max_threads=args.max_threads,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
