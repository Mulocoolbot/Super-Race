from __future__ import annotations

import builtins
import json
import os
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
import zstandard as zstd

import super_race_py
from ml.broadcast.srr_reader import (
    CHUNK_PAYLOAD_HEADER_STRUCT,
    CHUNK_TICKS_60S,
    COMPACT_CAR_STATE_STRUCT,
    DENSE_FRAME_HEADER_STRUCT,
    EVENT_KIND_REPAIR,
    EVENT_RECORD_HEADER_STRUCT,
    NUM_CARS_SRR,
    REQUIRED_PARQUET_COLUMNS,
    SRR_CHUNK_INDEX_STRUCT,
    SRR_END_MAGIC,
    SRR_FILE_HEADER_STRUCT,
    SRR_FOOTER_TRAILER_STRUCT,
    SRR_MAGIC,
    SRR_VERSION,
    SrrFormatError,
    SrrReader,
    verify_srr_archive,
)
from ml.master_training.checkpoint_store import CheckpointStore
from ml.master_training.kaggle_offload import run_dry_run as kaggle_run_dry_run
from ml.master_training.kaggle_worker import (
    compute_rust_src_sha256,
    run_orchestrator_guarded,
)
from ml.master_training.orchestrator import run_dry_run_mode
from ml.master_training.racer_trainer import compute_hybrid_racer_reward
from ml.master_training.strategist_trainer import CrossStintReProjector


def _crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _pack_custom_event_chunk(
    chunk_idx: int,
    event_kind: int,
    payload: bytes,
    pad_bytes: bytes,
) -> bytes:
    buf = bytearray()
    buf.extend(CHUNK_PAYLOAD_HEADER_STRUCT.pack(chunk_idx, 1, 1, 0))
    buf.extend(DENSE_FRAME_HEADER_STRUCT.pack(0, 0.0, 0.0, 32.0, 0.1, 0.2, 1, 0, 0))
    for cid in range(NUM_CARS_SRR):
        buf.extend(
            COMPACT_CAR_STATE_STRUCT.pack(
                0.0, 0.0, 0.0, 0.0, 60.0, float(cid * 5), 0.0, 0.1, 95.0, 50.0, 1.0,
                1, 1, 10000, cid, cid // 2, cid + 1, 1, 0, 0,
            )
        )
    buf.extend(EVENT_RECORD_HEADER_STRUCT.pack(0, event_kind, 0, len(payload), 0))
    buf.extend(payload)
    buf.extend(pad_bytes)
    return bytes(buf)


def _write_srr(out_path: Path, raw_chunks: List[bytes]) -> Tuple[Path, List[dict[str, Any]]]:
    cctx = zstd.ZstdCompressor(level=3)
    meta_raw = json.dumps({"schema_version": 1, "track_slug": "monza", "total_laps": 5, "drivers": []}).encode("utf-8")
    meta_comp = cctx.compress(meta_raw)
    meta_crc = _crc32(meta_comp)

    body = bytearray()
    entries = bytearray()
    pq_rows: List[dict[str, Any]] = []
    meta_off = 64
    cursor = meta_off + len(meta_comp)
    for ci, raw in enumerate(raw_chunks):
        comp = cctx.compress(raw)
        ccrc = _crc32(comp)
        st_tick = ci * CHUNK_TICKS_60S
        en_tick = st_tick + CHUNK_TICKS_60S
        entries.extend(
            SRR_CHUNK_INDEX_STRUCT.pack(
                cursor, ci, st_tick, en_tick, len(comp), len(raw), 1, 1, 0.1, 0.2, ccrc, 0
            )
        )
        pq_rows.append(
            {
                "race_id": "bb_race",
                "track_slug": "monza",
                "srr_path": str(out_path),
                "chunk_idx": ci,
                "start_tick": st_tick,
                "end_tick": en_tick,
                "byte_offset": cursor,
                "compressed_len": len(comp),
                "uncompressed_len": len(raw),
                "dense_frames": 1,
                "event_count": 1,
                "max_drama": 0.1,
                "mean_drama": 0.1,
                "max_lookahead_4s": 0.2,
                "has_incident": False,
            }
        )
        body.extend(comp)
        cursor += len(comp)

    index_off = cursor
    footer_crc = _crc32(bytes(entries))
    header = SRR_FILE_HEADER_STRUCT.pack(
        SRR_MAGIC, SRR_VERSION, 0, len(raw_chunks), len(raw_chunks), len(raw_chunks),
        len(meta_comp), len(raw_chunks) * CHUNK_TICKS_60S, 123, 456, meta_off, index_off,
    )
    trailer = SRR_FOOTER_TRAILER_STRUCT.pack(footer_crc, meta_crc, len(entries), SRR_END_MAGIC)
    out_path.write_bytes(header + meta_comp + bytes(body) + bytes(entries) + trailer)
    return out_path, pq_rows


def test_srr_rejects_duplicate_parquet_chunk_rows(tmp_path: Path) -> None:
    c0 = _pack_custom_event_chunk(0, EVENT_KIND_REPAIR, struct.pack("<HBB", 1, 0, 0), b"\x00\x00\x00\x00")
    c1 = _pack_custom_event_chunk(1, EVENT_KIND_REPAIR, struct.pack("<HBB", 1, 0, 0), b"\x00\x00\x00\x00")
    srr_path, rows = _write_srr(tmp_path / "dup.srr", [c0, c1])
    dup_rows = [rows[0], rows[0], rows[1]]
    pq_path = tmp_path / "dup.parquet"
    pq.write_table(pa.Table.from_pydict({col: [r[col] for r in dup_rows] for col in REQUIRED_PARQUET_COLUMNS}), str(pq_path))
    with pytest.raises(SrrFormatError, match="duplicate"):
        verify_srr_archive(srr_path, pq_path)


def test_srr_rejects_unknown_event_kind_and_nonzero_align8_pad(tmp_path: Path) -> None:
    unk_chunk = _pack_custom_event_chunk(0, 99, b"\x01\x02\x03\x04\x05\x06\x07\x08", b"")
    unk_srr, _ = _write_srr(tmp_path / "unk_kind.srr", [unk_chunk])
    with SrrReader(unk_srr) as reader:
        with pytest.raises(SrrFormatError, match="unknown event kind"):
            reader.read_chunk(0)

    bad_pad_chunk = _pack_custom_event_chunk(0, EVENT_KIND_REPAIR, struct.pack("<HBB", 1, 0, 0), b"\x00\x00\x00\xff")
    pad_srr, _ = _write_srr(tmp_path / "bad_pad.srr", [bad_pad_chunk])
    with SrrReader(pad_srr) as reader:
        with pytest.raises(SrrFormatError, match="padding"):
            reader.read_chunk(0)


def test_srr_writer_drop_guard_leaves_zero_orphan_tmp_on_error(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    target_dir = tmp_path / "already_a_directory.srr"
    target_dir.mkdir()
    job = super_race_py.HarvestJobSpec(
        race_id="bb_orphan_test",
        track_slug="monza",
        race_seed=202645,
        lap_preset="Laps5",
        difficulty="Hard",
        weather_mode="dry",
        output_srr_path=str(target_dir),
    )
    res = super_race_py.harvest_races_to_srr(
        [job],
        str(repo_root / "assets" / "models"),
        str(repo_root / "assets"),
        zstd_level=3,
        max_threads=1,
        fail_fast=False,
    )
    assert len(res.errors) == 1
    leftovers = list(tmp_path.glob("*.tmp.*"))
    assert leftovers == [], f"orphan temp files left behind: {leftovers}"


def test_checkpoint_store_fsync_before_os_replace_and_discard_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = CheckpointStore(tmp_path / "run")
    order: List[str] = []

    import ml.master_training.checkpoint_store as cs_mod

    orig_fsync_tree = cs_mod._fsync_tree
    orig_replace = os.replace

    def spy_fsync_tree(root: Path) -> None:
        order.append(f"fsync:{Path(root).name}")
        orig_fsync_tree(root)

    def spy_replace(src: Any, dst: Any) -> None:
        order.append(f"replace:{Path(dst).name}")
        orig_replace(src, dst)

    monkeypatch.setattr(cs_mod, "_fsync_tree", spy_fsync_tree)
    monkeypatch.setattr(cs_mod.os, "replace", spy_replace)

    s1 = store.create_staging(1)
    (s1 / "driver_policy.json").write_text('{"gen":1}', encoding="utf-8")
    store.promote_candidate(s1, {"generation": 1})

    fsync_idx = next(i for i, e in enumerate(order) if e == "fsync:champion_next")
    replace_idx = next(i for i, e in enumerate(order) if e == "replace:champion")
    assert fsync_idx < replace_idx

    champ_file = store.champion_dir / "driver_policy.json"
    before_bytes = champ_file.read_bytes()
    before_mtime = champ_file.stat().st_mtime_ns
    s2 = store.create_staging(2)
    (s2 / "driver_policy.json").write_text('{"gen":2}', encoding="utf-8")
    store.hard_discard(s2, "unit_test_regression", {"loss": 9.9}, generation=2)
    assert not s2.exists()
    assert store.discarded_log.is_file()
    assert champ_file.read_bytes() == before_bytes
    assert champ_file.stat().st_mtime_ns == before_mtime


def test_dry_run_never_opens_production_dirs_for_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    protected = [
        (repo_root / "runs" / "sprint4_5").resolve(),
        (repo_root / "assets" / "models").resolve(),
    ]
    write_flags = ("w", "a", "x", "+")
    orig_builtin_open = builtins.open
    orig_path_open = Path.open

    def _is_protected(target: Any) -> bool:
        try:
            rp = Path(target).resolve()
        except Exception:
            return False
        return any(rp == pr or pr in rp.parents for pr in protected)

    def guarded_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if any(ch in str(mode) for ch in write_flags) and _is_protected(file):
            raise AssertionError(f"write open attempted on protected path: {file} mode={mode}")
        return orig_builtin_open(file, mode, *args, **kwargs)

    def guarded_path_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if any(ch in str(mode) for ch in write_flags) and _is_protected(self):
            raise AssertionError(f"Path.open write attempted on protected path: {self} mode={mode}")
        return orig_path_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(Path, "open", guarded_path_open)

    cfg = yaml.safe_load((repo_root / "ml" / "master_training" / "config.yaml").read_text(encoding="utf-8"))
    assert run_dry_run_mode(cfg) == 0
    report = kaggle_run_dry_run(repo_root, tmp_path / "k_dry", "ds", "kr")
    assert report["network_calls"] == 0


def test_racer_overtake_farming_cooldown_and_wall_hit_shield_abuse() -> None:
    from ml.master_training.racer_trainer import OvertakeCooldownTracker

    tracker = OvertakeCooldownTracker(cooldown_sec=15.0)
    assert tracker.claim_overtake_bonus(car_id=0, rival_id=1, race_time_sec=10.0) > 0.0
    assert tracker.claim_overtake_bonus(car_id=0, rival_id=1, race_time_sec=18.0) == 0.0
    assert tracker.claim_overtake_bonus(car_id=0, rival_id=1, race_time_sec=25.1) > 0.0

    base = np.array([1.0], dtype=np.float32)
    same_act = np.array([[0.8, 0.0, 0.0, 0.0]], dtype=np.float32)
    clean = compute_hybrid_racer_reward(base, same_act, same_act)
    with_wall = compute_hybrid_racer_reward(base, same_act, same_act, wall_hits=1.0)
    with_shield_flag = compute_hybrid_racer_reward(base, same_act, same_act, shield_active_flags=0b0101)
    assert with_wall[0] < clean[0]
    assert with_shield_flag[0] < clean[0]


def test_racer_cross_sector_wraparound_progress_continuity() -> None:
    from ml.master_training.racer_trainer import compute_wrapped_progress_delta

    assert compute_wrapped_progress_delta(5788.0, 4.0, 5793.0) == pytest.approx(9.0, abs=1e-4)
    assert compute_wrapped_progress_delta(4.0, 5788.0, 5793.0) == pytest.approx(-9.0, abs=1e-4)
    assert compute_wrapped_progress_delta(100.0, 112.5, 5793.0) == pytest.approx(12.5, abs=1e-4)


def test_strategist_rejects_zero_lap_negative_lap_and_unknown_compound_stints() -> None:
    reproj = CrossStintReProjector(beam_width=8)
    cases = [
        ([{"compound": "Medium", "laps": 10}, {"compound": "Hard", "laps": 0}], 10),
        ([{"compound": "Medium", "laps": 12}, {"compound": "Hard", "laps": -2}], 10),
        ([{"compound": "Medium", "laps": 5}, {"compound": "HyperSoft", "laps": 5}], 10),
        ([{"compound": "Soft", "laps": 45}, {"compound": "Hard", "laps": 8}], 53),
    ]
    for bad_plan, total_laps in cases:
        repaired, ev = reproj.validate_and_reproject(bad_plan, is_wet_race=False, total_laps=total_laps)
        assert ev is not None, f"expected re-projection for invalid plan {bad_plan}"
        assert sum(s["laps"] for s in repaired) == total_laps
        assert all(s["laps"] >= 1 for s in repaired)
        assert len({s["compound"] for s in repaired}) >= 2


def test_kaggle_worker_wall_clock_t0_build_rs_hash_and_sigkill(tmp_path: Path) -> None:
    from ml.master_training.kaggle_worker import compute_remaining_wall_budget

    rem = compute_remaining_wall_budget(start_mono=100.0, now_mono=700.0, wall_minutes=480.0, reserve_minutes=12.0)
    assert rem == pytest.approx(470.0 * 60.0)
    with pytest.raises(ValueError, match="reserve"):
        compute_remaining_wall_budget(start_mono=0.0, now_mono=469.0 * 60.0, wall_minutes=480.0, reserve_minutes=12.0)

    repo = tmp_path / "repo"
    (repo / "crates" / "py-bridge" / "src").mkdir(parents=True)
    (repo / "crates" / "py-bridge" / "src" / "lib.rs").write_text("pub fn a() {}\n", encoding="utf-8")
    (repo / "crates" / "py-bridge" / "build.rs").write_text("fn main() {}\n", encoding="utf-8")
    (repo / "crates" / "py-bridge" / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    h_base = compute_rust_src_sha256(repo, "cp310-linux_x86_64")
    (repo / "crates" / "py-bridge" / "build.rs").write_text("fn main() { /*x*/ }\n", encoding="utf-8")
    assert compute_rust_src_sha256(repo, "cp310-linux_x86_64") != h_base
    (repo / "crates" / "py-bridge" / "build.rs").write_text("fn main() {}\n", encoding="utf-8")
    (repo / "crates" / "py-bridge" / "pyproject.toml").write_text("[project]\nname='y'\n", encoding="utf-8")
    assert compute_rust_src_sha256(repo, "cp310-linux_x86_64") != h_base

    hang_script = (
        "import signal, time\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "time.sleep(10)\n"
    )
    res = run_orchestrator_guarded(
        [sys.executable, "-c", hang_script],
        wall_budget_sec=0.4,
        reserve_sec=0.25,
        sigterm_grace_sec=0.2,
        sigkill_grace_sec=0.2,
    )
    assert res["signals_sent"] == ["SIGINT", "SIGTERM", "SIGKILL"]
