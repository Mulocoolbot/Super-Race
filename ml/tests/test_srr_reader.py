from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zstandard as zstd

from ml.broadcast.srr_reader import (
    CHUNK_PAYLOAD_HEADER_STRUCT,
    CHUNK_TICKS_60S,
    COMPACT_CAR_STATE_STRUCT,
    DENSE_FRAME_HEADER_STRUCT,
    EVENT_KIND_MILESTONE,
    EVENT_RECORD_HEADER_STRUCT,
    MAX_CHUNK_UNCOMPRESSED_BYTES,
    MAX_METADATA_BYTES,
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


def _crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _pack_chunk_payload(chunk_idx: int, ticks: List[int], events: List[Tuple[int, int]] | None = None) -> bytes:
    ev_list = events or []
    buf = bytearray()
    buf.extend(CHUNK_PAYLOAD_HEADER_STRUCT.pack(chunk_idx, len(ticks), len(ev_list), 0))
    for t in ticks:
        buf.extend(DENSE_FRAME_HEADER_STRUCT.pack(t, t / 60.0, 0.0, 34.0, 0.25, 0.55, 1, 0, 0))
        for cid in range(NUM_CARS_SRR):
            buf.extend(
                COMPACT_CAR_STATE_STRUCT.pack(
                    0.0, 0.0, 0.0, 0.0, 75.0, float(cid * 10), 0.0, 0.1, 100.0, 50.0, 1.0,
                    1, 1, 11000,
                    cid, cid // 2, cid + 1, 1, 0, 0,
                )
            )
    milestone_struct = struct.Struct("<QfHHBBBBI")
    for tick, m_kind in ev_list:
        buf.extend(EVENT_RECORD_HEADER_STRUCT.pack(tick, EVENT_KIND_MILESTONE, m_kind, 24, 0))
        buf.extend(milestone_struct.pack(tick, 1.0, 1, 1, m_kind, 0, 1, 1, 0))
    return bytes(buf)


def _build_synthetic_srr(
    out_path: Path,
    chunks_ticks: List[List[int]] | None = None,
    *,
    zstd_level: int = 3,
    override_header_events: int | None = None,
    override_claimed_uncompressed: int | None = None,
    override_meta_raw: bytes | None = None,
    override_chunk_comp: bytes | None = None,
) -> Tuple[Path, List[Dict[str, Any]]]:
    if chunks_ticks is None:
        chunks_ticks = [[0, 30, 3570], [3600, 3630, 3720]]

    cctx = zstd.ZstdCompressor(level=zstd_level)
    meta_raw = override_meta_raw if override_meta_raw is not None else json.dumps(
        {"schema_version": 1, "track_slug": "monza", "total_laps": 5, "drivers": []}
    ).encode("utf-8")
    meta_comp = cctx.compress(meta_raw)
    meta_crc = _crc32(meta_comp)

    body = bytearray()
    entries_bytes = bytearray()
    pq_rows: List[Dict[str, Any]] = []
    meta_offset = 64
    cursor = meta_offset + len(meta_comp)
    total_dense = 0
    total_events = 0

    for ci, ticks in enumerate(chunks_ticks):
        ev_list = [(ticks[0], 1)] if ticks else []
        raw_payload = _pack_chunk_payload(ci, ticks, ev_list)
        comp = override_chunk_comp if (override_chunk_comp is not None and ci == 0) else cctx.compress(raw_payload)
        claimed_len = override_claimed_uncompressed if (override_claimed_uncompressed is not None and ci == 0) else len(raw_payload)
        ccrc = _crc32(comp)
        start_tick = ci * CHUNK_TICKS_60S
        end_tick = start_tick + CHUNK_TICKS_60S
        entries_bytes.extend(
            SRR_CHUNK_INDEX_STRUCT.pack(
                cursor, ci, start_tick, end_tick, len(comp), claimed_len,
                len(ticks), len(ev_list), 0.25, 0.55, ccrc, 0,
            )
        )
        pq_rows.append(
            {
                "race_id": "test_race_0",
                "track_slug": "monza",
                "srr_path": str(out_path),
                "chunk_idx": ci,
                "start_tick": start_tick,
                "end_tick": end_tick,
                "byte_offset": cursor,
                "compressed_len": len(comp),
                "uncompressed_len": claimed_len,
                "dense_frames": len(ticks),
                "event_count": len(ev_list),
                "max_drama": 0.25,
                "mean_drama": 0.15,
                "max_lookahead_4s": 0.55,
                "has_incident": False,
            }
        )
        body.extend(comp)
        cursor += len(comp)
        total_dense += len(ticks)
        total_events += len(ev_list)

    index_offset = cursor
    footer_crc = _crc32(bytes(entries_bytes))
    header = SRR_FILE_HEADER_STRUCT.pack(
        SRR_MAGIC,
        SRR_VERSION,
        0,
        len(chunks_ticks),
        total_dense,
        total_events if override_header_events is None else override_header_events,
        len(meta_comp),
        len(chunks_ticks) * CHUNK_TICKS_60S,
        123456,
        202645,
        meta_offset,
        index_offset,
    )
    trailer = SRR_FOOTER_TRAILER_STRUCT.pack(footer_crc, meta_crc, len(entries_bytes), SRR_END_MAGIC)
    out_path.write_bytes(header + meta_comp + bytes(body) + bytes(entries_bytes) + trailer)
    return out_path, pq_rows


def _write_parquet(pq_path: Path, rows: List[Dict[str, Any]], drop_col: str | None = None) -> Path:
    data = {col: [r[col] for r in rows] for col in REQUIRED_PARQUET_COLUMNS if col != drop_col}
    pq.write_table(pa.Table.from_pydict(data), str(pq_path))
    return pq_path


def test_roundtrip_valid_srr(tmp_path: Path) -> None:
    srr_path, _ = _build_synthetic_srr(tmp_path / "valid.srr")
    with SrrReader(srr_path) as reader:
        assert reader.header.chunk_count == 2
        assert reader.metadata["track_slug"] == "monza"
        c0 = reader.read_chunk(0)
        assert c0["dense_frame_count"] == 3
        assert len(c0["dense_frames"][0]["cars"]) == NUM_CARS_SRR
        assert c0["event_count"] == 1


def test_corrupt_footer_crc32(tmp_path: Path) -> None:
    srr_path, _ = _build_synthetic_srr(tmp_path / "bad_footer.srr")
    raw = bytearray(srr_path.read_bytes())
    raw[-20] ^= 0x01
    srr_path.write_bytes(bytes(raw))
    with pytest.raises(SrrFormatError, match="footer CRC32"):
        SrrReader(srr_path).close()


def test_corrupt_metadata_crc32(tmp_path: Path) -> None:
    srr_path, _ = _build_synthetic_srr(tmp_path / "bad_meta.srr")
    raw = bytearray(srr_path.read_bytes())
    raw[66] ^= 0x01
    srr_path.write_bytes(bytes(raw))
    with pytest.raises(SrrFormatError, match="metadata CRC32"):
        SrrReader(srr_path).close()


def test_corrupt_chunk_crc32(tmp_path: Path) -> None:
    srr_path, pq_rows = _build_synthetic_srr(tmp_path / "bad_chunk.srr")
    raw = bytearray(srr_path.read_bytes())
    raw[pq_rows[0]["byte_offset"] + 2] ^= 0x01
    srr_path.write_bytes(bytes(raw))
    with SrrReader(srr_path) as reader:
        with pytest.raises(SrrFormatError, match="chunk 0 CRC32"):
            reader.read_chunk(0)


@pytest.mark.parametrize("case_name", ["empty_and_header", "metadata_and_chunk", "footer_and_trailer", "bad_end_magic"])
def test_truncation_six_points_and_bad_end_magic(tmp_path: Path, case_name: str) -> None:
    srr_path, _ = _build_synthetic_srr(tmp_path / "base.srr")
    orig = srr_path.read_bytes()
    if case_name == "empty_and_header":
        for cut in (0, 32):
            p = tmp_path / f"cut_{cut}.srr"
            p.write_bytes(orig[:cut])
            with pytest.raises(SrrFormatError):
                SrrReader(p).close()
    elif case_name == "metadata_and_chunk":
        for cut in (70, 120):
            p = tmp_path / f"cut_{cut}.srr"
            p.write_bytes(orig[:cut])
            with pytest.raises(SrrFormatError):
                SrrReader(p).close()
    elif case_name == "footer_and_trailer":
        for cut in (len(orig) - 24, len(orig) - 4):
            p = tmp_path / f"cut_{cut}.srr"
            p.write_bytes(orig[:cut])
            with pytest.raises(SrrFormatError):
                SrrReader(p).close()
    else:
        p = tmp_path / "bad_magic.srr"
        bad = bytearray(orig)
        bad[-4:] = b"XXXX"
        p.write_bytes(bytes(bad))
        with pytest.raises(SrrFormatError, match="end magic"):
            SrrReader(p).close()


def test_zip_bomb_claimed_over_32mib(tmp_path: Path) -> None:
    srr_path, _ = _build_synthetic_srr(
        tmp_path / "bomb_claim.srr",
        override_claimed_uncompressed=MAX_CHUNK_UNCOMPRESSED_BYTES + 1,
    )
    with SrrReader(srr_path) as reader:
        with pytest.raises(SrrFormatError, match="anti-zip-bomb"):
            reader.read_chunk(0)


def test_zip_bomb_deceptive_stream_2mib(tmp_path: Path) -> None:
    cctx = zstd.ZstdCompressor(level=3)
    deceptive_raw = b"\x00" * (2 * 1024 * 1024)
    deceptive_comp = cctx.compress(deceptive_raw)
    srr_path, _ = _build_synthetic_srr(
        tmp_path / "bomb_stream.srr",
        override_chunk_comp=deceptive_comp,
        override_claimed_uncompressed=1024,
    )
    with SrrReader(srr_path) as reader:
        with pytest.raises(SrrFormatError, match="anti-zip-bomb"):
            reader.read_chunk(0)


def test_zip_bomb_metadata_over_4mib(tmp_path: Path) -> None:
    huge_meta = b'{"pad":"' + (b"a" * (MAX_METADATA_BYTES + 128)) + b'"}'
    srr_path, _ = _build_synthetic_srr(tmp_path / "bomb_meta.srr", override_meta_raw=huge_meta)
    with pytest.raises(SrrFormatError, match="anti-zip-bomb"):
        SrrReader(srr_path).close()


def test_tampered_header_counters(tmp_path: Path) -> None:
    srr_path, _ = _build_synthetic_srr(tmp_path / "bad_count.srr", override_header_events=999)
    with pytest.raises(SrrFormatError, match="event_count mismatch"):
        verify_srr_archive(srr_path)


def test_parquet_valid_crosscheck(tmp_path: Path) -> None:
    srr_path, rows = _build_synthetic_srr(tmp_path / "pq_ok.srr")
    pq_path = _write_parquet(tmp_path / "harvest_index.parquet", rows)
    res = verify_srr_archive(srr_path, pq_path)
    assert res["valid"] is True
    assert res["parquet_rows_checked"] == 2


def test_parquet_byte_offset_mismatch(tmp_path: Path) -> None:
    srr_path, rows = _build_synthetic_srr(tmp_path / "pq_bad_off.srr")
    rows[0]["byte_offset"] += 1
    pq_path = _write_parquet(tmp_path / "bad_off.parquet", rows)
    with pytest.raises(SrrFormatError, match="byte_offset mismatch"):
        verify_srr_archive(srr_path, pq_path)


@pytest.mark.parametrize("missing_col", ["race_id", "track_slug", "byte_offset", "max_lookahead_4s", "has_incident"])
def test_parquet_missing_required_column(tmp_path: Path, missing_col: str) -> None:
    srr_path, rows = _build_synthetic_srr(tmp_path / f"pq_miss_{missing_col}.srr")
    pq_path = _write_parquet(tmp_path / f"miss_{missing_col}.parquet", rows, drop_col=missing_col)
    with pytest.raises(SrrFormatError, match="missing required columns"):
        verify_srr_archive(srr_path, pq_path)


def test_extract_lookahead_window_cross_chunk_boundary(tmp_path: Path) -> None:
    srr_path, _ = _build_synthetic_srr(
        tmp_path / "cross_chunk.srr",
        chunks_ticks=[[0, 3540, 3570], [3600, 3630, 3900]],
    )
    with SrrReader(srr_path) as reader:
        win = reader.extract_lookahead_window(start_tick=3540, window_ticks=240)
        assert win["chunks_read"] == [0, 1]
        ticks = [df["tick"] for df in win["dense_frames"]]
        assert ticks == [3540, 3570, 3600, 3630]


@pytest.mark.parametrize("bad_idx", [-1, 2])
def test_oob_chunk_idx(tmp_path: Path, bad_idx: int) -> None:
    srr_path, _ = _build_synthetic_srr(tmp_path / "oob.srr")
    with SrrReader(srr_path) as reader:
        with pytest.raises(SrrFormatError, match="out of bounds"):
            reader.read_chunk(bad_idx)
