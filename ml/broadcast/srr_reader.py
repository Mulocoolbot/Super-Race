from __future__ import annotations

import io
import json
import mmap
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pyarrow.parquet as pq
import zstandard as zstd

SRR_MAGIC = b"SRR1"
SRR_END_MAGIC = b"1RRS"
SRR_VERSION = 1

CHUNK_TICKS_60S = 3600
DENSE_FRAME_STRIDE_TICKS = 30
NUM_CARS_SRR = 20

MAX_METADATA_BYTES = 4 * 1024 * 1024
MAX_CHUNK_UNCOMPRESSED_BYTES = 32 * 1024 * 1024

EVENT_KIND_DAMAGE = 1
EVENT_KIND_HAZARD = 2
EVENT_KIND_RADIO = 3
EVENT_KIND_MARSHAL = 4
EVENT_KIND_MILESTONE = 5
EVENT_KIND_REPAIR = 6

# Explicit little-endian structs mirroring crates/py-bridge/src/replay_writer.rs.
SRR_FILE_HEADER_STRUCT = struct.Struct("<4sHHIIIIQQQQQ")
SRR_CHUNK_INDEX_STRUCT = struct.Struct("<QIIIIIHHffII")
SRR_FOOTER_TRAILER_STRUCT = struct.Struct("<III4s")
CHUNK_PAYLOAD_HEADER_STRUCT = struct.Struct("<IIII")
DENSE_FRAME_HEADER_STRUCT = struct.Struct("<QfffffHBB")
COMPACT_CAR_STATE_STRUCT = struct.Struct("<11f3H6B")
SPARSE_IMPACT_ENTRY_STRUCT = struct.Struct("<B3s19fHBB4B")
EVENT_RECORD_HEADER_STRUCT = struct.Struct("<QBBHI")

EVENT_PAYLOAD_STRUCTS: Dict[int, struct.Struct] = {
    EVENT_KIND_DAMAGE: struct.Struct("<QII12fH7B7s"),
    EVENT_KIND_HAZARD: struct.Struct("<I10fH6B"),
    EVENT_KIND_RADIO: struct.Struct("<QIffHH8B8s"),
    EVENT_KIND_MARSHAL: struct.Struct("<I6fH6B"),
    EVENT_KIND_MILESTONE: struct.Struct("<QfHHBBBBI"),
    EVENT_KIND_REPAIR: struct.Struct("<HBB"),
}

EVENT_PAYLOAD_SIZES: Dict[int, int] = {
    EVENT_KIND_DAMAGE: 80,
    EVENT_KIND_HAZARD: 52,
    EVENT_KIND_RADIO: 40,
    EVENT_KIND_MARSHAL: 36,
    EVENT_KIND_MILESTONE: 24,
    EVENT_KIND_REPAIR: 4,
}

# Import-time binary contract assertions matching Rust compile-time assertions.
assert SRR_FILE_HEADER_STRUCT.size == 64
assert SRR_CHUNK_INDEX_STRUCT.size == 48
assert SRR_FOOTER_TRAILER_STRUCT.size == 16
assert CHUNK_PAYLOAD_HEADER_STRUCT.size == 16
assert DENSE_FRAME_HEADER_STRUCT.size == 32
assert COMPACT_CAR_STATE_STRUCT.size == 56
assert SPARSE_IMPACT_ENTRY_STRUCT.size == 88
assert EVENT_RECORD_HEADER_STRUCT.size == 16
for _kind, _expected_size in EVENT_PAYLOAD_SIZES.items():
    assert EVENT_PAYLOAD_STRUCTS[_kind].size == _expected_size

REQUIRED_PARQUET_COLUMNS: Tuple[str, ...] = (
    "race_id",
    "track_slug",
    "srr_path",
    "chunk_idx",
    "start_tick",
    "end_tick",
    "byte_offset",
    "compressed_len",
    "uncompressed_len",
    "dense_frames",
    "event_count",
    "max_drama",
    "mean_drama",
    "max_lookahead_4s",
    "has_incident",
)


class SrrFormatError(ValueError):
    """Raised on SRR v1 format, CRC32, bounds, or zip-bomb violations."""


def _align8(n: int) -> int:
    return (n + 7) & ~7


def _crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _decompress_bounded(
    compressed: bytes,
    max_bytes: int,
    expected_size: Optional[int] = None,
    label: str = "payload",
) -> bytes:
    if max_bytes <= 0:
        raise SrrFormatError(f"invalid max_bytes={max_bytes} for {label}")
    limit = min(max_bytes, expected_size) if expected_size is not None else max_bytes
    dctx = zstd.ZstdDecompressor()
    chunks: List[bytes] = []
    total = 0
    try:
        with dctx.stream_reader(io.BytesIO(compressed)) as reader:
            while True:
                piece = reader.read(65536)
                if not piece:
                    break
                total += len(piece)
                if total > limit:
                    raise SrrFormatError(
                        f"anti-zip-bomb triggered on {label}: decoded bytes exceeded limit {limit}"
                    )
                chunks.append(piece)
    except SrrFormatError:
        raise
    except Exception as exc:
        raise SrrFormatError(f"zstd decompression failed for {label}: {exc}") from exc

    decoded = b"".join(chunks)
    if expected_size is not None and len(decoded) != expected_size:
        raise SrrFormatError(
            f"decompressed size mismatch for {label}: got {len(decoded)}, expected {expected_size}"
        )
    return decoded


@dataclass(frozen=True)
class SrrHeader:
    magic: bytes
    version: int
    flags: int
    chunk_count: int
    dense_frame_count: int
    event_count: int
    metadata_len: int
    total_ticks: int
    track_slug_hash: int
    race_seed: int
    metadata_offset: int
    index_offset: int


@dataclass(frozen=True)
class SrrChunkEntry:
    byte_offset: int
    chunk_idx: int
    start_tick: int
    end_tick: int
    compressed_len: int
    uncompressed_len: int
    dense_frames: int
    event_count: int
    max_drama_score: float
    max_lookahead_4s: float
    chunk_crc32: int
    reserved: int


def _parse_event_payload(kind: int, raw: bytes) -> Dict[str, Any]:
    parser = EVENT_PAYLOAD_STRUCTS.get(kind)
    if parser is None:
        return {"raw_hex": raw.hex()}
    vals = parser.unpack(raw)
    if kind == EVENT_KIND_DAMAGE:
        return {
            "kind": "damage",
            "tick": vals[0],
            "event_id": vals[1],
            "deflected_hazard_id": vals[2],
            "impact_pos": [vals[3], vals[4], vals[5]],
            "impact_normal": [vals[6], vals[7], vals[8]],
            "car_vel": [vals[9], vals[10], vals[11]],
            "impact_energy_j": vals[12],
            "relative_speed_mps": vals[13],
            "tecpro_compression_m": vals[14],
            "sector_id": vals[15],
            "car_id": vals[16],
            "other_car_id": vals[17],
            "team_id": vals[18],
            "slot": vals[19],
            "surface": vals[20],
            "spawn_shard_count": vals[21],
            "flags": vals[22],
        }
    if kind == EVENT_KIND_HAZARD:
        return {
            "kind": "hazard",
            "id": vals[0],
            "spline_s": vals[1],
            "lateral_u": vals[2],
            "world_pos": [vals[3], vals[4], vals[5]],
            "world_vel": [vals[6], vals[7], vals[8]],
            "radius_m": vals[9],
            "severity": vals[10],
            "sector_id": vals[11],
            "hazard_kind": vals[12],
            "origin_team_id": vals[13],
            "origin_slot": vals[14],
            "hit_count": vals[15],
            "assigned_marshal_id": vals[16],
            "flags": vals[17],
        }
    if kind == EVENT_KIND_RADIO:
        return {
            "kind": "radio",
            "tick": vals[0],
            "trigger_id": vals[1],
            "value_a": vals[2],
            "value_b": vals[3],
            "lap": vals[4],
            "sector_id": vals[5],
            "team_id": vals[6],
            "car_id": vals[7],
            "subject_car_id": vals[8],
            "radio_kind": vals[9],
            "urgency": vals[10],
            "speaker_hint": vals[11],
            "target_compound": vals[12],
            "radio_flags": vals[13],
        }
    if kind == EVENT_KIND_MARSHAL:
        return {
            "kind": "marshal",
            "target_hazard_id": vals[0],
            "world_pos": [vals[1], vals[2], vals[3]],
            "facing_yaw_rad": vals[4],
            "move_speed_mps": vals[5],
            "action_progress": vals[6],
            "sector_id": vals[7],
            "marshal_id": vals[8],
            "post_id": vals[9],
            "state": vals[10],
            "action": vals[11],
            "carrying_slot": vals[12],
            "carrying_team_id": vals[13],
        }
    if kind == EVENT_KIND_MILESTONE:
        return {
            "kind": "milestone",
            "tick": vals[0],
            "value_f32": vals[1],
            "lap": vals[2],
            "sector_id": vals[3],
            "milestone_kind": vals[4],
            "primary_car_id": vals[5],
            "secondary_car_id": vals[6],
            "position": vals[7],
            "extra_flags": vals[8],
        }
    return {
        "kind": "repair",
        "repaired_parts_mask": vals[0],
        "car_id": vals[1],
        "flags": vals[2],
    }


def _decode_chunk_payload(chunk_idx: int, raw: bytes) -> Dict[str, Any]:
    if len(raw) < CHUNK_PAYLOAD_HEADER_STRUCT.size:
        raise SrrFormatError(f"chunk {chunk_idx} payload shorter than header")
    p_chunk_idx, dense_count, event_count, flags = CHUNK_PAYLOAD_HEADER_STRUCT.unpack_from(raw, 0)
    if p_chunk_idx != chunk_idx:
        raise SrrFormatError(
            f"chunk header index mismatch: header={p_chunk_idx}, expected={chunk_idx}"
        )

    offset = CHUNK_PAYLOAD_HEADER_STRUCT.size
    dense_frames: List[Dict[str, Any]] = []
    for f_idx in range(dense_count):
        if offset + DENSE_FRAME_HEADER_STRUCT.size > len(raw):
            raise SrrFormatError(f"chunk {chunk_idx} truncated at dense frame {f_idx} header")
        (
            tick,
            race_time_sec,
            track_wetness,
            track_temp_c,
            drama_score,
            lookahead_drama_4s,
            leader_lap,
            flag_state,
            sparse_impact_count,
        ) = DENSE_FRAME_HEADER_STRUCT.unpack_from(raw, offset)
        offset += DENSE_FRAME_HEADER_STRUCT.size

        cars: List[Dict[str, Any]] = []
        cars_bytes = NUM_CARS_SRR * COMPACT_CAR_STATE_STRUCT.size
        if offset + cars_bytes > len(raw):
            raise SrrFormatError(f"chunk {chunk_idx} truncated at dense frame {f_idx} cars")
        for _ in range(NUM_CARS_SRR):
            cv = COMPACT_CAR_STATE_STRUCT.unpack_from(raw, offset)
            offset += COMPACT_CAR_STATE_STRUCT.size
            cars.append(
                {
                    "pos_xyz": [cv[0], cv[1], cv[2]],
                    "yaw_rad": cv[3],
                    "speed_mps": cv[4],
                    "spline_s": cv[5],
                    "lateral_u": cv[6],
                    "tyre_wear": cv[7],
                    "tyre_temp_c": cv[8],
                    "fuel_kg": cv[9],
                    "gap_ahead_sec": cv[10],
                    "sector": cv[11],
                    "lap": cv[12],
                    "rpm_scaled": cv[13],
                    "car_id": cv[14],
                    "team_id": cv[15],
                    "position": cv[16],
                    "compound": cv[17],
                    "flags": cv[18],
                    "status": cv[19],
                }
            )

        impacts: List[Dict[str, Any]] = []
        imp_bytes = sparse_impact_count * SPARSE_IMPACT_ENTRY_STRUCT.size
        if offset + imp_bytes > len(raw):
            raise SrrFormatError(f"chunk {chunk_idx} truncated at dense frame {f_idx} impacts")
        for _ in range(sparse_impact_count):
            iv = SPARSE_IMPACT_ENTRY_STRUCT.unpack_from(raw, offset)
            offset += SPARSE_IMPACT_ENTRY_STRUCT.size
            impacts.append(
                {
                    "car_id": iv[0],
                    "detached_parts_mask": iv[21],
                    "tethered_wheels_mask": iv[22],
                    "active_puncture_mask": iv[23],
                }
            )

        dense_frames.append(
            {
                "tick": tick,
                "race_time_sec": race_time_sec,
                "track_wetness": track_wetness,
                "track_temp_c": track_temp_c,
                "drama_score": drama_score,
                "lookahead_drama_4s": lookahead_drama_4s,
                "leader_lap": leader_lap,
                "flag_state": flag_state,
                "cars": cars,
                "sparse_impacts": impacts,
            }
        )

    events: List[Dict[str, Any]] = []
    for e_idx in range(event_count):
        rec_start = offset
        if offset + EVENT_RECORD_HEADER_STRUCT.size > len(raw):
            raise SrrFormatError(f"chunk {chunk_idx} truncated at event {e_idx} header")
        tick, kind, ev_flags, payload_len, _reserved = EVENT_RECORD_HEADER_STRUCT.unpack_from(
            raw, offset
        )
        offset += EVENT_RECORD_HEADER_STRUCT.size
        expected_len = EVENT_PAYLOAD_SIZES.get(kind)
        if expected_len is None:
            raise SrrFormatError(f"chunk {chunk_idx} event {e_idx} has unknown event kind={kind}")
        if payload_len != expected_len:
            raise SrrFormatError(
                f"chunk {chunk_idx} event {e_idx} kind={kind} payload_len={payload_len} != {expected_len}"
            )
        if offset + payload_len > len(raw):
            raise SrrFormatError(f"chunk {chunk_idx} truncated at event {e_idx} payload")
        payload_bytes = raw[offset : offset + payload_len]
        pad_start = offset + payload_len
        offset = rec_start + _align8((offset - rec_start) + payload_len)
        if offset > len(raw):
            raise SrrFormatError(f"chunk {chunk_idx} truncated at event {e_idx} align8 padding")
        if offset > pad_start and any(b != 0 for b in raw[pad_start:offset]):
            raise SrrFormatError(
                f"chunk {chunk_idx} event {e_idx} has non-zero align8 padding bytes"
            )
        events.append(
            {
                "tick": tick,
                "kind_id": kind,
                "flags": ev_flags,
                "payload": _parse_event_payload(kind, payload_bytes),
            }
        )

    if offset != len(raw):
        raise SrrFormatError(
            f"chunk {chunk_idx} has trailing unread bytes: consumed={offset}, total={len(raw)}"
        )

    return {
        "chunk_idx": p_chunk_idx,
        "flags": flags,
        "dense_frame_count": dense_count,
        "event_count": event_count,
        "dense_frames": dense_frames,
        "events": events,
    }


class SrrReader:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file = self.path.open("rb")
        try:
            self._file.seek(0, io.SEEK_END)
            self.file_size = self._file.tell()
            if self.file_size < SRR_FILE_HEADER_STRUCT.size + SRR_FOOTER_TRAILER_STRUCT.size:
                raise SrrFormatError(
                    f"file '{self.path}' too small ({self.file_size} B) for SRR v1 envelope"
                )
            self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._parse_envelope()
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "SrrReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            mm.close()
            self._mm = None
        f = getattr(self, "_file", None)
        if f is not None:
            f.close()
            self._file = None

    def _parse_envelope(self) -> None:
        hdr_vals = SRR_FILE_HEADER_STRUCT.unpack_from(self._mm, 0)
        self.header = SrrHeader(*hdr_vals)
        if self.header.magic != SRR_MAGIC:
            raise SrrFormatError(f"bad SRR magic: {self.header.magic!r}")
        if self.header.version != SRR_VERSION:
            raise SrrFormatError(f"unsupported SRR version: {self.header.version}")
        if self.header.metadata_offset != SRR_FILE_HEADER_STRUCT.size:
            raise SrrFormatError(
                f"invalid metadata_offset={self.header.metadata_offset}, expected 64"
            )
        if self.header.metadata_len == 0:
            raise SrrFormatError("metadata_len must be > 0")
        if self.header.metadata_len > MAX_METADATA_BYTES:
            raise SrrFormatError(
                f"metadata_len={self.header.metadata_len} exceeds 4 MiB safety limit"
            )

        trailer_offset = self.file_size - SRR_FOOTER_TRAILER_STRUCT.size
        footer_crc32, metadata_crc32, footer_len, end_magic = SRR_FOOTER_TRAILER_STRUCT.unpack_from(
            self._mm, trailer_offset
        )
        if end_magic != SRR_END_MAGIC:
            raise SrrFormatError(f"bad SRR end magic: {end_magic!r}")

        expected_footer_len = self.header.chunk_count * SRR_CHUNK_INDEX_STRUCT.size
        if footer_len != expected_footer_len:
            raise SrrFormatError(
                f"footer_len mismatch: trailer={footer_len}, expected={expected_footer_len}"
            )
        if self.header.index_offset + footer_len != trailer_offset:
            raise SrrFormatError("index_offset + footer_len does not match trailer offset")

        meta_end = self.header.metadata_offset + self.header.metadata_len
        if meta_end > self.header.index_offset:
            raise SrrFormatError("metadata block overlaps chunk index table")

        footer_bytes = bytes(self._mm[self.header.index_offset : trailer_offset])
        actual_footer_crc = _crc32(footer_bytes)
        if actual_footer_crc != footer_crc32:
            raise SrrFormatError(
                f"footer CRC32 mismatch: got 0x{actual_footer_crc:08x}, expected 0x{footer_crc32:08x}"
            )

        meta_comp = bytes(self._mm[self.header.metadata_offset : meta_end])
        actual_meta_crc = _crc32(meta_comp)
        if actual_meta_crc != metadata_crc32:
            raise SrrFormatError(
                f"metadata CRC32 mismatch: got 0x{actual_meta_crc:08x}, expected 0x{metadata_crc32:08x}"
            )
        meta_raw = _decompress_bounded(meta_comp, MAX_METADATA_BYTES, label="metadata")
        try:
            self.metadata: Dict[str, Any] = json.loads(meta_raw.decode("utf-8"))
        except Exception as exc:
            raise SrrFormatError(f"invalid metadata JSON: {exc}") from exc

        self.chunk_entries: List[SrrChunkEntry] = []
        for i in range(self.header.chunk_count):
            off = i * SRR_CHUNK_INDEX_STRUCT.size
            entry = SrrChunkEntry(*SRR_CHUNK_INDEX_STRUCT.unpack_from(footer_bytes, off))
            if entry.chunk_idx != i:
                raise SrrFormatError(f"index entry {i} has mismatched chunk_idx={entry.chunk_idx}")
            if entry.compressed_len == 0:
                raise SrrFormatError(f"chunk {i} compressed_len must be > 0")
            if entry.uncompressed_len < CHUNK_PAYLOAD_HEADER_STRUCT.size:
                raise SrrFormatError(
                    f"chunk {i} uncompressed_len={entry.uncompressed_len} < header size"
                )
            if entry.end_tick < entry.start_tick:
                raise SrrFormatError(
                    f"chunk {i} end_tick={entry.end_tick} < start_tick={entry.start_tick}"
                )
            if entry.byte_offset < meta_end:
                raise SrrFormatError(f"chunk {i} byte_offset precedes metadata end")
            if entry.byte_offset + entry.compressed_len > self.header.index_offset:
                raise SrrFormatError(f"chunk {i} extends past index_offset")
            self.chunk_entries.append(entry)

    def read_chunk(self, chunk_idx: int) -> Dict[str, Any]:
        if not isinstance(chunk_idx, int) or isinstance(chunk_idx, bool):
            raise SrrFormatError(f"chunk_idx must be int, got {type(chunk_idx).__name__}")
        if chunk_idx < 0 or chunk_idx >= self.header.chunk_count:
            raise SrrFormatError(
                f"chunk_idx out of bounds: {chunk_idx} (valid 0..{self.header.chunk_count - 1})"
            )
        entry = self.chunk_entries[chunk_idx]
        if entry.uncompressed_len > MAX_CHUNK_UNCOMPRESSED_BYTES:
            raise SrrFormatError(
                f"anti-zip-bomb: chunk {chunk_idx} claims uncompressed_len={entry.uncompressed_len} "
                f"> {MAX_CHUNK_UNCOMPRESSED_BYTES}"
            )
        comp = bytes(self._mm[entry.byte_offset : entry.byte_offset + entry.compressed_len])
        actual_crc = _crc32(comp)
        if actual_crc != entry.chunk_crc32:
            raise SrrFormatError(
                f"chunk {chunk_idx} CRC32 mismatch: got 0x{actual_crc:08x}, expected 0x{entry.chunk_crc32:08x}"
            )
        raw = _decompress_bounded(
            comp,
            max_bytes=MAX_CHUNK_UNCOMPRESSED_BYTES,
            expected_size=entry.uncompressed_len,
            label=f"chunk[{chunk_idx}]",
        )
        decoded = _decode_chunk_payload(chunk_idx, raw)
        if decoded["dense_frame_count"] != entry.dense_frames:
            raise SrrFormatError(
                f"chunk {chunk_idx} dense_frame_count mismatch: payload={decoded['dense_frame_count']}, index={entry.dense_frames}"
            )
        if decoded["event_count"] != entry.event_count:
            raise SrrFormatError(
                f"chunk {chunk_idx} event_count mismatch: payload={decoded['event_count']}, index={entry.event_count}"
            )
        return decoded

    def extract_lookahead_window(self, start_tick: int, window_ticks: int = 240) -> Dict[str, Any]:
        if start_tick < 0 or window_ticks < 0:
            raise SrrFormatError("start_tick and window_ticks must be non-negative")
        end_tick = start_tick + window_ticks
        overlapping = [
            e.chunk_idx
            for e in self.chunk_entries
            if e.end_tick > start_tick and e.start_tick <= end_tick
        ]
        dense_frames: List[Dict[str, Any]] = []
        events: List[Dict[str, Any]] = []
        max_drama = 0.0
        max_lookahead = 0.0

        for ci in overlapping:
            chunk = self.read_chunk(ci)
            for df in chunk["dense_frames"]:
                t = df["tick"]
                if start_tick <= t <= end_tick:
                    dense_frames.append(df)
                    if df["drama_score"] > max_drama:
                        max_drama = df["drama_score"]
                    if df["lookahead_drama_4s"] > max_lookahead:
                        max_lookahead = df["lookahead_drama_4s"]
            for ev in chunk["events"]:
                t = ev["tick"]
                if start_tick <= t <= end_tick:
                    events.append(ev)

        return {
            "start_tick": start_tick,
            "end_tick": end_tick,
            "chunks_read": overlapping,
            "dense_frames": dense_frames,
            "events": events,
            "max_drama": max_drama,
            "max_lookahead_4s": max_lookahead,
        }


def verify_srr_archive(
    srr_path: str | Path,
    parquet_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    srr_file = Path(srr_path)
    with SrrReader(srr_file) as reader:
        total_dense = 0
        total_events = 0
        for ci in range(reader.header.chunk_count):
            chunk = reader.read_chunk(ci)
            total_dense += chunk["dense_frame_count"]
            total_events += chunk["event_count"]

        if total_dense != reader.header.dense_frame_count:
            raise SrrFormatError(
                f"header dense_frame_count mismatch: sum={total_dense}, header={reader.header.dense_frame_count}"
            )
        if total_events != reader.header.event_count:
            raise SrrFormatError(
                f"header event_count mismatch: sum={total_events}, header={reader.header.event_count}"
            )

        parquet_rows_checked = 0
        if parquet_path is not None:
            pq_file = Path(parquet_path)
            table = pq.read_table(pq_file)
            missing = [col for col in REQUIRED_PARQUET_COLUMNS if col not in table.column_names]
            if missing:
                raise SrrFormatError(f"harvest_index.parquet missing required columns: {missing}")

            pydict = table.to_pydict()
            num_rows = table.num_rows
            resolved_target = str(srr_file.resolve())
            target_name = srr_file.name
            matching_indices = [
                idx
                for idx in range(num_rows)
                if str(Path(pydict["srr_path"][idx]).resolve()) == resolved_target
                or Path(pydict["srr_path"][idx]).name == target_name
            ]
            if not matching_indices:
                raise SrrFormatError(
                    f"no rows in '{pq_file}' matched archive '{srr_file}'"
                )

            seen_chunks = set()
            for idx in matching_indices:
                ci = int(pydict["chunk_idx"][idx])
                if ci < 0 or ci >= reader.header.chunk_count:
                    raise SrrFormatError(
                        f"parquet row {idx} chunk_idx={ci} out of bounds "
                        f"(valid 0..{reader.header.chunk_count - 1})"
                    )
                if ci in seen_chunks:
                    raise SrrFormatError(f"duplicate parquet row for chunk_idx={ci}")
                entry = reader.chunk_entries[ci]
                pq_off = int(pydict["byte_offset"][idx])
                pq_comp = int(pydict["compressed_len"][idx])
                pq_uncomp = int(pydict["uncompressed_len"][idx])
                if pq_off != entry.byte_offset:
                    raise SrrFormatError(
                        f"parquet chunk {ci} byte_offset mismatch: parquet={pq_off}, srr={entry.byte_offset}"
                    )
                if pq_comp != entry.compressed_len:
                    raise SrrFormatError(
                        f"parquet chunk {ci} compressed_len mismatch: parquet={pq_comp}, srr={entry.compressed_len}"
                    )
                if pq_uncomp != entry.uncompressed_len:
                    raise SrrFormatError(
                        f"parquet chunk {ci} uncompressed_len mismatch: parquet={pq_uncomp}, srr={entry.uncompressed_len}"
                    )
                seen_chunks.add(ci)
                parquet_rows_checked += 1

            if len(seen_chunks) != reader.header.chunk_count or len(matching_indices) != reader.header.chunk_count:
                raise SrrFormatError(
                    f"parquet chunk coverage mismatch: seen={len(seen_chunks)}, rows={len(matching_indices)}, expected={reader.header.chunk_count}"
                )

        return {
            "srr_path": str(srr_file),
            "chunk_count": reader.header.chunk_count,
            "dense_frame_count": total_dense,
            "event_count": total_events,
            "total_ticks": reader.header.total_ticks,
            "parquet_rows_checked": parquet_rows_checked,
            "valid": True,
        }
