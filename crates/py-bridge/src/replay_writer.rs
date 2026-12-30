use std::fs::{self, File};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sim_core::{
    DamageEvent, ImpactTelemetry, MarshalTask, PartRepairEvent, TeamRadioTrigger, TrackHazard,
};

// SRR v1 binary layout (explicit little-endian, zero unsafe / transmute).
pub const SRR_MAGIC: [u8; 4] = [0x53, 0x52, 0x52, 0x31]; // "SRR1"
pub const SRR_END_MAGIC: [u8; 4] = [0x31, 0x52, 0x52, 0x53]; // "1RRS"
pub const SRR_VERSION: u16 = 1;

pub const SRR_FILE_HEADER_SIZE: usize = 64;
pub const SRR_CHUNK_INDEX_ENTRY_SIZE: usize = 48;
pub const SRR_FOOTER_TRAILER_SIZE: usize = 16;
pub const CHUNK_PAYLOAD_HEADER_SIZE: usize = 16;
pub const DENSE_FRAME_HEADER_SIZE: usize = 32;
pub const COMPACT_CAR_STATE_SIZE: usize = 56;
pub const SPARSE_IMPACT_ENTRY_SIZE: usize = 88;
pub const EVENT_RECORD_HEADER_SIZE: usize = 16;

pub const PAYLOAD_DAMAGE_EVENT_SIZE: usize = 80;
pub const PAYLOAD_TRACK_HAZARD_SIZE: usize = 52;
pub const PAYLOAD_TEAM_RADIO_SIZE: usize = 40;
pub const PAYLOAD_MARSHAL_TASK_SIZE: usize = 36;
pub const PAYLOAD_SEMANTIC_MILESTONE_SIZE: usize = 24;
pub const PAYLOAD_PART_REPAIR_SIZE: usize = 4;

pub const EVENT_KIND_DAMAGE: u8 = 1;
pub const EVENT_KIND_HAZARD: u8 = 2;
pub const EVENT_KIND_RADIO: u8 = 3;
pub const EVENT_KIND_MARSHAL: u8 = 4;
pub const EVENT_KIND_MILESTONE: u8 = 5;
pub const EVENT_KIND_REPAIR: u8 = 6;

pub const MILESTONE_OVERTAKE: u8 = 1;
pub const MILESTONE_PIT_ENTRY: u8 = 2;
pub const MILESTONE_PIT_EXIT: u8 = 3;
pub const MILESTONE_FASTEST_LAP: u8 = 4;
pub const MILESTONE_LAP_LEADER_CHANGE: u8 = 5;
pub const MILESTONE_CHECKERED_FLAG: u8 = 6;

pub const CHUNK_TICKS_60S: u32 = 3600;
pub const DENSE_FRAME_STRIDE_TICKS: u64 = 30;
pub const NUM_CARS_SRR: usize = 20;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline]
pub const fn align8(n: usize) -> usize {
    (n + 7) & !7
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SrrFileHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub flags: u16,
    pub chunk_count: u32,
    pub dense_frame_count: u32,
    pub event_count: u32,
    pub metadata_len: u32,
    pub total_ticks: u64,
    pub track_slug_hash: u64,
    pub race_seed: u64,
    pub metadata_offset: u64,
    pub index_offset: u64,
}

impl SrrFileHeader {
    pub fn write_le(&self, out: &mut [u8]) {
        assert_eq!(out.len(), SRR_FILE_HEADER_SIZE);
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..12].copy_from_slice(&self.chunk_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.dense_frame_count.to_le_bytes());
        out[16..20].copy_from_slice(&self.event_count.to_le_bytes());
        out[20..24].copy_from_slice(&self.metadata_len.to_le_bytes());
        out[24..32].copy_from_slice(&self.total_ticks.to_le_bytes());
        out[32..40].copy_from_slice(&self.track_slug_hash.to_le_bytes());
        out[40..48].copy_from_slice(&self.race_seed.to_le_bytes());
        out[48..56].copy_from_slice(&self.metadata_offset.to_le_bytes());
        out[56..64].copy_from_slice(&self.index_offset.to_le_bytes());
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SrrChunkIndexEntry {
    pub byte_offset: u64,
    pub chunk_idx: u32,
    pub start_tick: u32,
    pub end_tick: u32,
    pub compressed_len: u32,
    pub uncompressed_len: u32,
    pub dense_frames: u16,
    pub event_count: u16,
    pub max_drama_score: f32,
    pub max_lookahead_4s: f32,
    pub chunk_crc32: u32,
    pub reserved: u32,
}

impl SrrChunkIndexEntry {
    pub fn write_le(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.byte_offset.to_le_bytes());
        out.extend_from_slice(&self.chunk_idx.to_le_bytes());
        out.extend_from_slice(&self.start_tick.to_le_bytes());
        out.extend_from_slice(&self.end_tick.to_le_bytes());
        out.extend_from_slice(&self.compressed_len.to_le_bytes());
        out.extend_from_slice(&self.uncompressed_len.to_le_bytes());
        out.extend_from_slice(&self.dense_frames.to_le_bytes());
        out.extend_from_slice(&self.event_count.to_le_bytes());
        out.extend_from_slice(&self.max_drama_score.to_le_bytes());
        out.extend_from_slice(&self.max_lookahead_4s.to_le_bytes());
        out.extend_from_slice(&self.chunk_crc32.to_le_bytes());
        out.extend_from_slice(&self.reserved.to_le_bytes());
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SrrFooterTrailer {
    pub footer_crc32: u32,
    pub metadata_crc32: u32,
    pub footer_len: u32,
    pub end_magic: [u8; 4],
}

impl SrrFooterTrailer {
    pub fn write_le(&self, out: &mut [u8]) {
        assert_eq!(out.len(), SRR_FOOTER_TRAILER_SIZE);
        out[0..4].copy_from_slice(&self.footer_crc32.to_le_bytes());
        out[4..8].copy_from_slice(&self.metadata_crc32.to_le_bytes());
        out[8..12].copy_from_slice(&self.footer_len.to_le_bytes());
        out[12..16].copy_from_slice(&self.end_magic);
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkPayloadHeader {
    pub chunk_idx: u32,
    pub dense_frame_count: u32,
    pub event_count: u32,
    pub flags: u32,
}

impl ChunkPayloadHeader {
    pub fn write_le(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.chunk_idx.to_le_bytes());
        out.extend_from_slice(&self.dense_frame_count.to_le_bytes());
        out.extend_from_slice(&self.event_count.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenseFrameHeader {
    pub tick: u64,
    pub race_time_sec: f32,
    pub track_wetness: f32,
    pub track_temp_c: f32,
    pub drama_score: f32,
    pub lookahead_drama_4s: f32,
    pub leader_lap: u16,
    pub flag_state: u8,
    pub sparse_impact_count: u8,
}

impl DenseFrameHeader {
    pub fn write_le(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.tick.to_le_bytes());
        out.extend_from_slice(&self.race_time_sec.to_le_bytes());
        out.extend_from_slice(&self.track_wetness.to_le_bytes());
        out.extend_from_slice(&self.track_temp_c.to_le_bytes());
        out.extend_from_slice(&self.drama_score.to_le_bytes());
        out.extend_from_slice(&self.lookahead_drama_4s.to_le_bytes());
        out.extend_from_slice(&self.leader_lap.to_le_bytes());
        out.push(self.flag_state);
        out.push(self.sparse_impact_count);
    }
}

// 11 * f32 (44 B) + 3 * u16 (6 B) + 6 * u8 (6 B) = 56 B.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompactCarState {
    pub pos_x: f32,
    pub pos_y: f32,
    pub pos_z: f32,
    pub yaw_rad: f32,
    pub speed_mps: f32,
    pub spline_s: f32,
    pub lateral_u: f32,
    pub tyre_wear: f32,
    pub tyre_temp_c: f32,
    pub fuel_kg: f32,
    pub gap_ahead_sec: f32,
    pub sector: u16,
    pub lap: u16,
    pub rpm_scaled: u16,
    pub car_id: u8,
    pub team_id: u8,
    pub position: u8,
    pub compound: u8,
    pub flags: u8,
    pub status: u8,
}

impl CompactCarState {
    pub const FLAG_DRS_ACTIVE: u8 = 1 << 0;
    pub const FLAG_DRS_AVAILABLE: u8 = 1 << 1;
    pub const FLAG_BLUE_FLAG: u8 = 1 << 2;
    pub const FLAG_DAMAGED: u8 = 1 << 3;
    pub const STATUS_IN_PIT: u8 = 1 << 0;
    pub const STATUS_DNF: u8 = 1 << 1;

    pub fn write_le(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.pos_x.to_le_bytes());
        out.extend_from_slice(&self.pos_y.to_le_bytes());
        out.extend_from_slice(&self.pos_z.to_le_bytes());
        out.extend_from_slice(&self.yaw_rad.to_le_bytes());
        out.extend_from_slice(&self.speed_mps.to_le_bytes());
        out.extend_from_slice(&self.spline_s.to_le_bytes());
        out.extend_from_slice(&self.lateral_u.to_le_bytes());
        out.extend_from_slice(&self.tyre_wear.to_le_bytes());
        out.extend_from_slice(&self.tyre_temp_c.to_le_bytes());
        out.extend_from_slice(&self.fuel_kg.to_le_bytes());
        out.extend_from_slice(&self.gap_ahead_sec.to_le_bytes());
        out.extend_from_slice(&self.sector.to_le_bytes());
        out.extend_from_slice(&self.lap.to_le_bytes());
        out.extend_from_slice(&self.rpm_scaled.to_le_bytes());
        out.push(self.car_id);
        out.push(self.team_id);
        out.push(self.position);
        out.push(self.compound);
        out.push(self.flags);
        out.push(self.status);
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparseImpactEntry {
    pub car_id: u8,
    pub _pad: [u8; 3],
    pub impact: ImpactTelemetry,
}

impl SparseImpactEntry {
    pub fn write_le(&self, out: &mut Vec<u8>) {
        out.push(self.car_id);
        out.extend_from_slice(&self._pad);
        write_impact_telemetry_le(&self.impact, out);
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventRecordHeader {
    pub tick: u64,
    pub kind: u8,
    pub flags: u8,
    pub payload_len: u16,
    pub reserved: u32,
}

impl EventRecordHeader {
    pub fn write_le(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.tick.to_le_bytes());
        out.push(self.kind);
        out.push(self.flags);
        out.extend_from_slice(&self.payload_len.to_le_bytes());
        out.extend_from_slice(&self.reserved.to_le_bytes());
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SemanticMilestone {
    pub tick: u64,
    pub value_f32: f32,
    pub lap: u16,
    pub sector_id: u16,
    pub milestone_kind: u8,
    pub primary_car_id: u8,
    pub secondary_car_id: u8,
    pub position: u8,
    pub extra_flags: u32,
}

#[derive(Debug, Clone)]
pub enum SrrEventRecord {
    Damage {
        tick: u64,
        event: DamageEvent,
    },
    Hazard {
        tick: u64,
        hazard: TrackHazard,
    },
    Radio {
        tick: u64,
        trigger: TeamRadioTrigger,
    },
    Marshal {
        tick: u64,
        task: MarshalTask,
    },
    Milestone {
        tick: u64,
        milestone: SemanticMilestone,
    },
    Repair {
        tick: u64,
        repair: PartRepairEvent,
    },
}

impl SrrEventRecord {
    pub fn is_incident(&self) -> bool {
        match self {
            Self::Damage { .. } | Self::Hazard { .. } | Self::Marshal { .. } => true,
            Self::Radio { trigger, .. } => {
                (trigger.radio_flags & TeamRadioTrigger::FLAG_SAFETY_CRITICAL) != 0
            }
            Self::Milestone { .. } | Self::Repair { .. } => false,
        }
    }

    pub fn write_le(&self, out: &mut Vec<u8>) {
        let start = out.len();
        match self {
            Self::Damage { tick, event } => {
                let hdr = EventRecordHeader {
                    tick: *tick,
                    kind: EVENT_KIND_DAMAGE,
                    flags: event.flags,
                    payload_len: PAYLOAD_DAMAGE_EVENT_SIZE as u16,
                    reserved: 0,
                };
                hdr.write_le(out);
                write_damage_event_le(event, out);
            }
            Self::Hazard { tick, hazard } => {
                let hdr = EventRecordHeader {
                    tick: *tick,
                    kind: EVENT_KIND_HAZARD,
                    flags: hazard.flags,
                    payload_len: PAYLOAD_TRACK_HAZARD_SIZE as u16,
                    reserved: 0,
                };
                hdr.write_le(out);
                write_track_hazard_le(hazard, out);
            }
            Self::Radio { tick, trigger } => {
                let hdr = EventRecordHeader {
                    tick: *tick,
                    kind: EVENT_KIND_RADIO,
                    flags: trigger.radio_flags,
                    payload_len: PAYLOAD_TEAM_RADIO_SIZE as u16,
                    reserved: 0,
                };
                hdr.write_le(out);
                write_radio_trigger_le(trigger, out);
            }
            Self::Marshal { tick, task } => {
                let hdr = EventRecordHeader {
                    tick: *tick,
                    kind: EVENT_KIND_MARSHAL,
                    flags: task.state as u8,
                    payload_len: PAYLOAD_MARSHAL_TASK_SIZE as u16,
                    reserved: 0,
                };
                hdr.write_le(out);
                write_marshal_task_le(task, out);
            }
            Self::Milestone { tick, milestone } => {
                let hdr = EventRecordHeader {
                    tick: *tick,
                    kind: EVENT_KIND_MILESTONE,
                    flags: milestone.milestone_kind,
                    payload_len: PAYLOAD_SEMANTIC_MILESTONE_SIZE as u16,
                    reserved: 0,
                };
                hdr.write_le(out);
                write_milestone_le(milestone, out);
            }
            Self::Repair { tick, repair } => {
                let hdr = EventRecordHeader {
                    tick: *tick,
                    kind: EVENT_KIND_REPAIR,
                    flags: repair.flags,
                    payload_len: PAYLOAD_PART_REPAIR_SIZE as u16,
                    reserved: 0,
                };
                hdr.write_le(out);
                write_part_repair_le(repair, out);
            }
        }
        let written = out.len() - start;
        let padded = align8(written);
        for _ in written..padded {
            out.push(0);
        }
    }
}

#[derive(Debug, Clone)]
pub struct DenseFrameRecord {
    pub header: DenseFrameHeader,
    pub cars: [CompactCarState; NUM_CARS_SRR],
    pub sparse_impacts: Vec<SparseImpactEntry>,
}

#[derive(Debug, Clone)]
pub struct SrrChunkBuffer {
    pub chunk_idx: u32,
    pub start_tick: u32,
    pub end_tick: u32,
    pub dense_frames: Vec<DenseFrameRecord>,
    pub events: Vec<SrrEventRecord>,
    pub max_drama: f32,
    pub mean_drama: f32,
    pub max_lookahead_4s: f32,
    pub has_incident: bool,
}

impl SrrChunkBuffer {
    pub fn serialize_uncompressed(&self) -> Vec<u8> {
        let approx = CHUNK_PAYLOAD_HEADER_SIZE
            + self.dense_frames.len()
                * (DENSE_FRAME_HEADER_SIZE + NUM_CARS_SRR * COMPACT_CAR_STATE_SIZE)
            + self.events.len() * 96;
        let mut out = Vec::with_capacity(approx);

        let hdr = ChunkPayloadHeader {
            chunk_idx: self.chunk_idx,
            dense_frame_count: self.dense_frames.len() as u32,
            event_count: self.events.len() as u32,
            flags: if self.has_incident { 1 } else { 0 },
        };
        hdr.write_le(&mut out);

        for frame in &self.dense_frames {
            let mut fh = frame.header;
            fh.sparse_impact_count = frame.sparse_impacts.len().min(u8::MAX as usize) as u8;
            fh.write_le(&mut out);
            for car in &frame.cars {
                car.write_le(&mut out);
            }
            for imp in frame.sparse_impacts.iter().take(u8::MAX as usize) {
                imp.write_le(&mut out);
            }
        }

        for ev in &self.events {
            ev.write_le(&mut out);
        }
        out
    }
}

pub struct SrrWriteSummary {
    pub byte_size: u64,
    pub chunk_count: u32,
    pub dense_frame_count: u32,
    pub event_count: u32,
    pub entries: Vec<SrrChunkIndexEntry>,
}

fn write_f32_slice(dst: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

// 84 B exact field-by-field LE encoding matching sim_core::ImpactTelemetry.
fn write_impact_telemetry_le(imp: &ImpactTelemetry, out: &mut Vec<u8>) {
    let start = out.len();
    write_f32_slice(out, &imp.blendshapes);
    write_f32_slice(out, &imp.wheel_camber_offset_rad);
    write_f32_slice(out, &imp.wheel_toe_offset_rad);
    write_f32_slice(out, &imp.impact_g_local);
    out.extend_from_slice(&imp.floor_scrape_intensity.to_le_bytes());
    out.extend_from_slice(&imp.coolant_smoke_intensity.to_le_bytes());
    out.extend_from_slice(&imp.oil_smoke_intensity.to_le_bytes());
    out.extend_from_slice(&imp.steering_pull_rad.to_le_bytes());
    out.extend_from_slice(&imp.detached_parts_mask.to_le_bytes());
    out.push(imp.tethered_wheels_mask);
    out.push(imp.active_puncture_mask);
    out.extend_from_slice(&imp.wheel_puncture_severity);
    debug_assert_eq!(out.len() - start, 84);
}

// 80 B exact field-by-field LE encoding matching sim_core::DamageEvent.
fn write_damage_event_le(ev: &DamageEvent, out: &mut Vec<u8>) {
    let start = out.len();
    out.extend_from_slice(&ev.tick.to_le_bytes());
    out.extend_from_slice(&ev.event_id.to_le_bytes());
    out.extend_from_slice(&ev.deflected_hazard_id.to_le_bytes());
    write_f32_slice(out, &ev.impact_pos);
    write_f32_slice(out, &ev.impact_normal);
    write_f32_slice(out, &ev.car_vel);
    out.extend_from_slice(&ev.impact_energy_j.to_le_bytes());
    out.extend_from_slice(&ev.relative_speed_mps.to_le_bytes());
    out.extend_from_slice(&ev.tecpro_compression_m.to_le_bytes());
    out.extend_from_slice(&ev.sector_id.to_le_bytes());
    out.push(ev.car_id);
    out.push(ev.other_car_id);
    out.push(ev.team_id);
    out.push(ev.slot);
    out.push(ev.surface as u8);
    out.push(ev.spawn_shard_count);
    out.push(ev.flags);
    out.extend_from_slice(&ev._pad);
    debug_assert_eq!(out.len() - start, PAYLOAD_DAMAGE_EVENT_SIZE);
}

// 52 B exact field-by-field LE encoding matching sim_core::TrackHazard.
fn write_track_hazard_le(hz: &TrackHazard, out: &mut Vec<u8>) {
    let start = out.len();
    out.extend_from_slice(&hz.id.to_le_bytes());
    out.extend_from_slice(&hz.spline_s.to_le_bytes());
    out.extend_from_slice(&hz.lateral_u.to_le_bytes());
    write_f32_slice(out, &hz.world_pos);
    write_f32_slice(out, &hz.world_vel);
    out.extend_from_slice(&hz.radius_m.to_le_bytes());
    out.extend_from_slice(&hz.severity.to_le_bytes());
    out.extend_from_slice(&hz.sector_id.to_le_bytes());
    out.push(hz.kind as u8);
    out.push(hz.origin_team_id);
    out.push(hz.origin_slot);
    out.push(hz.hit_count);
    out.push(hz.assigned_marshal_id);
    out.push(hz.flags);
    debug_assert_eq!(out.len() - start, PAYLOAD_TRACK_HAZARD_SIZE);
}

// 40 B exact field-by-field LE encoding matching sim_core::TeamRadioTrigger.
fn write_radio_trigger_le(tr: &TeamRadioTrigger, out: &mut Vec<u8>) {
    let start = out.len();
    out.extend_from_slice(&tr.tick.to_le_bytes());
    out.extend_from_slice(&tr.trigger_id.to_le_bytes());
    out.extend_from_slice(&tr.value_a.to_le_bytes());
    out.extend_from_slice(&tr.value_b.to_le_bytes());
    out.extend_from_slice(&tr.lap.to_le_bytes());
    out.extend_from_slice(&tr.sector_id.to_le_bytes());
    out.push(tr.team_id);
    out.push(tr.car_id);
    out.push(tr.subject_car_id);
    out.push(tr.kind as u8);
    out.push(tr.urgency as u8);
    out.push(tr.speaker_hint as u8);
    out.push(tr.target_compound);
    out.push(tr.radio_flags);
    out.extend_from_slice(&tr._pad);
    debug_assert_eq!(out.len() - start, PAYLOAD_TEAM_RADIO_SIZE);
}

// 36 B exact field-by-field LE encoding matching sim_core::MarshalTask.
fn write_marshal_task_le(mt: &MarshalTask, out: &mut Vec<u8>) {
    let start = out.len();
    out.extend_from_slice(&mt.target_hazard_id.to_le_bytes());
    write_f32_slice(out, &mt.world_pos);
    out.extend_from_slice(&mt.facing_yaw_rad.to_le_bytes());
    out.extend_from_slice(&mt.move_speed_mps.to_le_bytes());
    out.extend_from_slice(&mt.action_progress.to_le_bytes());
    out.extend_from_slice(&mt.sector_id.to_le_bytes());
    out.push(mt.marshal_id);
    out.push(mt.post_id);
    out.push(mt.state as u8);
    out.push(mt.action as u8);
    out.push(mt.carrying_slot);
    out.push(mt.carrying_team_id);
    debug_assert_eq!(out.len() - start, PAYLOAD_MARSHAL_TASK_SIZE);
}

// 24 B exact field-by-field LE encoding matching SemanticMilestone.
fn write_milestone_le(ms: &SemanticMilestone, out: &mut Vec<u8>) {
    let start = out.len();
    out.extend_from_slice(&ms.tick.to_le_bytes());
    out.extend_from_slice(&ms.value_f32.to_le_bytes());
    out.extend_from_slice(&ms.lap.to_le_bytes());
    out.extend_from_slice(&ms.sector_id.to_le_bytes());
    out.push(ms.milestone_kind);
    out.push(ms.primary_car_id);
    out.push(ms.secondary_car_id);
    out.push(ms.position);
    out.extend_from_slice(&ms.extra_flags.to_le_bytes());
    debug_assert_eq!(out.len() - start, PAYLOAD_SEMANTIC_MILESTONE_SIZE);
}

// 4 B exact field-by-field LE encoding matching sim_core::PartRepairEvent.
fn write_part_repair_le(pr: &PartRepairEvent, out: &mut Vec<u8>) {
    let start = out.len();
    out.extend_from_slice(&pr.repaired_parts_mask.to_le_bytes());
    out.push(pr.car_id);
    out.push(pr.flags);
    debug_assert_eq!(out.len() - start, PAYLOAD_PART_REPAIR_SIZE);
}

pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

struct TempFileGuard {
    path: PathBuf,
    committed: bool,
}

impl TempFileGuard {
    fn new(target: &Path) -> Self {
        let pid = std::process::id();
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let file_name = target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("replay.srr");
        let tmp_name = format!("{file_name}.tmp.{pid}.{seq}");
        let path = match target.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
            _ => PathBuf::from(tmp_name),
        };
        Self {
            path,
            committed: false,
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn mark_committed(&mut self) {
        self.committed = true;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub fn write_srr_file_atomic(
    target_path: &Path,
    track_slug: &str,
    race_seed: u64,
    total_ticks: u64,
    metadata_json: &[u8],
    chunks: &[SrrChunkBuffer],
    zstd_level: i32,
) -> io::Result<SrrWriteSummary> {
    let parent = match target_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;

    let mut guard = TempFileGuard::new(target_path);
    let mut file = File::create(guard.path())?;

    // Placeholder 64 B header written now and overwritten once offsets/counts are known.
    file.write_all(&[0_u8; SRR_FILE_HEADER_SIZE])?;

    let meta_compressed = zstd::bulk::compress(metadata_json, zstd_level)
        .map_err(|e| io::Error::other(format!("zstd metadata compress failed: {e}")))?;
    let metadata_crc32 = crc32fast::hash(&meta_compressed);
    let metadata_offset = SRR_FILE_HEADER_SIZE as u64;
    file.write_all(&meta_compressed)?;

    let mut cursor = metadata_offset + meta_compressed.len() as u64;
    let mut entries = Vec::with_capacity(chunks.len());
    let mut total_dense: u32 = 0;
    let mut total_events: u32 = 0;

    for chunk in chunks {
        let raw = chunk.serialize_uncompressed();
        let compressed = zstd::bulk::compress(&raw, zstd_level)
            .map_err(|e| io::Error::other(format!("zstd chunk compress failed: {e}")))?;
        let chunk_crc32 = crc32fast::hash(&compressed);
        file.write_all(&compressed)?;

        let dense_count = chunk.dense_frames.len() as u32;
        let event_count = chunk.events.len() as u32;
        if dense_count > u16::MAX as u32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "chunk {} dense_frame_count {} exceeds u16::MAX",
                    chunk.chunk_idx, dense_count
                ),
            ));
        }
        if event_count > u16::MAX as u32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "chunk {} event_count {} exceeds u16::MAX",
                    chunk.chunk_idx, event_count
                ),
            ));
        }
        total_dense = total_dense.saturating_add(dense_count);
        total_events = total_events.saturating_add(event_count);

        entries.push(SrrChunkIndexEntry {
            byte_offset: cursor,
            chunk_idx: chunk.chunk_idx,
            start_tick: chunk.start_tick,
            end_tick: chunk.end_tick,
            compressed_len: compressed.len() as u32,
            uncompressed_len: raw.len() as u32,
            dense_frames: dense_count as u16,
            event_count: event_count as u16,
            max_drama_score: chunk.max_drama,
            max_lookahead_4s: chunk.max_lookahead_4s,
            chunk_crc32,
            reserved: 0,
        });
        cursor = cursor.saturating_add(compressed.len() as u64);
    }

    let index_offset = cursor;
    let mut footer_bytes = Vec::with_capacity(entries.len() * SRR_CHUNK_INDEX_ENTRY_SIZE);
    for entry in &entries {
        entry.write_le(&mut footer_bytes);
    }
    let footer_crc32 = crc32fast::hash(&footer_bytes);
    file.write_all(&footer_bytes)?;

    let trailer = SrrFooterTrailer {
        footer_crc32,
        metadata_crc32,
        footer_len: footer_bytes.len() as u32,
        end_magic: SRR_END_MAGIC,
    };
    let mut trailer_buf = [0_u8; SRR_FOOTER_TRAILER_SIZE];
    trailer.write_le(&mut trailer_buf);
    file.write_all(&trailer_buf)?;

    let byte_size = index_offset + footer_bytes.len() as u64 + SRR_FOOTER_TRAILER_SIZE as u64;

    let header = SrrFileHeader {
        magic: SRR_MAGIC,
        version: SRR_VERSION,
        flags: 0,
        chunk_count: entries.len() as u32,
        dense_frame_count: total_dense,
        event_count: total_events,
        metadata_len: meta_compressed.len() as u32,
        total_ticks,
        track_slug_hash: fnv1a_64(track_slug.as_bytes()),
        race_seed,
        metadata_offset,
        index_offset,
    };
    let mut header_buf = [0_u8; SRR_FILE_HEADER_SIZE];
    header.write_le(&mut header_buf);
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&header_buf)?;
    file.flush()?;
    file.sync_all()?;
    drop(file);

    fs::rename(guard.path(), target_path)?;
    guard.mark_committed();

    // Sync parent directory so the rename entry is durable across crashes.
    let parent_dir = File::open(parent)?;
    parent_dir.sync_all()?;

    Ok(SrrWriteSummary {
        byte_size,
        chunk_count: entries.len() as u32,
        dense_frame_count: total_dense,
        event_count: total_events,
        entries,
    })
}

const _: () = {
    assert!(std::mem::size_of::<SrrFileHeader>() == SRR_FILE_HEADER_SIZE);
    assert!(std::mem::size_of::<SrrChunkIndexEntry>() == SRR_CHUNK_INDEX_ENTRY_SIZE);
    assert!(std::mem::size_of::<SrrFooterTrailer>() == SRR_FOOTER_TRAILER_SIZE);
    assert!(std::mem::size_of::<ChunkPayloadHeader>() == CHUNK_PAYLOAD_HEADER_SIZE);
    assert!(std::mem::size_of::<DenseFrameHeader>() == DENSE_FRAME_HEADER_SIZE);
    assert!(std::mem::size_of::<CompactCarState>() == COMPACT_CAR_STATE_SIZE);
    assert!(std::mem::size_of::<SparseImpactEntry>() == SPARSE_IMPACT_ENTRY_SIZE);
    assert!(std::mem::size_of::<EventRecordHeader>() == EVENT_RECORD_HEADER_SIZE);
    assert!(std::mem::size_of::<DamageEvent>() == PAYLOAD_DAMAGE_EVENT_SIZE);
    assert!(std::mem::size_of::<TrackHazard>() == PAYLOAD_TRACK_HAZARD_SIZE);
    assert!(std::mem::size_of::<TeamRadioTrigger>() == PAYLOAD_TEAM_RADIO_SIZE);
    assert!(std::mem::size_of::<MarshalTask>() == PAYLOAD_MARSHAL_TASK_SIZE);
    assert!(std::mem::size_of::<SemanticMilestone>() == PAYLOAD_SEMANTIC_MILESTONE_SIZE);
    assert!(std::mem::size_of::<PartRepairEvent>() == PAYLOAD_PART_REPAIR_SIZE);
};
