use std::collections::BTreeMap;

use bevy::prelude::*;
use sim_core::ModularPartSlot;

pub const SKIDMARK_MAX_SEGMENTS: usize = 4_000;
pub const RESTING_DEBRIS_MAX_RECORDS: usize = 512;
pub const RESTING_DEBRIS_MAX_PARTS: usize = 64;
pub const RESTING_DEBRIS_MAX_SHARDS: usize = 448;
pub const SKIDMARK_Y_OFFSET_M: f32 = 0.012;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CullCategory {
    PropsDebrisCrowd,
    Environment,
    CarsAsphaltLandmarks,
}

impl CullCategory {
    pub const fn max_distance_scale(self) -> f32 {
        match self {
            Self::PropsDebrisCrowd => 0.45,
            Self::Environment => 0.75,
            Self::CarsAsphaltLandmarks => 1.00,
        }
    }
}

#[derive(Component, Debug, Clone, Copy)]
pub struct OnViewCullable {
    pub category: CullCategory,
    pub sector_id: u16,
    pub max_distance_scale: f32,
    pub in_view: bool,
}

impl OnViewCullable {
    pub const fn new(category: CullCategory, sector_id: u16) -> Self {
        Self {
            category,
            sector_id,
            max_distance_scale: category.max_distance_scale(),
            in_view: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TrackSectorChunk {
    pub sector_id: u16,
    pub s_start: f32,
    pub s_end: f32,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub in_view: bool,
}

impl TrackSectorChunk {
    pub fn center(&self) -> Vec3 {
        0.5 * (self.aabb_min + self.aabb_max)
    }

    pub fn half_extents(&self) -> Vec3 {
        0.5 * (self.aabb_max - self.aabb_min)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SkidmarkSegment {
    pub p0: [f32; 3],
    pub p1: [f32; 3],
    pub width: f32,
    pub intensity: f32,
    pub is_wet_clear: bool,
}

/// Fixed-capacity ring buffer (`4_000` segments) rendered at `Y + 0.012 m`.
pub struct SkidmarkRingBuffer {
    pub items: Box<[SkidmarkSegment; SKIDMARK_MAX_SEGMENTS]>,
    pub write_idx: usize,
    pub len: usize,
    pub dirty: bool,
}

impl Default for SkidmarkRingBuffer {
    fn default() -> Self {
        let zero = SkidmarkSegment {
            p0: [0.0; 3],
            p1: [0.0; 3],
            width: 0.34,
            intensity: 0.0,
            is_wet_clear: false,
        };
        Self {
            items: Box::new([zero; SKIDMARK_MAX_SEGMENTS]),
            write_idx: 0,
            len: 0,
            dirty: false,
        }
    }
}

impl SkidmarkRingBuffer {
    pub fn push(&mut self, seg: SkidmarkSegment) {
        if !seg.p0.iter().all(|v| v.is_finite())
            || !seg.p1.iter().all(|v| v.is_finite())
            || !seg.width.is_finite()
            || !seg.intensity.is_finite()
        {
            return;
        }
        self.items[self.write_idx] = seg;
        self.write_idx = (self.write_idx + 1) % SKIDMARK_MAX_SEGMENTS;
        if self.len < SKIDMARK_MAX_SEGMENTS {
            self.len += 1;
        }
        self.dirty = true;
    }

    pub fn clear(&mut self) {
        self.write_idx = 0;
        self.len = 0;
        self.dirty = true;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DebrisRecordKind {
    ModularPart,
    CarbonShard,
}

#[derive(Debug, Clone, Copy)]
pub struct DebrisRecord {
    pub hazard_id: u32,
    pub sector_id: u16,
    pub kind: DebrisRecordKind,
    pub slot: u8,
    pub team_id: u8,
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: f32,
    pub cleared: bool,
}

impl Default for DebrisRecord {
    fn default() -> Self {
        Self {
            hazard_id: 0,
            sector_id: 0,
            kind: DebrisRecordKind::CarbonShard,
            slot: ModularPartSlot::FrontWingMain.as_u8(),
            team_id: 0,
            position: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: 1.0,
            cleared: true,
        }
    }
}

pub struct RestingDebrisRing {
    pub records: Box<[DebrisRecord; RESTING_DEBRIS_MAX_RECORDS]>,
    part_cursor: usize,
    shard_cursor: usize,
    pub part_count: usize,
    pub shard_count: usize,
}

impl Default for RestingDebrisRing {
    fn default() -> Self {
        Self {
            records: Box::new([DebrisRecord::default(); RESTING_DEBRIS_MAX_RECORDS]),
            part_cursor: 0,
            shard_cursor: 0,
            part_count: 0,
            shard_count: 0,
        }
    }
}

impl RestingDebrisRing {
    /// Stores up to 64 modular parts (`0..64`) and 448 carbon shards (`64..512`).
    pub fn push(&mut self, mut rec: DebrisRecord) {
        if !rec.position.iter().all(|v| v.is_finite()) {
            rec.position = [0.0, 0.0, 0.0];
        }
        let q = Quat::from_array(rec.rotation);
        rec.rotation = if q.is_finite() && q.length_squared() > 1e-6 {
            q.normalize().to_array()
        } else {
            Quat::IDENTITY.to_array()
        };
        rec.scale = if rec.scale.is_finite() {
            rec.scale.clamp(0.05, 8.0)
        } else {
            1.0
        };
        rec.cleared = false;
        match rec.kind {
            DebrisRecordKind::ModularPart => {
                self.records[self.part_cursor] = rec;
                self.part_cursor = (self.part_cursor + 1) % RESTING_DEBRIS_MAX_PARTS;
                self.part_count = (self.part_count + 1).min(RESTING_DEBRIS_MAX_PARTS);
            }
            DebrisRecordKind::CarbonShard => {
                let idx = RESTING_DEBRIS_MAX_PARTS + self.shard_cursor;
                self.records[idx] = rec;
                self.shard_cursor = (self.shard_cursor + 1) % RESTING_DEBRIS_MAX_SHARDS;
                self.shard_count = (self.shard_count + 1).min(RESTING_DEBRIS_MAX_SHARDS);
            }
        }
    }

    pub fn mark_hazard_cleared(&mut self, hazard_id: u32) {
        if hazard_id == 0 {
            return;
        }
        for rec in self.records.iter_mut() {
            if rec.hazard_id == hazard_id {
                rec.cleared = true;
            }
        }
    }

    pub fn iter_active(&self) -> impl Iterator<Item = &DebrisRecord> {
        self.records.iter().filter(|r| !r.cleared)
    }

    pub fn approx_bytes(&self) -> usize {
        std::mem::size_of::<[DebrisRecord; RESTING_DEBRIS_MAX_RECORDS]>()
    }
}

/// Persistent visual history decoupled from the active Bevy scene graph (`< 2 MB`).
#[derive(Resource, Default)]
pub struct VisualHistoryStore {
    pub skidmarks: SkidmarkRingBuffer,
    pub resting_debris: RestingDebrisRing,
    pub sector_index: BTreeMap<u16, TrackSectorChunk>,
}

impl VisualHistoryStore {
    pub fn approx_bytes(&self) -> usize {
        std::mem::size_of::<[SkidmarkSegment; SKIDMARK_MAX_SEGMENTS]>()
            + self.resting_debris.approx_bytes()
            + self.sector_index.len() * std::mem::size_of::<TrackSectorChunk>()
    }

    pub fn is_sector_in_view(&self, sector_id: u16) -> bool {
        if self.sector_index.is_empty() {
            return true;
        }
        self.sector_index
            .get(&sector_id)
            .map(|c| c.in_view)
            .unwrap_or(false)
    }
}
