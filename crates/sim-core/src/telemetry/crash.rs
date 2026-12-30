use std::fmt;
use std::marker::PhantomData;

use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

pub const MAX_CARS: usize = 20;
pub const MAX_DAMAGE_EVENTS_PER_TICK: usize = 16;
pub const MAX_REPAIR_EVENTS_PER_TICK: usize = 8;
pub const MAX_TRACK_HAZARDS: usize = 64;
pub const MAX_ACTIVE_MARSHALS: usize = 16;

pub const NO_CAR: u8 = u8::MAX;
pub const NO_SLOT: u8 = u8::MAX;
pub const NO_MARSHAL: u8 = u8::MAX;
pub const NO_HAZARD: u32 = 0;

/// Fixed-capacity `#[repr(C)] Copy` buffer used across the one-way crash boundary.
/// Serializes only the active slice `0..len` together with `dropped_count`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedBuf<T: Copy, const N: usize> {
    pub items: [T; N],
    pub len: u16,
    pub dropped_count: u16,
}

impl<T: Default + Copy, const N: usize> Default for FixedBuf<T, N> {
    fn default() -> Self {
        Self::new_zeroed()
    }
}

impl<T: Copy, const N: usize> FixedBuf<T, N> {
    pub fn new_zeroed() -> Self
    where
        T: Default,
    {
        Self {
            items: [T::default(); N],
            len: 0,
            dropped_count: 0,
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
        self.dropped_count = 0;
    }

    pub fn push(&mut self, item: T) -> bool {
        let idx = self.len as usize;
        if idx >= N {
            self.dropped_count = self.dropped_count.saturating_add(1);
            return false;
        }
        self.items[idx] = item;
        self.len = (idx + 1) as u16;
        true
    }

    pub fn len(&self) -> usize {
        (self.len as usize).min(N)
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[T] {
        &self.items[..self.len()]
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        let end = self.len();
        &mut self.items[..end]
    }
}

impl<T: Copy + Serialize, const N: usize> Serialize for FixedBuf<T, N> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut st = serializer.serialize_struct("FixedBuf", 2)?;
        st.serialize_field("items", self.as_slice())?;
        st.serialize_field("dropped_count", &self.dropped_count)?;
        st.end()
    }
}

impl<'de, T, const N: usize> Deserialize<'de> for FixedBuf<T, N>
where
    T: Default + Copy + Deserialize<'de>,
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum Field {
            Items,
            DroppedCount,
        }

        struct FixedBufItemsVisitor<T, const N: usize>(PhantomData<T>);

        impl<'de, T, const N: usize> Visitor<'de> for FixedBufItemsVisitor<T, N>
        where
            T: Default + Copy + Deserialize<'de>,
        {
            type Value = ([T; N], u16, u16);

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a sequence of buffer items")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = [T::default(); N];
                let mut len = 0_usize;
                let mut overflow = 0_u16;
                while let Some(val) = seq.next_element::<T>()? {
                    if len < N {
                        items[len] = val;
                        len += 1;
                    } else {
                        overflow = overflow.saturating_add(1);
                    }
                }
                Ok((items, len as u16, overflow))
            }
        }

        struct FixedBufItemsSeed<T, const N: usize>(PhantomData<T>);

        impl<'de, T, const N: usize> de::DeserializeSeed<'de> for FixedBufItemsSeed<T, N>
        where
            T: Default + Copy + Deserialize<'de>,
        {
            type Value = ([T; N], u16, u16);

            fn deserialize<D2: Deserializer<'de>>(
                self,
                deserializer: D2,
            ) -> Result<Self::Value, D2::Error> {
                deserializer.deserialize_seq(FixedBufItemsVisitor::<T, N>(PhantomData))
            }
        }

        struct FixedBufVisitor<T, const N: usize>(PhantomData<T>);

        impl<'de, T, const N: usize> Visitor<'de> for FixedBufVisitor<T, N>
        where
            T: Default + Copy + Deserialize<'de>,
        {
            type Value = FixedBuf<T, N>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("struct FixedBuf with items and dropped_count")
            }

            fn visit_map<V: MapAccess<'de>>(self, mut map: V) -> Result<Self::Value, V::Error> {
                let mut buf = FixedBuf::<T, N>::new_zeroed();
                let mut overflow = 0_u16;
                let mut explicit_dropped = 0_u16;
                while let Some(key) = map.next_key::<Field>()? {
                    match key {
                        Field::Items => {
                            let (items, len, ovf) =
                                map.next_value_seed(FixedBufItemsSeed::<T, N>(PhantomData))?;
                            buf.items = items;
                            buf.len = len;
                            overflow = ovf;
                        }
                        Field::DroppedCount => {
                            explicit_dropped = map.next_value()?;
                        }
                    }
                }
                buf.dropped_count = explicit_dropped.saturating_add(overflow);
                Ok(buf)
            }
        }

        const FIELDS: &[&str] = &["items", "dropped_count"];
        deserializer.deserialize_struct("FixedBuf", FIELDS, FixedBufVisitor::<T, N>(PhantomData))
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ModularPartSlot {
    #[default]
    FrontWingMain = 0,
    FrontWingEndplateL = 1,
    FrontWingEndplateR = 2,
    RearWingAssembly = 3,
    SidepodL = 4,
    SidepodR = 5,
    FloorEdgeL = 6,
    FloorEdgeR = 7,
    WheelFL = 8,
    WheelFR = 9,
    WheelRL = 10,
    WheelRR = 11,
}

impl ModularPartSlot {
    pub const COUNT: usize = 12;

    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::FrontWingMain),
            1 => Some(Self::FrontWingEndplateL),
            2 => Some(Self::FrontWingEndplateR),
            3 => Some(Self::RearWingAssembly),
            4 => Some(Self::SidepodL),
            5 => Some(Self::SidepodR),
            6 => Some(Self::FloorEdgeL),
            7 => Some(Self::FloorEdgeR),
            8 => Some(Self::WheelFL),
            9 => Some(Self::WheelFR),
            10 => Some(Self::WheelRL),
            11 => Some(Self::WheelRR),
            _ => None,
        }
    }

    pub const fn mask_bit(self) -> u16 {
        1_u16 << (self as u8)
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ImpactSurface {
    #[default]
    CarBody = 0,
    CarWheel = 1,
    TecproBarrier = 2,
    ArmcoBarrier = 3,
    Asphalt = 4,
    Gravel = 5,
    TrackDebris = 6,
    ConcreteBarrier = 7,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum HazardKind {
    #[default]
    DetachedWingOrBody = 0,
    SharpCarbonField = 1,
    StrandedCar = 2,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum MarshalState {
    #[default]
    IdleAtPost = 0,
    WaitingSafeGap = 1,
    EnteringTrack = 2,
    ClearingHazard = 3,
    ExitingTrack = 4,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum MarshalAction {
    #[default]
    WaveYellowFlag = 0,
    PickupDebris = 1,
    SweepCarbon = 2,
    EvacuateCar = 3,
}

/// Per-car continuous deformation, suspension offset, smoke, and damage mask telemetry (`84 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImpactTelemetry {
    /// `[nose_crush, sidepod_l, sidepod_r, rear_wing_crack]` in `[0.0, 1.0]`.
    pub blendshapes: [f32; 4],
    pub wheel_camber_offset_rad: [f32; 4],
    pub wheel_toe_offset_rad: [f32; 4],
    pub impact_g_local: [f32; 3],
    pub floor_scrape_intensity: f32,
    pub coolant_smoke_intensity: f32,
    pub oil_smoke_intensity: f32,
    pub steering_pull_rad: f32,
    pub detached_parts_mask: u16,
    pub tethered_wheels_mask: u8,
    pub active_puncture_mask: u8,
    pub wheel_puncture_severity: [u8; 4],
}

impl Default for ImpactTelemetry {
    fn default() -> Self {
        Self {
            blendshapes: [0.0; 4],
            wheel_camber_offset_rad: [0.0; 4],
            wheel_toe_offset_rad: [0.0; 4],
            impact_g_local: [0.0; 3],
            floor_scrape_intensity: 0.0,
            coolant_smoke_intensity: 0.0,
            oil_smoke_intensity: 0.0,
            steering_pull_rad: 0.0,
            detached_parts_mask: 0,
            tethered_wheels_mask: 0,
            active_puncture_mask: 0,
            wheel_puncture_severity: [0; 4],
        }
    }
}

/// Discrete collision/damage event emitted for Bevy FX, debris solver, and 3-layer impact audio (`80 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DamageEvent {
    pub tick: u64,
    pub event_id: u32,
    pub deflected_hazard_id: u32,
    pub impact_pos: [f32; 3],
    pub impact_normal: [f32; 3],
    pub car_vel: [f32; 3],
    pub impact_energy_j: f32,
    pub relative_speed_mps: f32,
    pub tecpro_compression_m: f32,
    pub sector_id: u16,
    pub car_id: u8,
    pub other_car_id: u8,
    pub team_id: u8,
    pub slot: u8,
    pub surface: ImpactSurface,
    pub spawn_shard_count: u8,
    pub flags: u8,
    pub _pad: [u8; 7],
}

impl DamageEvent {
    pub const PART_DETACHED: u8 = 1 << 0;
    pub const TRIGGERS_WHEEL_TETHER: u8 = 1 << 1;
    pub const CAUSED_PUNCTURE: u8 = 1 << 2;
    pub const WHEEL_LAUNCH_IMPULSE: u8 = 1 << 3;
    pub const SECONDARY_DEBRIS_HIT: u8 = 1 << 4;
}

impl Default for DamageEvent {
    fn default() -> Self {
        Self {
            tick: 0,
            event_id: 0,
            deflected_hazard_id: NO_HAZARD,
            impact_pos: [0.0; 3],
            impact_normal: [0.0, 1.0, 0.0],
            car_vel: [0.0; 3],
            impact_energy_j: 0.0,
            relative_speed_mps: 0.0,
            tecpro_compression_m: 0.0,
            sector_id: 0,
            car_id: NO_CAR,
            other_car_id: NO_CAR,
            team_id: 0,
            slot: NO_SLOT,
            surface: ImpactSurface::CarBody,
            spawn_shard_count: 0,
            flags: 0,
            _pad: [0; 7],
        }
    }
}

/// Pit-lane component replacement event (`4 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartRepairEvent {
    pub repaired_parts_mask: u16,
    pub car_id: u8,
    pub flags: u8,
}

impl Default for PartRepairEvent {
    fn default() -> Self {
        Self {
            repaired_parts_mask: 0,
            car_id: NO_CAR,
            flags: 0,
        }
    }
}

/// Persistent hazard on or beside the racing surface (`52 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrackHazard {
    pub id: u32,
    pub spline_s: f32,
    pub lateral_u: f32,
    pub world_pos: [f32; 3],
    pub world_vel: [f32; 3],
    pub radius_m: f32,
    pub severity: f32,
    pub sector_id: u16,
    pub kind: HazardKind,
    pub origin_team_id: u8,
    pub origin_slot: u8,
    pub hit_count: u8,
    pub assigned_marshal_id: u8,
    pub flags: u8,
}

impl TrackHazard {
    pub const ON_ASPHALT: u8 = 1 << 0;
    pub const SETTLED: u8 = 1 << 1;
    pub const DEFLECTED_THIS_TICK: u8 = 1 << 2;
    pub const CLEARED_THIS_TICK: u8 = 1 << 3;
}

impl Default for TrackHazard {
    fn default() -> Self {
        Self {
            id: NO_HAZARD,
            spline_s: 0.0,
            lateral_u: 0.0,
            world_pos: [0.0; 3],
            world_vel: [0.0; 3],
            radius_m: 0.0,
            severity: 0.0,
            sector_id: 0,
            kind: HazardKind::DetachedWingOrBody,
            origin_team_id: 0,
            origin_slot: NO_SLOT,
            hit_count: 0,
            assigned_marshal_id: NO_MARSHAL,
            flags: 0,
        }
    }
}

/// Trackside marshal dispatch task driving 3D marshal rig animation & carrying slot (`36 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MarshalTask {
    pub target_hazard_id: u32,
    pub world_pos: [f32; 3],
    pub facing_yaw_rad: f32,
    pub move_speed_mps: f32,
    pub action_progress: f32,
    pub sector_id: u16,
    pub marshal_id: u8,
    pub post_id: u8,
    pub state: MarshalState,
    pub action: MarshalAction,
    pub carrying_slot: u8,
    pub carrying_team_id: u8,
}

impl Default for MarshalTask {
    fn default() -> Self {
        Self {
            target_hazard_id: NO_HAZARD,
            world_pos: [0.0; 3],
            facing_yaw_rad: 0.0,
            move_speed_mps: 0.0,
            action_progress: 0.0,
            sector_id: 0,
            marshal_id: NO_MARSHAL,
            post_id: 0,
            state: MarshalState::IdleAtPost,
            action: MarshalAction::WaveYellowFlag,
            carrying_slot: NO_SLOT,
            carrying_team_id: 0,
        }
    }
}

/// Zero-heap snapshot embedded in `TelemetryFrame` and double-buffered into Bevy.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CrashTelemetrySnapshot {
    pub impacts: [ImpactTelemetry; MAX_CARS],
    pub damage_events: FixedBuf<DamageEvent, MAX_DAMAGE_EVENTS_PER_TICK>,
    pub repair_events: FixedBuf<PartRepairEvent, MAX_REPAIR_EVENTS_PER_TICK>,
    pub hazards: FixedBuf<TrackHazard, MAX_TRACK_HAZARDS>,
    pub marshals: FixedBuf<MarshalTask, MAX_ACTIVE_MARSHALS>,
}

impl Default for CrashTelemetrySnapshot {
    fn default() -> Self {
        Self::new_zeroed()
    }
}

impl CrashTelemetrySnapshot {
    pub fn new_zeroed() -> Self {
        Self {
            impacts: [ImpactTelemetry::default(); MAX_CARS],
            damage_events: FixedBuf::new_zeroed(),
            repair_events: FixedBuf::new_zeroed(),
            hazards: FixedBuf::new_zeroed(),
            marshals: FixedBuf::new_zeroed(),
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<ImpactTelemetry>() == 84);
    assert!(std::mem::size_of::<DamageEvent>() == 80);
    assert!(std::mem::size_of::<PartRepairEvent>() == 4);
    assert!(std::mem::size_of::<TrackHazard>() == 52);
    assert!(std::mem::size_of::<MarshalTask>() == 36);
    assert!(std::mem::size_of::<CrashTelemetrySnapshot>() < 8192);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_buf_tracks_overflow_and_serializes_only_active_slice() {
        let mut buf: FixedBuf<PartRepairEvent, 3> = FixedBuf::new_zeroed();
        assert!(buf.is_empty());
        assert!(buf.push(PartRepairEvent {
            repaired_parts_mask: 1,
            car_id: 2,
            flags: 0,
        }));
        assert!(buf.push(PartRepairEvent {
            repaired_parts_mask: 4,
            car_id: 5,
            flags: 1,
        }));
        assert!(buf.push(PartRepairEvent {
            repaired_parts_mask: 8,
            car_id: 7,
            flags: 0,
        }));
        assert!(!buf.push(PartRepairEvent {
            repaired_parts_mask: 16,
            car_id: 9,
            flags: 0,
        }));
        assert_eq!(buf.len(), 3);
        assert_eq!(buf.dropped_count, 1);

        let mut compact: FixedBuf<PartRepairEvent, 3> = FixedBuf::new_zeroed();
        compact.push(PartRepairEvent {
            repaired_parts_mask: 1,
            car_id: 0,
            flags: 0,
        });
        let json = serde_json::to_string(&compact).expect("serialize FixedBuf");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse json");
        assert_eq!(parsed["items"].as_array().expect("items array").len(), 1);
        assert_eq!(parsed["dropped_count"], 0);

        let decoded: FixedBuf<PartRepairEvent, 3> =
            serde_json::from_str(&json).expect("deserialize FixedBuf");
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded.items[0].repaired_parts_mask, 1);
        assert_eq!(decoded.dropped_count, 0);
    }

    #[test]
    fn crash_snapshot_size_is_within_budget_and_roundtrips() {
        let size = std::mem::size_of::<CrashTelemetrySnapshot>();
        assert!(size < 8192, "CrashTelemetrySnapshot was {size} bytes");
        let mut snap = CrashTelemetrySnapshot::new_zeroed();
        snap.damage_events.push(DamageEvent {
            tick: 42,
            event_id: 7,
            impact_energy_j: 125_000.0,
            relative_speed_mps: 18.0,
            car_id: 3,
            slot: ModularPartSlot::FrontWingMain.as_u8(),
            surface: ImpactSurface::TecproBarrier,
            flags: DamageEvent::PART_DETACHED,
            ..Default::default()
        });
        let json = serde_json::to_string(&snap).expect("serialize snapshot");
        let decoded: CrashTelemetrySnapshot =
            serde_json::from_str(&json).expect("deserialize snapshot");
        assert_eq!(decoded.damage_events.len(), 1);
        assert_eq!(decoded.damage_events.items[0].event_id, 7);
    }
}
