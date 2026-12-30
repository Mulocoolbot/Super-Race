use bevy::prelude::*;
use bevy::render::camera::RenderTarget;
use bevy::render::render_resource::{
    Extent3d, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
};
use sim_core::{ImpactTelemetry, MarshalState, TrackFlag};

pub const MFD_WIDTH: u32 = 512;
pub const MFD_HEIGHT: u32 = 256;
pub const MFD_UPDATE_INTERVAL_SEC: f32 = 1.0 / 15.0; // 15 Hz dirty-checked

/// Exact 6-level Bottom Alert Bar priority order for the Hero FPV steering wheel MFD.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MfdAlertPriority {
    PunctureOrTether = 1,
    CoolantOrOilLeak = 2,
    WingOrSuspension = 3,
    RaceControlMarshal = 4,
    RadioBoxOrRain = 5,
    LastLapOrTrackTemp = 6,
}

impl MfdAlertPriority {
    pub const fn locale_key(self) -> &'static str {
        match self {
            Self::PunctureOrTether => "mfd.alert_puncture",
            Self::CoolantOrOilLeak => "mfd.alert_leak",
            Self::WingOrSuspension => "mfd.alert_aero_susp",
            Self::RaceControlMarshal => "mfd.alert_race_control",
            Self::RadioBoxOrRain => "mfd.alert_radio_box",
            Self::LastLapOrTrackTemp => "mfd.alert_last_lap",
        }
    }
}

pub fn resolve_mfd_alert(
    impact: &ImpactTelemetry,
    global_flag: TrackFlag,
    any_marshal_active: bool,
    box_or_rain_call: bool,
    is_last_lap: bool,
) -> MfdAlertPriority {
    if impact.active_puncture_mask != 0 || impact.tethered_wheels_mask != 0 {
        MfdAlertPriority::PunctureOrTether
    } else if impact.coolant_smoke_intensity > 0.1 || impact.oil_smoke_intensity > 0.1 {
        MfdAlertPriority::CoolantOrOilLeak
    } else if impact.detached_parts_mask != 0
        || impact
            .wheel_camber_offset_rad
            .iter()
            .any(|v| v.abs() > 0.01)
    {
        MfdAlertPriority::WingOrSuspension
    } else if matches!(
        global_flag,
        TrackFlag::Vsc | TrackFlag::SafetyCar | TrackFlag::RedFlag
    ) || any_marshal_active
    {
        MfdAlertPriority::RaceControlMarshal
    } else if box_or_rain_call {
        MfdAlertPriority::RadioBoxOrRain
    } else {
        let _ = is_last_lap;
        MfdAlertPriority::LastLapOrTrackTemp
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MfdSnapshot {
    pub position: u8,
    pub lap: u16,
    pub total_laps: u16,
    pub gear: u8,
    pub speed_kph: u16,
    pub rpm_norm: f32,
    pub drs_active: bool,
    pub puncture_mask: u8,
    pub alert: u8,
    pub track_temp_c_tenths: i16,
}

#[derive(Resource)]
pub struct WheelMfdState {
    pub last_snapshot: MfdSnapshot,
    pub accumulator_sec: f32,
    pub dirty_count: u32,
    pub image_handle: Option<Handle<Image>>,
}

impl Default for WheelMfdState {
    fn default() -> Self {
        Self {
            last_snapshot: MfdSnapshot::default(),
            accumulator_sec: 0.0,
            dirty_count: 0,
            image_handle: None,
        }
    }
}

impl WheelMfdState {
    /// Returns true if the snapshot changed and the 15 Hz dirty-check cadence permits redraw.
    pub fn should_redraw(&mut self, next: MfdSnapshot, dt: f32) -> bool {
        self.accumulator_sec += dt.max(0.0);
        if self.accumulator_sec < MFD_UPDATE_INTERVAL_SEC {
            return false;
        }
        if next == self.last_snapshot {
            return false;
        }
        self.accumulator_sec = 0.0;
        self.last_snapshot = next;
        self.dirty_count = self.dirty_count.wrapping_add(1);
        true
    }
}

#[derive(Component)]
pub struct WheelMfdCamera;

pub fn setup_wheel_mfd(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut state: ResMut<WheelMfdState>,
) {
    let size = Extent3d {
        width: MFD_WIDTH,
        height: MFD_HEIGHT,
        depth_or_array_layers: 1,
    };
    let mut img = Image {
        texture_descriptor: TextureDescriptor {
            label: Some("wheel_mfd_rt"),
            size,
            dimension: TextureDimension::D2,
            format: TextureFormat::Bgra8UnormSrgb,
            mip_level_count: 1,
            sample_count: 1,
            usage: TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        },
        ..default()
    };
    img.resize(size);
    let handle = images.add(img);
    state.image_handle = Some(handle.clone());
    commands.spawn((
        Camera2d,
        Camera {
            is_active: false,
            order: -3,
            target: RenderTarget::Image(handle),
            ..default()
        },
        WheelMfdCamera,
    ));
}

pub fn mfd_brightness_multiplier(is_night_or_twilight: bool) -> f32 {
    if is_night_or_twilight {
        0.72
    } else {
        1.00
    }
}

pub fn build_mfd_snapshot(
    frame: &sim_core::TelemetryFrame,
    car_id: usize,
    player_team_id: u8,
) -> (MfdSnapshot, MfdAlertPriority) {
    let cid = car_id.min(sim_core::NUM_CARS - 1);
    let car = &frame.cars[cid];
    let impact = &frame.crash.impacts[cid];
    let any_marshal = frame
        .crash
        .marshals
        .as_slice()
        .iter()
        .any(|m| m.state != MarshalState::IdleAtPost);
    let radio_call = frame.radio_triggers.as_slice().iter().any(|t| {
        t.team_id == player_team_id
            && matches!(
                t.kind,
                sim_core::RadioTriggerKind::BoxThisLap
                    | sim_core::RadioTriggerKind::RainCrossoverCall
            )
    });
    let alert = resolve_mfd_alert(
        impact,
        frame.race_control.flags.global,
        any_marshal,
        radio_call,
        car.lap >= frame.total_laps,
    );
    let snap = MfdSnapshot {
        position: car.position,
        lap: car.lap,
        total_laps: frame.total_laps,
        gear: car.gear,
        speed_kph: (car.speed_mps * 3.6).round() as u16,
        rpm_norm: (car.rpm / 15_000.0).clamp(0.0, 1.0),
        drs_active: car.drs_active,
        puncture_mask: impact.active_puncture_mask,
        alert: alert as u8,
        track_temp_c_tenths: (frame.track_temp_c * 10.0).round() as i16,
    };
    (snap, alert)
}
