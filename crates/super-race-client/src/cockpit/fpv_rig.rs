use bevy::prelude::*;

use crate::camera::CameraRig;
use crate::sim_bridge::SimFrameBridge;

use super::mfd::{build_mfd_snapshot, mfd_brightness_multiplier, WheelMfdCamera, WheelMfdState};

pub const HERO_COCKPIT_GLB: &str = "models/3d/cockpit_fpv_hero.glb#Scene0";

#[derive(Component)]
pub struct HeroCockpitRoot;

#[derive(Component)]
pub struct CockpitSteeringWheel;

#[derive(Component)]
pub struct CockpitWishbone {
    pub is_left: bool,
}

#[derive(Component)]
pub struct CockpitRpmLed {
    pub index: u8,
}

#[derive(Component)]
pub struct CockpitFlagLed;

#[derive(Component)]
pub struct CockpitMfdScreen;

#[derive(Resource, Default)]
pub struct CockpitRigHandles {
    pub spawned: bool,
    pub active_visible: bool,
}

pub fn spawn_hero_cockpit(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut handles: ResMut<CockpitRigHandles>,
) {
    if handles.spawned {
        return;
    }
    let scene: Handle<Scene> = asset_server.load(HERO_COCKPIT_GLB);
    commands.spawn((
        SceneRoot(scene),
        Transform::from_xyz(0.0, -500.0, 0.0),
        Visibility::Hidden,
        HeroCockpitRoot,
    ));
    handles.spawned = true;
}

/// Runs only when `rig.driver_head_hidden` (hysteresis `u >= 0.72` on, `u <= 0.28` off).
/// Returns immediately (`0.00 ms`) when hidden.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn update_hero_cockpit(
    time: Res<Time>,
    rig: Res<CameraRig>,
    bridge: Res<SimFrameBridge>,
    mut handles: ResMut<CockpitRigHandles>,
    mut mfd: ResMut<WheelMfdState>,
    mut root_q: Query<(&mut Transform, &mut Visibility), With<HeroCockpitRoot>>,
    mut wheel_q: Query<&mut Transform, (With<CockpitSteeringWheel>, Without<HeroCockpitRoot>)>,
    mut wishbone_q: Query<
        (&CockpitWishbone, &mut Transform),
        (Without<HeroCockpitRoot>, Without<CockpitSteeringWheel>),
    >,
    mut rpm_leds: Query<(&CockpitRpmLed, &MeshMaterial3d<StandardMaterial>)>,
    mut flag_leds: Query<
        &MeshMaterial3d<StandardMaterial>,
        (With<CockpitFlagLed>, Without<CockpitRpmLed>),
    >,
    mut mfd_q: Query<
        &MeshMaterial3d<StandardMaterial>,
        (
            With<CockpitMfdScreen>,
            Without<CockpitRpmLed>,
            Without<CockpitFlagLed>,
        ),
    >,
    mut mfd_cam_q: Query<&mut Camera, With<WheelMfdCamera>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
) {
    let Ok((mut root_tf, mut root_vis)) = root_q.get_single_mut() else {
        return;
    };

    if !rig.driver_head_hidden {
        if handles.active_visible {
            *root_vis = Visibility::Hidden;
            handles.active_visible = false;
        }
        for mut cam in &mut mfd_cam_q {
            cam.is_active = false;
        }
        return;
    }

    if !handles.active_visible {
        *root_vis = Visibility::Visible;
        handles.active_visible = true;
    }

    let focus = rig.focus_car_id.min(sim_core::NUM_CARS - 1);
    let pose = bridge.interpolated[focus];
    let car = &bridge.curr_frame.cars[focus];
    let impact = &bridge.curr_frame.crash.impacts[focus];

    root_tf.translation = pose.position;
    root_tf.rotation = pose.rotation;

    // Steering wheel rotation: steer + steering_pull_rad + kerb/puncture vibration.
    let vib = (impact.floor_scrape_intensity * 0.045
        + if impact.active_puncture_mask != 0 {
            0.035
        } else {
            0.0
        })
        * (time.elapsed_secs() * 58.0).sin();
    let wheel_ang = -(pose.steer * 1.45 + impact.steering_pull_rad * 2.5 + vib);
    for mut wtf in &mut wheel_q {
        wtf.rotation = Quat::from_rotation_z(wheel_ang);
    }

    // Wishbones bend with camber/toe and collapse when wheel tether is triggered.
    for (wb, mut stf) in &mut wishbone_q {
        let w = if wb.is_left { 0 } else { 1 };
        let tethered = (impact.tethered_wheels_mask & (1 << w)) != 0;
        let camber = impact.wheel_camber_offset_rad[w];
        let toe = impact.wheel_toe_offset_rad[w];
        stf.rotation = Quat::from_euler(
            EulerRot::YXZ,
            toe,
            if tethered { -0.45 } else { 0.0 },
            camber,
        );
    }

    // HDR Emissive RPM LEDs (2.8..4.5)
    let lit = ((car.rpm / 14_500.0).clamp(0.0, 1.0) * 15.0).round() as u8;
    for (led, mh) in &mut rpm_leds {
        if let Some(mat) = mats.get_mut(&mh.0) {
            if led.index <= lit {
                mat.emissive = if led.index <= 5 {
                    LinearRgba::rgb(0.2, 3.2, 0.35)
                } else if led.index <= 10 {
                    LinearRgba::rgb(3.6, 0.25, 0.1)
                } else {
                    LinearRgba::rgb(1.4, 0.4, 4.2)
                };
            } else {
                mat.emissive = LinearRgba::BLACK;
            }
        }
    }

    // Flag LEDs
    let flag_col = match bridge.curr_frame.race_control.flags.global {
        sim_core::TrackFlag::Yellow | sim_core::TrackFlag::Vsc | sim_core::TrackFlag::SafetyCar => {
            LinearRgba::rgb(4.2, 3.1, 0.1)
        }
        sim_core::TrackFlag::RedFlag => LinearRgba::rgb(4.5, 0.15, 0.05),
        _ if car.blue_flag_active => LinearRgba::rgb(0.1, 1.2, 4.4),
        _ => LinearRgba::BLACK,
    };
    for mh in &mut flag_leds {
        if let Some(mat) = mats.get_mut(&mh.0) {
            mat.emissive = flag_col;
        }
    }

    // 15 Hz dirty-checked Wheel MFD update (unlit: true, 1.00 day / 0.72 night)
    let (snap, _alert) = build_mfd_snapshot(&bridge.curr_frame, focus, bridge.player_team_id);
    let dirty = mfd.should_redraw(snap, time.delta_secs());
    for mut cam in &mut mfd_cam_q {
        cam.is_active = dirty;
    }
    if dirty {
        let is_night = !matches!(
            bridge.track.environment.lighting_profile,
            sim_core::LightingProfile::Afternoon
        );
        let mul = mfd_brightness_multiplier(is_night);
        for mh in &mut mfd_q {
            if let Some(mat) = mats.get_mut(&mh.0) {
                mat.unlit = true;
                mat.base_color = Color::srgb(mul, mul, mul);
                if mat.base_color_texture.is_none() {
                    mat.base_color_texture = mfd.image_handle.clone();
                }
            }
        }
    }
}
