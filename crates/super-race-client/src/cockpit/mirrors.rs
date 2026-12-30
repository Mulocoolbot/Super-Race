use bevy::prelude::*;
use bevy::render::camera::RenderTarget;
use bevy::render::render_resource::{
    Extent3d, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
};
use bevy::render::view::RenderLayers;

use crate::camera::CameraRig;
use crate::settings::{MirrorMode, UserSettingsResource};
use crate::sim_bridge::SimFrameBridge;

pub const MIRROR_WIDTH: u32 = 256;
pub const MIRROR_HEIGHT: u32 = 128;
pub const MIRROR_FAR_M: f32 = 80.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlindSpotState {
    Clear,
    CautionYellow,
    DangerRedBlink,
}

pub fn blind_spot_for_distance(dist_m: f32) -> BlindSpotState {
    if !dist_m.is_finite() || dist_m > 14.0 {
        BlindSpotState::Clear
    } else if dist_m >= 6.0 {
        BlindSpotState::CautionYellow
    } else {
        BlindSpotState::DangerRedBlink
    }
}

#[derive(Resource, Default)]
pub struct MirrorRigState {
    /// Alternates 0 (Left) and 1 (Right) every frame for staggered 30 Hz low-res updates.
    pub stagger_toggle: u8,
    pub active_left_frames: u32,
    pub active_right_frames: u32,
    pub left_target: Option<Handle<Image>>,
    pub right_target: Option<Handle<Image>>,
}

#[derive(Component)]
pub struct MirrorCamera {
    pub is_left: bool,
}

#[derive(Component)]
pub struct MirrorGlassMarker {
    pub is_left: bool,
}

pub fn next_stagger_side(state: &mut MirrorRigState) -> bool {
    let is_left = (state.stagger_toggle & 1) == 0;
    state.stagger_toggle = state.stagger_toggle.wrapping_add(1);
    if is_left {
        state.active_left_frames = state.active_left_frames.wrapping_add(1);
    } else {
        state.active_right_frames = state.active_right_frames.wrapping_add(1);
    }
    is_left
}

pub fn setup_mirror_cameras(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut state: ResMut<MirrorRigState>,
) {
    let make_rt = |imgs: &mut ResMut<Assets<Image>>| {
        let size = Extent3d {
            width: MIRROR_WIDTH,
            height: MIRROR_HEIGHT,
            depth_or_array_layers: 1,
        };
        let mut img = Image {
            texture_descriptor: TextureDescriptor {
                label: Some("mirror_rt"),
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
        imgs.add(img)
    };

    let lt = make_rt(&mut images);
    let rt = make_rt(&mut images);
    state.left_target = Some(lt.clone());
    state.right_target = Some(rt.clone());

    for (is_left, target) in [(true, lt), (false, rt)] {
        commands.spawn((
            Camera3d::default(),
            Camera {
                is_active: false,
                order: -2,
                target: RenderTarget::Image(target),
                ..default()
            },
            Projection::Perspective(PerspectiveProjection {
                fov: 48.0_f32.to_radians(),
                near: 0.2,
                far: MIRROR_FAR_M,
                ..default()
            }),
            Msaa::Off,
            RenderLayers::layer(1),
            Transform::default(),
            MirrorCamera { is_left },
        ));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sync_adaptive_mirrors(
    time: Res<Time>,
    rig: Res<CameraRig>,
    settings: Res<UserSettingsResource>,
    bridge: Res<SimFrameBridge>,
    mut state: ResMut<MirrorRigState>,
    mut cams: Query<(&MirrorCamera, &mut Camera, &mut Transform)>,
    mut glasses: Query<(&MirrorGlassMarker, &MeshMaterial3d<StandardMaterial>)>,
    mut mats: ResMut<Assets<StandardMaterial>>,
) {
    if !rig.driver_head_hidden {
        for (_, mut cam, _) in &mut cams {
            cam.is_active = false;
        }
        return;
    }

    let mode = settings.settings.graphics.mirror_reflections;
    let focus = rig.focus_car_id.min(sim_core::NUM_CARS - 1);
    let pose = bridge.interpolated[focus];

    if mode == MirrorMode::RealtimeLowRes {
        let render_left = next_stagger_side(&mut state);
        for (mc, mut cam, mut tf) in &mut cams {
            cam.is_active = mc.is_left == render_left;
            if cam.is_active {
                let side = if mc.is_left { -0.44_f32 } else { 0.44_f32 };
                let world_p = pose.position + pose.rotation * Vec3::new(side, 0.72, -0.58);
                let look_back = pose.position + pose.rotation * Vec3::new(side * 2.2, 0.58, 18.0);
                *tf = Transform::from_translation(world_p).looking_at(look_back, Vec3::Y);
            }
        }
    } else {
        for (_, mut cam, _) in &mut cams {
            cam.is_active = false;
        }
    }

    // Proximity blind-spot glow on MIRROR_Glass_L/R
    let mut nearest_behind_l = 999.0_f32;
    let mut nearest_behind_r = 999.0_f32;
    for (i, other) in bridge.curr_frame.cars.iter().enumerate() {
        if i == focus || other.dnf {
            continue;
        }
        let rel = pose.rotation.inverse() * (bridge.interpolated[i].position - pose.position);
        if rel.z > 0.5 && rel.z < 16.0 {
            if rel.x < 0.0 {
                nearest_behind_l = nearest_behind_l.min(rel.z);
            } else {
                nearest_behind_r = nearest_behind_r.min(rel.z);
            }
        }
    }

    let blink_on = ((time.elapsed_secs() * 6.0).sin()) >= 0.0;
    for (gm, mh) in &mut glasses {
        if let Some(mat) = mats.get_mut(&mh.0) {
            let d = if gm.is_left {
                nearest_behind_l
            } else {
                nearest_behind_r
            };
            mat.emissive = match blind_spot_for_distance(d) {
                BlindSpotState::Clear => LinearRgba::BLACK,
                BlindSpotState::CautionYellow => LinearRgba::rgb(2.2, 1.7, 0.1),
                BlindSpotState::DangerRedBlink => {
                    if blink_on {
                        LinearRgba::rgb(3.6, 0.15, 0.05)
                    } else {
                        LinearRgba::BLACK
                    }
                }
            };
        }
    }
}
