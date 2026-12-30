use bevy::core_pipeline::bloom::{Bloom, BloomPrefilter};
use bevy::core_pipeline::dof::{DepthOfField, DepthOfFieldMode};
use bevy::core_pipeline::fxaa::Fxaa;
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::prelude::*;
use sim_core::NUM_CARS;

use crate::settings::{MainRaceCamera, SettingsApplied, UserSettingsResource};
use crate::sim_bridge::SimFrameBridge;
use crate::AppState;

use super::director::{BroadcastSubMode, CameraMode, DirectorCommand, HeuristicDirectorStub};
use super::transitions::{HeadGForceSpring, LocalPoseTransition};

/// Fixed-size trackside camera definition matching `CAM_Trackside_*` from `track_monza.glb`.
#[derive(Debug, Clone, Copy)]
pub struct TracksideCameraSpot {
    pub s_start: f32,
    pub s_end: f32,
    pub position: Vec3,
    pub default_fov: f32,
}

#[derive(Resource)]
pub struct CameraRig {
    pub mode: CameraMode,
    pub sub_mode: BroadcastSubMode,
    pub focus_car_id: usize,
    pub director_cmd: DirectorCommand,
    pub director_stub: HeuristicDirectorStub,
    pub transition: LocalPoseTransition,
    pub head_spring: HeadGForceSpring,
    pub smoothed_yaw: f32,
    pub smoothed_fov: f32,
    pub smoothed_pos: Vec3,
    pub look_to_apex_rad: f32,
    pub driver_head_hidden: bool,
    pub cockpit_blend_u: f32,
    pub halo_transparent: bool,
    pub trackside_spots: Vec<TracksideCameraSpot>,
    pub prev_car_vel: Vec3,
    pub last_mode: CameraMode,
    pub last_focus_car: usize,
    pub current_local_pos: Vec3,
    pub current_local_rot: Quat,
}

impl Default for CameraRig {
    fn default() -> Self {
        Self {
            mode: CameraMode::ThirdPersonWide,
            sub_mode: BroadcastSubMode::TracksidePan,
            focus_car_id: 0,
            director_cmd: DirectorCommand::default(),
            director_stub: HeuristicDirectorStub::default(),
            transition: LocalPoseTransition::default(),
            head_spring: HeadGForceSpring::default(),
            smoothed_yaw: 0.0,
            smoothed_fov: 66.0,
            smoothed_pos: Vec3::new(0.0, 4.0, 12.0),
            look_to_apex_rad: 0.0,
            driver_head_hidden: false,
            cockpit_blend_u: 0.0,
            halo_transparent: true,
            trackside_spots: Vec::new(),
            prev_car_vel: Vec3::ZERO,
            last_mode: CameraMode::ThirdPersonWide,
            last_focus_car: 0,
            current_local_pos: Vec3::new(0.0, 2.6, 7.2),
            current_local_rot: Quat::IDENTITY,
        }
    }
}

#[derive(Component)]
pub struct DriverHeadMarker {
    pub car_id: usize,
}

#[derive(Component)]
pub struct HaloPillarMarker {
    pub car_id: usize,
}

pub fn spawn_main_race_camera(
    mut commands: Commands,
    settings: Res<UserSettingsResource>,
    bridge: Res<SimFrameBridge>,
    mut rig: ResMut<CameraRig>,
) {
    rig.halo_transparent = settings.settings.graphics.halo_pillar_transparent;
    let total_len = bridge.track.total_length;
    let cam_count = ((total_len / 300.0).round() as usize).max(8);
    let span = total_len / cam_count as f32;
    rig.trackside_spots = (0..cam_count)
        .map(|idx| {
            let s_start = idx as f32 * span;
            let s_end = ((idx + 1) as f32 * span).min(total_len);
            let s_mid = 0.5 * (s_start + s_end);
            let smp = bridge.track.sample_at_s(s_mid);
            let side = if idx % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            let off = if side > 0.0 {
                smp.barrier_right
            } else {
                smp.barrier_left
            } + 4.5;
            let wx = smp.pos[0] + smp.normal[0] * side * off;
            let wy = smp.pos[1] + smp.normal[1] * side * off;
            TracksideCameraSpot {
                s_start,
                s_end,
                position: Vec3::new(wx, smp.elevation + 8.5, -wy),
                default_fov: if idx % 2 == 0 { 28.0 } else { 32.0 },
            }
        })
        .collect();

    let draw_d = settings.settings.graphics.draw_distance.base_distance_m();
    let mut entity_cmd = commands.spawn((
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: 62.0_f32.to_radians(),
            near: 0.15,
            far: 1200.0,
            ..default()
        }),
        Tonemapping::AcesFitted,
        DebandDither::Enabled,
        DistanceFog {
            color: Color::srgba(0.62, 0.72, 0.84, 1.0),
            directional_light_color: Color::srgba(1.0, 0.94, 0.82, 0.4),
            directional_light_exponent: 24.0,
            falloff: FogFalloff::Linear {
                start: draw_d * 0.65,
                end: draw_d * 0.98,
            },
        },
        Transform::from_xyz(0.0, 12.0, 26.0).looking_at(Vec3::ZERO, Vec3::Y),
        MainRaceCamera,
    ));

    if settings.settings.graphics.bloom {
        entity_cmd.insert(Bloom {
            intensity: 0.15,
            low_frequency_boost: 0.35,
            prefilter: BloomPrefilter {
                threshold: 1.25,
                threshold_softness: 0.2,
            },
            ..Bloom::NATURAL
        });
    }
    if settings.settings.graphics.far_blur_dof {
        entity_cmd.insert(DepthOfField {
            mode: DepthOfFieldMode::Gaussian,
            focal_distance: 18.0,
            aperture_f_stops: 9.5,
            ..default()
        });
    }
    match settings.settings.graphics.anti_aliasing {
        crate::settings::AntiAliasingMode::Fxaa => {
            entity_cmd.insert(Fxaa::default());
        }
        crate::settings::AntiAliasingMode::Msaa4x => {
            entity_cmd.insert(Msaa::Sample4);
        }
        crate::settings::AntiAliasingMode::Off => {
            entity_cmd.insert(Msaa::Off);
        }
    }
}

pub fn handle_camera_input(
    keys: Res<ButtonInput<KeyCode>>,
    app_state: Res<State<AppState>>,
    mut rig: ResMut<CameraRig>,
    mut settings_res: ResMut<UserSettingsResource>,
    mut settings_ev: EventWriter<SettingsApplied>,
) {
    if !matches!(app_state.get(), AppState::Racing) {
        return;
    }

    let prev_mode = rig.mode;
    let prev_car = rig.focus_car_id;

    if keys.just_pressed(KeyCode::KeyC) {
        rig.mode = rig.mode.cycle_next();
    } else if keys.just_pressed(KeyCode::Digit1) {
        rig.mode = CameraMode::Broadcast;
    } else if keys.just_pressed(KeyCode::Digit2) {
        rig.mode = CameraMode::ThirdPersonWide;
    } else if keys.just_pressed(KeyCode::Digit3) {
        rig.mode = CameraMode::ThirdPersonMid;
    } else if keys.just_pressed(KeyCode::Digit4) {
        rig.mode = CameraMode::FirstPersonCockpit;
    }

    if keys.just_pressed(KeyCode::BracketRight) {
        rig.focus_car_id = (rig.focus_car_id + 1) % NUM_CARS;
    } else if keys.just_pressed(KeyCode::BracketLeft) {
        rig.focus_car_id = (rig.focus_car_id + NUM_CARS - 1) % NUM_CARS;
    }

    if keys.just_pressed(KeyCode::KeyH) {
        rig.halo_transparent = !rig.halo_transparent;
        settings_res.settings.graphics.halo_pillar_transparent = rig.halo_transparent;
        settings_res.persist();
        settings_ev.send(SettingsApplied {
            graphics_dirty: true,
            sounds_dirty: false,
            language_dirty: false,
        });
    }

    if rig.mode != prev_mode || rig.focus_car_id != prev_car {
        let next_mode = rig.mode;
        let car_changed = prev_car != rig.focus_car_id;
        trigger_camera_transition(&mut rig, prev_mode, next_mode, car_changed);
    }
}

fn trigger_camera_transition(
    rig: &mut CameraRig,
    prev: CameraMode,
    next: CameraMode,
    car_changed: bool,
) {
    if car_changed {
        rig.transition.cancel_hard_cut();
        return;
    }
    let dur = match (prev, next) {
        (CameraMode::Broadcast, _) | (_, CameraMode::Broadcast) => {
            if matches!(
                rig.sub_mode,
                BroadcastSubMode::OnboardTCam | BroadcastSubMode::NoseCam
            ) {
                0.28
            } else {
                0.0
            }
        }
        (CameraMode::FirstPersonCockpit, _) | (_, CameraMode::FirstPersonCockpit) => 0.38,
        _ => 0.38,
    };
    if dur <= 0.0 {
        rig.transition.cancel_hard_cut();
    } else {
        let lp = rig.current_local_pos;
        let lr = rig.current_local_rot;
        let lf = rig.smoothed_fov;
        rig.transition.start_from_current(lp, lr, lf, dur);
    }
}

pub fn update_director_command(bridge: Res<SimFrameBridge>, mut rig: ResMut<CameraRig>) {
    let cmd = rig.director_stub.evaluate(&bridge.curr_frame);
    rig.director_cmd = cmd;
    if rig.mode == CameraMode::Broadcast {
        rig.sub_mode = cmd.sub_mode;
        if cmd.hard_cut {
            rig.transition.cancel_hard_cut();
        }
    }
}

fn exp_alpha(lambda: f32, dt: f32) -> f32 {
    1.0 - (-lambda * dt.max(0.0)).exp()
}

fn lerp_yaw(a: f32, b: f32, t: f32) -> f32 {
    let mut diff = b - a;
    while diff > std::f32::consts::PI {
        diff -= std::f32::consts::TAU;
    }
    while diff < -std::f32::consts::PI {
        diff += std::f32::consts::TAU;
    }
    a + diff * t
}

pub fn evaluate_camera_rig(
    time: Res<Time>,
    app_state: Res<State<AppState>>,
    bridge: Res<SimFrameBridge>,
    mut rig: ResMut<CameraRig>,
    mut cam_q: Query<
        (&mut Transform, &mut Projection, Option<&mut DepthOfField>),
        With<MainRaceCamera>,
    >,
) {
    let Ok((mut cam_tf, mut proj, dof_opt)) = cam_q.get_single_mut() else {
        return;
    };
    let dt = time.delta_secs().clamp(0.0001, 0.05);

    // Home / menu preview uses a cinematic live orbit around active track grid.
    if !matches!(app_state.get(), AppState::Racing | AppState::Paused) {
        let p0 = bridge.interpolated[0].position;
        let ang = time.elapsed_secs() * 0.14;
        let offset = Vec3::new(
            ang.cos() * 24.0,
            9.5 + (ang * 0.7).sin() * 2.0,
            ang.sin() * 24.0,
        );
        cam_tf.translation = p0 + offset;
        cam_tf.look_at(p0 + Vec3::new(0.0, 1.0, 0.0), Vec3::Y);
        if let Projection::Perspective(ref mut p) = *proj {
            p.fov = 48.0_f32.to_radians();
            p.near = 0.25;
        }
        if let Some(mut dof) = dof_opt {
            dof.focal_distance = offset.length();
        }
        rig.cockpit_blend_u = 0.0;
        return;
    }

    let active_car_id = if rig.mode == CameraMode::Broadcast {
        rig.director_cmd.target_car_id.min(NUM_CARS - 1)
    } else {
        rig.focus_car_id.min(NUM_CARS - 1)
    };
    let pose = bridge.interpolated[active_car_id];
    let impact = bridge.curr_frame.crash.impacts[active_car_id];
    let drs_bonus = if pose.drs_active { 1.0 } else { 0.0 };

    // Local acceleration for cockpit 2nd-order G-force head spring.
    let accel_world = (pose.velocity - rig.prev_car_vel) / dt;
    rig.prev_car_vel = pose.velocity;
    let accel_local = pose.rotation.inverse() * accel_world;
    let impact_g = Vec3::from_array(impact.impact_g_local);
    let g_target = Vec3::new(
        (-accel_local.x * 0.0014 - impact_g.x * 0.002).clamp(-0.038, 0.038),
        (-impact_g.y * 0.0015).clamp(-0.025, 0.025),
        (accel_local.z * 0.0012 - impact_g.z * 0.0022).clamp(-0.040, 0.025),
    );
    let spring_off = rig.head_spring.step(g_target, dt);

    let (target_world_pos, target_world_rot, target_fov, target_near, target_cockpit_u) =
        match rig.mode {
            CameraMode::Broadcast => match rig.sub_mode {
                BroadcastSubMode::TracksidePan => {
                    let spot = rig
                        .trackside_spots
                        .iter()
                        .find(|s| pose.s_distance >= s.s_start && pose.s_distance < s.s_end)
                        .copied()
                        .unwrap_or_else(|| TracksideCameraSpot {
                            s_start: 0.0,
                            s_end: 300.0,
                            position: pose.position + Vec3::new(18.0, 9.0, 12.0),
                            default_fov: 30.0,
                        });
                    let dist = spot.position.distance(pose.position);
                    let raw_fov = (1200.0 / dist.max(15.0)).clamp(18.0, 42.0);
                    let fov = rig.smoothed_fov + (raw_fov - rig.smoothed_fov) * exp_alpha(10.0, dt);
                    let look = Transform::from_translation(spot.position)
                        .looking_at(pose.position + Vec3::new(0.0, 0.7, 0.0), Vec3::Y);
                    (spot.position, look.rotation, fov, 0.25, 0.0)
                }
                BroadcastSubMode::Helicopter => {
                    let desired = pose.position + Vec3::new(26.0, 40.0, 22.0);
                    let pos = rig.smoothed_pos.lerp(desired, exp_alpha(2.5, dt));
                    let look = Transform::from_translation(pos).looking_at(pose.position, Vec3::Y);
                    (pos, look.rotation, 46.0, 0.5, 0.0)
                }
                BroadcastSubMode::OnboardTCam => {
                    let wp = pose.position + pose.rotation * Vec3::new(0.0, 1.12, 0.34);
                    let wr = pose.rotation;
                    (wp, wr, 66.0 + drs_bonus * 2.0, 0.12, 0.20)
                }
                BroadcastSubMode::NoseCam => {
                    let wp = pose.position + pose.rotation * Vec3::new(0.0, 0.34, -2.38);
                    let wr = pose.rotation;
                    (wp, wr, 70.0 + drs_bonus * 2.0, 0.08, 0.0)
                }
            },
            CameraMode::ThirdPersonWide => {
                let heading_yaw = pose.yaw_rad - std::f32::consts::FRAC_PI_2;
                let desired_yaw = if pose.speed_mps > 10.0 {
                    let vel_yaw = (-pose.velocity.x).atan2(-pose.velocity.z);
                    lerp_yaw(heading_yaw, vel_yaw, 0.70)
                } else {
                    heading_yaw
                };
                rig.smoothed_yaw = lerp_yaw(rig.smoothed_yaw, desired_yaw, exp_alpha(7.5, dt));
                let yaw_q = Quat::from_rotation_y(rig.smoothed_yaw);
                let mut offset = yaw_q * Vec3::new(0.0, 2.60, 7.20);
                // Simple spherecast wall pullback (radius 0.25 m) against track barrier offsets.
                let smp = bridge.track.sample_at_s(pose.s_distance);
                let max_lat = (pose.lateral_offset + offset.length() * 0.5)
                    .clamp(-smp.barrier_left + 0.25, smp.barrier_right - 0.25);
                if (pose.lateral_offset - max_lat).abs() < 0.01 {
                    offset *= 0.82;
                }
                let wp = pose.position + offset;
                let look = Transform::from_translation(wp)
                    .looking_at(pose.position + Vec3::new(0.0, 0.85, 0.0), Vec3::Y);
                let speed_norm = (pose.speed_mps / 95.0).clamp(0.0, 1.0);
                let fov = (62.0 + 14.0 * speed_norm + 3.0 * drs_bonus).clamp(62.0, 79.0);
                (wp, look.rotation, fov, 0.15, 0.0)
            }
            CameraMode::ThirdPersonMid => {
                let heading_yaw = pose.yaw_rad - std::f32::consts::FRAC_PI_2;
                rig.smoothed_yaw = lerp_yaw(rig.smoothed_yaw, heading_yaw, exp_alpha(14.0, dt));
                let yaw_q = Quat::from_rotation_y(rig.smoothed_yaw);
                let offset = yaw_q * Vec3::new(0.0, 1.45, 3.60);
                let wp = pose.position + offset;
                let look = Transform::from_translation(wp)
                    .looking_at(pose.position + Vec3::new(0.0, 0.72, 0.0), Vec3::Y);
                let speed_norm = (pose.speed_mps / 95.0).clamp(0.0, 1.0);
                let fov = (58.0 + 10.0 * speed_norm + 2.0 * drs_bonus).clamp(58.0, 70.0);
                (wp, look.rotation, fov, 0.12, 0.0)
            }
            CameraMode::FirstPersonCockpit => {
                let apex_target = pose.steer * 8.0_f32.to_radians();
                rig.look_to_apex_rad += (apex_target - rig.look_to_apex_rad) * exp_alpha(6.0, dt);
                let t = time.elapsed_secs();
                let rumble_amp =
                    (impact.floor_scrape_intensity * 0.010 + pose.brake * 0.0025).clamp(0.0, 0.015);
                let rumble = Vec3::new(
                    (t * 53.0).sin() * rumble_amp * 0.5,
                    (t * 67.0).cos() * rumble_amp,
                    0.0,
                );
                let local_eye = Vec3::new(0.0, 0.78, 0.02) + spring_off + rumble;
                let wp = pose.position + pose.rotation * local_eye;
                let wr = pose.rotation * Quat::from_rotation_y(rig.look_to_apex_rad);
                let speed_norm = (pose.speed_mps / 95.0).clamp(0.0, 1.0);
                let fov = (54.0 + 6.0 * speed_norm).clamp(54.0, 60.0);
                (wp, wr, fov, 0.04, 1.0)
            }
        };

    // Express target in car local space for smooth quintic transitions between same-car POVs.
    let target_local_pos = pose.rotation.inverse() * (target_world_pos - pose.position);
    let target_local_rot = pose.rotation.inverse() * target_world_rot;
    let (final_local_pos, final_local_rot, final_fov) =
        rig.transition
            .step(dt, target_local_pos, target_local_rot, target_fov);

    let final_world_pos = pose.position + pose.rotation * final_local_pos;
    let final_world_rot = pose.rotation * final_local_rot;

    rig.current_local_pos = final_local_pos;
    rig.current_local_rot = final_local_rot;
    rig.smoothed_pos = final_world_pos;
    rig.smoothed_fov = final_fov;
    rig.cockpit_blend_u += (target_cockpit_u - rig.cockpit_blend_u)
        * exp_alpha(if rig.transition.active { 12.0 } else { 18.0 }, dt);

    cam_tf.translation = final_world_pos;
    cam_tf.rotation = final_world_rot;

    if let Projection::Perspective(ref mut p) = *proj {
        p.fov = final_fov.to_radians();
        p.near = target_near;
    }
    if let Some(mut dof) = dof_opt {
        dof.focal_distance = final_world_pos.distance(pose.position).max(2.0);
    }

    rig.last_mode = rig.mode;
    rig.last_focus_car = active_car_id;
}

/// Applies cockpit `DRIVER_Head` hysteresis (`>= 0.72` hidden, `<= 0.28` visible) and optional Halo transparency.
pub fn sync_cockpit_visibility(
    mut rig: ResMut<CameraRig>,
    mut head_q: Query<(&DriverHeadMarker, &mut Visibility)>,
    mut halo_q: Query<(&HaloPillarMarker, &MeshMaterial3d<StandardMaterial>)>,
    mut std_mats: ResMut<Assets<StandardMaterial>>,
) {
    rig.driver_head_hidden = super::transitions::update_driver_head_hysteresis(
        rig.driver_head_hidden,
        rig.cockpit_blend_u,
    );

    for (marker, mut vis) in &mut head_q {
        let should_hide = marker.car_id == rig.focus_car_id && rig.driver_head_hidden;
        *vis = if should_hide {
            Visibility::Hidden
        } else {
            Visibility::Visible
        };
    }

    for (marker, mat_handle) in &mut halo_q {
        if let Some(mat) = std_mats.get_mut(&mat_handle.0) {
            let transparent =
                marker.car_id == rig.focus_car_id && rig.driver_head_hidden && rig.halo_transparent;
            mat.alpha_mode = if transparent {
                AlphaMode::Blend
            } else {
                AlphaMode::Opaque
            };
            mat.base_color = if transparent {
                Color::srgba(0.06, 0.06, 0.07, 0.22)
            } else {
                Color::srgba(0.06, 0.06, 0.07, 1.0)
            };
        }
    }
}
