use bevy::pbr::{ExtendedMaterial, NotShadowCaster};
use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology};
use bevy::render::primitives::Aabb;
use bevy::render::render_asset::RenderAssetUsages;
use sim_core::NUM_CARS;

use crate::assets_loader::ResolvedAssets;
use crate::camera::{DriverHeadMarker, HaloPillarMarker};
use crate::culling::{CullCategory, OnViewCullable, TrackSectorChunk, VisualHistoryStore};
use crate::materials::{
    AsphaltMaterialExtension, AsphaltWeatherUniform, CrowdAnimUniform, CrowdInstancedMaterial,
    CrowdMaterialExtension, DynamicAsphaltMaterial, SharedDynamicMaterials,
};
use crate::sim_bridge::SimFrameBridge;

use self::brakes_sparks::{
    setup_floor_sparks_pool, update_floor_sparks, update_glowing_brake_discs, BrakeDiscMarker,
    BrakeThermalState, FloorSparksPool,
};
use self::skidmarks::{setup_skidmarks_buffer, update_skidmarks_system};
use self::spray::{setup_rain_spray_pool, update_rain_spray_billboards, RainSprayPool};

pub mod brakes_sparks;
pub mod skidmarks;
pub mod spray;

#[derive(Component)]
pub struct CarVisualRoot {
    pub car_id: usize,
}

#[derive(Component)]
pub struct CarWheelNode {
    pub car_id: usize,
    pub wheel_index: usize,
    pub spin_rad: f32,
    pub base_local_pos: Vec3,
    pub is_front: bool,
}

#[derive(Component)]
pub struct CarDrsFlap {
    pub car_id: usize,
}

#[derive(Component)]
pub struct CarBreakablePart {
    pub car_id: usize,
    pub slot: u8,
}

#[allow(clippy::too_many_arguments)]
pub fn spawn_scene_world(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    assets_res: Res<ResolvedAssets>,
    bridge: Res<SimFrameBridge>,
    mut history: ResMut<VisualHistoryStore>,
    mut std_mats: ResMut<Assets<StandardMaterial>>,
    mut asphalt_mats: ResMut<Assets<DynamicAsphaltMaterial>>,
    mut crowd_mats: ResMut<Assets<CrowdInstancedMaterial>>,
    mut shared_mats: ResMut<SharedDynamicMaterials>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    // Load dynamic asphalt & GPU crowd materials.
    let asphalt_h = asphalt_mats.add(ExtendedMaterial {
        base: StandardMaterial {
            base_color: Color::srgb(0.14, 0.145, 0.155),
            perceptual_roughness: 0.84,
            metallic: 0.0,
            ..default()
        },
        extension: AsphaltMaterialExtension {
            weather: AsphaltWeatherUniform::default(),
        },
    });
    let crowd_h = crowd_mats.add(ExtendedMaterial {
        base: StandardMaterial {
            base_color: Color::srgb(0.85, 0.16, 0.16),
            perceptual_roughness: 0.82,
            ..default()
        },
        extension: CrowdMaterialExtension {
            anim: CrowdAnimUniform::default(),
        },
    });
    shared_mats.asphalt_handle = Some(asphalt_h.clone());
    shared_mats.crowd_handle = Some(crowd_h.clone());

    // Populate sector index from asset_manifest.json AABBs for accurate On-View culling.
    if let Some(manifest) = &assets_res.manifest {
        if let Some(track_entry) = manifest.models.get("track_monza.glb") {
            for sec in &track_entry.sectors {
                history.sector_index.insert(
                    sec.sector_id,
                    TrackSectorChunk {
                        sector_id: sec.sector_id,
                        s_start: sec.s_start,
                        s_end: sec.s_end,
                        aabb_min: Vec3::from_array(sec.aabb_min),
                        aabb_max: Vec3::from_array(sec.aabb_max),
                        in_view: true,
                    },
                );
            }
        }
    }

    // Spawn procedural Monza road geometry using the real spline & Dynamic Asphalt shader
    // alongside the exported .glb track scene for visual fidelity and guaranteed shader binding.
    let sector_len = 200.0_f32;
    let total_len = bridge.track.total_length;
    let num_sectors = (total_len / sector_len).ceil() as u16;
    for sid in 0..num_sectors {
        let s0 = sid as f32 * sector_len;
        let s1 = ((sid + 1) as f32 * sector_len).min(total_len);
        let (mesh, min_v, max_v) = build_sector_road_mesh(&bridge, s0, s1);
        history.sector_index.entry(sid).or_insert(TrackSectorChunk {
            sector_id: sid,
            s_start: s0,
            s_end: s1,
            aabb_min: min_v,
            aabb_max: max_v,
            in_view: true,
        });
        commands.spawn((
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(asphalt_h.clone()),
            Transform::IDENTITY,
            Aabb::from_min_max(min_v, max_v),
            OnViewCullable::new(CullCategory::CarsAsphaltLandmarks, sid),
        ));
    }

    // Spawn ground plane so off-track horizon is clean Monza parkland green.
    let grass_mat = std_mats.add(StandardMaterial {
        base_color: Color::srgb(0.11, 0.22, 0.08),
        perceptual_roughness: 0.94,
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(4500.0, 4500.0))),
        MeshMaterial3d(grass_mat),
        Transform::from_xyz(350.0, -0.35, -750.0),
        OnViewCullable::new(CullCategory::Environment, 0),
    ));

    // Spawn exported track_monza.glb scene (barriers, kerbs, gravel, cameras) as backdrop props.
    let track_scene: Handle<Scene> = asset_server.load("models/3d/track_monza.glb#Scene0");
    commands.spawn((
        SceneRoot(track_scene),
        Transform::IDENTITY,
        Visibility::Hidden,
    ));

    // Spawn 10 pit boxes & crowd clusters around Monza start/finish straight.
    let crowd_mesh = meshes.add(Cuboid::new(0.45, 1.65, 0.35));
    for idx in 0..48_usize {
        let s = (idx as f32 * 18.0) % total_len;
        let smp = bridge.track.sample_at_s(s);
        let side = if idx % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
        let lat = (if side > 0.0 {
            smp.barrier_right
        } else {
            smp.barrier_left
        }) + 6.0;
        let wx = smp.pos[0] + smp.normal[0] * side * lat;
        let wy = smp.pos[1] + smp.normal[1] * side * lat;
        let sid = (s / 200.0).floor().max(0.0) as u16;
        commands.spawn((
            Mesh3d(crowd_mesh.clone()),
            MeshMaterial3d(crowd_h.clone()),
            Transform::from_xyz(wx, smp.elevation + 0.85, -wy),
            NotShadowCaster,
            OnViewCullable::new(CullCategory::PropsDebrisCrowd, sid),
        ));
    }

    // Spawn all 20 F1 cars driven by real SimWorld + Sprint 2 DriverPolicy.
    let carbon_mat = std_mats.add(StandardMaterial {
        base_color: Color::srgb(0.05, 0.052, 0.058),
        metallic: 0.12,
        perceptual_roughness: 0.55,
        ..default()
    });
    let tyre_mat = std_mats.add(StandardMaterial {
        base_color: Color::srgb(0.04, 0.04, 0.044),
        perceptual_roughness: 0.80,
        ..default()
    });
    let shadow_mat = std_mats.add(StandardMaterial {
        base_color: Color::srgba(0.0, 0.0, 0.0, 0.58),
        alpha_mode: AlphaMode::Blend,
        unlit: true,
        ..default()
    });
    let rain_light_mat = std_mats.add(StandardMaterial {
        base_color: Color::srgb(1.0, 0.08, 0.03),
        emissive: LinearRgba::rgb(6.5, 0.25, 0.05),
        ..default()
    });

    let body_mesh = meshes.add(Cuboid::new(0.84, 0.52, 4.35));
    let fw_mesh = meshes.add(Cuboid::new(1.94, 0.08, 0.44));
    let rw_mesh = meshes.add(Cuboid::new(1.02, 0.46, 0.34));
    let drs_mesh = meshes.add(Cuboid::new(0.96, 0.05, 0.20));
    let sidepod_mesh = meshes.add(Cuboid::new(0.46, 0.34, 1.55));
    let wheel_mesh = meshes.add(Cylinder::new(0.36, 0.36));
    let disc_mesh = meshes.add(Cylinder::new(0.20, 0.06));
    let head_mesh = meshes.add(Sphere::new(0.145));
    let halo_mesh = meshes.add(Cuboid::new(0.05, 0.30, 0.08));
    let tcam_mesh = meshes.add(Cuboid::new(0.28, 0.08, 0.12));
    let cs_mesh = meshes.add(Plane3d::default().mesh().size(2.3, 5.2));
    let rl_mesh = meshes.add(Cuboid::new(0.08, 0.16, 0.04));

    for car_id in 0..NUM_CARS {
        let team_id = bridge.curr_frame.cars[car_id].team_id;
        let hex = bridge
            .team_livery_hex
            .get(team_id)
            .map(String::as_str)
            .unwrap_or("#D91E2A");
        let livery_col = color_from_hex(hex);
        let body_mat = std_mats.add(StandardMaterial {
            base_color: livery_col,
            metallic: 0.28,
            perceptual_roughness: 0.20,
            clearcoat: 0.85,
            clearcoat_perceptual_roughness: 0.08,
            ..default()
        });
        let halo_mat = std_mats.add(StandardMaterial {
            base_color: Color::srgb(0.06, 0.06, 0.07),
            perceptual_roughness: 0.55,
            ..default()
        });
        let tcam_col = match bridge.curr_frame.cars[car_id].tcam_color {
            sim_core::TCamColor::Primary => Color::srgb(0.07, 0.07, 0.07),
            sim_core::TCamColor::Secondary => Color::srgb(0.91, 1.0, 0.0),
        };
        let tcam_mat = std_mats.add(StandardMaterial {
            base_color: tcam_col,
            perceptual_roughness: 0.35,
            ..default()
        });
        let disc_mat = std_mats.add(StandardMaterial {
            base_color: Color::srgb(0.24, 0.24, 0.26),
            metallic: 0.88,
            perceptual_roughness: 0.35,
            emissive: LinearRgba::BLACK,
            ..default()
        });
        let pose = bridge.interpolated[car_id];

        commands
            .spawn((
                Transform::from_translation(pose.position).with_rotation(pose.rotation),
                Visibility::Visible,
                CarVisualRoot { car_id },
                OnViewCullable::new(CullCategory::CarsAsphaltLandmarks, pose.sector_id),
            ))
            .with_children(|p| {
                // Monocoque
                p.spawn((
                    Mesh3d(body_mesh.clone()),
                    MeshMaterial3d(body_mat.clone()),
                    Transform::from_xyz(0.0, 0.42, 0.0),
                ));
                // Contact shadow quad
                p.spawn((
                    Mesh3d(cs_mesh.clone()),
                    MeshMaterial3d(shadow_mat.clone()),
                    Transform::from_xyz(0.0, 0.025, 0.0),
                    NotShadowCaster,
                ));
                // Breakable Front Wing
                p.spawn((
                    Mesh3d(fw_mesh.clone()),
                    MeshMaterial3d(body_mat.clone()),
                    Transform::from_xyz(0.0, 0.16, -2.36),
                    CarBreakablePart {
                        car_id,
                        slot: sim_core::ModularPartSlot::FrontWingMain.as_u8(),
                    },
                ));
                // Breakable Rear Wing + DRS Flap
                p.spawn((
                    Mesh3d(rw_mesh.clone()),
                    MeshMaterial3d(carbon_mat.clone()),
                    Transform::from_xyz(0.0, 0.78, 2.02),
                    CarBreakablePart {
                        car_id,
                        slot: sim_core::ModularPartSlot::RearWingAssembly.as_u8(),
                    },
                ));
                p.spawn((
                    Mesh3d(drs_mesh.clone()),
                    MeshMaterial3d(body_mat.clone()),
                    Transform::from_xyz(0.0, 0.96, 2.08),
                    CarDrsFlap { car_id },
                ));
                // Sidepods L/R
                p.spawn((
                    Mesh3d(sidepod_mesh.clone()),
                    MeshMaterial3d(body_mat.clone()),
                    Transform::from_xyz(-0.58, 0.34, 0.05),
                    CarBreakablePart {
                        car_id,
                        slot: sim_core::ModularPartSlot::SidepodL.as_u8(),
                    },
                ));
                p.spawn((
                    Mesh3d(sidepod_mesh.clone()),
                    MeshMaterial3d(body_mat.clone()),
                    Transform::from_xyz(0.58, 0.34, 0.05),
                    CarBreakablePart {
                        car_id,
                        slot: sim_core::ModularPartSlot::SidepodR.as_u8(),
                    },
                ));
                // Driver helmet (hysteresis toggle in 1st person)
                p.spawn((
                    Mesh3d(head_mesh.clone()),
                    MeshMaterial3d(body_mat.clone()),
                    Transform::from_xyz(0.0, 0.78, 0.04),
                    DriverHeadMarker { car_id },
                ));
                // Halo center pillar (optional transparency)
                p.spawn((
                    Mesh3d(halo_mesh.clone()),
                    MeshMaterial3d(halo_mat),
                    Transform::from_xyz(0.0, 0.74, -0.46),
                    HaloPillarMarker { car_id },
                ));
                // T-Cam housing (Black / Neon Yellow)
                p.spawn((
                    Mesh3d(tcam_mesh.clone()),
                    MeshMaterial3d(tcam_mat),
                    Transform::from_xyz(0.0, 1.06, 0.34),
                ));
                // Rear Rain Light
                p.spawn((
                    Mesh3d(rl_mesh.clone()),
                    MeshMaterial3d(rain_light_mat.clone()),
                    Transform::from_xyz(0.0, 0.36, 2.18),
                ));
                // 4 Wheels + Brake Discs
                let wheel_offsets = [
                    (0, Vec3::new(-0.86, 0.36, -1.56), true),
                    (1, Vec3::new(0.86, 0.36, -1.56), true),
                    (2, Vec3::new(-0.88, 0.36, 1.62), false),
                    (3, Vec3::new(0.88, 0.36, 1.62), false),
                ];
                for (w_idx, wpos, is_front) in wheel_offsets {
                    p.spawn((
                        Mesh3d(wheel_mesh.clone()),
                        MeshMaterial3d(tyre_mat.clone()),
                        Transform::from_translation(wpos)
                            .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
                        CarWheelNode {
                            car_id,
                            wheel_index: w_idx,
                            spin_rad: 0.0,
                            base_local_pos: wpos,
                            is_front,
                        },
                    ))
                    .with_children(|wp| {
                        wp.spawn((
                            Mesh3d(disc_mesh.clone()),
                            MeshMaterial3d(disc_mat.clone()),
                            Transform::IDENTITY,
                            BrakeDiscMarker {
                                car_id,
                                last_temp_c: 0.0,
                            },
                        ));
                    });
                }
            });
    }
}

fn build_sector_road_mesh(bridge: &SimFrameBridge, s0: f32, s1: f32) -> (Mesh, Vec3, Vec3) {
    let ds = 4.0_f32;
    let steps = ((s1 - s0) / ds).ceil().max(1.0) as usize;
    let u_lats = [-1.0_f32, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0];
    let cols = u_lats.len();
    let mut positions = Vec::with_capacity((steps + 1) * cols);
    let mut normals = Vec::with_capacity((steps + 1) * cols);
    let mut uvs = Vec::with_capacity((steps + 1) * cols);
    let mut colors = Vec::with_capacity((steps + 1) * cols);
    let mut min_v = Vec3::splat(f32::INFINITY);
    let mut max_v = Vec3::splat(f32::NEG_INFINITY);

    for r in 0..=steps {
        let s = (s0 + (s1 - s0) * (r as f32 / steps as f32)).min(s1);
        let smp = bridge.track.sample_at_s(s);
        let line_center = (smp.curvature * 12.0).clamp(-0.45, 0.45);
        for &u in &u_lats {
            let lat_m = if u < 0.0 {
                u * smp.width_left
            } else {
                u * smp.width_right
            };
            let wx = smp.pos[0] + smp.normal[0] * lat_m;
            let wy = smp.pos[1] + smp.normal[1] * lat_m;
            let pos = Vec3::new(wx, smp.elevation, -wy);
            min_v = min_v.min(pos);
            max_v = max_v.max(pos);
            positions.push(pos.to_array());
            normals.push([0.0, 1.0, 0.0]);
            uvs.push([lat_m / 4.0, s / 4.0]);

            let racing_line = (-((u - line_center) / 0.34).powi(2)).exp();
            let wave = 0.5 + 0.5 * (s * 0.017 + u * 2.4).sin() * (s * 0.043 - u * 1.9).cos();
            let puddle = (wave * (0.35 + 0.65 * u.abs().powf(1.4))).clamp(0.0, 1.0);
            let edge_wear = (u.abs().powf(2.2) * 0.92).clamp(0.0, 1.0);
            let macro_v = (0.5 + 0.35 * (s * 0.011 + 0.7).sin() * (s * 0.029 - u * 0.8).cos())
                .clamp(0.0, 1.0);
            colors.push([racing_line, puddle, edge_wear, macro_v]);
        }
    }

    let mut indices = Vec::with_capacity(steps * (cols - 1) * 6);
    for r in 0..steps {
        for c in 0..(cols - 1) {
            let i00 = (r * cols + c) as u32;
            let i01 = i00 + 1;
            let i10 = i00 + cols as u32;
            let i11 = i10 + 1;
            indices.extend_from_slice(&[i00, i10, i01, i01, i10, i11]);
        }
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    (mesh, min_v - Vec3::splat(1.0), max_v + Vec3::splat(1.0))
}

fn color_from_hex(hex: &str) -> Color {
    let clean = hex.trim().trim_start_matches('#');
    if clean.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&clean[0..2], 16),
            u8::from_str_radix(&clean[2..4], 16),
            u8::from_str_radix(&clean[4..6], 16),
        ) {
            return Color::srgb_u8(r, g, b);
        }
    }
    Color::srgb(0.85, 0.12, 0.12)
}

#[allow(clippy::type_complexity)]
pub fn sync_car_transforms_and_animations(
    time: Res<Time>,
    bridge: Res<SimFrameBridge>,
    mut car_q: Query<(&CarVisualRoot, &mut Transform, &mut OnViewCullable)>,
    mut wheel_q: Query<(&mut CarWheelNode, &mut Transform), Without<CarVisualRoot>>,
    mut drs_q: Query<
        (&CarDrsFlap, &mut Transform),
        (Without<CarVisualRoot>, Without<CarWheelNode>),
    >,
) {
    let dt = time.delta_secs().clamp(0.0, 0.05);
    let mut car_in_view = [true; NUM_CARS];

    for (root, mut tf, mut cull) in &mut car_q {
        let pose = bridge.interpolated[root.car_id];
        tf.translation = pose.position;
        tf.rotation = pose.rotation;
        cull.sector_id = pose.sector_id;
        car_in_view[root.car_id] = cull.in_view;
    }

    // Skip CPU wheel & DRS animations for cars currently off-view.
    for (mut w, mut tf) in &mut wheel_q {
        if !car_in_view[w.car_id] {
            continue;
        }
        let pose = bridge.interpolated[w.car_id];
        let impact = &bridge.curr_frame.crash.impacts[w.car_id];
        w.spin_rad += (pose.speed_mps / 0.36) * dt;
        let steer_yaw = if w.is_front { pose.steer * 0.35 } else { 0.0 }
            + impact.wheel_toe_offset_rad[w.wheel_index];
        let camber = impact.wheel_camber_offset_rad[w.wheel_index];
        let puncture = if (impact.active_puncture_mask & (1 << w.wheel_index)) != 0 {
            let sev = impact.wheel_puncture_severity[w.wheel_index] as f32 / 255.0;
            Vec3::new(
                0.0,
                -0.05 * sev + (w.spin_rad * 2.0).sin() * 0.015 * sev,
                0.0,
            )
        } else {
            Vec3::ZERO
        };
        tf.translation = w.base_local_pos + puncture;
        tf.rotation = Quat::from_rotation_y(steer_yaw)
            * Quat::from_rotation_z(std::f32::consts::FRAC_PI_2 + camber)
            * Quat::from_rotation_y(w.spin_rad);
    }

    for (drs, mut tf) in &mut drs_q {
        if !car_in_view[drs.car_id] {
            continue;
        }
        let open = bridge.interpolated[drs.car_id].drs_active;
        let target_pitch = if open { -0.58 } else { 0.0 };
        tf.rotation = Quat::from_rotation_x(target_pitch);
    }
}

pub struct DynamicFxPlugin;

impl Plugin for DynamicFxPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<RainSprayPool>()
            .init_resource::<BrakeThermalState>()
            .init_resource::<FloorSparksPool>()
            .add_systems(
                Startup,
                (
                    spawn_scene_world,
                    setup_rain_spray_pool,
                    setup_skidmarks_buffer,
                    setup_floor_sparks_pool,
                ),
            )
            .add_systems(
                Update,
                (
                    sync_car_transforms_and_animations,
                    update_rain_spray_billboards,
                    update_skidmarks_system,
                    update_glowing_brake_discs,
                    update_floor_sparks,
                ),
            );
    }
}
