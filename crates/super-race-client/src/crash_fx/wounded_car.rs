use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use sim_core::{ImpactSurface, NUM_CARS};

use crate::culling::OnViewCullable;
use crate::fx::CarVisualRoot;
use crate::settings::MainRaceCamera;
use crate::sim_bridge::SimFrameBridge;

pub const MAX_SMOKE_PUFFS: usize = 320;

#[derive(Component)]
pub struct CarChassisMorphMarker {
    pub car_id: usize,
}

#[derive(Component)]
pub struct TecproBlockVisual {
    pub sector_id: u16,
    pub base_pos: Vec3,
    pub inward_normal: Vec3,
    pub compression_m: f32,
}

#[derive(Clone, Copy, Default)]
struct SmokePuff {
    pos: Vec3,
    vel: Vec3,
    age: f32,
    life: f32,
    size: f32,
    is_oil: bool,
}

#[derive(Resource)]
pub struct SmokePlumePool {
    puffs: Vec<SmokePuff>,
    write_idx: usize,
    mesh: Option<Handle<Mesh>>,
}

impl Default for SmokePlumePool {
    fn default() -> Self {
        Self {
            puffs: vec![SmokePuff::default(); MAX_SMOKE_PUFFS],
            write_idx: 0,
            mesh: None,
        }
    }
}

pub fn setup_wounded_car_pools(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    mut pool: ResMut<SmokePlumePool>,
) {
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![[0.0_f32, -1000.0, 0.0]; MAX_SMOKE_PUFFS * 4],
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_NORMAL,
        vec![[0.0_f32, 1.0, 0.0]; MAX_SMOKE_PUFFS * 4],
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_COLOR,
        vec![[0.9_f32, 0.9, 0.95, 0.0]; MAX_SMOKE_PUFFS * 4],
    );
    let mut indices = Vec::with_capacity(MAX_SMOKE_PUFFS * 6);
    for i in 0..MAX_SMOKE_PUFFS {
        let b = (i * 4) as u32;
        indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    mesh.insert_indices(Indices::U32(indices));
    let mesh_h = meshes.add(mesh);
    let mat_h = mats.add(StandardMaterial {
        base_color: Color::WHITE,
        unlit: true,
        alpha_mode: AlphaMode::Blend,
        cull_mode: None,
        ..default()
    });
    pool.mesh = Some(mesh_h.clone());
    commands.spawn((
        Mesh3d(mesh_h),
        MeshMaterial3d(mat_h),
        Transform::IDENTITY,
        bevy::pbr::NotShadowCaster,
    ));
}

#[allow(clippy::too_many_arguments)]
pub fn apply_wounded_car_visuals(
    time: Res<Time>,
    bridge: Res<SimFrameBridge>,
    mut pool: ResMut<SmokePlumePool>,
    mut meshes: ResMut<Assets<Mesh>>,
    cam_q: Query<&GlobalTransform, With<MainRaceCamera>>,
    car_cull_q: Query<(&CarVisualRoot, &OnViewCullable)>,
    mut morph_q: Query<(&CarChassisMorphMarker, &mut MorphWeights)>,
    mut tecpro_q: Query<(&mut TecproBlockVisual, &mut Transform)>,
) {
    let dt = time.delta_secs().clamp(0.0, 0.05);
    let mut car_in_view = [true; NUM_CARS];
    for (root, cull) in &car_cull_q {
        if root.car_id < NUM_CARS {
            car_in_view[root.car_id] = cull.in_view;
        }
    }

    // Apply deformation blendshapes `[nose_crush, sidepod_l, sidepod_r, rear_wing_crack]`.
    for (marker, mut mw) in &mut morph_q {
        if marker.car_id >= NUM_CARS || !car_in_view[marker.car_id] {
            continue;
        }
        let bs = bridge.curr_frame.crash.impacts[marker.car_id].blendshapes;
        let weights = mw.weights_mut();
        for (dst, src) in weights.iter_mut().zip(bs.iter()) {
            *dst = src.clamp(0.0, 1.0);
        }
    }

    // Apply Tecpro barrier compression shifts on matching damage events.
    for ev in bridge.curr_frame.crash.damage_events.as_slice() {
        if ev.surface != ImpactSurface::TecproBarrier || ev.tecpro_compression_m <= 0.001 {
            continue;
        }
        let ev_pos = Vec3::from_array(ev.impact_pos);
        for (mut block, mut tf) in &mut tecpro_q {
            if block.sector_id == ev.sector_id && block.base_pos.distance(ev_pos) < 12.0 {
                block.compression_m = block.compression_m.max(ev.tecpro_compression_m);
                tf.translation = block.base_pos - block.inward_normal * block.compression_m;
            }
        }
    }

    // Emit white coolant steam and dark oil smoke from wounded in-view cars.
    for i in 0..NUM_CARS {
        if !car_in_view[i] {
            continue;
        }
        let imp = &bridge.curr_frame.crash.impacts[i];
        let pose = bridge.interpolated[i];
        if imp.coolant_smoke_intensity > 0.08 {
            let idx = pool.write_idx;
            pool.write_idx = (pool.write_idx + 1) % MAX_SMOKE_PUFFS;
            pool.puffs[idx] = SmokePuff {
                pos: pose.position + pose.rotation * Vec3::new(0.0, 0.55, 0.45),
                vel: -pose.velocity * 0.10 + Vec3::new(0.0, 1.6, 0.0),
                age: 0.0,
                life: 0.85,
                size: 0.42 + imp.coolant_smoke_intensity * 0.45,
                is_oil: false,
            };
        }
        if imp.oil_smoke_intensity > 0.08 {
            let idx = pool.write_idx;
            pool.write_idx = (pool.write_idx + 1) % MAX_SMOKE_PUFFS;
            pool.puffs[idx] = SmokePuff {
                pos: pose.position + pose.rotation * Vec3::new(0.0, 0.48, 1.35),
                vel: -pose.velocity * 0.08 + Vec3::new(0.0, 1.25, 0.0),
                age: 0.0,
                life: 1.05,
                size: 0.48 + imp.oil_smoke_intensity * 0.55,
                is_oil: true,
            };
        }
    }

    let Ok(cam_tf) = cam_q.get_single() else {
        return;
    };
    let cam_right = cam_tf.right().as_vec3();
    let cam_up = cam_tf.up().as_vec3();
    let Some(mesh_h) = pool.mesh.clone() else {
        return;
    };
    let Some(mesh) = meshes.get_mut(&mesh_h) else {
        return;
    };

    let mut positions = Vec::with_capacity(MAX_SMOKE_PUFFS * 4);
    let mut colors = Vec::with_capacity(MAX_SMOKE_PUFFS * 4);
    for p in &mut pool.puffs {
        if p.life <= 0.0 || p.age >= p.life {
            positions.extend_from_slice(&[[0.0, -1000.0, 0.0]; 4]);
            colors.extend_from_slice(&[[1.0, 1.0, 1.0, 0.0]; 4]);
            continue;
        }
        p.age += dt;
        p.pos += p.vel * dt;
        let t = (p.age / p.life).clamp(0.0, 1.0);
        let alpha = (1.0 - t) * 0.48;
        let s = p.size * (0.65 + t * 1.45);
        let r = cam_right * s;
        let u = cam_up * s;
        positions.push((p.pos - r - u).to_array());
        positions.push((p.pos + r - u).to_array());
        positions.push((p.pos + r + u).to_array());
        positions.push((p.pos - r + u).to_array());
        let rgba = if p.is_oil {
            [0.10, 0.10, 0.12, alpha]
        } else {
            [0.92, 0.95, 0.98, alpha]
        };
        colors.extend_from_slice(&[rgba; 4]);
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
}
