use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use sim_core::NUM_CARS;

use crate::culling::OnViewCullable;
use crate::settings::MainRaceCamera;
use crate::sim_bridge::SimFrameBridge;

pub const MAX_RAIN_SPRAY_QUADS: usize = 1_600;
pub const CAMERA_PROXIMITY_FADE_M: f32 = 2.8;

#[derive(Clone, Copy, Default)]
struct SprayParticle {
    pos: Vec3,
    vel: Vec3,
    age: f32,
    life: f32,
    size: f32,
}

#[derive(Resource)]
pub struct RainSprayPool {
    particles: Vec<SprayParticle>,
    write_idx: usize,
    mesh_handle: Option<Handle<Mesh>>,
}

impl Default for RainSprayPool {
    fn default() -> Self {
        Self {
            particles: vec![SprayParticle::default(); MAX_RAIN_SPRAY_QUADS],
            write_idx: 0,
            mesh_handle: None,
        }
    }
}

pub fn setup_rain_spray_pool(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    mut pool: ResMut<RainSprayPool>,
) {
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    let vert_count = MAX_RAIN_SPRAY_QUADS * 4;
    let idx_count = MAX_RAIN_SPRAY_QUADS * 6;
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![[0.0_f32, -1000.0, 0.0]; vert_count],
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_NORMAL,
        vec![[0.0_f32, 1.0, 0.0]; vert_count],
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_COLOR,
        vec![[1.0_f32, 1.0, 1.0, 0.0]; vert_count],
    );
    let mut indices = Vec::with_capacity(idx_count);
    for q in 0..MAX_RAIN_SPRAY_QUADS {
        let base = (q * 4) as u32;
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    mesh.insert_indices(Indices::U32(indices));
    let mesh_h = meshes.add(mesh);
    let mat_h = mats.add(StandardMaterial {
        base_color: Color::srgba(0.84, 0.90, 0.96, 0.50),
        unlit: true,
        alpha_mode: AlphaMode::Blend,
        cull_mode: None,
        ..default()
    });
    pool.mesh_handle = Some(mesh_h.clone());
    commands.spawn((
        Mesh3d(mesh_h),
        MeshMaterial3d(mat_h),
        Transform::IDENTITY,
        bevy::pbr::NotShadowCaster,
    ));
}

pub fn update_rain_spray_billboards(
    time: Res<Time>,
    bridge: Res<SimFrameBridge>,
    mut pool: ResMut<RainSprayPool>,
    mut meshes: ResMut<Assets<Mesh>>,
    cam_q: Query<&GlobalTransform, With<MainRaceCamera>>,
    car_cull_q: Query<(&crate::fx::CarVisualRoot, &OnViewCullable)>,
) {
    let wetness = bridge.curr_frame.weather.track_wetness;
    let dt = time.delta_secs().clamp(0.0, 0.05);
    let Ok(cam_tf) = cam_q.get_single() else {
        return;
    };
    let cam_pos = cam_tf.translation();
    let cam_right = cam_tf.right().as_vec3();
    let cam_up = cam_tf.up().as_vec3();

    let mut car_in_view = [true; NUM_CARS];
    for (root, cull) in &car_cull_q {
        if root.car_id < NUM_CARS {
            car_in_view[root.car_id] = cull.in_view;
        }
    }

    if wetness > 0.10 {
        for i in 0..NUM_CARS {
            if !car_in_view[i] {
                continue;
            }
            let pose = bridge.interpolated[i];
            if pose.speed_mps < 12.0 {
                continue;
            }
            // Emit rooster tail + left/right wheel wake quads.
            let emitters = [
                Vec3::new(0.0, 0.25, 2.35),
                Vec3::new(-0.88, 0.22, 1.85),
                Vec3::new(0.88, 0.22, 1.85),
            ];
            let count = if wetness > 0.55 { 3 } else { 1 };
            for emitter in emitters.iter().take(count) {
                let idx = pool.write_idx;
                pool.write_idx = (pool.write_idx + 1) % MAX_RAIN_SPRAY_QUADS;
                let world_spawn = pose.position + pose.rotation * *emitter;
                pool.particles[idx] = SprayParticle {
                    pos: world_spawn,
                    vel: -pose.velocity * 0.15 + Vec3::new(0.0, 1.8 + wetness * 2.2, 0.0),
                    age: 0.0,
                    life: 0.42 + wetness * 0.25,
                    size: (0.45 + (pose.speed_mps / 95.0) * 0.95) * (0.65 + wetness * 0.55),
                };
            }
        }
    }

    let Some(mesh_h) = pool.mesh_handle.clone() else {
        return;
    };
    let Some(mesh) = meshes.get_mut(&mesh_h) else {
        return;
    };

    let mut positions = Vec::with_capacity(MAX_RAIN_SPRAY_QUADS * 4);
    let mut colors = Vec::with_capacity(MAX_RAIN_SPRAY_QUADS * 4);

    for p in &mut pool.particles {
        if p.life <= 0.0 || p.age >= p.life {
            positions.extend_from_slice(&[[0.0, -1000.0, 0.0]; 4]);
            colors.extend_from_slice(&[[1.0, 1.0, 1.0, 0.0]; 4]);
            continue;
        }
        p.age += dt;
        p.pos += p.vel * dt;
        p.vel.y -= 4.2 * dt;
        let t = (p.age / p.life).clamp(0.0, 1.0);
        // Camera Proximity Fade: smoothly fades out linearly below 2.8 m.
        let cam_dist = p.pos.distance(cam_pos);
        let proximity_fade = (cam_dist / CAMERA_PROXIMITY_FADE_M).clamp(0.0, 1.0);
        let alpha = (1.0 - t) * 0.42 * wetness.clamp(0.0, 1.0) * proximity_fade;
        let s = p.size * (0.7 + t * 0.9);
        let r = cam_right * s;
        let u = cam_up * s;
        let c = p.pos;
        positions.push((c - r - u).to_array());
        positions.push((c + r - u).to_array());
        positions.push((c + r + u).to_array());
        positions.push((c - r + u).to_array());
        colors.extend_from_slice(&[[0.85, 0.90, 0.96, alpha]; 4]);
    }

    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
}
