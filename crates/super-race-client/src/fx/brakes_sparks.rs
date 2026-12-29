use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use sim_core::NUM_CARS;

use crate::culling::OnViewCullable;
use crate::sim_bridge::SimFrameBridge;

pub const MAX_FLOOR_SPARKS: usize = 400;
pub const BRAKE_DISC_DEADBAND_C: f32 = 15.0;

#[derive(Component)]
pub struct BrakeDiscMarker {
    pub car_id: usize,
    pub last_temp_c: f32,
}

#[derive(Resource)]
pub struct BrakeThermalState {
    pub temps_c: [f32; NUM_CARS],
}

impl Default for BrakeThermalState {
    fn default() -> Self {
        Self {
            temps_c: [320.0; NUM_CARS],
        }
    }
}

/// Maps brake disc temperature (Celsius) to HDR emissive RGB matching Trackmania glow tiers.
pub fn brake_disc_emissive_hdr(temp_c: f32) -> LinearRgba {
    if temp_c < 450.0 {
        LinearRgba::BLACK
    } else if temp_c < 700.0 {
        LinearRgba::rgb(2.5, 0.12, 0.02)
    } else if temp_c < 950.0 {
        LinearRgba::rgb(7.5, 1.40, 0.08)
    } else {
        LinearRgba::rgb(14.0, 6.50, 0.90)
    }
}

pub fn update_glowing_brake_discs(
    time: Res<Time>,
    bridge: Res<SimFrameBridge>,
    mut thermal: ResMut<BrakeThermalState>,
    mut discs: Query<(
        &mut BrakeDiscMarker,
        &MeshMaterial3d<StandardMaterial>,
        Option<&OnViewCullable>,
    )>,
    mut std_mats: ResMut<Assets<StandardMaterial>>,
) {
    let dt = time.delta_secs().clamp(0.0, 0.05);
    for i in 0..NUM_CARS {
        let c = &bridge.curr_frame.cars[i];
        let heating = c.brake * c.speed_mps * 4.8;
        let cooling =
            (thermal.temps_c[i] - bridge.curr_frame.ambient_temp_c) * (0.35 + c.speed_mps * 0.015);
        thermal.temps_c[i] = (thermal.temps_c[i] + (heating - cooling) * dt).clamp(120.0, 1180.0);
    }

    for (mut marker, mat_h, cull_opt) in &mut discs {
        if cull_opt.map(|c| !c.in_view).unwrap_or(false) {
            continue;
        }
        let t = thermal.temps_c[marker.car_id.min(NUM_CARS - 1)];
        if (t - marker.last_temp_c).abs() < BRAKE_DISC_DEADBAND_C {
            continue;
        }
        marker.last_temp_c = t;
        if let Some(mat) = std_mats.get_mut(&mat_h.0) {
            mat.emissive = brake_disc_emissive_hdr(t);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct SparkStreak {
    pos: Vec3,
    vel: Vec3,
    age: f32,
    life: f32,
}

#[derive(Resource)]
pub struct FloorSparksPool {
    streaks: Vec<SparkStreak>,
    write_idx: usize,
    mesh: Option<Handle<Mesh>>,
}

impl Default for FloorSparksPool {
    fn default() -> Self {
        Self {
            streaks: vec![SparkStreak::default(); MAX_FLOOR_SPARKS],
            write_idx: 0,
            mesh: None,
        }
    }
}

pub fn setup_floor_sparks_pool(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    mut pool: ResMut<FloorSparksPool>,
) {
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![[0.0_f32, -1000.0, 0.0]; MAX_FLOOR_SPARKS * 4],
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_NORMAL,
        vec![[0.0_f32, 1.0, 0.0]; MAX_FLOOR_SPARKS * 4],
    );
    let mut indices = Vec::with_capacity(MAX_FLOOR_SPARKS * 6);
    for i in 0..MAX_FLOOR_SPARKS {
        let b = (i * 4) as u32;
        indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    mesh.insert_indices(Indices::U32(indices));
    let mesh_h = meshes.add(mesh);
    let mat_h = mats.add(StandardMaterial {
        base_color: Color::srgb(1.0, 0.72, 0.25),
        emissive: LinearRgba::rgb(18.0, 10.0, 2.5),
        unlit: true,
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

pub fn update_floor_sparks(
    time: Res<Time>,
    bridge: Res<SimFrameBridge>,
    mut pool: ResMut<FloorSparksPool>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let dt = time.delta_secs().clamp(0.0, 0.05);
    let t = time.elapsed_secs();

    for i in 0..NUM_CARS {
        let pose = bridge.interpolated[i];
        let scrape = bridge.curr_frame.crash.impacts[i].floor_scrape_intensity;
        let high_speed_bottom = (pose.speed_mps > 78.0 && (t * 23.0 + i as f32).sin() > 0.72) as u8;
        let emit_n = if scrape > 0.08 {
            (scrape * 4.0).ceil() as usize
        } else if high_speed_bottom == 1 {
            1
        } else {
            0
        };
        for k in 0..emit_n {
            let idx = pool.write_idx;
            pool.write_idx = (pool.write_idx + 1) % MAX_FLOOR_SPARKS;
            let spread = ((t * 97.0 + (i * 13 + k) as f32).sin()) * 1.4;
            let spawn = pose.position + pose.rotation * Vec3::new(spread * 0.25, 0.08, 1.9);
            pool.streaks[idx] = SparkStreak {
                pos: spawn,
                vel: -pose.velocity * 0.22 + Vec3::new(spread, 1.6 + scrape * 2.5, 0.0),
                age: 0.0,
                life: 0.18 + scrape * 0.20,
            };
        }
    }

    let Some(mesh_h) = pool.mesh.clone() else {
        return;
    };
    let Some(mesh) = meshes.get_mut(&mesh_h) else {
        return;
    };

    let mut positions = Vec::with_capacity(MAX_FLOOR_SPARKS * 4);
    for s in &mut pool.streaks {
        if s.life <= 0.0 || s.age >= s.life {
            positions.extend_from_slice(&[[0.0, -1000.0, 0.0]; 4]);
            continue;
        }
        s.age += dt;
        s.pos += s.vel * dt;
        s.vel.y -= 9.81 * dt;
        let tail = s.pos - s.vel.normalize_or_zero() * 0.36;
        let side = Vec3::new(0.0, 0.018, 0.0);
        positions.push((s.pos - side).to_array());
        positions.push((s.pos + side).to_array());
        positions.push((tail + side).to_array());
        positions.push((tail - side).to_array());
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
}
