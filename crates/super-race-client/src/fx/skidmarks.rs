use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use sim_core::NUM_CARS;

use crate::culling::{
    SkidmarkSegment, VisualHistoryStore, SKIDMARK_MAX_SEGMENTS, SKIDMARK_Y_OFFSET_M,
};
use crate::sim_bridge::SimFrameBridge;

#[derive(Resource)]
pub struct SkidmarkMeshHandle {
    pub mesh: Handle<Mesh>,
    pub prev_wheel_pos: [[Vec3; 2]; NUM_CARS],
    pub initialized: bool,
}

pub fn setup_skidmarks_buffer(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
) {
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![[0.0_f32, -1000.0, 0.0]; SKIDMARK_MAX_SEGMENTS * 4],
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_NORMAL,
        vec![[0.0_f32, 1.0, 0.0]; SKIDMARK_MAX_SEGMENTS * 4],
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_COLOR,
        vec![[0.0_f32, 0.0, 0.0, 0.0]; SKIDMARK_MAX_SEGMENTS * 4],
    );
    let mut indices = Vec::with_capacity(SKIDMARK_MAX_SEGMENTS * 6);
    for i in 0..SKIDMARK_MAX_SEGMENTS {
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
    commands.insert_resource(SkidmarkMeshHandle {
        mesh: mesh_h.clone(),
        prev_wheel_pos: [[Vec3::ZERO; 2]; NUM_CARS],
        initialized: false,
    });
    commands.spawn((
        Mesh3d(mesh_h),
        MeshMaterial3d(mat_h),
        Transform::IDENTITY,
        bevy::pbr::NotShadowCaster,
    ));
}

pub fn update_skidmarks_system(
    bridge: Res<SimFrameBridge>,
    mut history: ResMut<VisualHistoryStore>,
    mut skid_res: ResMut<SkidmarkMeshHandle>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let wetness = bridge.curr_frame.weather.track_wetness;
    let is_wet_clear = wetness > 0.35;

    for i in 0..NUM_CARS {
        let c = &bridge.curr_frame.cars[i];
        let pose = bridge.interpolated[i];
        let wl = pose.position + pose.rotation * Vec3::new(-0.88, SKIDMARK_Y_OFFSET_M, 1.62);
        let wr = pose.position + pose.rotation * Vec3::new(0.88, SKIDMARK_Y_OFFSET_M, 1.62);
        if !skid_res.initialized {
            skid_res.prev_wheel_pos[i] = [wl, wr];
            continue;
        }
        let intensity = (c.slip_angle_rad.abs() * 2.5 + c.brake * 0.65).clamp(0.0, 1.0);
        if intensity > 0.32 && pose.speed_mps > 8.0 {
            for (side, curr) in [wl, wr].into_iter().enumerate() {
                let prev = skid_res.prev_wheel_pos[i][side];
                let d = prev.distance(curr);
                if d > 0.45 && d < 12.0 {
                    history.skidmarks.push(SkidmarkSegment {
                        p0: prev.to_array(),
                        p1: curr.to_array(),
                        width: 0.36,
                        intensity: (intensity * 0.72).clamp(0.15, 0.72),
                        is_wet_clear,
                    });
                }
            }
        }
        skid_res.prev_wheel_pos[i] = [wl, wr];
    }
    skid_res.initialized = true;

    if !history.skidmarks.dirty {
        return;
    }
    history.skidmarks.dirty = false;
    let Some(mesh) = meshes.get_mut(&skid_res.mesh) else {
        return;
    };

    let mut positions = Vec::with_capacity(SKIDMARK_MAX_SEGMENTS * 4);
    let mut colors = Vec::with_capacity(SKIDMARK_MAX_SEGMENTS * 4);
    for seg in history.skidmarks.items.iter() {
        if seg.intensity <= 0.001 {
            positions.extend_from_slice(&[[0.0, -1000.0, 0.0]; 4]);
            colors.extend_from_slice(&[[0.0, 0.0, 0.0, 0.0]; 4]);
            continue;
        }
        let p0 = Vec3::from_array(seg.p0);
        let p1 = Vec3::from_array(seg.p1);
        let dir = (p1 - p0).normalize_or_zero();
        let right = Vec3::new(-dir.z, 0.0, dir.x) * (seg.width * 0.5);
        positions.push((p0 - right).to_array());
        positions.push((p0 + right).to_array());
        positions.push((p1 + right).to_array());
        positions.push((p1 - right).to_array());
        let rgba = if seg.is_wet_clear {
            // Wet water-displaced clearing line appears slightly lighter/glossy on drenched asphalt.
            [0.42, 0.46, 0.52, seg.intensity * 0.45]
        } else {
            [0.03, 0.03, 0.035, seg.intensity]
        };
        colors.extend_from_slice(&[rgba; 4]);
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
}
