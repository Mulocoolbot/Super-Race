use bevy::prelude::*;
use sim_core::BiomeId;

use crate::culling::{CullCategory, OnViewCullable};
use crate::sim_bridge::SimFrameBridge;

#[derive(Component)]
pub struct BiomePropInstance;

#[derive(Resource, Default)]
pub struct BiomePropsState {
    pub spawned_slug: String,
    pub spawned_count: usize,
}

/// Materializes lightweight biome props & floodlights around the active track with OnViewCullable.
pub fn sync_biome_props_for_track(
    mut commands: Commands,
    bridge: Res<SimFrameBridge>,
    mut state: ResMut<BiomePropsState>,
    existing: Query<Entity, With<BiomePropInstance>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
) {
    if state.spawned_slug == bridge.active_track_slug {
        return;
    }
    for e in &existing {
        commands.entity(e).despawn_recursive();
    }
    state.spawned_slug = bridge.active_track_slug.clone();
    state.spawned_count = 0;

    let env = &bridge.track.environment;
    let color = match env.biome_id {
        BiomeId::EuropeanParkland => Color::srgb(0.14, 0.34, 0.12),
        BiomeId::AlpineElevation => Color::srgb(0.10, 0.26, 0.16),
        BiomeId::UrbanStreet => Color::srgb(0.32, 0.34, 0.38),
        BiomeId::DesertNight => Color::srgb(0.56, 0.44, 0.28),
        BiomeId::TropicalNight => Color::srgb(0.12, 0.32, 0.22),
        BiomeId::ModernStadium => Color::srgb(0.28, 0.32, 0.36),
    };
    let prop_mesh = meshes.add(Cuboid::new(2.2, 6.5, 2.2));
    let prop_mat = mats.add(StandardMaterial {
        base_color: color,
        perceptual_roughness: 0.85,
        ..default()
    });
    let flood_mesh = meshes.add(Cylinder::new(0.35, 14.0));
    let flood_mat = mats.add(StandardMaterial {
        base_color: Color::srgb(0.85, 0.88, 0.94),
        emissive: LinearRgba::rgb(3.2, 3.0, 2.6),
        ..default()
    });

    let total_len = bridge.track.total_length;
    let count = ((total_len / 260.0).round() as usize).clamp(12, 28);
    for i in 0..count {
        let s = (i as f32 + 0.5) * (total_len / count as f32);
        let smp = bridge.track.sample_at_s(s);
        let side = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
        let off = if side > 0.0 {
            smp.barrier_right
        } else {
            smp.barrier_left
        } + 8.0;
        let wx = smp.pos[0] + smp.normal[0] * side * off;
        let wz = -(smp.pos[1] + smp.normal[1] * side * off);
        let sec_id = (s / 200.0).floor().max(0.0) as u16;
        let use_flood = env.floodlights_enabled && i % 2 == 0;

        commands.spawn((
            Mesh3d(if use_flood {
                flood_mesh.clone()
            } else {
                prop_mesh.clone()
            }),
            MeshMaterial3d(if use_flood {
                flood_mat.clone()
            } else {
                prop_mat.clone()
            }),
            Transform::from_xyz(wx, smp.elevation + if use_flood { 7.0 } else { 3.25 }, wz),
            OnViewCullable::new(CullCategory::PropsDebrisCrowd, sec_id),
            BiomePropInstance,
        ));
        state.spawned_count += 1;
    }
}
