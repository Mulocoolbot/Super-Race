use bevy::prelude::*;
use sim_core::{MarshalState, MAX_ACTIVE_MARSHALS, NO_SLOT};

use crate::culling::VisualHistoryStore;
use crate::sim_bridge::SimFrameBridge;

#[derive(Component)]
pub struct MarshalRigVisual {
    pub slot_index: usize,
}

#[derive(Component)]
pub struct MarshalCarryProp {
    pub slot_index: usize,
}

pub fn setup_marshal_rig_pool(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
) {
    let vest_mat = mats.add(StandardMaterial {
        base_color: Color::srgb(0.98, 0.30, 0.02),
        perceptual_roughness: 0.60,
        ..default()
    });
    let carry_mat = mats.add(StandardMaterial {
        base_color: Color::srgb(0.06, 0.065, 0.075),
        perceptual_roughness: 0.50,
        ..default()
    });
    let body_mesh = meshes.add(Capsule3d::new(0.24, 1.15));
    let carry_mesh = meshes.add(Cuboid::new(0.55, 0.10, 0.28));

    for slot_index in 0..MAX_ACTIVE_MARSHALS {
        commands
            .spawn((
                Mesh3d(body_mesh.clone()),
                MeshMaterial3d(vest_mat.clone()),
                Transform::from_xyz(0.0, -500.0, 0.0),
                Visibility::Hidden,
                MarshalRigVisual { slot_index },
            ))
            .with_children(|p| {
                p.spawn((
                    Mesh3d(carry_mesh.clone()),
                    MeshMaterial3d(carry_mat.clone()),
                    Transform::from_xyz(0.32, 0.25, -0.25),
                    Visibility::Hidden,
                    MarshalCarryProp { slot_index },
                ));
            });
    }
}

pub fn update_on_view_marshals(
    bridge: Res<SimFrameBridge>,
    history: Res<VisualHistoryStore>,
    mut rig_q: Query<(&MarshalRigVisual, &mut Transform, &mut Visibility)>,
    mut carry_q: Query<(&MarshalCarryProp, &mut Visibility), Without<MarshalRigVisual>>,
) {
    let marshals = bridge.curr_frame.crash.marshals.as_slice();
    for (visual, mut tf, mut vis) in &mut rig_q {
        let Some(task) = marshals.get(visual.slot_index) else {
            *vis = Visibility::Hidden;
            continue;
        };
        if task.state == MarshalState::IdleAtPost || !history.is_sector_in_view(task.sector_id) {
            *vis = Visibility::Hidden;
            continue;
        }
        let bob = match task.state {
            MarshalState::EnteringTrack | MarshalState::ExitingTrack => {
                (bridge.curr_frame.race_time_sec as f32 * 14.0).sin().abs() * 0.12
            }
            MarshalState::ClearingHazard => {
                (task.action_progress * std::f32::consts::TAU).sin() * 0.08
            }
            _ => 0.0,
        };
        let pos = Vec3::from_array(task.world_pos);
        tf.translation = Vec3::new(pos.x, pos.y + 0.85 + bob, pos.z);
        tf.rotation = Quat::from_rotation_y(task.facing_yaw_rad);
        *vis = Visibility::Visible;
    }

    for (carry, mut vis) in &mut carry_q {
        let visible = marshals
            .get(carry.slot_index)
            .map(|t| {
                t.state != MarshalState::IdleAtPost
                    && t.carrying_slot != NO_SLOT
                    && history.is_sector_in_view(t.sector_id)
            })
            .unwrap_or(false);
        *vis = if visible {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }
}
