use bevy::math::Affine3A;
use bevy::prelude::*;
use bevy::render::primitives::{Aabb, Frustum};

use crate::settings::{MainRaceCamera, UserSettingsResource};

use super::history::{OnViewCullable, VisualHistoryStore};

pub fn update_on_view_visibility(
    settings: Res<UserSettingsResource>,
    mut history: ResMut<VisualHistoryStore>,
    cam_q: Query<(&GlobalTransform, &Frustum), With<MainRaceCamera>>,
    mut cullables: Query<(&GlobalTransform, &mut OnViewCullable, &mut Visibility)>,
) {
    let Ok((cam_tf, frustum)) = cam_q.get_single() else {
        return;
    };
    let cam_pos = cam_tf.translation();
    let base_dist = settings.settings.graphics.draw_distance.base_distance_m();

    // Step 1: update 200 m track sector chunk visibility from camera frustum + draw distance.
    for chunk in history.sector_index.values_mut() {
        let center = chunk.center();
        let dist = center.distance(cam_pos);
        let max_d = base_dist + chunk.half_extents().length();
        if dist > max_d {
            chunk.in_view = false;
            continue;
        }
        let aabb = Aabb::from_min_max(chunk.aabb_min, chunk.aabb_max);
        chunk.in_view = frustum.intersects_obb(&aabb, &Affine3A::IDENTITY, true, true);
    }

    // Step 2: suspend CPU + GPU submission for off-view entities while keeping meshes resident in VRAM.
    for (gtf, mut cull, mut vis) in &mut cullables {
        let max_d = base_dist * cull.max_distance_scale;
        let pos = gtf.translation();
        let dist_ok = pos.distance_squared(cam_pos) <= max_d * max_d;
        let sector_ok = history
            .sector_index
            .get(&cull.sector_id)
            .map(|c| c.in_view)
            .unwrap_or(true);
        let in_view = dist_ok && sector_ok;
        cull.in_view = in_view;
        let target_vis = if in_view {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if *vis != target_vis {
            *vis = target_vis;
        }
    }
}
