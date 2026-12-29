use bevy::prelude::*;
use sim_core::{DamageEvent, ModularPartSlot};

use crate::culling::{DebrisRecord, DebrisRecordKind, VisualHistoryStore};
use crate::fx::CarBreakablePart;
use crate::sim_bridge::SimFrameBridge;

pub const ACTIVE_DEBRIS_POOL_MAX: usize = 96;
pub const VISIBLE_RESTING_DEBRIS_MAX: usize = 256;
pub const WHEEL_TETHER_MAX_LEN_M: f32 = 1.05;
pub const CARBON_DRAG_COEFF: f32 = 0.045;
pub const GRAVITY_MPS2: f32 = 9.81;
pub const RESTITUTION_ASPHALT: f32 = 0.28;
pub const RESTITUTION_GRAVEL: f32 = 0.10;
pub const RESTITUTION_BARRIER: f32 = 0.35;

#[derive(Debug, Clone, Copy)]
pub struct ActiveDebrisItem {
    pub active: bool,
    pub hazard_id: u32,
    pub sector_id: u16,
    pub kind: DebrisRecordKind,
    pub slot: u8,
    pub team_id: u8,
    pub pos: Vec3,
    pub vel: Vec3,
    pub rot: Quat,
    pub omega: Vec3,
    pub scale: f32,
    pub rest_timer: f32,
}

impl Default for ActiveDebrisItem {
    fn default() -> Self {
        Self {
            active: false,
            hazard_id: 0,
            sector_id: 0,
            kind: DebrisRecordKind::CarbonShard,
            slot: ModularPartSlot::FrontWingMain.as_u8(),
            team_id: 0,
            pos: Vec3::ZERO,
            vel: Vec3::ZERO,
            rot: Quat::IDENTITY,
            omega: Vec3::ZERO,
            scale: 1.0,
            rest_timer: 0.0,
        }
    }
}

fn sanitize_vec3(v: Vec3) -> Vec3 {
    if v.is_finite() {
        v
    } else {
        Vec3::ZERO
    }
}

fn sanitize_quat(q: Quat) -> Quat {
    if q.is_finite() && q.length_squared() > 1e-6 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Analytical 6-DoF debris integrator step (zero external physics engine).
pub fn step_debris_analytical(
    item: &mut ActiveDebrisItem,
    ground_y: f32,
    on_gravel: bool,
    dt: f32,
) -> bool {
    let g_y = if ground_y.is_finite() { ground_y } else { 0.0 };
    let h = if dt.is_finite() {
        dt.clamp(0.0, 0.05)
    } else {
        0.0
    };
    item.pos = sanitize_vec3(item.pos);
    item.vel = sanitize_vec3(item.vel);
    item.omega = sanitize_vec3(item.omega);
    item.rot = sanitize_quat(item.rot);
    item.scale = if item.scale.is_finite() {
        item.scale.clamp(0.05, 8.0)
    } else {
        1.0
    };
    if !item.rest_timer.is_finite() {
        item.rest_timer = 0.0;
    }

    item.vel.y -= GRAVITY_MPS2 * h;
    let drag = (1.0 - CARBON_DRAG_COEFF * h).max(0.0);
    item.vel *= drag;
    item.pos += item.vel * h;

    let ang_spd = item.omega.length();
    if ang_spd > 0.001 && ang_spd.is_finite() {
        let axis = item.omega / ang_spd;
        item.rot = sanitize_quat(Quat::from_axis_angle(axis, ang_spd * h) * item.rot);
    }

    if item.pos.y < g_y + 0.04 {
        item.pos.y = g_y + 0.04;
        if item.vel.y < 0.0 {
            let e = if on_gravel {
                RESTITUTION_GRAVEL
            } else {
                RESTITUTION_ASPHALT
            };
            item.vel.y = -item.vel.y * e;
            item.vel.x *= if on_gravel { 0.52 } else { 0.78 };
            item.vel.z *= if on_gravel { 0.52 } else { 0.78 };
            item.omega *= 0.65;
        }
    }

    let settled =
        item.vel.length() < 0.15 && item.omega.length() < 0.20 && item.pos.y <= g_y + 0.08;
    if settled {
        item.rest_timer += h;
        if item.rest_timer >= 0.5 {
            item.vel = Vec3::ZERO;
            item.omega = Vec3::ZERO;
            return true;
        }
    } else {
        item.rest_timer = 0.0;
    }
    false
}

/// Off-view fast-forward settlement capped at 45 analytical iterations (`< 0.04 ms`).
pub fn fast_forward_settle(mut item: ActiveDebrisItem, ground_y: f32) -> DebrisRecord {
    let g_y = if ground_y.is_finite() { ground_y } else { 0.0 };
    let dt = 1.0 / 24.0;
    for _ in 0..45 {
        if step_debris_analytical(&mut item, g_y, false, dt) {
            break;
        }
    }
    item.pos = sanitize_vec3(item.pos);
    item.pos.y = g_y + 0.04;
    item.rot = sanitize_quat(item.rot);
    item.scale = if item.scale.is_finite() {
        item.scale.clamp(0.05, 8.0)
    } else {
        1.0
    };
    DebrisRecord {
        hazard_id: item.hazard_id,
        sector_id: item.sector_id,
        kind: item.kind,
        slot: item.slot,
        team_id: item.team_id,
        position: item.pos.to_array(),
        rotation: item.rot.to_array(),
        scale: item.scale,
        cleared: false,
    }
}

/// Position-Based Dynamics (PBD) FIA Zylon wheel tether constraint (2 sub-steps, max 1.05 m).
pub fn solve_wheel_tether_pbd(anchor_world: Vec3, wheel_pos: &mut Vec3, max_length_m: f32) {
    let anchor = sanitize_vec3(anchor_world);
    let max_len = if max_length_m.is_finite() && max_length_m > 0.0 {
        max_length_m
    } else {
        WHEEL_TETHER_MAX_LEN_M
    };
    if !wheel_pos.is_finite() {
        *wheel_pos = anchor + Vec3::new(-0.5, 0.0, 0.0);
        return;
    }
    for _ in 0..2 {
        let delta = *wheel_pos - anchor;
        let dist = delta.length();
        if dist > max_len && dist > 1e-4 {
            *wheel_pos = anchor + (delta / dist) * max_len;
        }
    }
}

#[derive(Resource)]
pub struct ActiveDebrisPool {
    pub items: [ActiveDebrisItem; ACTIVE_DEBRIS_POOL_MAX],
    cursor: usize,
    pub last_event_id: u32,
    pub last_tick: u64,
}

impl Default for ActiveDebrisPool {
    fn default() -> Self {
        Self {
            items: [ActiveDebrisItem::default(); ACTIVE_DEBRIS_POOL_MAX],
            cursor: 0,
            last_event_id: 0,
            last_tick: 0,
        }
    }
}

#[derive(Component)]
pub struct RestingDebrisInstance {
    pub pool_index: usize,
}

#[derive(Component)]
pub struct ActiveDebrisInstance {
    pub pool_index: usize,
}

#[derive(Component)]
pub struct WheelTetherMesh {
    pub car_id: usize,
    pub wheel_index: usize,
}

pub fn setup_debris_and_tether_pools(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
) {
    let shard_mesh = meshes.add(Cuboid::new(0.28, 0.04, 0.16));
    let carbon_mat = mats.add(StandardMaterial {
        base_color: Color::srgb(0.05, 0.052, 0.06),
        metallic: 0.12,
        perceptual_roughness: 0.52,
        ..default()
    });
    let tether_mat = mats.add(StandardMaterial {
        base_color: Color::srgb(0.92, 0.86, 0.14),
        perceptual_roughness: 0.45,
        ..default()
    });
    let tether_mesh = meshes.add(Cylinder::new(0.018, 1.0));

    for i in 0..ACTIVE_DEBRIS_POOL_MAX {
        commands.spawn((
            Mesh3d(shard_mesh.clone()),
            MeshMaterial3d(carbon_mat.clone()),
            Transform::from_xyz(0.0, -500.0, 0.0),
            Visibility::Hidden,
            bevy::pbr::NotShadowCaster,
            ActiveDebrisInstance { pool_index: i },
        ));
    }

    for i in 0..VISIBLE_RESTING_DEBRIS_MAX {
        commands.spawn((
            Mesh3d(shard_mesh.clone()),
            MeshMaterial3d(carbon_mat.clone()),
            Transform::from_xyz(0.0, -500.0, 0.0),
            Visibility::Hidden,
            bevy::pbr::NotShadowCaster,
            RestingDebrisInstance { pool_index: i },
        ));
    }

    // Pre-allocate FIA wheel tether cable visuals (one per car front-left slot; expands automatically).
    for car_id in 0..sim_core::NUM_CARS {
        commands.spawn((
            Mesh3d(tether_mesh.clone()),
            MeshMaterial3d(tether_mat.clone()),
            Transform::from_xyz(0.0, -500.0, 0.0),
            Visibility::Hidden,
            WheelTetherMesh {
                car_id,
                wheel_index: 0,
            },
        ));
    }
}

pub fn ingest_damage_events_two_speed(
    bridge: Res<SimFrameBridge>,
    mut pool: ResMut<ActiveDebrisPool>,
    mut history: ResMut<VisualHistoryStore>,
    mut sfx_ev: EventWriter<super::impact_sfx::ImpactSfxTrigger>,
) {
    // Detect session restart so reused event IDs (starting from 1) are processed cleanly.
    if bridge.curr_frame.tick < pool.last_tick {
        pool.last_event_id = 0;
        for item in &mut pool.items {
            item.active = false;
        }
    }
    pool.last_tick = bridge.curr_frame.tick;

    let evs = bridge.curr_frame.crash.damage_events.as_slice();
    for ev in evs {
        if ev.event_id <= pool.last_event_id {
            continue;
        }
        pool.last_event_id = ev.event_id;
        let in_view = history.is_sector_in_view(ev.sector_id);
        let pos = sanitize_vec3(Vec3::from_array(ev.impact_pos));
        let raw_vel = sanitize_vec3(Vec3::from_array(ev.car_vel));
        let raw_n = sanitize_vec3(Vec3::from_array(ev.impact_normal));
        let base_vel = raw_vel * 0.25 + raw_n * 2.5;
        let ground_y = pos.y - 0.38;
        let energy_j = if ev.impact_energy_j.is_finite() {
            ev.impact_energy_j.max(0.0)
        } else {
            0.0
        };
        let rel_spd = if ev.relative_speed_mps.is_finite() {
            ev.relative_speed_mps.max(0.0)
        } else {
            0.0
        };

        if in_view {
            sfx_ev.send(super::impact_sfx::ImpactSfxTrigger {
                energy_j,
                scrape_intensity: (rel_spd / 25.0).clamp(0.0, 1.0),
            });
        }

        // Spawn main modular part if detached.
        if (ev.flags & DamageEvent::PART_DETACHED) != 0 {
            let item = ActiveDebrisItem {
                active: true,
                hazard_id: ev.event_id,
                sector_id: ev.sector_id,
                kind: DebrisRecordKind::ModularPart,
                slot: ev.slot,
                team_id: ev.team_id,
                pos,
                vel: base_vel + Vec3::new(0.0, 2.2, 0.0),
                rot: Quat::IDENTITY,
                omega: Vec3::new(3.2, 4.1, 2.4),
                scale: 1.8,
                rest_timer: 0.0,
            };
            if in_view {
                let idx = pool.cursor;
                pool.cursor = (pool.cursor + 1) % ACTIVE_DEBRIS_POOL_MAX;
                pool.items[idx] = item;
            } else {
                history
                    .resting_debris
                    .push(fast_forward_settle(item, ground_y));
            }
        }

        // Spawn sharp carbon shards.
        let shard_n = ev.spawn_shard_count.min(8) as usize;
        for k in 0..shard_n {
            let ang = (k as f32) * 1.15;
            let spread = Vec3::new(ang.cos() * 2.4, 1.8 + (k % 3) as f32 * 0.6, ang.sin() * 2.4);
            let item = ActiveDebrisItem {
                active: true,
                hazard_id: ev.event_id,
                sector_id: ev.sector_id,
                kind: DebrisRecordKind::CarbonShard,
                slot: ev.slot,
                team_id: ev.team_id,
                pos,
                vel: base_vel + spread,
                rot: Quat::from_rotation_y(ang),
                omega: Vec3::new(6.0, 4.5, 5.2),
                scale: 0.75,
                rest_timer: 0.0,
            };
            if in_view {
                let idx = pool.cursor;
                pool.cursor = (pool.cursor + 1) % ACTIVE_DEBRIS_POOL_MAX;
                pool.items[idx] = item;
            } else {
                history
                    .resting_debris
                    .push(fast_forward_settle(item, ground_y));
            }
        }
    }

    // Mark hazards cleared by marshals so resting debris disappears without altering pit repairs.
    for h in bridge.curr_frame.crash.hazards.as_slice() {
        if (h.flags & sim_core::TrackHazard::CLEARED_THIS_TICK) != 0 {
            history.resting_debris.mark_hazard_cleared(h.id);
        }
    }
}

pub fn step_active_debris_pool(
    time: Res<Time>,
    bridge: Res<SimFrameBridge>,
    mut pool: ResMut<ActiveDebrisPool>,
    mut history: ResMut<VisualHistoryStore>,
    mut meshes_q: Query<(&ActiveDebrisInstance, &mut Transform, &mut Visibility)>,
) {
    let dt = time.delta_secs().clamp(0.0, 0.05);
    for item in &mut pool.items {
        if !item.active {
            continue;
        }
        let sector_s = (item.sector_id as f32) * 200.0;
        let ground_y = if sector_s.is_finite() && sector_s <= bridge.track.total_length + 200.0 {
            bridge.track.sample_at_s(sector_s).elevation
        } else {
            0.0
        };
        if step_debris_analytical(item, ground_y, false, dt) {
            item.active = false;
            history.resting_debris.push(DebrisRecord {
                hazard_id: item.hazard_id,
                sector_id: item.sector_id,
                kind: item.kind,
                slot: item.slot,
                team_id: item.team_id,
                position: item.pos.to_array(),
                rotation: item.rot.to_array(),
                scale: item.scale,
                cleared: false,
            });
        }
    }

    for (inst, mut tf, mut vis) in &mut meshes_q {
        let item = &pool.items[inst.pool_index];
        if item.active {
            tf.translation = item.pos;
            tf.rotation = item.rot;
            tf.scale = Vec3::splat(item.scale);
            *vis = Visibility::Visible;
        } else {
            *vis = Visibility::Hidden;
        }
    }
}

/// Materializes resting debris records in visible sectors (prioritizing ModularPart over CarbonShard).
pub fn sync_on_view_debris(
    history: Res<VisualHistoryStore>,
    mut rest_q: Query<(&RestingDebrisInstance, &mut Transform, &mut Visibility)>,
) {
    let mut visible_slots: Vec<&DebrisRecord> = history
        .resting_debris
        .iter_active()
        .filter(|r| history.is_sector_in_view(r.sector_id))
        .collect();
    // Prioritize large ModularPart meshes before small CarbonShards.
    visible_slots.sort_by_key(|r| match r.kind {
        DebrisRecordKind::ModularPart => 0_u8,
        DebrisRecordKind::CarbonShard => 1_u8,
    });

    for (inst, mut tf, mut vis) in &mut rest_q {
        if let Some(rec) = visible_slots.get(inst.pool_index) {
            tf.translation = Vec3::from_array(rec.position);
            tf.rotation = Quat::from_array(rec.rotation);
            tf.scale = Vec3::splat(rec.scale);
            *vis = Visibility::Visible;
        } else {
            *vis = Visibility::Hidden;
        }
    }
}

pub fn sync_breakable_parts_and_tethers(
    bridge: Res<SimFrameBridge>,
    mut parts_q: Query<(&CarBreakablePart, &mut Visibility)>,
    mut tether_q: Query<
        (&WheelTetherMesh, &mut Transform, &mut Visibility),
        Without<CarBreakablePart>,
    >,
) {
    for (part, mut vis) in &mut parts_q {
        let mask = bridge.curr_frame.crash.impacts[part.car_id].detached_parts_mask;
        let detached = (mask & (1_u16 << part.slot)) != 0;
        let target = if detached {
            Visibility::Hidden
        } else {
            Visibility::Visible
        };
        if *vis != target {
            *vis = target;
        }
    }

    for (tether, mut tf, mut vis) in &mut tether_q {
        let imp = &bridge.curr_frame.crash.impacts[tether.car_id];
        if (imp.tethered_wheels_mask & (1 << tether.wheel_index)) == 0 {
            *vis = Visibility::Hidden;
            continue;
        }
        let pose = bridge.interpolated[tether.car_id];
        let anchor_world =
            sanitize_vec3(pose.position + pose.rotation * Vec3::new(-0.35, 0.36, -1.56));
        let mut wheel_world =
            sanitize_vec3(pose.position + pose.rotation * Vec3::new(-1.35, 0.25, -1.85));
        solve_wheel_tether_pbd(anchor_world, &mut wheel_world, WHEEL_TETHER_MAX_LEN_M);
        let mid = 0.5 * (anchor_world + wheel_world);
        let diff = sanitize_vec3(wheel_world - anchor_world);
        let raw_len = diff.length();
        let len = if raw_len.is_finite() {
            raw_len.max(0.05)
        } else {
            0.05
        };
        let dir = if raw_len.is_finite() && raw_len > 1e-4 {
            diff / raw_len
        } else {
            Vec3::Y
        };
        tf.translation = sanitize_vec3(mid);
        tf.rotation = sanitize_quat(Quat::from_rotation_arc(Vec3::Y, dir));
        tf.scale = Vec3::new(1.0, len, 1.0);
        *vis = Visibility::Visible;
    }
}
