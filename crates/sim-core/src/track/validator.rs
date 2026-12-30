use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::track::calendar::{
    load_calendar_from_path, NUM_CALENDAR_ROUNDS, OFFICIAL_CALENDAR_SLUGS,
};
use crate::track::loader::load_track_from_path;
use crate::track::spline::{BarrierKind, Track, TrackData};
use crate::track::surface::TrackSide;
use crate::{NUM_CARS, NUM_TEAMS};

pub const MIN_VALID_LAP_LENGTH_M: f32 = 2500.0;
pub const MAX_VALID_LAP_LENGTH_M: f32 = 8000.0;
pub const MIN_VALID_ALTITUDE_M: f32 = 0.0;
pub const MAX_VALID_ALTITUDE_M: f32 = 3500.0;
pub const MIN_V2_CONTROL_NODES: usize = 24;

/// Runs all 7 mandatory Sprint 4 integrity checks against `assets/calendar.json`,
/// all 24 `assets/tracks/<slug>.json`, and locale parity for `gp_name_key`/`name_key`.
pub struct TrackValidator;

impl TrackValidator {
    pub fn validate_all_assets(assets_root: &Path) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();

        // Check #1: Calendar integrity (24 unique entries) & existence of all 24 JSON files.
        let cal_path = assets_root.join("calendar.json");
        let calendar = match load_calendar_from_path(&cal_path) {
            Ok(c) => c,
            Err(e) => {
                errors.push(format!("[Check 1] calendar.json invalid: {e}"));
                return Err(errors);
            }
        };

        let mut seen_slugs = BTreeSet::new();
        for round in &calendar.rounds {
            if !seen_slugs.insert(round.slug.clone()) {
                errors.push(format!("[Check 1] duplicate slug '{}'", round.slug));
            }
            let track_path = assets_root.join(&round.track_file);
            if !track_path.is_file() {
                errors.push(format!(
                    "[Check 1] missing track file for round {}: {}",
                    round.round,
                    track_path.display()
                ));
            }
        }
        if seen_slugs.len() != NUM_CALENDAR_ROUNDS {
            errors.push(format!(
                "[Check 1] expected {NUM_CALENDAR_ROUNDS} unique slugs, got {}",
                seen_slugs.len()
            ));
        }
        for slug in OFFICIAL_CALENDAR_SLUGS {
            if !seen_slugs.contains(slug) {
                errors.push(format!("[Check 1] missing required slug '{slug}'"));
            }
        }

        // Load locale keys once for Check #7.
        let id_keys = load_flat_locale_keys(&assets_root.join("locales/id.json"));
        let en_keys = load_flat_locale_keys(&assets_root.join("locales/en.json"));
        if id_keys.is_err() {
            errors.push("[Check 7] failed to parse assets/locales/id.json".to_string());
        }
        if en_keys.is_err() {
            errors.push("[Check 7] failed to parse assets/locales/en.json".to_string());
        }
        let id_set = id_keys.unwrap_or_default();
        let en_set = en_keys.unwrap_or_default();

        for round in &calendar.rounds {
            // Check #7 for calendar gp_name_key
            if !id_set.contains(&round.gp_name_key) {
                errors.push(format!(
                    "[Check 7] id.json missing gp_name_key '{}'",
                    round.gp_name_key
                ));
            }
            if !en_set.contains(&round.gp_name_key) {
                errors.push(format!(
                    "[Check 7] en.json missing gp_name_key '{}'",
                    round.gp_name_key
                ));
            }

            let track_path = assets_root.join(&round.track_file);
            if !track_path.is_file() {
                continue;
            }
            let raw = match fs::read_to_string(&track_path) {
                Ok(s) => s,
                Err(e) => {
                    errors.push(format!(
                        "[Check 1] read error {}: {e}",
                        track_path.display()
                    ));
                    continue;
                }
            };
            let data: TrackData = match serde_json::from_str(&raw) {
                Ok(d) => d,
                Err(e) => {
                    errors.push(format!(
                        "[Check 1] parse error {}: {e}",
                        track_path.display()
                    ));
                    continue;
                }
            };
            if let Err(mut track_errs) = Self::validate_track_data(&data, Some((&id_set, &en_set)))
            {
                errors.append(&mut track_errs);
            }
            if let Err(e) = load_track_from_path(&track_path) {
                errors.push(format!(
                    "[Track::from_data] failed for '{}': {e}",
                    round.slug
                ));
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    pub fn validate_track_data(
        data: &TrackData,
        locales: Option<(&BTreeSet<String>, &BTreeSet<String>)>,
    ) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();
        let label = data
            .meta
            .as_ref()
            .map(|m| m.slug.as_str())
            .unwrap_or(data.name.as_str());

        // Check #2: Finite floats, lap_length_m in 2500..=8000, altitude_m in 0..=3500
        let lap_len = if let Some(meta) = &data.meta {
            if !meta.lap_length_m.is_finite()
                || !(MIN_VALID_LAP_LENGTH_M..=MAX_VALID_LAP_LENGTH_M).contains(&meta.lap_length_m)
            {
                errors.push(format!(
                    "[Check 2] {label}: lap_length_m {} outside {MIN_VALID_LAP_LENGTH_M}..={MAX_VALID_LAP_LENGTH_M}",
                    meta.lap_length_m
                ));
            }
            if !meta.altitude_m.is_finite()
                || !(MIN_VALID_ALTITUDE_M..=MAX_VALID_ALTITUDE_M).contains(&meta.altitude_m)
            {
                errors.push(format!(
                    "[Check 2] {label}: altitude_m {} outside {MIN_VALID_ALTITUDE_M}..={MAX_VALID_ALTITUDE_M}",
                    meta.altitude_m
                ));
            }
            meta.lap_length_m
        } else {
            0.0
        };

        // Check #3: Closed spline continuity (s strictly increasing, >= 24 nodes, finite)
        if let Some(spline) = &data.spline {
            let nodes = &spline.control_nodes;
            if nodes.len() < MIN_V2_CONTROL_NODES {
                errors.push(format!(
                    "[Check 3] {label}: expected >= {MIN_V2_CONTROL_NODES} control_nodes, got {}",
                    nodes.len()
                ));
            }
            if !spline.closed {
                errors.push(format!("[Check 3] {label}: spline must be closed"));
            }
            let mut prev_s = -1.0_f32;
            for (i, nd) in nodes.iter().enumerate() {
                if !nd.s.is_finite()
                    || !nd.x.is_finite()
                    || !nd.y.is_finite()
                    || !nd.z.is_finite()
                    || !nd.width_l.is_finite()
                    || !nd.width_r.is_finite()
                    || !nd.banking_rad.is_finite()
                    || !nd.grip_mul.is_finite()
                    || !nd.runoff_l_m.is_finite()
                    || !nd.runoff_r_m.is_finite()
                    || !nd.puddle_bias.is_finite()
                {
                    errors.push(format!(
                        "[Check 2] {label}: non-finite value in control_nodes[{i}]"
                    ));
                }
                if i > 0 && nd.s <= prev_s {
                    errors.push(format!(
                        "[Check 3] {label}: control_nodes[{i}].s ({}) is not strictly greater than previous ({prev_s})",
                        nd.s
                    ));
                }
                if nd.width_l <= 0.0 || nd.width_r <= 0.0 {
                    errors.push(format!(
                        "[Check 3] {label}: control_nodes[{i}] has non-positive width"
                    ));
                }
                let _ = BarrierKind::from_str_lossy(&nd.barrier_l);
                let _ = BarrierKind::from_str_lossy(&nd.barrier_r);
                prev_s = nd.s;
            }
            if let (Some(first), Some(last)) = (nodes.first(), nodes.last()) {
                let close_dist = ((first.x - last.x).powi(2) + (first.z - last.z).powi(2)).sqrt();
                if close_dist > 350.0 {
                    errors.push(format!(
                        "[Check 3] {label}: loop closure gap {close_dist:.1} m is excessive"
                    ));
                }
            }
            // Anti-self-intersection check on closed control polygon
            let n = nodes.len();
            let orient = |px: f32, pz: f32, qx: f32, qz: f32, rx: f32, rz: f32| {
                (qx - px) * (rz - pz) - (qz - pz) * (rx - px)
            };
            'outer: for i in 0..n {
                let a = &nodes[i];
                let b = &nodes[(i + 1) % n];
                for j in (i + 2)..n {
                    if i == 0 && j == n - 1 {
                        continue;
                    }
                    let c = &nodes[j];
                    let d = &nodes[(j + 1) % n];
                    let o1 = orient(a.x, a.z, b.x, b.z, c.x, c.z);
                    let o2 = orient(a.x, a.z, b.x, b.z, d.x, d.z);
                    let o3 = orient(c.x, c.z, d.x, d.z, a.x, a.z);
                    let o4 = orient(c.x, c.z, d.x, d.z, b.x, b.z);
                    if (o1 * o2 < 0.0) && (o3 * o4 < 0.0) {
                        errors.push(format!(
                            "[Check 3] {label}: spline self-intersection between segments {i} and {j}"
                        ));
                        break 'outer;
                    }
                }
            }
        }

        // Check #4: starting_grid.slot_count == 20 and pit_boxes.len() == 10 (unique 0..9, non-overlapping)
        let grid_slice = if let Some(grid) = &data.starting_grid {
            if grid.slot_count != NUM_CARS || grid.slots.len() != NUM_CARS {
                errors.push(format!(
                    "[Check 4] {label}: starting_grid must have exactly {NUM_CARS} slots (slot_count={}, slots={})",
                    grid.slot_count,
                    grid.slots.len()
                ));
            }
            &grid.slots
        } else {
            if data.grid_slots.len() != NUM_CARS {
                errors.push(format!(
                    "[Check 4] {label}: expected {NUM_CARS} grid slots, got {}",
                    data.grid_slots.len()
                ));
            }
            &data.grid_slots
        };
        if grid_slice.len() == NUM_CARS && lap_len > 0.0 {
            for i in 0..NUM_CARS {
                for j in (i + 1)..NUM_CARS {
                    let ds_raw = (grid_slice[i].s_m - grid_slice[j].s_m).abs();
                    let ds = ds_raw.min((lap_len - ds_raw).abs());
                    let dl =
                        (grid_slice[i].lateral_offset_m - grid_slice[j].lateral_offset_m).abs();
                    if (ds * ds + dl * dl).sqrt() < 4.0 {
                        errors.push(format!(
                            "[Check 4] {label}: grid slots {} and {} overlap",
                            grid_slice[i].position, grid_slice[j].position
                        ));
                    }
                }
            }
        }

        if data.pit_lane.pit_boxes.len() != NUM_TEAMS {
            errors.push(format!(
                "[Check 4] {label}: expected {NUM_TEAMS} pit_boxes, got {}",
                data.pit_lane.pit_boxes.len()
            ));
        } else {
            let mut seen_teams = [false; NUM_TEAMS];
            for pb in &data.pit_lane.pit_boxes {
                if pb.team_id >= NUM_TEAMS {
                    errors.push(format!(
                        "[Check 4] {label}: invalid team_index/team_id {}",
                        pb.team_id
                    ));
                } else if seen_teams[pb.team_id] {
                    errors.push(format!(
                        "[Check 4] {label}: duplicate team_index/team_id {}",
                        pb.team_id
                    ));
                } else {
                    seen_teams[pb.team_id] = true;
                }
            }
            for i in 0..NUM_TEAMS {
                for j in (i + 1)..NUM_TEAMS {
                    let a = &data.pit_lane.pit_boxes[i];
                    let b = &data.pit_lane.pit_boxes[j];
                    let az = a.z.unwrap_or(-a.y);
                    let bz = b.z.unwrap_or(-b.y);
                    let dist = ((a.x - b.x).powi(2) + (az - bz).powi(2)).sqrt();
                    if dist < 8.0 {
                        errors.push(format!(
                            "[Check 4] {label}: pit boxes {} and {} overlap ({dist:.2} m)",
                            a.team_id, b.team_id
                        ));
                    }
                }
            }
        }

        // Check #5: DRS bounds (supports wrap-around) + exactly 3 contiguous sectors 0..lap_len
        if lap_len > 0.0 {
            for (i, z) in data.drs_zones.iter().enumerate() {
                if !z.detection_s_m.is_finite()
                    || !z.activation_start_s_m.is_finite()
                    || !z.activation_end_s_m.is_finite()
                {
                    errors.push(format!("[Check 5] {label}: non-finite DRS zone {i}"));
                } else if z.detection_s_m < 0.0
                    || z.detection_s_m > lap_len + 1.0
                    || z.activation_start_s_m < 0.0
                    || z.activation_start_s_m > lap_len + 1.0
                    || z.activation_end_s_m < 0.0
                    || z.activation_end_s_m > lap_len + 1.0
                    || (z.activation_start_s_m - z.activation_end_s_m).abs() < 1e-3
                {
                    errors.push(format!(
                        "[Check 5] {label}: invalid DRS zone {i} bounds ({}, {}) for len {lap_len}",
                        z.activation_start_s_m, z.activation_end_s_m
                    ));
                }
            }

            if let Some(bm) = &data.broadcast_metadata {
                if bm.sectors.len() != 3 {
                    errors.push(format!(
                        "[Check 5] {label}: expected exactly 3 broadcast sectors, got {}",
                        bm.sectors.len()
                    ));
                } else {
                    let s0 = &bm.sectors[0];
                    let s1 = &bm.sectors[1];
                    let s2 = &bm.sectors[2];
                    if s0.start_s.abs() > 0.5
                        || (s0.end_s - s1.start_s).abs() > 0.5
                        || (s1.end_s - s2.start_s).abs() > 0.5
                        || (s2.end_s - lap_len).abs() > 1.5
                        || !(s0.start_s < s0.end_s
                            && s1.start_s < s1.end_s
                            && s2.start_s < s2.end_s)
                    {
                        errors.push(format!(
                            "[Check 5] {label}: broadcast sectors do not contiguously cover 0..{lap_len}"
                        ));
                    }
                }
            } else {
                errors.push(format!("[Check 5] {label}: missing broadcast_metadata"));
            }
        }

        // Check #6: Marshal posts strictly outside asphalt width
        if let Some(spline) = &data.spline {
            for post in &data.marshal_posts {
                if !post.s_m.is_finite() || !post.offset_m.is_finite() {
                    errors.push(format!(
                        "[Check 6] {label}: non-finite marshal post {}",
                        post.post_id
                    ));
                    continue;
                }
                if let Some(nearest) = spline
                    .control_nodes
                    .iter()
                    .min_by(|a, b| (a.s - post.s_m).abs().total_cmp(&(b.s - post.s_m).abs()))
                {
                    let req_w = match post.side {
                        TrackSide::Left => nearest.width_l,
                        TrackSide::Right => nearest.width_r,
                        TrackSide::Both => nearest.width_l.max(nearest.width_r),
                    };
                    if post.offset_m <= req_w {
                        errors.push(format!(
                            "[Check 6] {label}: marshal post {} offset {:.2} m is not outside asphalt width {:.2} m",
                            post.post_id, post.offset_m, req_w
                        ));
                    }
                }
            }
        }

        // Check #7: Locale key parity for name_key
        if let (Some((id_set, en_set)), Some(meta)) = (locales, &data.meta) {
            if !id_set.contains(&meta.name_key) {
                errors.push(format!(
                    "[Check 7] {label}: id.json missing name_key '{}'",
                    meta.name_key
                ));
            }
            if !en_set.contains(&meta.name_key) {
                errors.push(format!(
                    "[Check 7] {label}: en.json missing name_key '{}'",
                    meta.name_key
                ));
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    pub fn validate_track(track: &Track) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();
        if !track.total_length.is_finite()
            || !(MIN_VALID_LAP_LENGTH_M..=MAX_VALID_LAP_LENGTH_M).contains(&track.total_length)
        {
            errors.push(format!(
                "[Check 2] total_length {} outside {MIN_VALID_LAP_LENGTH_M}..={MAX_VALID_LAP_LENGTH_M}",
                track.total_length
            ));
        }
        if !track.altitude_m.is_finite()
            || !(MIN_VALID_ALTITUDE_M..=MAX_VALID_ALTITUDE_M).contains(&track.altitude_m)
        {
            errors.push(format!(
                "[Check 2] altitude_m {} outside {MIN_VALID_ALTITUDE_M}..={MAX_VALID_ALTITUDE_M}",
                track.altitude_m
            ));
        }
        if track.grid_slots.len() != NUM_CARS {
            errors.push(format!(
                "[Check 4] expected {NUM_CARS} grid slots, got {}",
                track.grid_slots.len()
            ));
        }
        if track.pit_lane.pit_boxes.len() != NUM_TEAMS {
            errors.push(format!(
                "[Check 4] expected {NUM_TEAMS} pit boxes, got {}",
                track.pit_lane.pit_boxes.len()
            ));
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

fn load_flat_locale_keys(path: &Path) -> Result<BTreeSet<String>, String> {
    let raw = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let val: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    let mut keys = BTreeSet::new();
    flatten_keys(&val, "", &mut keys);
    Ok(keys)
}

fn flatten_keys(val: &Value, prefix: &str, out: &mut BTreeSet<String>) {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                let next = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                flatten_keys(v, &next, out);
            }
        }
        Value::String(_) => {
            out.insert(prefix.to_string());
        }
        _ => {}
    }
}
