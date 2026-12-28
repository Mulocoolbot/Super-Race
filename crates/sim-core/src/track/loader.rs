use std::fs;
use std::path::{Component, Path};

use crate::error::{SimError, SimResult};
use crate::track::spline::{Track, TrackData};

pub fn load_track_from_path(path: &Path) -> SimResult<Track> {
    let raw = path.to_string_lossy();
    if raw.is_empty()
        || raw.contains('\0')
        || raw.contains("..")
        || path.components().any(|c| matches!(c, Component::ParentDir))
    {
        return Err(SimError::InvalidPath(format!(
            "invalid or unsafe track path: {}",
            path.display()
        )));
    }
    let json = fs::read_to_string(path)?;
    load_track_from_str(&json)
}

pub fn load_track_from_str(json: &str) -> SimResult<Track> {
    let data: TrackData = serde_json::from_str(json)?;
    Track::from_data(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_square_track_json() -> String {
        serde_json::json!({
            "name": "Test Circuit",
            "control_points": [
                {"x": 0.0, "y": 0.0, "elevation": 0.0, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0},
                {"x": 0.0, "y": 100.0, "elevation": 0.0, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0},
                {"x": 100.0, "y": 150.0, "elevation": 1.0, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0},
                {"x": 200.0, "y": 100.0, "elevation": 1.0, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0},
                {"x": 200.0, "y": 0.0, "elevation": 0.5, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0},
                {"x": 150.0, "y": -80.0, "elevation": 0.0, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0},
                {"x": 60.0, "y": -100.0, "elevation": 0.0, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0},
                {"x": 10.0, "y": -50.0, "elevation": 0.0, "width_left": 6.0, "width_right": 6.0, "barrier_offset_left": 14.0, "barrier_offset_right": 14.0}
            ],
            "sector_splits_m": [200.0, 420.0],
            "drs_zones": [
                {"detection_s_m": 500.0, "activation_start_s_m": 10.0, "activation_end_s_m": 90.0}
            ],
            "pit_lane": {
                "pit_entry_s_m": 520.0,
                "pit_exit_s_m": 80.0,
                "pit_speed_limit_mps": 22.0,
                "pit_lane_points": [
                    {"x": 10.0, "y": -40.0, "elevation": 0.0},
                    {"x": 10.0, "y": 80.0, "elevation": 0.0}
                ]
            }
        })
        .to_string()
    }

    #[test]
    fn rejects_path_traversal() {
        let err = load_track_from_path(Path::new("../assets/tracks/monza.json")).unwrap_err();
        assert!(matches!(err, SimError::InvalidPath(_)));
    }

    #[test]
    fn accepts_valid_track_and_checks_lut_resolution() {
        let track = load_track_from_str(&valid_square_track_json()).unwrap();
        assert!(track.lut_step_m() <= 2.0);
        assert!(track.total_length > 400.0);
    }

    #[test]
    fn rejects_invalid_control_point_count_and_widths() {
        let mut v: serde_json::Value = serde_json::from_str(&valid_square_track_json()).unwrap();
        v["control_points"].as_array_mut().unwrap().pop();
        assert!(load_track_from_str(&v.to_string()).is_err());

        let mut v2: serde_json::Value = serde_json::from_str(&valid_square_track_json()).unwrap();
        v2["control_points"][0]["width_left"] = serde_json::json!(0.0);
        assert!(load_track_from_str(&v2.to_string()).is_err());

        let mut v3: serde_json::Value = serde_json::from_str(&valid_square_track_json()).unwrap();
        v3["control_points"][0]["barrier_offset_right"] = serde_json::json!(5.0);
        assert!(load_track_from_str(&v3.to_string()).is_err());
    }

    #[test]
    fn rejects_bad_sectors_and_drs_bounds() {
        let mut v: serde_json::Value = serde_json::from_str(&valid_square_track_json()).unwrap();
        v["sector_splits_m"] = serde_json::json!([300.0, 200.0]);
        assert!(load_track_from_str(&v.to_string()).is_err());

        let mut v2: serde_json::Value = serde_json::from_str(&valid_square_track_json()).unwrap();
        v2["drs_zones"][0]["activation_end_s_m"] = serde_json::json!(99999.0);
        assert!(load_track_from_str(&v2.to_string()).is_err());
    }

    #[test]
    fn rejects_nan_or_inf_via_from_data() {
        let mut data: TrackData = serde_json::from_str(&valid_square_track_json()).unwrap();
        data.control_points[2].x = f32::NAN;
        assert!(Track::from_data(data).is_err());

        let mut data2: TrackData = serde_json::from_str(&valid_square_track_json()).unwrap();
        data2.control_points[3].y = f32::INFINITY;
        assert!(Track::from_data(data2).is_err());
    }
}
