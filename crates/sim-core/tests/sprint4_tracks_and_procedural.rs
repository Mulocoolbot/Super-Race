use std::path::Path;

use sim_core::{
    compute_air_density_rel, load_calendar_from_path, load_track_from_path,
    ProceduralTrackGenerator, TrackValidator, NUM_CALENDAR_ROUNDS, OFFICIAL_CALENDAR_SLUGS,
};

fn assets_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("workspace root")
        .join("assets")
}

#[test]
fn calendar_and_all_24_tracks_pass_track_validator() {
    let assets = assets_root();
    let cal = load_calendar_from_path(&assets.join("calendar.json")).expect("load calendar.json");
    assert_eq!(cal.schema_version, 1);
    assert_eq!(cal.rounds.len(), NUM_CALENDAR_ROUNDS);
    assert_eq!(cal.points_table, [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]);
    assert_eq!(cal.fastest_lap_bonus, 1);
    for (i, r) in cal.rounds.iter().enumerate() {
        assert_eq!(r.slug, OFFICIAL_CALENDAR_SLUGS[i]);
    }

    if let Err(errs) = TrackValidator::validate_all_assets(&assets) {
        panic!(
            "TrackValidator failed with {} errors:\n{}",
            errs.len(),
            errs.join("\n")
        );
    }

    let mexico = load_track_from_path(&assets.join("tracks/mexico.json")).expect("load mexico");
    let expected_rho = (1.0_f32 - 2.25577e-5 * 2240.0).powf(4.25588);
    assert!((mexico.altitude_m - 2240.0).abs() < 0.5);
    assert!((mexico.air_density_rel - expected_rho).abs() < 1e-4);
    assert!((mexico.air_density_rel - 0.785).abs() < 0.02);
    assert!(
        (compute_air_density_rel(0.0) - 1.0).abs() < 1e-6,
        "sea level rho_rel must be 1.0"
    );
}

#[test]
fn procedural_track_generator_50_seeds_pass_validator() {
    for seed in 1..=50_u64 {
        let data = ProceduralTrackGenerator::generate(seed * 7919)
            .unwrap_or_else(|e| panic!("seed {seed} failed to generate: {e}"));
        TrackValidator::validate_track_data(&data, None)
            .unwrap_or_else(|e| panic!("seed {seed} failed validation: {e:?}"));
        let track = ProceduralTrackGenerator::generate_track(seed * 7919)
            .unwrap_or_else(|e| panic!("seed {seed} failed Track::from_data: {e}"));
        TrackValidator::validate_track(&track)
            .unwrap_or_else(|e| panic!("seed {seed} failed track checks: {e:?}"));
    }
}
