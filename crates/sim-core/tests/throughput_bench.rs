mod common;

use std::path::Path;
use std::time::Instant;

use common::{load_monza_track, SimpleTestController};
use sim_core::{
    CarAction, Difficulty, DriverPolicy, DriverScratch, LapPreset, PreRaceStrategist, RaceEngineer,
    RosterManager, SimWorld, SurrogateModel, SurrogateScratch, NUM_CARS,
};

#[test]
fn throughput_benchmark_20_cars() {
    let track = load_monza_track();
    let controller = SimpleTestController::new();

    // Pre-record representative driving actions during setup so timing measures pure sim-core.
    let mut setup_world = SimWorld::new(track.clone(), 4242);
    for _ in 0..300 {
        let actions = controller.compute_actions(&setup_world);
        setup_world.step(&actions);
    }

    let ticks = if cfg!(debug_assertions) {
        500_usize
    } else {
        10_000_usize
    };
    let mut action_tape: Vec<[CarAction; NUM_CARS]> = Vec::with_capacity(ticks);
    for _ in 0..ticks {
        let actions = controller.compute_actions(&setup_world);
        action_tape.push(actions);
        setup_world.step(&actions);
    }

    // Fresh world replay of the exact same 10,000 steps: step() + observe_all() timed.
    let mut bench_world = SimWorld::new(track, 4242);
    for _ in 0..300 {
        let actions = controller.compute_actions(&bench_world);
        bench_world.step(&actions);
    }

    let start = Instant::now();
    let mut checksum = 0_u64;
    for actions in &action_tape {
        let frame = bench_world.step(actions);
        let obs = bench_world.observe_all();
        checksum ^= frame.cars[0].speed_mps.to_bits() as u64 ^ obs[0].values[0].to_bits() as u64;
    }
    let elapsed = start.elapsed();
    let total_ms = elapsed.as_secs_f64() * 1000.0;
    let ms_per_step = total_ms / ticks as f64;
    let us_per_step = ms_per_step * 1000.0;
    let steps_per_sec = ticks as f64 / elapsed.as_secs_f64();

    println!(
        "throughput_bench: {ticks} steps x {NUM_CARS} cars (step+observe_all) in {total_ms:.2} ms ({us_per_step:.2} us/step, {ms_per_step:.4} ms/step, {steps_per_sec:.0} steps/s, checksum={checksum:#x})"
    );

    if cfg!(not(debug_assertions)) {
        assert!(
            ms_per_step < 0.75,
            "release simulation exceeded 0.75 ms/step target: {ms_per_step:.4} ms/step"
        );
    } else {
        assert!(
            ms_per_step < 10.0,
            "debug simulation exceeded 10.0 ms/step sanity limit: {ms_per_step:.4} ms/step"
        );
    }
}

#[test]
fn throughput_benchmark_20_cars_full_ai() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root");
    let policy = DriverPolicy::load_from_path(&root.join("assets/models/driver_policy.json"))
        .expect("load driver_policy.json");
    let surrogate = SurrogateModel::load_from_path(&root.join("assets/models/surrogate_model.json"))
        .expect("load surrogate_model.json");

    let track = load_monza_track();
    let roster = RosterManager::default_f1_roster()
        .resolve_grid(Some(0), None)
        .expect("resolve roster");
    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| roster[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);

    let mut world = SimWorld::new(track.clone(), 4242);
    let plans = PreRaceStrategist::plan_grid(
        Difficulty::Hard,
        &track,
        35.0,
        0.0,
        &world.weather().radar,
        LapPreset::Laps10,
        10,
        &styles,
        &grid_pos,
        Some(&surrogate),
        4242,
    );
    let mut engineer = RaceEngineer::new(Difficulty::Hard, plans, 0, track.pit_loss_sec);
    let mut d_scratch = DriverScratch::default();
    let mut s_scratch = SurrogateScratch::default();

    for _ in 0..300 {
        let _ = world.step_ai(
            &policy,
            &mut d_scratch,
            Some(&mut engineer),
            Some(&surrogate),
            Some(&mut s_scratch),
        );
    }

    let ticks = if cfg!(debug_assertions) {
        500_usize
    } else {
        10_000_usize
    };
    let start = Instant::now();
    let mut checksum = 0_u64;
    for _ in 0..ticks {
        let frame = world.step_ai(
            &policy,
            &mut d_scratch,
            Some(&mut engineer),
            Some(&surrogate),
            Some(&mut s_scratch),
        );
        checksum ^= frame.cars[0].speed_mps.to_bits() as u64
            ^ frame.cars[19].position as u64
            ^ frame.tick;
    }
    let elapsed = start.elapsed();
    let total_ms = elapsed.as_secs_f64() * 1000.0;
    let ms_per_step = total_ms / ticks as f64;
    let us_per_step = ms_per_step * 1000.0;
    let steps_per_sec = ticks as f64 / elapsed.as_secs_f64();

    println!(
        "throughput_bench_full_ai: {ticks} steps x {NUM_CARS} cars (physics+thermal+weather+190 collisions+observe_all+20-car MLP+RaceEngineer) in {total_ms:.2} ms ({us_per_step:.2} us/step, {ms_per_step:.4} ms/step, {steps_per_sec:.0} steps/s, checksum={checksum:#x})"
    );

    if cfg!(not(debug_assertions)) {
        assert!(
            ms_per_step < 1.0,
            "release full AI simulation exceeded 1.0 ms/step target: {ms_per_step:.4} ms/step"
        );
    } else {
        assert!(
            ms_per_step < 80.0,
            "debug full AI simulation exceeded 80.0 ms/step sanity limit: {ms_per_step:.4} ms/step"
        );
    }
}
