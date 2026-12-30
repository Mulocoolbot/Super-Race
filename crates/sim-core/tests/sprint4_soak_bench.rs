use std::path::Path;
use std::time::Instant;

use sim_core::{
    load_track_from_path, CarAction, ProceduralTrackGenerator, SimWorld, TyreCompound,
    WeatherCondition, NUM_CARS,
};

fn assets_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .join("assets")
}

fn run_circuit_soak(name: &str, track: sim_core::Track, ticks: usize) -> f64 {
    let mut world = SimWorld::new(track.clone(), 20260401);
    world
        .weather_mut()
        .force_condition(WeatherCondition::LightRain, 0.55);

    // Inject close contact pair + diagonal barrier hit (spawns TrackHazard + MarshalTask)
    // + car 19 inside pit lane with hostile full throttle to verify RuleShield & hard limiter.
    world
        .reset_car_on_track(
            0,
            140.0,
            0.0,
            72.0,
            TyreCompound::Intermediate,
            0.2,
            85.0,
            40.0,
        )
        .expect("reset car 0");
    world
        .reset_car_on_track(
            1,
            143.0,
            0.2,
            42.0,
            TyreCompound::Intermediate,
            0.2,
            85.0,
            40.0,
        )
        .expect("reset car 1");
    let samp = track.sample_at_s(200.0);
    world
        .reset_car_on_track(
            2,
            200.0,
            4.0,
            62.0,
            TyreCompound::Intermediate,
            0.2,
            85.0,
            40.0,
        )
        .expect("reset car 2");
    world.cars_mut()[2].vehicle.pos = [
        samp.pos[0] + samp.normal[0] * (samp.barrier_right - 0.96),
        samp.pos[1] + samp.normal[1] * (samp.barrier_right - 0.96),
    ];
    world.cars_mut()[2].vehicle.vel = [samp.normal[0] * 28.0, samp.normal[1] * 28.0];
    world
        .reset_car_on_track(
            19,
            100.0,
            8.0,
            26.0,
            TyreCompound::Intermediate,
            0.1,
            80.0,
            40.0,
        )
        .expect("reset car 19");
    world.cars_mut()[19].in_pit = true;

    let mut frame = world.snapshot_telemetry();
    let pit_limit = track.pit_lane.pit_speed_limit_mps;
    let hostile = CarAction {
        throttle: 1.0,
        brake: 0.0,
        steer: 0.0,
        drs_request: true,
    };

    // Warmup 2 ticks before timing.
    let mut base_actions: [CarAction; NUM_CARS] = std::array::from_fn(|i| CarAction {
        throttle: if i == 19 { 1.0 } else { 0.72 },
        brake: 0.0,
        steer: ((i as f32) * 0.15).sin() * 0.08,
        drs_request: true,
    });
    for _ in 0..2 {
        base_actions[19] = world.apply_rule_shield(19, hostile);
        world.step_into(&base_actions, &mut frame);
    }

    let start_dist_leader: f32 = world
        .cars_mut()
        .iter()
        .filter(|c| !c.dnf && !c.in_pit)
        .map(|c| c.total_distance_m)
        .fold(f32::NEG_INFINITY, f32::max);

    let mut total_ns = 0_u128;
    for tick in 0..ticks {
        let mut actions: [CarAction; NUM_CARS] = std::array::from_fn(|i| CarAction {
            throttle: if tick % 120 < 95 { 0.78 } else { 0.0 },
            brake: if tick % 120 >= 95 { 0.45 } else { 0.0 },
            steer: ((tick as f32 * 0.04) + i as f32 * 0.17).sin() * 0.12,
            drs_request: true,
        });
        actions[19] = world.apply_rule_shield(19, hostile);

        let t0 = Instant::now();
        world.step_into(&actions, &mut frame);
        total_ns += t0.elapsed().as_nanos();

        // Check hard rules & finite integrity on every tick
        assert!(
            frame.cars[19].speed_mps <= pit_limit + 0.01,
            "{name} tick {tick}: pit speed limit violated ({:.2} > {:.2})",
            frame.cars[19].speed_mps,
            pit_limit
        );
        for c in &frame.cars {
            assert!(
                c.world_pos_xyz.iter().all(|v| v.is_finite())
                    && c.speed_mps.is_finite()
                    && c.tyre_temp_c.is_finite(),
                "{name} tick {tick}: non-finite car {} telemetry",
                c.car_id
            );
            assert!(
                !c.drs_active,
                "{name} tick {tick}: DRS illegally active in rain/pit on car {}",
                c.car_id
            );
        }
        for imp in &frame.crash.impacts {
            assert!(
                imp.steering_pull_rad.is_finite()
                    && imp.blendshapes.iter().all(|v| v.is_finite())
                    && imp.impact_g_local.iter().all(|v| v.is_finite()),
                "{name} tick {tick}: non-finite impact telemetry"
            );
        }
        for h in frame.crash.hazards.as_slice() {
            assert!(
                h.world_pos.iter().all(|v| v.is_finite())
                    && h.world_vel.iter().all(|v| v.is_finite()),
                "{name} tick {tick}: non-finite hazard state"
            );
        }
        for m in frame.crash.marshals.as_slice() {
            assert!(
                m.world_pos.iter().all(|v| v.is_finite()) && m.action_progress.is_finite(),
                "{name} tick {tick}: non-finite marshal state"
            );
        }
    }

    let end_dist_leader: f32 = world
        .cars_mut()
        .iter()
        .filter(|c| !c.dnf && !c.in_pit)
        .map(|c| c.total_distance_m)
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        end_dist_leader > start_dist_leader + 50.0,
        "{name}: deadlock detected (leader progressed only {:.2} m)",
        end_dist_leader - start_dist_leader
    );

    let avg_us = (total_ns as f64) / (ticks as f64) / 1000.0;
    println!(
        "  [{name:<12}] {ticks:>4} ticks | avg = {avg_us:>7.2} us/step ({:.4} ms/step) | hazards={} | marshals={}",
        avg_us / 1000.0,
        frame.crash.hazards.len(),
        frame.crash.marshals.len(),
    );
    avg_us
}

#[test]
fn sprint4_soak_and_perf_benchmark() {
    let official_slugs = [
        "monza",
        "monaco",
        "mexico",
        "spa",
        "las_vegas",
        "yas_marina",
    ];
    let mut samples_us = Vec::with_capacity(16);

    println!("=== TC-03 Multi-Circuit Soak & step_into Benchmark (20 cars) ===");
    for slug in official_slugs {
        let track =
            load_track_from_path(&assets_root().join(format!("tracks/{slug}.json"))).expect(slug);
        samples_us.push(run_circuit_soak(slug, track, 600));
    }

    let mut proc_sum = 0.0_f64;
    for seed in 1001..=1010_u64 {
        let track = ProceduralTrackGenerator::generate_track(seed).expect("proc track");
        let us = run_circuit_soak(&format!("proc_{seed}"), track, 300);
        proc_sum += us;
        samples_us.push(us);
    }

    let overall_avg_us = samples_us.iter().sum::<f64>() / samples_us.len() as f64;
    let proc_avg_us = proc_sum / 10.0;
    let official_avg_us = samples_us[..6].iter().sum::<f64>() / 6.0;
    println!(
        "=== Summary: official_avg={official_avg_us:.2} us/step ({:.4} ms) | proc_avg={proc_avg_us:.2} us/step ({:.4} ms) | overall_avg={overall_avg_us:.2} us/step ({:.4} ms) ===",
        official_avg_us / 1000.0,
        proc_avg_us / 1000.0,
        overall_avg_us / 1000.0,
    );

    #[cfg(not(debug_assertions))]
    let budget_us = 800.0_f64; // < 0.8 ms/step strict release target
    #[cfg(debug_assertions)]
    let budget_us = 15_000.0_f64; // generous debug target

    assert!(
        overall_avg_us < budget_us,
        "overall avg step_into ({overall_avg_us:.2} us) exceeded budget ({budget_us:.2} us)"
    );
}
