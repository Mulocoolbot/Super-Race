use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use sim_core::{
    load_track_from_path, CarAction, Difficulty, DriverPolicy, DriverScratch, GameMode, LapPreset,
    PreRaceStrategist, PreRaceStrategy, RaceEngineer, RosterManager, SessionConfig, SimWorld,
    SurrogateModel, SurrogateScratch, TacticalDirective, TyreCompound, WeatherConfig, WeatherState,
    FIXED_DT, NUM_CARS,
};

struct CountingAllocator;

static COUNT_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn audit_sprint15_zero_hot_loop_allocations() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .join("assets")
        .join("tracks")
        .join("monza.json");
    let track = load_track_from_path(&path).expect("load monza.json");
    let mut world = SimWorld::new(track, 2026);
    let mut actions = [CarAction::default(); NUM_CARS];
    for a in &mut actions {
        a.throttle = 0.65;
    }

    // Warm up one tick before enabling allocation counting.
    let _ = world.step(&actions);
    let _ = world.observe_all();

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNT_ENABLED.store(true, Ordering::SeqCst);
    for _ in 0..1000 {
        let _ = world.step(&actions);
        let _ = world.observe_all();
    }
    COUNT_ENABLED.store(false, Ordering::SeqCst);
    let step_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        step_allocs, 0,
        "SimWorld::step/observe_all allocated {step_allocs} times during 1000 ticks"
    );

    // Endurance check: stepping WeatherState past its initial 6000 s horizon must not allocate.
    let mut weather = WeatherState::new(99);
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNT_ENABLED.store(true, Ordering::SeqCst);
    weather.step(FIXED_DT, 6100.0, NUM_CARS as u32);
    COUNT_ENABLED.store(false, Ordering::SeqCst);
    let weather_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        weather_allocs, 0,
        "WeatherState::step allocated {weather_allocs} times past initial 6000s schedule horizon"
    );

    // Sprint 1.6 check: SessionConfig + TacticalDirective::Auto + active WeatherRadar recomputes.
    let track2 = load_track_from_path(&path).expect("load monza.json");
    let roster = RosterManager::default_f1_roster()
        .resolve_grid(Some(0), None)
        .expect("resolve grid");
    let cfg = SessionConfig {
        game_mode: GameMode::Career,
        difficulty: Difficulty::Hard,
        lap_preset: LapPreset::Laps10,
        weather_config: WeatherConfig::CareerAuto,
        player_car_id: 0,
        race_seed: 202616,
        strategies: [PreRaceStrategy {
            starting_tyre: TyreCompound::Medium,
            directive: TacticalDirective::Auto,
        }; NUM_CARS],
    };
    let mut cfg_world = SimWorld::from_session_config(track2, cfg, &roster).expect("build world");
    let _ = cfg_world.step(&actions);
    let _ = cfg_world.observe_all();

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNT_ENABLED.store(true, Ordering::SeqCst);
    for _ in 0..1000 {
        let _ = cfg_world.step(&actions);
        let _ = cfg_world.observe_all();
    }
    COUNT_ENABLED.store(false, Ordering::SeqCst);
    let sprint16_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        sprint16_allocs, 0,
        "SessionConfig/Auto/WeatherRadar hot loop allocated {sprint16_allocs} times during 1000 ticks"
    );

    // Sprint 2 check: zero heap allocations during pure Rust 20-car AI inference + RaceEngineer.
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root");
    let policy = DriverPolicy::load_from_path(&root.join("assets/models/driver_policy.json"))
        .expect("load driver_policy.json");
    let surrogate =
        SurrogateModel::load_from_path(&root.join("assets/models/surrogate_model.json"))
            .expect("load surrogate_model.json");
    let track3 = load_track_from_path(&path).expect("load monza.json");
    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| roster[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);
    let mut ai_world = SimWorld::new(track3.clone(), 202602);
    let plans = PreRaceStrategist::plan_grid(
        Difficulty::Hard,
        &track3,
        35.0,
        0.0,
        &ai_world.weather().radar,
        LapPreset::Laps10,
        10,
        &styles,
        &grid_pos,
        Some(&surrogate),
        202602,
    );
    let mut engineer = RaceEngineer::new(Difficulty::Hard, plans, 0, track3.pit_loss_sec);
    let mut d_scratch = DriverScratch::default();
    let mut s_scratch = SurrogateScratch::default();

    let _ = ai_world.step_ai(
        &policy,
        &mut d_scratch,
        Some(&mut engineer),
        Some(&surrogate),
        Some(&mut s_scratch),
    );

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNT_ENABLED.store(true, Ordering::SeqCst);
    for _ in 0..300 {
        let _ = ai_world.step_ai(
            &policy,
            &mut d_scratch,
            Some(&mut engineer),
            Some(&surrogate),
            Some(&mut s_scratch),
        );
    }
    COUNT_ENABLED.store(false, Ordering::SeqCst);
    let sprint2_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        sprint2_allocs, 0,
        "SimWorld::step_ai + RaceEngineer allocated {sprint2_allocs} times during 300 ticks"
    );

    // Sprint 3 check: zero heap allocations for step_into / step_ai_into double-buffer path.
    let mut frame_buf = ai_world.snapshot_telemetry();
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNT_ENABLED.store(true, Ordering::SeqCst);
    for _ in 0..300 {
        ai_world.step_into(&actions, &mut frame_buf);
    }
    COUNT_ENABLED.store(false, Ordering::SeqCst);
    let step_into_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        step_into_allocs, 0,
        "SimWorld::step_into allocated {step_into_allocs} times during 300 ticks"
    );

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNT_ENABLED.store(true, Ordering::SeqCst);
    for _ in 0..300 {
        ai_world.step_ai_into(
            &policy,
            &mut d_scratch,
            Some(&mut engineer),
            Some(&surrogate),
            Some(&mut s_scratch),
            &mut frame_buf,
        );
    }
    COUNT_ENABLED.store(false, Ordering::SeqCst);
    let step_ai_into_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        step_ai_into_allocs, 0,
        "SimWorld::step_ai_into allocated {step_ai_into_allocs} times during 300 ticks"
    );

    // Sprint 4 check: zero heap allocations during active crash + hazard + Marshal FSM ticks.
    let mut crash_world = SimWorld::new(load_track_from_path(&path).expect("load monza"), 202644);
    crash_world
        .reset_car_on_track(0, 180.0, 0.0, 75.0, TyreCompound::Soft, 0.2, 95.0, 35.0)
        .expect("reset 0");
    let samp = load_track_from_path(&path)
        .expect("monza")
        .sample_at_s(180.0);
    crash_world.cars_mut()[0].vehicle.pos = [
        samp.pos[0] + samp.normal[0] * (samp.barrier_right - 0.96),
        samp.pos[1] + samp.normal[1] * (samp.barrier_right - 0.96),
    ];
    crash_world.cars_mut()[0].vehicle.vel = [samp.normal[0] * 32.0, samp.normal[1] * 32.0];
    let mut crash_frame = crash_world.snapshot_telemetry();
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNT_ENABLED.store(true, Ordering::SeqCst);
    for _ in 0..300 {
        crash_world.step_into(&actions, &mut crash_frame);
    }
    COUNT_ENABLED.store(false, Ordering::SeqCst);
    let crash_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        crash_allocs, 0,
        "SimWorld::step_into allocated {crash_allocs} times during active crash/hazard/marshal ticks"
    );
}
