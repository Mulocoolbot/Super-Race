use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use sim_core::{
    load_track_from_path, CarAction, Difficulty, GameMode, LapPreset, PreRaceStrategy,
    RosterManager, SessionConfig, SimWorld, TacticalDirective, TyreCompound, WeatherConfig,
    WeatherState, FIXED_DT, NUM_CARS,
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
}
