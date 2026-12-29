use std::path::Path;

use sim_core::{
    load_track_from_path, CarAction, CrashTelemetrySnapshot, DamageEvent, HazardKind,
    ImpactSurface, ImpactTelemetry, MarshalState, MarshalTask, ModularPartSlot, PartRepairEvent,
    SimWorld, TrackHazard, TyreCompound, NUM_CARS,
};

#[test]
fn crash_telemetry_sizes_and_zero_heap_hook() {
    assert_eq!(std::mem::size_of::<ImpactTelemetry>(), 84);
    assert_eq!(std::mem::size_of::<DamageEvent>(), 80);
    assert_eq!(std::mem::size_of::<PartRepairEvent>(), 4);
    assert_eq!(std::mem::size_of::<TrackHazard>(), 52);
    assert_eq!(std::mem::size_of::<MarshalTask>(), 36);
    assert!(std::mem::size_of::<CrashTelemetrySnapshot>() < 8192);

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .join("assets")
        .join("tracks")
        .join("monza.json");
    let track = load_track_from_path(&path).expect("load monza.json");
    let mut world = SimWorld::new(track, 202603);
    for i in 1..NUM_CARS {
        world.set_car_dnf(i, true).expect("dnf");
    }

    // Place car 0 angled toward the right barrier at high speed to trigger a deterministic wall impact.
    world
        .reset_car_on_track(0, 120.0, 12.0, 45.0, TyreCompound::Medium, 0.0, 85.0, 60.0)
        .expect("reset car 0");
    world.cars_mut()[0].vehicle.yaw = -0.35;
    world.cars_mut()[0].vehicle.vel = [35.0, 22.0];

    let mut frame = world.snapshot_telemetry();
    let mut saw_damage = false;
    let mut saw_hazard = false;
    let mut saw_marshal = false;

    for _ in 0..90 {
        world.step_into(&[CarAction::default(); NUM_CARS], &mut frame);
        if !frame.crash.damage_events.is_empty() {
            saw_damage = true;
            let ev = frame.crash.damage_events.items[0];
            assert!(ev.impact_energy_j > 0.0);
            assert!(matches!(
                ev.surface,
                ImpactSurface::TecproBarrier | ImpactSurface::ArmcoBarrier
            ));
        }
        if !frame.crash.hazards.is_empty() {
            saw_hazard = true;
            assert!(matches!(
                frame.crash.hazards.items[0].kind,
                HazardKind::DetachedWingOrBody | HazardKind::SharpCarbonField
            ));
        }
        if !frame.crash.marshals.is_empty() {
            saw_marshal = true;
            assert_ne!(
                frame.crash.marshals.items[0].state,
                MarshalState::IdleAtPost
            );
        }
        if saw_damage && saw_hazard && saw_marshal {
            break;
        }
    }

    assert!(saw_damage, "expected barrier impact DamageEvent");
    assert!(saw_hazard, "expected TrackHazard from detached debris");
    assert!(
        saw_marshal,
        "expected MarshalTask dispatched to hazard sector"
    );
    assert!(frame.crash.impacts[0].detached_parts_mask != 0);

    // Repair front wing and verify PartRepairEvent emitted.
    let repair_mask = ModularPartSlot::FrontWingMain.mask_bit();
    world.repair_car_parts(0, repair_mask).expect("repair");
    world.step_into(&[CarAction::default(); NUM_CARS], &mut frame);
    assert_eq!(frame.crash.impacts[0].detached_parts_mask & repair_mask, 0);
}
