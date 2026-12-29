pub mod debris_solver;
pub mod impact_sfx;
pub mod marshal;
pub mod wounded_car;

use bevy::prelude::*;

pub use debris_solver::{
    fast_forward_settle, ingest_damage_events_two_speed, setup_debris_and_tether_pools,
    solve_wheel_tether_pbd, step_active_debris_pool, step_debris_analytical,
    sync_breakable_parts_and_tethers, sync_on_view_debris, ActiveDebrisItem, ActiveDebrisPool,
    WheelTetherMesh, ACTIVE_DEBRIS_POOL_MAX, VISIBLE_RESTING_DEBRIS_MAX, WHEEL_TETHER_MAX_LEN_M,
};
pub use impact_sfx::{play_impact_sfx_system, ImpactSfxTrigger, ThreeLayerImpactAudio};
pub use marshal::{setup_marshal_rig_pool, update_on_view_marshals, MarshalRigVisual};
pub use wounded_car::{
    apply_wounded_car_visuals, setup_wounded_car_pools, CarChassisMorphMarker, SmokePlumePool,
    TecproBlockVisual,
};

pub struct CrashFxPlugin;

impl Plugin for CrashFxPlugin {
    fn build(&self, app: &mut App) {
        impact_sfx::register_impact_audio(app);
        app.init_resource::<ActiveDebrisPool>()
            .init_resource::<SmokePlumePool>()
            .add_event::<ImpactSfxTrigger>()
            .add_systems(
                Startup,
                (
                    setup_debris_and_tether_pools,
                    setup_marshal_rig_pool,
                    setup_wounded_car_pools,
                ),
            )
            .add_systems(
                Update,
                (
                    ingest_damage_events_two_speed,
                    step_active_debris_pool,
                    sync_on_view_debris,
                    sync_breakable_parts_and_tethers,
                    apply_wounded_car_visuals,
                    update_on_view_marshals,
                    play_impact_sfx_system,
                )
                    .chain(),
            );
    }
}
