pub mod fpv_rig;
pub mod mfd;
pub mod mirrors;
pub mod visor_rain;

use bevy::prelude::*;

pub use fpv_rig::{
    spawn_hero_cockpit, update_hero_cockpit, CockpitFlagLed, CockpitMfdScreen, CockpitRigHandles,
    CockpitRpmLed, CockpitSteeringWheel, CockpitWishbone, HeroCockpitRoot, HERO_COCKPIT_GLB,
};
pub use mfd::{
    build_mfd_snapshot, mfd_brightness_multiplier, resolve_mfd_alert, setup_wheel_mfd,
    MfdAlertPriority, MfdSnapshot, WheelMfdCamera, WheelMfdState, MFD_HEIGHT,
    MFD_UPDATE_INTERVAL_SEC, MFD_WIDTH,
};
pub use mirrors::{
    blind_spot_for_distance, next_stagger_side, setup_mirror_cameras, sync_adaptive_mirrors,
    BlindSpotState, MirrorCamera, MirrorGlassMarker, MirrorRigState, MIRROR_FAR_M, MIRROR_HEIGHT,
    MIRROR_WIDTH,
};
pub use visor_rain::{
    setup_visor_rain_overlay, sync_visor_rain_overlay, VisorRainMaterial, VisorRainOverlay,
    VisorRainPlugin, VisorRainState, VisorRainUniform, VISOR_RAIN_SHADER,
};

pub struct HeroCockpitPlugin;

impl Plugin for HeroCockpitPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<CockpitRigHandles>()
            .init_resource::<WheelMfdState>()
            .init_resource::<MirrorRigState>()
            .add_plugins(VisorRainPlugin)
            .add_systems(
                Startup,
                (spawn_hero_cockpit, setup_mirror_cameras, setup_wheel_mfd),
            )
            .add_systems(Update, (update_hero_cockpit, sync_adaptive_mirrors));
    }
}
