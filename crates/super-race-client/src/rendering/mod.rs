pub mod lighting;

use bevy::prelude::*;

pub use lighting::{
    setup_trackmania_lighting, sync_weather_lighting_and_rain_lights, ActiveLightingState,
    LightingPreset, SunDirectionalLight, WetRainLightSlot, MAX_WET_RAIN_LIGHTS,
};

pub struct RenderingPlugin;

impl Plugin for RenderingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ActiveLightingState>()
            .add_systems(Startup, setup_trackmania_lighting)
            .add_systems(Update, sync_weather_lighting_and_rain_lights);
    }
}
