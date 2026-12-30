pub mod biome_props;
pub mod lighting;

use bevy::prelude::*;

pub use biome_props::{sync_biome_props_for_track, BiomePropInstance, BiomePropsState};
pub use lighting::{
    interpolate_twilight_to_night, setup_trackmania_lighting,
    sync_weather_lighting_and_rain_lights, ActiveLightingState, LightingPreset,
    SunDirectionalLight, WetRainLightSlot, MAX_WET_RAIN_LIGHTS,
};

pub struct RenderingPlugin;

impl Plugin for RenderingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ActiveLightingState>()
            .init_resource::<BiomePropsState>()
            .add_systems(Startup, setup_trackmania_lighting)
            .add_systems(
                Update,
                (
                    sync_weather_lighting_and_rain_lights,
                    sync_biome_props_for_track,
                ),
            );
    }
}
