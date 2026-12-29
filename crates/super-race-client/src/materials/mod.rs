pub mod asphalt;

use bevy::prelude::*;

pub use asphalt::{
    sync_asphalt_and_crowd_uniforms, AsphaltMaterialExtension, AsphaltWeatherUniform,
    CrowdAnimUniform, CrowdInstancedMaterial, CrowdMaterialExtension, DynamicAsphaltMaterial,
    SharedDynamicMaterials,
};

pub struct DynamicMaterialsPlugin;

impl Plugin for DynamicMaterialsPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            MaterialPlugin::<DynamicAsphaltMaterial>::default(),
            MaterialPlugin::<CrowdInstancedMaterial>::default(),
        ))
        .init_resource::<SharedDynamicMaterials>()
        .add_systems(Update, sync_asphalt_and_crowd_uniforms);
    }
}
