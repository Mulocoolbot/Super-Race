#![allow(dead_code)]

use bevy::pbr::{ExtendedMaterial, MaterialExtension};
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderRef, ShaderType};

use crate::sim_bridge::SimFrameBridge;

pub const DYNAMIC_ASPHALT_SHADER: &str = "shaders/dynamic_asphalt.wgsl";
pub const CROWD_INSTANCED_SHADER: &str = "shaders/crowd_instanced.wgsl";

#[derive(Debug, Clone, Copy, ShaderType, Reflect)]
pub struct AsphaltWeatherUniform {
    pub track_wetness: f32,
    pub drying_line_progress: f32,
    pub rubber_level: f32,
    pub rain_intensity: f32,
    pub elapsed_time: f32,
    pub _pad0: f32,
    pub _pad1: f32,
    pub _pad2: f32,
}

impl Default for AsphaltWeatherUniform {
    fn default() -> Self {
        Self {
            track_wetness: 0.0,
            drying_line_progress: 1.0,
            rubber_level: 0.55,
            rain_intensity: 0.0,
            elapsed_time: 0.0,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct AsphaltMaterialExtension {
    #[uniform(100)]
    pub weather: AsphaltWeatherUniform,
}

impl MaterialExtension for AsphaltMaterialExtension {
    fn fragment_shader() -> ShaderRef {
        DYNAMIC_ASPHALT_SHADER.into()
    }
}

pub type DynamicAsphaltMaterial = ExtendedMaterial<StandardMaterial, AsphaltMaterialExtension>;

#[derive(Debug, Clone, Copy, ShaderType, Reflect, Default)]
pub struct CrowdAnimUniform {
    pub elapsed_time: f32,
    pub hype_level: f32,
    pub _pad0: f32,
    pub _pad1: f32,
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct CrowdMaterialExtension {
    #[uniform(100)]
    pub anim: CrowdAnimUniform,
}

impl MaterialExtension for CrowdMaterialExtension {
    fn vertex_shader() -> ShaderRef {
        CROWD_INSTANCED_SHADER.into()
    }
}

pub type CrowdInstancedMaterial = ExtendedMaterial<StandardMaterial, CrowdMaterialExtension>;

#[derive(Resource, Default)]
pub struct SharedDynamicMaterials {
    pub asphalt_handle: Option<Handle<DynamicAsphaltMaterial>>,
    pub crowd_handle: Option<Handle<CrowdInstancedMaterial>>,
}

pub fn sync_asphalt_and_crowd_uniforms(
    time: Res<Time>,
    bridge: Res<SimFrameBridge>,
    shared: Res<SharedDynamicMaterials>,
    mut asphalt_mats: ResMut<Assets<DynamicAsphaltMaterial>>,
    mut crowd_mats: ResMut<Assets<CrowdInstancedMaterial>>,
) {
    let w = &bridge.curr_frame.weather;
    let elapsed = time.elapsed_secs();
    let rubber =
        (0.35 + (bridge.curr_frame.race_time_sec as f32 / 900.0).clamp(0.0, 0.60)).min(1.0);

    if let Some(handle) = &shared.asphalt_handle {
        if let Some(mat) = asphalt_mats.get_mut(handle) {
            mat.extension.weather = AsphaltWeatherUniform {
                track_wetness: w.track_wetness,
                drying_line_progress: w.drying_line_factor,
                rubber_level: rubber,
                rain_intensity: w.rain_intensity,
                elapsed_time: elapsed,
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            };
        }
    }

    if let Some(handle) = &shared.crowd_handle {
        if let Some(mat) = crowd_mats.get_mut(handle) {
            let hype = if bridge.curr_frame.cars.iter().any(|c| c.drs_active) {
                0.72
            } else if !bridge.curr_frame.crash.damage_events.is_empty() {
                1.0
            } else {
                0.35
            };
            mat.extension.anim = CrowdAnimUniform {
                elapsed_time: elapsed,
                hype_level: hype,
                _pad0: 0.0,
                _pad1: 0.0,
            };
        }
    }
}
