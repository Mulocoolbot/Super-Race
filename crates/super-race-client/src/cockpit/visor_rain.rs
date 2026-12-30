#![allow(dead_code)]

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderRef, ShaderType};
use bevy::ui::UiMaterialPlugin;

use crate::camera::CameraRig;
use crate::sim_bridge::SimFrameBridge;

pub const VISOR_RAIN_SHADER: &str = "shaders/visor_rain.wgsl";

#[derive(Debug, Clone, Copy, ShaderType, Reflect, Default)]
pub struct VisorRainUniform {
    pub rain_intensity: f32,
    pub spray_exposure: f32,
    pub speed_norm: f32,
    pub lateral_g: f32,
    pub elapsed_time: f32,
    pub sun_elevation: f32,
    pub _pad0: f32,
    pub _pad1: f32,
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct VisorRainMaterial {
    #[uniform(0)]
    pub params: VisorRainUniform,
}

impl UiMaterial for VisorRainMaterial {
    fn fragment_shader() -> ShaderRef {
        VISOR_RAIN_SHADER.into()
    }
}

#[derive(Component)]
pub struct VisorRainOverlay;

#[derive(Resource, Default)]
pub struct VisorRainState {
    pub material_handle: Option<Handle<VisorRainMaterial>>,
}

pub fn setup_visor_rain_overlay(
    mut commands: Commands,
    mut mats: ResMut<Assets<VisorRainMaterial>>,
    mut state: ResMut<VisorRainState>,
) {
    let handle = mats.add(VisorRainMaterial {
        params: VisorRainUniform::default(),
    });
    state.material_handle = Some(handle.clone());
    commands.spawn((
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            top: Val::Px(0.0),
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            ..default()
        },
        ZIndex(-10),
        PickingBehavior::IGNORE,
        Visibility::Hidden,
        MaterialNode(handle),
        VisorRainOverlay,
    ));
}

pub fn sync_visor_rain_overlay(
    time: Res<Time>,
    rig: Res<CameraRig>,
    bridge: Res<SimFrameBridge>,
    state: Res<VisorRainState>,
    mut mats: ResMut<Assets<VisorRainMaterial>>,
    mut overlay_q: Query<&mut Visibility, With<VisorRainOverlay>>,
) {
    let Ok(mut vis) = overlay_q.get_single_mut() else {
        return;
    };
    let in_cockpit = rig.driver_head_hidden;
    let rain = bridge.curr_frame.weather.rain_intensity;
    let focus = rig.focus_car_id.min(sim_core::NUM_CARS - 1);
    let spray = if bridge.curr_frame.weather.track_wetness > 0.15
        && bridge.curr_frame.cars[focus].interval_ahead_sec < 2.2
    {
        bridge.curr_frame.weather.track_wetness * 0.65
    } else {
        0.0
    };
    let active = in_cockpit && (rain + spray) >= 0.02;
    let target = if active {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    if *vis != target {
        *vis = target;
    }
    if !active {
        return;
    }
    if let Some(handle) = &state.material_handle {
        if let Some(mat) = mats.get_mut(handle) {
            let car = &bridge.curr_frame.cars[focus];
            let imp = &bridge.curr_frame.crash.impacts[focus];
            mat.params = VisorRainUniform {
                rain_intensity: rain,
                spray_exposure: spray,
                speed_norm: (car.speed_mps / 95.0).clamp(0.0, 1.0),
                lateral_g: (imp.impact_g_local[0] / 5.0).clamp(-1.0, 1.0),
                elapsed_time: time.elapsed_secs(),
                sun_elevation: bridge.track.environment.sun_elevation_start_deg,
                _pad0: 0.0,
                _pad1: 0.0,
            };
        }
    }
}

pub struct VisorRainPlugin;

impl Plugin for VisorRainPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(UiMaterialPlugin::<VisorRainMaterial>::default())
            .init_resource::<VisorRainState>()
            .add_systems(Startup, setup_visor_rain_overlay)
            .add_systems(Update, sync_visor_rain_overlay);
    }
}
