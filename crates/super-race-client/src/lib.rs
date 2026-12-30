pub mod assets_loader;
pub mod camera;
pub mod cockpit;
pub mod crash_fx;
pub mod culling;
pub mod fx;
pub mod i18n;
pub mod materials;
pub mod rendering;
pub mod session;
pub mod settings;
pub mod sim_bridge;
pub mod ui;

use bevy::asset::AssetPlugin;
use bevy::prelude::*;
use bevy::window::{PresentMode, WindowResolution};

use assets_loader::{resolve_assets_dir, AssetLoaderPlugin, AssetManifest, ResolvedAssets};
use camera::CameraRigPlugin;
use cockpit::HeroCockpitPlugin;
use crash_fx::CrashFxPlugin;
use culling::CullingPlugin;
use fx::DynamicFxPlugin;
use i18n::I18nPlugin;
use materials::DynamicMaterialsPlugin;
use rendering::RenderingPlugin;
use session::SessionPlugin;
use settings::{SettingsPlugin, UserSettingsResource};
use sim_bridge::SimBridgePlugin;
use ui::UiPlugin;

#[derive(States, Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AppState {
    #[default]
    Home,
    QuickRaceSetup,
    PreRaceStrategy,
    CareerCreator,
    CareerHub,
    WeekendHub,
    Racing,
    Paused,
    RaceResults,
}

pub fn build_app() -> App {
    let assets_root = resolve_assets_dir().unwrap_or_else(|e| panic!("{e}"));
    let manifest = AssetManifest::load(&assets_root).ok();
    let settings_res = UserSettingsResource::default();
    let render_scale = settings_res.settings.graphics.render_scale;
    let vsync = settings_res.settings.graphics.vsync;
    let width = (1280.0 * render_scale).max(832.0);
    let height = (720.0 * render_scale).max(468.0);

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(AssetPlugin {
                file_path: assets_root.to_string_lossy().to_string(),
                ..default()
            })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Super Race".to_string(),
                    resolution: WindowResolution::new(width, height),
                    present_mode: if vsync {
                        PresentMode::AutoVsync
                    } else {
                        PresentMode::AutoNoVsync
                    },
                    ..default()
                }),
                ..default()
            }),
    )
    .insert_resource(ResolvedAssets {
        root: assets_root,
        manifest,
    })
    .insert_resource(settings_res)
    .init_state::<AppState>()
    .add_plugins((
        AssetLoaderPlugin,
        SettingsPlugin,
        I18nPlugin,
        SessionPlugin,
        SimBridgePlugin,
        DynamicMaterialsPlugin,
        RenderingPlugin,
        CullingPlugin,
        CameraRigPlugin,
        HeroCockpitPlugin,
        DynamicFxPlugin,
        CrashFxPlugin,
        UiPlugin,
    ));

    app
}
