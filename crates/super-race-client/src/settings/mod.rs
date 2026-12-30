pub mod apply;
pub mod persistence;
pub mod schema;

use bevy::prelude::*;

pub use apply::{apply_settings_realtime, MainRaceCamera, SettingsApplied, UserSettingsResource};
pub use persistence::{default_settings_path, load_settings_from_path, save_settings_atomic};
pub use schema::{
    AntiAliasingMode, DisplayMode, DrawDistanceTier, FrameRateCap, GraphicsPreset,
    GraphicsSettings, LanguageCode, LanguageSettings, MirrorMode, ShadowQuality, SoundSettings,
    UserSettings, MAX_RENDER_SCALE, MAX_SETTINGS_FILE_BYTES, MIN_RENDER_SCALE,
    SETTINGS_SCHEMA_VERSION,
};

pub struct SettingsPlugin;

impl Plugin for SettingsPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<UserSettingsResource>() {
            app.init_resource::<UserSettingsResource>();
        }
        app.add_event::<SettingsApplied>()
            .add_systems(Update, apply_settings_realtime);
    }
}
