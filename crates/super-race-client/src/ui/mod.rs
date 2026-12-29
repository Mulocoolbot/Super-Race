pub mod home;
pub mod hud;
pub mod settings_modal;
pub mod theme;

use bevy::prelude::*;

use crate::AppState;

pub use settings_modal::SettingsModalState;

pub struct UiPlugin;

impl Plugin for UiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SettingsModalState>()
            .add_systems(OnEnter(AppState::Home), home::spawn_home_ui)
            .add_systems(OnExit(AppState::Home), home::despawn_home_ui)
            .add_systems(OnEnter(AppState::CareerStub), home::spawn_career_stub_ui)
            .add_systems(OnExit(AppState::CareerStub), home::despawn_career_stub_ui)
            .add_systems(OnEnter(AppState::Racing), hud::spawn_hud)
            .add_systems(OnExit(AppState::Racing), hud::despawn_hud)
            .add_systems(OnEnter(AppState::Paused), hud::spawn_pause_menu)
            .add_systems(OnExit(AppState::Paused), hud::despawn_pause_menu)
            .add_systems(
                Update,
                (
                    home::handle_home_buttons,
                    hud::handle_pause_toggle,
                    hud::handle_pause_buttons,
                    hud::update_hud_values.run_if(in_state(AppState::Racing)),
                    settings_modal::sync_settings_modal,
                    settings_modal::handle_settings_buttons,
                ),
            );
    }
}
