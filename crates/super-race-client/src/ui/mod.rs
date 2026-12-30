pub mod career;
pub mod director_panel;
pub mod home;
pub mod hud;
pub mod pre_race;
pub mod quick_race;
pub mod settings_modal;
pub mod theme;

use bevy::prelude::*;

use crate::AppState;

pub use settings_modal::SettingsModalState;

pub struct UiPlugin;

impl Plugin for UiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SettingsModalState>()
            .init_resource::<quick_race::QuickRaceUiState>()
            .init_resource::<pre_race::PreRaceUiState>()
            .init_resource::<career::CareerUiState>()
            .add_systems(OnEnter(AppState::Home), home::spawn_home_ui)
            .add_systems(OnExit(AppState::Home), home::despawn_home_ui)
            .add_systems(
                OnEnter(AppState::QuickRaceSetup),
                quick_race::enter_quick_race,
            )
            .add_systems(
                OnExit(AppState::QuickRaceSetup),
                quick_race::despawn_quick_race_ui,
            )
            .add_systems(OnEnter(AppState::PreRaceStrategy), pre_race::enter_pre_race)
            .add_systems(
                OnExit(AppState::PreRaceStrategy),
                pre_race::despawn_pre_race_ui,
            )
            .add_systems(OnEnter(AppState::CareerCreator), career::enter_career_ui)
            .add_systems(OnExit(AppState::CareerCreator), career::despawn_career_ui)
            .add_systems(OnEnter(AppState::CareerHub), career::enter_career_ui)
            .add_systems(OnExit(AppState::CareerHub), career::despawn_career_ui)
            .add_systems(OnEnter(AppState::WeekendHub), career::enter_career_ui)
            .add_systems(OnExit(AppState::WeekendHub), career::despawn_career_ui)
            .add_systems(OnEnter(AppState::Racing), hud::spawn_hud)
            .add_systems(OnExit(AppState::Racing), hud::despawn_hud)
            .add_systems(OnEnter(AppState::Paused), hud::spawn_pause_menu)
            .add_systems(OnExit(AppState::Paused), hud::despawn_pause_menu)
            .add_systems(
                Update,
                (
                    home::handle_home_buttons,
                    quick_race::sync_quick_race_ui.run_if(in_state(AppState::QuickRaceSetup)),
                    quick_race::handle_quick_race_buttons
                        .run_if(in_state(AppState::QuickRaceSetup)),
                    pre_race::sync_pre_race_ui.run_if(in_state(AppState::PreRaceStrategy)),
                    pre_race::handle_pre_race_buttons.run_if(in_state(AppState::PreRaceStrategy)),
                    career::sync_career_creator_ui.run_if(in_state(AppState::CareerCreator)),
                    career::sync_career_hub_ui.run_if(in_state(AppState::CareerHub)),
                    career::sync_weekend_hub_ui.run_if(in_state(AppState::WeekendHub)),
                    career::handle_career_buttons,
                    hud::handle_pause_toggle,
                    hud::handle_pause_buttons,
                    hud::update_hud_values.run_if(in_state(AppState::Racing)),
                    director_panel::handle_director_buttons.run_if(in_state(AppState::Racing)),
                    director_panel::update_player_team_radio_banner
                        .run_if(in_state(AppState::Racing)),
                    settings_modal::sync_settings_modal,
                    settings_modal::handle_settings_buttons,
                ),
            );
    }
}
