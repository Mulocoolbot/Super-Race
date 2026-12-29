use bevy::app::AppExit;
use bevy::prelude::*;

use crate::sim_bridge::SimFrameBridge;
use crate::AppState;

use super::settings_modal::SettingsModalState;
use super::theme::{
    action_button, localized_label, COLOR_ACCENT, COLOR_BORDER, COLOR_CANVAS_SCRIM, COLOR_SURFACE,
    COLOR_TEXT_MUTED, COLOR_TEXT_PRIMARY,
};

#[derive(Component)]
pub struct HomeRoot;

#[derive(Component)]
pub struct CareerStubRoot;

#[derive(Component)]
pub enum HomeAction {
    QuickRace,
    CareerMode,
    Settings,
    Quit,
    BackToHome,
}

pub fn spawn_home_ui(mut commands: Commands) {
    commands
        .spawn((
            Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                padding: UiRect::all(Val::Px(48.0)),
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::SpaceBetween,
                ..default()
            },
            BackgroundColor(COLOR_CANVAS_SCRIM),
            HomeRoot,
        ))
        .with_children(|root| {
            root.spawn(Node {
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(8.0),
                ..default()
            })
            .with_children(|head| {
                localized_label(head, "meta.app_title", 54.0, COLOR_TEXT_PRIMARY);
                localized_label(head, "meta.app_subtitle", 16.0, COLOR_TEXT_MUTED);
                head.spawn((
                    Node {
                        margin: UiRect::top(Val::Px(12.0)),
                        padding: UiRect::axes(Val::Px(12.0), Val::Px(6.0)),
                        border: UiRect::all(Val::Px(1.0)),
                        align_self: AlignSelf::FlexStart,
                        ..default()
                    },
                    BackgroundColor(COLOR_SURFACE),
                    BorderColor(COLOR_ACCENT),
                    BorderRadius::all(Val::Px(6.0)),
                ))
                .with_children(|chip| {
                    localized_label(chip, "home.circuit_monza", 13.0, COLOR_TEXT_PRIMARY);
                });
            });

            root.spawn((
                Node {
                    padding: UiRect::all(Val::Px(24.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(12.0),
                    align_self: AlignSelf::FlexStart,
                    ..default()
                },
                BackgroundColor(COLOR_SURFACE),
                BorderColor(COLOR_BORDER),
                BorderRadius::all(Val::Px(14.0)),
            ))
            .with_children(|panel| {
                localized_label(panel, "home.grid_summary", 13.0, COLOR_TEXT_MUTED);
                action_button(panel, HomeAction::QuickRace, "home.quick_race", true);
                action_button(panel, HomeAction::CareerMode, "home.career_mode", false);
                action_button(panel, HomeAction::Settings, "home.settings", false);
                action_button(panel, HomeAction::Quit, "home.quit", false);
            });
        });
}

pub fn despawn_home_ui(mut commands: Commands, q: Query<Entity, With<HomeRoot>>) {
    for e in &q {
        commands.entity(e).despawn_recursive();
    }
}

pub fn spawn_career_stub_ui(mut commands: Commands) {
    commands
        .spawn((
            Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(COLOR_CANVAS_SCRIM),
            CareerStubRoot,
        ))
        .with_children(|root| {
            root.spawn((
                Node {
                    width: Val::Px(460.0),
                    padding: UiRect::all(Val::Px(32.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(16.0),
                    ..default()
                },
                BackgroundColor(COLOR_SURFACE),
                BorderColor(COLOR_BORDER),
                BorderRadius::all(Val::Px(14.0)),
            ))
            .with_children(|card| {
                localized_label(card, "home.career_stub_badge", 12.0, COLOR_ACCENT);
                localized_label(card, "home.career_stub_title", 28.0, COLOR_TEXT_PRIMARY);
                localized_label(card, "home.career_stub_body", 15.0, COLOR_TEXT_MUTED);
                action_button(card, HomeAction::BackToHome, "common.back", true);
            });
        });
}

pub fn despawn_career_stub_ui(mut commands: Commands, q: Query<Entity, With<CareerStubRoot>>) {
    for e in &q {
        commands.entity(e).despawn_recursive();
    }
}

#[allow(clippy::type_complexity)]
pub fn handle_home_buttons(
    interactions: Query<(&Interaction, &HomeAction), (Changed<Interaction>, With<Button>)>,
    mut next_state: ResMut<NextState<AppState>>,
    mut modal: ResMut<SettingsModalState>,
    mut bridge: ResMut<SimFrameBridge>,
    mut exit: EventWriter<AppExit>,
) {
    for (interaction, action) in &interactions {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match action {
            HomeAction::QuickRace => {
                modal.open = false;
                let seed = bridge.session_seed.wrapping_add(1);
                bridge.restart_quick_race(seed);
                next_state.set(AppState::Racing);
            }
            HomeAction::CareerMode => {
                modal.open = false;
                next_state.set(AppState::CareerStub);
            }
            HomeAction::Settings => {
                modal.open = true;
            }
            HomeAction::Quit => {
                exit.send(AppExit::Success);
            }
            HomeAction::BackToHome => {
                next_state.set(AppState::Home);
            }
        }
    }
}
