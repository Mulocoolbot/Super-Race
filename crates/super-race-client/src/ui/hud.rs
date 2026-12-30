use bevy::prelude::*;
use sim_core::{MarshalState, TrackFlag, NUM_CARS};

use crate::camera::{CameraMode, CameraRig};
use crate::i18n::{ArgValue, LocalizedArgs, LocalizedText};
use crate::sim_bridge::SimFrameBridge;
use crate::AppState;

use super::settings_modal::SettingsModalState;
use super::theme::{
    action_button, localized_label, COLOR_ACCENT, COLOR_BORDER, COLOR_CANVAS_SCRIM,
    COLOR_FLAG_GREEN, COLOR_SURFACE, COLOR_TEXT_MUTED, COLOR_TEXT_PRIMARY, COLOR_WARNING_YELLOW,
};

#[derive(Component)]
pub struct HudRoot;

#[derive(Component)]
pub struct HudLapText;

#[derive(Component)]
pub struct HudPosText;

#[derive(Component)]
pub struct HudSpeedText;

#[derive(Component)]
pub struct HudTempText;

#[derive(Component)]
pub struct HudCamText;

#[derive(Component)]
pub struct HudBannerText;

#[derive(Component)]
pub struct PauseRoot;

#[derive(Component)]
pub enum PauseAction {
    Resume,
    Settings,
    MainMenu,
}

pub fn spawn_hud(mut commands: Commands) {
    commands
        .spawn((
            Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                padding: UiRect::all(Val::Px(22.0)),
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::SpaceBetween,
                ..default()
            },
            HudRoot,
        ))
        .with_children(|root| {
            // Top bar: Race Control banner + Lap / Position / Track Temp
            root.spawn(Node {
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::FlexStart,
                width: Val::Percent(100.0),
                ..default()
            })
            .with_children(|top| {
                top.spawn((
                    Node {
                        padding: UiRect::axes(Val::Px(14.0), Val::Px(8.0)),
                        border: UiRect::all(Val::Px(1.0)),
                        column_gap: Val::Px(18.0),
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    BackgroundColor(COLOR_SURFACE),
                    BorderColor(COLOR_BORDER),
                    BorderRadius::all(Val::Px(8.0)),
                ))
                .with_children(|box_l| {
                    box_l.spawn((
                        Text::new(""),
                        TextFont {
                            font_size: 18.0,
                            ..default()
                        },
                        TextColor(COLOR_ACCENT),
                        LocalizedText::new("hud.position_value"),
                        HudPosText,
                    ));
                    box_l.spawn((
                        Text::new(""),
                        TextFont {
                            font_size: 16.0,
                            ..default()
                        },
                        TextColor(COLOR_TEXT_PRIMARY),
                        LocalizedText::new("hud.lap_counter"),
                        HudLapText,
                    ));
                    box_l.spawn((
                        Text::new(""),
                        TextFont {
                            font_size: 14.0,
                            ..default()
                        },
                        TextColor(COLOR_TEXT_MUTED),
                        LocalizedText::new("hud.track_temp_c"),
                        HudTempText,
                    ));
                    localized_label(box_l, "director.timing_title", 11.0, COLOR_TEXT_MUTED);
                    localized_label(box_l, "director.radar_compact", 11.0, COLOR_TEXT_MUTED);
                });

                top.spawn(Node {
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(8.0),
                    align_items: AlignItems::FlexEnd,
                    ..default()
                })
                .with_children(|right_col| {
                    right_col
                        .spawn((
                            Node {
                                padding: UiRect::axes(Val::Px(14.0), Val::Px(8.0)),
                                border: UiRect::all(Val::Px(1.0)),
                                ..default()
                            },
                            BackgroundColor(COLOR_SURFACE),
                            BorderColor(COLOR_FLAG_GREEN),
                            BorderRadius::all(Val::Px(8.0)),
                        ))
                        .with_children(|banner| {
                            banner.spawn((
                                Text::new(""),
                                TextFont {
                                    font_size: 13.0,
                                    ..default()
                                },
                                TextColor(COLOR_FLAG_GREEN),
                                LocalizedText::new("race_control.flag_green"),
                                HudBannerText,
                            ));
                        });
                    super::director_panel::spawn_radio_banner(right_col);
                });
            });

            // Bottom bar: Speed telemetry + Director panel + Camera mode badge & hints
            root.spawn(Node {
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::FlexEnd,
                width: Val::Percent(100.0),
                ..default()
            })
            .with_children(|bot| {
                bot.spawn((
                    Node {
                        padding: UiRect::axes(Val::Px(16.0), Val::Px(10.0)),
                        border: UiRect::all(Val::Px(1.0)),
                        column_gap: Val::Px(16.0),
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    BackgroundColor(COLOR_SURFACE),
                    BorderColor(COLOR_BORDER),
                    BorderRadius::all(Val::Px(8.0)),
                ))
                .with_children(|spd| {
                    spd.spawn((
                        Text::new(""),
                        TextFont {
                            font_size: 22.0,
                            ..default()
                        },
                        TextColor(COLOR_TEXT_PRIMARY),
                        LocalizedText::new("hud.speed_kmh"),
                        HudSpeedText,
                    ));
                });

                super::director_panel::spawn_director_panel(bot);

                bot.spawn((
                    Node {
                        padding: UiRect::axes(Val::Px(14.0), Val::Px(8.0)),
                        border: UiRect::all(Val::Px(1.0)),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(4.0),
                        align_items: AlignItems::FlexEnd,
                        ..default()
                    },
                    BackgroundColor(COLOR_SURFACE),
                    BorderColor(COLOR_BORDER),
                    BorderRadius::all(Val::Px(8.0)),
                ))
                .with_children(|cam| {
                    cam.spawn((
                        Text::new(""),
                        TextFont {
                            font_size: 14.0,
                            ..default()
                        },
                        TextColor(COLOR_TEXT_PRIMARY),
                        LocalizedText::new("camera.mode_third_wide"),
                        HudCamText,
                    ));
                    localized_label(cam, "camera.hint_cycle", 11.0, COLOR_TEXT_MUTED);
                });
            });
        });
}

pub fn despawn_hud(mut commands: Commands, q: Query<Entity, With<HudRoot>>) {
    for e in &q {
        commands.entity(e).despawn_recursive();
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn update_hud_values(
    bridge: Res<SimFrameBridge>,
    rig: Res<CameraRig>,
    mut lap_q: Query<&mut LocalizedText, With<HudLapText>>,
    mut pos_q: Query<&mut LocalizedText, (With<HudPosText>, Without<HudLapText>)>,
    mut spd_q: Query<
        &mut LocalizedText,
        (With<HudSpeedText>, Without<HudLapText>, Without<HudPosText>),
    >,
    mut tmp_q: Query<
        &mut LocalizedText,
        (
            With<HudTempText>,
            Without<HudLapText>,
            Without<HudPosText>,
            Without<HudSpeedText>,
        ),
    >,
    mut cam_q: Query<
        &mut LocalizedText,
        (
            With<HudCamText>,
            Without<HudLapText>,
            Without<HudPosText>,
            Without<HudSpeedText>,
            Without<HudTempText>,
        ),
    >,
    mut ban_q: Query<
        (&mut LocalizedText, &mut TextColor),
        (
            With<HudBannerText>,
            Without<HudLapText>,
            Without<HudPosText>,
            Without<HudSpeedText>,
            Without<HudTempText>,
            Without<HudCamText>,
        ),
    >,
) {
    let focus = rig.focus_car_id.min(NUM_CARS - 1);
    let car = &bridge.curr_frame.cars[focus];

    if let Ok(mut lt) = lap_q.get_single_mut() {
        *lt = LocalizedText::with_args(
            "hud.lap_counter",
            LocalizedArgs::empty()
                .with("current", ArgValue::Uint(car.lap as u32))
                .with("total", ArgValue::Uint(bridge.curr_frame.total_laps as u32)),
        );
    }
    if let Ok(mut lt) = pos_q.get_single_mut() {
        *lt = LocalizedText::with_args(
            "hud.position_value",
            LocalizedArgs::empty().with("pos", ArgValue::Uint(car.position as u32)),
        );
    }
    if let Ok(mut lt) = spd_q.get_single_mut() {
        let kmh = (car.speed_mps * 3.6).round() as u32;
        *lt = LocalizedText::with_args(
            "hud.speed_kmh",
            LocalizedArgs::empty().with("speed", ArgValue::Uint(kmh)),
        );
    }
    if let Ok(mut lt) = tmp_q.get_single_mut() {
        let tenths = (bridge.curr_frame.track_temp_c * 10.0).round() as i32;
        *lt = LocalizedText::with_args(
            "hud.track_temp_c",
            LocalizedArgs::empty().with("temp", ArgValue::FixedTenths(tenths)),
        );
    }
    if let Ok(mut lt) = cam_q.get_single_mut() {
        let key = if rig.mode == CameraMode::Broadcast {
            rig.sub_mode.locale_key()
        } else {
            rig.mode.locale_key()
        };
        *lt = LocalizedText::new(key);
    }
    if let Ok((mut lt, mut col)) = ban_q.get_single_mut() {
        let active_marshals = bridge
            .curr_frame
            .crash
            .marshals
            .as_slice()
            .iter()
            .filter(|m| m.state != MarshalState::IdleAtPost)
            .count() as u32;
        if active_marshals > 0 {
            *lt = LocalizedText::with_args(
                "race_control.marshal_clearing",
                LocalizedArgs::empty().with("count", ArgValue::Uint(active_marshals)),
            );
            col.0 = COLOR_WARNING_YELLOW;
        } else {
            let (fk, fc) = match bridge.curr_frame.race_control.flags.global {
                TrackFlag::Green => ("race_control.flag_green", COLOR_FLAG_GREEN),
                TrackFlag::Yellow => ("race_control.flag_yellow", COLOR_WARNING_YELLOW),
                TrackFlag::Vsc => ("race_control.flag_vsc", COLOR_WARNING_YELLOW),
                TrackFlag::SafetyCar => ("race_control.flag_safety_car", COLOR_WARNING_YELLOW),
                TrackFlag::RedFlag => ("race_control.flag_red", COLOR_ACCENT),
                TrackFlag::Checkered => ("race_control.flag_checkered", COLOR_TEXT_PRIMARY),
            };
            *lt = LocalizedText::new(fk);
            col.0 = fc;
        }
    }
}

pub fn handle_pause_toggle(
    keys: Res<ButtonInput<KeyCode>>,
    state: Res<State<AppState>>,
    mut next_state: ResMut<NextState<AppState>>,
    mut modal: ResMut<SettingsModalState>,
) {
    if !keys.just_pressed(KeyCode::Escape) {
        return;
    }
    if modal.open {
        modal.open = false;
        return;
    }
    match state.get() {
        AppState::Racing => next_state.set(AppState::Paused),
        AppState::Paused => next_state.set(AppState::Racing),
        AppState::QuickRaceSetup
        | AppState::PreRaceStrategy
        | AppState::CareerCreator
        | AppState::CareerHub
        | AppState::WeekendHub
        | AppState::RaceResults => next_state.set(AppState::Home),
        AppState::Home => {}
    }
}

pub fn spawn_pause_menu(mut commands: Commands) {
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(0.0),
                top: Val::Px(0.0),
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            ZIndex(10),
            BackgroundColor(COLOR_CANVAS_SCRIM),
            PauseRoot,
        ))
        .with_children(|bg| {
            bg.spawn((
                Node {
                    padding: UiRect::all(Val::Px(28.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(12.0),
                    align_items: AlignItems::Center,
                    ..default()
                },
                BackgroundColor(COLOR_SURFACE),
                BorderColor(COLOR_BORDER),
                BorderRadius::all(Val::Px(14.0)),
            ))
            .with_children(|card| {
                localized_label(card, "hud.pause_title", 26.0, COLOR_TEXT_PRIMARY);
                action_button(card, PauseAction::Resume, "hud.resume_race", true);
                action_button(card, PauseAction::Settings, "hud.open_settings", false);
                action_button(card, PauseAction::MainMenu, "hud.return_home", false);
            });
        });
}

pub fn despawn_pause_menu(mut commands: Commands, q: Query<Entity, With<PauseRoot>>) {
    for e in &q {
        commands.entity(e).despawn_recursive();
    }
}

#[allow(clippy::type_complexity)]
pub fn handle_pause_buttons(
    interactions: Query<(&Interaction, &PauseAction), (Changed<Interaction>, With<Button>)>,
    mut next_state: ResMut<NextState<AppState>>,
    mut modal: ResMut<SettingsModalState>,
) {
    for (interaction, action) in &interactions {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match action {
            PauseAction::Resume => {
                modal.open = false;
                next_state.set(AppState::Racing);
            }
            PauseAction::Settings => {
                modal.open = true;
            }
            PauseAction::MainMenu => {
                modal.open = false;
                next_state.set(AppState::Home);
            }
        }
    }
}
