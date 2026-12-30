use bevy::prelude::*;
use sim_core::{Difficulty, LapPreset, WeatherPreset, NUM_CARS};

use crate::i18n::{ArgValue, LocalizedArgs, LocalizedText};
use crate::session::SessionState;
use crate::AppState;

use super::theme::{
    action_button, localized_label, COLOR_ACCENT, COLOR_BORDER, COLOR_CANVAS_SCRIM, COLOR_SURFACE,
    COLOR_SURFACE_ELEVATED, COLOR_TEXT_MUTED, COLOR_TEXT_PRIMARY,
};

#[derive(Component)]
pub struct QuickRaceRoot;

#[derive(Resource, Default)]
pub struct QuickRaceUiState {
    pub dirty: bool,
}

#[derive(Component)]
pub enum QuickRaceAction {
    StepCircuit(i32),
    StepDriver(i32),
    CycleLapPreset,
    CycleDifficulty,
    ToggleSessionMode,
    CycleWeatherPreset,
    ToggleDynamicWeather,
    NextStrategy,
    Back,
}

pub fn enter_quick_race(mut ui: ResMut<QuickRaceUiState>) {
    ui.dirty = true;
}

pub fn sync_quick_race_ui(
    mut commands: Commands,
    mut ui: ResMut<QuickRaceUiState>,
    session: Res<SessionState>,
    roots: Query<Entity, With<QuickRaceRoot>>,
) {
    if !ui.dirty && !session.is_changed() {
        return;
    }
    ui.dirty = false;
    for e in &roots {
        commands.entity(e).despawn_recursive();
    }
    spawn_quick_race(&mut commands, &session);
}

pub fn despawn_quick_race_ui(mut commands: Commands, roots: Query<Entity, With<QuickRaceRoot>>) {
    for e in &roots {
        commands.entity(e).despawn_recursive();
    }
}

fn spawn_quick_race(commands: &mut Commands, session: &SessionState) {
    let rnd = session.current_round();
    let gp_key: &'static str = leak_static_key(&rnd.gp_name_key);
    let lap_key = match session.lap_preset {
        LapPreset::Laps5 => "quick_race.preset_5",
        LapPreset::Laps7 => "quick_race.preset_7",
        LapPreset::Laps10 => "quick_race.preset_10",
        LapPreset::Laps15 => "quick_race.preset_15",
        LapPreset::Full => "quick_race.preset_full",
    };
    let diff_key = match session.difficulty {
        Difficulty::Easy => "quick_race.diff_easy",
        Difficulty::Medium => "quick_race.diff_medium",
        Difficulty::Hard => "quick_race.diff_hard",
    };
    let mode_key = if session.full_weekend {
        "quick_race.mode_full_weekend"
    } else {
        "quick_race.mode_race_only"
    };
    let wx_key = match session.weather_preset {
        None => "quick_race.weather_auto",
        Some(WeatherPreset::Normal) => "quick_race.weather_normal",
        Some(WeatherPreset::Hot) => "quick_race.weather_hot",
        Some(WeatherPreset::Cold) => "quick_race.weather_cold",
        Some(WeatherPreset::Rain) => "quick_race.weather_rain",
    };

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
            QuickRaceRoot,
        ))
        .with_children(|bg| {
            bg.spawn((
                Node {
                    width: Val::Px(680.0),
                    padding: UiRect::all(Val::Px(28.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(12.0),
                    ..default()
                },
                BackgroundColor(COLOR_SURFACE),
                BorderColor(COLOR_BORDER),
                BorderRadius::all(Val::Px(14.0)),
            ))
            .with_children(|card| {
                localized_label(card, "quick_race.title", 28.0, COLOR_TEXT_PRIMARY);
                card.spawn(Node {
                    column_gap: Val::Px(16.0),
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::SpaceBetween,
                    ..default()
                })
                .with_children(|row| {
                    localized_label(row, "quick_race.select_circuit", 14.0, COLOR_TEXT_MUTED);
                    row.spawn(Node {
                        column_gap: Val::Px(8.0),
                        align_items: AlignItems::Center,
                        ..default()
                    })
                    .with_children(|sel| {
                        chip_btn(sel, QuickRaceAction::StepCircuit(-1), "common.prev", false);
                        localized_label(sel, gp_key, 15.0, COLOR_TEXT_PRIMARY);
                        chip_btn(sel, QuickRaceAction::StepCircuit(1), "common.next", false);
                    });
                });

                card.spawn(Node {
                    column_gap: Val::Px(16.0),
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::SpaceBetween,
                    ..default()
                })
                .with_children(|row| {
                    localized_label(row, "quick_race.select_driver", 14.0, COLOR_TEXT_MUTED);
                    row.spawn(Node {
                        column_gap: Val::Px(8.0),
                        align_items: AlignItems::Center,
                        ..default()
                    })
                    .with_children(|sel| {
                        chip_btn(sel, QuickRaceAction::StepDriver(-1), "common.prev", false);
                        sel.spawn((
                            Text::new(""),
                            TextFont {
                                font_size: 14.0,
                                ..default()
                            },
                            TextColor(COLOR_TEXT_PRIMARY),
                            LocalizedText::with_args(
                                "hud.position_value",
                                LocalizedArgs::empty()
                                    .with("pos", ArgValue::Uint(session.player_car_id as u32 + 1)),
                            ),
                        ));
                        chip_btn(sel, QuickRaceAction::StepDriver(1), "common.next", false);
                    });
                });

                row_btn(
                    card,
                    "quick_race.lap_preset",
                    lap_key,
                    rnd.lap_presets.full,
                    QuickRaceAction::CycleLapPreset,
                );
                row_btn_plain(
                    card,
                    "quick_race.difficulty",
                    diff_key,
                    QuickRaceAction::CycleDifficulty,
                );
                row_btn_plain(
                    card,
                    "quick_race.session_mode",
                    mode_key,
                    QuickRaceAction::ToggleSessionMode,
                );
                row_btn_plain(
                    card,
                    "quick_race.weather_preset",
                    wx_key,
                    QuickRaceAction::CycleWeatherPreset,
                );
                row_btn_plain(
                    card,
                    "quick_race.dynamic_weather",
                    if session.dynamic_weather {
                        "common.on"
                    } else {
                        "common.off"
                    },
                    QuickRaceAction::ToggleDynamicWeather,
                );

                card.spawn(Node {
                    margin: UiRect::top(Val::Px(12.0)),
                    justify_content: JustifyContent::SpaceBetween,
                    ..default()
                })
                .with_children(|foot| {
                    action_button(foot, QuickRaceAction::Back, "common.back", false);
                    action_button(
                        foot,
                        QuickRaceAction::NextStrategy,
                        "quick_race.next_strategy",
                        true,
                    );
                });
            });
        });
}

fn chip_btn(parent: &mut ChildBuilder, action: QuickRaceAction, key: &'static str, active: bool) {
    parent
        .spawn((
            Button,
            Node {
                padding: UiRect::axes(Val::Px(12.0), Val::Px(8.0)),
                min_height: Val::Px(44.0),
                border: UiRect::all(Val::Px(1.0)),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(if active {
                COLOR_ACCENT
            } else {
                COLOR_SURFACE_ELEVATED
            }),
            BorderColor(if active { COLOR_ACCENT } else { COLOR_BORDER }),
            BorderRadius::all(Val::Px(6.0)),
            action,
        ))
        .with_children(|b| {
            localized_label(b, key, 13.0, COLOR_TEXT_PRIMARY);
        });
}

fn row_btn_plain(
    parent: &mut ChildBuilder,
    label_key: &'static str,
    val_key: &'static str,
    action: QuickRaceAction,
) {
    parent
        .spawn(Node {
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            ..default()
        })
        .with_children(|r| {
            localized_label(r, label_key, 14.0, COLOR_TEXT_MUTED);
            chip_btn(r, action, val_key, false);
        });
}

fn row_btn(
    parent: &mut ChildBuilder,
    label_key: &'static str,
    val_key: &'static str,
    full_laps: u16,
    action: QuickRaceAction,
) {
    parent
        .spawn(Node {
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            ..default()
        })
        .with_children(|r| {
            localized_label(r, label_key, 14.0, COLOR_TEXT_MUTED);
            r.spawn((
                Button,
                Node {
                    padding: UiRect::axes(Val::Px(14.0), Val::Px(8.0)),
                    min_height: Val::Px(44.0),
                    border: UiRect::all(Val::Px(1.0)),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    ..default()
                },
                BackgroundColor(COLOR_SURFACE_ELEVATED),
                BorderColor(COLOR_BORDER),
                BorderRadius::all(Val::Px(6.0)),
                action,
            ))
            .with_children(|b| {
                if val_key == "quick_race.preset_full" {
                    b.spawn((
                        Text::new(""),
                        TextFont {
                            font_size: 13.0,
                            ..default()
                        },
                        TextColor(COLOR_TEXT_PRIMARY),
                        LocalizedText::with_args(
                            val_key,
                            LocalizedArgs::empty().with("laps", ArgValue::Uint(full_laps as u32)),
                        ),
                    ));
                } else {
                    localized_label(b, val_key, 13.0, COLOR_TEXT_PRIMARY);
                }
            });
        });
}

#[allow(clippy::type_complexity)]
pub fn handle_quick_race_buttons(
    interactions: Query<(&Interaction, &QuickRaceAction), (Changed<Interaction>, With<Button>)>,
    mut session: ResMut<SessionState>,
    mut next_state: ResMut<NextState<AppState>>,
) {
    for (interaction, action) in &interactions {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match action {
            QuickRaceAction::StepCircuit(delta) => {
                let len = session.calendar.rounds.len() as i32;
                let idx = (session.selected_round_idx as i32 + delta).rem_euclid(len) as usize;
                session.selected_round_idx = idx;
            }
            QuickRaceAction::StepDriver(delta) => {
                let idx =
                    (session.player_car_id as i32 + delta).rem_euclid(NUM_CARS as i32) as usize;
                session.set_player_car(idx);
            }
            QuickRaceAction::CycleLapPreset => {
                session.lap_preset = match session.lap_preset {
                    LapPreset::Laps5 => LapPreset::Laps7,
                    LapPreset::Laps7 => LapPreset::Laps10,
                    LapPreset::Laps10 => LapPreset::Laps15,
                    LapPreset::Laps15 => LapPreset::Full,
                    LapPreset::Full => LapPreset::Laps5,
                };
            }
            QuickRaceAction::CycleDifficulty => {
                session.difficulty = match session.difficulty {
                    Difficulty::Easy => Difficulty::Medium,
                    Difficulty::Medium => Difficulty::Hard,
                    Difficulty::Hard => Difficulty::Easy,
                };
            }
            QuickRaceAction::ToggleSessionMode => {
                session.full_weekend = !session.full_weekend;
            }
            QuickRaceAction::CycleWeatherPreset => {
                session.weather_preset = match session.weather_preset {
                    None => Some(WeatherPreset::Normal),
                    Some(WeatherPreset::Normal) => Some(WeatherPreset::Hot),
                    Some(WeatherPreset::Hot) => Some(WeatherPreset::Cold),
                    Some(WeatherPreset::Cold) => Some(WeatherPreset::Rain),
                    Some(WeatherPreset::Rain) => None,
                };
            }
            QuickRaceAction::ToggleDynamicWeather => {
                session.dynamic_weather = !session.dynamic_weather;
            }
            QuickRaceAction::NextStrategy => {
                session.is_career_session = false;
                if session.full_weekend {
                    let slug = session.current_round().slug.clone();
                    session.active_weekend = Some(sim_core::WeekendManager::new(slug, 202604));
                    next_state.set(AppState::WeekendHub);
                } else {
                    next_state.set(AppState::PreRaceStrategy);
                }
            }
            QuickRaceAction::Back => {
                next_state.set(AppState::Home);
            }
        }
    }
}

fn leak_static_key(key: &str) -> &'static str {
    match key {
        "calendar.gp_melbourne" => "calendar.gp_melbourne",
        "calendar.gp_shanghai" => "calendar.gp_shanghai",
        "calendar.gp_suzuka" => "calendar.gp_suzuka",
        "calendar.gp_sakhir" => "calendar.gp_sakhir",
        "calendar.gp_jeddah" => "calendar.gp_jeddah",
        "calendar.gp_miami" => "calendar.gp_miami",
        "calendar.gp_imola" => "calendar.gp_imola",
        "calendar.gp_monaco" => "calendar.gp_monaco",
        "calendar.gp_barcelona" => "calendar.gp_barcelona",
        "calendar.gp_montreal" => "calendar.gp_montreal",
        "calendar.gp_spielberg" => "calendar.gp_spielberg",
        "calendar.gp_silverstone" => "calendar.gp_silverstone",
        "calendar.gp_spa" => "calendar.gp_spa",
        "calendar.gp_hungaroring" => "calendar.gp_hungaroring",
        "calendar.gp_zandvoort" => "calendar.gp_zandvoort",
        "calendar.gp_monza" => "calendar.gp_monza",
        "calendar.gp_baku" => "calendar.gp_baku",
        "calendar.gp_singapore" => "calendar.gp_singapore",
        "calendar.gp_cota" => "calendar.gp_cota",
        "calendar.gp_mexico" => "calendar.gp_mexico",
        "calendar.gp_interlagos" => "calendar.gp_interlagos",
        "calendar.gp_las_vegas" => "calendar.gp_las_vegas",
        "calendar.gp_lusail" => "calendar.gp_lusail",
        "calendar.gp_yas_marina" => "calendar.gp_yas_marina",
        _ => "calendar.gp_monza",
    }
}
