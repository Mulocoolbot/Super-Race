use bevy::prelude::*;
use sim_core::{PlayerCharacterOverride, RosterManager, WeekendManager, WeekendPhase, NUM_CARS};

use crate::i18n::{ArgValue, LocalizedArgs, LocalizedText};
use crate::session::{
    CareerSaveData, SessionState, ALL_ARCHETYPES, CAREER_CODE_PRESETS, CAREER_NAME_PRESETS,
};
use crate::sim_bridge::SimFrameBridge;
use crate::AppState;

use super::theme::{
    action_button, localized_label, COLOR_ACCENT, COLOR_BORDER, COLOR_CANVAS_SCRIM, COLOR_SURFACE,
    COLOR_SURFACE_ELEVATED, COLOR_TEXT_MUTED, COLOR_TEXT_PRIMARY,
};

#[derive(Component)]
pub struct CareerUiRoot;

#[derive(Resource, Default)]
pub struct CareerUiState {
    pub dirty: bool,
}

#[derive(Component)]
pub enum CareerAction {
    CycleArchetype,
    StepNumber(i32),
    StepTeam(i32),
    StartNewCareer,
    OpenWeekend,
    SimulateSession,
    WatchLive,
    BackHome,
    BackHub,
}

pub fn enter_career_ui(mut ui: ResMut<CareerUiState>) {
    ui.dirty = true;
}

pub fn despawn_career_ui(mut commands: Commands, roots: Query<Entity, With<CareerUiRoot>>) {
    for e in &roots {
        commands.entity(e).despawn_recursive();
    }
}

pub fn sync_career_creator_ui(
    mut commands: Commands,
    mut ui: ResMut<CareerUiState>,
    session: Res<SessionState>,
    roots: Query<Entity, With<CareerUiRoot>>,
) {
    if !ui.dirty && !session.is_changed() {
        return;
    }
    ui.dirty = false;
    for e in &roots {
        commands.entity(e).despawn_recursive();
    }
    let arch_key = match session.career_archetype_idx % 6 {
        0 => "career.arch_apex",
        1 => "career.arch_late_braker",
        2 => "career.arch_tyre",
        3 => "career.arch_rain",
        4 => "career.arch_defender",
        _ => "career.arch_allrounder",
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
            CareerUiRoot,
        ))
        .with_children(|bg| {
            bg.spawn((
                Node {
                    width: Val::Px(560.0),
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
                localized_label(card, "career.creator_title", 26.0, COLOR_TEXT_PRIMARY);
                row_btn(
                    card,
                    "career.archetype",
                    arch_key,
                    CareerAction::CycleArchetype,
                );
                card.spawn(Node {
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|r| {
                    localized_label(r, "career.driver_number", 14.0, COLOR_TEXT_MUTED);
                    r.spawn(Node {
                        column_gap: Val::Px(8.0),
                        align_items: AlignItems::Center,
                        ..default()
                    })
                    .with_children(|c| {
                        chip(c, CareerAction::StepNumber(-1), "common.prev");
                        c.spawn((
                            Text::new(""),
                            TextFont {
                                font_size: 14.0,
                                ..default()
                            },
                            TextColor(COLOR_TEXT_PRIMARY),
                            LocalizedText::with_args(
                                "hud.position_value",
                                LocalizedArgs::empty()
                                    .with("pos", ArgValue::Uint(session.career_number as u32)),
                            ),
                        ));
                        chip(c, CareerAction::StepNumber(1), "common.next");
                    });
                });
                card.spawn(Node {
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|r| {
                    localized_label(r, "career.select_team", 14.0, COLOR_TEXT_MUTED);
                    r.spawn(Node {
                        column_gap: Val::Px(8.0),
                        align_items: AlignItems::Center,
                        ..default()
                    })
                    .with_children(|c| {
                        chip(c, CareerAction::StepTeam(-1), "common.prev");
                        c.spawn((
                            Text::new(""),
                            TextFont {
                                font_size: 14.0,
                                ..default()
                            },
                            TextColor(COLOR_TEXT_PRIMARY),
                            LocalizedText::with_args(
                                "hud.position_value",
                                LocalizedArgs::empty()
                                    .with("pos", ArgValue::Uint(session.player_team_id as u32 + 1)),
                            ),
                        ));
                        chip(c, CareerAction::StepTeam(1), "common.next");
                    });
                });
                card.spawn(Node {
                    justify_content: JustifyContent::SpaceBetween,
                    margin: UiRect::top(Val::Px(12.0)),
                    ..default()
                })
                .with_children(|foot| {
                    action_button(foot, CareerAction::BackHome, "common.back", false);
                    action_button(
                        foot,
                        CareerAction::StartNewCareer,
                        "career.start_career",
                        true,
                    );
                });
            });
        });
}

pub fn sync_career_hub_ui(
    mut commands: Commands,
    mut ui: ResMut<CareerUiState>,
    session: Res<SessionState>,
    roots: Query<Entity, With<CareerUiRoot>>,
) {
    if !ui.dirty && !session.is_changed() {
        return;
    }
    ui.dirty = false;
    for e in &roots {
        commands.entity(e).despawn_recursive();
    }
    let round_num = session
        .career
        .as_ref()
        .map(|c| c.current_round)
        .unwrap_or(1);
    let has_points = session
        .career
        .as_ref()
        .map(|c| c.driver_points.iter().any(|&p| p > 0))
        .unwrap_or(false);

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
            CareerUiRoot,
        ))
        .with_children(|bg| {
            bg.spawn((
                Node {
                    width: Val::Px(640.0),
                    padding: UiRect::all(Val::Px(28.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(14.0),
                    ..default()
                },
                BackgroundColor(COLOR_SURFACE),
                BorderColor(COLOR_BORDER),
                BorderRadius::all(Val::Px(14.0)),
            ))
            .with_children(|card| {
                localized_label(card, "career.season_hub_title", 26.0, COLOR_TEXT_PRIMARY);
                card.spawn((
                    Text::new(""),
                    TextFont {
                        font_size: 16.0,
                        ..default()
                    },
                    TextColor(COLOR_ACCENT),
                    LocalizedText::with_args(
                        "career.round_badge",
                        LocalizedArgs::empty().with("round", ArgValue::Uint(round_num as u32)),
                    ),
                ));
                if !has_points {
                    localized_label(card, "career.empty_standings", 14.0, COLOR_TEXT_MUTED);
                } else if let Some(c) = &session.career {
                    let top_pts = c.driver_points.iter().copied().max().unwrap_or(0);
                    card.spawn((
                        Text::new(""),
                        TextFont {
                            font_size: 15.0,
                            ..default()
                        },
                        TextColor(COLOR_TEXT_PRIMARY),
                        LocalizedText::with_args(
                            "career.points_value",
                            LocalizedArgs::empty().with("pts", ArgValue::Uint(top_pts as u32)),
                        ),
                    ));
                }
                card.spawn(Node {
                    justify_content: JustifyContent::SpaceBetween,
                    margin: UiRect::top(Val::Px(12.0)),
                    ..default()
                })
                .with_children(|foot| {
                    action_button(foot, CareerAction::BackHome, "common.back", false);
                    action_button(
                        foot,
                        CareerAction::OpenWeekend,
                        "career.weekend_hub_title",
                        true,
                    );
                });
            });
        });
}

pub fn sync_weekend_hub_ui(
    mut commands: Commands,
    mut ui: ResMut<CareerUiState>,
    session: Res<SessionState>,
    roots: Query<Entity, With<CareerUiRoot>>,
) {
    if !ui.dirty && !session.is_changed() {
        return;
    }
    ui.dirty = false;
    for e in &roots {
        commands.entity(e).despawn_recursive();
    }
    let phase_key = match session.active_weekend.as_ref().map(|w| w.phase) {
        Some(WeekendPhase::Practice) => "career.phase_practice",
        Some(WeekendPhase::QualifyingQ1) => "career.phase_q1",
        Some(WeekendPhase::QualifyingQ2) => "career.phase_q2",
        Some(WeekendPhase::QualifyingQ3) => "career.phase_q3",
        Some(WeekendPhase::GridFormation) => "career.phase_grid",
        Some(WeekendPhase::Race) => "career.phase_race",
        Some(WeekendPhase::Podium) => "results.title",
        None => "career.phase_practice",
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
            CareerUiRoot,
        ))
        .with_children(|bg| {
            bg.spawn((
                Node {
                    width: Val::Px(560.0),
                    padding: UiRect::all(Val::Px(28.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(14.0),
                    ..default()
                },
                BackgroundColor(COLOR_SURFACE),
                BorderColor(COLOR_BORDER),
                BorderRadius::all(Val::Px(14.0)),
            ))
            .with_children(|card| {
                localized_label(card, "career.weekend_hub_title", 26.0, COLOR_TEXT_PRIMARY);
                localized_label(card, phase_key, 16.0, COLOR_ACCENT);
                card.spawn(Node {
                    column_gap: Val::Px(10.0),
                    ..default()
                })
                .with_children(|row| {
                    action_button(
                        row,
                        CareerAction::SimulateSession,
                        "career.simulate_session",
                        false,
                    );
                    action_button(row, CareerAction::WatchLive, "career.watch_live", true);
                });
                action_button(card, CareerAction::BackHub, "common.back", false);
            });
        });
}

fn chip(parent: &mut ChildBuilder, action: CareerAction, key: &'static str) {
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
            BackgroundColor(COLOR_SURFACE_ELEVATED),
            BorderColor(COLOR_BORDER),
            BorderRadius::all(Val::Px(6.0)),
            action,
        ))
        .with_children(|b| {
            localized_label(b, key, 13.0, COLOR_TEXT_PRIMARY);
        });
}

fn row_btn(
    parent: &mut ChildBuilder,
    label_key: &'static str,
    val_key: &'static str,
    action: CareerAction,
) {
    parent
        .spawn(Node {
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            ..default()
        })
        .with_children(|r| {
            localized_label(r, label_key, 14.0, COLOR_TEXT_MUTED);
            chip(r, action, val_key);
        });
}

#[allow(clippy::type_complexity)]
pub fn handle_career_buttons(
    interactions: Query<(&Interaction, &CareerAction), (Changed<Interaction>, With<Button>)>,
    mut session: ResMut<SessionState>,
    bridge: Res<SimFrameBridge>,
    mut next_state: ResMut<NextState<AppState>>,
) {
    for (interaction, action) in &interactions {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match action {
            CareerAction::CycleArchetype => {
                session.career_archetype_idx = (session.career_archetype_idx + 1) % 6;
            }
            CareerAction::StepNumber(delta) => {
                let mut num = session.career_number as i32 + delta;
                if num == 17 {
                    num += delta.signum();
                }
                session.career_number = num.clamp(1, 99) as u8;
            }
            CareerAction::StepTeam(delta) => {
                let t = (session.player_team_id as i32 + delta).rem_euclid(10) as usize;
                session.set_player_car(t * 2);
            }
            CareerAction::StartNewCareer => {
                let idx = session.career_name_idx % CAREER_NAME_PRESETS.len();
                let ov = PlayerCharacterOverride {
                    archetype: ALL_ARCHETYPES[session.career_archetype_idx % 6],
                    name: CAREER_NAME_PRESETS[idx].to_string(),
                    country_code: crate::session::DEFAULT_PLAYER_COUNTRY_CODE.to_string(),
                    preferred_number: session.career_number,
                    short_code: CAREER_CODE_PRESETS[idx].to_string(),
                };
                if RosterManager::default_f1_roster()
                    .resolve_grid(Some(session.player_car_id), Some(&ov))
                    .is_ok()
                {
                    let save = CareerSaveData {
                        player_override: ov,
                        player_car_id: session.player_car_id,
                        player_team_id: session.player_team_id,
                        difficulty: session.difficulty,
                        ..Default::default()
                    };
                    session.career = Some(save);
                    session.selected_round_idx = 0;
                    let _ = session.save_career();
                    next_state.set(AppState::CareerHub);
                }
            }
            CareerAction::OpenWeekend => {
                session.is_career_session = true;
                if let Some(c) = &session.career {
                    session.selected_round_idx =
                        (c.current_round.saturating_sub(1) as usize).min(23);
                }
                let slug = session.current_round().slug.clone();
                session.active_weekend = Some(WeekendManager::new(slug, 202604));
                next_state.set(AppState::WeekendHub);
            }
            CareerAction::SimulateSession => {
                let roster = bridge.roster_drivers.clone();
                let track = bridge.track.clone();
                let laps = session.resolved_laps();
                let wetness = bridge.curr_frame.weather.track_wetness;
                let mut completed_class = None;
                let mut round_slug = String::new();
                if let Some(w) = session.active_weekend.as_mut() {
                    round_slug = w.track_slug.clone();
                    match w.phase {
                        WeekendPhase::Practice => w.simulate_practice(&track, 8),
                        WeekendPhase::QualifyingQ1
                        | WeekendPhase::QualifyingQ2
                        | WeekendPhase::QualifyingQ3 => {
                            w.simulate_full_qualifying(&track, &roster, wetness);
                        }
                        WeekendPhase::GridFormation => w.advance_to_race(wetness),
                        WeekendPhase::Race => {
                            completed_class =
                                Some(w.simulate_race_headless(&track, &roster, laps, laps));
                        }
                        WeekendPhase::Podium => {}
                    }
                }
                if let Some(class) = completed_class {
                    let round_num = session
                        .career
                        .as_ref()
                        .map(|c| c.current_round)
                        .unwrap_or(1);
                    if let Some(c) = session.career.as_mut() {
                        c.record_round(round_num, &round_slug, &class);
                    }
                    let _ = session.save_career();
                    next_state.set(AppState::CareerHub);
                }
            }
            CareerAction::WatchLive => {
                let _ = NUM_CARS;
                next_state.set(AppState::PreRaceStrategy);
            }
            CareerAction::BackHub => {
                if session.is_career_session {
                    next_state.set(AppState::CareerHub);
                } else {
                    next_state.set(AppState::QuickRaceSetup);
                }
            }
            CareerAction::BackHome => {
                next_state.set(AppState::Home);
            }
        }
    }
}
