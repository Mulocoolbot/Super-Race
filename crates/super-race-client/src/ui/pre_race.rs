use bevy::prelude::*;
use sim_core::{
    LegalStrategyValidator, PlannedStop, PreRaceStrategist, PreRaceStrategy, SessionConfig,
    TyreCompound, NUM_CARS,
};

use crate::assets_loader::ResolvedAssets;
use crate::i18n::{ArgValue, LocalizedArgs, LocalizedText};
use crate::session::SessionState;
use crate::sim_bridge::SimFrameBridge;
use crate::AppState;

use super::theme::{
    action_button, localized_label, COLOR_ACCENT, COLOR_BORDER, COLOR_CANVAS_SCRIM,
    COLOR_FLAG_GREEN, COLOR_SURFACE, COLOR_SURFACE_ELEVATED, COLOR_TEXT_MUTED, COLOR_TEXT_PRIMARY,
};

#[derive(Component)]
pub struct PreRaceRoot;

#[derive(Resource, Default)]
pub struct PreRaceUiState {
    pub dirty: bool,
}

#[derive(Component)]
pub enum PreRaceAction {
    CycleStartTyre,
    CycleNextTyre,
    AddStop,
    ClearStops,
    StartSession,
    Back,
}

pub fn enter_pre_race(mut ui: ResMut<PreRaceUiState>) {
    ui.dirty = true;
}

pub fn sync_pre_race_ui(
    mut commands: Commands,
    mut ui: ResMut<PreRaceUiState>,
    session: Res<SessionState>,
    bridge: Res<SimFrameBridge>,
    roots: Query<Entity, With<PreRaceRoot>>,
) {
    if !ui.dirty && !session.is_changed() {
        return;
    }
    ui.dirty = false;
    for e in &roots {
        commands.entity(e).despawn_recursive();
    }
    spawn_pre_race(
        &mut commands,
        &session,
        bridge.curr_frame.weather.track_wetness,
    );
}

pub fn despawn_pre_race_ui(mut commands: Commands, roots: Query<Entity, With<PreRaceRoot>>) {
    for e in &roots {
        commands.entity(e).despawn_recursive();
    }
}

fn tyre_key(c: TyreCompound) -> &'static str {
    match c {
        TyreCompound::Soft => "hud.tyre_soft",
        TyreCompound::Medium => "hud.tyre_medium",
        TyreCompound::Hard => "hud.tyre_hard",
        TyreCompound::Intermediate => "hud.tyre_inter",
        TyreCompound::FullWet => "hud.tyre_wet",
    }
}

fn spawn_pre_race(commands: &mut Commands, session: &SessionState, wetness: f32) {
    let validation = LegalStrategyValidator::validate_pre_race(
        &session.planned_strategy,
        wetness,
        session.resolved_laps(),
    );
    let is_valid = validation.is_ok();
    let status_key = match validation {
        Ok(()) => "strategy.valid_ok",
        Err(e) => e.locale_key(),
    };
    let next_tyre = session
        .planned_strategy
        .planned_stops
        .first()
        .and_then(|s| s.map(|p| p.target_tyre))
        .unwrap_or(TyreCompound::Hard);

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
            PreRaceRoot,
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
                localized_label(card, "strategy.title", 26.0, COLOR_TEXT_PRIMARY);
                localized_label(card, "strategy.weather_radar", 14.0, COLOR_TEXT_MUTED);
                card.spawn(Node {
                    column_gap: Val::Px(12.0),
                    ..default()
                })
                .with_children(|radar| {
                    for offset in 1..=5_u32 {
                        let prob = (wetness * 100.0).round() as u32;
                        radar.spawn((
                            Text::new(""),
                            TextFont {
                                font_size: 12.0,
                                ..default()
                            },
                            TextColor(COLOR_TEXT_PRIMARY),
                            LocalizedText::with_args(
                                "strategy.radar_lap",
                                LocalizedArgs::empty()
                                    .with("offset", ArgValue::Uint(offset))
                                    .with("prob", ArgValue::Uint(prob)),
                            ),
                        ));
                    }
                });

                strategy_row(
                    card,
                    "strategy.starting_tyre",
                    tyre_key(session.planned_strategy.starting_tyre),
                    PreRaceAction::CycleStartTyre,
                );
                strategy_row(
                    card,
                    "strategy.next_tyre",
                    tyre_key(next_tyre),
                    PreRaceAction::CycleNextTyre,
                );

                card.spawn(Node {
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|btns| {
                    small_action(btns, PreRaceAction::AddStop, "strategy.add_stop");
                    small_action(btns, PreRaceAction::ClearStops, "strategy.clear_stops");
                });

                localized_label(
                    card,
                    status_key,
                    14.0,
                    if is_valid {
                        COLOR_FLAG_GREEN
                    } else {
                        COLOR_ACCENT
                    },
                );

                card.spawn(Node {
                    justify_content: JustifyContent::SpaceBetween,
                    margin: UiRect::top(Val::Px(10.0)),
                    ..default()
                })
                .with_children(|foot| {
                    action_button(foot, PreRaceAction::Back, "common.back", false);
                    action_button(
                        foot,
                        PreRaceAction::StartSession,
                        "strategy.start_session",
                        is_valid,
                    );
                });
            });
        });
}

fn strategy_row(
    parent: &mut ChildBuilder,
    label_key: &'static str,
    val_key: &'static str,
    action: PreRaceAction,
) {
    parent
        .spawn(Node {
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            ..default()
        })
        .with_children(|r| {
            localized_label(r, label_key, 14.0, COLOR_TEXT_MUTED);
            small_action(r, action, val_key);
        });
}

fn small_action(parent: &mut ChildBuilder, action: PreRaceAction, key: &'static str) {
    parent
        .spawn((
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
            localized_label(b, key, 13.0, COLOR_TEXT_PRIMARY);
        });
}

fn next_compound(c: TyreCompound) -> TyreCompound {
    match c {
        TyreCompound::Soft => TyreCompound::Medium,
        TyreCompound::Medium => TyreCompound::Hard,
        TyreCompound::Hard => TyreCompound::Intermediate,
        TyreCompound::Intermediate => TyreCompound::FullWet,
        TyreCompound::FullWet => TyreCompound::Soft,
    }
}

#[allow(clippy::type_complexity)]
pub fn handle_pre_race_buttons(
    interactions: Query<(&Interaction, &PreRaceAction), (Changed<Interaction>, With<Button>)>,
    mut session: ResMut<SessionState>,
    mut bridge: ResMut<SimFrameBridge>,
    assets: Res<ResolvedAssets>,
    mut next_state: ResMut<NextState<AppState>>,
) {
    for (interaction, action) in &interactions {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match action {
            PreRaceAction::CycleStartTyre => {
                session.planned_strategy.starting_tyre =
                    next_compound(session.planned_strategy.starting_tyre);
            }
            PreRaceAction::CycleNextTyre => {
                let next_c = session
                    .planned_strategy
                    .planned_stops
                    .first()
                    .and_then(|s| s.map(|p| p.target_tyre))
                    .map(next_compound)
                    .unwrap_or(TyreCompound::Hard);
                let target_lap = (session.resolved_laps() / 2).max(2);
                session.planned_strategy.planned_stops[0] = Some(PlannedStop {
                    target_lap,
                    target_tyre: next_c,
                });
                session.planned_strategy.stop_count = session.planned_strategy.stop_count.max(1);
            }
            PreRaceAction::AddStop => {
                let cnt = session.planned_strategy.stop_count as usize;
                if cnt < 3 {
                    session.planned_strategy.planned_stops[cnt] = Some(PlannedStop {
                        target_lap: ((cnt + 1) as u16 * session.resolved_laps() / 4).max(2),
                        target_tyre: TyreCompound::Hard,
                    });
                    session.planned_strategy.stop_count += 1;
                }
            }
            PreRaceAction::ClearStops => {
                session.planned_strategy.planned_stops = [None; 3];
                session.planned_strategy.stop_count = 0;
            }
            PreRaceAction::StartSession => {
                let wetness = bridge.curr_frame.weather.track_wetness;
                if LegalStrategyValidator::validate_pre_race(
                    &session.planned_strategy,
                    wetness,
                    session.resolved_laps(),
                )
                .is_err()
                {
                    continue;
                }
                let slug = session.current_round().slug.clone();
                let seed = bridge.session_seed.wrapping_add(17);
                let roster = bridge.roster_drivers.clone();
                let styles: [[f32; 5]; NUM_CARS] =
                    std::array::from_fn(|i| roster[i].base_style_vec);
                let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);
                let mut plans = PreRaceStrategist::plan_grid(
                    session.difficulty,
                    &bridge.track,
                    bridge.curr_frame.track_temp_c,
                    wetness,
                    &bridge.curr_frame.weather_radar,
                    session.lap_preset,
                    session.resolved_laps(),
                    &styles,
                    &grid_pos,
                    Some(&bridge.surrogate),
                    seed,
                );
                plans[session.player_car_id] = session.planned_strategy;
                let strategies = std::array::from_fn(|i| PreRaceStrategy {
                    starting_tyre: plans[i].starting_tyre,
                    directive: plans[i].initial_directive,
                });
                let cfg = SessionConfig {
                    game_mode: if session.is_career_session {
                        sim_core::GameMode::Career
                    } else {
                        sim_core::GameMode::QuickRace
                    },
                    difficulty: session.difficulty,
                    lap_preset: session.lap_preset,
                    weather_config: session.active_weather_config(),
                    player_car_id: session.player_car_id,
                    race_seed: seed,
                    strategies,
                };
                if bridge
                    .load_session_track(&assets.root, &slug, cfg, roster, plans)
                    .is_ok()
                {
                    next_state.set(AppState::Racing);
                }
            }
            PreRaceAction::Back => {
                if session.is_career_session {
                    next_state.set(AppState::CareerHub);
                } else {
                    next_state.set(AppState::QuickRaceSetup);
                }
            }
        }
    }
}
