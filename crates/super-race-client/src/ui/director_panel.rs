use bevy::prelude::*;
use sim_core::{PitStopRequest, TacticalDirective, TacticalFocus, TempoMode, TyreCompound};

use crate::i18n::LocalizedText;
use crate::session::SessionState;
use crate::sim_bridge::SimFrameBridge;

use super::theme::{
    localized_label, COLOR_ACCENT, COLOR_BORDER, COLOR_SURFACE, COLOR_SURFACE_ELEVATED,
    COLOR_TEXT_MUTED, COLOR_TEXT_PRIMARY, COLOR_WARNING_YELLOW,
};

#[derive(Component)]
pub struct DirectorActionMarker(pub DirectorAction);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectorAction {
    SetTempo(TempoMode),
    SetFocus(TacticalFocus),
    SetAuto,
    RequestBox,
    CycleBoxTyre,
    ToggleChangeNose,
}

#[derive(Component)]
pub struct RadioBannerRoot;

#[derive(Component)]
pub struct RadioBannerText;

pub fn spawn_director_panel(parent: &mut ChildBuilder) {
    parent
        .spawn((
            Node {
                padding: UiRect::all(Val::Px(10.0)),
                border: UiRect::all(Val::Px(1.0)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(6.0),
                ..default()
            },
            BackgroundColor(COLOR_SURFACE),
            BorderColor(COLOR_BORDER),
            BorderRadius::all(Val::Px(8.0)),
        ))
        .with_children(|p| {
            localized_label(p, "director.panel_title", 11.0, COLOR_TEXT_MUTED);
            p.spawn(Node {
                column_gap: Val::Px(4.0),
                ..default()
            })
            .with_children(|row| {
                dir_btn(
                    row,
                    DirectorAction::SetTempo(TempoMode::Conservative),
                    "director.tempo_conservative",
                );
                dir_btn(
                    row,
                    DirectorAction::SetTempo(TempoMode::Balanced),
                    "director.tempo_balanced",
                );
                dir_btn(
                    row,
                    DirectorAction::SetTempo(TempoMode::Aggressive),
                    "director.tempo_aggressive",
                );
                dir_btn(row, DirectorAction::SetAuto, "director.mode_auto");
            });
            p.spawn(Node {
                column_gap: Val::Px(4.0),
                ..default()
            })
            .with_children(|row| {
                dir_btn(
                    row,
                    DirectorAction::SetFocus(TacticalFocus::Attacking),
                    "director.focus_attacking",
                );
                dir_btn(
                    row,
                    DirectorAction::SetFocus(TacticalFocus::Defensive),
                    "director.focus_defensive",
                );
            });
            p.spawn(Node {
                column_gap: Val::Px(4.0),
                ..default()
            })
            .with_children(|row| {
                dir_btn(row, DirectorAction::CycleBoxTyre, "director.target_tyre");
                dir_btn(
                    row,
                    DirectorAction::ToggleChangeNose,
                    "director.change_nose",
                );
                dir_btn(row, DirectorAction::RequestBox, "director.box_this_lap");
            });
        });
}

fn dir_btn(parent: &mut ChildBuilder, action: DirectorAction, key: &'static str) {
    let is_box = matches!(action, DirectorAction::RequestBox);
    parent
        .spawn((
            Button,
            Node {
                padding: UiRect::axes(Val::Px(8.0), Val::Px(6.0)),
                min_height: Val::Px(36.0),
                border: UiRect::all(Val::Px(1.0)),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(if is_box {
                COLOR_ACCENT
            } else {
                COLOR_SURFACE_ELEVATED
            }),
            BorderColor(if is_box { COLOR_ACCENT } else { COLOR_BORDER }),
            BorderRadius::all(Val::Px(6.0)),
            DirectorActionMarker(action),
        ))
        .with_children(|b| {
            localized_label(b, key, 11.0, COLOR_TEXT_PRIMARY);
        });
}

#[allow(clippy::type_complexity)]
pub fn handle_director_buttons(
    interactions: Query<
        (&Interaction, &DirectorActionMarker),
        (Changed<Interaction>, With<Button>),
    >,
    mut bridge: ResMut<SimFrameBridge>,
    mut session: ResMut<SessionState>,
) {
    for (interaction, marker) in &interactions {
        if *interaction != Interaction::Pressed {
            continue;
        }
        let pid = bridge.player_car_id;
        match marker.0 {
            DirectorAction::SetTempo(tempo) => {
                session.director_tempo = tempo;
                let dir = TacticalDirective::Manual {
                    tempo,
                    focus: session.director_focus,
                };
                let _ = bridge.world.set_car_directive_with_ack(pid, dir);
            }
            DirectorAction::SetFocus(focus) => {
                session.director_focus = focus;
                let dir = TacticalDirective::Manual {
                    tempo: session.director_tempo,
                    focus,
                };
                let _ = bridge.world.set_car_directive_with_ack(pid, dir);
            }
            DirectorAction::SetAuto => {
                let _ = bridge
                    .world
                    .set_car_directive_with_ack(pid, TacticalDirective::Auto);
            }
            DirectorAction::CycleBoxTyre => {
                session.box_target_tyre = match session.box_target_tyre {
                    TyreCompound::Soft => TyreCompound::Medium,
                    TyreCompound::Medium => TyreCompound::Hard,
                    TyreCompound::Hard => TyreCompound::Intermediate,
                    TyreCompound::Intermediate => TyreCompound::FullWet,
                    TyreCompound::FullWet => TyreCompound::Soft,
                };
            }
            DirectorAction::ToggleChangeNose => {
                session.box_change_nose = !session.box_change_nose;
            }
            DirectorAction::RequestBox => {
                let req = PitStopRequest {
                    target_compound: session.box_target_tyre,
                    change_nose: session.box_change_nose,
                };
                let _ = bridge.world.request_player_pit_stop(pid, req);
            }
        }
    }
}

/// Filters `TeamRadioTrigger` strictly to `trigger.team_id == bridge.player_team_id`.
pub fn update_player_team_radio_banner(
    time: Res<Time>,
    bridge: Res<SimFrameBridge>,
    mut session: ResMut<SessionState>,
    mut root_q: Query<&mut Visibility, With<RadioBannerRoot>>,
    mut text_q: Query<&mut LocalizedText, With<RadioBannerText>>,
) {
    for trigger in bridge.curr_frame.radio_triggers.as_slice() {
        if trigger.team_id == bridge.player_team_id {
            session.last_radio_key = Some(trigger.kind.locale_key());
            session.last_radio_ttl_sec = 4.5;
        }
    }
    if session.last_radio_ttl_sec > 0.0 {
        session.last_radio_ttl_sec = (session.last_radio_ttl_sec - time.delta_secs()).max(0.0);
    }
    let show = session.last_radio_ttl_sec > 0.0 && session.last_radio_key.is_some();
    for mut vis in &mut root_q {
        *vis = if show {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }
    if show {
        if let (Some(key), Ok(mut lt)) = (session.last_radio_key, text_q.get_single_mut()) {
            if lt.key != key {
                *lt = LocalizedText::new(key);
            }
        }
    }
}

pub fn spawn_radio_banner(parent: &mut ChildBuilder) {
    parent
        .spawn((
            Node {
                padding: UiRect::axes(Val::Px(14.0), Val::Px(8.0)),
                border: UiRect::all(Val::Px(1.0)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(2.0),
                ..default()
            },
            BackgroundColor(COLOR_SURFACE),
            BorderColor(COLOR_WARNING_YELLOW),
            BorderRadius::all(Val::Px(8.0)),
            Visibility::Hidden,
            RadioBannerRoot,
        ))
        .with_children(|b| {
            localized_label(b, "radio.banner_title", 11.0, COLOR_WARNING_YELLOW);
            b.spawn((
                Text::new(""),
                TextFont {
                    font_size: 13.0,
                    ..default()
                },
                TextColor(COLOR_TEXT_PRIMARY),
                LocalizedText::new("radio.directive_ack"),
                RadioBannerText,
            ));
        });
}
