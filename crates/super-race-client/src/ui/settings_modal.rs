use bevy::prelude::*;

use crate::i18n::{ArgValue, LocalizedArgs, LocalizedText};
use crate::settings::{
    AntiAliasingMode, DrawDistanceTier, GraphicsPreset, LanguageCode, SettingsApplied,
    ShadowQuality, UserSettings, UserSettingsResource,
};

use super::theme::{
    localized_label, COLOR_ACCENT, COLOR_BORDER, COLOR_CANVAS_SCRIM, COLOR_SURFACE,
    COLOR_SURFACE_ELEVATED, COLOR_TEXT_MUTED, COLOR_TEXT_PRIMARY,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SettingsTab {
    #[default]
    Graphics,
    Sounds,
    Language,
}

#[derive(Resource, Default)]
pub struct SettingsModalState {
    pub open: bool,
    pub tab: SettingsTab,
    spawned: bool,
}

#[derive(Component)]
pub struct SettingsModalRoot;

#[derive(Component)]
pub struct SettingsTabContent;

#[derive(Component)]
pub enum SettingsButtonAction {
    SwitchTab(SettingsTab),
    Close,
    ResetDefaults,
    CyclePreset,
    CycleDrawDistance,
    ToggleFarBlur,
    CycleShadows,
    ToggleBloom,
    CycleAA,
    ToggleVsync,
    ToggleHalo,
    CycleMirrorMode,
    StepRenderScale(i32),
    StepMasterVol(i32),
    StepSfxVol(i32),
    StepTtsVol(i32),
    StepRadioVol(i32),
    StepAmbientVol(i32),
    StepUiVol(i32),
    ToggleMute,
    SetLanguage(LanguageCode),
}

pub fn sync_settings_modal(
    mut commands: Commands,
    mut modal: ResMut<SettingsModalState>,
    settings_res: Res<UserSettingsResource>,
    roots: Query<Entity, With<SettingsModalRoot>>,
) {
    if !modal.open {
        if modal.spawned {
            for e in &roots {
                commands.entity(e).despawn_recursive();
            }
            modal.spawned = false;
        }
        return;
    }

    if modal.is_changed() || !modal.spawned || settings_res.is_changed() {
        for e in &roots {
            commands.entity(e).despawn_recursive();
        }
        spawn_modal(&mut commands, modal.tab, &settings_res.settings);
        modal.spawned = true;
    }
}

fn spawn_modal(commands: &mut Commands, tab: SettingsTab, settings: &UserSettings) {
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
            ZIndex(20),
            BackgroundColor(COLOR_CANVAS_SCRIM),
            SettingsModalRoot,
        ))
        .with_children(|bg| {
            bg.spawn((
                Node {
                    width: Val::Px(620.0),
                    padding: UiRect::all(Val::Px(28.0)),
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
                card.spawn(Node {
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|top| {
                    localized_label(top, "settings.title", 26.0, COLOR_TEXT_PRIMARY);
                    small_button(top, SettingsButtonAction::Close, "common.close", false);
                });

                card.spawn(Node {
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|tabs| {
                    small_button(
                        tabs,
                        SettingsButtonAction::SwitchTab(SettingsTab::Graphics),
                        "settings.tab_graphics",
                        tab == SettingsTab::Graphics,
                    );
                    small_button(
                        tabs,
                        SettingsButtonAction::SwitchTab(SettingsTab::Sounds),
                        "settings.tab_sounds",
                        tab == SettingsTab::Sounds,
                    );
                    small_button(
                        tabs,
                        SettingsButtonAction::SwitchTab(SettingsTab::Language),
                        "settings.tab_language",
                        tab == SettingsTab::Language,
                    );
                });

                card.spawn((
                    Node {
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(8.0),
                        padding: UiRect::vertical(Val::Px(8.0)),
                        ..default()
                    },
                    SettingsTabContent,
                ))
                .with_children(|body| match tab {
                    SettingsTab::Graphics => {
                        let g = &settings.graphics;
                        let preset_k = match g.preset {
                            GraphicsPreset::Low => "settings.preset_low",
                            GraphicsPreset::Medium => "settings.preset_medium",
                            GraphicsPreset::High => "settings.preset_high",
                            GraphicsPreset::Custom => "settings.preset_custom",
                        };
                        option_row(
                            body,
                            "settings.preset",
                            preset_k,
                            SettingsButtonAction::CyclePreset,
                        );
                        let dd_k = match g.draw_distance {
                            DrawDistanceTier::Near => "settings.draw_near",
                            DrawDistanceTier::Mid => "settings.draw_mid",
                            DrawDistanceTier::Far => "settings.draw_far",
                        };
                        option_row(
                            body,
                            "settings.draw_distance",
                            dd_k,
                            SettingsButtonAction::CycleDrawDistance,
                        );
                        scale_row(
                            body,
                            "settings.render_scale",
                            (g.render_scale * 100.0).round() as i32,
                            SettingsButtonAction::StepRenderScale(-5),
                            SettingsButtonAction::StepRenderScale(5),
                        );
                        toggle_row(
                            body,
                            "settings.far_blur_dof",
                            g.far_blur_dof,
                            SettingsButtonAction::ToggleFarBlur,
                        );
                        let sh_k = match g.shadow_quality {
                            ShadowQuality::Off => "settings.shadow_off",
                            ShadowQuality::Low => "settings.shadow_low",
                            ShadowQuality::High => "settings.shadow_high",
                        };
                        option_row(
                            body,
                            "settings.shadow_quality",
                            sh_k,
                            SettingsButtonAction::CycleShadows,
                        );
                        toggle_row(
                            body,
                            "settings.bloom",
                            g.bloom,
                            SettingsButtonAction::ToggleBloom,
                        );
                        let aa_k = match g.anti_aliasing {
                            AntiAliasingMode::Off => "settings.aa_off",
                            AntiAliasingMode::Fxaa => "settings.aa_fxaa",
                            AntiAliasingMode::Msaa4x => "settings.aa_msaa4x",
                        };
                        option_row(
                            body,
                            "settings.anti_aliasing",
                            aa_k,
                            SettingsButtonAction::CycleAA,
                        );
                        toggle_row(
                            body,
                            "settings.vsync",
                            g.vsync,
                            SettingsButtonAction::ToggleVsync,
                        );
                        toggle_row(
                            body,
                            "settings.halo_transparent",
                            g.halo_pillar_transparent,
                            SettingsButtonAction::ToggleHalo,
                        );
                        let mir_k = match g.mirror_reflections {
                            crate::settings::MirrorMode::Stylized => "settings.mirror_stylized",
                            crate::settings::MirrorMode::RealtimeLowRes => {
                                "settings.mirror_realtime"
                            }
                        };
                        option_row(
                            body,
                            "settings.mirror_reflections",
                            mir_k,
                            SettingsButtonAction::CycleMirrorMode,
                        );
                    }
                    SettingsTab::Sounds => {
                        let s = &settings.sounds;
                        scale_row(
                            body,
                            "settings.master_volume",
                            (s.master_volume * 100.0).round() as i32,
                            SettingsButtonAction::StepMasterVol(-10),
                            SettingsButtonAction::StepMasterVol(10),
                        );
                        scale_row(
                            body,
                            "settings.engine_race_sfx",
                            (s.engine_race_sfx * 100.0).round() as i32,
                            SettingsButtonAction::StepSfxVol(-10),
                            SettingsButtonAction::StepSfxVol(10),
                        );
                        scale_row(
                            body,
                            "settings.commentator_tts",
                            (s.commentator_tts * 100.0).round() as i32,
                            SettingsButtonAction::StepTtsVol(-10),
                            SettingsButtonAction::StepTtsVol(10),
                        );
                        scale_row(
                            body,
                            "settings.team_radio_tts",
                            (s.team_radio_tts * 100.0).round() as i32,
                            SettingsButtonAction::StepRadioVol(-10),
                            SettingsButtonAction::StepRadioVol(10),
                        );
                        scale_row(
                            body,
                            "settings.crowd_weather_ambient",
                            (s.crowd_weather_ambient * 100.0).round() as i32,
                            SettingsButtonAction::StepAmbientVol(-10),
                            SettingsButtonAction::StepAmbientVol(10),
                        );
                        scale_row(
                            body,
                            "settings.ui_sfx",
                            (s.ui_sfx * 100.0).round() as i32,
                            SettingsButtonAction::StepUiVol(-10),
                            SettingsButtonAction::StepUiVol(10),
                        );
                        toggle_row(
                            body,
                            "settings.muted",
                            s.muted,
                            SettingsButtonAction::ToggleMute,
                        );
                    }
                    SettingsTab::Language => {
                        localized_label(body, "settings.language_label", 14.0, COLOR_TEXT_MUTED);
                        body.spawn(Node {
                            column_gap: Val::Px(10.0),
                            ..default()
                        })
                        .with_children(|row| {
                            small_button(
                                row,
                                SettingsButtonAction::SetLanguage(LanguageCode::Id),
                                "settings.language_id",
                                settings.language.active == LanguageCode::Id,
                            );
                            small_button(
                                row,
                                SettingsButtonAction::SetLanguage(LanguageCode::En),
                                "settings.language_en",
                                settings.language.active == LanguageCode::En,
                            );
                        });
                    }
                });

                card.spawn(Node {
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|foot| {
                    localized_label(foot, "settings.saved_notice", 12.0, COLOR_TEXT_MUTED);
                    small_button(
                        foot,
                        SettingsButtonAction::ResetDefaults,
                        "common.reset_defaults",
                        false,
                    );
                });
            });
        });
}

fn small_button(
    parent: &mut ChildBuilder,
    action: SettingsButtonAction,
    key: &'static str,
    active: bool,
) {
    parent
        .spawn((
            Button,
            Node {
                padding: UiRect::axes(Val::Px(14.0), Val::Px(9.0)),
                min_height: Val::Px(38.0),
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

fn option_row(
    parent: &mut ChildBuilder,
    label_key: &'static str,
    value_key: &'static str,
    action: SettingsButtonAction,
) {
    parent
        .spawn(Node {
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            ..default()
        })
        .with_children(|r| {
            localized_label(r, label_key, 14.0, COLOR_TEXT_PRIMARY);
            small_button(r, action, value_key, false);
        });
}

fn toggle_row(
    parent: &mut ChildBuilder,
    label_key: &'static str,
    enabled: bool,
    action: SettingsButtonAction,
) {
    let val_key = if enabled { "common.on" } else { "common.off" };
    parent
        .spawn(Node {
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            ..default()
        })
        .with_children(|r| {
            localized_label(r, label_key, 14.0, COLOR_TEXT_PRIMARY);
            small_button(r, action, val_key, enabled);
        });
}

fn scale_row(
    parent: &mut ChildBuilder,
    label_key: &'static str,
    percent_val: i32,
    dec_action: SettingsButtonAction,
    inc_action: SettingsButtonAction,
) {
    parent
        .spawn(Node {
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            ..default()
        })
        .with_children(|r| {
            localized_label(r, label_key, 14.0, COLOR_TEXT_PRIMARY);
            r.spawn(Node {
                column_gap: Val::Px(8.0),
                align_items: AlignItems::Center,
                ..default()
            })
            .with_children(|ctl| {
                small_button(ctl, dec_action, "common.off", false);
                ctl.spawn((
                    Text::new(""),
                    TextFont {
                        font_size: 14.0,
                        ..default()
                    },
                    TextColor(COLOR_TEXT_PRIMARY),
                    LocalizedText::with_args(
                        "settings.percent_value",
                        LocalizedArgs::empty().with("value", ArgValue::Int(percent_val)),
                    ),
                ));
                small_button(ctl, inc_action, "common.on", true);
            });
        });
}

#[allow(clippy::type_complexity)]
pub fn handle_settings_buttons(
    interactions: Query<
        (&Interaction, &SettingsButtonAction),
        (Changed<Interaction>, With<Button>),
    >,
    mut modal: ResMut<SettingsModalState>,
    mut res: ResMut<UserSettingsResource>,
    mut applied: EventWriter<SettingsApplied>,
) {
    for (interaction, action) in &interactions {
        if *interaction != Interaction::Pressed {
            continue;
        }
        let mut g_dirty = false;
        let mut s_dirty = false;
        let mut l_dirty = false;

        match action {
            SettingsButtonAction::SwitchTab(tab) => {
                modal.tab = *tab;
                continue;
            }
            SettingsButtonAction::Close => {
                modal.open = false;
                continue;
            }
            SettingsButtonAction::ResetDefaults => {
                res.settings = UserSettings::default();
                g_dirty = true;
                s_dirty = true;
                l_dirty = true;
            }
            SettingsButtonAction::CyclePreset => {
                let next = match res.settings.graphics.preset {
                    GraphicsPreset::Low => GraphicsPreset::Medium,
                    GraphicsPreset::Medium => GraphicsPreset::High,
                    GraphicsPreset::High | GraphicsPreset::Custom => GraphicsPreset::Low,
                };
                res.settings.graphics.apply_preset(next);
                g_dirty = true;
            }
            SettingsButtonAction::CycleDrawDistance => {
                res.settings.graphics.preset = GraphicsPreset::Custom;
                res.settings.graphics.draw_distance = match res.settings.graphics.draw_distance {
                    DrawDistanceTier::Near => DrawDistanceTier::Mid,
                    DrawDistanceTier::Mid => DrawDistanceTier::Far,
                    DrawDistanceTier::Far => DrawDistanceTier::Near,
                };
                g_dirty = true;
            }
            SettingsButtonAction::ToggleFarBlur => {
                res.settings.graphics.preset = GraphicsPreset::Custom;
                res.settings.graphics.far_blur_dof = !res.settings.graphics.far_blur_dof;
                g_dirty = true;
            }
            SettingsButtonAction::CycleShadows => {
                res.settings.graphics.preset = GraphicsPreset::Custom;
                res.settings.graphics.shadow_quality = match res.settings.graphics.shadow_quality {
                    ShadowQuality::Off => ShadowQuality::Low,
                    ShadowQuality::Low => ShadowQuality::High,
                    ShadowQuality::High => ShadowQuality::Off,
                };
                g_dirty = true;
            }
            SettingsButtonAction::ToggleBloom => {
                res.settings.graphics.preset = GraphicsPreset::Custom;
                res.settings.graphics.bloom = !res.settings.graphics.bloom;
                g_dirty = true;
            }
            SettingsButtonAction::CycleAA => {
                res.settings.graphics.preset = GraphicsPreset::Custom;
                res.settings.graphics.anti_aliasing = match res.settings.graphics.anti_aliasing {
                    AntiAliasingMode::Off => AntiAliasingMode::Fxaa,
                    AntiAliasingMode::Fxaa => AntiAliasingMode::Msaa4x,
                    AntiAliasingMode::Msaa4x => AntiAliasingMode::Off,
                };
                g_dirty = true;
            }
            SettingsButtonAction::ToggleVsync => {
                res.settings.graphics.vsync = !res.settings.graphics.vsync;
                g_dirty = true;
            }
            SettingsButtonAction::ToggleHalo => {
                res.settings.graphics.halo_pillar_transparent =
                    !res.settings.graphics.halo_pillar_transparent;
                g_dirty = true;
            }
            SettingsButtonAction::CycleMirrorMode => {
                res.settings.graphics.preset = GraphicsPreset::Custom;
                res.settings.graphics.mirror_reflections =
                    match res.settings.graphics.mirror_reflections {
                        crate::settings::MirrorMode::Stylized => {
                            crate::settings::MirrorMode::RealtimeLowRes
                        }
                        crate::settings::MirrorMode::RealtimeLowRes => {
                            crate::settings::MirrorMode::Stylized
                        }
                    };
                g_dirty = true;
            }
            SettingsButtonAction::StepRenderScale(delta) => {
                res.settings.graphics.preset = GraphicsPreset::Custom;
                res.settings.graphics.render_scale += *delta as f32 / 100.0;
                g_dirty = true;
            }
            SettingsButtonAction::StepMasterVol(d) => {
                res.settings.sounds.master_volume += *d as f32 / 100.0;
                s_dirty = true;
            }
            SettingsButtonAction::StepSfxVol(d) => {
                res.settings.sounds.engine_race_sfx += *d as f32 / 100.0;
                s_dirty = true;
            }
            SettingsButtonAction::StepTtsVol(d) => {
                res.settings.sounds.commentator_tts += *d as f32 / 100.0;
                s_dirty = true;
            }
            SettingsButtonAction::StepRadioVol(d) => {
                res.settings.sounds.team_radio_tts += *d as f32 / 100.0;
                s_dirty = true;
            }
            SettingsButtonAction::StepAmbientVol(d) => {
                res.settings.sounds.crowd_weather_ambient += *d as f32 / 100.0;
                s_dirty = true;
            }
            SettingsButtonAction::StepUiVol(d) => {
                res.settings.sounds.ui_sfx += *d as f32 / 100.0;
                s_dirty = true;
            }
            SettingsButtonAction::ToggleMute => {
                res.settings.sounds.muted = !res.settings.sounds.muted;
                s_dirty = true;
            }
            SettingsButtonAction::SetLanguage(lang) => {
                res.settings.language.active = *lang;
                l_dirty = true;
            }
        }

        if g_dirty || s_dirty || l_dirty {
            res.settings.sanitize();
            res.persist();
            applied.send(SettingsApplied {
                graphics_dirty: g_dirty,
                sounds_dirty: s_dirty,
                language_dirty: l_dirty,
            });
        }
    }
}
