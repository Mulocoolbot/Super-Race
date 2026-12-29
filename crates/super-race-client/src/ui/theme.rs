use bevy::prelude::*;

// 60-30-10 neutral monochrome palette + single high-contrast racing crimson accent.
pub const COLOR_CANVAS_SCRIM: Color = Color::srgba(0.035, 0.035, 0.043, 0.72);
pub const COLOR_SURFACE: Color = Color::srgba(0.075, 0.078, 0.090, 0.94);
pub const COLOR_SURFACE_ELEVATED: Color = Color::srgba(0.11, 0.114, 0.128, 0.96);
pub const COLOR_BORDER: Color = Color::srgba(0.20, 0.21, 0.24, 0.90);
pub const COLOR_ACCENT: Color = Color::srgb(0.882, 0.024, 0.0);
pub const COLOR_ACCENT_HOVER: Color = Color::srgb(0.96, 0.14, 0.10);
pub const COLOR_TEXT_PRIMARY: Color = Color::srgb(0.96, 0.96, 0.97);
pub const COLOR_TEXT_MUTED: Color = Color::srgb(0.66, 0.68, 0.72);
pub const COLOR_WARNING_YELLOW: Color = Color::srgb(0.96, 0.78, 0.08);
pub const COLOR_FLAG_GREEN: Color = Color::srgb(0.12, 0.78, 0.32);

pub fn localized_label(
    parent: &mut ChildBuilder,
    key: &'static str,
    font_size: f32,
    color: Color,
) -> Entity {
    parent
        .spawn((
            Text::new(""),
            TextFont {
                font_size,
                ..default()
            },
            TextColor(color),
            crate::i18n::LocalizedText::new(key),
        ))
        .id()
}

pub fn action_button(
    parent: &mut ChildBuilder,
    marker: impl Bundle,
    label_key: &'static str,
    primary: bool,
) {
    let bg = if primary {
        COLOR_ACCENT
    } else {
        COLOR_SURFACE_ELEVATED
    };
    let border = if primary { COLOR_ACCENT } else { COLOR_BORDER };
    parent
        .spawn((
            Button,
            Node {
                padding: UiRect::axes(Val::Px(22.0), Val::Px(13.0)),
                min_width: Val::Px(210.0),
                min_height: Val::Px(46.0),
                border: UiRect::all(Val::Px(1.0)),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(bg),
            BorderColor(border),
            BorderRadius::all(Val::Px(8.0)),
            marker,
        ))
        .with_children(|b| {
            localized_label(b, label_key, 15.0, COLOR_TEXT_PRIMARY);
        });
}
