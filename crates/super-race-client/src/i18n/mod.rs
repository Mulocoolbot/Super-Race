pub mod localized_text;
pub mod store;

use bevy::prelude::*;

use crate::assets_loader::ResolvedAssets;
use crate::settings::{SettingsApplied, UserSettingsResource};

pub use localized_text::{sync_localized_text_system, ArgValue, LocalizedArgs, LocalizedText};
pub use store::{extract_placeholders, flatten_json, LocalizationStore};

fn sync_language_from_settings(
    mut events: EventReader<SettingsApplied>,
    settings: Res<UserSettingsResource>,
    mut store: ResMut<LocalizationStore>,
) {
    let mut dirty = false;
    for ev in events.read() {
        dirty |= ev.language_dirty;
    }
    if dirty {
        store.set_language(settings.settings.language.active);
    }
}

pub struct I18nPlugin;

impl Plugin for I18nPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<LocalizationStore>() {
            let assets_root = app
                .world()
                .get_resource::<ResolvedAssets>()
                .map(|r| r.root.clone())
                .unwrap_or_else(|| std::path::PathBuf::from("assets"));
            let active = app
                .world()
                .get_resource::<UserSettingsResource>()
                .map(|s| s.settings.language.active)
                .unwrap_or_default();
            let store = LocalizationStore::load_from_assets(&assets_root, active)
                .unwrap_or_else(|e| panic!("{e}"));
            app.insert_resource(store);
        }
        app.add_systems(
            Update,
            (sync_language_from_settings, sync_localized_text_system).chain(),
        );
    }
}
