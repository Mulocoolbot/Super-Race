pub mod history;
pub mod visibility;

use bevy::prelude::*;

pub use history::{
    CullCategory, DebrisRecord, DebrisRecordKind, OnViewCullable, RestingDebrisRing,
    SkidmarkRingBuffer, SkidmarkSegment, TrackSectorChunk, VisualHistoryStore,
    RESTING_DEBRIS_MAX_PARTS, RESTING_DEBRIS_MAX_RECORDS, RESTING_DEBRIS_MAX_SHARDS,
    SKIDMARK_MAX_SEGMENTS, SKIDMARK_Y_OFFSET_M,
};
pub use visibility::update_on_view_visibility;

pub struct CullingPlugin;

impl Plugin for CullingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<VisualHistoryStore>()
            .add_systems(Update, update_on_view_visibility);
    }
}
