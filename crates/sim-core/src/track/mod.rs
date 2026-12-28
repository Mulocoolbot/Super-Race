pub mod loader;
pub mod spline;
pub mod surface;

pub use loader::{load_track_from_path, load_track_from_str};
pub use spline::{
    ControlPoint, DrsZone, GravelTrapSegment, KerbSegment, PitLaneData, PitPoint, Track, TrackData,
    TrackProjection, TrackSample,
};
pub use surface::{SurfaceZone, TrackSide};
