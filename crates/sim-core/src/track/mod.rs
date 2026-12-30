pub mod calendar;
pub mod climate;
pub mod loader;
pub mod procedural;
pub mod spline;
pub mod surface;
pub mod validator;

pub use calendar::{
    load_calendar_from_path, load_calendar_from_str, CalendarData, CalendarRound, LapPresetCounts,
    CALENDAR_SCHEMA_VERSION, NUM_CALENDAR_ROUNDS, OFFICIAL_CALENDAR_SLUGS,
};
pub use climate::{ClimateProfile, ClimateZone, SessionTime, MIN_RAIN_EVENT_PROB_FLOOR};
pub use loader::{load_track_from_path, load_track_from_str};
pub use procedural::{ProceduralTrackGenerator, SegmentArchetype};
pub use spline::{
    compute_air_density_rel, BarrierKind, BiomeId, BroadcastCorner, BroadcastMetadata,
    BroadcastSector, ControlNodeV2, ControlPoint, DrsZone, GravelTrapSegment, GridSlot,
    KerbSegment, LightingProfile, MarshalPost, PitBoxSpec, PitLaneData, PitPoint, RaceParameters,
    SplineV2, StartingGridV2, Track, TrackData, TrackEnvironment, TrackMeta, TrackProjection,
    TrackSample,
};
pub use surface::{SurfaceZone, TrackSide};
pub use validator::{
    TrackValidator, MAX_VALID_ALTITUDE_M, MAX_VALID_LAP_LENGTH_M, MIN_VALID_ALTITUDE_M,
    MIN_VALID_LAP_LENGTH_M,
};
