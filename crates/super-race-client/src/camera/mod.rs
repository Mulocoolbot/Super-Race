pub mod director;
pub mod rig;
pub mod transitions;

use bevy::prelude::*;

use crate::sim_bridge::interpolate_car_visuals;

pub use director::{BroadcastSubMode, CameraMode, DirectorCommand, HeuristicDirectorStub};
pub use rig::{
    evaluate_camera_rig, handle_camera_input, spawn_main_race_camera, sync_cockpit_visibility,
    CameraRig, DriverHeadMarker, HaloPillarMarker, TracksideCameraSpot,
};
pub use transitions::{
    quintic_smootherstep, update_driver_head_hysteresis, HeadGForceSpring, LocalPoseTransition,
};

pub struct CameraRigPlugin;

impl Plugin for CameraRigPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<CameraRig>()
            .add_systems(Startup, spawn_main_race_camera)
            .add_systems(
                Update,
                (
                    interpolate_car_visuals,
                    handle_camera_input,
                    update_director_command_bridge,
                    evaluate_camera_rig,
                    sync_cockpit_visibility,
                )
                    .chain(),
            );
    }
}

fn update_director_command_bridge(
    bridge: Res<crate::sim_bridge::SimFrameBridge>,
    rig: ResMut<CameraRig>,
) {
    rig::update_director_command(bridge, rig);
}
