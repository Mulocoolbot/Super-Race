use bevy::core_pipeline::bloom::{Bloom, BloomPrefilter};
use bevy::core_pipeline::dof::{DepthOfField, DepthOfFieldMode};
use bevy::core_pipeline::fxaa::Fxaa;
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::prelude::*;
use bevy::window::{MonitorSelection, PresentMode, WindowMode};

use super::persistence::{default_settings_path, load_settings_from_path, save_settings_atomic};
use super::schema::{AntiAliasingMode, DisplayMode, ShadowQuality, UserSettings};

#[derive(Resource, Debug, Clone)]
pub struct UserSettingsResource {
    pub settings: UserSettings,
    pub path: std::path::PathBuf,
}

impl Default for UserSettingsResource {
    fn default() -> Self {
        let path = default_settings_path();
        let settings = load_settings_from_path(&path);
        Self { settings, path }
    }
}

impl UserSettingsResource {
    pub fn persist(&self) {
        let _ = save_settings_atomic(&self.path, &self.settings);
    }
}

#[derive(Event, Debug, Clone, Copy)]
pub struct SettingsApplied {
    pub graphics_dirty: bool,
    pub sounds_dirty: bool,
    pub language_dirty: bool,
}

#[derive(Component)]
pub struct MainRaceCamera;

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn apply_settings_realtime(
    mut events: EventReader<SettingsApplied>,
    res: Res<UserSettingsResource>,
    mut windows: Query<&mut Window>,
    mut dir_lights: Query<&mut DirectionalLight>,
    mut cameras: Query<
        (
            Entity,
            Option<&mut Bloom>,
            Option<&mut DistanceFog>,
            Option<&mut DepthOfField>,
            Option<&mut Msaa>,
            Option<&mut Fxaa>,
        ),
        With<MainRaceCamera>,
    >,
    mut commands: Commands,
) {
    let mut g_dirty = false;
    for ev in events.read() {
        g_dirty |= ev.graphics_dirty;
    }
    if !g_dirty {
        return;
    }

    let g = &res.settings.graphics;
    for mut win in &mut windows {
        win.mode = match g.display_mode {
            DisplayMode::Windowed => WindowMode::Windowed,
            DisplayMode::Borderless => WindowMode::BorderlessFullscreen(MonitorSelection::Current),
            DisplayMode::Fullscreen => WindowMode::Fullscreen(MonitorSelection::Current),
        };
        win.present_mode = if g.vsync {
            PresentMode::AutoVsync
        } else {
            PresentMode::AutoNoVsync
        };
    }

    let shadows_on = !matches!(g.shadow_quality, ShadowQuality::Off);
    for mut light in &mut dir_lights {
        light.shadows_enabled = shadows_on;
    }

    let draw_d = g.draw_distance.base_distance_m();
    for (cam_ent, bloom_opt, fog_opt, dof_opt, msaa_opt, fxaa_opt) in &mut cameras {
        if g.bloom {
            let bloom_cfg = Bloom {
                intensity: 0.15,
                low_frequency_boost: 0.35,
                prefilter: BloomPrefilter {
                    threshold: 1.25,
                    threshold_softness: 0.2,
                },
                ..Bloom::NATURAL
            };
            if let Some(mut b) = bloom_opt {
                *b = bloom_cfg;
            } else {
                commands.entity(cam_ent).insert(bloom_cfg);
            }
        } else if bloom_opt.is_some() {
            commands.entity(cam_ent).remove::<Bloom>();
        }

        if let Some(mut fog) = fog_opt {
            fog.falloff = FogFalloff::Linear {
                start: draw_d * 0.65,
                end: draw_d * 0.98,
            };
        }

        if g.far_blur_dof {
            if let Some(mut dof) = dof_opt {
                dof.mode = DepthOfFieldMode::Gaussian;
                dof.aperture_f_stops = 9.5;
            } else {
                commands.entity(cam_ent).insert(DepthOfField {
                    mode: DepthOfFieldMode::Gaussian,
                    focal_distance: 18.0,
                    aperture_f_stops: 9.5,
                    ..default()
                });
            }
        } else if dof_opt.is_some() {
            commands.entity(cam_ent).remove::<DepthOfField>();
        }

        match g.anti_aliasing {
            AntiAliasingMode::Off => {
                if let Some(mut msaa) = msaa_opt {
                    *msaa = Msaa::Off;
                } else {
                    commands.entity(cam_ent).insert(Msaa::Off);
                }
                if fxaa_opt.is_some() {
                    commands.entity(cam_ent).remove::<Fxaa>();
                }
            }
            AntiAliasingMode::Fxaa => {
                if let Some(mut msaa) = msaa_opt {
                    *msaa = Msaa::Off;
                } else {
                    commands.entity(cam_ent).insert(Msaa::Off);
                }
                if fxaa_opt.is_none() {
                    commands.entity(cam_ent).insert(Fxaa::default());
                }
            }
            AntiAliasingMode::Msaa4x => {
                if let Some(mut msaa) = msaa_opt {
                    *msaa = Msaa::Sample4;
                } else {
                    commands.entity(cam_ent).insert(Msaa::Sample4);
                }
                if fxaa_opt.is_some() {
                    commands.entity(cam_ent).remove::<Fxaa>();
                }
            }
        }
    }
}
