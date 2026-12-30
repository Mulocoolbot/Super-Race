use bevy::pbr::{CascadeShadowConfigBuilder, DirectionalLightShadowMap};
use bevy::prelude::*;
use sim_core::{LightingProfile, WeatherCondition};

use crate::settings::MainRaceCamera;
use crate::sim_bridge::SimFrameBridge;

pub const MAX_WET_RAIN_LIGHTS: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightingPreset {
    AfternoonClear,
    Overcast,
    LightRain,
    HeavyRain,
    Twilight,
    Night,
}

impl LightingPreset {
    pub fn from_weather(cond: WeatherCondition) -> Self {
        match cond {
            WeatherCondition::Clear => Self::AfternoonClear,
            WeatherCondition::Overcast => Self::Overcast,
            WeatherCondition::LightRain => Self::LightRain,
            WeatherCondition::HeavyRain => Self::HeavyRain,
        }
    }

    pub fn parameters(self) -> (Color, Color, f32, Color, f32, Vec3) {
        match self {
            Self::AfternoonClear => (
                Color::srgb(0.46, 0.64, 0.86),
                Color::srgb(1.0, 0.95, 0.86),
                32_000.0,
                Color::srgb(0.68, 0.78, 0.92),
                420.0,
                Vec3::new(-0.52, -0.74, -0.42).normalize(),
            ),
            Self::Overcast => (
                Color::srgb(0.44, 0.48, 0.54),
                Color::srgb(0.84, 0.88, 0.94),
                12_500.0,
                Color::srgb(0.58, 0.62, 0.68),
                520.0,
                Vec3::new(-0.35, -0.88, -0.32).normalize(),
            ),
            Self::LightRain => (
                Color::srgb(0.30, 0.34, 0.40),
                Color::srgb(0.74, 0.80, 0.88),
                7_800.0,
                Color::srgb(0.46, 0.52, 0.60),
                420.0,
                Vec3::new(-0.30, -0.90, -0.30).normalize(),
            ),
            Self::HeavyRain => (
                Color::srgb(0.18, 0.21, 0.27),
                Color::srgb(0.60, 0.68, 0.78),
                4_200.0,
                Color::srgb(0.34, 0.40, 0.48),
                310.0,
                Vec3::new(-0.28, -0.92, -0.26).normalize(),
            ),
            Self::Twilight => (
                Color::srgb(0.24, 0.16, 0.28),
                Color::srgb(1.0, 0.56, 0.30),
                9_500.0,
                Color::srgb(0.40, 0.30, 0.46),
                240.0,
                Vec3::new(-0.78, -0.22, -0.58).normalize(),
            ),
            Self::Night => (
                Color::srgb(0.03, 0.04, 0.07),
                Color::srgb(0.62, 0.70, 0.88),
                1_600.0,
                Color::srgb(0.14, 0.18, 0.28),
                160.0,
                Vec3::new(-0.4, -0.85, -0.3).normalize(),
            ),
        }
    }
}

/// Linearly interpolates `(sky, sun_color, sun_lux, ambient_color, ambient_brightness)` from Twilight to Night.
pub fn interpolate_twilight_to_night(progress: f32) -> (Color, Color, f32, Color, f32) {
    let t = progress.clamp(0.0, 1.0);
    let (sky_a, sun_a, lux_a, amb_a, ab_a, _) = LightingPreset::Twilight.parameters();
    let (sky_b, sun_b, lux_b, amb_b, ab_b, _) = LightingPreset::Night.parameters();
    let mix_c = |a: Color, b: Color| -> Color {
        let la = a.to_linear();
        let lb = b.to_linear();
        Color::LinearRgba(LinearRgba::new(
            la.red + (lb.red - la.red) * t,
            la.green + (lb.green - la.green) * t,
            la.blue + (lb.blue - la.blue) * t,
            1.0,
        ))
    };
    (
        mix_c(sky_a, sky_b),
        mix_c(sun_a, sun_b),
        lux_a + (lux_b - lux_a) * t,
        mix_c(amb_a, amb_b),
        ab_a + (ab_b - ab_a) * t,
    )
}

#[derive(Component)]
pub struct SunDirectionalLight;

#[derive(Component)]
pub struct WetRainLightSlot {
    pub slot_index: usize,
}

#[derive(Resource)]
pub struct ActiveLightingState {
    pub preset: LightingPreset,
}

impl Default for ActiveLightingState {
    fn default() -> Self {
        Self {
            preset: LightingPreset::AfternoonClear,
        }
    }
}

pub fn setup_trackmania_lighting(mut commands: Commands) {
    let preset = LightingPreset::AfternoonClear;
    let (sky, sun_col, sun_lux, amb_col, amb_bright, sun_dir) = preset.parameters();

    commands.insert_resource(ClearColor(sky));
    commands.insert_resource(AmbientLight {
        color: amb_col,
        brightness: amb_bright,
    });
    commands.insert_resource(DirectionalLightShadowMap { size: 2048 });

    let cascades = CascadeShadowConfigBuilder {
        num_cascades: 3,
        minimum_distance: 0.5,
        first_cascade_far_bound: 28.0,
        maximum_distance: 180.0,
        ..default()
    }
    .build();

    commands.spawn((
        DirectionalLight {
            color: sun_col,
            illuminance: sun_lux,
            shadows_enabled: true,
            ..default()
        },
        cascades,
        Transform::from_translation(-sun_dir * 80.0).looking_at(Vec3::ZERO, Vec3::Y),
        SunDirectionalLight,
    ));

    for slot_index in 0..MAX_WET_RAIN_LIGHTS {
        commands.spawn((
            PointLight {
                color: Color::srgb(1.0, 0.08, 0.04),
                intensity: 0.0,
                range: 12.0,
                shadows_enabled: false,
                ..default()
            },
            Transform::from_xyz(0.0, -500.0, 0.0),
            WetRainLightSlot { slot_index },
        ));
    }
}

pub fn sync_weather_lighting_and_rain_lights(
    bridge: Res<SimFrameBridge>,
    mut lighting_state: ResMut<ActiveLightingState>,
    mut clear_color: ResMut<ClearColor>,
    mut ambient: ResMut<AmbientLight>,
    mut sun_q: Query<(&mut DirectionalLight, &mut Transform), With<SunDirectionalLight>>,
    cam_q: Query<&GlobalTransform, With<MainRaceCamera>>,
    mut rain_lights: Query<
        (&WetRainLightSlot, &mut PointLight, &mut Transform),
        Without<SunDirectionalLight>,
    >,
) {
    let profile = bridge.track.environment.lighting_profile;
    let leader_lap = bridge
        .curr_frame
        .cars
        .iter()
        .find(|c| c.position == 1)
        .map(|c| c.lap)
        .unwrap_or(1);
    let progress = ((leader_lap.saturating_sub(1) as f32)
        / bridge.curr_frame.total_laps.max(1) as f32)
        .clamp(0.0, 1.0);

    let (sky, sun_col, sun_lux, amb_col, amb_bright, sun_dir) = match profile {
        LightingProfile::Night => {
            lighting_state.preset = LightingPreset::Night;
            LightingPreset::Night.parameters()
        }
        LightingProfile::TwilightToNight => {
            lighting_state.preset = if progress > 0.55 {
                LightingPreset::Night
            } else {
                LightingPreset::Twilight
            };
            let (s, sc, sl, ac, ab) = interpolate_twilight_to_night(progress);
            let elev_deg = bridge.track.environment.sun_elevation_start_deg
                + (bridge.track.environment.sun_elevation_end_deg
                    - bridge.track.environment.sun_elevation_start_deg)
                    * progress;
            let elev = elev_deg.to_radians();
            let az = bridge.track.environment.sun_azimuth_deg.to_radians();
            let dir = Vec3::new(-az.cos() * elev.cos(), -elev.sin(), -az.sin() * elev.cos())
                .normalize_or_zero();
            (
                s,
                sc,
                sl,
                ac,
                ab,
                if dir.length_squared() > 0.01 {
                    dir
                } else {
                    Vec3::NEG_Y
                },
            )
        }
        LightingProfile::Afternoon => {
            let desired = LightingPreset::from_weather(bridge.curr_frame.weather_state);
            lighting_state.preset = desired;
            desired.parameters()
        }
    };

    clear_color.0 = sky;
    ambient.color = amb_col;
    ambient.brightness = amb_bright;
    for (mut light, mut tf) in &mut sun_q {
        light.color = sun_col;
        light.illuminance = sun_lux;
        *tf = Transform::from_translation(-sun_dir * 80.0).looking_at(Vec3::ZERO, Vec3::Y);
    }

    let wetness = bridge.curr_frame.weather.track_wetness;
    if wetness < 0.12 {
        for (_, mut pl, _) in &mut rain_lights {
            pl.intensity = 0.0;
        }
        return;
    }

    let cam_pos = cam_q
        .get_single()
        .map(|g| g.translation())
        .unwrap_or(Vec3::ZERO);

    let mut ranked: [(usize, f32); sim_core::NUM_CARS] = std::array::from_fn(|i| {
        let p = bridge.interpolated[i].position;
        (i, p.distance_squared(cam_pos))
    });
    ranked.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));

    let glow_intensity = (wetness * 2200.0).clamp(0.0, 2400.0);
    for (slot, mut pl, mut tf) in &mut rain_lights {
        let (car_id, _) = ranked[slot.slot_index.min(sim_core::NUM_CARS - 1)];
        let pose = &bridge.interpolated[car_id];
        let back = pose.rotation * Vec3::new(0.0, 0.36, 2.18);
        tf.translation = pose.position + back;
        pl.intensity = glow_intensity;
    }
}
