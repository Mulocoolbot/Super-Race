use serde::{Deserialize, Serialize};

pub const SETTINGS_SCHEMA_VERSION: u32 = 1;
pub const MAX_SETTINGS_FILE_BYTES: u64 = 64 * 1024;
pub const MIN_RENDER_SCALE: f32 = 0.65;
pub const MAX_RENDER_SCALE: f32 = 1.00;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GraphicsPreset {
    Low,
    Medium,
    #[default]
    High,
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DisplayMode {
    #[default]
    Windowed,
    Borderless,
    Fullscreen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DrawDistanceTier {
    Near,
    #[default]
    Mid,
    Far,
}

impl DrawDistanceTier {
    pub fn base_distance_m(self) -> f32 {
        match self {
            Self::Near => 250.0,
            Self::Mid => 450.0,
            Self::Far => 700.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ShadowQuality {
    Off,
    Low,
    #[default]
    High,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AntiAliasingMode {
    Off,
    #[default]
    Fxaa,
    Msaa4x,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FrameRateCap {
    Fps30,
    #[default]
    Fps60,
    Unlimited,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LanguageCode {
    #[default]
    Id,
    En,
}

impl LanguageCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Id => "id",
            Self::En => "en",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MirrorMode {
    #[default]
    Stylized,
    RealtimeLowRes,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphicsSettings {
    pub preset: GraphicsPreset,
    pub display_mode: DisplayMode,
    pub render_scale: f32,
    pub draw_distance: DrawDistanceTier,
    pub far_blur_dof: bool,
    pub shadow_quality: ShadowQuality,
    pub bloom: bool,
    pub anti_aliasing: AntiAliasingMode,
    pub frame_rate_cap: FrameRateCap,
    pub vsync: bool,
    pub halo_pillar_transparent: bool,
    #[serde(default)]
    pub mirror_reflections: MirrorMode,
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self {
            preset: GraphicsPreset::Medium,
            display_mode: DisplayMode::Windowed,
            render_scale: 0.80,
            draw_distance: DrawDistanceTier::Mid,
            far_blur_dof: true,
            shadow_quality: ShadowQuality::High,
            bloom: true,
            anti_aliasing: AntiAliasingMode::Fxaa,
            frame_rate_cap: FrameRateCap::Fps60,
            vsync: true,
            halo_pillar_transparent: true,
            mirror_reflections: MirrorMode::Stylized,
        }
    }
}

impl GraphicsSettings {
    pub const fn default_mirror_mode_for_preset(preset: GraphicsPreset) -> MirrorMode {
        match preset {
            GraphicsPreset::High => MirrorMode::RealtimeLowRes,
            GraphicsPreset::Low | GraphicsPreset::Medium | GraphicsPreset::Custom => {
                MirrorMode::Stylized
            }
        }
    }

    pub fn apply_preset(&mut self, preset: GraphicsPreset) {
        self.preset = preset;
        match preset {
            GraphicsPreset::Low => {
                self.render_scale = 0.70;
                self.draw_distance = DrawDistanceTier::Near;
                self.far_blur_dof = false;
                self.shadow_quality = ShadowQuality::Off;
                self.bloom = false;
                self.anti_aliasing = AntiAliasingMode::Off;
                self.mirror_reflections = MirrorMode::Stylized;
            }
            GraphicsPreset::Medium => {
                self.render_scale = 0.80;
                self.draw_distance = DrawDistanceTier::Mid;
                self.far_blur_dof = true;
                self.shadow_quality = ShadowQuality::Low;
                self.bloom = true;
                self.anti_aliasing = AntiAliasingMode::Fxaa;
                self.mirror_reflections = MirrorMode::Stylized;
            }
            GraphicsPreset::High => {
                self.render_scale = 1.00;
                self.draw_distance = DrawDistanceTier::Far;
                self.far_blur_dof = true;
                self.shadow_quality = ShadowQuality::High;
                self.bloom = true;
                self.anti_aliasing = AntiAliasingMode::Msaa4x;
                self.mirror_reflections = MirrorMode::RealtimeLowRes;
            }
            GraphicsPreset::Custom => {}
        }
    }
}

fn default_radio_vol() -> f32 {
    0.95
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SoundSettings {
    pub master_volume: f32,
    pub engine_race_sfx: f32,
    pub commentator_tts: f32,
    #[serde(default = "default_radio_vol")]
    pub team_radio_tts: f32,
    pub crowd_weather_ambient: f32,
    pub ui_sfx: f32,
    pub muted: bool,
}

impl Default for SoundSettings {
    fn default() -> Self {
        Self {
            master_volume: 0.80,
            engine_race_sfx: 0.85,
            commentator_tts: 0.90,
            team_radio_tts: default_radio_vol(),
            crowd_weather_ambient: 0.65,
            ui_sfx: 0.75,
            muted: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LanguageSettings {
    pub active: LanguageCode,
}

impl Default for LanguageSettings {
    fn default() -> Self {
        Self {
            active: LanguageCode::En,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserSettings {
    pub schema_version: u32,
    pub graphics: GraphicsSettings,
    pub sounds: SoundSettings,
    pub language: LanguageSettings,
}

impl Default for UserSettings {
    fn default() -> Self {
        Self {
            schema_version: SETTINGS_SCHEMA_VERSION,
            graphics: GraphicsSettings::default(),
            sounds: SoundSettings::default(),
            language: LanguageSettings::default(),
        }
    }
}

impl UserSettings {
    pub fn sanitize(&mut self) {
        self.schema_version = SETTINGS_SCHEMA_VERSION;
        self.graphics.render_scale = clamp_finite(
            self.graphics.render_scale,
            MIN_RENDER_SCALE,
            MAX_RENDER_SCALE,
            0.80,
        );
        self.sounds.master_volume = clamp_finite(self.sounds.master_volume, 0.0, 1.0, 0.80);
        self.sounds.engine_race_sfx = clamp_finite(self.sounds.engine_race_sfx, 0.0, 1.0, 0.85);
        self.sounds.commentator_tts = clamp_finite(self.sounds.commentator_tts, 0.0, 1.0, 0.90);
        self.sounds.team_radio_tts =
            clamp_finite(self.sounds.team_radio_tts, 0.0, 1.0, default_radio_vol());
        self.sounds.crowd_weather_ambient =
            clamp_finite(self.sounds.crowd_weather_ambient, 0.0, 1.0, 0.65);
        self.sounds.ui_sfx = clamp_finite(self.sounds.ui_sfx, 0.0, 1.0, 0.75);
    }

    pub fn effective_sfx_gain(&self) -> f32 {
        if self.sounds.muted {
            0.0
        } else {
            (self.sounds.master_volume * self.sounds.engine_race_sfx).clamp(0.0, 1.0)
        }
    }
}

fn clamp_finite(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}
