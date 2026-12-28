use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::telemetry::WeatherTelemetry;
use crate::track::{ClimateProfile, SessionTime};

const ESTIMATED_LAP_TIME_SEC: f64 = 82.0;
const FORECAST_UPDATE_INTERVAL_TICKS: u32 = 30;
const MAX_KEYFRAMES: usize = 8;
pub const RADAR_HORIZON_LAPS: usize = 5;
pub const RADAR_CONFIDENCE_BY_OFFSET: [f32; RADAR_HORIZON_LAPS] = [0.92, 0.85, 0.74, 0.64, 0.55];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LapPreset {
    Laps5,
    Laps7,
    Laps10,
    Laps15,
    Full,
}

impl LapPreset {
    pub fn resolve_laps(self, full_race_laps: u16) -> u16 {
        let full = full_race_laps.max(1);
        match self {
            Self::Laps5 => 5,
            Self::Laps7 => 7,
            Self::Laps10 => 10,
            Self::Laps15 => 15,
            Self::Full => full,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeatherPreset {
    Rain,
    Normal,
    Hot,
    Cold,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeatherConfig {
    CareerAuto,
    QuickRace {
        preset: WeatherPreset,
        dynamic_weather: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeatherRegime {
    DryStable,
    DryToWet,
    WetToDry,
    Changeable,
    StaticLocked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeatherCondition {
    Clear,
    Overcast,
    LightRain,
    HeavyRain,
}

impl WeatherCondition {
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Clear => 0,
            Self::Overcast => 1,
            Self::LightRain => 2,
            Self::HeavyRain => 3,
        }
    }

    pub fn is_rain(self) -> bool {
        matches!(self, Self::LightRain | Self::HeavyRain)
    }

    pub fn target_rain_intensity(self) -> f32 {
        match self {
            Self::Clear => 0.0,
            Self::Overcast => 0.0,
            Self::LightRain => 0.42,
            Self::HeavyRain => 0.90,
        }
    }

    pub fn target_track_temp_offset(self) -> f32 {
        match self {
            Self::Clear => 16.0,
            Self::Overcast => 8.0,
            Self::LightRain => 2.5,
            Self::HeavyRain => 0.5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RadarForecastStep {
    pub lap_offset: u8,
    pub predicted_condition: WeatherCondition,
    pub rain_probability: f32,
    pub confidence: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WeatherRadar {
    pub steps: [RadarForecastStep; RADAR_HORIZON_LAPS],
}

impl Default for WeatherRadar {
    fn default() -> Self {
        Self {
            steps: std::array::from_fn(|i| RadarForecastStep {
                lap_offset: (i + 1) as u8,
                predicted_condition: WeatherCondition::Clear,
                rain_probability: 0.05,
                confidence: RADAR_CONFIDENCE_BY_OFFSET[i],
            }),
        }
    }
}

#[derive(Debug, Clone)]
pub struct WeatherState {
    pub condition: WeatherCondition,
    pub regime: WeatherRegime,
    pub rain_intensity: f32,
    pub track_wetness: f32,
    pub drying_line_dryness: f32,
    pub ambient_temp_c: f32,
    pub track_temp_c: f32,
    pub forecast_wetness: [f32; RADAR_HORIZON_LAPS],
    pub radar: WeatherRadar,
    climate: ClimateProfile,
    config: WeatherConfig,
    total_laps: u16,
    base_ambient_c: f32,
    base_solar_delta_c: f32,
    last_progress: f32,
    rng: ChaCha8Rng,
    radar_seed: u64,
    radar_epoch: u64,
    keyframes: [(f32, WeatherCondition, f32); MAX_KEYFRAMES],
    keyframe_len: usize,
    forecast_ticks_since_update: u32,
}

impl WeatherState {
    pub fn new(seed: u64) -> Self {
        let climate = ClimateProfile::monza_september();
        Self::from_climate(
            seed,
            climate,
            WeatherConfig::CareerAuto,
            climate.full_race_laps,
        )
    }

    pub fn from_climate(
        seed: u64,
        climate: ClimateProfile,
        config: WeatherConfig,
        total_laps: u16,
    ) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5745_4154_4845_5201);
        let radar_seed = seed ^ 0x5241_4441_525F_5345;
        let laps = total_laps.max(1);

        let (base_ambient_c, base_solar_delta_c, init_cond_override, init_wetness, regime) =
            match config {
                WeatherConfig::CareerAuto => {
                    let amb = rng.gen_range(
                        climate.ambient_temp_range_c[0]..=climate.ambient_temp_range_c[1],
                    );
                    let sol = rng.gen_range(
                        climate.solar_heating_delta_c[0]..=climate.solar_heating_delta_c[1],
                    );
                    let reg = sample_regime(&mut rng, &climate);
                    (amb, sol, None, 0.0, reg)
                }
                WeatherConfig::QuickRace {
                    preset,
                    dynamic_weather,
                } => {
                    let (amb, sol, cond, wet) = preset_parameters(preset, &mut rng);
                    let reg = if !dynamic_weather {
                        WeatherRegime::StaticLocked
                    } else {
                        match preset {
                            WeatherPreset::Rain => {
                                if rng.gen_bool(0.55) {
                                    WeatherRegime::WetToDry
                                } else {
                                    WeatherRegime::Changeable
                                }
                            }
                            WeatherPreset::Hot => {
                                if rng.gen_bool(climate.prob_dry_stable as f64) {
                                    WeatherRegime::DryStable
                                } else {
                                    WeatherRegime::DryToWet
                                }
                            }
                            WeatherPreset::Normal | WeatherPreset::Cold => {
                                let reg = sample_regime(&mut rng, &climate);
                                if reg == WeatherRegime::WetToDry {
                                    WeatherRegime::DryToWet
                                } else {
                                    reg
                                }
                            }
                        }
                    };
                    (amb, sol, Some(cond), wet, reg)
                }
            };

        let (keyframes, keyframe_len) =
            build_progress_keyframes(&mut rng, regime, init_cond_override);
        let initial_condition = keyframes[0].1;
        let initial_rain = keyframes[0].2;
        let track_wetness = match regime {
            WeatherRegime::WetToDry => {
                if init_wetness > 0.0 {
                    init_wetness
                } else {
                    rng.gen_range(0.60..0.85)
                }
            }
            WeatherRegime::StaticLocked => init_wetness,
            _ => {
                if initial_rain > 0.0 {
                    (initial_rain * 0.85).clamp(0.35, 0.90)
                } else {
                    init_wetness
                }
            }
        }
        .clamp(0.0, 1.0);

        let effective_solar = compute_effective_solar_delta(
            base_solar_delta_c,
            climate.session_time,
            initial_condition,
            track_wetness,
            config,
        );
        let ambient_temp_c = compute_ambient_temp(
            base_ambient_c,
            climate.session_time,
            initial_condition,
            0.0,
            config,
        );
        let track_temp_c = (ambient_temp_c + effective_solar).clamp(5.0, 65.0);

        let mut state = Self {
            condition: initial_condition,
            regime,
            rain_intensity: initial_rain,
            track_wetness,
            drying_line_dryness: (1.0 - track_wetness).clamp(0.0, 1.0),
            ambient_temp_c,
            track_temp_c,
            forecast_wetness: [track_wetness; RADAR_HORIZON_LAPS],
            radar: WeatherRadar::default(),
            climate,
            config,
            total_laps: laps,
            base_ambient_c,
            base_solar_delta_c,
            last_progress: 0.0,
            rng,
            radar_seed,
            radar_epoch: 0,
            keyframes,
            keyframe_len,
            forecast_ticks_since_update: 0,
        };
        state.recompute_forecast_and_radar(0.0);
        state
    }

    pub fn with_initial(seed: u64, condition: WeatherCondition, initial_wetness: f32) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5745_4154_4845_5202);
        let base_ambient_c = 19.0 + rng.gen_range(0.0..9.0);
        let climate = ClimateProfile::monza_september();
        let base_solar_delta_c = 14.0;
        let wetness = initial_wetness.clamp(0.0, 1.0);
        let rain_intensity = condition.target_rain_intensity();
        let mut keyframes = [(0.0, WeatherCondition::Clear, 0.0); MAX_KEYFRAMES];
        keyframes[0] = (0.0, condition, rain_intensity);
        keyframes[1] = (1.0, condition, rain_intensity);
        let effective_solar = compute_effective_solar_delta(
            base_solar_delta_c,
            climate.session_time,
            condition,
            wetness,
            WeatherConfig::CareerAuto,
        );
        let track_temp_c = (base_ambient_c + effective_solar).clamp(5.0, 65.0);

        let mut state = Self {
            condition,
            regime: WeatherRegime::StaticLocked,
            rain_intensity,
            track_wetness: wetness,
            drying_line_dryness: (1.0 - wetness).clamp(0.0, 1.0),
            ambient_temp_c: base_ambient_c,
            track_temp_c,
            forecast_wetness: [wetness; RADAR_HORIZON_LAPS],
            radar: WeatherRadar::default(),
            climate,
            config: WeatherConfig::CareerAuto,
            total_laps: climate.full_race_laps,
            base_ambient_c,
            base_solar_delta_c,
            last_progress: 0.0,
            rng,
            radar_seed: seed ^ 0x5241_4441_525F_5346,
            radar_epoch: 0,
            keyframes,
            keyframe_len: 2,
            forecast_ticks_since_update: 0,
        };
        state.recompute_forecast_and_radar(0.0);
        state
    }

    pub fn config(&self) -> WeatherConfig {
        self.config
    }

    pub fn total_laps(&self) -> u16 {
        self.total_laps
    }

    pub fn keyframes(&self) -> &[(f32, WeatherCondition, f32)] {
        &self.keyframes[..self.keyframe_len]
    }

    pub fn step(&mut self, dt: f32, race_time_sec: f64, racing_line_cars: u32) {
        if !dt.is_finite() || dt <= 0.0 || !race_time_sec.is_finite() {
            return;
        }
        let approx_total_sec = self.total_laps.max(1) as f64 * ESTIMATED_LAP_TIME_SEC;
        let progress = (race_time_sec / approx_total_sec).clamp(0.0, 1.0) as f32;
        self.step_with_progress(dt, race_time_sec, progress, racing_line_cars);
    }

    pub fn step_with_progress(
        &mut self,
        dt: f32,
        race_time_sec: f64,
        race_progress: f32,
        racing_line_cars: u32,
    ) {
        if !dt.is_finite() || dt <= 0.0 || !race_time_sec.is_finite() {
            return;
        }
        let progress = if race_progress.is_finite() {
            race_progress.clamp(0.0, 1.0)
        } else {
            self.last_progress
        };
        self.last_progress = progress;

        let (target_cond, target_rain) = self.scheduled_target_at_progress(progress);
        let is_locked = self.regime == WeatherRegime::StaticLocked;

        if is_locked {
            self.rain_intensity = target_rain.clamp(0.0, 1.0);
            self.condition = target_cond;
        } else {
            let micro_gust: f32 = self.rng.gen_range(-0.008..0.008);
            let duration_scale = self.duration_rate_scale();
            let rain_blend = (dt * 0.06 * duration_scale).clamp(0.0, 1.0);
            let adjusted_target = if target_rain > 0.0 {
                (target_rain + micro_gust).clamp(0.05, 1.0)
            } else {
                0.0
            };
            self.rain_intensity = (self.rain_intensity
                + (adjusted_target - self.rain_intensity) * rain_blend)
                .clamp(0.0, 1.0);

            self.condition = if self.rain_intensity >= 0.65 {
                WeatherCondition::HeavyRain
            } else if self.rain_intensity >= 0.12 {
                WeatherCondition::LightRain
            } else {
                match target_cond {
                    WeatherCondition::Clear => WeatherCondition::Clear,
                    _ => WeatherCondition::Overcast,
                }
            };
        }

        let duration_scale = if is_locked {
            1.0
        } else {
            self.duration_rate_scale()
        };
        let rain_add_rate = self.rain_intensity * 0.022 * duration_scale;
        let solar_evap = match self.condition {
            WeatherCondition::Clear => 0.0085,
            WeatherCondition::Overcast => 0.0040,
            WeatherCondition::LightRain => 0.0010,
            WeatherCondition::HeavyRain => 0.0,
        } * duration_scale;

        if !is_locked {
            let wetness_delta =
                (rain_add_rate - solar_evap * self.track_wetness.max(0.0).sqrt()) * dt;
            self.track_wetness = (self.track_wetness + wetness_delta).clamp(0.0, 1.0);
        }

        if self.rain_intensity < 0.05 && self.track_wetness > 0.02 {
            let car_dispersal = (racing_line_cars as f32 * 0.0016).min(0.025) * duration_scale;
            let natural_dry = solar_evap * 0.8;
            self.drying_line_dryness =
                (self.drying_line_dryness + (car_dispersal + natural_dry) * dt).clamp(0.0, 1.0);
        } else if self.rain_intensity >= 0.05 {
            let washout = self.rain_intensity * 0.032 * duration_scale;
            self.drying_line_dryness = (self.drying_line_dryness - washout * dt).clamp(0.0, 1.0);
        } else {
            self.drying_line_dryness = 1.0;
        }

        let target_ambient = compute_ambient_temp(
            self.base_ambient_c,
            self.climate.session_time,
            self.condition,
            progress,
            self.config,
        );
        let temp_blend = (dt * 0.025).clamp(0.0, 1.0);
        if is_locked {
            self.ambient_temp_c = target_ambient;
        } else {
            self.ambient_temp_c = (self.ambient_temp_c
                + (target_ambient - self.ambient_temp_c) * temp_blend)
                .clamp(0.0, 50.0);
        }

        let effective_solar = compute_effective_solar_delta(
            self.base_solar_delta_c,
            self.climate.session_time,
            self.condition,
            self.track_wetness,
            self.config,
        );
        let target_track_temp = (self.ambient_temp_c + effective_solar).clamp(5.0, 65.0);
        if is_locked {
            self.track_temp_c = target_track_temp;
        } else {
            self.track_temp_c = (self.track_temp_c
                + (target_track_temp - self.track_temp_c) * temp_blend)
                .clamp(5.0, 65.0);
        }

        self.forecast_ticks_since_update = self.forecast_ticks_since_update.saturating_add(1);
        if self.forecast_ticks_since_update >= FORECAST_UPDATE_INTERVAL_TICKS {
            self.forecast_ticks_since_update = 0;
            self.radar_epoch = self.radar_epoch.wrapping_add(1);
            self.recompute_forecast_and_radar(progress);
        }
    }

    pub fn force_condition(&mut self, condition: WeatherCondition, wetness: f32) {
        self.regime = WeatherRegime::StaticLocked;
        self.condition = condition;
        self.rain_intensity = condition.target_rain_intensity();
        self.track_wetness = wetness.clamp(0.0, 1.0);
        self.drying_line_dryness = (1.0 - self.track_wetness).clamp(0.0, 1.0);
        self.keyframes[0] = (0.0, condition, self.rain_intensity);
        self.keyframes[1] = (1.0, condition, self.rain_intensity);
        self.keyframe_len = 2;
        self.forecast_ticks_since_update = 0;
        self.radar_epoch = self.radar_epoch.wrapping_add(1);
        self.recompute_forecast_and_radar(self.last_progress);
    }

    pub fn scheduled_target_at_progress(&self, progress: f32) -> (WeatherCondition, f32) {
        let p = progress.clamp(0.0, 1.0);
        let mut current = (self.condition, self.rain_intensity);
        for &(kp, cond, rain) in &self.keyframes[..self.keyframe_len] {
            if kp <= p {
                current = (cond, rain);
            } else {
                break;
            }
        }
        current
    }

    pub fn to_telemetry(&self) -> WeatherTelemetry {
        WeatherTelemetry {
            weather_condition: self.condition,
            track_wetness: self.track_wetness,
            rain_intensity: self.rain_intensity,
            drying_line_factor: self.drying_line_dryness,
            track_temp_c: self.track_temp_c,
            ambient_temp_c: self.ambient_temp_c,
            forecast_wetness: self.forecast_wetness,
        }
    }

    pub fn state_hash_mix(&self) -> u64 {
        let mut h = self.radar_epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= self.rng.get_word_pos() as u64;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        for step in &self.radar.steps {
            h ^= (step.lap_offset as u64) << 8 | step.predicted_condition.as_u8() as u64;
            h ^= step.rain_probability.to_bits() as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    fn duration_rate_scale(&self) -> f32 {
        (53.0 / self.total_laps.max(1) as f32)
            .powf(0.65)
            .clamp(1.0, 5.0)
    }

    fn recompute_forecast_and_radar(&mut self, current_progress: f32) {
        let mut sim_w = self.track_wetness;
        let mut sim_r = self.rain_intensity;
        let sim_dt = 4.0_f32;
        let scale = if self.regime == WeatherRegime::StaticLocked {
            1.0
        } else {
            self.duration_rate_scale()
        };
        let inv_laps = 1.0 / self.total_laps.max(1) as f32;

        let mut radar_rng = ChaCha8Rng::seed_from_u64(
            self.radar_seed ^ self.radar_epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );

        let mut forecast = [0.0_f32; RADAR_HORIZON_LAPS];
        let mut steps = [RadarForecastStep {
            lap_offset: 1,
            predicted_condition: self.condition,
            rain_probability: 0.0,
            confidence: RADAR_CONFIDENCE_BY_OFFSET[0],
        }; RADAR_HORIZON_LAPS];

        for i in 0..RADAR_HORIZON_LAPS {
            let lap_offset = (i + 1) as u8;
            let future_p = (current_progress + lap_offset as f32 * inv_laps).clamp(0.0, 1.0);
            let (truth_cond, truth_rain) = self.scheduled_target_at_progress(future_p);

            let mut t = 0.0_f64;
            while t < ESTIMATED_LAP_TIME_SEC {
                t += sim_dt as f64;
                sim_r = (sim_r + (truth_rain - sim_r) * (sim_dt * 0.06 * scale).min(1.0))
                    .clamp(0.0, 1.0);
                let evap = match truth_cond {
                    WeatherCondition::Clear => 0.0085,
                    WeatherCondition::Overcast => 0.0040,
                    WeatherCondition::LightRain => 0.0010,
                    WeatherCondition::HeavyRain => 0.0,
                } * scale;
                sim_w = (sim_w + (sim_r * 0.022 * scale - evap * sim_w.max(0.0).sqrt()) * sim_dt)
                    .clamp(0.0, 1.0);
            }
            forecast[i] = sim_w;

            let confidence = RADAR_CONFIDENCE_BY_OFFSET[i];
            let predicted_condition = if self.regime == WeatherRegime::StaticLocked
                || radar_rng.gen::<f32>() < confidence
            {
                truth_cond
            } else {
                perturb_condition(&mut radar_rng, truth_cond)
            };
            let base_rain_prob = match predicted_condition {
                WeatherCondition::Clear => 0.05,
                WeatherCondition::Overcast => 0.22,
                WeatherCondition::LightRain => 0.78,
                WeatherCondition::HeavyRain => 0.94,
            };
            let rain_probability = if self.regime == WeatherRegime::StaticLocked {
                if predicted_condition.is_rain() {
                    base_rain_prob
                } else {
                    0.0
                }
            } else {
                let uncertainty = 1.0 - confidence;
                (base_rain_prob * (1.0 - 0.55 * uncertainty) + 0.45 * 0.55 * uncertainty)
                    .clamp(0.0, 1.0)
            };

            steps[i] = RadarForecastStep {
                lap_offset,
                predicted_condition,
                rain_probability,
                confidence,
            };
        }

        self.forecast_wetness = forecast;
        self.radar = WeatherRadar { steps };
    }
}

fn preset_parameters(
    preset: WeatherPreset,
    rng: &mut ChaCha8Rng,
) -> (f32, f32, WeatherCondition, f32) {
    match preset {
        WeatherPreset::Rain => (
            rng.gen_range(16.0..=20.0),
            rng.gen_range(2.0..=5.0),
            WeatherCondition::LightRain,
            0.65,
        ),
        WeatherPreset::Normal => (
            rng.gen_range(22.0..=26.0),
            rng.gen_range(12.0..=16.0),
            WeatherCondition::Clear,
            0.0,
        ),
        WeatherPreset::Hot => (
            rng.gen_range(33.0..=39.0),
            rng.gen_range(16.0..=23.0),
            WeatherCondition::Clear,
            0.0,
        ),
        WeatherPreset::Cold => (
            rng.gen_range(10.0..=15.0),
            rng.gen_range(4.0..=8.0),
            WeatherCondition::Overcast,
            0.0,
        ),
    }
}

fn sample_regime(rng: &mut ChaCha8Rng, climate: &ClimateProfile) -> WeatherRegime {
    let r: f32 = rng.gen();
    let c1 = climate.prob_dry_stable;
    let c2 = c1 + climate.prob_dry_to_wet;
    let c3 = c2 + climate.prob_wet_to_dry;
    if r < c1 {
        WeatherRegime::DryStable
    } else if r < c2 {
        WeatherRegime::DryToWet
    } else if r < c3 {
        WeatherRegime::WetToDry
    } else {
        WeatherRegime::Changeable
    }
}

fn build_progress_keyframes(
    rng: &mut ChaCha8Rng,
    regime: WeatherRegime,
    init_cond_override: Option<WeatherCondition>,
) -> ([(f32, WeatherCondition, f32); MAX_KEYFRAMES], usize) {
    let mut kf = [(0.0_f32, WeatherCondition::Clear, 0.0_f32); MAX_KEYFRAMES];
    let len = match regime {
        WeatherRegime::StaticLocked => {
            let cond = init_cond_override.unwrap_or(WeatherCondition::Clear);
            kf[0] = (0.0, cond, cond.target_rain_intensity());
            kf[1] = (1.0, cond, cond.target_rain_intensity());
            2
        }
        WeatherRegime::DryStable => {
            let start = init_cond_override.unwrap_or_else(|| {
                if rng.gen_bool(0.72) {
                    WeatherCondition::Clear
                } else {
                    WeatherCondition::Overcast
                }
            });
            kf[0] = (0.0, start, 0.0);
            let mid = rng.gen_range(0.35..=0.65);
            let next = if start == WeatherCondition::Clear && rng.gen_bool(0.35) {
                WeatherCondition::Overcast
            } else {
                start
            };
            kf[1] = (mid, next, 0.0);
            kf[2] = (1.0, next, 0.0);
            3
        }
        WeatherRegime::DryToWet => {
            let start = init_cond_override.unwrap_or(WeatherCondition::Clear);
            let onset: f32 = rng.gen_range(0.25..=0.80);
            let cloud = (onset - 0.08).max(0.05);
            let rain_cond = if rng.gen_bool(0.45) {
                WeatherCondition::HeavyRain
            } else {
                WeatherCondition::LightRain
            };
            let rain_val = match rain_cond {
                WeatherCondition::HeavyRain => rng.gen_range(0.72..=0.95),
                _ => rng.gen_range(0.35..=0.58),
            };
            kf[0] = (0.0, start, 0.0);
            kf[1] = (cloud, WeatherCondition::Overcast, 0.0);
            kf[2] = (onset, rain_cond, rain_val);
            kf[3] = (1.0, rain_cond, rain_val);
            4
        }
        WeatherRegime::WetToDry => {
            let stop: f32 = rng.gen_range(0.20..=0.65);
            let clear_p = (stop + 0.14).min(0.95);
            let start_cond = init_cond_override
                .filter(|c| c.is_rain())
                .unwrap_or_else(|| {
                    if rng.gen_bool(0.50) {
                        WeatherCondition::HeavyRain
                    } else {
                        WeatherCondition::LightRain
                    }
                });
            kf[0] = (0.0, start_cond, start_cond.target_rain_intensity());
            kf[1] = (stop, WeatherCondition::Overcast, 0.0);
            kf[2] = (clear_p, WeatherCondition::Clear, 0.0);
            kf[3] = (1.0, WeatherCondition::Clear, 0.0);
            4
        }
        WeatherRegime::Changeable => {
            let start = init_cond_override.unwrap_or(WeatherCondition::Overcast);
            let two_cells = rng.gen_bool(0.55);
            if two_cells {
                let s1 = rng.gen_range(0.15..=0.28);
                let e1 = rng.gen_range(0.36..=0.46);
                let s2 = rng.gen_range(0.58..=0.70);
                let e2 = rng.gen_range(0.76..=0.85);
                kf[0] = (0.0, start, start.target_rain_intensity());
                kf[1] = (s1, WeatherCondition::LightRain, rng.gen_range(0.35..=0.58));
                kf[2] = (e1, WeatherCondition::Overcast, 0.0);
                kf[3] = (s2, WeatherCondition::HeavyRain, rng.gen_range(0.70..=0.92));
                kf[4] = (e2, WeatherCondition::Overcast, 0.0);
                kf[5] = (1.0, WeatherCondition::Clear, 0.0);
                6
            } else {
                let s1 = rng.gen_range(0.20..=0.42);
                let e1 = rng.gen_range(0.58..=0.82);
                let peak = if rng.gen_bool(0.5) {
                    WeatherCondition::HeavyRain
                } else {
                    WeatherCondition::LightRain
                };
                kf[0] = (0.0, start, start.target_rain_intensity());
                kf[1] = (s1, peak, peak.target_rain_intensity());
                kf[2] = (e1, WeatherCondition::Overcast, 0.0);
                kf[3] = (1.0, WeatherCondition::Clear, 0.0);
                4
            }
        }
    };
    (kf, len)
}

fn compute_ambient_temp(
    base_ambient_c: f32,
    session_time: SessionTime,
    condition: WeatherCondition,
    progress: f32,
    config: WeatherConfig,
) -> f32 {
    if let WeatherConfig::QuickRace {
        preset,
        dynamic_weather: false,
    } = config
    {
        return match preset {
            WeatherPreset::Hot => (base_ambient_c).clamp(33.0, 42.0),
            WeatherPreset::Cold => (base_ambient_c).clamp(8.0, 16.0),
            WeatherPreset::Normal => (base_ambient_c).clamp(20.0, 28.0),
            WeatherPreset::Rain => (base_ambient_c).clamp(14.0, 22.0),
        };
    }
    let time_drift = match session_time {
        SessionTime::Afternoon => 1.8 * (progress * std::f32::consts::PI).sin() - 1.2 * progress,
        SessionTime::Twilight => -3.8 * progress,
        SessionTime::Night => -1.8 * progress,
    };
    let weather_cool = match condition {
        WeatherCondition::Clear => 0.0,
        WeatherCondition::Overcast => -1.4,
        WeatherCondition::LightRain => -2.8,
        WeatherCondition::HeavyRain => -4.2,
    };
    (base_ambient_c + time_drift + weather_cool).clamp(0.0, 50.0)
}

fn compute_effective_solar_delta(
    base_solar_delta_c: f32,
    session_time: SessionTime,
    condition: WeatherCondition,
    track_wetness: f32,
    config: WeatherConfig,
) -> f32 {
    let evap_cooling = 5.5 * track_wetness.clamp(0.0, 1.0);
    if let WeatherConfig::QuickRace { preset, .. } = config {
        let preset_delta = match preset {
            WeatherPreset::Hot => match condition {
                WeatherCondition::Clear => base_solar_delta_c.clamp(16.0, 23.0),
                WeatherCondition::Overcast => 9.0,
                _ => 4.0,
            },
            WeatherPreset::Normal => match condition {
                WeatherCondition::Clear => base_solar_delta_c.clamp(12.0, 18.0),
                WeatherCondition::Overcast => 6.0,
                _ => 3.0,
            },
            WeatherPreset::Cold => match condition {
                WeatherCondition::Overcast | WeatherCondition::Clear => {
                    base_solar_delta_c.clamp(2.0, 8.0)
                }
                _ => 1.5,
            },
            WeatherPreset::Rain => match condition {
                WeatherCondition::Clear => 12.0,
                WeatherCondition::Overcast => 5.0,
                _ => base_solar_delta_c.clamp(2.0, 5.0),
            },
        };
        return (preset_delta - evap_cooling).max(0.5);
    }

    let time_factor = match session_time {
        SessionTime::Afternoon => 1.0,
        SessionTime::Twilight => 0.42,
        SessionTime::Night => 0.22,
    };
    let cloud_factor = match condition {
        WeatherCondition::Clear => 1.0,
        WeatherCondition::Overcast => 0.42,
        WeatherCondition::LightRain => 0.22,
        WeatherCondition::HeavyRain => 0.12,
    };
    let min_solar = match (session_time, condition) {
        (SessionTime::Afternoon, WeatherCondition::Clear) => 15.0,
        (SessionTime::Night, _) | (_, WeatherCondition::Overcast) => 2.0,
        _ => 1.5,
    };
    let max_solar = match (session_time, condition) {
        (SessionTime::Afternoon, WeatherCondition::Clear) => 25.0,
        (SessionTime::Night, _) | (_, WeatherCondition::Overcast) => 6.0,
        _ => 8.0,
    };
    let raw_delta = base_solar_delta_c * time_factor * cloud_factor;
    (raw_delta.clamp(min_solar, max_solar) - evap_cooling).max(0.5)
}

fn perturb_condition(rng: &mut ChaCha8Rng, truth: WeatherCondition) -> WeatherCondition {
    match truth {
        WeatherCondition::Clear => {
            if rng.gen_bool(0.75) {
                WeatherCondition::Overcast
            } else {
                WeatherCondition::LightRain
            }
        }
        WeatherCondition::Overcast => {
            if rng.gen_bool(0.5) {
                WeatherCondition::Clear
            } else {
                WeatherCondition::LightRain
            }
        }
        WeatherCondition::LightRain => {
            if rng.gen_bool(0.5) {
                WeatherCondition::Overcast
            } else {
                WeatherCondition::HeavyRain
            }
        }
        WeatherCondition::HeavyRain => WeatherCondition::LightRain,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_weather_is_deterministic() {
        let mut w1 = WeatherState::new(42);
        let mut w2 = WeatherState::new(42);
        for tick in 0..3600 {
            let t = tick as f64 / 60.0;
            w1.step(1.0 / 60.0, t, 8);
            w2.step(1.0 / 60.0, t, 8);
        }
        assert_eq!(w1.track_wetness.to_bits(), w2.track_wetness.to_bits());
        assert_eq!(w1.rain_intensity.to_bits(), w2.rain_intensity.to_bits());
        assert_eq!(w1.forecast_wetness, w2.forecast_wetness);
        assert_eq!(w1.radar, w2.radar);
    }

    #[test]
    fn drying_line_forms_faster_with_cars_after_rain() {
        let mut with_cars = WeatherState::with_initial(7, WeatherCondition::Clear, 0.6);
        with_cars.force_condition(WeatherCondition::Clear, 0.6);
        let mut no_cars = with_cars.clone();

        for tick in 0..1800 {
            let t = tick as f64 / 60.0;
            with_cars.step(1.0 / 60.0, t, crate::NUM_CARS as u32);
            no_cars.step(1.0 / 60.0, t, 0);
        }
        assert!(with_cars.drying_line_dryness > no_cars.drying_line_dryness);
        for f in with_cars.forecast_wetness {
            assert!((0.0..=1.0).contains(&f) && f.is_finite());
        }
    }

    #[test]
    fn lap_presets_quick_race_overrides_and_radar_horizon() {
        let climate = ClimateProfile::monza_september();
        assert_eq!(LapPreset::Laps5.resolve_laps(53), 5);
        assert_eq!(LapPreset::Laps7.resolve_laps(53), 7);
        assert_eq!(LapPreset::Laps10.resolve_laps(53), 10);
        assert_eq!(LapPreset::Laps15.resolve_laps(53), 15);
        assert_eq!(LapPreset::Full.resolve_laps(53), 53);

        for (preset, expected_cond) in [
            (WeatherPreset::Rain, WeatherCondition::LightRain),
            (WeatherPreset::Normal, WeatherCondition::Clear),
            (WeatherPreset::Hot, WeatherCondition::Clear),
            (WeatherPreset::Cold, WeatherCondition::Overcast),
        ] {
            let mut locked = WeatherState::from_climate(
                99,
                climate,
                WeatherConfig::QuickRace {
                    preset,
                    dynamic_weather: false,
                },
                10,
            );
            assert_eq!(locked.regime, WeatherRegime::StaticLocked);
            assert_eq!(locked.condition, expected_cond);
            for step in 0..600 {
                locked.step_with_progress(1.0 / 60.0, step as f64 / 60.0, step as f32 / 600.0, 10);
                assert_eq!(locked.condition, expected_cond);
            }
            assert_eq!(locked.radar.steps.len(), RADAR_HORIZON_LAPS);
            for (idx, r) in locked.radar.steps.iter().enumerate() {
                assert_eq!(r.lap_offset, (idx + 1) as u8);
                assert_eq!(r.predicted_condition, expected_cond);
                assert!((0.0..=1.0).contains(&r.rain_probability));
                assert!((0.0..=1.0).contains(&r.confidence));
            }
        }

        // Dynamic QuickRace dry presets always start dry.
        for seed in 0..50_u64 {
            let ws = WeatherState::from_climate(
                seed,
                climate,
                WeatherConfig::QuickRace {
                    preset: WeatherPreset::Normal,
                    dynamic_weather: true,
                },
                10,
            );
            assert!(!ws.condition.is_rain() && ws.track_wetness == 0.0);
        }
    }
}
