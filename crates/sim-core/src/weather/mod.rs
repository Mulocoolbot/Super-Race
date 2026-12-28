use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::telemetry::WeatherTelemetry;

const ESTIMATED_LAP_TIME_SEC: f64 = 82.0;
const FORECAST_UPDATE_INTERVAL_TICKS: u32 = 30;
const WEATHER_SCHEDULE_CAP: usize = 64;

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

#[derive(Debug, Clone)]
pub struct WeatherState {
    pub condition: WeatherCondition,
    pub rain_intensity: f32,
    pub track_wetness: f32,
    pub drying_line_dryness: f32,
    pub ambient_temp_c: f32,
    pub track_temp_c: f32,
    pub forecast_wetness: [f32; 5],
    rng: ChaCha8Rng,
    schedule: [(f64, WeatherCondition, f32); WEATHER_SCHEDULE_CAP],
    schedule_len: usize,
    forecast_ticks_since_update: u32,
}

impl WeatherState {
    pub fn new(seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5745_4154_4845_5201);
        let ambient_temp_c = 20.0 + rng.gen_range(0.0..12.0);
        let initial_condition = if rng.gen_bool(0.75) {
            WeatherCondition::Clear
        } else {
            WeatherCondition::Overcast
        };
        let track_temp_c =
            (ambient_temp_c + initial_condition.target_track_temp_offset()).clamp(5.0, 65.0);
        let (schedule, schedule_len) = build_schedule(&mut rng, initial_condition, 0.0);

        let mut state = Self {
            condition: initial_condition,
            rain_intensity: 0.0,
            track_wetness: 0.0,
            drying_line_dryness: 1.0,
            ambient_temp_c,
            track_temp_c,
            forecast_wetness: [0.0; 5],
            rng,
            schedule,
            schedule_len,
            forecast_ticks_since_update: 0,
        };
        state.recompute_forecast(0.0);
        state
    }

    pub fn with_initial(seed: u64, condition: WeatherCondition, initial_wetness: f32) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5745_4154_4845_5202);
        let ambient_temp_c = 19.0 + rng.gen_range(0.0..9.0);
        let wetness = initial_wetness.clamp(0.0, 1.0);
        let rain_intensity = condition.target_rain_intensity();
        let track_temp_c = (ambient_temp_c + condition.target_track_temp_offset()).clamp(5.0, 65.0);
        let (schedule, schedule_len) = build_schedule(&mut rng, condition, rain_intensity);

        let mut state = Self {
            condition,
            rain_intensity,
            track_wetness: wetness,
            drying_line_dryness: (1.0 - wetness).clamp(0.0, 1.0),
            ambient_temp_c,
            track_temp_c,
            forecast_wetness: [wetness; 5],
            rng,
            schedule,
            schedule_len,
            forecast_ticks_since_update: 0,
        };
        state.recompute_forecast(0.0);
        state
    }

    pub fn step(&mut self, dt: f32, race_time_sec: f64, racing_line_cars: u32) {
        if !dt.is_finite() || dt <= 0.0 || !race_time_sec.is_finite() {
            return;
        }
        self.ensure_schedule_horizon(race_time_sec, race_time_sec + 6.0 * ESTIMATED_LAP_TIME_SEC);

        let (target_cond, target_rain) = self.scheduled_target(race_time_sec);
        let micro_gust: f32 = self.rng.gen_range(-0.008..0.008);
        let rain_blend = (dt * 0.06).clamp(0.0, 1.0);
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

        let rain_add_rate = self.rain_intensity * 0.022;
        let solar_evap = match self.condition {
            WeatherCondition::Clear => 0.0085,
            WeatherCondition::Overcast => 0.0040,
            WeatherCondition::LightRain => 0.0010,
            WeatherCondition::HeavyRain => 0.0,
        };
        let wetness_delta = (rain_add_rate - solar_evap * self.track_wetness.max(0.0).sqrt()) * dt;
        self.track_wetness = (self.track_wetness + wetness_delta).clamp(0.0, 1.0);

        if self.rain_intensity < 0.05 && self.track_wetness > 0.02 {
            let car_dispersal = (racing_line_cars as f32 * 0.0016).min(0.025);
            let natural_dry = solar_evap * 0.8;
            self.drying_line_dryness =
                (self.drying_line_dryness + (car_dispersal + natural_dry) * dt).clamp(0.0, 1.0);
        } else if self.rain_intensity >= 0.05 {
            let washout = self.rain_intensity * 0.032;
            self.drying_line_dryness = (self.drying_line_dryness - washout * dt).clamp(0.0, 1.0);
        } else {
            self.drying_line_dryness = 1.0;
        }

        let target_track_temp = (self.ambient_temp_c + self.condition.target_track_temp_offset()
            - 4.5 * self.track_wetness)
            .clamp(5.0, 65.0);
        let temp_blend = (dt * 0.02).clamp(0.0, 1.0);
        self.track_temp_c = (self.track_temp_c
            + (target_track_temp - self.track_temp_c) * temp_blend)
            .clamp(5.0, 65.0);

        self.forecast_ticks_since_update = self.forecast_ticks_since_update.saturating_add(1);
        if self.forecast_ticks_since_update >= FORECAST_UPDATE_INTERVAL_TICKS {
            self.forecast_ticks_since_update = 0;
            self.recompute_forecast(race_time_sec);
        }
    }

    pub fn force_condition(&mut self, condition: WeatherCondition, wetness: f32) {
        self.condition = condition;
        self.rain_intensity = condition.target_rain_intensity();
        self.track_wetness = wetness.clamp(0.0, 1.0);
        self.drying_line_dryness = (1.0 - self.track_wetness).clamp(0.0, 1.0);
        self.schedule[0] = (0.0, condition, self.rain_intensity);
        self.schedule[1] = (36000.0, condition, self.rain_intensity);
        self.schedule_len = 2;
        self.forecast_ticks_since_update = 0;
        self.recompute_forecast(0.0);
    }

    pub fn to_telemetry(&self) -> WeatherTelemetry {
        WeatherTelemetry {
            weather_condition: self.condition,
            track_wetness: self.track_wetness,
            rain_intensity: self.rain_intensity,
            drying_line_factor: self.drying_line_dryness,
            track_temp_c: self.track_temp_c,
            air_temp_c: self.ambient_temp_c,
            forecast_wetness: self.forecast_wetness,
        }
    }

    fn scheduled_target(&self, time_sec: f64) -> (WeatherCondition, f32) {
        let mut current = (self.condition, self.rain_intensity);
        for &(t, cond, rain) in &self.schedule[..self.schedule_len] {
            if t <= time_sec {
                current = (cond, rain);
            } else {
                break;
            }
        }
        current
    }

    fn push_schedule_entry(&mut self, entry: (f64, WeatherCondition, f32), race_time_sec: f64) {
        if self.schedule_len >= WEATHER_SCHEDULE_CAP {
            let mut keep_from = 0_usize;
            for (idx, &(t, _, _)) in self.schedule[..self.schedule_len].iter().enumerate() {
                if t <= race_time_sec {
                    keep_from = idx;
                } else {
                    break;
                }
            }
            if keep_from > 0 {
                self.schedule.copy_within(keep_from..self.schedule_len, 0);
                self.schedule_len -= keep_from;
            } else {
                self.schedule.copy_within(1..self.schedule_len, 0);
                self.schedule_len -= 1;
            }
        }
        self.schedule[self.schedule_len] = entry;
        self.schedule_len += 1;
    }

    fn ensure_schedule_horizon(&mut self, race_time_sec: f64, horizon_sec: f64) {
        let mut last = if self.schedule_len > 0 {
            self.schedule[self.schedule_len - 1]
        } else {
            (0.0, WeatherCondition::Clear, 0.0)
        };
        while last.0 < horizon_sec {
            let step_sec = self.rng.gen_range(240.0..540.0);
            let next_cond = next_weather_phase(&mut self.rng, last.1);
            let next_rain = match next_cond {
                WeatherCondition::Clear | WeatherCondition::Overcast => 0.0,
                WeatherCondition::LightRain => self.rng.gen_range(0.30..0.55),
                WeatherCondition::HeavyRain => self.rng.gen_range(0.72..0.98),
            };
            last = (last.0 + step_sec, next_cond, next_rain);
            self.push_schedule_entry(last, race_time_sec);
        }
    }

    fn recompute_forecast(&mut self, race_time_sec: f64) {
        let mut sim_w = self.track_wetness;
        let mut sim_r = self.rain_intensity;
        let sim_dt = 4.0_f32;
        let mut t = race_time_sec;

        let mut forecast = [0.0_f32; 5];
        for slot in &mut forecast {
            let target_t = t + ESTIMATED_LAP_TIME_SEC;
            while t < target_t {
                t += sim_dt as f64;
                let (tc, tr) = self.scheduled_target(t);
                sim_r = (sim_r + (tr - sim_r) * (sim_dt * 0.06).min(1.0)).clamp(0.0, 1.0);
                let evap = match tc {
                    WeatherCondition::Clear => 0.0085,
                    WeatherCondition::Overcast => 0.0040,
                    WeatherCondition::LightRain => 0.0010,
                    WeatherCondition::HeavyRain => 0.0,
                };
                sim_w = (sim_w + (sim_r * 0.022 - evap * sim_w.max(0.0).sqrt()) * sim_dt)
                    .clamp(0.0, 1.0);
            }
            *slot = sim_w;
        }
        self.forecast_wetness = forecast;
    }
}

fn build_schedule(
    rng: &mut ChaCha8Rng,
    initial: WeatherCondition,
    initial_rain: f32,
) -> ([(f64, WeatherCondition, f32); WEATHER_SCHEDULE_CAP], usize) {
    let mut schedule = [(0.0, WeatherCondition::Clear, 0.0); WEATHER_SCHEDULE_CAP];
    schedule[0] = (0.0, initial, initial_rain);
    let mut len = 1_usize;
    let mut t = rng.gen_range(260.0..480.0);
    let mut cond = initial;
    while t < 6000.0 && len < WEATHER_SCHEDULE_CAP {
        cond = next_weather_phase(rng, cond);
        let rain = match cond {
            WeatherCondition::Clear | WeatherCondition::Overcast => 0.0,
            WeatherCondition::LightRain => rng.gen_range(0.30..0.55),
            WeatherCondition::HeavyRain => rng.gen_range(0.72..0.98),
        };
        schedule[len] = (t, cond, rain);
        len += 1;
        t += rng.gen_range(240.0..540.0);
    }
    (schedule, len)
}

fn next_weather_phase(rng: &mut ChaCha8Rng, current: WeatherCondition) -> WeatherCondition {
    let r: f32 = rng.gen();
    match current {
        WeatherCondition::Clear => {
            if r < 0.55 {
                WeatherCondition::Clear
            } else {
                WeatherCondition::Overcast
            }
        }
        WeatherCondition::Overcast => {
            if r < 0.40 {
                WeatherCondition::Clear
            } else if r < 0.78 {
                WeatherCondition::LightRain
            } else {
                WeatherCondition::Overcast
            }
        }
        WeatherCondition::LightRain => {
            if r < 0.38 {
                WeatherCondition::Overcast
            } else if r < 0.72 {
                WeatherCondition::HeavyRain
            } else {
                WeatherCondition::LightRain
            }
        }
        WeatherCondition::HeavyRain => {
            if r < 0.65 {
                WeatherCondition::LightRain
            } else {
                WeatherCondition::HeavyRain
            }
        }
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
}
