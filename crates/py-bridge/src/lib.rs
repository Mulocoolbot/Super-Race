#![allow(clippy::useless_conversion)] // pyo3 0.22 #[pymethods] emits PyErr::from under rustc 1.100

pub mod harvest;
pub mod replay_writer;

use std::path::Path;

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use sim_core::{
    compute_step_reward, encode_surrogate_features, load_track_from_path, CarAction, DriverPolicy,
    DriverScratch, RewardInput, RewardPrevState, SimWorld, SurrogateModel, SurrogateScratch, Track,
    TyreCompound, WeatherCondition, ACT_DIM, FIXED_DT, KAPPA_CORNER, NUM_CARS, OBS_DIM,
    SURROGATE_IN_DIM, SURROGATE_OUT_DIM,
};

const ON_POLICY_AGENTS_STAGE3: usize = 14;
const LEAGUE_AGENTS_STAGE3: usize = NUM_CARS - ON_POLICY_AGENTS_STAGE3;
const STYLE_RESAMPLE_PROB: f64 = 0.30;
const STAGE1_MAX_TICKS: u32 = 10800; // 180s (2 Monza laps)
const STAGE2_MAX_TICKS: u32 = 10800; // 180s (2+ Monza laps) so style_vec resampling fires mid-episode
const STAGE3_MAX_TICKS: u32 = 10800;
const ALL_COMPOUNDS: [TyreCompound; 5] = [
    TyreCompound::Soft,
    TyreCompound::Medium,
    TyreCompound::Hard,
    TyreCompound::Intermediate,
    TyreCompound::FullWet,
];

#[derive(Clone, Default)]
struct EpisodeMetrics {
    completed_laps: u32,
    lap_start_tick: u32,
    last_lap_time_sec: f32,
    track_limits_violations: u32,
    wall_hits: u32,
    car_hits: u32,
    tyre_wear: f32,
    tyre_temp_c: f32,
    finish_position: u8,
    style_resampled_count: u32,
    terminal_obs: [f32; OBS_DIM],
}

struct SingleEnv {
    world: SimWorld,
    rng: ChaCha8Rng,
    stage: u8,
    episode_idx: u64,
    ticks_in_ep: u32,
    custom_style_vecs: Option<[[f32; 5]; NUM_CARS]>,
    reward_prev: [RewardPrevState; NUM_CARS],
    metrics: [EpisodeMetrics; NUM_CARS],
    league_assignment: [usize; LEAGUE_AGENTS_STAGE3],
    scratches: [DriverScratch; NUM_CARS],
}

impl SingleEnv {
    fn new(track: Track, base_seed: u64, env_idx: usize, stage: u8) -> Self {
        let seed = base_seed.wrapping_add(env_idx as u64);
        let rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA1B2_C3D4_E5F6_0718);
        let world = SimWorld::new(track, seed);
        Self {
            world,
            rng,
            stage,
            episode_idx: 0,
            ticks_in_ep: 0,
            custom_style_vecs: None,
            reward_prev: [RewardPrevState::default(); NUM_CARS],
            metrics: std::array::from_fn(|_| EpisodeMetrics::default()),
            league_assignment: [0; LEAGUE_AGENTS_STAGE3],
            scratches: std::array::from_fn(|_| DriverScratch::default()),
        }
    }

    fn active_agent_count(&self) -> usize {
        if self.stage == 3 {
            ON_POLICY_AGENTS_STAGE3
        } else {
            1
        }
    }

    fn max_episode_ticks(&self) -> u32 {
        match self.stage {
            1 => STAGE1_MAX_TICKS,
            2 => STAGE2_MAX_TICKS,
            _ => STAGE3_MAX_TICKS,
        }
    }

    fn reset(&mut self, seed_override: Option<u64>, league_len: usize) {
        if let Some(s) = seed_override {
            self.rng = ChaCha8Rng::seed_from_u64(s ^ 0xA1B2_C3D4_E5F6_0718);
            self.episode_idx = 0;
        } else {
            self.episode_idx = self.episode_idx.wrapping_add(1);
        }
        self.ticks_in_ep = 0;

        let track_len = self.world.track().total_length;
        // Stage 1-2 mix 50% braking-zone corner approaches with 50% uniform track spawns
        // so PPO gets dense chicane braking & apex-turning experience.
        let corner_approaches: [f32; 5] = [430.0, 1610.0, 1940.0, 3090.0, 4500.0];
        let use_corner_spawn = self.stage < 3 && self.rng.gen_bool(0.50);
        let start_s = if use_corner_spawn {
            let base = corner_approaches[self.rng.gen_range(0..corner_approaches.len())];
            (base + self.rng.gen_range(-35.0_f32..=35.0_f32)).rem_euclid(track_len)
        } else {
            self.rng.gen_range(0.0..track_len)
        };

        // Stage 3 uses ONE shared formation speed (30% standing grid start, 70% rolling)
        // so trailing rows never rear-end leading rows on spawn.
        let stage3_standing = self.stage == 3 && self.rng.gen_bool(0.30);
        let stage3_formation_spd: f32 = if stage3_standing {
            0.0
        } else {
            self.rng.gen_range(35.0_f32..=50.0_f32)
        };
        let grid_slots_copy: [(f32, f32); NUM_CARS] = std::array::from_fn(|idx| {
            let gs = &self.world.track().grid_slots[idx];
            (gs.s_m, gs.lateral_offset_m)
        });

        let (compound, wetness, track_temp_c, ambient_temp_c, condition) = match self.stage {
            1 => (
                TyreCompound::Medium,
                0.0_f32,
                32.0_f32,
                22.0_f32,
                WeatherCondition::Clear,
            ),
            _ => {
                let comp = ALL_COMPOUNDS[self.rng.gen_range(0..ALL_COMPOUNDS.len())];
                let wet_roll: f32 = self.rng.gen();
                let (cond, wet) = if wet_roll < 0.50 {
                    (WeatherCondition::Clear, 0.0_f32)
                } else if wet_roll < 0.78 {
                    (WeatherCondition::LightRain, self.rng.gen_range(0.18..=0.55))
                } else {
                    (WeatherCondition::HeavyRain, self.rng.gen_range(0.60..=0.95))
                };
                let amb: f32 = self.rng.gen_range(12.0_f32..=34.0_f32);
                let trk = (amb + self.rng.gen_range(3.0_f32..=18.0_f32)).clamp(15.0_f32, 52.0_f32);
                (comp, wet, trk, amb, cond)
            }
        };

        {
            let ws = self.world.weather_mut();
            ws.force_condition(condition, wetness);
            ws.ambient_temp_c = ambient_temp_c;
            ws.track_temp_c = track_temp_c;
        }

        if league_len > 0 {
            for slot in &mut self.league_assignment {
                *slot = self.rng.gen_range(0..league_len);
            }
        }

        for i in 0..NUM_CARS {
            let is_active = if self.stage == 3 { true } else { i == 0 };
            if !is_active {
                let _ = self.world.set_car_dnf(i, true);
                self.reward_prev[i] = RewardPrevState::default();
                self.metrics[i] = EpisodeMetrics::default();
                continue;
            }

            let (s_pos, lat, speed) = if self.stage == 3 {
                if stage3_standing {
                    (grid_slots_copy[i].0, grid_slots_copy[i].1, 0.0)
                } else {
                    let row = i / 2;
                    let col = i % 2;
                    let s = (start_s - row as f32 * 12.0).rem_euclid(track_len);
                    let l = if col == 0 { -2.4 } else { 2.4 };
                    (s, l, stage3_formation_spd)
                }
            } else if use_corner_spawn {
                let l = self.rng.gen_range(-2.0_f32..=2.0_f32);
                let spd = self.rng.gen_range(55.0_f32..=90.0_f32);
                (start_s, l, spd)
            } else {
                let l = self.rng.gen_range(-2.0_f32..=2.0_f32);
                let spd = self.rng.gen_range(30.0_f32..=60.0_f32);
                (start_s, l, spd)
            };

            let init_wear = if self.stage == 1 {
                0.0
            } else {
                self.rng.gen_range(0.0..=0.45)
            };
            let init_temp = if self.stage == 1 {
                compound.optimal_temp_midpoint_c() - 6.0
            } else {
                (compound.optimal_temp_midpoint_c() + self.rng.gen_range(-22.0..=22.0))
                    .clamp(25.0, 145.0)
            };
            let fuel = if self.stage == 1 {
                80.0
            } else {
                self.rng.gen_range(25.0..=100.0)
            };
            let style = self.sample_or_custom_style(i);

            let _ = self
                .world
                .reset_car_on_track(i, s_pos, lat, speed, compound, init_wear, init_temp, fuel);
            let _ = self.world.set_car_effective_style_vec(i, style);

            self.reward_prev[i] = RewardPrevState {
                steer: 0.0,
                tyre_wear: init_wear,
                rank: (i + 1) as u8,
                ..Default::default()
            };
            self.metrics[i] = EpisodeMetrics {
                finish_position: (i + 1) as u8,
                ..Default::default()
            };
        }
    }

    fn sample_or_custom_style(&mut self, car_idx: usize) -> [f32; 5] {
        if let Some(custom) = self.custom_style_vecs {
            return custom[car_idx];
        }
        if self.stage == 1 {
            return [0.5, 0.5, 0.5, 0.5, 0.5];
        }
        std::array::from_fn(|_| self.rng.gen_range(0.0_f32..=1.0_f32))
    }

    fn write_obs_into(&self, dst: &mut [f32]) {
        let active = self.active_agent_count();
        for i in 0..active {
            let obs = self.world.observe_car(i);
            let offset = i * OBS_DIM;
            dst[offset..offset + OBS_DIM].copy_from_slice(&obs.values);
        }
    }

    fn step_one(
        &mut self,
        on_policy_actions: &[[f32; ACT_DIM]],
        league_pool: &[DriverPolicy],
    ) -> (Vec<f32>, Vec<bool>, Vec<bool>, Vec<Option<EpisodeMetrics>>) {
        let active = self.active_agent_count();
        let mut actions = [CarAction::default(); NUM_CARS];

        for i in 0..active {
            actions[i] = CarAction::from_array(on_policy_actions[i]);
        }

        if self.stage == 3 {
            for slot in 0..LEAGUE_AGENTS_STAGE3 {
                let car_idx = ON_POLICY_AGENTS_STAGE3 + slot;
                if !league_pool.is_empty() {
                    let pol_idx = self.league_assignment[slot] % league_pool.len();
                    let obs = self.world.observe_car(car_idx);
                    actions[car_idx] =
                        league_pool[pol_idx].infer(&obs, &mut self.scratches[car_idx]);
                } else {
                    // Fallback to safe gentle cruise only before league snapshot is provided.
                    actions[car_idx] = actions[car_idx % ON_POLICY_AGENTS_STAGE3];
                }
            }
        }

        let prev_s: [f32; NUM_CARS] = std::array::from_fn(|i| self.world.cars()[i].projection.s);
        let frame = self.world.step(&actions);
        let events = *self.world.last_step_events();
        self.ticks_in_ep = self.ticks_in_ep.saturating_add(1);

        let track = self.world.track();
        let track_len = track.total_length;
        let half_len = 0.5 * track_len;
        let wetness = frame.weather.track_wetness;

        let mut rewards = vec![0.0_f32; active];
        let mut terminated = vec![false; active];
        let mut truncated = vec![false; active];
        let mut env_done = self.ticks_in_ep >= self.max_episode_ticks();
        let mut agent_done_summaries: Vec<Option<EpisodeMetrics>> = vec![None; active];
        let mut pending_resamples: Vec<(usize, [f32; 5])> = Vec::new();

        for i in 0..active {
            let car = &self.world.cars()[i];
            let ev = &events[i];
            let sample = track.sample_at_s(car.projection.s);
            let half_w = if car.projection.lateral_offset < 0.0 {
                sample.width_left
            } else {
                sample.width_right
            }
            .max(1.0);
            let rho = (car.projection.lateral_offset.abs() / half_w).max(0.0);
            let heading_err =
                sim_core::physics::wrap_pi(car.vehicle.yaw - car.projection.heading_rad);
            let kappa_30m = track.lookahead_curvature(car.projection.s, 30.0);
            let kappa_80m = track.lookahead_curvature(car.projection.s, 80.0);
            let spec = car.vehicle.tyres.compound.spec();

            let mut rival_ahead_dist = None;
            let mut rival_ahead_speed = 0.0_f32;
            let mut rival_behind_dist = None;
            let mut min_clearance = 100.0_f32;

            if self.stage == 3 {
                for j in 0..NUM_CARS {
                    if j == i || self.world.cars()[j].dnf {
                        continue;
                    }
                    let other = &self.world.cars()[j];
                    let dx = other.vehicle.pos[0] - car.vehicle.pos[0];
                    let dy = other.vehicle.pos[1] - car.vehicle.pos[1];
                    let dist = (dx * dx + dy * dy).sqrt();
                    let clearance = (dist - 2.0).max(0.0);
                    if clearance < min_clearance {
                        min_clearance = clearance;
                    }
                    let mut ds = other.projection.s - car.projection.s;
                    if ds > half_len {
                        ds -= track_len;
                    } else if ds < -half_len {
                        ds += track_len;
                    }
                    if ds > 0.0 && ds <= 25.0 {
                        if rival_ahead_dist.map(|d| ds < d).unwrap_or(true) {
                            rival_ahead_dist = Some(ds);
                            rival_ahead_speed = other.vehicle.speed_mps;
                        }
                    } else if ds < 0.0 && -ds <= 20.0 {
                        let back_d = -ds;
                        if rival_behind_dist.map(|d| back_d < d).unwrap_or(true) {
                            rival_behind_dist = Some(back_d);
                        }
                    }
                }
            }

            let inside_lane = if kappa_80m.abs() > KAPPA_CORNER {
                (kappa_80m > 0.0 && car.projection.lateral_offset > 0.5)
                    || (kappa_80m < 0.0 && car.projection.lateral_offset < -0.5)
            } else {
                false
            };

            let r_inp = RewardInput {
                stage: self.stage,
                style_vec: car.effective_style_vec,
                delta_s_m: ev.delta_s_m,
                heading_err_rad: heading_err,
                rho,
                cut_violation: ev.new_track_limit_warning,
                wall_hit: ev.wall_hit,
                wall_impact_speed_mps: ev.wall_impact_speed,
                throttle: car.vehicle.last_action.throttle,
                brake: car.vehicle.last_action.brake,
                steer: car.vehicle.last_action.steer,
                speed_mps: car.vehicle.speed_mps,
                slip_angle_rad: car.vehicle.slip_angle_rad,
                tyre_wear: car.vehicle.tyres.wear,
                tyre_temp_c: car.vehicle.tyres.temp_c,
                tyre_opt_min_c: spec.optimal_temp_min_c,
                tyre_opt_max_c: spec.optimal_temp_max_c,
                lockup: ev.max_lockup,
                kappa_30m,
                kappa_80m,
                track_wetness: wetness,
                is_slick: car.vehicle.tyres.compound.is_dry_slick(),
                on_kerb: car.projection.surface_zone == sim_core::SurfaceZone::Kerb,
                rank: car.position,
                rival_ahead_dist_m: rival_ahead_dist,
                rival_ahead_speed_mps: rival_ahead_speed,
                rival_behind_dist_m: rival_behind_dist,
                inside_lane,
                car_hit: ev.car_hit,
                hit_teammate: ev.hit_teammate,
                car_impact_rel_speed_mps: ev.car_impact_rel_speed,
                min_rival_clearance_m: min_clearance,
                race_finished: env_done,
            };

            let out = compute_step_reward(&r_inp, &mut self.reward_prev[i]);
            rewards[i] = out.total;

            let m = &mut self.metrics[i];
            if ev.new_track_limit_warning {
                m.track_limits_violations += 1;
            }
            if ev.wall_hit {
                m.wall_hits += 1;
            }
            if ev.car_hit {
                m.car_hits += 1;
            }
            m.tyre_wear = car.vehicle.tyres.wear;
            m.tyre_temp_c = car.vehicle.tyres.temp_c;
            m.finish_position = car.position;

            let crossed_sf_forward = prev_s[i] > 0.75 * track_len
                && car.projection.s < 0.25 * track_len
                && ev.delta_s_m > 0.0;
            if ev.completed_lap {
                m.completed_laps += 1;
                m.last_lap_time_sec = (self.ticks_in_ep - m.lap_start_tick) as f32 * FIXED_DT;
                m.lap_start_tick = self.ticks_in_ep;
            }
            // Mid-episode style_vec resampling on S/F crossing or lap completion in Stage >= 2.
            if self.stage >= 2
                && self.ticks_in_ep > 120
                && (ev.completed_lap || crossed_sf_forward)
                && self.rng.gen_bool(STYLE_RESAMPLE_PROB)
            {
                let next_style: [f32; 5] =
                    std::array::from_fn(|_| self.rng.gen_range(0.0_f32..=1.0_f32));
                pending_resamples.push((i, next_style));
                m.style_resampled_count += 1;
            }

            if self.stage < 3 && ev.wall_hit && ev.wall_impact_speed > 3.0 {
                terminated[i] = true;
                env_done = true;
            }
            if out.stall_truncated {
                truncated[i] = true;
                if self.stage < 3 {
                    env_done = true;
                }
            }
        }

        for (i, next_style) in pending_resamples {
            let _ = self.world.set_car_effective_style_vec(i, next_style);
        }

        if env_done {
            for i in 0..active {
                if !terminated[i] {
                    truncated[i] = true;
                }
                let mut snap = self.metrics[i].clone();
                snap.terminal_obs = self.world.observe_car(i).values;
                agent_done_summaries[i] = Some(snap);
            }
            self.reset(None, league_pool.len());
        } else {
            for i in 0..active {
                if terminated[i] || truncated[i] {
                    let mut snap = self.metrics[i].clone();
                    snap.terminal_obs = self.world.observe_car(i).values;
                    agent_done_summaries[i] = Some(snap);
                }
            }
        }

        (rewards, terminated, truncated, agent_done_summaries)
    }
}

#[pyclass]
pub struct BatchSimEnv {
    envs: Vec<SingleEnv>,
    track: Track,
    base_seed: u64,
    stage: u8,
    league_pool: Vec<DriverPolicy>,
}

type StepReturn = (
    Py<PyArray2<f32>>,
    Py<PyArray1<f32>>,
    Py<PyArray1<bool>>,
    Py<PyArray1<bool>>,
    PyObject,
);

type RolloutArrays = (Py<PyArray2<f32>>, Py<PyArray2<f32>>);

#[pymethods]
impl BatchSimEnv {
    #[new]
    #[pyo3(signature = (track_path, num_envs=8, stage=1, seed=2026))]
    fn new(track_path: &str, num_envs: usize, stage: u8, seed: u64) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        if !(1..=3).contains(&stage) {
            return Err(PyValueError::new_err("stage must be 1, 2, or 3"));
        }
        let track = load_track_from_path(Path::new(track_path))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let envs = (0..num_envs)
            .map(|i| SingleEnv::new(track.clone(), seed, i, stage))
            .collect();
        Ok(Self {
            envs,
            track,
            base_seed: seed,
            stage,
            league_pool: Vec::new(),
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    #[getter]
    fn total_agents(&self) -> usize {
        let per_env = if self.stage == 3 {
            ON_POLICY_AGENTS_STAGE3
        } else {
            1
        };
        self.envs.len() * per_env
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        OBS_DIM
    }

    #[getter]
    fn act_dim(&self) -> usize {
        ACT_DIM
    }

    #[getter]
    fn stage(&self) -> u8 {
        self.stage
    }

    fn set_stage(&mut self, py: Python<'_>, stage: u8) -> PyResult<()> {
        if !(1..=3).contains(&stage) {
            return Err(PyValueError::new_err("stage must be 1, 2, or 3"));
        }
        self.stage = stage;
        let base_seed = self.base_seed;
        let league_len = self.league_pool.len();
        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .for_each(|(env_idx, env)| {
                    env.stage = stage;
                    env.reset(Some(base_seed.wrapping_add(env_idx as u64)), league_len);
                });
        });
        Ok(())
    }

    fn set_league_policies(&mut self, policy_paths: Vec<String>) -> PyResult<()> {
        let mut loaded = Vec::with_capacity(policy_paths.len());
        for p in policy_paths {
            let pol = DriverPolicy::load_from_path(Path::new(&p)).map_err(|e| {
                PyValueError::new_err(format!("failed to load league policy '{p}': {e}"))
            })?;
            loaded.push(pol);
        }
        self.league_pool = loaded;
        Ok(())
    }

    fn set_style_vecs(&mut self, style_vecs: PyReadonlyArray2<f32>) -> PyResult<()> {
        let shape = style_vecs.shape();
        if shape.len() != 2 || shape[1] != 5 {
            return Err(PyValueError::new_err(format!(
                "style_vecs must have shape (total_agents, 5), got {shape:?}"
            )));
        }
        let expected = self.total_agents();
        if shape[0] != expected {
            return Err(PyValueError::new_err(format!(
                "style_vecs rows ({}) != total_agents ({expected})",
                shape[0]
            )));
        }
        let arr = style_vecs.as_array();
        for (r, row) in arr.rows().into_iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err(PyValueError::new_err(format!(
                        "style_vecs[{r}, {c}] must be finite in [0.0, 1.0], got {v}"
                    )));
                }
            }
        }
        let per_env = if self.stage == 3 {
            ON_POLICY_AGENTS_STAGE3
        } else {
            1
        };
        for (env_idx, env) in self.envs.iter_mut().enumerate() {
            let mut styles = [[0.5_f32; 5]; NUM_CARS];
            for (local, style_slot) in styles.iter_mut().enumerate().take(per_env) {
                let row_idx = env_idx * per_env + local;
                let s = [
                    arr[[row_idx, 0]],
                    arr[[row_idx, 1]],
                    arr[[row_idx, 2]],
                    arr[[row_idx, 3]],
                    arr[[row_idx, 4]],
                ];
                *style_slot = s;
                let _ = env.world.set_car_effective_style_vec(local, s);
            }
            env.custom_style_vecs = Some(styles);
        }
        Ok(())
    }

    #[pyo3(signature = (seed=None))]
    fn reset(&mut self, py: Python<'_>, seed: Option<u64>) -> PyResult<Py<PyArray2<f32>>> {
        let base_seed = seed.unwrap_or(self.base_seed);
        let league_len = self.league_pool.len();
        let per_env = if self.stage == 3 {
            ON_POLICY_AGENTS_STAGE3
        } else {
            1
        };
        let total = self.envs.len() * per_env;
        let mut flat_obs = vec![0.0_f32; total * OBS_DIM];
        let stride = per_env * OBS_DIM;

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(flat_obs.par_chunks_mut(stride))
                .enumerate()
                .for_each(|(env_idx, (env, obs_chunk))| {
                    env.reset(Some(base_seed.wrapping_add(env_idx as u64)), league_len);
                    env.write_obs_into(obs_chunk);
                });
        });

        let arr = PyArray1::from_vec_bound(py, flat_obs).reshape([total, OBS_DIM])?;
        Ok(arr.unbind())
    }

    fn step(&mut self, py: Python<'_>, actions: PyReadonlyArray2<f32>) -> PyResult<StepReturn> {
        let shape = actions.shape();
        let per_env = if self.stage == 3 {
            ON_POLICY_AGENTS_STAGE3
        } else {
            1
        };
        let total = self.envs.len() * per_env;
        if shape.len() != 2 || shape[0] != total || shape[1] != ACT_DIM {
            return Err(PyValueError::new_err(format!(
                "actions must have shape ({total}, {ACT_DIM}), got {shape:?}"
            )));
        }

        let flat_actions: Vec<[f32; ACT_DIM]> = actions
            .as_array()
            .rows()
            .into_iter()
            .map(|r| [r[0], r[1], r[2], r[3]])
            .collect();

        let mut flat_obs = vec![0.0_f32; total * OBS_DIM];
        let mut flat_rew = vec![0.0_f32; total];
        let mut flat_term = vec![false; total];
        let mut flat_trunc = vec![false; total];
        let mut done_summaries: Vec<Vec<Option<EpisodeMetrics>>> =
            (0..self.envs.len()).map(|_| Vec::new()).collect();

        let obs_stride = per_env * OBS_DIM;
        let league_pool = &self.league_pool;

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(flat_obs.par_chunks_mut(obs_stride))
                .zip(flat_rew.par_chunks_mut(per_env))
                .zip(flat_term.par_chunks_mut(per_env))
                .zip(flat_trunc.par_chunks_mut(per_env))
                .zip(done_summaries.par_iter_mut())
                .enumerate()
                .for_each(
                    |(env_idx, (((((env, obs_c), rew_c), term_c), trunc_c), done_slot))| {
                        let a_start = env_idx * per_env;
                        let a_slice = &flat_actions[a_start..a_start + per_env];
                        let (r, tm, tr, summaries) = env.step_one(a_slice, league_pool);
                        rew_c.copy_from_slice(&r);
                        term_c.copy_from_slice(&tm);
                        trunc_c.copy_from_slice(&tr);
                        *done_slot = summaries;
                        env.write_obs_into(obs_c);
                    },
                );
        });

        let infos = PyList::empty_bound(py);
        for (env_idx, env_summaries) in done_summaries.iter().enumerate() {
            for (local, env_metric) in self.envs[env_idx].metrics.iter().enumerate().take(per_env) {
                let d = PyDict::new_bound(py);
                let summary_opt = env_summaries.get(local).and_then(|x| x.as_ref());
                let m = summary_opt.unwrap_or(env_metric);
                d.set_item("completed_laps", m.completed_laps)?;
                d.set_item("last_lap_time_sec", m.last_lap_time_sec)?;
                d.set_item("track_limits_violations", m.track_limits_violations)?;
                d.set_item("wall_hits", m.wall_hits)?;
                d.set_item("car_hits", m.car_hits)?;
                d.set_item("tyre_wear", m.tyre_wear)?;
                d.set_item("tyre_temp_c", m.tyre_temp_c)?;
                d.set_item("finish_position", m.finish_position)?;
                d.set_item("style_resampled_count", m.style_resampled_count)?;
                if let Some(s) = summary_opt {
                    let term_arr = PyArray1::from_slice_bound(py, &s.terminal_obs);
                    d.set_item("terminal_observation", term_arr)?;
                }
                infos.append(d)?;
            }
        }

        let obs_arr = PyArray1::from_vec_bound(py, flat_obs)
            .reshape([total, OBS_DIM])?
            .unbind();
        let rew_arr = PyArray1::from_vec_bound(py, flat_rew).unbind();
        let term_arr = PyArray1::from_vec_bound(py, flat_term).unbind();
        let trunc_arr = PyArray1::from_vec_bound(py, flat_trunc).unbind();
        Ok((obs_arr, rew_arr, term_arr, trunc_arr, infos.unbind().into()))
    }

    #[pyo3(signature = (policy_path, num_episodes=200, seed=9001))]
    fn collect_surrogate_rollouts(
        &self,
        py: Python<'_>,
        policy_path: &str,
        num_episodes: usize,
        seed: u64,
    ) -> PyResult<RolloutArrays> {
        if num_episodes == 0 {
            return Err(PyValueError::new_err("num_episodes must be >= 1"));
        }
        let policy = DriverPolicy::load_from_path(Path::new(policy_path))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let track = self.track.clone();
        let horizon_ticks = 900_u32; // 15s flying stint extrapolated to full Monza lap

        let samples: Vec<([f32; SURROGATE_IN_DIM], [f32; SURROGATE_OUT_DIM])> =
            py.allow_threads(|| {
                (0..num_episodes)
                    .into_par_iter()
                    .map(|ep| {
                        let ep_seed =
                            seed.wrapping_add((ep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                        let mut rng = ChaCha8Rng::seed_from_u64(ep_seed);
                        let mut world = SimWorld::new(track.clone(), ep_seed);
                        for i in 1..NUM_CARS {
                            let _ = world.set_car_dnf(i, true);
                        }

                        let compound = ALL_COMPOUNDS[ep % ALL_COMPOUNDS.len()];
                        let track_temp_c = rng.gen_range(15.0_f32..=52.0_f32);
                        let wetness = rng.gen_range(0.0_f32..=1.0_f32);
                        let init_wear = rng.gen_range(0.0_f32..=0.72_f32);
                        let init_fuel = rng.gen_range(15.0_f32..=105.0_f32);
                        let style: [f32; 5] =
                            std::array::from_fn(|_| rng.gen_range(0.0_f32..=1.0_f32));
                        let init_temp = (compound.optimal_temp_midpoint_c()
                            + rng.gen_range(-18.0_f32..=18.0_f32))
                        .clamp(25.0, 140.0);

                        let cond = if wetness >= 0.60 {
                            WeatherCondition::HeavyRain
                        } else if wetness >= 0.15 {
                            WeatherCondition::LightRain
                        } else {
                            WeatherCondition::Clear
                        };
                        {
                            let ws = world.weather_mut();
                            ws.force_condition(cond, wetness);
                            ws.track_temp_c = track_temp_c;
                            ws.ambient_temp_c = (track_temp_c - 12.0).clamp(5.0, 42.0);
                        }

                        let s0 = rng.gen_range(0.0..world.track().total_length);
                        let _ = world.reset_car_on_track(
                            0, s0, 0.0, 62.0, compound, init_wear, init_temp, init_fuel,
                        );
                        let _ = world.set_car_effective_style_vec(0, style);

                        let feat = encode_surrogate_features(
                            compound,
                            track_temp_c,
                            wetness,
                            init_wear,
                            init_fuel,
                            style,
                        );

                        let mut scratch = DriverScratch::default();
                        let start_dist = world.cars()[0].total_distance_m;
                        let start_wear = world.cars()[0].vehicle.tyres.wear;
                        let start_temp = world.cars()[0].vehicle.tyres.temp_c;

                        for _ in 0..horizon_ticks {
                            let obs = world.observe_car(0);
                            let mut acts = [CarAction::default(); NUM_CARS];
                            acts[0] = policy.infer(&obs, &mut scratch);
                            let _ = world.step(&acts);
                        }

                        let end_car = &world.cars()[0];
                        let dist = (end_car.total_distance_m - start_dist).max(120.0);
                        let lap_len = world.track().total_length;
                        let scale = lap_len / dist;
                        let elapsed_sec = horizon_ticks as f32 * FIXED_DT;
                        let exp_lap_time = (elapsed_sec * scale).clamp(72.0, 185.0);
                        let exp_wear_delta = ((end_car.vehicle.tyres.wear - start_wear).max(0.0)
                            * scale)
                            .clamp(0.002, 0.35);
                        let exp_temp_delta = ((end_car.vehicle.tyres.temp_c - start_temp)
                            * (scale * 0.35).min(2.0))
                        .clamp(-35.0, 50.0);

                        (feat, [exp_lap_time, exp_wear_delta, exp_temp_delta])
                    })
                    .collect()
            });

        let mut flat_x = Vec::with_capacity(num_episodes * SURROGATE_IN_DIM);
        let mut flat_y = Vec::with_capacity(num_episodes * SURROGATE_OUT_DIM);
        for (x, y) in samples {
            flat_x.extend_from_slice(&x);
            flat_y.extend_from_slice(&y);
        }

        let x_arr = PyArray1::from_vec_bound(py, flat_x)
            .reshape([num_episodes, SURROGATE_IN_DIM])?
            .unbind();
        let y_arr = PyArray1::from_vec_bound(py, flat_y)
            .reshape([num_episodes, SURROGATE_OUT_DIM])?
            .unbind();
        Ok((x_arr, y_arr))
    }
}

#[pyclass]
pub struct RustDriverPolicy {
    policy: DriverPolicy,
}

#[pymethods]
impl RustDriverPolicy {
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let policy = DriverPolicy::load_from_path(Path::new(path))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { policy })
    }

    #[getter]
    fn sha256(&self) -> String {
        self.policy.sha256().to_string()
    }

    fn infer_batch(
        &self,
        py: Python<'_>,
        obs: PyReadonlyArray2<f32>,
    ) -> PyResult<Py<PyArray2<f32>>> {
        let shape = obs.shape();
        if shape.len() != 2 || shape[1] != OBS_DIM {
            return Err(PyValueError::new_err(format!(
                "obs must have shape (N, {OBS_DIM}), got {shape:?}"
            )));
        }
        let n = shape[0];
        let arr = obs.as_array();
        let mut scratch = DriverScratch::default();
        let mut out = Vec::with_capacity(n * ACT_DIM);
        let mut buf = [0.0_f32; OBS_DIM];
        for r in 0..n {
            for c in 0..OBS_DIM {
                buf[c] = arr[[r, c]];
            }
            let act = self.policy.infer_raw(&buf, &mut scratch);
            out.extend_from_slice(&act);
        }
        let res = PyArray1::from_vec_bound(py, out)
            .reshape([n, ACT_DIM])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(res.unbind())
    }
}

#[pyclass]
pub struct RustSurrogateModel {
    model: SurrogateModel,
}

#[pymethods]
impl RustSurrogateModel {
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let model = SurrogateModel::load_from_path(Path::new(path))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { model })
    }

    #[getter]
    fn sha256(&self) -> String {
        self.model.sha256().to_string()
    }

    fn predict_batch(
        &self,
        py: Python<'_>,
        features: PyReadonlyArray2<f32>,
    ) -> PyResult<Py<PyArray2<f32>>> {
        let shape = features.shape();
        if shape.len() != 2 || shape[1] != SURROGATE_IN_DIM {
            return Err(PyValueError::new_err(format!(
                "features must have shape (N, {SURROGATE_IN_DIM}), got {shape:?}"
            )));
        }
        let n = shape[0];
        let arr = features.as_array();
        let mut scratch = SurrogateScratch::default();
        let mut out = Vec::with_capacity(n * SURROGATE_OUT_DIM);
        let mut buf = [0.0_f32; SURROGATE_IN_DIM];
        for r in 0..n {
            for c in 0..SURROGATE_IN_DIM {
                buf[c] = arr[[r, c]];
            }
            let pred = self.model.predict_raw(&buf, &mut scratch);
            out.extend_from_slice(&pred);
        }
        let res = PyArray1::from_vec_bound(py, out)
            .reshape([n, SURROGATE_OUT_DIM])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(res.unbind())
    }
}

#[pymodule]
fn super_race_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BatchSimEnv>()?;
    m.add_class::<RustDriverPolicy>()?;
    m.add_class::<RustSurrogateModel>()?;
    m.add_class::<harvest::HarvestJobSpec>()?;
    m.add_class::<harvest::HarvestFileStat>()?;
    m.add_class::<harvest::HarvestIndexColumns>()?;
    m.add_class::<harvest::HarvestBatchResult>()?;
    m.add_function(wrap_pyfunction!(harvest::harvest_races_to_srr, m)?)?;
    m.add("OBS_DIM", OBS_DIM)?;
    m.add("ACT_DIM", ACT_DIM)?;
    m.add("SURROGATE_IN_DIM", SURROGATE_IN_DIM)?;
    m.add("SURROGATE_OUT_DIM", SURROGATE_OUT_DIM)?;
    Ok(())
}
