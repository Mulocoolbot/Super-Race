use std::f32::consts::FRAC_PI_2;
use std::path::Path;

use bevy::prelude::*;
use sim_core::{
    load_roster_from_path, load_track_from_path, Difficulty, DriverPolicy, DriverScratch, GameMode,
    LapPreset, PreRaceStrategist, PreRaceStrategy, RaceEngineer, ResolvedDriver, SessionConfig,
    SimWorld, SurrogateModel, SurrogateScratch, TelemetryFrame, Track, WeatherConfig, NUM_CARS,
};

use crate::assets_loader::ResolvedAssets;

/// Interpolated pose for one car derived from `prev_frame` and `curr_frame`.
#[derive(Debug, Clone, Copy)]
pub struct InterpolatedCarPose {
    pub position: Vec3,
    pub rotation: Quat,
    pub yaw_rad: f32,
    pub velocity: Vec3,
    pub speed_mps: f32,
    pub steer: f32,
    pub brake: f32,
    pub throttle: f32,
    pub drs_active: bool,
    pub s_distance: f32,
    pub lateral_offset: f32,
    pub sector_id: u16,
}

impl Default for InterpolatedCarPose {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            yaw_rad: 0.0,
            velocity: Vec3::ZERO,
            speed_mps: 0.0,
            steer: 0.0,
            brake: 0.0,
            throttle: 0.0,
            drs_active: false,
            s_distance: 0.0,
            lateral_offset: 0.0,
            sector_id: 0,
        }
    }
}

/// Double-buffer in-place simulation bridge driving all 20 real Sprint 2 AI cars at 60 Hz.
#[derive(Resource)]
pub struct SimFrameBridge {
    pub world: SimWorld,
    pub prev_frame: TelemetryFrame,
    pub curr_frame: TelemetryFrame,
    pub interpolated: [InterpolatedCarPose; NUM_CARS],
    pub policy: DriverPolicy,
    pub driver_scratch: DriverScratch,
    pub surrogate: SurrogateModel,
    pub surrogate_scratch: SurrogateScratch,
    pub engineer: RaceEngineer,
    pub roster_drivers: [ResolvedDriver; NUM_CARS],
    pub driver_codes: [[u8; 3]; NUM_CARS],
    pub car_numbers: [u8; NUM_CARS],
    pub team_livery_hex: [String; 10],
    pub track: Track,
    pub active_running: bool,
    pub session_seed: u64,
    pub player_car_id: usize,
    pub player_team_id: u8,
    pub active_track_slug: String,
    pub team_names: [String; 10],
}

impl SimFrameBridge {
    pub fn load_monza(assets_root: &Path, seed: u64) -> Result<Self, String> {
        let track = load_track_from_path(&assets_root.join("tracks/monza.json"))
            .map_err(|e| format!("load monza.json: {e}"))?;
        let manager = load_roster_from_path(&assets_root.join("roster.json"))
            .map_err(|e| format!("load roster.json: {e}"))?;
        let resolved = manager
            .resolve_grid(Some(0), None)
            .map_err(|e| format!("resolve grid: {e}"))?;
        let policy = DriverPolicy::load_from_path(&assets_root.join("models/driver_policy.json"))
            .map_err(|e| format!("load driver_policy.json: {e}"))?;
        let surrogate =
            SurrogateModel::load_from_path(&assets_root.join("models/surrogate_model.json"))
                .map_err(|e| format!("load surrogate_model.json: {e}"))?;

        let mut driver_codes = [[b'A'; 3]; NUM_CARS];
        let mut car_numbers = [0_u8; NUM_CARS];
        for (i, d) in manager.drivers().iter().enumerate().take(NUM_CARS) {
            let bytes = d.short_code.as_bytes();
            for (k, dst) in driver_codes[i].iter_mut().enumerate() {
                *dst = bytes.get(k).copied().unwrap_or(b' ');
            }
            car_numbers[i] = d.preferred_number;
        }
        let team_livery_hex: [String; 10] = std::array::from_fn(|t| {
            manager
                .teams()
                .get(t)
                .map(|tm| tm.livery.primary_hex.clone())
                .unwrap_or_else(|| "#D91E2A".to_string())
        });

        let team_names: [String; 10] = std::array::from_fn(|t| {
            manager
                .teams()
                .get(t)
                .map(|tm| tm.name.clone())
                .unwrap_or_default()
        });

        let (world, engineer) = build_world_and_engineer(&track, &resolved, &surrogate, seed)?;
        let initial_frame = world.snapshot_telemetry();
        let prev_frame = initial_frame.clone();

        let mut bridge = Self {
            world,
            prev_frame,
            curr_frame: initial_frame,
            interpolated: [InterpolatedCarPose::default(); NUM_CARS],
            policy,
            driver_scratch: DriverScratch::default(),
            surrogate,
            surrogate_scratch: SurrogateScratch::default(),
            engineer,
            roster_drivers: resolved,
            driver_codes,
            car_numbers,
            team_livery_hex,
            track,
            active_running: true,
            session_seed: seed,
            player_car_id: 0,
            player_team_id: 0,
            active_track_slug: "monza".to_string(),
            team_names,
        };
        bridge.recompute_interpolated(1.0);
        Ok(bridge)
    }

    pub fn load_session_track(
        &mut self,
        assets_root: &Path,
        slug: &str,
        cfg: SessionConfig,
        roster: [ResolvedDriver; NUM_CARS],
        plans: [sim_core::StintPlan; NUM_CARS],
    ) -> Result<(), String> {
        let track_rel = format!("tracks/{slug}.json");
        let track = load_track_from_path(&assets_root.join(track_rel))
            .map_err(|e| format!("load {slug}.json: {e}"))?;
        let difficulty = cfg.difficulty;
        let player_car_id = cfg.player_car_id;
        let world = SimWorld::from_session_config(track.clone(), cfg, &roster)
            .map_err(|e| format!("build SimWorld for {slug}: {e}"))?;
        let engineer = RaceEngineer::new(difficulty, plans, player_car_id, track.pit_loss_sec);
        self.track = track;
        self.roster_drivers = roster;
        self.player_car_id = player_car_id;
        self.player_team_id = (player_car_id / sim_core::CARS_PER_TEAM) as u8;
        self.active_track_slug = slug.to_string();
        self.session_seed = world.seed();
        self.world = world;
        self.engineer = engineer;
        self.world.write_telemetry_into(&mut self.curr_frame);
        self.world.write_telemetry_into(&mut self.prev_frame);
        self.recompute_interpolated(1.0);
        self.active_running = true;
        Ok(())
    }

    pub fn restart_quick_race(&mut self, next_seed: u64) {
        self.session_seed = next_seed;
        if let Ok((world, engineer)) = build_world_and_engineer(
            &self.track,
            &self.roster_drivers,
            &self.surrogate,
            next_seed,
        ) {
            self.world = world;
            self.engineer = engineer;
            self.world.write_telemetry_into(&mut self.curr_frame);
            self.world.write_telemetry_into(&mut self.prev_frame);
            self.recompute_interpolated(1.0);
            self.active_running = true;
        }
    }

    pub fn step_once(&mut self) {
        // Double-buffer in-place swap: zero heap allocation per 60 Hz tick.
        std::mem::swap(&mut self.prev_frame, &mut self.curr_frame);
        self.world.step_ai_into(
            &self.policy,
            &mut self.driver_scratch,
            Some(&mut self.engineer),
            Some(&self.surrogate),
            Some(&mut self.surrogate_scratch),
            &mut self.curr_frame,
        );
    }

    pub fn recompute_interpolated(&mut self, alpha: f32) {
        let a = alpha.clamp(0.0, 1.0);
        for i in 0..NUM_CARS {
            let p = &self.prev_frame.cars[i];
            let c = &self.curr_frame.cars[i];
            let prev_pos = Vec3::from_array(p.world_pos_xyz);
            let curr_pos = Vec3::from_array(c.world_pos_xyz);
            let pos = prev_pos.lerp(curr_pos, a);
            let yaw = lerp_angle(p.world_yaw_rad, c.world_yaw_rad, a);
            // Blender +Y forward exports to Bevy -Z forward; offset yaw by -PI/2.
            let rot = Quat::from_rotation_y(yaw - FRAC_PI_2);
            let (sy, cy) = yaw.sin_cos();
            let spd = p.speed_mps + (c.speed_mps - p.speed_mps) * a;
            let vel = Vec3::new(cy * spd, 0.0, -sy * spd);
            let sector_id = (c.s_distance / 200.0).floor().max(0.0) as u16;
            self.interpolated[i] = InterpolatedCarPose {
                position: pos,
                rotation: rot,
                yaw_rad: yaw,
                velocity: vel,
                speed_mps: spd,
                steer: c.steer,
                brake: c.brake,
                throttle: c.throttle,
                drs_active: c.drs_active,
                s_distance: c.s_distance,
                lateral_offset: c.lateral_offset,
                sector_id,
            };
        }
    }

    pub fn driver_code_str(&self, car_id: usize) -> &str {
        if car_id >= NUM_CARS {
            return "---";
        }
        std::str::from_utf8(&self.driver_codes[car_id])
            .unwrap_or("---")
            .trim()
    }
}

fn build_world_and_engineer(
    track: &Track,
    roster: &[ResolvedDriver; NUM_CARS],
    surrogate: &SurrogateModel,
    seed: u64,
) -> Result<(SimWorld, RaceEngineer), String> {
    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| roster[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);
    let temp_world = SimWorld::new(track.clone(), seed);
    let plans = PreRaceStrategist::plan_grid(
        Difficulty::Hard,
        track,
        temp_world.weather().track_temp_c,
        temp_world.weather().track_wetness,
        &temp_world.weather().radar,
        LapPreset::Laps10,
        10,
        &styles,
        &grid_pos,
        Some(surrogate),
        seed,
    );
    let strategies = std::array::from_fn(|i| PreRaceStrategy {
        starting_tyre: plans[i].starting_tyre,
        directive: plans[i].initial_directive,
    });
    let cfg = SessionConfig {
        game_mode: GameMode::QuickRace,
        difficulty: Difficulty::Hard,
        lap_preset: LapPreset::Laps10,
        weather_config: WeatherConfig::CareerAuto,
        player_car_id: 0,
        race_seed: seed,
        strategies,
    };
    let world = SimWorld::from_session_config(track.clone(), cfg, roster)
        .map_err(|e| format!("build SimWorld: {e}"))?;
    let engineer = RaceEngineer::new(Difficulty::Hard, plans, 0, track.pit_loss_sec);
    Ok((world, engineer))
}

fn lerp_angle(a: f32, b: f32, t: f32) -> f32 {
    let mut diff = b - a;
    while diff > std::f32::consts::PI {
        diff -= std::f32::consts::TAU;
    }
    while diff < -std::f32::consts::PI {
        diff += std::f32::consts::TAU;
    }
    a + diff * t
}

pub fn step_sim_world(mut bridge: ResMut<SimFrameBridge>, app_state: Res<State<crate::AppState>>) {
    if matches!(app_state.get(), crate::AppState::Paused) {
        return;
    }
    if !bridge.active_running {
        return;
    }
    bridge.step_once();
}

pub fn interpolate_car_visuals(mut bridge: ResMut<SimFrameBridge>, fixed_time: Res<Time<Fixed>>) {
    let alpha = fixed_time.overstep_fraction();
    bridge.recompute_interpolated(alpha);
}

pub struct SimBridgePlugin;

impl Plugin for SimBridgePlugin {
    fn build(&self, app: &mut App) {
        let assets_root = app
            .world()
            .get_resource::<ResolvedAssets>()
            .map(|r| r.root.clone())
            .unwrap_or_else(|| std::path::PathBuf::from("assets"));
        let bridge = SimFrameBridge::load_monza(&assets_root, 202603)
            .unwrap_or_else(|e| panic!("Failed to initialize SimFrameBridge: {e}"));
        app.insert_resource(bridge)
            .insert_resource(Time::<Fixed>::from_hz(60.0))
            .add_systems(FixedUpdate, step_sim_world);
    }
}
