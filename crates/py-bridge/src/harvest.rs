use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use serde::Serialize;
use sim_core::{
    load_roster_from_path, load_track_from_path, Difficulty, DriverPolicy, DriverScratch, GameMode,
    LapPreset, PreRaceStrategist, PreRaceStrategy, RaceEngineer, ResolvedDriver, RosterManager,
    SessionConfig, SimWorld, SurrogateModel, SurrogateScratch, TacticalDirective, TelemetryFrame,
    Track, TrackFlag, WeatherConfig, WeatherPreset, NO_CAR, NO_HAZARD, NUM_CARS,
};

use crate::replay_writer::{
    write_srr_file_atomic, CompactCarState, DenseFrameHeader, DenseFrameRecord, SemanticMilestone,
    SparseImpactEntry, SrrChunkBuffer, SrrEventRecord, CHUNK_TICKS_60S, DENSE_FRAME_STRIDE_TICKS,
    MILESTONE_CHECKERED_FLAG, MILESTONE_LAP_LEADER_CHANGE, MILESTONE_OVERTAKE, MILESTONE_PIT_ENTRY,
    MILESTONE_PIT_EXIT, NUM_CARS_SRR,
};

const LOOKAHEAD_WINDOW_TICKS: usize = 240; // 4.0 s at 60 Hz
const SAFETY_EXTRA_TICKS_PER_LAP: u64 = 12_000;

#[pyclass(get_all, set_all)]
#[derive(Debug, Clone)]
pub struct HarvestJobSpec {
    pub race_id: String,
    pub track_slug: String,
    pub race_seed: u64,
    pub lap_preset: String,
    pub difficulty: String,
    pub weather_mode: String,
    pub output_srr_path: String,
}

#[pymethods]
impl HarvestJobSpec {
    #[new]
    fn new(
        race_id: String,
        track_slug: String,
        race_seed: u64,
        lap_preset: String,
        difficulty: String,
        weather_mode: String,
        output_srr_path: String,
    ) -> Self {
        Self {
            race_id,
            track_slug,
            race_seed,
            lap_preset,
            difficulty,
            weather_mode,
            output_srr_path,
        }
    }
}

#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct HarvestFileStat {
    pub race_id: String,
    pub track_slug: String,
    pub srr_path: String,
    pub byte_size: u64,
    pub total_ticks: u64,
    pub chunk_count: u32,
    pub dense_frame_count: u32,
    pub event_count: u32,
    pub max_drama: f32,
    pub elapsed_ms: f64,
}

#[pyclass(get_all)]
#[derive(Debug, Clone, Default)]
pub struct HarvestIndexColumns {
    pub race_id: Vec<String>,
    pub track_slug: Vec<String>,
    pub srr_path: Vec<String>,
    pub chunk_idx: Vec<u32>,
    pub start_tick: Vec<u32>,
    pub end_tick: Vec<u32>,
    pub byte_offset: Vec<u64>,
    pub compressed_len: Vec<u32>,
    pub uncompressed_len: Vec<u32>,
    pub dense_frames: Vec<u16>,
    pub event_count: Vec<u16>,
    pub max_drama: Vec<f32>,
    pub mean_drama: Vec<f32>,
    pub max_lookahead_4s: Vec<f32>,
    pub has_incident: Vec<bool>,
}

#[pymethods]
impl HarvestIndexColumns {
    fn to_pydict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new_bound(py);
        d.set_item("race_id", &self.race_id)?;
        d.set_item("track_slug", &self.track_slug)?;
        d.set_item("srr_path", &self.srr_path)?;
        d.set_item("chunk_idx", &self.chunk_idx)?;
        d.set_item("start_tick", &self.start_tick)?;
        d.set_item("end_tick", &self.end_tick)?;
        d.set_item("byte_offset", &self.byte_offset)?;
        d.set_item("compressed_len", &self.compressed_len)?;
        d.set_item("uncompressed_len", &self.uncompressed_len)?;
        d.set_item("dense_frames", &self.dense_frames)?;
        d.set_item("event_count", &self.event_count)?;
        d.set_item("max_drama", &self.max_drama)?;
        d.set_item("mean_drama", &self.mean_drama)?;
        d.set_item("max_lookahead_4s", &self.max_lookahead_4s)?;
        d.set_item("has_incident", &self.has_incident)?;
        Ok(d.unbind())
    }
}

#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct HarvestBatchResult {
    pub stats: Vec<HarvestFileStat>,
    pub index_columns: HarvestIndexColumns,
    pub errors: Vec<String>,
}

struct SharedHarvestContext {
    driver_policy: DriverPolicy,
    surrogate_model: Option<SurrogateModel>,
    roster: [ResolvedDriver; NUM_CARS],
    tracks: BTreeMap<String, Track>,
}

#[derive(Serialize)]
struct SrrMetadata<'a> {
    schema_version: u32,
    race_id: &'a str,
    track_slug: &'a str,
    track_name: &'a str,
    total_laps: u16,
    lap_preset: &'a str,
    difficulty: &'a str,
    weather_mode: &'a str,
    race_seed: u64,
    total_ticks: u64,
    drivers: Vec<SrrDriverMeta<'a>>,
}

#[derive(Serialize)]
struct SrrDriverMeta<'a> {
    car_id: usize,
    team_id: usize,
    car_number: u8,
    short_code: &'a str,
    name: &'a str,
}

struct SingleJobOutput {
    stat: HarvestFileStat,
    chunk_rows: Vec<ChunkIndexRow>,
}

struct ChunkIndexRow {
    race_id: String,
    track_slug: String,
    srr_path: String,
    chunk_idx: u32,
    start_tick: u32,
    end_tick: u32,
    byte_offset: u64,
    compressed_len: u32,
    uncompressed_len: u32,
    dense_frames: u16,
    event_count: u16,
    max_drama: f32,
    mean_drama: f32,
    max_lookahead_4s: f32,
    has_incident: bool,
}

// O(N) right-to-left monotonic deque spanning the full race across 60 s chunk boundaries.
pub fn stamp_exact_lookahead_4s(scores: &[f32], window_ticks: usize) -> Vec<f32> {
    let n = scores.len();
    if n == 0 {
        return Vec::new();
    }
    let w = window_ticks.max(1);
    let mut out = vec![0.0_f32; n];
    let mut deque: VecDeque<usize> = VecDeque::with_capacity(w.min(n) + 1);

    for i in (0..n).rev() {
        let cur = if scores[i].is_finite() {
            scores[i].clamp(0.0, 1.0)
        } else {
            0.0
        };
        let limit = i.saturating_add(w);
        while let Some(&front) = deque.front() {
            if front > limit {
                deque.pop_front();
            } else {
                break;
            }
        }
        while let Some(&back) = deque.back() {
            let bv = if scores[back].is_finite() {
                scores[back].clamp(0.0, 1.0)
            } else {
                0.0
            };
            if bv <= cur {
                deque.pop_back();
            } else {
                break;
            }
        }
        deque.push_back(i);
        let best_idx = *deque.front().unwrap_or(&i);
        let best_val = scores[best_idx];
        out[i] = if best_val.is_finite() {
            best_val.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
    out
}

fn parse_lap_preset(s: &str) -> Result<LapPreset, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "laps5" | "5" | "5laps" => Ok(LapPreset::Laps5),
        "laps7" | "7" | "7laps" => Ok(LapPreset::Laps7),
        "laps10" | "10" | "10laps" => Ok(LapPreset::Laps10),
        "laps15" | "15" | "15laps" => Ok(LapPreset::Laps15),
        "full" => Ok(LapPreset::Full),
        other => Err(format!("invalid lap_preset '{other}'")),
    }
}

fn parse_difficulty(s: &str) -> Result<Difficulty, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "easy" => Ok(Difficulty::Easy),
        "medium" | "med" => Ok(Difficulty::Medium),
        "hard" => Ok(Difficulty::Hard),
        other => Err(format!("invalid difficulty '{other}'")),
    }
}

fn parse_weather_mode(s: &str) -> Result<WeatherConfig, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" | "career" | "career_auto" => Ok(WeatherConfig::CareerAuto),
        "dry" | "normal" | "clear" => Ok(WeatherConfig::QuickRace {
            preset: WeatherPreset::Normal,
            dynamic_weather: false,
        }),
        "dynamic" | "normal_dynamic" => Ok(WeatherConfig::QuickRace {
            preset: WeatherPreset::Normal,
            dynamic_weather: true,
        }),
        "rain" | "wet" => Ok(WeatherConfig::QuickRace {
            preset: WeatherPreset::Rain,
            dynamic_weather: true,
        }),
        "rain_static" | "wet_static" => Ok(WeatherConfig::QuickRace {
            preset: WeatherPreset::Rain,
            dynamic_weather: false,
        }),
        "hot" => Ok(WeatherConfig::QuickRace {
            preset: WeatherPreset::Hot,
            dynamic_weather: true,
        }),
        "cold" => Ok(WeatherConfig::QuickRace {
            preset: WeatherPreset::Cold,
            dynamic_weather: true,
        }),
        other => Err(format!("invalid weather_mode '{other}'")),
    }
}

fn encode_compact_car(frame: &TelemetryFrame, idx: usize) -> CompactCarState {
    let c = &frame.cars[idx];
    let mut flags = 0_u8;
    if c.drs_active {
        flags |= CompactCarState::FLAG_DRS_ACTIVE;
    }
    if c.drs_available {
        flags |= CompactCarState::FLAG_DRS_AVAILABLE;
    }
    if c.blue_flag_active {
        flags |= CompactCarState::FLAG_BLUE_FLAG;
    }
    if c.damage_flags != 0 {
        flags |= CompactCarState::FLAG_DAMAGED;
    }
    let mut status = 0_u8;
    if c.in_pit {
        status |= CompactCarState::STATUS_IN_PIT;
    }
    if c.dnf {
        status |= CompactCarState::STATUS_DNF;
    }
    CompactCarState {
        pos_x: c.world_pos_xyz[0],
        pos_y: c.world_pos_xyz[1],
        pos_z: c.world_pos_xyz[2],
        yaw_rad: c.world_yaw_rad,
        speed_mps: c.speed_mps,
        spline_s: c.s_distance,
        lateral_u: c.lateral_offset,
        tyre_wear: c.tyre_wear,
        tyre_temp_c: c.tyre_temp_c,
        fuel_kg: c.fuel_kg,
        gap_ahead_sec: c.interval_ahead_sec,
        sector: c.sector as u16,
        lap: c.lap,
        rpm_scaled: c.rpm.clamp(0.0, u16::MAX as f32) as u16,
        car_id: c.car_id as u8,
        team_id: c.team_id as u8,
        position: c.position,
        compound: c.tyre_compound as u8,
        flags,
        status,
    }
}

fn has_significant_impact(imp: &sim_core::ImpactTelemetry) -> bool {
    imp.detached_parts_mask != 0
        || imp.tethered_wheels_mask != 0
        || imp.active_puncture_mask != 0
        || imp.coolant_smoke_intensity > 0.01
        || imp.oil_smoke_intensity > 0.01
        || imp.floor_scrape_intensity > 0.05
        || imp.blendshapes.iter().any(|&b| b > 0.02)
}

fn leader_lap_of(frame: &TelemetryFrame) -> u16 {
    let mut best = 1_u16;
    for c in &frame.cars {
        if !c.dnf {
            if c.position == 1 {
                return c.lap.max(1);
            }
            if c.lap > best {
                best = c.lap;
            }
        }
    }
    best
}

fn leader_car_id_of(frame: &TelemetryFrame) -> u8 {
    for c in &frame.cars {
        if !c.dnf && c.position == 1 {
            return c.car_id as u8;
        }
    }
    NO_CAR
}

fn run_single_job(
    job: &HarvestJobSpec,
    ctx: &SharedHarvestContext,
    zstd_level: i32,
) -> Result<SingleJobOutput, String> {
    let started = Instant::now();
    let lap_preset = parse_lap_preset(&job.lap_preset)?;
    let difficulty = parse_difficulty(&job.difficulty)?;
    let weather_config = parse_weather_mode(&job.weather_mode)?;
    let track = ctx
        .tracks
        .get(&job.track_slug)
        .ok_or_else(|| format!("track '{}' not loaded", job.track_slug))?
        .clone();
    let total_laps = lap_preset.resolve_laps(track.climate_profile.full_race_laps);

    let cfg = SessionConfig {
        game_mode: GameMode::QuickRace,
        difficulty,
        lap_preset,
        weather_config,
        player_car_id: 0,
        race_seed: job.race_seed,
        strategies: [PreRaceStrategy {
            starting_tyre: sim_core::TyreCompound::Medium,
            directive: TacticalDirective::Auto,
        }; NUM_CARS],
    };

    let mut world = SimWorld::from_session_config(track.clone(), cfg, &ctx.roster)
        .map_err(|e| format!("failed to build SimWorld for '{}': {e}", job.race_id))?;

    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| ctx.roster[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);
    let plans = PreRaceStrategist::plan_grid(
        difficulty,
        &track,
        world.weather().track_temp_c,
        world.weather().track_wetness,
        &world.weather().radar,
        lap_preset,
        total_laps,
        &styles,
        &grid_pos,
        ctx.surrogate_model.as_ref(),
        job.race_seed,
    );
    let mut engineer = RaceEngineer::new(difficulty, plans, 0, track.pit_loss_sec);
    let mut d_scratch = DriverScratch::default();
    let mut s_scratch = SurrogateScratch::default();
    let mut frame = world.snapshot_telemetry();

    let max_ticks = (total_laps as u64).max(1) * SAFETY_EXTRA_TICKS_PER_LAP;
    let mut drama_60hz: Vec<f32> = Vec::with_capacity((total_laps as usize) * 5400);
    let mut dense_frames: Vec<DenseFrameRecord> = Vec::with_capacity((total_laps as usize) * 180);
    let mut events: Vec<(u64, SrrEventRecord)> = Vec::with_capacity(512);

    let mut prev_positions: [u8; NUM_CARS] = std::array::from_fn(|i| frame.cars[i].position);
    let mut prev_in_pit: [bool; NUM_CARS] = std::array::from_fn(|i| frame.cars[i].in_pit);
    let mut prev_leader = leader_car_id_of(&frame);
    let mut seen_hazard_ids: BTreeMap<u32, u8> = BTreeMap::new();
    let mut seen_marshal_states: BTreeMap<u8, (u32, u8)> = BTreeMap::new();
    let mut last_tick = 0_u64;

    for step_idx in 0..max_ticks {
        world.step_ai_into(
            &ctx.driver_policy,
            &mut d_scratch,
            Some(&mut engineer),
            ctx.surrogate_model.as_ref(),
            Some(&mut s_scratch),
            &mut frame,
        );
        let tick = step_idx;
        last_tick = tick + 1;
        let drama_score = frame.compute_broadcast_drama_score();
        drama_60hz.push(drama_score);

        for ev in frame.crash.damage_events.as_slice() {
            events.push((tick, SrrEventRecord::Damage { tick, event: *ev }));
        }
        for rep in frame.crash.repair_events.as_slice() {
            events.push((tick, SrrEventRecord::Repair { tick, repair: *rep }));
        }
        for tr in frame.radio_triggers.as_slice() {
            events.push((tick, SrrEventRecord::Radio { tick, trigger: *tr }));
        }
        for hz in frame.crash.hazards.as_slice() {
            if hz.id == NO_HAZARD {
                continue;
            }
            let prev = seen_hazard_ids.insert(hz.id, hz.flags);
            if prev != Some(hz.flags) {
                events.push((tick, SrrEventRecord::Hazard { tick, hazard: *hz }));
            }
        }
        for mt in frame.crash.marshals.as_slice() {
            let state_u8 = mt.state as u8;
            let key = (mt.target_hazard_id, state_u8);
            if seen_marshal_states.insert(mt.marshal_id, key) != Some(key) {
                events.push((tick, SrrEventRecord::Marshal { tick, task: *mt }));
            }
        }

        let cur_leader = leader_car_id_of(&frame);
        if cur_leader != prev_leader && cur_leader != NO_CAR {
            let lap = leader_lap_of(&frame);
            events.push((
                tick,
                SrrEventRecord::Milestone {
                    tick,
                    milestone: SemanticMilestone {
                        tick,
                        value_f32: frame.race_time_sec as f32,
                        lap,
                        sector_id: frame.cars[cur_leader as usize].sector as u16,
                        milestone_kind: MILESTONE_LAP_LEADER_CHANGE,
                        primary_car_id: cur_leader,
                        secondary_car_id: prev_leader,
                        position: 1,
                        extra_flags: 0,
                    },
                },
            ));
            prev_leader = cur_leader;
        }

        for i in 0..NUM_CARS {
            let car = &frame.cars[i];
            if car.in_pit != prev_in_pit[i] {
                let kind = if car.in_pit {
                    MILESTONE_PIT_ENTRY
                } else {
                    MILESTONE_PIT_EXIT
                };
                events.push((
                    tick,
                    SrrEventRecord::Milestone {
                        tick,
                        milestone: SemanticMilestone {
                            tick,
                            value_f32: car.speed_mps,
                            lap: car.lap,
                            sector_id: car.sector as u16,
                            milestone_kind: kind,
                            primary_car_id: i as u8,
                            secondary_car_id: NO_CAR,
                            position: car.position,
                            extra_flags: 0,
                        },
                    },
                ));
                prev_in_pit[i] = car.in_pit;
            }
            if !car.dnf && car.position < prev_positions[i] && tick > 180 {
                events.push((
                    tick,
                    SrrEventRecord::Milestone {
                        tick,
                        milestone: SemanticMilestone {
                            tick,
                            value_f32: car.interval_ahead_sec,
                            lap: car.lap,
                            sector_id: car.sector as u16,
                            milestone_kind: MILESTONE_OVERTAKE,
                            primary_car_id: i as u8,
                            secondary_car_id: NO_CAR,
                            position: car.position,
                            extra_flags: prev_positions[i] as u32,
                        },
                    },
                ));
            }
            prev_positions[i] = car.position;
        }

        if tick % DENSE_FRAME_STRIDE_TICKS == 0 {
            let mut sparse_impacts = Vec::new();
            for (i, imp) in frame.crash.impacts.iter().enumerate().take(NUM_CARS_SRR) {
                if has_significant_impact(imp) {
                    sparse_impacts.push(SparseImpactEntry {
                        car_id: i as u8,
                        _pad: [0; 3],
                        impact: *imp,
                    });
                }
            }
            let cars: [CompactCarState; NUM_CARS_SRR] =
                std::array::from_fn(|i| encode_compact_car(&frame, i));
            dense_frames.push(DenseFrameRecord {
                header: DenseFrameHeader {
                    tick,
                    race_time_sec: frame.race_time_sec as f32,
                    track_wetness: frame.weather.track_wetness,
                    track_temp_c: frame.weather.track_temp_c,
                    drama_score,
                    lookahead_drama_4s: 0.0,
                    leader_lap: leader_lap_of(&frame),
                    flag_state: frame.race_control.flags.global as u8,
                    sparse_impact_count: sparse_impacts.len().min(u8::MAX as usize) as u8,
                },
                cars,
                sparse_impacts,
            });
        }

        let any_active = frame.cars.iter().any(|c| !c.dnf);
        let leader_finished = frame.cars.iter().any(|c| !c.dnf && c.lap > total_laps);
        if frame.race_control.flags.global == TrackFlag::Checkered || leader_finished || !any_active
        {
            events.push((
                tick,
                SrrEventRecord::Milestone {
                    tick,
                    milestone: SemanticMilestone {
                        tick,
                        value_f32: frame.race_time_sec as f32,
                        lap: leader_lap_of(&frame),
                        sector_id: 0,
                        milestone_kind: MILESTONE_CHECKERED_FLAG,
                        primary_car_id: leader_car_id_of(&frame),
                        secondary_car_id: NO_CAR,
                        position: 1,
                        extra_flags: 0,
                    },
                },
            ));
            break;
        }
    }

    let lookahead_60hz = stamp_exact_lookahead_4s(&drama_60hz, LOOKAHEAD_WINDOW_TICKS);
    let max_drama_global = drama_60hz.iter().copied().fold(0.0_f32, f32::max);

    for df in &mut dense_frames {
        let idx = df.header.tick as usize;
        if idx < lookahead_60hz.len() {
            df.header.lookahead_drama_4s = lookahead_60hz[idx];
        }
    }

    let chunk_count = if last_tick == 0 {
        0
    } else {
        last_tick.div_ceil(CHUNK_TICKS_60S as u64) as usize
    };
    let mut chunks: Vec<SrrChunkBuffer> = (0..chunk_count)
        .map(|ci| {
            let start = (ci as u64) * (CHUNK_TICKS_60S as u64);
            let end = ((ci + 1) as u64 * (CHUNK_TICKS_60S as u64)).min(last_tick);
            let s_idx = start as usize;
            let e_idx = end as usize;
            let mut sum = 0.0_f64;
            let mut max_d = 0.0_f32;
            let mut max_la = 0.0_f32;
            for t in s_idx..e_idx {
                let d = drama_60hz[t];
                let la = lookahead_60hz[t];
                sum += d as f64;
                if d > max_d {
                    max_d = d;
                }
                if la > max_la {
                    max_la = la;
                }
            }
            let mean_d = if e_idx > s_idx {
                (sum / (e_idx - s_idx) as f64) as f32
            } else {
                0.0
            };
            SrrChunkBuffer {
                chunk_idx: ci as u32,
                start_tick: start as u32,
                end_tick: end as u32,
                dense_frames: Vec::new(),
                events: Vec::new(),
                max_drama: max_d,
                mean_drama: mean_d,
                max_lookahead_4s: max_la,
                has_incident: false,
            }
        })
        .collect();

    for df in dense_frames {
        let ci = (df.header.tick / CHUNK_TICKS_60S as u64) as usize;
        if let Some(chunk) = chunks.get_mut(ci) {
            chunk.dense_frames.push(df);
        }
    }
    for (tick, ev) in events {
        let ci = (tick / CHUNK_TICKS_60S as u64) as usize;
        if let Some(chunk) = chunks.get_mut(ci) {
            if ev.is_incident() {
                chunk.has_incident = true;
            }
            chunk.events.push(ev);
        }
    }

    let drivers: Vec<SrrDriverMeta<'_>> = ctx
        .roster
        .iter()
        .map(|d| SrrDriverMeta {
            car_id: d.car_id,
            team_id: d.team_id,
            car_number: d.car_number,
            short_code: &d.short_code,
            name: &d.name,
        })
        .collect();
    let meta = SrrMetadata {
        schema_version: 1,
        race_id: &job.race_id,
        track_slug: &job.track_slug,
        track_name: &track.name,
        total_laps,
        lap_preset: &job.lap_preset,
        difficulty: &job.difficulty,
        weather_mode: &job.weather_mode,
        race_seed: job.race_seed,
        total_ticks: last_tick,
        drivers,
    };
    let meta_bytes =
        serde_json::to_vec(&meta).map_err(|e| format!("metadata serialize failed: {e}"))?;

    let target_path = PathBuf::from(&job.output_srr_path);
    let summary = write_srr_file_atomic(
        &target_path,
        &job.track_slug,
        job.race_seed,
        last_tick,
        &meta_bytes,
        &chunks,
        zstd_level,
    )
    .map_err(|e| format!("failed writing '{}': {e}", target_path.display()))?;

    let chunk_rows = chunks
        .iter()
        .zip(summary.entries.iter())
        .map(|(cb, ent)| ChunkIndexRow {
            race_id: job.race_id.clone(),
            track_slug: job.track_slug.clone(),
            srr_path: job.output_srr_path.clone(),
            chunk_idx: ent.chunk_idx,
            start_tick: ent.start_tick,
            end_tick: ent.end_tick,
            byte_offset: ent.byte_offset,
            compressed_len: ent.compressed_len,
            uncompressed_len: ent.uncompressed_len,
            dense_frames: ent.dense_frames,
            event_count: ent.event_count,
            max_drama: ent.max_drama_score,
            mean_drama: cb.mean_drama,
            max_lookahead_4s: ent.max_lookahead_4s,
            has_incident: cb.has_incident,
        })
        .collect();

    Ok(SingleJobOutput {
        stat: HarvestFileStat {
            race_id: job.race_id.clone(),
            track_slug: job.track_slug.clone(),
            srr_path: job.output_srr_path.clone(),
            byte_size: summary.byte_size,
            total_ticks: last_tick,
            chunk_count: summary.chunk_count,
            dense_frame_count: summary.dense_frame_count,
            event_count: summary.event_count,
            max_drama: max_drama_global,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        },
        chunk_rows,
    })
}

fn load_shared_context(
    jobs: &[HarvestJobSpec],
    models_dir: &Path,
    assets_dir: &Path,
) -> PyResult<Arc<SharedHarvestContext>> {
    let driver_path = models_dir.join("driver_policy.json");
    let driver_policy = DriverPolicy::load_from_path(&driver_path).map_err(|e| {
        PyValueError::new_err(format!(
            "failed to load driver_policy from '{}': {e}",
            driver_path.display()
        ))
    })?;

    let surrogate_path = models_dir.join("surrogate_model.json");
    let surrogate_model = if surrogate_path.is_file() {
        Some(
            SurrogateModel::load_from_path(&surrogate_path).map_err(|e| {
                PyValueError::new_err(format!(
                    "failed to load surrogate_model from '{}': {e}",
                    surrogate_path.display()
                ))
            })?,
        )
    } else {
        None
    };

    let roster_path = assets_dir.join("roster.json");
    let roster_mgr = if roster_path.is_file() {
        load_roster_from_path(&roster_path).map_err(|e| {
            PyValueError::new_err(format!(
                "failed to load roster from '{}': {e}",
                roster_path.display()
            ))
        })?
    } else {
        RosterManager::default_f1_roster()
    };
    let roster = roster_mgr
        .resolve_grid(None, None)
        .map_err(|e| PyValueError::new_err(format!("failed to resolve grid roster: {e}")))?;

    let mut tracks = BTreeMap::new();
    for job in jobs {
        if !tracks.contains_key(&job.track_slug) {
            let track_path = assets_dir
                .join("tracks")
                .join(format!("{}.json", job.track_slug));
            let track = load_track_from_path(&track_path).map_err(|e| {
                PyValueError::new_err(format!(
                    "failed to load track '{}' from '{}': {e}",
                    job.track_slug,
                    track_path.display()
                ))
            })?;
            tracks.insert(job.track_slug.clone(), track);
        }
    }

    Ok(Arc::new(SharedHarvestContext {
        driver_policy,
        surrogate_model,
        roster,
        tracks,
    }))
}

#[pyfunction]
#[pyo3(signature = (jobs, models_dir, assets_dir, zstd_level=6, max_threads=0, fail_fast=true))]
pub fn harvest_races_to_srr(
    py: Python<'_>,
    jobs: Vec<HarvestJobSpec>,
    models_dir: &str,
    assets_dir: &str,
    zstd_level: i32,
    max_threads: usize,
    fail_fast: bool,
) -> PyResult<HarvestBatchResult> {
    if jobs.is_empty() {
        return Ok(HarvestBatchResult {
            stats: Vec::new(),
            index_columns: HarvestIndexColumns::default(),
            errors: Vec::new(),
        });
    }
    let models_path = Path::new(models_dir);
    let assets_path = Path::new(assets_dir);
    let ctx = load_shared_context(&jobs, models_path, assets_path)?;

    let num_threads = if max_threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        max_threads
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .map_err(|e| PyRuntimeError::new_err(format!("failed to create rayon pool: {e}")))?;

    let results: Vec<Result<SingleJobOutput, String>> = py.allow_threads(|| {
        pool.install(|| {
            jobs.par_iter()
                .map(|job| run_single_job(job, &ctx, zstd_level))
                .collect()
        })
    });

    let mut stats = Vec::with_capacity(results.len());
    let mut index_columns = HarvestIndexColumns::default();
    let mut errors = Vec::new();

    for (idx, res) in results.into_iter().enumerate() {
        match res {
            Ok(out) => {
                stats.push(out.stat);
                for row in out.chunk_rows {
                    index_columns.race_id.push(row.race_id);
                    index_columns.track_slug.push(row.track_slug);
                    index_columns.srr_path.push(row.srr_path);
                    index_columns.chunk_idx.push(row.chunk_idx);
                    index_columns.start_tick.push(row.start_tick);
                    index_columns.end_tick.push(row.end_tick);
                    index_columns.byte_offset.push(row.byte_offset);
                    index_columns.compressed_len.push(row.compressed_len);
                    index_columns.uncompressed_len.push(row.uncompressed_len);
                    index_columns.dense_frames.push(row.dense_frames);
                    index_columns.event_count.push(row.event_count);
                    index_columns.max_drama.push(row.max_drama);
                    index_columns.mean_drama.push(row.mean_drama);
                    index_columns.max_lookahead_4s.push(row.max_lookahead_4s);
                    index_columns.has_incident.push(row.has_incident);
                }
            }
            Err(err) => {
                errors.push(format!("job[{idx}] '{}': {err}", jobs[idx].race_id));
            }
        }
    }

    if fail_fast && !errors.is_empty() {
        return Err(PyRuntimeError::new_err(errors.join("; ")));
    }

    Ok(HarvestBatchResult {
        stats,
        index_columns,
        errors,
    })
}
