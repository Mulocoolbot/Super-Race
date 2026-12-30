use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::roster::ResolvedDriver;
use crate::track::Track;
use crate::NUM_CARS;

pub const FULL_POINTS_TABLE: [u8; 10] = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1];
pub const FASTEST_LAP_BONUS_PTS: u8 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum WeekendPhase {
    #[default]
    Practice,
    QualifyingQ1,
    QualifyingQ2,
    QualifyingQ3,
    GridFormation,
    Race,
    Podium,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StartProcedure {
    StandingStart,
    RollingStart,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridPenalty {
    pub car_id: usize,
    pub drop_places: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LapTimeEntry {
    pub car_id: usize,
    pub lap_time_sec: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualifyingResults {
    pub q1_order: Vec<LapTimeEntry>,
    pub q2_order: Vec<LapTimeEntry>,
    pub q3_order: Vec<LapTimeEntry>,
    pub final_grid: [usize; NUM_CARS],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassificationEntry {
    pub position: u8,
    pub car_id: usize,
    pub team_id: usize,
    pub laps_completed: u16,
    pub points_awarded: u8,
    pub fastest_lap: bool,
    pub dnf: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RaceClassification {
    pub entries: [ClassificationEntry; NUM_CARS],
    pub fastest_lap_car_id: usize,
    pub points_scale_pct: u8,
}

/// Computes F1 shortened-race points scale (`<25%`, `25-50%`, `50-75%`, `>=75%`).
pub fn compute_red_flag_points_scale(laps_completed: u16, scheduled_laps: u16) -> u8 {
    let pct = (laps_completed as f32 / scheduled_laps.max(1) as f32) * 100.0;
    if pct < 25.0 {
        0
    } else if pct < 50.0 {
        25
    } else if pct < 75.0 {
        50
    } else {
        100
    }
}

pub fn scale_points_for_rank(rank: u8, scale_pct: u8) -> u8 {
    if rank == 0 || rank > 10 {
        return 0;
    }
    let full = FULL_POINTS_TABLE[(rank - 1) as usize] as f32;
    ((full * scale_pct as f32) / 100.0).round() as u8
}

/// Deterministic collision-free grid penalty application (P1 +5 drop -> P6).
pub fn apply_grid_penalties(
    base_grid: &[usize; NUM_CARS],
    penalties: &[GridPenalty],
) -> [usize; NUM_CARS] {
    let mut scored: Vec<(usize, usize, usize, usize)> = base_grid
        .iter()
        .enumerate()
        .map(|(slot, &cid)| {
            let drop = penalties
                .iter()
                .filter(|p| p.car_id == cid)
                .map(|p| p.drop_places as usize)
                .sum::<usize>();
            let target = (slot + drop).min(NUM_CARS - 1);
            // Penalized cars sort after unpenalized cars targeting the same slot index.
            let tie = if drop > 0 { 1 } else { 0 };
            (target, tie, slot, cid)
        })
        .collect();
    scored.sort_unstable_by_key(|&(target, tie, orig_slot, _)| (target, tie, orig_slot));
    let mut out = [0_usize; NUM_CARS];
    for (idx, (_, _, _, cid)) in scored.into_iter().enumerate() {
        out[idx] = cid;
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeekendManager {
    pub phase: WeekendPhase,
    pub track_slug: String,
    pub seed: u64,
    pub rubber_level: f32,
    pub start_procedure: StartProcedure,
    pub qualifying: Option<QualifyingResults>,
    pub grid_penalties: Vec<GridPenalty>,
    pub final_grid: [usize; NUM_CARS],
    pub race_classification: Option<RaceClassification>,
}

impl WeekendManager {
    pub fn new(track_slug: impl Into<String>, seed: u64) -> Self {
        Self {
            phase: WeekendPhase::Practice,
            track_slug: track_slug.into(),
            seed,
            rubber_level: 0.25,
            start_procedure: StartProcedure::StandingStart,
            qualifying: None,
            grid_penalties: Vec::new(),
            final_grid: std::array::from_fn(|i| i),
            race_classification: None,
        }
    }

    pub fn select_start_procedure(&mut self, track_wetness: f32, post_safety_car: bool) {
        self.start_procedure = if post_safety_car || track_wetness > 0.78 {
            StartProcedure::RollingStart
        } else {
            StartProcedure::StandingStart
        };
    }

    /// Simulates Free Practice, building track `rubber_level` deterministically.
    pub fn simulate_practice(&mut self, track: &Track, laps: u8) {
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed ^ 0x5052_4143);
        let gain = (laps as f32 * 0.035) * (0.8 + 0.4 * track.wear_severity);
        self.rubber_level = (self.rubber_level + gain + rng.gen_range(0.0..0.05)).clamp(0.25, 1.0);
        self.phase = WeekendPhase::QualifyingQ1;
    }

    /// Runs Q1 (20->15), Q2 (15->10), Q3 (Top 10 -> Pole) grounded in track & driver stats.
    pub fn simulate_full_qualifying(
        &mut self,
        track: &Track,
        roster: &[ResolvedDriver; NUM_CARS],
        track_wetness: f32,
    ) -> QualifyingResults {
        let base_lap = track.total_length / 64.0; // ~90s Monza, ~75s Spielberg
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed ^ 0x5155_414C);

        let score_car = |car: &ResolvedDriver, r: &mut ChaCha8Rng, phase_bonus: f32| -> f32 {
            let agg = car.base_style_vec[0];
            let wet_skill = car.base_style_vec[2];
            let late_brake = car.base_style_vec[3];
            let skill = if track_wetness > 0.30 {
                0.55 * wet_skill + 0.30 * agg + 0.15 * late_brake
            } else {
                0.45 * agg + 0.35 * late_brake + 0.20 * car.base_style_vec[1]
            };
            let alt_drag_gain = (1.0 - track.air_density_rel) * 0.35;
            let noise = r.gen_range(-0.35..=0.35);
            base_lap - skill * 1.45 - self.rubber_level * 0.6 - alt_drag_gain - phase_bonus + noise
        };

        let mut q1: Vec<LapTimeEntry> = roster
            .iter()
            .map(|d| LapTimeEntry {
                car_id: d.car_id,
                lap_time_sec: score_car(d, &mut rng, 0.0),
            })
            .collect();
        q1.sort_by(|a, b| a.lap_time_sec.total_cmp(&b.lap_time_sec));

        let mut q2: Vec<LapTimeEntry> = q1[..15]
            .iter()
            .map(|e| LapTimeEntry {
                car_id: e.car_id,
                lap_time_sec: score_car(&roster[e.car_id], &mut rng, 0.25),
            })
            .collect();
        q2.sort_by(|a, b| a.lap_time_sec.total_cmp(&b.lap_time_sec));

        let mut q3: Vec<LapTimeEntry> = q2[..10]
            .iter()
            .map(|e| LapTimeEntry {
                car_id: e.car_id,
                lap_time_sec: score_car(&roster[e.car_id], &mut rng, 0.50),
            })
            .collect();
        q3.sort_by(|a, b| a.lap_time_sec.total_cmp(&b.lap_time_sec));

        let mut base_grid = [0_usize; NUM_CARS];
        for (i, e) in q3.iter().enumerate() {
            base_grid[i] = e.car_id;
        }
        for (i, e) in q2[10..15].iter().enumerate() {
            base_grid[10 + i] = e.car_id;
        }
        for (i, e) in q1[15..20].iter().enumerate() {
            base_grid[15 + i] = e.car_id;
        }

        self.final_grid = apply_grid_penalties(&base_grid, &self.grid_penalties);
        let res = QualifyingResults {
            q1_order: q1,
            q2_order: q2,
            q3_order: q3,
            final_grid: self.final_grid,
        };
        self.qualifying = Some(res.clone());
        self.phase = WeekendPhase::GridFormation;
        res
    }

    pub fn advance_to_race(&mut self, track_wetness: f32) {
        self.select_start_procedure(track_wetness, false);
        self.phase = WeekendPhase::Race;
    }

    /// Sub-second headless race simulation producing official points classification.
    pub fn simulate_race_headless(
        &mut self,
        track: &Track,
        roster: &[ResolvedDriver; NUM_CARS],
        scheduled_laps: u16,
        laps_completed: u16,
    ) -> RaceClassification {
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed ^ 0x5241_4345);
        let mut scored: Vec<(f32, usize, bool)> = self
            .final_grid
            .iter()
            .enumerate()
            .map(|(grid_pos, &cid)| {
                let d = &roster[cid];
                let pace = d.base_style_vec[0] * 0.35
                    + d.base_style_vec[1] * 0.35
                    + d.base_style_vec[3] * 0.20
                    + d.base_style_vec[4] * 0.10;
                let dnf =
                    rng.gen_bool((0.04 + 0.04 * track.race_parameters.safety_car_prob) as f64);
                let score = if dnf {
                    1_000.0 + grid_pos as f32
                } else {
                    grid_pos as f32 * 0.28 - pace * 2.5 + rng.gen_range(-1.8..=1.8)
                };
                (score, cid, dnf)
            })
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));

        let scale_pct = compute_red_flag_points_scale(laps_completed, scheduled_laps);
        let fl_car = scored
            .iter()
            .take(10)
            .find(|e| !e.2)
            .map(|e| e.1)
            .unwrap_or(scored[0].1);

        let entries: [ClassificationEntry; NUM_CARS] = std::array::from_fn(|idx| {
            let (_, cid, dnf) = scored[idx];
            let rank = (idx + 1) as u8;
            let mut pts = if dnf {
                0
            } else {
                scale_points_for_rank(rank, scale_pct)
            };
            let is_fl = !dnf && cid == fl_car && scale_pct >= 50;
            if is_fl && rank <= 10 {
                pts = pts.saturating_add(FASTEST_LAP_BONUS_PTS);
            }
            ClassificationEntry {
                position: rank,
                car_id: cid,
                team_id: roster[cid].team_id,
                laps_completed: if dnf {
                    laps_completed / 2
                } else {
                    laps_completed
                },
                points_awarded: pts,
                fastest_lap: is_fl,
                dnf,
            }
        });

        let class = RaceClassification {
            entries,
            fastest_lap_car_id: fl_car,
            points_scale_pct: scale_pct,
        };
        self.race_classification = Some(class.clone());
        self.phase = WeekendPhase::Podium;
        class
    }
}
