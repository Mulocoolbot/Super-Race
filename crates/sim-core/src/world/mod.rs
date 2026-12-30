use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::ai::{DriverPolicy, DriverScratch, SurrogateModel, SurrogateScratch};
use crate::error::{SimError, SimResult};
use crate::observation::{
    extract_observation, CarObservation, ExtendedCarObservation, HAZARD_LOOKAHEAD_MAX_M,
};
use crate::physics::{
    compute_impact_impulses, contact_torque_delta_omega, wrap_pi, CarAction, StructuralDamageState,
    SubstepEnvModifiers, VehicleState, CAR_HALF_WIDTH, DAMAGE_FRONT_WING, DAMAGE_REAR_WING,
    DAMAGE_SUSPENSION, DEFAULT_FUEL_KG, FIXED_DT, MAX_IMPACT_G_LOCAL, SUBSTEPS, SUBSTEP_DT,
};
use crate::race_control::{
    evaluate_car_hazards, sector_distance, step_ballistic_hazards, HazardCooldownRing,
    RaceControlFsm,
};
use crate::roster::{ResolvedDriver, RosterManager};
use crate::rules::{
    execute_pit_service, CarPitState, PitStopRequest, RuleShield, RuleShieldState, ShieldContext,
};
use crate::strategy::{
    compound_dry_bit, compute_effective_style_vec, AutoDirectiveContext, Difficulty,
    EngineerDecision, GameMode, LegalStrategyValidator, RaceEngineer, SessionConfig,
    TacticalDirective,
};
use crate::telemetry::{
    CarTelemetry, CrashTelemetrySnapshot, DamageEvent, FixedBuf, HazardKind, ImpactSurface,
    ImpactTelemetry, MarshalAction, MarshalState, MarshalTask, ModularPartSlot, PartRepairEvent,
    PitBox, RaceControlTelemetry, RadioSpeakerHint, RadioTriggerBuffer, RadioTriggerKind,
    RadioUrgency, SessionPhase, TCamColor, TeamRadioTrigger, TelemetryFrame, TrackFlag,
    TrackHazard, MAX_ACTIVE_MARSHALS, MAX_DAMAGE_EVENTS_PER_TICK, MAX_REPAIR_EVENTS_PER_TICK,
    MAX_TRACK_HAZARDS, NO_CAR, NO_HAZARD, NO_MARSHAL, NO_SLOT,
};
use crate::track::{Track, TrackProjection};
use crate::tyres::TyreCompound;
use crate::weather::{LapPreset, WeatherConfig, WeatherState};
pub use crate::{CARS_PER_TEAM, NUM_CARS, NUM_TEAMS};

pub const DEFAULT_TOTAL_LAPS: u16 = 53;
pub const BLUE_FLAG_GAP_SEC: f32 = 1.2;
pub const DEFAULT_CAR_NUMBERS: [u8; NUM_CARS] = [
    12, 48, 7, 64, 1, 25, 5, 79, 21, 86, 9, 37, 28, 42, 15, 52, 19, 33, 71, 94,
];

const COLLISION_CIRCLE_OFFSET_M: f32 = 1.35;
const COLLISION_CIRCLE_RADIUS_M: f32 = 1.00;
const ALL_FOUR_WHEELS_MARGIN_M: f32 = 0.95;
const DRS_DETECTION_WINDOW_SEC: f64 = 1.0;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CarStepEvents {
    pub max_lockup: f32,
    pub wall_hit: bool,
    pub wall_impact_speed: f32,
    pub car_hit: bool,
    pub hit_teammate: bool,
    pub car_impact_rel_speed: f32,
    pub delta_s_m: f32,
    pub completed_lap: bool,
    pub new_track_limit_warning: bool,
}

#[derive(Debug, Clone)]
pub struct CarRuntimeState {
    pub car_id: usize,
    pub team_id: usize,
    pub teammate_car_id: usize,
    pub car_number: u8,
    pub tcam_color: TCamColor,
    pub base_style_vec: [f32; 5],
    pub tactical_directive: TacticalDirective,
    pub effective_style_vec: [f32; 5],
    pub vehicle: VehicleState,
    pub projection: TrackProjection,
    pub lap: u16,
    pub crossed_start_line: bool,
    pub sector: u8,
    pub sectors_visited_mask: u8,
    pub total_distance_m: f32,
    pub position: u8,
    pub gap_to_leader_sec: f32,
    pub interval_ahead_sec: f32,
    pub track_limits_warnings: u8,
    pub penalty_sec: f32,
    pub was_all_four_off: bool,
    pub drs_qualified_zone: Option<usize>,
    pub in_pit: bool,
    pub is_teammate_in_pit: bool,
    pub blue_flag_active: bool,
    pub pit_stops: u8,
    pub dnf: bool,
}

pub struct SimWorld {
    track: Track,
    seed: u64,
    rng: ChaCha8Rng,
    tick: u64,
    race_time_sec: f64,
    game_mode: GameMode,
    difficulty: Difficulty,
    lap_preset: LapPreset,
    player_car_id: usize,
    session_phase: SessionPhase,
    total_laps: u16,
    weather: WeatherState,
    race_control: RaceControlTelemetry,
    cars: [CarRuntimeState; NUM_CARS],
    pit_boxes: [PitBox; NUM_TEAMS],
    drs_detection_times: Vec<[Option<(u16, f64)>; NUM_CARS]>,
    last_step_events: [CarStepEvents; NUM_CARS],
    crash_impacts: [ImpactTelemetry; NUM_CARS],
    crash_damage_events: FixedBuf<DamageEvent, MAX_DAMAGE_EVENTS_PER_TICK>,
    crash_repair_events: FixedBuf<PartRepairEvent, MAX_REPAIR_EVENTS_PER_TICK>,
    crash_hazards: FixedBuf<TrackHazard, MAX_TRACK_HAZARDS>,
    crash_marshals: FixedBuf<MarshalTask, MAX_ACTIVE_MARSHALS>,
    radio_triggers: RadioTriggerBuffer,
    structural_damage: [StructuralDamageState; NUM_CARS],
    hazard_cooldowns: [HazardCooldownRing; NUM_CARS],
    race_control_fsm: RaceControlFsm,
    shield_states: [RuleShieldState; NUM_CARS],
    pit_states: [CarPitState; NUM_CARS],
    used_dry_masks: [u8; NUM_CARS],
    player_team_id: u8,
    next_damage_event_id: u32,
    next_hazard_id: u32,
    next_radio_trigger_id: u32,
}

impl SimWorld {
    pub fn new(track: Track, seed: u64) -> Self {
        let roster = RosterManager::default_f1_roster()
            .resolve_grid(None, None)
            .expect("default F1 roster must always resolve");
        let total_laps = track.climate_profile.full_race_laps;
        let weather = WeatherState::from_climate(
            seed,
            track.climate_profile,
            WeatherConfig::CareerAuto,
            total_laps,
        );
        Self::build(
            track,
            seed,
            GameMode::QuickRace,
            Difficulty::Medium,
            LapPreset::Full,
            0,
            total_laps,
            weather,
            &roster,
            None,
        )
    }

    pub fn from_session_config(
        track: Track,
        config: SessionConfig,
        roster: &[ResolvedDriver; NUM_CARS],
    ) -> SimResult<Self> {
        if config.player_car_id >= NUM_CARS {
            return Err(SimError::InvalidCarIndex(config.player_car_id));
        }
        let total_laps = config
            .lap_preset
            .resolve_laps(track.climate_profile.full_race_laps);
        let weather = WeatherState::from_climate(
            config.race_seed,
            track.climate_profile,
            config.weather_config,
            total_laps,
        );
        Ok(Self::build(
            track,
            config.race_seed,
            config.game_mode,
            config.difficulty,
            config.lap_preset,
            config.player_car_id,
            total_laps,
            weather,
            roster,
            Some(&config.strategies),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        track: Track,
        seed: u64,
        game_mode: GameMode,
        difficulty: Difficulty,
        lap_preset: LapPreset,
        player_car_id: usize,
        total_laps: u16,
        weather: WeatherState,
        roster: &[ResolvedDriver; NUM_CARS],
        strategies: Option<&[crate::strategy::PreRaceStrategy; NUM_CARS]>,
    ) -> Self {
        let rng = ChaCha8Rng::seed_from_u64(seed);
        let drs_detection_times = vec![[None; NUM_CARS]; track.drs_zones.len()];

        let pit_boxes: [PitBox; NUM_TEAMS] = std::array::from_fn(|team_id| {
            let spec = &track.pit_lane.pit_boxes[team_id];
            PitBox {
                team_id: spec.team_id,
                s_m: spec.s_m,
                pos: [spec.x, spec.y],
                occupied_by_car_id: None,
            }
        });

        let cars = std::array::from_fn(|i| {
            let slot = &track.grid_slots[i];
            let s = track.wrap_s(slot.s_m);
            let sample = track.sample_at_s(s);
            let lat = slot.lateral_offset_m;
            let pos = [
                sample.pos[0] + sample.normal[0] * lat,
                sample.pos[1] + sample.normal[1] * lat,
            ];
            let yaw = sample.tangent[1].atan2(sample.tangent[0]);
            let projection = track.project_point(pos[0], pos[1], Some(s));

            let driver = &roster[i];
            let team_id = i / CARS_PER_TEAM;
            let slot_in_team = i % CARS_PER_TEAM;
            let teammate_car_id = team_id * CARS_PER_TEAM + (1 - slot_in_team);
            let tcam_color = if slot_in_team == 0 {
                TCamColor::Primary
            } else {
                TCamColor::Secondary
            };

            let (starting_tyre, directive) = match strategies {
                Some(strats) => (strats[i].starting_tyre, strats[i].directive),
                None => (TyreCompound::Medium, TacticalDirective::default()),
            };
            let base_style_vec = driver.base_style_vec;
            let effective_style_vec = compute_effective_style_vec(base_style_vec, directive, None);

            let pre_start = s > 0.5 * track.total_length;
            let (crossed_start_line, sectors_visited_mask, total_distance_m) = if pre_start {
                (false, 0b000, -(track.total_length - s))
            } else {
                (true, 0b001, s)
            };

            CarRuntimeState {
                car_id: i,
                team_id,
                teammate_car_id,
                car_number: driver.car_number,
                tcam_color,
                base_style_vec,
                tactical_directive: directive,
                effective_style_vec,
                vehicle: VehicleState::new(pos, yaw, starting_tyre, DEFAULT_FUEL_KG),
                projection,
                lap: 1,
                crossed_start_line,
                sector: track.sector_at_s(s),
                sectors_visited_mask,
                total_distance_m,
                position: slot.position,
                gap_to_leader_sec: 0.0,
                interval_ahead_sec: 0.0,
                track_limits_warnings: 0,
                penalty_sec: 0.0,
                was_all_four_off: false,
                drs_qualified_zone: None,
                in_pit: false,
                is_teammate_in_pit: false,
                blue_flag_active: false,
                pit_stops: 0,
                dnf: false,
            }
        });

        let used_dry_masks: [u8; NUM_CARS] =
            std::array::from_fn(|i| compound_dry_bit(cars[i].vehicle.tyres.compound));
        let player_team_id = (player_car_id / CARS_PER_TEAM) as u8;

        Self {
            track,
            seed,
            rng,
            tick: 0,
            race_time_sec: 0.0,
            game_mode,
            difficulty,
            lap_preset,
            player_car_id,
            session_phase: SessionPhase::Race,
            total_laps,
            weather,
            race_control: RaceControlTelemetry::default(),
            cars,
            pit_boxes,
            drs_detection_times,
            last_step_events: [CarStepEvents::default(); NUM_CARS],
            crash_impacts: [ImpactTelemetry::default(); NUM_CARS],
            crash_damage_events: FixedBuf::new_zeroed(),
            crash_repair_events: FixedBuf::new_zeroed(),
            crash_hazards: FixedBuf::new_zeroed(),
            crash_marshals: FixedBuf::new_zeroed(),
            radio_triggers: RadioTriggerBuffer::new_zeroed(),
            structural_damage: [StructuralDamageState::new(); NUM_CARS],
            hazard_cooldowns: [HazardCooldownRing::default(); NUM_CARS],
            race_control_fsm: RaceControlFsm::new(),
            shield_states: [RuleShieldState::default(); NUM_CARS],
            pit_states: [CarPitState::default(); NUM_CARS],
            used_dry_masks,
            player_team_id,
            next_damage_event_id: 1,
            next_hazard_id: 1,
            next_radio_trigger_id: 1,
        }
    }

    pub fn game_mode(&self) -> GameMode {
        self.game_mode
    }

    pub fn difficulty(&self) -> Difficulty {
        self.difficulty
    }

    pub fn lap_preset(&self) -> LapPreset {
        self.lap_preset
    }

    pub fn total_laps(&self) -> u16 {
        self.total_laps
    }

    pub fn player_car_id(&self) -> usize {
        self.player_car_id
    }

    pub fn player_team_id(&self) -> u8 {
        self.player_team_id
    }

    pub fn structural_damage(&self, car_idx: usize) -> Option<&StructuralDamageState> {
        self.structural_damage.get(car_idx)
    }

    pub fn used_dry_mask(&self, car_idx: usize) -> u8 {
        self.used_dry_masks.get(car_idx).copied().unwrap_or(0)
    }

    pub fn race_control_fsm(&self) -> &RaceControlFsm {
        &self.race_control_fsm
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_radio_trigger(
        &mut self,
        team_id: u8,
        car_id: u8,
        subject_car_id: u8,
        kind: RadioTriggerKind,
        urgency: RadioUrgency,
        speaker_hint: RadioSpeakerHint,
        target_compound: u8,
        value_a: f32,
        value_b: f32,
        radio_flags: u8,
    ) {
        let tid = self.next_radio_trigger_id;
        self.next_radio_trigger_id = self.next_radio_trigger_id.wrapping_add(1).max(1);
        let car_ref = (car_id as usize).min(NUM_CARS - 1);
        let lap = self.cars[car_ref].lap;
        let sec_id = (self.cars[car_ref].projection.s / 200.0).floor().max(0.0) as u16;
        let mut flags = radio_flags;
        if team_id == self.player_team_id {
            flags |= TeamRadioTrigger::FLAG_PLAYER_TEAM_PRIORITY;
        }
        let _ = self.radio_triggers.push(TeamRadioTrigger {
            tick: self.tick,
            trigger_id: tid,
            value_a,
            value_b,
            lap,
            sector_id: sec_id,
            team_id,
            car_id,
            subject_car_id,
            kind,
            urgency,
            speaker_hint,
            target_compound,
            radio_flags: flags,
            _pad: [0; 8],
        });
    }

    pub fn request_player_pit_stop(
        &mut self,
        car_idx: usize,
        req: PitStopRequest,
    ) -> SimResult<()> {
        if car_idx >= NUM_CARS {
            return Err(SimError::InvalidCarIndex(car_idx));
        }
        self.pit_states[car_idx].request = Some(req);
        let team_id = self.cars[car_idx].team_id as u8;
        self.emit_radio_trigger(
            team_id,
            car_idx as u8,
            car_idx as u8,
            RadioTriggerKind::PlayerDirectiveAck,
            RadioUrgency::High,
            RadioSpeakerHint::RaceEngineer,
            req.target_compound as u8,
            if req.change_nose { 7.2 } else { 0.0 },
            0.0,
            TeamRadioTrigger::FLAG_REQUIRES_ACK,
        );
        Ok(())
    }

    pub fn cancel_pit_request(&mut self, car_idx: usize) -> SimResult<()> {
        if car_idx >= NUM_CARS {
            return Err(SimError::InvalidCarIndex(car_idx));
        }
        self.pit_states[car_idx].request = None;
        Ok(())
    }

    pub fn execute_pit_stop_now(&mut self, car_idx: usize, req: PitStopRequest) -> SimResult<u16> {
        if car_idx >= NUM_CARS {
            return Err(SimError::InvalidCarIndex(car_idx));
        }
        let outcome = execute_pit_service(
            req,
            &mut self.structural_damage[car_idx],
            &mut self.crash_impacts[car_idx],
            2.6 + if req.change_nose { 7.2 } else { 0.0 },
        );
        self.cars[car_idx].vehicle.tyres.compound = outcome.fitted_compound;
        self.cars[car_idx].vehicle.tyres.wear = 0.0;
        self.cars[car_idx].vehicle.tyres.temp_c =
            outcome.fitted_compound.optimal_temp_midpoint_c() - 10.0;
        self.cars[car_idx].pit_stops = self.cars[car_idx].pit_stops.saturating_add(1);
        self.used_dry_masks[car_idx] |= compound_dry_bit(outcome.fitted_compound);
        self.pit_states[car_idx].request = None;
        if outcome.repaired_mask != 0 {
            self.crash_repair_events.push(PartRepairEvent {
                repaired_parts_mask: outcome.repaired_mask,
                car_id: car_idx as u8,
                flags: 0,
            });
        }
        Ok(outcome.repaired_mask)
    }

    pub fn set_car_directive_with_ack(
        &mut self,
        car_idx: usize,
        directive: TacticalDirective,
    ) -> SimResult<()> {
        self.set_car_directive(car_idx, directive)?;
        let team_id = self.cars[car_idx].team_id as u8;
        self.emit_radio_trigger(
            team_id,
            car_idx as u8,
            car_idx as u8,
            RadioTriggerKind::PlayerDirectiveAck,
            RadioUrgency::Medium,
            RadioSpeakerHint::RaceEngineer,
            u8::MAX,
            directive.hash_code() as f32,
            0.0,
            0,
        );
        Ok(())
    }

    pub fn set_car_directive(
        &mut self,
        car_idx: usize,
        directive: TacticalDirective,
    ) -> SimResult<()> {
        let car = self
            .cars
            .get_mut(car_idx)
            .ok_or(SimError::InvalidCarIndex(car_idx))?;
        car.tactical_directive = directive;
        car.effective_style_vec = compute_effective_style_vec(car.base_style_vec, directive, None);
        Ok(())
    }

    pub fn track(&self) -> &Track {
        &self.track
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn weather(&self) -> &WeatherState {
        &self.weather
    }

    pub fn weather_mut(&mut self) -> &mut WeatherState {
        &mut self.weather
    }

    pub fn cars(&self) -> &[CarRuntimeState; NUM_CARS] {
        &self.cars
    }

    pub fn cars_mut(&mut self) -> &mut [CarRuntimeState; NUM_CARS] {
        &mut self.cars
    }

    pub fn pit_boxes(&self) -> &[PitBox; NUM_TEAMS] {
        &self.pit_boxes
    }

    pub fn pit_boxes_mut(&mut self) -> &mut [PitBox; NUM_TEAMS] {
        &mut self.pit_boxes
    }

    pub fn set_car_in_pit(&mut self, car_idx: usize, in_pit: bool) -> SimResult<()> {
        let car = self
            .cars
            .get_mut(car_idx)
            .ok_or(SimError::InvalidCarIndex(car_idx))?;
        car.in_pit = in_pit;
        if in_pit {
            car.blue_flag_active = false;
        }
        self.update_pit_boxes_and_double_stack();
        Ok(())
    }

    pub fn last_step_events(&self) -> &[CarStepEvents; NUM_CARS] {
        &self.last_step_events
    }

    pub fn set_car_effective_style_vec(
        &mut self,
        car_idx: usize,
        style: [f32; 5],
    ) -> SimResult<()> {
        let car = self
            .cars
            .get_mut(car_idx)
            .ok_or(SimError::InvalidCarIndex(car_idx))?;
        let clamped: [f32; 5] = std::array::from_fn(|i| {
            if style[i].is_finite() {
                style[i].clamp(0.0, 1.0)
            } else {
                0.5
            }
        });
        car.base_style_vec = clamped;
        car.effective_style_vec = clamped;
        Ok(())
    }

    pub fn set_car_dnf(&mut self, car_idx: usize, dnf: bool) -> SimResult<()> {
        let car = self
            .cars
            .get_mut(car_idx)
            .ok_or(SimError::InvalidCarIndex(car_idx))?;
        car.dnf = dnf;
        if dnf {
            car.vehicle.vel = [0.0, 0.0];
            car.vehicle.speed_mps = 0.0;
            car.vehicle.yaw_rate = 0.0;
            car.in_pit = false;
            car.blue_flag_active = false;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reset_car_on_track(
        &mut self,
        car_idx: usize,
        s_m: f32,
        lateral_offset_m: f32,
        speed_mps: f32,
        compound: TyreCompound,
        initial_wear: f32,
        initial_temp_c: f32,
        fuel_kg: f32,
    ) -> SimResult<()> {
        let car = self
            .cars
            .get_mut(car_idx)
            .ok_or(SimError::InvalidCarIndex(car_idx))?;
        let s = self.track.wrap_s(s_m);
        let sample = self.track.sample_at_s(s);
        let lat = lateral_offset_m.clamp(-(sample.width_left - 1.2), sample.width_right - 1.2);
        let pos = [
            sample.pos[0] + sample.normal[0] * lat,
            sample.pos[1] + sample.normal[1] * lat,
        ];
        let yaw = sample.tangent[1].atan2(sample.tangent[0]);
        let mut vehicle = VehicleState::new(pos, yaw, compound, fuel_kg);
        let spd = if speed_mps.is_finite() {
            speed_mps.clamp(0.0, 105.0)
        } else {
            0.0
        };
        vehicle.vel = [sample.tangent[0] * spd, sample.tangent[1] * spd];
        vehicle.speed_mps = spd;
        vehicle.tyres.wear = if initial_wear.is_finite() {
            initial_wear.clamp(0.0, 0.99)
        } else {
            0.0
        };
        vehicle.tyres.temp_c = if initial_temp_c.is_finite() {
            initial_temp_c.clamp(crate::tyres::MIN_TYRE_TEMP_C, crate::tyres::MAX_TYRE_TEMP_C)
        } else {
            compound.optimal_temp_midpoint_c()
        };
        car.vehicle = vehicle;
        car.projection = self.track.project_point_with_wetness(
            pos[0],
            pos[1],
            Some(s),
            self.weather.track_wetness,
        );
        car.lap = 1;
        car.crossed_start_line = s <= 0.5 * self.track.total_length;
        car.sector = self.track.sector_at_s(s);
        car.sectors_visited_mask = match car.sector {
            1 => 0b001,
            2 => 0b011,
            _ => 0b111,
        };
        car.total_distance_m = if car.crossed_start_line {
            s
        } else {
            -(self.track.total_length - s)
        };
        car.track_limits_warnings = 0;
        car.penalty_sec = 0.0;
        car.was_all_four_off = false;
        car.drs_qualified_zone = None;
        car.in_pit = false;
        car.blue_flag_active = false;
        car.dnf = false;
        self.last_step_events[car_idx] = CarStepEvents::default();
        Ok(())
    }

    /// Resets transient crash telemetry for a car (e.g. episode reset).
    pub fn reset_car_crash_state(&mut self, car_idx: usize) {
        if car_idx < NUM_CARS {
            self.crash_impacts[car_idx] = ImpactTelemetry::default();
        }
    }

    /// Emits a `PartRepairEvent` and restores detached modular parts on the car.
    pub fn repair_car_parts(&mut self, car_idx: usize, parts_mask: u16) -> SimResult<()> {
        if car_idx >= NUM_CARS {
            return Err(SimError::InvalidCarIndex(car_idx));
        }
        let repaired = self.crash_impacts[car_idx].detached_parts_mask & parts_mask;
        if repaired != 0 {
            self.crash_impacts[car_idx].detached_parts_mask &= !repaired;
            if (repaired & ModularPartSlot::FrontWingMain.mask_bit()) != 0 {
                self.crash_impacts[car_idx].blendshapes[0] = 0.0;
            }
            if (repaired & ModularPartSlot::SidepodL.mask_bit()) != 0 {
                self.crash_impacts[car_idx].blendshapes[1] = 0.0;
            }
            if (repaired & ModularPartSlot::SidepodR.mask_bit()) != 0 {
                self.crash_impacts[car_idx].blendshapes[2] = 0.0;
            }
            if (repaired & ModularPartSlot::RearWingAssembly.mask_bit()) != 0 {
                self.crash_impacts[car_idx].blendshapes[3] = 0.0;
            }
            self.crash_repair_events.push(PartRepairEvent {
                repaired_parts_mask: repaired,
                car_id: car_idx as u8,
                flags: 0,
            });
        }
        Ok(())
    }

    /// Runs pure Rust zero-allocation neural inference for all 20 cars, steps physics,
    /// and optionally executes `RaceEngineer` decisions into a caller-owned snapshot buffer.
    pub fn step_ai_into(
        &mut self,
        policy: &DriverPolicy,
        scratch: &mut DriverScratch,
        engineer: Option<&mut RaceEngineer>,
        _surrogate: Option<&SurrogateModel>,
        _surrogate_scratch: Option<&mut SurrogateScratch>,
        out: &mut TelemetryFrame,
    ) {
        let obs = self.observe_all();
        let mut actions = [CarAction::default(); NUM_CARS];
        for (i, action_slot) in actions.iter_mut().enumerate().take(NUM_CARS) {
            if !self.cars[i].dnf {
                let raw = policy.infer(&obs[i], scratch);
                *action_slot = self.apply_rule_shield(i, raw);
            }
        }
        self.step_into(&actions, out);

        if let Some(eng) = engineer {
            let waived = self.race_control.wet_race_declared
                || self.race_control.flags.global == TrackFlag::RedFlag;
            for i in 0..NUM_CARS {
                if self.cars[i].dnf {
                    continue;
                }
                let must_pit = LegalStrategyValidator::must_force_mandatory_pit(
                    self.used_dry_masks[i],
                    self.cars[i].lap,
                    self.total_laps,
                    waived,
                );
                if !must_pit && !eng.should_evaluate(out, i) {
                    continue;
                }
                let decision = if must_pit {
                    let cur = self.cars[i].vehicle.tyres.compound;
                    let target = LegalStrategyValidator::enforce_legal_next_compound(
                        self.used_dry_masks[i],
                        cur,
                        cur,
                        false,
                    );
                    EngineerDecision::BoxThisLap {
                        target_tyre: target,
                        outlap_directive: self.cars[i].tactical_directive,
                    }
                } else {
                    eng.evaluate_car(out, i)
                };
                match decision {
                    EngineerDecision::Hold => {}
                    EngineerDecision::AdjustDirective(dir) => {
                        let car = &mut self.cars[i];
                        let keep_auto = matches!(car.tactical_directive, TacticalDirective::Auto);
                        if !keep_auto {
                            car.tactical_directive = dir;
                        }
                        if !matches!(dir, TacticalDirective::Auto) {
                            car.effective_style_vec =
                                compute_effective_style_vec(car.base_style_vec, dir, None);
                        }
                    }
                    EngineerDecision::BoxThisLap {
                        target_tyre,
                        outlap_directive,
                    } => {
                        let legal_tyre = LegalStrategyValidator::enforce_legal_next_compound(
                            self.used_dry_masks[i],
                            self.cars[i].vehicle.tyres.compound,
                            target_tyre,
                            waived,
                        );
                        let team_id = self.cars[i].team_id as u8;
                        let change_nose = (self.crash_impacts[i].detached_parts_mask
                            & (ModularPartSlot::FrontWingMain.mask_bit()
                                | ModularPartSlot::FrontWingEndplateL.mask_bit()
                                | ModularPartSlot::FrontWingEndplateR.mask_bit()))
                            != 0;
                        let repaired = self.execute_pit_stop_now(
                            i,
                            PitStopRequest {
                                target_compound: legal_tyre,
                                change_nose,
                            },
                        );
                        let _ = repaired;
                        let car = &mut self.cars[i];
                        let keep_auto = matches!(car.tactical_directive, TacticalDirective::Auto);
                        if !keep_auto {
                            car.tactical_directive = outlap_directive;
                        }
                        car.effective_style_vec =
                            compute_effective_style_vec(car.base_style_vec, outlap_directive, None);
                        let r_kind = if self.weather.track_wetness >= 0.30 && legal_tyre.is_wet() {
                            RadioTriggerKind::RainCrossoverCall
                        } else {
                            RadioTriggerKind::BoxThisLap
                        };
                        self.emit_radio_trigger(
                            team_id,
                            i as u8,
                            i as u8,
                            r_kind,
                            RadioUrgency::High,
                            RadioSpeakerHint::RaceEngineer,
                            legal_tyre as u8,
                            if change_nose { 7.2 } else { 0.0 },
                            0.0,
                            if r_kind == RadioTriggerKind::RainCrossoverCall {
                                TeamRadioTrigger::FLAG_WET_CALL
                            } else {
                                0
                            },
                        );
                    }
                }
            }
            out.crash.impacts = self.crash_impacts;
            out.crash.repair_events = self.crash_repair_events;
            out.radio_triggers = self.radio_triggers;
        }
    }

    /// Runs pure Rust zero-allocation neural inference for all 20 cars, steps physics,
    /// and optionally executes `RaceEngineer` decisions.
    pub fn step_ai(
        &mut self,
        policy: &DriverPolicy,
        scratch: &mut DriverScratch,
        engineer: Option<&mut RaceEngineer>,
        surrogate: Option<&SurrogateModel>,
        surrogate_scratch: Option<&mut SurrogateScratch>,
    ) -> TelemetryFrame {
        let mut frame = self.snapshot_telemetry();
        self.step_ai_into(
            policy,
            scratch,
            engineer,
            surrogate,
            surrogate_scratch,
            &mut frame,
        );
        frame
    }

    pub fn set_car_compound(&mut self, car_idx: usize, compound: TyreCompound) -> SimResult<()> {
        let car = self
            .cars
            .get_mut(car_idx)
            .ok_or(SimError::InvalidCarIndex(car_idx))?;
        car.vehicle.tyres.compound = compound;
        car.vehicle.tyres.wear = 0.0;
        car.vehicle.tyres.temp_c = compound.optimal_temp_midpoint_c() - 10.0;
        Ok(())
    }

    pub fn step(&mut self, actions: &[CarAction; NUM_CARS]) -> TelemetryFrame {
        let mut frame = self.snapshot_telemetry();
        self.step_into(actions, &mut frame);
        frame
    }

    /// Advances the simulation by one 60 Hz tick and writes the full snapshot into `out`
    /// with zero heap allocations for double-buffered clients.
    pub fn step_into(&mut self, actions: &[CarAction; NUM_CARS], out: &mut TelemetryFrame) {
        let sanitized: [CarAction; NUM_CARS] = std::array::from_fn(|i| actions[i].sanitized());
        let prev_s: [f32; NUM_CARS] = std::array::from_fn(|i| self.cars[i].projection.s);
        let mut any_substep_all_four_off = [false; NUM_CARS];
        self.last_step_events = [CarStepEvents::default(); NUM_CARS];
        self.begin_crash_tick();

        for _ in 0..SUBSTEPS {
            let wetness = self.weather.track_wetness;
            let drying_line = self.weather.drying_line_dryness;
            let air_temp = self.weather.ambient_temp_c;
            let track_temp = self.weather.track_temp_c;
            let rho_rel = self.track.air_density_rel;
            let cooling_fac = self.track.cooling_density_factor;

            for i in 0..NUM_CARS {
                let car = &mut self.cars[i];
                if car.dnf {
                    continue;
                }
                let surface = car.projection.surface_zone;
                let sd = &self.structural_damage[i];
                let imp = &self.crash_impacts[i];
                let env = SubstepEnvModifiers {
                    air_density_rel: rho_rel,
                    cooling_density_factor: cooling_fac,
                    k_df_front: sd.k_df_front,
                    k_df_rear: sd.k_df_rear,
                    extra_drag_cd: sd.extra_drag_cd,
                    engine_power_mul: sd.engine_power_mul,
                    steering_pull_rad: imp.steering_pull_rad,
                    tyre_wear_mul: sd.tyre_wear_mul,
                    puncture_grip_mul: sd.worst_puncture_grip_multiplier(imp),
                    track_grip_mul: self.track.grip_mul_at(car.projection.s),
                };
                let metrics = car.vehicle.step_substep_with_env(
                    sanitized[i],
                    SUBSTEP_DT,
                    surface,
                    wetness,
                    drying_line,
                    air_temp,
                    track_temp,
                    env,
                );
                if car.in_pit {
                    let limit = self.track.pit_lane.pit_speed_limit_mps;
                    let spd = (car.vehicle.vel[0] * car.vehicle.vel[0]
                        + car.vehicle.vel[1] * car.vehicle.vel[1])
                        .sqrt();
                    if spd > limit && spd > 1e-4 {
                        let s = limit / spd;
                        car.vehicle.vel[0] *= s;
                        car.vehicle.vel[1] *= s;
                        car.vehicle.speed_mps = limit;
                    }
                }
                if metrics.lockup_intensity > self.last_step_events[i].max_lockup {
                    self.last_step_events[i].max_lockup = metrics.lockup_intensity;
                }
            }

            self.resolve_car_collisions();
            self.resolve_barrier_collisions_and_project(&mut any_substep_all_four_off);
        }

        self.tick += 1;
        self.race_time_sec = self.tick as f64 * FIXED_DT as f64;

        let racing_line_cars = self
            .cars
            .iter()
            .filter(|c| {
                !c.dnf
                    && matches!(
                        c.projection.surface_zone,
                        crate::track::SurfaceZone::RubberedLine
                    )
            })
            .count() as u32;
        let race_progress = self.leader_race_progress();
        self.weather.step_with_progress(
            FIXED_DT,
            self.race_time_sec,
            race_progress,
            racing_line_cars,
        );
        self.race_control.wet_race_declared = self.weather.track_wetness >= 0.30;

        self.update_laps_and_track_limits(&prev_s, &any_substep_all_four_off);
        self.update_standings();
        self.update_effective_styles(race_progress);
        self.update_pit_boxes_and_double_stack();
        self.update_blue_flags();
        self.update_drs(&prev_s);
        self.update_crash_hazards_and_marshals();

        self.write_telemetry_into(out);
    }

    fn leader_race_progress(&self) -> f32 {
        let total_dist_target = (self.total_laps.max(1) as f32) * self.track.total_length.max(1.0);
        let leader_dist = self
            .cars
            .iter()
            .filter(|c| !c.dnf)
            .map(|c| c.total_distance_m)
            .fold(0.0_f32, f32::max);
        (leader_dist / total_dist_target).clamp(0.0, 1.0)
    }

    fn update_effective_styles(&mut self, race_progress: f32) {
        let wetness = self.weather.track_wetness;
        for car in &mut self.cars {
            if matches!(car.tactical_directive, TacticalDirective::Auto) {
                let ctx = AutoDirectiveContext {
                    tyre_remaining_life: car.vehicle.tyres.remaining_life(),
                    tyre_temp_c: car.vehicle.tyres.temp_c,
                    tyre_optimal_max_c: car.vehicle.tyres.compound.spec().optimal_temp_max_c,
                    position: car.position,
                    race_progress,
                    track_wetness: wetness,
                };
                car.effective_style_vec = compute_effective_style_vec(
                    car.base_style_vec,
                    TacticalDirective::Auto,
                    Some(ctx),
                );
            }
        }
    }

    pub fn try_observe_car(&self, car_idx: usize) -> SimResult<CarObservation> {
        let car = self
            .cars
            .get(car_idx)
            .ok_or(SimError::InvalidCarIndex(car_idx))?;
        let rivals_pos: [[f32; 2]; NUM_CARS] = std::array::from_fn(|i| {
            if self.cars[i].dnf {
                [1.0e9, 1.0e9]
            } else {
                self.cars[i].vehicle.pos
            }
        });
        Ok(extract_observation(
            &self.track,
            car_idx,
            &car.vehicle,
            &car.projection,
            &rivals_pos,
            self.weather.track_wetness,
            self.weather.drying_line_dryness,
            self.weather.ambient_temp_c,
            self.weather.track_temp_c,
            car.effective_style_vec,
        ))
    }

    pub fn observe_car(&self, car_idx: usize) -> CarObservation {
        self.try_observe_car(car_idx)
            .expect("car_idx must be within 0..NUM_CARS")
    }

    pub fn observe_extended_car(&self, car_idx: usize) -> ExtendedCarObservation {
        let base = self.observe_car(car_idx);
        let car = &self.cars[car_idx];
        let car_sec = (car.projection.s / 200.0).floor().max(0.0) as u16;
        let num_sec = (self.track.total_length / 200.0).ceil().max(1.0) as u16;
        let mut best_dist: Option<f32> = None;
        let mut best_lat = 0.0_f32;
        let mut best_r = 0.0_f32;
        let mut best_kind = 0.0_f32;

        for h in self.crash_hazards.as_slice() {
            if h.id == NO_HAZARD || (h.flags & TrackHazard::CLEARED_THIS_TICK) != 0 {
                continue;
            }
            if sector_distance(h.sector_id, car_sec, num_sec) > 2 {
                continue;
            }
            let ahead = (h.spline_s - car.projection.s).rem_euclid(self.track.total_length);
            if ahead > 0.0
                && ahead <= HAZARD_LOOKAHEAD_MAX_M
                && best_dist.map(|d| ahead < d).unwrap_or(true)
            {
                best_dist = Some(ahead);
                best_lat = (h.lateral_u / 8.0).clamp(-1.0, 1.0);
                best_r = h.radius_m;
                best_kind = match h.kind {
                    HazardKind::DetachedWingOrBody => 0.33,
                    HazardKind::SharpCarbonField => 0.67,
                    HazardKind::StrandedCar => 1.0,
                };
            }
        }
        let sd = &self.structural_damage[car_idx];
        let df_ratio = 0.5 * (sd.k_df_front + sd.k_df_rear);
        ExtendedCarObservation::from_base_and_context(
            &base,
            best_dist,
            best_lat,
            best_r,
            best_kind,
            self.crash_impacts[car_idx].steering_pull_rad,
            df_ratio,
            self.track.air_density_rel,
        )
    }

    pub fn apply_rule_shield(&mut self, car_idx: usize, raw: CarAction) -> CarAction {
        let car = &self.cars[car_idx];
        let heading_err = wrap_pi(car.vehicle.yaw - car.projection.heading_rad);
        let len = self.track.total_length;
        let mut car_ahead_dist = 500.0_f32;
        let mut min_traffic = 500.0_f32;
        for (j, other) in self.cars.iter().enumerate() {
            if j == car_idx || other.dnf {
                continue;
            }
            let ds = (other.projection.s - car.projection.s).rem_euclid(len);
            if ds > 0.0 && ds < car_ahead_dist {
                car_ahead_dist = ds;
            }
            let d = ds.min(len - ds);
            if d < min_traffic {
                min_traffic = d;
            }
        }
        let sec_idx = (car.sector.saturating_sub(1) as usize).min(2);
        let sector_yellow =
            self.race_control.flags.sectors[sec_idx] != crate::telemetry::SectorFlag::Clear;
        let sec_200 = (car.projection.s / 200.0).floor().max(0.0) as u16;
        let active_marshal =
            RuleShield::active_marshal_lat_for_sector(&self.crash_marshals, sec_200, &self.track);

        let ctx = ShieldContext {
            speed_mps: car.vehicle.speed_mps,
            lateral_offset: car.projection.lateral_offset,
            s_distance: car.projection.s,
            heading_err_rad: heading_err,
            in_pit: car.in_pit,
            pit_requested: self.pit_states[car_idx].request.is_some(),
            blue_flag_active: car.blue_flag_active,
            global_flag: self.race_control.flags.global,
            sector_yellow,
            car_ahead_dist_m: car_ahead_dist,
            min_traffic_dist_m: min_traffic,
            v_ref_mps: 65.0,
            active_marshal_on_sector: active_marshal,
        };
        let action = RuleShield::filter_action(
            &mut self.shield_states[car_idx],
            raw,
            &ctx,
            &self.track,
            FIXED_DT,
        );
        if self.shield_states[car_idx].recovery_phase == crate::rules::RecoveryPhase::StrandedDnf
            && !self.cars[car_idx].dnf
        {
            self.cars[car_idx].dnf = true;
            self.cars[car_idx].vehicle.vel = [0.0, 0.0];
            self.cars[car_idx].vehicle.speed_mps = 0.0;
            let s_m = self.cars[car_idx].projection.s;
            let lat_u = self.cars[car_idx].projection.lateral_offset;
            let sample = self.track.sample_at_s(s_m);
            let pos = self.cars[car_idx].vehicle.pos;
            let sec_id = (s_m / 200.0).floor().max(0.0) as u16;
            let team_id = self.cars[car_idx].team_id as u8;
            self.spawn_hazard_and_assign_marshal(
                s_m,
                lat_u,
                [pos[0], sample.elevation, -pos[1]],
                [0.0; 3],
                sec_id,
                HazardKind::StrandedCar,
                team_id,
                NO_SLOT,
                1.0,
            );
        }
        action
    }

    pub fn observe_all(&self) -> [CarObservation; NUM_CARS] {
        let rivals_pos: [[f32; 2]; NUM_CARS] = std::array::from_fn(|i| {
            if self.cars[i].dnf {
                [1.0e9, 1.0e9]
            } else {
                self.cars[i].vehicle.pos
            }
        });
        std::array::from_fn(|i| {
            let car = &self.cars[i];
            extract_observation(
                &self.track,
                i,
                &car.vehicle,
                &car.projection,
                &rivals_pos,
                self.weather.track_wetness,
                self.weather.drying_line_dryness,
                self.weather.ambient_temp_c,
                self.weather.track_temp_c,
                car.effective_style_vec,
            )
        })
    }

    /// Deterministic FNV-1a 64-bit hash of the full numeric simulation state.
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix_u64 = |state: &mut u64, v: u64| {
            for b in v.to_le_bytes() {
                *state ^= b as u64;
                *state = state.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let mix_f32 = |state: &mut u64, v: f32| {
            let canon = if v == 0.0 { 0.0_f32 } else { v };
            mix_u64(state, canon.to_bits() as u64);
        };

        mix_u64(&mut h, self.seed);
        mix_u64(&mut h, self.tick);
        mix_u64(&mut h, self.race_time_sec.to_bits());
        mix_u64(&mut h, self.rng.get_word_pos() as u64);
        mix_u64(&mut h, self.weather.condition.as_u8() as u64);
        mix_f32(&mut h, self.weather.rain_intensity);
        mix_f32(&mut h, self.weather.track_wetness);
        mix_f32(&mut h, self.weather.drying_line_dryness);
        mix_f32(&mut h, self.weather.ambient_temp_c);
        mix_f32(&mut h, self.weather.track_temp_c);
        mix_u64(&mut h, self.weather.state_hash_mix());
        mix_u64(&mut h, self.game_mode as u64);
        mix_u64(&mut h, self.difficulty.as_u8() as u64);
        mix_u64(&mut h, self.lap_preset as u64);
        mix_u64(&mut h, self.player_car_id as u64);
        mix_u64(&mut h, self.total_laps as u64);
        for &fw in &self.weather.forecast_wetness {
            mix_f32(&mut h, fw);
        }
        mix_u64(&mut h, self.race_control.wet_race_declared as u64);
        mix_u64(&mut h, self.race_control.drs_globally_enabled as u64);

        for pb in &self.pit_boxes {
            mix_u64(&mut h, pb.team_id as u64);
            mix_u64(
                &mut h,
                pb.occupied_by_car_id.map(|id| id as u64 + 1).unwrap_or(0),
            );
        }

        for c in &self.cars {
            mix_u64(&mut h, c.car_id as u64);
            mix_u64(&mut h, c.team_id as u64);
            mix_u64(&mut h, c.teammate_car_id as u64);
            mix_u64(&mut h, c.car_number as u64);
            mix_u64(&mut h, c.tcam_color as u64);
            mix_u64(&mut h, c.tactical_directive.hash_code());
            for &sv in &c.effective_style_vec {
                mix_f32(&mut h, sv);
            }
            mix_f32(&mut h, c.vehicle.pos[0]);
            mix_f32(&mut h, c.vehicle.pos[1]);
            mix_f32(&mut h, c.vehicle.vel[0]);
            mix_f32(&mut h, c.vehicle.vel[1]);
            mix_f32(&mut h, c.vehicle.yaw);
            mix_f32(&mut h, c.vehicle.yaw_rate);
            mix_f32(&mut h, c.vehicle.rpm);
            mix_f32(&mut h, c.vehicle.slip_angle_rad);
            mix_f32(&mut h, c.vehicle.fuel_kg);
            mix_f32(&mut h, c.vehicle.tyres.wear);
            mix_f32(&mut h, c.vehicle.tyres.temp_c);
            mix_u64(&mut h, c.vehicle.gear as u64);
            mix_u64(&mut h, c.vehicle.drs_available as u64);
            mix_u64(&mut h, c.vehicle.drs_active as u64);
            mix_u64(&mut h, c.vehicle.damage_flags as u64);
            mix_u64(&mut h, c.lap as u64);
            mix_u64(&mut h, c.crossed_start_line as u64);
            mix_u64(&mut h, c.sector as u64);
            mix_u64(&mut h, c.sectors_visited_mask as u64);
            mix_u64(&mut h, c.position as u64);
            mix_u64(&mut h, c.track_limits_warnings as u64);
            mix_u64(&mut h, c.was_all_four_off as u64);
            mix_u64(
                &mut h,
                c.drs_qualified_zone.map(|z| z as u64 + 1).unwrap_or(0),
            );
            mix_u64(&mut h, c.in_pit as u64);
            mix_u64(&mut h, c.is_teammate_in_pit as u64);
            mix_u64(&mut h, c.blue_flag_active as u64);
            mix_u64(&mut h, c.pit_stops as u64);
            mix_u64(&mut h, c.dnf as u64);
            mix_f32(&mut h, c.penalty_sec);
            mix_f32(&mut h, c.total_distance_m);
            mix_f32(&mut h, c.vehicle.brake_temp_c);
        }

        // Sprint 4 state coverage: Race Control FSM, used dry compounds, crash telemetry,
        // hazards, marshals, and radio triggers.
        mix_u64(&mut h, self.race_control.flags.global as u64);
        for &sf in &self.race_control.flags.sectors {
            mix_u64(&mut h, sf as u64);
        }
        mix_u64(&mut h, self.race_control.safety_car_active as u64);
        mix_f32(&mut h, self.race_control.vsc_delta_target_sec);
        for i in 0..NUM_CARS {
            mix_u64(&mut h, self.used_dry_masks[i] as u64);
            let imp = &self.crash_impacts[i];
            mix_u64(&mut h, imp.detached_parts_mask as u64);
            mix_u64(&mut h, imp.active_puncture_mask as u64);
            mix_u64(&mut h, imp.tethered_wheels_mask as u64);
            mix_f32(&mut h, imp.steering_pull_rad);
            for &bs in &imp.blendshapes {
                mix_f32(&mut h, bs);
            }
        }
        mix_u64(&mut h, self.crash_hazards.len() as u64);
        mix_u64(&mut h, self.crash_hazards.dropped_count as u64);
        for hz in self.crash_hazards.as_slice() {
            mix_u64(&mut h, hz.id as u64);
            mix_u64(&mut h, hz.kind as u64);
            mix_u64(&mut h, hz.hit_count as u64);
            mix_u64(&mut h, hz.flags as u64);
            mix_f32(&mut h, hz.world_pos[0]);
            mix_f32(&mut h, hz.world_pos[1]);
            mix_f32(&mut h, hz.world_pos[2]);
        }
        mix_u64(&mut h, self.crash_marshals.len() as u64);
        for ms in self.crash_marshals.as_slice() {
            mix_u64(&mut h, ms.target_hazard_id as u64);
            mix_u64(&mut h, ms.state as u64);
            mix_f32(&mut h, ms.action_progress);
        }
        mix_u64(&mut h, self.radio_triggers.len() as u64);
        for rt in self.radio_triggers.as_slice() {
            mix_u64(&mut h, rt.trigger_id as u64);
            mix_u64(&mut h, rt.kind as u64);
        }
        h
    }

    fn resolve_car_collisions(&mut self) {
        let min_dist = 2.0 * COLLISION_CIRCLE_RADIUS_M;
        let min_dist2 = min_dist * min_dist;
        let restitution = 0.25_f32;
        const MAX_SPEED_MPS: f32 = 130.0;

        for _pass in 0..4 {
            let mut any_hit = false;
            let forwards: [[f32; 2]; NUM_CARS] =
                std::array::from_fn(|k| self.cars[k].vehicle.forward_vec());
            for i in 0..NUM_CARS {
                for j in (i + 1)..NUM_CARS {
                    if self.cars[i].dnf || self.cars[j].dnf {
                        continue;
                    }
                    let fi = forwards[i];
                    let fj = forwards[j];
                    let pi = self.cars[i].vehicle.pos;
                    let pj = self.cars[j].vehicle.pos;

                    // Broadphase reject before checking 2x2 body capsules.
                    let cdx = pj[0] - pi[0];
                    let cdy = pj[1] - pi[1];
                    if cdx * cdx + cdy * cdy > 6.0 * 6.0 {
                        continue;
                    }

                    let mut best_pen = 0.0_f32;
                    let mut best_n = [1.0_f32, 0.0_f32];
                    let mut hit_front_i = false;
                    let mut hit_front_j = false;

                    for si in [-1.0_f32, 1.0_f32] {
                        let ci = [
                            pi[0] + fi[0] * si * COLLISION_CIRCLE_OFFSET_M,
                            pi[1] + fi[1] * si * COLLISION_CIRCLE_OFFSET_M,
                        ];
                        for sj in [-1.0_f32, 1.0_f32] {
                            let cj = [
                                pj[0] + fj[0] * sj * COLLISION_CIRCLE_OFFSET_M,
                                pj[1] + fj[1] * sj * COLLISION_CIRCLE_OFFSET_M,
                            ];
                            let dx = cj[0] - ci[0];
                            let dy = cj[1] - ci[1];
                            let d2 = dx * dx + dy * dy;
                            if d2 < min_dist2 {
                                let d = d2.sqrt();
                                let pen = min_dist - d;
                                if pen > best_pen {
                                    best_pen = pen;
                                    best_n = if d > 1e-4 {
                                        [dx / d, dy / d]
                                    } else {
                                        [1.0, 0.0]
                                    };
                                    hit_front_i = si > 0.0;
                                    hit_front_j = sj > 0.0;
                                }
                            }
                        }
                    }

                    if best_pen <= 0.0 {
                        continue;
                    }
                    any_hit = true;

                    let sep = 0.5 * best_pen + 0.002;
                    self.cars[i].vehicle.pos[0] -= best_n[0] * sep;
                    self.cars[i].vehicle.pos[1] -= best_n[1] * sep;
                    self.cars[j].vehicle.pos[0] += best_n[0] * sep;
                    self.cars[j].vehicle.pos[1] += best_n[1] * sep;

                    let rvx = self.cars[j].vehicle.vel[0] - self.cars[i].vehicle.vel[0];
                    let rvy = self.cars[j].vehicle.vel[1] - self.cars[i].vehicle.vel[1];
                    let vn = rvx * best_n[0] + rvy * best_n[1];
                    if vn >= 0.0 {
                        continue;
                    }

                    let inv_mi = 1.0 / self.cars[i].vehicle.mass_kg();
                    let inv_mj = 1.0 / self.cars[j].vehicle.mass_kg();
                    let imp = ((-(1.0 + restitution) * vn) / (inv_mi + inv_mj)).min(180_000.0);

                    self.cars[i].vehicle.vel[0] -= imp * inv_mi * best_n[0];
                    self.cars[i].vehicle.vel[1] -= imp * inv_mi * best_n[1];
                    self.cars[j].vehicle.vel[0] += imp * inv_mj * best_n[0];
                    self.cars[j].vehicle.vel[1] += imp * inv_mj * best_n[1];

                    for idx in [i, j] {
                        let v = &mut self.cars[idx].vehicle;
                        if !v.vel[0].is_finite() || !v.vel[1].is_finite() {
                            v.vel = [0.0, 0.0];
                        }
                        let spd = (v.vel[0] * v.vel[0] + v.vel[1] * v.vel[1]).sqrt();
                        if spd > MAX_SPEED_MPS {
                            let s = MAX_SPEED_MPS / spd;
                            v.vel[0] *= s;
                            v.vel[1] *= s;
                            v.speed_mps = MAX_SPEED_MPS;
                        } else {
                            v.speed_mps = spd;
                        }
                        v.yaw_rate *= 0.85;
                    }

                    let impact_speed = -vn;
                    let is_teammate = self.cars[i].teammate_car_id == j;
                    self.last_step_events[i].car_hit = true;
                    self.last_step_events[j].car_hit = true;
                    if is_teammate {
                        self.last_step_events[i].hit_teammate = true;
                        self.last_step_events[j].hit_teammate = true;
                    }
                    if impact_speed > self.last_step_events[i].car_impact_rel_speed {
                        self.last_step_events[i].car_impact_rel_speed = impact_speed;
                    }
                    if impact_speed > self.last_step_events[j].car_impact_rel_speed {
                        self.last_step_events[j].car_impact_rel_speed = impact_speed;
                    }
                    if impact_speed > 6.0 {
                        self.cars[i].vehicle.damage_flags |= if hit_front_i {
                            DAMAGE_FRONT_WING
                        } else {
                            DAMAGE_REAR_WING
                        };
                        self.cars[j].vehicle.damage_flags |= if hit_front_j {
                            DAMAGE_FRONT_WING
                        } else {
                            DAMAGE_REAR_WING
                        };
                    }
                    if impact_speed > 14.0 {
                        self.cars[i].vehicle.damage_flags |= DAMAGE_SUSPENSION;
                        self.cars[j].vehicle.damage_flags |= DAMAGE_SUSPENSION;
                    }
                    if impact_speed > 3.5 {
                        let (e_eff, any_detach) = self.record_car_pair_impact(
                            i,
                            j,
                            best_n,
                            impact_speed,
                            hit_front_i,
                            hit_front_j,
                        );
                        if any_detach {
                            let max_sep = e_eff.min(0.14) * impact_speed;
                            let rvx2 = self.cars[j].vehicle.vel[0] - self.cars[i].vehicle.vel[0];
                            let rvy2 = self.cars[j].vehicle.vel[1] - self.cars[i].vehicle.vel[1];
                            let v_sep = rvx2 * best_n[0] + rvy2 * best_n[1];
                            if v_sep > max_sep {
                                let excess = v_sep - max_sep;
                                let inv_sum = inv_mi + inv_mj;
                                self.cars[i].vehicle.vel[0] +=
                                    best_n[0] * excess * (inv_mi / inv_sum);
                                self.cars[i].vehicle.vel[1] +=
                                    best_n[1] * excess * (inv_mi / inv_sum);
                                self.cars[j].vehicle.vel[0] -=
                                    best_n[0] * excess * (inv_mj / inv_sum);
                                self.cars[j].vehicle.vel[1] -=
                                    best_n[1] * excess * (inv_mj / inv_sum);
                            }
                        }
                    }
                }
            }
            if !any_hit {
                break;
            }
        }
    }

    fn resolve_barrier_collisions_and_project(
        &mut self,
        any_substep_all_four_off: &mut [bool; NUM_CARS],
    ) {
        let wetness = self.weather.track_wetness;
        let restitution = 0.15_f32;
        let mu_wall = 0.65_f32;
        const MAX_SPEED_MPS: f32 = 130.0;
        let mut barrier_hits: [(f32, [f32; 2], f32, bool); NUM_CARS] =
            [(0.0, [0.0, 1.0], 0.0, false); NUM_CARS];

        for (i, car) in self.cars.iter_mut().enumerate() {
            if car.dnf {
                continue;
            }
            let mut proj = self.track.project_point_with_wetness(
                car.vehicle.pos[0],
                car.vehicle.pos[1],
                Some(car.projection.s),
                wetness,
            );
            let mut last_sample = self.track.sample_at_s(proj.s);

            for _ in 0..4 {
                let sample = last_sample;
                let min_lat = -(sample.barrier_left - CAR_HALF_WIDTH);
                let max_lat = sample.barrier_right - CAR_HALF_WIDTH;

                if proj.lateral_offset >= min_lat && proj.lateral_offset <= max_lat {
                    break;
                }

                let clamped_lat = proj.lateral_offset.clamp(min_lat, max_lat);
                let hit_right = proj.lateral_offset > max_lat;
                let inward_n = if hit_right {
                    [-sample.normal[0], -sample.normal[1]]
                } else {
                    sample.normal
                };

                car.vehicle.pos = [
                    sample.pos[0] + sample.normal[0] * clamped_lat,
                    sample.pos[1] + sample.normal[1] * clamped_lat,
                ];

                let vn = car.vehicle.vel[0] * inward_n[0] + car.vehicle.vel[1] * inward_n[1];
                if vn < 0.0 {
                    let impact_speed = -vn;
                    self.last_step_events[i].wall_hit = true;
                    if impact_speed > self.last_step_events[i].wall_impact_speed {
                        self.last_step_events[i].wall_impact_speed = impact_speed;
                    }
                    let dv = -(1.0 + restitution) * vn;
                    car.vehicle.vel[0] += inward_n[0] * dv;
                    car.vehicle.vel[1] += inward_n[1] * dv;

                    // Coulomb wall friction proportional to normal impact impulse sheds kinetic energy safely.
                    let vt = car.vehicle.vel[0] * sample.tangent[0]
                        + car.vehicle.vel[1] * sample.tangent[1];
                    let vn_after =
                        car.vehicle.vel[0] * inward_n[0] + car.vehicle.vel[1] * inward_n[1];
                    let friction_dv = mu_wall * dv;
                    let vt_scrub = if vt.abs() <= friction_dv {
                        0.0
                    } else {
                        (vt - vt.signum() * friction_dv) * 0.92
                    };
                    car.vehicle.vel = [
                        sample.tangent[0] * vt_scrub + inward_n[0] * vn_after,
                        sample.tangent[1] * vt_scrub + inward_n[1] * vn_after,
                    ];
                    if !car.vehicle.vel[0].is_finite() || !car.vehicle.vel[1].is_finite() {
                        car.vehicle.vel = [0.0, 0.0];
                    }
                    let spd = (car.vehicle.vel[0].powi(2) + car.vehicle.vel[1].powi(2)).sqrt();
                    if spd > MAX_SPEED_MPS {
                        let s = MAX_SPEED_MPS / spd;
                        car.vehicle.vel[0] *= s;
                        car.vehicle.vel[1] *= s;
                        car.vehicle.speed_mps = MAX_SPEED_MPS;
                    } else {
                        car.vehicle.speed_mps = spd;
                    }
                    car.vehicle.yaw_rate *= 0.5;

                    if impact_speed > 8.0 {
                        car.vehicle.damage_flags |= DAMAGE_FRONT_WING;
                    }
                    if impact_speed > 18.0 {
                        car.vehicle.damage_flags |= DAMAGE_SUSPENSION;
                    }
                    if impact_speed > 3.5 && impact_speed > barrier_hits[i].0 {
                        barrier_hits[i] = (impact_speed, inward_n, proj.s, hit_right);
                    }
                }

                proj = self.track.project_point_with_wetness(
                    car.vehicle.pos[0],
                    car.vehicle.pos[1],
                    Some(proj.s),
                    wetness,
                );
                last_sample = self.track.sample_at_s(proj.s);
            }

            if proj.lateral_offset < -(last_sample.width_left + ALL_FOUR_WHEELS_MARGIN_M)
                || proj.lateral_offset > last_sample.width_right + ALL_FOUR_WHEELS_MARGIN_M
            {
                any_substep_all_four_off[i] = true;
            }
            car.projection = proj;
        }

        for (i, (impact_speed, inward_n, s_pos, hit_right)) in barrier_hits.into_iter().enumerate()
        {
            if impact_speed > 3.5 {
                let (e_eff, part_detached) =
                    self.record_barrier_impact(i, inward_n, s_pos, impact_speed, hit_right);
                if part_detached {
                    let max_rebound = e_eff.min(0.14) * impact_speed;
                    let v = &mut self.cars[i].vehicle;
                    let vn_after = v.vel[0] * inward_n[0] + v.vel[1] * inward_n[1];
                    if vn_after > max_rebound {
                        let excess = vn_after - max_rebound;
                        v.vel[0] -= inward_n[0] * excess;
                        v.vel[1] -= inward_n[1] * excess;
                        v.speed_mps = (v.vel[0] * v.vel[0] + v.vel[1] * v.vel[1]).sqrt();
                    }
                }
            }
        }
    }

    fn update_laps_and_track_limits(
        &mut self,
        prev_s: &[f32; NUM_CARS],
        any_substep_all_four_off: &[bool; NUM_CARS],
    ) {
        let len = self.track.total_length;
        let half_len = 0.5 * len;

        for (i, car) in self.cars.iter_mut().enumerate() {
            if car.dnf {
                continue;
            }
            let ds_raw = car.projection.s - prev_s[i];
            let ds = if ds_raw < -half_len {
                ds_raw + len
            } else if ds_raw > half_len {
                ds_raw - len
            } else {
                ds_raw
            };
            car.total_distance_m += ds;
            self.last_step_events[i].delta_s_m = ds;

            let new_sector = self.track.sector_at_s(car.projection.s);
            let wrapped_forward =
                prev_s[i] > len * 0.75 && car.projection.s < len * 0.25 && ds > 0.0;
            let wrapped_backward =
                prev_s[i] < len * 0.25 && car.projection.s > len * 0.75 && ds < 0.0;

            // Pre-start grid cars cross S/F once to begin lap 1 without triggering a false +1 lap.
            if wrapped_forward {
                if !car.crossed_start_line {
                    car.crossed_start_line = true;
                } else if car.sectors_visited_mask == 0b111 {
                    car.lap += 1;
                    self.last_step_events[i].completed_lap = true;
                }
                car.sectors_visited_mask = 0b001;
            } else if wrapped_backward {
                car.sectors_visited_mask = 0b000;
            } else if ds > 0.0 {
                if car.sector == 1 && new_sector == 2 && car.sectors_visited_mask == 0b001 {
                    car.sectors_visited_mask = 0b011;
                } else if car.sector == 2 && new_sector == 3 && car.sectors_visited_mask == 0b011 {
                    car.sectors_visited_mask = 0b111;
                }
            }
            car.sector = new_sector;

            let all_four_off = any_substep_all_four_off[i];
            if all_four_off && !car.was_all_four_off {
                car.track_limits_warnings = car.track_limits_warnings.saturating_add(1);
                self.last_step_events[i].new_track_limit_warning = true;
                if car.track_limits_warnings >= 4 {
                    car.penalty_sec += 5.0;
                }
            }
            car.was_all_four_off = all_four_off;
        }
    }

    fn update_standings(&mut self) {
        let mut order: [usize; NUM_CARS] = std::array::from_fn(|i| i);
        order.sort_unstable_by(|&a, &b| {
            self.cars[b]
                .total_distance_m
                .total_cmp(&self.cars[a].total_distance_m)
                .then_with(|| a.cmp(&b))
        });

        let leader_idx = order[0];
        let leader_dist = self.cars[leader_idx].total_distance_m;
        let ref_speed = self.cars[leader_idx].vehicle.speed_mps.max(35.0);

        for (rank, &car_idx) in order.iter().enumerate() {
            self.cars[car_idx].position = (rank + 1) as u8;
            if rank == 0 {
                self.cars[car_idx].gap_to_leader_sec = 0.0;
                self.cars[car_idx].interval_ahead_sec = 0.0;
            } else {
                let ahead_idx = order[rank - 1];
                let d_leader = (leader_dist - self.cars[car_idx].total_distance_m).max(0.0);
                let d_ahead = (self.cars[ahead_idx].total_distance_m
                    - self.cars[car_idx].total_distance_m)
                    .max(0.0);
                let speed_ahead = self.cars[ahead_idx].vehicle.speed_mps.max(35.0);
                self.cars[car_idx].gap_to_leader_sec = d_leader / ref_speed;
                self.cars[car_idx].interval_ahead_sec = d_ahead / speed_ahead;
            }
        }
    }

    fn update_pit_boxes_and_double_stack(&mut self) {
        for team_id in 0..NUM_TEAMS {
            let c0 = team_id * CARS_PER_TEAM;
            let c1 = c0 + 1;
            let c0_in = self.cars[c0].in_pit && !self.cars[c0].dnf;
            let c1_in = self.cars[c1].in_pit && !self.cars[c1].dnf;
            let current = self.pit_boxes[team_id].occupied_by_car_id;

            let next_occ = match current {
                Some(occ) if occ == c0 && c0_in => Some(c0),
                Some(occ) if occ == c1 && c1_in => Some(c1),
                _ if c0_in => Some(c0),
                _ if c1_in => Some(c1),
                _ => None,
            };
            self.pit_boxes[team_id].occupied_by_car_id = next_occ;
        }

        for i in 0..NUM_CARS {
            let mate = self.cars[i].teammate_car_id;
            self.cars[i].is_teammate_in_pit = self.cars[mate].in_pit && !self.cars[mate].dnf;
        }
    }

    fn update_blue_flags(&mut self) {
        let len = self.track.total_length;
        let half_len = 0.5 * len;

        for i in 0..NUM_CARS {
            if self.cars[i].dnf || self.cars[i].in_pit {
                self.cars[i].blue_flag_active = false;
                continue;
            }
            let back_s = self.cars[i].projection.s;
            let back_dist = self.cars[i].total_distance_m;
            let mut active = false;

            for (j, other) in self.cars.iter().enumerate() {
                if j == i || other.dnf || other.in_pit {
                    continue;
                }
                let other_speed = other.vehicle.speed_mps;
                if other_speed <= 1.0 {
                    continue;
                }
                if other.total_distance_m - back_dist < half_len {
                    continue;
                }
                let dist_ahead = (back_s - other.projection.s).rem_euclid(len);
                if dist_ahead > 0.0 && dist_ahead < half_len {
                    let gap_sec = dist_ahead / other_speed.max(35.0);
                    if gap_sec <= BLUE_FLAG_GAP_SEC {
                        active = true;
                        break;
                    }
                }
            }
            self.cars[i].blue_flag_active = active;
        }
    }

    fn update_drs(&mut self, prev_s: &[f32; NUM_CARS]) {
        let leader_lap = self
            .cars
            .iter()
            .find(|c| c.position == 1)
            .map(|c| c.lap)
            .unwrap_or(1);

        let globally_enabled = leader_lap >= 3
            && !self.race_control.wet_race_declared
            && self.weather.track_wetness < 0.25
            && self.race_control.flags.global == TrackFlag::Green;
        self.race_control.drs_globally_enabled = globally_enabled;

        let len = self.track.total_length;
        let half_len = 0.5 * len;
        for (z_idx, zone) in self.track.drs_zones.iter().enumerate() {
            let det = zone.detection_s_m;
            for i in 0..NUM_CARS {
                let ps = prev_s[i];
                let cs = self.cars[i].projection.s;
                let ds_raw = cs - ps;
                let ds = if ds_raw < -half_len {
                    ds_raw + len
                } else if ds_raw > half_len {
                    ds_raw - len
                } else {
                    ds_raw
                };
                if ds <= 0.0 {
                    continue;
                }
                let crossed_forward = if ps <= cs {
                    ps < det && cs >= det
                } else {
                    det > ps || det <= cs
                };
                if crossed_forward {
                    let lap = self.cars[i].lap;
                    let qualified = globally_enabled
                        && self.cars[i].position > 1
                        && self.has_car_within_detection_window(z_idx, i, lap);
                    if qualified {
                        self.cars[i].drs_qualified_zone = Some(z_idx);
                    } else if self.cars[i].drs_qualified_zone == Some(z_idx) {
                        self.cars[i].drs_qualified_zone = None;
                    }
                    self.drs_detection_times[z_idx][i] = Some((lap, self.race_time_sec));
                }
            }
        }

        for i in 0..NUM_CARS {
            let active_zone = self.track.active_drs_zone(self.cars[i].projection.s);
            let avail = globally_enabled
                && active_zone.is_some()
                && active_zone == self.cars[i].drs_qualified_zone;
            self.cars[i].vehicle.drs_available = avail;
            if !avail {
                self.cars[i].vehicle.drs_active = false;
                if let Some(qz) = self.cars[i].drs_qualified_zone {
                    if self.cars[i].projection.s > self.track.drs_zones[qz].activation_end_s_m
                        && self.cars[i].projection.s < self.track.drs_zones[qz].detection_s_m
                    {
                        self.cars[i].drs_qualified_zone = None;
                    }
                }
            }
        }
    }

    fn has_car_within_detection_window(&self, z_idx: usize, car_idx: usize, lap: u16) -> bool {
        let now = self.race_time_sec;
        for (other_idx, slot) in self.drs_detection_times[z_idx].iter().enumerate() {
            if other_idx == car_idx {
                continue;
            }
            if let Some((other_lap, other_t)) = *slot {
                if other_lap == lap
                    && (now - other_t) >= 0.0
                    && (now - other_t) < DRS_DETECTION_WINDOW_SEC
                {
                    return true;
                }
            }
        }
        false
    }

    fn begin_crash_tick(&mut self) {
        self.crash_damage_events.clear();
        self.crash_repair_events.clear();
        self.radio_triggers.clear();
        for i in 0..NUM_CARS {
            self.hazard_cooldowns[i].tick(FIXED_DT);
            let impact = &mut self.crash_impacts[i];
            impact.impact_g_local[0] *= 0.80;
            impact.impact_g_local[1] *= 0.80;
            impact.impact_g_local[2] *= 0.80;
            impact.floor_scrape_intensity *= 0.88;
            if !self.cars[i].dnf {
                self.structural_damage[i].step_ongoing(
                    impact,
                    FIXED_DT,
                    self.cars[i].vehicle.speed_mps,
                    self.track.cooling_density_factor,
                );
            }
        }
        for h in self.crash_hazards.as_mut_slice() {
            h.flags &= !(TrackHazard::DEFLECTED_THIS_TICK | TrackHazard::CLEARED_THIS_TICK);
        }
    }

    fn record_car_pair_impact(
        &mut self,
        car_a: usize,
        car_b: usize,
        normal_a_to_b: [f32; 2],
        impact_speed: f32,
        hit_front_a: bool,
        hit_front_b: bool,
    ) -> (f32, bool) {
        let mut min_e_eff = 1.0_f32;
        let mut any_detached = false;
        let mass_a = self.cars[car_a].vehicle.mass_kg();
        let mass_b = self.cars[car_b].vehicle.mass_kg();
        let reduced_mass = (mass_a * mass_b) / (mass_a + mass_b).max(1.0);
        let energy_j = 0.5 * reduced_mass * impact_speed * impact_speed;
        let g_mag = (impact_speed / (SUBSTEP_DT * 9.81 * 6.0)).clamp(0.0, MAX_IMPACT_G_LOCAL);

        let pos_a = self.cars[car_a].vehicle.pos;
        let pos_b = self.cars[car_b].vehicle.pos;
        let mid_x = 0.5 * (pos_a[0] + pos_b[0]);
        let mid_y = 0.5 * (pos_a[1] + pos_b[1]);
        let elev = self
            .track
            .sample_at_s(self.cars[car_a].projection.s)
            .elevation;
        let impact_pos = [mid_x, elev + 0.45, -mid_y];
        let impact_normal = [normal_a_to_b[0], 0.0, -normal_a_to_b[1]];
        let sector_id = (self.cars[car_a].projection.s / 200.0).floor().max(0.0) as u16;
        let cooling_fac = self.track.cooling_density_factor;

        let pairs = [
            (car_a, car_b, hit_front_a, impact_normal, normal_a_to_b),
            (
                car_b,
                car_a,
                hit_front_b,
                [-impact_normal[0], 0.0, -impact_normal[2]],
                [-normal_a_to_b[0], -normal_a_to_b[1]],
            ),
        ];

        for (cid, other, hit_front, n_xyz, n_2d) in pairs {
            let yaw = self.cars[cid].vehicle.yaw;
            let (sy, cy) = yaw.sin_cos();
            let g_long = (n_xyz[0] * cy - n_xyz[2] * sy) * g_mag;
            let g_lat = (n_xyz[0] * (-sy) - n_xyz[2] * cy) * g_mag;
            let vel = self.cars[cid].vehicle.vel;
            let team_id = self.cars[cid].team_id as u8;
            let spline_s = self.cars[cid].projection.s;
            let lat_u = self.cars[cid].projection.lateral_offset;
            let is_wheel_hit = impact_speed > 9.0 && g_lat.abs() > g_long.abs() * 0.65;
            let surface = if is_wheel_hit {
                ImpactSurface::CarWheel
            } else {
                ImpactSurface::CarBody
            };
            let slot = if is_wheel_hit {
                if hit_front {
                    if g_lat < 0.0 {
                        ModularPartSlot::WheelFL
                    } else {
                        ModularPartSlot::WheelFR
                    }
                } else if g_lat < 0.0 {
                    ModularPartSlot::WheelRL
                } else {
                    ModularPartSlot::WheelRR
                }
            } else if hit_front {
                ModularPartSlot::FrontWingMain
            } else {
                ModularPartSlot::RearWingAssembly
            };

            let res = self.structural_damage[cid].apply_impact(
                &mut self.crash_impacts[cid],
                slot.as_u8() as usize,
                energy_j,
                surface,
                impact_speed,
                0.25,
                cooling_fac,
            );

            // BeamNG contact torque & sliding impulse
            let tangent_2d = [-n_2d[1], n_2d[0]];
            let v_t = vel[0] * tangent_2d[0] + vel[1] * tangent_2d[1];
            let (j_n, j_t) = compute_impact_impulses(
                impact_speed,
                v_t * 0.15,
                reduced_mass,
                res.effective_restitution,
            );
            let r_xy = [
                mid_x - self.cars[cid].vehicle.pos[0],
                mid_y - self.cars[cid].vehicle.pos[1],
            ];
            let j_xy = [
                n_2d[0] * j_n + tangent_2d[0] * j_t,
                n_2d[1] * j_n + tangent_2d[1] * j_t,
            ];
            let d_omega = contact_torque_delta_omega(r_xy, j_xy);
            self.cars[cid].vehicle.yaw_rate =
                (self.cars[cid].vehicle.yaw_rate + d_omega * 0.02).clamp(-4.5, 4.5);

            let imp = &mut self.crash_impacts[cid];
            imp.impact_g_local[0] =
                (imp.impact_g_local[0] + g_lat).clamp(-MAX_IMPACT_G_LOCAL, MAX_IMPACT_G_LOCAL);
            imp.impact_g_local[2] =
                (imp.impact_g_local[2] + g_long).clamp(-MAX_IMPACT_G_LOCAL, MAX_IMPACT_G_LOCAL);
            imp.floor_scrape_intensity = imp
                .floor_scrape_intensity
                .max((impact_speed / 18.0).clamp(0.15, 1.0));

            let mut flags = 0_u8;
            if res.part_detached {
                flags |= DamageEvent::PART_DETACHED;
                any_detached = true;
            }
            min_e_eff = min_e_eff.min(res.effective_restitution);
            if res.caused_puncture {
                flags |= DamageEvent::CAUSED_PUNCTURE;
            }
            if res.triggers_wheel_tether {
                flags |= DamageEvent::TRIGGERS_WHEEL_TETHER;
                // Mark tethered wheel physically; caller handles retirement in severe sustained crashes.
                if energy_j > 160_000.0 {
                    self.cars[cid].dnf = true;
                }
            }
            if res.wheel_launch {
                flags |= DamageEvent::WHEEL_LAUNCH_IMPULSE;
            }

            let event_id = self.next_damage_event_id;
            self.next_damage_event_id = self.next_damage_event_id.wrapping_add(1).max(1);
            self.crash_damage_events.push(DamageEvent {
                tick: self.tick + 1,
                event_id,
                deflected_hazard_id: NO_HAZARD,
                impact_pos,
                impact_normal: n_xyz,
                car_vel: [vel[0], 0.0, -vel[1]],
                impact_energy_j: energy_j,
                relative_speed_mps: impact_speed,
                tecpro_compression_m: 0.0,
                sector_id,
                car_id: cid as u8,
                other_car_id: other as u8,
                team_id,
                slot: slot.as_u8(),
                surface,
                spawn_shard_count: res.shard_count,
                flags,
                _pad: [0; 7],
            });

            if (flags & DamageEvent::PART_DETACHED) != 0 {
                self.spawn_hazard_and_assign_marshal(
                    spline_s,
                    lat_u,
                    impact_pos,
                    [vel[0] * 0.25, 0.6, -vel[1] * 0.25],
                    sector_id,
                    if hit_front {
                        HazardKind::DetachedWingOrBody
                    } else {
                        HazardKind::SharpCarbonField
                    },
                    team_id,
                    slot.as_u8(),
                    (impact_speed / 28.0).clamp(0.15, 1.0),
                );
            }
            if impact_speed > 12.0 {
                self.emit_radio_trigger(
                    team_id,
                    cid as u8,
                    other as u8,
                    if res.leaked_coolant || res.damaged_pu {
                        RadioTriggerKind::WoundedCarReport
                    } else {
                        RadioTriggerKind::PostCrashCheck
                    },
                    RadioUrgency::Critical,
                    RadioSpeakerHint::RaceEngineer,
                    u8::MAX,
                    impact_speed,
                    energy_j,
                    TeamRadioTrigger::FLAG_SAFETY_CRITICAL,
                );
            }
        }
        (min_e_eff, any_detached)
    }

    fn record_barrier_impact(
        &mut self,
        car_idx: usize,
        inward_n: [f32; 2],
        s_pos: f32,
        impact_speed: f32,
        hit_right: bool,
    ) -> (f32, bool) {
        let mass = self.cars[car_idx].vehicle.mass_kg();
        let energy_j = 0.5 * mass * impact_speed * impact_speed;
        let g_mag = (impact_speed / (SUBSTEP_DT * 9.81 * 5.0)).clamp(0.0, MAX_IMPACT_G_LOCAL);
        let pos = self.cars[car_idx].vehicle.pos;
        let vel = self.cars[car_idx].vehicle.vel;
        let yaw = self.cars[car_idx].vehicle.yaw;
        let sample = self.track.sample_at_s(s_pos);
        let impact_pos = [pos[0], sample.elevation + 0.40, -pos[1]];
        let impact_normal = [inward_n[0], 0.0, -inward_n[1]];
        let sector_id = (s_pos / 200.0).floor().max(0.0) as u16;
        let team_id = self.cars[car_idx].team_id as u8;
        let bkind = self.track.barrier_kind_at(s_pos, hit_right);
        let surface = match bkind {
            crate::track::BarrierKind::Tecpro => ImpactSurface::TecproBarrier,
            crate::track::BarrierKind::Concrete => ImpactSurface::ConcreteBarrier,
            crate::track::BarrierKind::Armco => ImpactSurface::ArmcoBarrier,
        };
        if surface == ImpactSurface::TecproBarrier && energy_j > 95_000.0 {
            self.race_control_fsm.record_critical_tecpro_hit();
        }

        let (sy, cy) = yaw.sin_cos();
        let g_long = (impact_normal[0] * cy - impact_normal[2] * sy) * g_mag;
        let g_lat = (impact_normal[0] * (-sy) - impact_normal[2] * cy) * g_mag;
        let slot = if impact_speed > 10.0 {
            ModularPartSlot::FrontWingMain
        } else if hit_right {
            ModularPartSlot::FrontWingEndplateR
        } else {
            ModularPartSlot::FrontWingEndplateL
        };
        let cooling_fac = self.track.cooling_density_factor;

        let res = self.structural_damage[car_idx].apply_impact(
            &mut self.crash_impacts[car_idx],
            slot.as_u8() as usize,
            energy_j,
            surface,
            impact_speed,
            0.15,
            cooling_fac,
        );

        let imp = &mut self.crash_impacts[car_idx];
        imp.impact_g_local[0] =
            (imp.impact_g_local[0] + g_lat).clamp(-MAX_IMPACT_G_LOCAL, MAX_IMPACT_G_LOCAL);
        imp.impact_g_local[2] =
            (imp.impact_g_local[2] + g_long).clamp(-MAX_IMPACT_G_LOCAL, MAX_IMPACT_G_LOCAL);
        imp.floor_scrape_intensity = imp
            .floor_scrape_intensity
            .max((impact_speed / 14.0).clamp(0.25, 1.0));

        let mut flags = 0_u8;
        if res.part_detached {
            flags |= DamageEvent::PART_DETACHED;
        }
        if res.caused_puncture {
            flags |= DamageEvent::CAUSED_PUNCTURE;
        }
        if res.triggers_wheel_tether {
            flags |= DamageEvent::TRIGGERS_WHEEL_TETHER;
            self.cars[car_idx].dnf = true;
        }

        let event_id = self.next_damage_event_id;
        self.next_damage_event_id = self.next_damage_event_id.wrapping_add(1).max(1);
        self.crash_damage_events.push(DamageEvent {
            tick: self.tick + 1,
            event_id,
            deflected_hazard_id: NO_HAZARD,
            impact_pos,
            impact_normal,
            car_vel: [vel[0], 0.0, -vel[1]],
            impact_energy_j: energy_j,
            relative_speed_mps: impact_speed,
            tecpro_compression_m: res.tecpro_comp_m,
            sector_id,
            car_id: car_idx as u8,
            other_car_id: NO_CAR,
            team_id,
            slot: slot.as_u8(),
            surface,
            spawn_shard_count: res.shard_count,
            flags,
            _pad: [0; 7],
        });

        if (flags & DamageEvent::PART_DETACHED) != 0 {
            self.spawn_hazard_and_assign_marshal(
                s_pos,
                self.cars[car_idx].projection.lateral_offset,
                impact_pos,
                [inward_n[0] * 1.5, 0.8, -inward_n[1] * 1.5],
                sector_id,
                HazardKind::DetachedWingOrBody,
                team_id,
                slot.as_u8(),
                (impact_speed / 24.0).clamp(0.08, 1.0),
            );
        }
        if impact_speed > 10.0 {
            self.emit_radio_trigger(
                team_id,
                car_idx as u8,
                NO_CAR,
                RadioTriggerKind::PostCrashCheck,
                RadioUrgency::Critical,
                RadioSpeakerHint::RaceEngineer,
                u8::MAX,
                impact_speed,
                energy_j,
                TeamRadioTrigger::FLAG_SAFETY_CRITICAL,
            );
        }
        (res.effective_restitution, res.part_detached)
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_hazard_and_assign_marshal(
        &mut self,
        spline_s: f32,
        lateral_u: f32,
        world_pos: [f32; 3],
        world_vel: [f32; 3],
        sector_id: u16,
        kind: HazardKind,
        origin_team_id: u8,
        origin_slot: u8,
        severity: f32,
    ) {
        let hazard_id = self.next_hazard_id;
        self.next_hazard_id = self.next_hazard_id.wrapping_add(1).max(1);

        let mut assigned_marshal = NO_MARSHAL;
        if let Some(idx) = self
            .crash_marshals
            .as_slice()
            .iter()
            .position(|m| m.sector_id == sector_id)
        {
            assigned_marshal = self.crash_marshals.items[idx].marshal_id;
        } else if self.crash_marshals.len() < MAX_ACTIVE_MARSHALS {
            let m_id = self.crash_marshals.len() as u8;
            let sample = self.track.sample_at_s(spline_s);
            let post_lat = sample.barrier_right + 1.5;
            let post_x = sample.pos[0] + sample.normal[0] * post_lat;
            let post_y = sample.pos[1] + sample.normal[1] * post_lat;
            let action = match kind {
                HazardKind::DetachedWingOrBody => MarshalAction::PickupDebris,
                HazardKind::SharpCarbonField => MarshalAction::SweepCarbon,
                HazardKind::StrandedCar => MarshalAction::EvacuateCar,
            };
            let task = MarshalTask {
                target_hazard_id: hazard_id,
                world_pos: [post_x, sample.elevation, -post_y],
                facing_yaw_rad: sample.tangent[1].atan2(sample.tangent[0]),
                move_speed_mps: 0.0,
                action_progress: 0.0,
                sector_id,
                marshal_id: m_id,
                post_id: (sector_id % 32) as u8,
                state: MarshalState::WaitingSafeGap,
                action,
                carrying_slot: NO_SLOT,
                carrying_team_id: origin_team_id,
            };
            if self.crash_marshals.push(task) {
                assigned_marshal = m_id;
            }
        }

        let hazard = TrackHazard {
            id: hazard_id,
            spline_s,
            lateral_u,
            world_pos,
            world_vel,
            radius_m: if matches!(kind, HazardKind::SharpCarbonField) {
                1.8
            } else {
                0.95
            },
            severity: severity.clamp(0.1, 1.0),
            sector_id,
            kind,
            origin_team_id,
            origin_slot,
            hit_count: 0,
            assigned_marshal_id: assigned_marshal,
            flags: TrackHazard::ON_ASPHALT,
        };
        let _ = self.crash_hazards.push(hazard);
    }

    fn update_crash_hazards_and_marshals(&mut self) {
        let dt = FIXED_DT;
        let num_sectors = (self.track.total_length / 200.0).ceil().max(1.0) as u16;
        step_ballistic_hazards(&mut self.crash_hazards, dt);

        // Evaluate local-sector TrackHazard interactions ("It Affects Others") zero-heap.
        let mut puncture_alerts: [(u8, u8, u8, f32); NUM_CARS] = [(0, 0, 0, 0.0); NUM_CARS];
        let mut puncture_alert_len = 0_usize;
        for i in 0..NUM_CARS {
            if self.cars[i].dnf || self.cars[i].in_pit {
                continue;
            }
            let sample = self.track.sample_at_s(self.cars[i].projection.s);
            let pos_xyz = [
                self.cars[i].vehicle.pos[0],
                sample.elevation,
                -self.cars[i].vehicle.pos[1],
            ];
            let sec_id = (self.cars[i].projection.s / 200.0).floor().max(0.0) as u16;
            let outcome = evaluate_car_hazards(
                self.tick,
                i,
                self.cars[i].team_id as u8,
                pos_xyz,
                self.cars[i].vehicle.vel,
                self.cars[i].vehicle.speed_mps,
                sec_id,
                self.cars[i].projection.s,
                self.cars[i].projection.lateral_offset,
                self.cars[i].vehicle.tyres.wear,
                num_sectors,
                &self.track,
                &mut self.crash_hazards,
                &mut self.structural_damage[i],
                &mut self.crash_impacts[i],
                &mut self.crash_damage_events,
                &mut self.hazard_cooldowns,
                &mut self.rng,
                &mut self.next_damage_event_id,
                &mut self.next_hazard_id,
            );
            if let Some(hit) = outcome {
                if hit.caused_puncture && puncture_alert_len < NUM_CARS {
                    puncture_alerts[puncture_alert_len] = (
                        self.cars[i].team_id as u8,
                        i as u8,
                        if hit.sudden_blowout { 1 } else { 0 },
                        self.cars[i].vehicle.speed_mps,
                    );
                    puncture_alert_len += 1;
                }
            }
        }
        for &(team_id, cid, blowout, spd) in puncture_alerts.iter().take(puncture_alert_len) {
            self.emit_radio_trigger(
                team_id,
                cid,
                cid,
                RadioTriggerKind::PunctureOrBlowoutAlert,
                RadioUrgency::Critical,
                RadioSpeakerHint::Driver,
                u8::MAX,
                blowout as f32,
                spd,
                TeamRadioTrigger::FLAG_SAFETY_CRITICAL,
            );
        }

        // Step Race Control FSM & Marshal FSM
        let leader_done = self
            .cars
            .iter()
            .zip(self.last_step_events.iter())
            .any(|(c, e)| c.position == 1 && e.completed_lap);
        self.race_control_fsm.step_flags(
            dt,
            &self.track,
            &self.crash_hazards,
            self.weather.track_wetness,
            leader_done,
            &mut self.race_control.flags,
            &mut self.race_control.safety_car_active,
            &mut self.race_control.vsc_delta_target_sec,
        );
        let car_s_spd: [(f32, f32, bool); NUM_CARS] = std::array::from_fn(|i| {
            (
                self.cars[i].projection.s,
                self.cars[i].vehicle.speed_mps,
                self.cars[i].dnf,
            )
        });
        self.race_control_fsm.step_marshals(
            dt,
            &self.track,
            &mut self.crash_hazards,
            &mut self.crash_marshals,
            &car_s_spd,
        );
    }

    pub fn snapshot_telemetry(&self) -> TelemetryFrame {
        self.build_telemetry_frame()
    }

    pub fn write_telemetry_into(&self, out: &mut TelemetryFrame) {
        out.tick = self.tick;
        out.race_time_sec = self.race_time_sec;
        out.session_phase = self.session_phase;
        out.difficulty = self.difficulty;
        out.lap_preset = self.lap_preset;
        out.total_laps = self.total_laps;
        out.ambient_temp_c = self.weather.ambient_temp_c;
        out.track_temp_c = self.weather.track_temp_c;
        out.weather_state = self.weather.condition;
        out.weather_radar = self.weather.radar;
        out.weather.weather_condition = self.weather.condition;
        out.weather.track_wetness = self.weather.track_wetness;
        out.weather.rain_intensity = self.weather.rain_intensity;
        out.weather.drying_line_factor = self.weather.drying_line_dryness;
        out.weather.track_temp_c = self.weather.track_temp_c;
        out.weather.ambient_temp_c = self.weather.ambient_temp_c;
        out.weather.forecast_wetness = self.weather.forecast_wetness;
        out.race_control.flags = self.race_control.flags;
        out.race_control.start_lights_lit = self.race_control.start_lights_lit;
        out.race_control.wet_race_declared = self.race_control.wet_race_declared;
        out.race_control.drs_globally_enabled = self.race_control.drs_globally_enabled;
        out.race_control.safety_car_active = self.race_control.safety_car_active;
        out.race_control.vsc_delta_target_sec = self.race_control.vsc_delta_target_sec;
        out.pit_boxes = self.pit_boxes;
        out.crash = CrashTelemetrySnapshot {
            impacts: self.crash_impacts,
            damage_events: self.crash_damage_events,
            repair_events: self.crash_repair_events,
            hazards: self.crash_hazards,
            marshals: self.crash_marshals,
        };
        out.radio_triggers = self.radio_triggers;

        for (dst, c) in out.cars.iter_mut().zip(self.cars.iter()) {
            let sample = self.track.sample_at_s(c.projection.s);
            dst.car_id = c.car_id;
            dst.team_id = c.team_id;
            dst.teammate_car_id = c.teammate_car_id;
            dst.car_number = c.car_number;
            dst.tcam_color = c.tcam_color;
            dst.position = c.position;
            dst.lap = c.lap;
            dst.sector = c.sector;
            dst.s_distance = c.projection.s;
            dst.lateral_offset = c.projection.lateral_offset;
            dst.speed_mps = c.vehicle.speed_mps;
            dst.throttle = c.vehicle.last_action.throttle;
            dst.brake = c.vehicle.last_action.brake;
            dst.steer = c.vehicle.last_action.steer;
            dst.gear = c.vehicle.gear;
            dst.rpm = c.vehicle.rpm;
            dst.drs_available = c.vehicle.drs_available;
            dst.drs_active = c.vehicle.drs_active;
            dst.tyre_compound = c.vehicle.tyres.compound;
            dst.tyre_wear = c.vehicle.tyres.remaining_life();
            dst.tyre_temp_c = c.vehicle.tyres.temp_c;
            dst.tactical_directive = c.tactical_directive;
            dst.effective_style_vec = c.effective_style_vec;
            dst.fuel_kg = c.vehicle.fuel_kg;
            dst.surface_zone = c.projection.surface_zone;
            dst.slip_angle_rad = c.vehicle.slip_angle_rad;
            dst.track_limits_warnings = c.track_limits_warnings;
            dst.penalty_sec = c.penalty_sec;
            dst.gap_to_leader_sec = c.gap_to_leader_sec;
            dst.interval_ahead_sec = c.interval_ahead_sec;
            dst.in_pit = c.in_pit;
            dst.is_teammate_in_pit = c.is_teammate_in_pit;
            dst.blue_flag_active = c.blue_flag_active;
            dst.pit_stops = c.pit_stops;
            dst.damage_flags = c.vehicle.damage_flags;
            dst.dnf = c.dnf;
            dst.world_pos_xyz = [c.vehicle.pos[0], sample.elevation, -c.vehicle.pos[1]];
            dst.world_yaw_rad = wrap_pi(c.vehicle.yaw);
        }
    }

    fn build_telemetry_frame(&self) -> TelemetryFrame {
        let cars: [CarTelemetry; NUM_CARS] = std::array::from_fn(|i| {
            let c = &self.cars[i];
            let sample = self.track.sample_at_s(c.projection.s);
            CarTelemetry {
                car_id: c.car_id,
                team_id: c.team_id,
                teammate_car_id: c.teammate_car_id,
                car_number: c.car_number,
                tcam_color: c.tcam_color,
                position: c.position,
                lap: c.lap,
                sector: c.sector,
                s_distance: c.projection.s,
                lateral_offset: c.projection.lateral_offset,
                speed_mps: c.vehicle.speed_mps,
                throttle: c.vehicle.last_action.throttle,
                brake: c.vehicle.last_action.brake,
                steer: c.vehicle.last_action.steer,
                gear: c.vehicle.gear,
                rpm: c.vehicle.rpm,
                drs_available: c.vehicle.drs_available,
                drs_active: c.vehicle.drs_active,
                tyre_compound: c.vehicle.tyres.compound,
                tyre_wear: c.vehicle.tyres.remaining_life(),
                tyre_temp_c: c.vehicle.tyres.temp_c,
                tactical_directive: c.tactical_directive,
                effective_style_vec: c.effective_style_vec,
                fuel_kg: c.vehicle.fuel_kg,
                surface_zone: c.projection.surface_zone,
                slip_angle_rad: c.vehicle.slip_angle_rad,
                track_limits_warnings: c.track_limits_warnings,
                penalty_sec: c.penalty_sec,
                gap_to_leader_sec: c.gap_to_leader_sec,
                interval_ahead_sec: c.interval_ahead_sec,
                in_pit: c.in_pit,
                is_teammate_in_pit: c.is_teammate_in_pit,
                blue_flag_active: c.blue_flag_active,
                pit_stops: c.pit_stops,
                damage_flags: c.vehicle.damage_flags,
                dnf: c.dnf,
                world_pos_xyz: [c.vehicle.pos[0], sample.elevation, -c.vehicle.pos[1]],
                world_yaw_rad: wrap_pi(c.vehicle.yaw),
            }
        });

        TelemetryFrame {
            tick: self.tick,
            race_time_sec: self.race_time_sec,
            session_phase: self.session_phase,
            difficulty: self.difficulty,
            lap_preset: self.lap_preset,
            total_laps: self.total_laps,
            ambient_temp_c: self.weather.ambient_temp_c,
            track_temp_c: self.weather.track_temp_c,
            weather_state: self.weather.condition,
            weather_radar: self.weather.radar,
            weather: self.weather.to_telemetry(),
            race_control: self.race_control.clone(),
            cars,
            pit_boxes: self.pit_boxes,
            crash: CrashTelemetrySnapshot {
                impacts: self.crash_impacts,
                damage_events: self.crash_damage_events,
                repair_events: self.crash_repair_events,
                hazards: self.crash_hazards,
                marshals: self.crash_marshals,
            },
            radio_triggers: self.radio_triggers,
        }
    }
}
