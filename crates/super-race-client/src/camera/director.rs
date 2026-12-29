#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CameraMode {
    #[default]
    Broadcast,
    ThirdPersonWide,
    ThirdPersonMid,
    FirstPersonCockpit,
}

impl CameraMode {
    pub fn cycle_next(self) -> Self {
        match self {
            Self::Broadcast => Self::ThirdPersonWide,
            Self::ThirdPersonWide => Self::ThirdPersonMid,
            Self::ThirdPersonMid => Self::FirstPersonCockpit,
            Self::FirstPersonCockpit => Self::Broadcast,
        }
    }

    pub fn locale_key(self) -> &'static str {
        match self {
            Self::Broadcast => "camera.mode_broadcast",
            Self::ThirdPersonWide => "camera.mode_third_wide",
            Self::ThirdPersonMid => "camera.mode_third_mid",
            Self::FirstPersonCockpit => "camera.mode_first_cockpit",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BroadcastSubMode {
    #[default]
    TracksidePan,
    Helicopter,
    OnboardTCam,
    NoseCam,
}

impl BroadcastSubMode {
    pub fn locale_key(self) -> &'static str {
        match self {
            Self::TracksidePan => "camera.sub_trackside",
            Self::Helicopter => "camera.sub_helicopter",
            Self::OnboardTCam => "camera.sub_tcam",
            Self::NoseCam => "camera.sub_nose",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectorCommand {
    pub target_car_id: usize,
    pub sub_mode: BroadcastSubMode,
    pub hard_cut: bool,
}

impl Default for DirectorCommand {
    fn default() -> Self {
        Self {
            target_car_id: 0,
            sub_mode: BroadcastSubMode::TracksidePan,
            hard_cut: false,
        }
    }
}

/// Deterministic stub replaced directly by the predictive lookahead ML TV Director in Sprint 5.
#[derive(Debug, Default)]
pub struct HeuristicDirectorStub {
    last_switch_time: f64,
    current_cmd: DirectorCommand,
}

impl HeuristicDirectorStub {
    pub fn evaluate(&mut self, frame: &sim_core::TelemetryFrame) -> DirectorCommand {
        let now = frame.race_time_sec;
        // Minimum dwell of 4.0 s to avoid camera whiplash.
        if now - self.last_switch_time < 4.0 {
            return DirectorCommand {
                hard_cut: false,
                ..self.current_cmd
            };
        }

        let prev_car = self.current_cmd.target_car_id;
        let prev_sub = self.current_cmd.sub_mode;

        // Prioritize recent damage events, otherwise follow closest battle or P1.
        let mut target = prev_car;
        let mut sub = prev_sub;

        if let Some(ev) = frame.crash.damage_events.as_slice().first() {
            target = (ev.car_id as usize).min(sim_core::NUM_CARS - 1);
            sub = BroadcastSubMode::TracksidePan;
        } else {
            let best_battle = frame
                .cars
                .iter()
                .filter(|c| !c.dnf && c.position > 1 && c.interval_ahead_sec > 0.0)
                .min_by(|a, b| a.interval_ahead_sec.total_cmp(&b.interval_ahead_sec));
            if let Some(c) = best_battle {
                if c.interval_ahead_sec < 1.2 {
                    target = c.car_id;
                    sub = if c.drs_active {
                        BroadcastSubMode::OnboardTCam
                    } else {
                        BroadcastSubMode::TracksidePan
                    };
                }
            } else {
                // Rotate gently across sub-modes following P1.
                if let Some(p1) = frame.cars.iter().find(|c| c.position == 1) {
                    target = p1.car_id;
                }
                sub = match prev_sub {
                    BroadcastSubMode::TracksidePan => BroadcastSubMode::Helicopter,
                    BroadcastSubMode::Helicopter => BroadcastSubMode::OnboardTCam,
                    BroadcastSubMode::OnboardTCam => BroadcastSubMode::NoseCam,
                    BroadcastSubMode::NoseCam => BroadcastSubMode::TracksidePan,
                };
            }
        }

        let changed = target != prev_car || sub != prev_sub;
        if changed {
            self.last_switch_time = now;
        }
        let hard_cut = target != prev_car
            || matches!(
                prev_sub,
                BroadcastSubMode::TracksidePan | BroadcastSubMode::Helicopter
            )
            || matches!(
                sub,
                BroadcastSubMode::TracksidePan | BroadcastSubMode::Helicopter
            );
        self.current_cmd = DirectorCommand {
            target_car_id: target,
            sub_mode: sub,
            hard_cut,
        };
        self.current_cmd
    }
}
