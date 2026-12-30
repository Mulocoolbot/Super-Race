use serde::{Deserialize, Serialize};

use crate::telemetry::crash::{FixedBuf, NO_CAR};

pub const MAX_RADIO_TRIGGERS_PER_TICK: usize = 8;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum RadioTriggerKind {
    #[default]
    BoxThisLap = 0,
    RainCrossoverCall = 1,
    TeamOrderSwap = 2,
    TeamOrderHold = 3,
    TeamOrderSlipstreamTow = 4,
    AntiDoubleStackSplit = 5,
    PlayerDirectiveAck = 6,
    WoundedCarReport = 7,
    PunctureOrBlowoutAlert = 8,
    HazardDebrisWarning = 9,
    PostCrashCheck = 10,
    UndercutOrOvercutPush = 11,
    FinalLapsDefense = 12,
    CheckeredFlagCelebration = 13,
}

impl RadioTriggerKind {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn locale_key(self) -> &'static str {
        match self {
            Self::BoxThisLap => "radio.box_this_lap",
            Self::RainCrossoverCall => "radio.rain_crossover",
            Self::TeamOrderSwap => "radio.team_order_swap",
            Self::TeamOrderHold => "radio.team_order_hold",
            Self::TeamOrderSlipstreamTow => "radio.team_order_tow",
            Self::AntiDoubleStackSplit => "radio.anti_double_stack",
            Self::PlayerDirectiveAck => "radio.directive_ack",
            Self::WoundedCarReport => "radio.wounded_car",
            Self::PunctureOrBlowoutAlert => "radio.puncture_alert",
            Self::HazardDebrisWarning => "radio.hazard_debris",
            Self::PostCrashCheck => "radio.post_crash_check",
            Self::UndercutOrOvercutPush => "radio.undercut_push",
            Self::FinalLapsDefense => "radio.final_laps_defense",
            Self::CheckeredFlagCelebration => "radio.checkered_celebration",
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum RadioUrgency {
    #[default]
    Low = 0,
    Medium = 1,
    High = 2,
    Critical = 3,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum RadioSpeakerHint {
    #[default]
    RaceEngineer = 0,
    Driver = 1,
    ChiefStrategist = 2,
}

/// Zero-heap team radio event contract (`40 B`, align 8) filtered by `player_team_id` on client.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TeamRadioTrigger {
    pub tick: u64,
    pub trigger_id: u32,
    pub value_a: f32,
    pub value_b: f32,
    pub lap: u16,
    pub sector_id: u16,
    pub team_id: u8,
    pub car_id: u8,
    pub subject_car_id: u8,
    pub kind: RadioTriggerKind,
    pub urgency: RadioUrgency,
    pub speaker_hint: RadioSpeakerHint,
    pub target_compound: u8,
    pub radio_flags: u8,
    pub _pad: [u8; 8],
}

impl TeamRadioTrigger {
    pub const FLAG_REQUIRES_ACK: u8 = 1 << 0;
    pub const FLAG_PLAYER_TEAM_PRIORITY: u8 = 1 << 1;
    pub const FLAG_SAFETY_CRITICAL: u8 = 1 << 2;
    pub const FLAG_WET_CALL: u8 = 1 << 3;
}

impl Default for TeamRadioTrigger {
    fn default() -> Self {
        Self {
            tick: 0,
            trigger_id: 0,
            value_a: 0.0,
            value_b: 0.0,
            lap: 1,
            sector_id: 0,
            team_id: 0,
            car_id: NO_CAR,
            subject_car_id: NO_CAR,
            kind: RadioTriggerKind::BoxThisLap,
            urgency: RadioUrgency::Low,
            speaker_hint: RadioSpeakerHint::RaceEngineer,
            target_compound: u8::MAX,
            radio_flags: 0,
            _pad: [0; 8],
        }
    }
}

pub type RadioTriggerBuffer = FixedBuf<TeamRadioTrigger, MAX_RADIO_TRIGGERS_PER_TICK>;

const _: () = {
    assert!(std::mem::size_of::<TeamRadioTrigger>() == 40);
    assert!(std::mem::size_of::<RadioTriggerBuffer>() == 328);
};
