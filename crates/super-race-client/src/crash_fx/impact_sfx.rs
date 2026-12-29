use std::sync::Arc;
use std::time::Duration;

use bevy::audio::{AddAudioSource, Decodable, Source, Volume};
use bevy::prelude::*;

use crate::settings::UserSettingsResource;

#[derive(Event, Debug, Clone, Copy)]
pub struct ImpactSfxTrigger {
    pub energy_j: f32,
    pub scrape_intensity: f32,
}

#[derive(Asset, TypePath, Clone)]
pub struct ThreeLayerImpactAudio {
    samples: Arc<[f32]>,
    sample_rate: u32,
}

impl ThreeLayerImpactAudio {
    /// Synthesizes a 3-layer impact waveform (`carbon thud + brittle shatter + floor scrape`).
    pub fn synthesize(energy_j: f32, scrape: f32) -> Self {
        let sample_rate = 22_050_u32;
        let len = (sample_rate as f32 * 0.42) as usize;
        let intensity = (energy_j / 220_000.0).clamp(0.15, 1.0);
        let mut out = Vec::with_capacity(len);
        let mut seed: u32 = 0x9E37_79B9;
        let mut next_noise = || -> f32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) as f32 / 32768.0) - 1.0
        };

        for i in 0..len {
            let t = i as f32 / sample_rate as f32;
            // Layer 1: carbon thud (low-frequency damped impulse)
            let thud = (t * 88.0 * std::f32::consts::TAU).sin() * (-t * 18.0).exp() * 0.55;
            // Layer 2: brittle carbon shatter (high-frequency crackle bursts)
            let crackle_env = (-t * 9.5).exp() * (0.5 + 0.5 * (t * 42.0).sin().abs());
            let shatter = next_noise() * crackle_env * 0.28;
            // Layer 3: floor scrape (sustained filtered hiss)
            let floor_scrape = next_noise() * (-t * 4.2).exp() * scrape.clamp(0.0, 1.0) * 0.22;
            out.push(((thud + shatter + floor_scrape) * intensity).clamp(-0.95, 0.95));
        }

        Self {
            samples: Arc::from(out),
            sample_rate,
        }
    }
}

pub struct ImpactAudioDecoder {
    samples: Arc<[f32]>,
    idx: usize,
    sample_rate: u32,
}

impl Iterator for ImpactAudioDecoder {
    type Item = f32;

    fn next(&mut self) -> Option<Self::Item> {
        let v = self.samples.get(self.idx).copied();
        if v.is_some() {
            self.idx += 1;
        }
        v
    }
}

impl Source for ImpactAudioDecoder {
    fn current_frame_len(&self) -> Option<usize> {
        Some(self.samples.len().saturating_sub(self.idx))
    }

    fn channels(&self) -> u16 {
        1
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn total_duration(&self) -> Option<Duration> {
        Some(Duration::from_secs_f32(
            self.samples.len() as f32 / self.sample_rate as f32,
        ))
    }
}

impl Decodable for ThreeLayerImpactAudio {
    type DecoderItem = f32;
    type Decoder = ImpactAudioDecoder;

    fn decoder(&self) -> Self::Decoder {
        ImpactAudioDecoder {
            samples: self.samples.clone(),
            idx: 0,
            sample_rate: self.sample_rate,
        }
    }
}

pub fn register_impact_audio(app: &mut App) {
    app.add_audio_source::<ThreeLayerImpactAudio>();
}

pub fn play_impact_sfx_system(
    mut events: EventReader<ImpactSfxTrigger>,
    settings: Res<UserSettingsResource>,
    mut audio_assets: ResMut<Assets<ThreeLayerImpactAudio>>,
    mut commands: Commands,
) {
    let gain = settings.settings.effective_sfx_gain();
    for ev in events.read() {
        if gain <= 0.001 {
            continue;
        }
        let clip = ThreeLayerImpactAudio::synthesize(ev.energy_j, ev.scrape_intensity);
        let handle = audio_assets.add(clip);
        commands.spawn((
            AudioPlayer(handle),
            PlaybackSettings::DESPAWN.with_volume(Volume::new(gain)),
        ));
    }
}
