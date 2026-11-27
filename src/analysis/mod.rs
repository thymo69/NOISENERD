//! Music analysis: onsets, tempo, swing, NerdSEQ groove values, drums,
//! bass line, melody and key.

pub mod bass;
pub mod drums;
pub mod key;
pub mod melody;
pub mod groove;
pub mod onset;
pub mod swing;
pub mod tempo;

use crate::audio::AudioClip;
pub use bass::{BassCell, BassGrid, BassLine, BassNote, BassPattern};
pub use drums::{DrumPattern, DrumTranscription, Lane};
pub use key::{Key, KeyEstimate};
pub use melody::{Melody, MelodyCell, MelodyGrid, MelodyNote, MelodyPattern};
pub use groove::{Groove, nerdseq_groove};
pub use onset::{Onset, OnsetEnvelope};
pub use swing::{SwingEstimate, SwingGrid};
pub use tempo::TempoEstimate;

/// Full rhythm analysis of one clip.
#[derive(Clone, Debug)]
pub struct Analysis {
    pub duration: f32,
    pub onsets: Vec<Onset>,
    pub tempo: Option<TempoEstimate>,
    pub swing: Option<SwingEstimate>,
    pub drums: Option<DrumTranscription>,
    features: drums::BandFeatures,
}

pub fn analyze(clip: &AudioClip) -> Analysis {
    let env = onset::spectral_flux(&clip.samples, clip.sample_rate);
    let onsets = onset::pick_onsets(&env);
    let tempo = tempo::estimate_tempo(&env);
    let swing = tempo.as_ref().and_then(|t| swing::estimate_swing(&onsets, t));
    let features = drums::band_features(&clip.samples, clip.sample_rate);
    let mut a = Analysis {
        duration: clip.duration(),
        onsets,
        tempo,
        swing,
        drums: None,
        features,
    };
    // Kick and snare usually sit on the beats. If they sit on the half-beats,
    // the grid locked to the off-beats (for example to 8th-note hats).
    let off = a
        .tempo
        .as_ref()
        .is_some_and(|t| drums::beat_vs_offbeat(&a.features, t, a.duration) < 0.0);
    if off {
        a.shift_half_beat(); // also redoes swing and drums
    } else {
        a.redo_drums(None);
    }
    a
}

impl Analysis {
    fn redo_drums(&mut self, bar_offset: Option<usize>) {
        self.drums = self.tempo.as_ref().map(|t| {
            drums::transcribe(&self.features, &self.onsets, t, self.swing.as_ref(), bar_offset)
        });
    }

    /// Fix a tempo octave error: `factor` 2.0 doubles the tempo, 0.5 halves it.
    /// Swing and drums are measured again against the new beat grid.
    pub fn scale_tempo(&mut self, factor: f32) {
        if let Some(t) = &mut self.tempo {
            t.bpm *= factor;
            t.beat_period /= factor;
            self.swing = swing::estimate_swing(&self.onsets, t);
            self.redo_drums(None);
        }
    }

    /// Move the beat grid by half a beat (when it locked to the off-beats).
    pub fn shift_half_beat(&mut self) {
        if let Some(t) = &mut self.tempo {
            t.first_beat += t.beat_period * 0.5;
            if t.first_beat >= t.beat_period {
                t.first_beat -= t.beat_period;
            }
            self.swing = swing::estimate_swing(&self.onsets, t);
            self.redo_drums(None);
        }
    }

    /// Start bars one beat later (when beat 1 of the bar is wrong).
    pub fn shift_bar_start(&mut self) {
        let next = self.drums.as_ref().map(|d| (d.bar_offset + 1) % 4);
        self.redo_drums(next);
    }
}
