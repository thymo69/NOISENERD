//! Synthetic drum kit for tests. Hats and snares use high-passed noise, so
//! they sound closer to real drums than plain white noise.
#![allow(dead_code)]

use noisenerd::audio::AudioClip;

pub const SR: u32 = 44_100;

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Inst {
    Kick,
    Snare,
    Hat,
    OpenHat,
}

pub fn add(buf: &mut [f32], t: f32, inst: Inst, amp: f32, rng: &mut Rng) {
    let start = (t * SR as f32) as usize;
    let (len_s, decay) = match inst {
        Inst::Kick => (0.25, 18.0),
        Inst::Snare => (0.2, 22.0),
        Inst::Hat => (0.06, 90.0),
        Inst::OpenHat => (0.4, 8.0),
    };
    let len = (len_s * SR as f32) as usize;
    let (mut x1, mut x2) = (0.0f32, 0.0f32);
    for i in 0..len {
        let Some(s) = buf.get_mut(start + i) else { break };
        let tt = i as f32 / SR as f32;
        let env = (-decay * tt).exp();
        let n = rng.next();
        let hp1 = n - x1; // first difference: high-pass
        let hp2 = hp1 - x2; // second difference: steeper high-pass
        x1 = n;
        x2 = hp1;
        let v = match inst {
            Inst::Kick => (std::f32::consts::TAU * (50.0 + 80.0 * (-30.0 * tt).exp()) * tt).sin(),
            Inst::Snare => 0.5 * (std::f32::consts::TAU * 185.0 * tt).sin() * (-30.0 * tt).exp() + 0.45 * hp1,
            Inst::Hat | Inst::OpenHat => 0.3 * hp2,
        };
        *s += amp * env * v;
    }
}

/// Render `bars` bars of a one-bar pattern of (step 0..15, instrument, amp).
/// `swing16` is the 16th swing ratio (0.5 = straight). The audio starts at
/// beat `start_beat` of the first bar, after 0.15 s of silence.
pub fn render(bpm: f32, bars: usize, swing16: f32, start_beat: usize, pattern: &[(usize, Inst, f32)]) -> AudioClip {
    let beat = 60.0 / bpm;
    let lead = 0.15;
    let total_beats = bars * 4 - start_beat;
    let mut buf = vec![0f32; ((lead + (total_beats as f32 + 1.0) * beat) * SR as f32) as usize];
    let mut rng = Rng(11);
    let pos = [0.0, swing16 * 0.5, 0.5, 0.5 + swing16 * 0.5];
    for bar in 0..bars {
        for &(step, inst, amp) in pattern {
            let beat_in_song = (bar * 4 + step / 4) as isize - start_beat as isize;
            if beat_in_song < 0 {
                continue;
            }
            let t = lead + (beat_in_song as f32 + pos[step % 4]) * beat;
            add(&mut buf, t, inst, amp, &mut rng);
        }
    }
    AudioClip {
        name: "synthetic".into(),
        samples: buf,
        sample_rate: SR,
        source_channels: 1,
    }
}

/// Add a bass note: saw-like tone (6 harmonics), 5 ms attack, slow decay,
/// 10 ms release at the end.
pub fn add_bass(buf: &mut [f32], t: f32, dur: f32, midi: u8, amp: f32) {
    let f = 440.0 * 2f32.powf((midi as f32 - 69.0) / 12.0);
    let start = (t * SR as f32) as usize;
    let len = ((dur + 0.01) * SR as f32) as usize;
    for i in 0..len {
        let Some(s) = buf.get_mut(start + i) else { break };
        let tt = i as f32 / SR as f32;
        let env = (tt / 0.005).min(1.0) * (-1.5 * tt).exp() * ((dur + 0.01 - tt) / 0.01).clamp(0.0, 1.0);
        let mut v = 0.0;
        for k in 1..=6 {
            v += (std::f32::consts::TAU * f * k as f32 * tt).sin() / k as f32;
        }
        *s += amp * env * v * 0.5;
    }
}

/// Render a bass line in the same timing as `render` (start_beat 0):
/// (step 0..15, length in steps, MIDI note, amp) repeated for `bars` bars.
/// `bar_notes(bar)` gives the notes of each bar.
pub fn render_bass(bpm: f32, swing16: f32, len: usize, bars: usize, bar_notes: impl Fn(usize) -> Vec<(usize, usize, u8, f32)>) -> Vec<f32> {
    let beat = 60.0 / bpm;
    let pos = [0.0, swing16 * 0.5, 0.5, 0.5 + swing16 * 0.5];
    let at = |bar: usize, step: usize| 0.15 + ((bar * 4 + step / 4) as f32 + pos[step % 4]) * beat;
    let mut buf = vec![0f32; len];
    for bar in 0..bars {
        for (step, steps, midi, amp) in bar_notes(bar) {
            let t0 = at(bar, step);
            let end = step + steps;
            let t1 = at(bar + end / 16, end % 16);
            add_bass(&mut buf, t0, (t1 - t0) * 0.9, midi, amp);
        }
    }
    buf
}

/// Add a chord (MIDI notes, 4 harmonics each) from `t` for `dur` seconds.
pub fn add_chord(buf: &mut [f32], t: f32, dur: f32, notes: &[u8], amp: f32) {
    let start = (t * SR as f32) as usize;
    let len = (dur * SR as f32) as usize;
    for &m in notes {
        let f = 440.0 * 2f32.powf((m as f32 - 69.0) / 12.0);
        for i in 0..len {
            let Some(s) = buf.get_mut(start + i) else { break };
            let tt = i as f32 / SR as f32;
            let env = (tt / 0.01).min(1.0) * ((dur - tt) / 0.02).clamp(0.0, 1.0);
            let mut v = 0.0;
            for k in 1..=4 {
                v += (std::f32::consts::TAU * f * k as f32 * tt).sin() / (k * k) as f32;
            }
            *s += amp * env * v;
        }
    }
}
