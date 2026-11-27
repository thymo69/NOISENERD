//! Global tempo and beat phase from the onset envelope.

use super::onset::OnsetEnvelope;

pub const MIN_BPM: f32 = 55.0;
pub const MAX_BPM: f32 = 215.0;

#[derive(Clone, Debug)]
pub struct TempoEstimate {
    pub bpm: f32,
    /// Seconds per beat.
    pub beat_period: f32,
    /// Time (s) of the first beat of the grid, in 0..beat_period.
    pub first_beat: f32,
    /// 0..1, how clearly one tempo stands out.
    pub confidence: f32,
}

impl TempoEstimate {
    /// Beat times from the first beat up to `duration` seconds.
    pub fn beats_until(&self, duration: f32) -> Vec<f32> {
        let mut out = Vec::new();
        let mut t = self.first_beat;
        while t < duration {
            out.push(t);
            t += self.beat_period;
        }
        out
    }
}

fn lerp_at(x: &[f32], pos: f32) -> f32 {
    if pos < 0.0 {
        return 0.0;
    }
    let i = pos as usize;
    if i + 1 >= x.len() {
        return x.last().copied().unwrap_or(0.0);
    }
    let f = pos - i as f32;
    x[i] * (1.0 - f) + x[i + 1] * f
}

/// Remove the slow-moving part of the envelope, keep the positive spikes.
fn detrend(v: &[f32], radius: usize) -> Vec<f32> {
    let mut prefix = Vec::with_capacity(v.len() + 1);
    prefix.push(0.0f64);
    for x in v {
        prefix.push(prefix.last().unwrap() + *x as f64);
    }
    let pos: Vec<f32> = (0..v.len())
        .map(|i| {
            let a = i.saturating_sub(radius);
            let b = (i + radius + 1).min(v.len());
            let mean = ((prefix[b] - prefix[a]) / (b - a) as f64) as f32;
            (v[i] - mean).max(0.0)
        })
        .collect();
    let mean = pos.iter().sum::<f32>() / pos.len().max(1) as f32;
    pos.iter().map(|x| x - mean).collect()
}

pub fn estimate_tempo(env: &OnsetEnvelope) -> Option<TempoEstimate> {
    let fr = env.frame_rate;
    let n = env.values.len();
    if (n as f32) < fr * 3.0 {
        return None;
    }
    let x = detrend(&env.values, (fr * 0.5) as usize);

    // Autocorrelation up to four beats at the slowest tempo.
    let lag_max = ((60.0 / MIN_BPM * fr * 4.0).ceil() as usize).min(n - 1);
    let mut ac = vec![0f32; lag_max + 1];
    for (l, slot) in ac.iter_mut().enumerate() {
        let s: f32 = x[..n - l].iter().zip(&x[l..]).map(|(a, b)| a * b).sum();
        *slot = s / (n - l) as f32;
    }
    if ac[0] <= 0.0 {
        return None;
    }
    let ac0 = ac[0];
    ac.iter_mut().for_each(|a| *a /= ac0);

    // Coarse search, 0.1 BPM steps, with a mild preference for ~120 BPM.
    let mut coarse = Vec::new();
    let mut bpm = MIN_BPM;
    while bpm <= MAX_BPM {
        let p = 60.0 * fr / bpm;
        let s = lerp_at(&ac, p) + 0.5 * lerp_at(&ac, 2.0 * p) + 0.25 * lerp_at(&ac, 4.0 * p);
        let prior = (-0.5 * (bpm / 120.0).log2().powi(2)).exp();
        coarse.push((bpm, s * prior));
        bpm += 0.1;
    }
    let (best_bpm, best_score) = coarse
        .iter()
        .copied()
        .fold((0.0, f32::NEG_INFINITY), |acc, c| if c.1 > acc.1 { c } else { acc });
    if best_score <= 0.0 {
        return None;
    }
    let mut scores: Vec<f32> = coarse.iter().map(|c| c.1).collect();
    scores.sort_by(f32::total_cmp);
    let median = scores[scores.len() / 2].max(0.0);
    let confidence = (1.0 - median / best_score).clamp(0.0, 1.0);

    // Fine search: tempo and phase that line up best with the onsets.
    let mut best = (best_bpm, 0.0f32, f32::NEG_INFINITY);
    let mut bpm = best_bpm - 1.0;
    while bpm <= best_bpm + 1.0 {
        let p = 60.0 * fr / bpm;
        let beats = ((n as f32) / p).floor().max(1.0) as usize;
        let mut phase = 0.0;
        while phase < p {
            let mut s = 0.0;
            for k in 0..beats {
                s += lerp_at(&x, phase + k as f32 * p);
            }
            s /= beats as f32;
            if s > best.2 {
                best = (bpm, phase, s);
            }
            phase += 0.5;
        }
        bpm += 0.01;
    }
    // Note: double / half time is musically ambiguous (16th hats at 75 BPM
    // sound like 8th hats at 150). The GUI has x2 and /2 buttons for this.
    let (bpm, phase, _) = best;
    let beat_period = 60.0 / bpm;
    let first_beat = env.time_of(phase).rem_euclid(beat_period);
    Some(TempoEstimate {
        bpm,
        beat_period,
        first_beat,
        confidence,
    })
}
