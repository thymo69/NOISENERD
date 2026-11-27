//! Onset detection with log-magnitude spectral flux.

use rustfft::{FftPlanner, num_complex::Complex};

/// Onset strength per analysis frame.
#[derive(Clone, Debug)]
pub struct OnsetEnvelope {
    pub values: Vec<f32>,
    /// Frames per second.
    pub frame_rate: f32,
    /// Time (s) of frame 0.
    pub time_offset: f32,
}

impl OnsetEnvelope {
    pub fn time_of(&self, frame: f32) -> f32 {
        self.time_offset + frame / self.frame_rate
    }
}

/// One detected hit.
#[derive(Clone, Copy, Debug)]
pub struct Onset {
    /// Seconds from the start of the clip.
    pub time: f32,
    /// Relative strength, 0..1 (1 = strongest hit in the clip).
    pub strength: f32,
}

/// FFT size of about 46 ms, as a power of two.
pub fn fft_size_for(sample_rate: u32) -> usize {
    ((sample_rate as f32 * 0.046) as usize)
        .next_power_of_two()
        .max(256)
}

pub fn spectral_flux(samples: &[f32], sample_rate: u32) -> OnsetEnvelope {
    let n = fft_size_for(sample_rate);
    let hop = n / 4;
    let frame_rate = sample_rate as f32 / hop as f32;
    // A hit makes the biggest flux jump when it is about 3/4 of the way into
    // the Hann window (measured on synthetic hits).
    let time_offset = 0.75 * n as f32 / sample_rate as f32;

    let frames = if samples.len() >= n {
        (samples.len() - n) / hop + 1
    } else {
        0
    };
    let window: Vec<f32> = (0..n)
        .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n as f32).cos())
        .collect();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
    let bins = n / 2 + 1;
    let mut prev = vec![0f32; bins];
    let mut cur = vec![0f32; bins];
    let mut buf = vec![Complex::new(0.0f32, 0.0); n];
    let mut values = Vec::with_capacity(frames);

    for f in 0..frames {
        let start = f * hop;
        for (i, b) in buf.iter_mut().enumerate() {
            *b = Complex::new(samples[start + i] * window[i], 0.0);
        }
        fft.process(&mut buf);
        let mut flux = 0.0;
        for k in 0..bins {
            let m = (1.0 + 100.0 * buf[k].norm()).ln();
            cur[k] = m;
            if f > 0 {
                flux += (m - prev[k]).max(0.0);
            }
        }
        std::mem::swap(&mut prev, &mut cur);
        values.push(flux);
    }
    OnsetEnvelope {
        values,
        frame_rate,
        time_offset,
    }
}

/// Peak-pick the envelope into discrete onsets.
pub fn pick_onsets(env: &OnsetEnvelope) -> Vec<Onset> {
    let v = &env.values;
    let max = v.iter().copied().fold(0.0f32, f32::max);
    if v.len() < 3 || max <= 0.0 {
        return Vec::new();
    }
    let norm: Vec<f32> = v.iter().map(|x| x / max).collect();
    let peak_radius = ((0.03 * env.frame_rate).ceil() as usize).max(1);
    let mean_radius = ((0.25 * env.frame_rate) as usize).max(peak_radius + 1);
    let min_gap = 0.03 * env.frame_rate;
    let delta = 0.06;

    let mut prefix = Vec::with_capacity(norm.len() + 1);
    prefix.push(0.0f64);
    for x in &norm {
        prefix.push(prefix.last().unwrap() + *x as f64);
    }
    let local_mean = |i: usize| {
        let a = i.saturating_sub(mean_radius);
        let b = (i + mean_radius + 1).min(norm.len());
        ((prefix[b] - prefix[a]) / (b - a) as f64) as f32
    };

    let mut out = Vec::new();
    let mut last = f32::NEG_INFINITY;
    for i in 1..norm.len() - 1 {
        let x = norm[i];
        let lo = i.saturating_sub(peak_radius);
        let hi = (i + peak_radius + 1).min(norm.len());
        let is_peak = norm[lo..i].iter().all(|&y| y < x) && norm[i + 1..hi].iter().all(|&y| y <= x);
        if !is_peak || x <= local_mean(i) + delta || (i as f32 - last) < min_gap {
            continue;
        }
        // Parabolic interpolation for sub-frame timing.
        let (a, b, c) = (norm[i - 1], x, norm[i + 1]);
        let denom = a - 2.0 * b + c;
        let off = if denom.abs() > 1e-9 {
            (0.5 * (a - c) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        out.push(Onset {
            time: env.time_of(i as f32 + off),
            strength: x,
        });
        last = i as f32;
    }
    out
}
