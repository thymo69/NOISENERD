//! Song key: pitch-class profile of the harmony (and the bass line),
//! matched against the Krumhansl-Kessler key profiles.

use rustfft::{FftPlanner, num_complex::Complex};

use super::bass::{BassLine, decimate};
use crate::audio::AudioClip;

const KEY_NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const MAJOR: [f32; 12] = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR: [f32; 12] = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
const FFT: usize = 4096;
const LOW_HZ: f32 = 80.0;
const HIGH_HZ: f32 = 2500.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Key {
    /// Pitch class of the tonic, 0 = C.
    pub tonic: u8,
    pub minor: bool,
}

impl Key {
    pub fn name(&self) -> String {
        format!("{} {}", KEY_NAMES[self.tonic as usize % 12], if self.minor { "minor" } else { "major" })
    }
}

#[derive(Clone, Debug)]
pub struct KeyEstimate {
    pub key: Key,
    /// Correlation with the key profile (-1..1).
    pub score: f32,
    pub runner_up: Key,
    pub runner_up_score: f32,
    /// Pitch-class weights used, sum 1, 0 = C.
    pub chroma: [f32; 12],
}

impl KeyEstimate {
    pub fn name(&self) -> String {
        self.key.name()
    }
    /// True when the second key is almost as likely (often the relative key).
    pub fn is_close(&self) -> bool {
        self.score - self.runner_up_score < 0.05
    }
}

/// Pitch-class profile of a clip (spectral peaks from 80 Hz to 2.5 kHz,
/// tuned to the clip's own tuning). Sum 1, or all zero for silence.
pub fn chroma(clip: &AudioClip) -> [f32; 12] {
    let (x, rate) = decimate(&clip.samples, clip.sample_rate, 11025);
    let mut out = [0f32; 12];
    if x.len() < FFT {
        return out;
    }
    let hop = FFT / 2;
    let hz = rate as f32 / FFT as f32;
    let k0 = (LOW_HZ / hz).ceil() as usize;
    let k1 = ((HIGH_HZ / hz) as usize).min(FFT / 2 - 1);
    let window: Vec<f32> = (0..FFT).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / FFT as f32).cos()).collect();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(FFT);
    let mut buf = vec![Complex::new(0.0f32, 0.0); FFT];
    // (frame, pitch in MIDI, weight)
    let mut peaks: Vec<(usize, f32, f32)> = Vec::new();
    let mut frame_energy = Vec::new();
    for (f, start) in (0..=x.len() - FFT).step_by(hop).enumerate() {
        for (i, b) in buf.iter_mut().enumerate() {
            *b = Complex::new(x[start + i] * window[i], 0.0);
        }
        fft.process(&mut buf);
        let mag: Vec<f32> = buf[..=k1 + 1].iter().map(|c| c.norm()).collect();
        let floor = {
            let mut v = mag[k0..=k1].to_vec();
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        };
        let mut e = 0.0;
        for k in k0..=k1 {
            let m = mag[k];
            if m > mag[k - 1] && m >= mag[k + 1] && m > 2.0 * floor {
                let (a, b, c) = ((mag[k - 1] + 1e-9).ln(), (m + 1e-9).ln(), (mag[k + 1] + 1e-9).ln());
                let den = a - 2.0 * b + c;
                let shift = if den.abs() > 1e-9 { (0.5 * (a - c) / den).clamp(-0.5, 0.5) } else { 0.0 };
                let freq = (k as f32 + shift) * hz;
                let w = m - floor;
                peaks.push((f, 69.0 + 12.0 * (freq / 440.0).log2(), w));
                e += w;
            }
        }
        frame_energy.push(e);
    }
    if peaks.is_empty() {
        return out;
    }
    // Tuning: weighted circular mean of the offset from the nearest semitone.
    let (mut s, mut c) = (0.0f32, 0.0f32);
    for &(_, p, w) in &peaks {
        let a = std::f32::consts::TAU * p;
        s += w * a.sin();
        c += w * a.cos();
    }
    let tuning = s.atan2(c) / std::f32::consts::TAU;
    // Each frame counts by its loudness, compressed so loud parts do not
    // drown the rest.
    for &(f, p, w) in &peaks {
        let e = frame_energy[f].max(1e-9);
        let pc = ((p - tuning).round() as i32).rem_euclid(12) as usize;
        out[pc] += w / e * e.sqrt();
    }
    normalise(&mut out);
    out
}

fn normalise(v: &mut [f32; 12]) {
    let sum: f32 = v.iter().sum();
    if sum > 0.0 {
        v.iter_mut().for_each(|x| *x /= sum);
    }
}

/// Pitch-class weights of a bass line (duration times velocity). Sum 1.
pub fn bass_chroma(bass: &BassLine) -> [f32; 12] {
    let mut out = [0f32; 12];
    for n in &bass.notes {
        out[n.midi as usize % 12] += (n.end - n.start) * n.velocity as f32;
    }
    normalise(&mut out);
    out
}

fn correlation(a: &[f32; 12], b: impl Fn(usize) -> f32) -> f32 {
    let ma = a.iter().sum::<f32>() / 12.0;
    let mb = (0..12).map(&b).sum::<f32>() / 12.0;
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for i in 0..12 {
        let (x, y) = (a[i] - ma, b(i) - mb);
        num += x * y;
        da += x * x;
        db += y * y;
    }
    num / (da * db).sqrt().max(1e-12)
}

/// Best key for a pitch-class profile.
pub fn key_from_chroma(chroma: &[f32; 12]) -> Option<KeyEstimate> {
    if chroma.iter().sum::<f32>() <= 0.0 {
        return None;
    }
    let mut scores: Vec<(Key, f32)> = Vec::with_capacity(24);
    for tonic in 0..12u8 {
        for minor in [false, true] {
            let prof = if minor { &MINOR } else { &MAJOR };
            let r = correlation(chroma, |pc| prof[(pc + 12 - tonic as usize) % 12]);
            scores.push((Key { tonic, minor }, r));
        }
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    Some(KeyEstimate {
        key: scores[0].0,
        score: scores[0].1,
        runner_up: scores[1].0,
        runner_up_score: scores[1].1,
        chroma: *chroma,
    })
}

/// Key of a song from its harmony (`clip`: the full mix, or better the
/// stems without drums) and its bass line.
pub fn estimate_key(clip: &AudioClip, bass: Option<&BassLine>) -> Option<KeyEstimate> {
    let mut ch = chroma(clip);
    if let Some(b) = bass {
        let bc = bass_chroma(b);
        for i in 0..12 {
            ch[i] += 0.5 * bc[i];
        }
        normalise(&mut ch);
    }
    key_from_chroma(&ch)
}
