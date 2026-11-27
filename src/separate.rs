//! Source separation with HTDemucs (Meta, MIT licence), run in pure Rust
//! with tract. The ONNX file holds the network only; the STFT, iSTFT and
//! the overlap-add of segments are done here, the same way Demucs does them.
//!
//! Model file: `htdemucs.onnx`, made by `tools/export_htdemucs.py`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use anyhow::{Context, Result, anyhow, bail};
use rustfft::{Fft, FftPlanner, num_complex::Complex};
use tract_onnx::prelude::*;

use crate::audio::AudioClip;

pub const MODEL_RATE: u32 = 44_100;
pub const NFFT: usize = 4096;
pub const HOP: usize = 1024;
pub const BINS: usize = NFFT / 2; // the model drops the top bin
pub const SOURCES: [&str; 4] = ["drums", "bass", "other", "vocals"];
/// Training segment of HTDemucs: 7.8 s at 44.1 kHz.
pub const SEGMENT: usize = 343_980;
const OVERLAP: f32 = 0.25;

pub const MODEL_FILE: &str = "htdemucs.onnx";

/// Where the app looks for the model: next to the exe, in `models\`, and
/// one level up (for `bin\noisenerd.exe` with `models\` beside `bin\`).
pub fn find_model() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let mut candidates = vec![dir.join(MODEL_FILE), dir.join("models").join(MODEL_FILE)];
    if let Some(up) = dir.parent() {
        candidates.push(up.join("models").join(MODEL_FILE));
    }
    candidates.push(PathBuf::from("models").join(MODEL_FILE));
    candidates.into_iter().find(|p| p.is_file())
}

/// Shared progress (0..=1000) and cancel flag for a running separation.
#[derive(Clone, Default)]
pub struct Progress {
    permille: Arc<AtomicU32>,
    cancel: Arc<AtomicBool>,
}

impl Progress {
    pub fn fraction(&self) -> f32 {
        self.permille.load(Ordering::Relaxed) as f32 / 1000.0
    }
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
    fn set(&self, f: f32) {
        self.permille.store((f.clamp(0.0, 1.0) * 1000.0) as u32, Ordering::Relaxed);
    }
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

pub struct Separator {
    model: Arc<TypedRunnableModel>,
    stft: Stft,
}

/// The four stems at 44.1 kHz, stereo, as [source][channel][sample].
pub struct Stems {
    pub sources: Vec<[Vec<f32>; 2]>,
}

impl Stems {
    pub fn get(&self, name: &str) -> Option<&[Vec<f32>; 2]> {
        SOURCES.iter().position(|s| *s == name).map(|i| &self.sources[i])
    }
    /// One stem as a mono clip, for analysis.
    pub fn mono_clip(&self, name: &str, label: &str) -> Option<AudioClip> {
        self.mono_mix(&[name], label)
    }
    /// The sum of some stems as a mono clip.
    pub fn mono_mix(&self, names: &[&str], label: &str) -> Option<AudioClip> {
        let mut samples: Vec<f32> = Vec::new();
        for name in names {
            let st = self.get(name)?;
            samples.resize(st[0].len().max(samples.len()), 0.0);
            for (o, (l, r)) in samples.iter_mut().zip(st[0].iter().zip(&st[1])) {
                *o += 0.5 * (l + r);
            }
        }
        Some(AudioClip {
            name: label.to_string(),
            samples,
            sample_rate: MODEL_RATE,
            source_channels: 2,
        })
    }
}

impl Separator {
    pub fn load(path: &Path) -> Result<Self> {
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        if threads > 1 {
            tract_linalg::multithread::set_default_executor(tract_linalg::multithread::Executor::multithread(threads));
        }
        let frames = SEGMENT.div_ceil(HOP);
        let model = tract_onnx::onnx()
            .model_for_path(path)
            .with_context(|| format!("cannot read model {}", path.display()))?
            .with_input_fact(0, f32::fact([1, 4, BINS, frames]).into())?
            .with_input_fact(1, f32::fact([1, 2, SEGMENT]).into())?
            .into_optimized()
            .context("cannot prepare model")?
            .into_runnable()?;
        Ok(Self { model, stft: Stft::new() })
    }

    /// Run the network on exactly one segment (`SEGMENT` samples per channel).
    /// Returns [source][channel][sample].
    pub fn run_segment(&self, left: &[f32], right: &[f32]) -> Result<Vec<[Vec<f32>; 2]>> {
        assert_eq!(left.len(), SEGMENT);
        assert_eq!(right.len(), SEGMENT);
        let frames = SEGMENT.div_ceil(HOP);
        let zl = self.stft.spec(left);
        let zr = self.stft.spec(right);
        // Complex as channels: [L re, L im, R re, R im][bin][frame].
        let mut mag = vec![0f32; 4 * BINS * frames];
        for (c, z) in [&zl, &zr].iter().enumerate() {
            for f in 0..BINS {
                for t in 0..frames {
                    let v = z[f * frames + t];
                    mag[((2 * c) * BINS + f) * frames + t] = v.re;
                    mag[((2 * c + 1) * BINS + f) * frames + t] = v.im;
                }
            }
        }
        let mut mix = Vec::with_capacity(2 * SEGMENT);
        mix.extend_from_slice(left);
        mix.extend_from_slice(right);

        let out = self.model.run(tvec!(
            Tensor::from_shape(&[1, 4, BINS, frames], &mag)?.into(),
            Tensor::from_shape(&[1, 2, SEGMENT], &mix)?.into()
        ))?;
        let spec_view = out[0].try_as_plain_ram()?;
        let wave_view = out[1].try_as_plain_ram()?;
        let spec = spec_view.as_slice::<f32>()?;
        let wave = wave_view.as_slice::<f32>()?;
        if spec.len() != SOURCES.len() * 4 * BINS * frames || wave.len() != SOURCES.len() * 2 * SEGMENT {
            bail!("model output has the wrong size");
        }

        let mut result = Vec::with_capacity(SOURCES.len());
        for s in 0..SOURCES.len() {
            let mut chans: [Vec<f32>; 2] = Default::default();
            for (c, ch) in chans.iter_mut().enumerate() {
                let mut z = vec![Complex::new(0.0f32, 0.0); BINS * frames];
                let re = &spec[((s * 4 + 2 * c) * BINS) * frames..][..BINS * frames];
                let im = &spec[((s * 4 + 2 * c + 1) * BINS) * frames..][..BINS * frames];
                for i in 0..BINS * frames {
                    z[i] = Complex::new(re[i], im[i]);
                }
                let mut x = self.stft.ispec(&z, frames, SEGMENT);
                let w = &wave[((s * 2 + c) * SEGMENT)..][..SEGMENT];
                for (a, b) in x.iter_mut().zip(w) {
                    *a += b;
                }
                *ch = x;
            }
            result.push(chans);
        }
        Ok(result)
    }

    /// Separate a whole clip. Mono clips are used as both channels.
    pub fn separate(&self, clip: &AudioClip, progress: &Progress) -> Result<Stems> {
        let mono = resample(&clip.samples, clip.sample_rate, MODEL_RATE);
        // Demucs normalises the input to zero mean and unit deviation.
        let n = mono.len().max(1) as f32;
        let mean = mono.iter().sum::<f32>() / n;
        let std = (mono.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n).sqrt().max(1e-8);
        let mix: Vec<f32> = mono.iter().map(|x| (x - mean) / std).collect();
        let len = mix.len();

        let stride = ((1.0 - OVERLAP) * SEGMENT as f32) as usize;
        let weight: Vec<f32> = {
            let half = SEGMENT / 2;
            let mut w: Vec<f32> = (1..=half).map(|i| i as f32).collect();
            w.extend((1..=SEGMENT - half).rev().map(|i| i as f32));
            let max = w.iter().copied().fold(0.0, f32::max);
            w.iter().map(|x| x / max).collect()
        };
        let mut out: Vec<[Vec<f32>; 2]> = (0..SOURCES.len()).map(|_| [vec![0f32; len], vec![0f32; len]]).collect();
        let mut sum_w = vec![0f32; len];
        let offsets: Vec<usize> = (0..len).step_by(stride.max(1)).collect();

        for (k, &offset) in offsets.iter().enumerate() {
            if progress.cancelled() {
                bail!("cancelled");
            }
            let chunk_len = SEGMENT.min(len - offset);
            // Pad short chunks to a full segment with real audio around them,
            // centred, like Demucs' TensorChunk.padded().
            let delta = SEGMENT - chunk_len;
            let start = offset as isize - (delta / 2) as isize;
            let seg: Vec<f32> = (0..SEGMENT as isize)
                .map(|i| {
                    let j = start + i;
                    if j >= 0 && (j as usize) < len { mix[j as usize] } else { 0.0 }
                })
                .collect();
            let res = self.run_segment(&seg, &seg)?;
            let trim = delta / 2;
            for (s, chans) in res.iter().enumerate() {
                for c in 0..2 {
                    let dst = &mut out[s][c][offset..offset + chunk_len];
                    let src = &chans[c][trim..trim + chunk_len];
                    for i in 0..chunk_len {
                        dst[i] += weight[i] * src[i];
                    }
                }
            }
            for i in 0..chunk_len {
                sum_w[offset + i] += weight[i];
            }
            progress.set((k + 1) as f32 / offsets.len() as f32);
        }
        for chans in &mut out {
            for ch in chans.iter_mut() {
                for (x, w) in ch.iter_mut().zip(&sum_w) {
                    *x = *x / w.max(1e-8) * std + mean;
                }
            }
        }
        Ok(Stems { sources: out })
    }
}

/// Demucs-compatible STFT / iSTFT (n_fft 4096, hop 1024, Hann, normalised,
/// reflect padding, top bin dropped).
struct Stft {
    window: Vec<f32>,
    fwd: Arc<dyn Fft<f32>>,
    inv: Arc<dyn Fft<f32>>,
}

fn reflect_pad(x: &[f32], left: usize, right: usize) -> Vec<f32> {
    let n = x.len() as isize;
    let total = x.len() + left + right;
    (0..total as isize)
        .map(|i| {
            let mut j = i - left as isize;
            // Reflect (edge sample not repeated); fold until inside.
            while j < 0 || j >= n {
                if j < 0 {
                    j = -j;
                }
                if j >= n {
                    j = 2 * (n - 1) - j;
                }
                if n == 1 {
                    j = 0;
                }
            }
            x[j as usize]
        })
        .collect()
}

impl Stft {
    fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        Self {
            // Periodic Hann window, as torch.hann_window.
            window: (0..NFFT)
                .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / NFFT as f32).cos())
                .collect(),
            fwd: planner.plan_fft_forward(NFFT),
            inv: planner.plan_fft_inverse(NFFT),
        }
    }

    /// HTDemucs `_spec`: returns [bin][frame], BINS x ceil(len/HOP).
    fn spec(&self, x: &[f32]) -> Vec<Complex<f32>> {
        let le = x.len().div_ceil(HOP);
        let pad = HOP / 2 * 3;
        let x1 = reflect_pad(x, pad, pad + le * HOP - x.len());
        let x2 = reflect_pad(&x1, NFFT / 2, NFFT / 2);
        let scale = 1.0 / (NFFT as f32).sqrt();
        let mut out = vec![Complex::new(0.0, 0.0); BINS * le];
        let mut buf = vec![Complex::new(0.0f32, 0.0); NFFT];
        for t in 0..le {
            let start = (t + 2) * HOP;
            for i in 0..NFFT {
                buf[i] = Complex::new(x2[start + i] * self.window[i], 0.0);
            }
            self.fwd.process(&mut buf);
            for f in 0..BINS {
                out[f * le + t] = buf[f] * scale;
            }
        }
        out
    }

    /// HTDemucs `_ispec` for z = [bin][frame] (BINS x frames).
    fn ispec(&self, z: &[Complex<f32>], frames: usize, length: usize) -> Vec<f32> {
        let pad = HOP / 2 * 3;
        let le = HOP * length.div_ceil(HOP) + 2 * pad;
        let total_frames = frames + 4; // two empty frames on each side
        let full_len = NFFT + HOP * (total_frames - 1);
        let mut y = vec![0f32; full_len];
        let mut wss = vec![0f32; full_len];
        let scale = (NFFT as f32).sqrt() / NFFT as f32;
        let mut buf = vec![Complex::new(0.0f32, 0.0); NFFT];
        for t in 0..total_frames {
            let start = t * HOP;
            for i in 0..NFFT {
                wss[start + i] += self.window[i] * self.window[i];
            }
            if t < 2 || t >= frames + 2 {
                continue;
            }
            let ft = t - 2;
            // Hermitian spectrum; bin NFFT/2 is zero; DC imaginary part ignored.
            buf[0] = Complex::new(z[ft].re, 0.0);
            for f in 1..BINS {
                let v = z[f * frames + ft];
                buf[f] = v;
                buf[NFFT - f] = v.conj();
            }
            buf[BINS] = Complex::new(0.0, 0.0);
            self.inv.process(&mut buf);
            for i in 0..NFFT {
                y[start + i] += buf[i].re * scale * self.window[i];
            }
        }
        // center=True drops NFFT/2 at the start; then the `pad` crop.
        (0..length)
            .map(|i| {
                let j = i + pad + NFFT / 2;
                if j < full_len && wss[j] > 1e-11 && i + pad < le { y[j] / wss[j] } else { 0.0 }
            })
            .collect()
    }
}

/// Band-limited resampling (windowed sinc, 32 taps each side).
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let out_len = (x.len() as f64 * ratio).round() as usize;
    let cutoff = ratio.min(1.0) * 0.95; // relative to the input Nyquist
    let taps = 32isize;
    let half_width = taps as f64 / cutoff;
    (0..out_len)
        .map(|n| {
            let pos = n as f64 / ratio;
            let center = pos.floor() as isize;
            let lo = center - half_width.ceil() as isize;
            let hi = center + half_width.ceil() as isize;
            let mut acc = 0.0f64;
            let mut wsum = 0.0f64;
            for i in lo..=hi {
                let d = pos - i as f64;
                if d.abs() > half_width {
                    continue;
                }
                let arg = std::f64::consts::PI * d * cutoff;
                let sinc = if arg.abs() < 1e-9 { 1.0 } else { arg.sin() / arg };
                let win = 0.5 + 0.5 * (std::f64::consts::PI * d / half_width).cos();
                let w = sinc * win;
                wsum += w;
                if i >= 0 && (i as usize) < x.len() {
                    acc += w * x[i as usize] as f64;
                }
            }
            (acc / wsum.max(1e-12)) as f32
        })
        .collect()
}

/// Write a stereo stem as a 16-bit WAV file.
pub fn write_wav(path: &Path, stem: &[Vec<f32>; 2], rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).map_err(|e| anyhow!("cannot write {}: {e}", path.display()))?;
    for (l, r) in stem[0].iter().zip(&stem[1]) {
        for s in [l, r] {
            w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?;
        }
    }
    w.finalize()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_pad_matches_torch() {
        assert_eq!(reflect_pad(&[1.0, 2.0, 3.0], 2, 2), vec![3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0]);
    }

    #[test]
    fn stft_round_trip() {
        let s = Stft::new();
        let x: Vec<f32> = (0..20_000).map(|i| ((i as f32) * 0.013).sin() * 0.5 + ((i * 7919 % 101) as f32 / 101.0 - 0.5) * 0.1).collect();
        let z = s.spec(&x);
        let frames = x.len().div_ceil(HOP);
        let y = s.ispec(&z, frames, x.len());
        // Demucs drops the two edge frames on each side and the top bin, so
        // only the inside of the signal comes back exactly.
        let err = (NFFT..x.len() - NFFT).map(|i| (x[i] - y[i]).abs()).fold(0.0f32, f32::max);
        assert!(err < 1e-2, "round-trip error {err}");
    }

    #[test]
    fn resample_keeps_a_tone() {
        let x: Vec<f32> = (0..48_000).map(|i| (std::f32::consts::TAU * 440.0 * i as f32 / 48_000.0).sin()).collect();
        let y = resample(&x, 48_000, 44_100);
        assert_eq!(y.len(), 44_100);
        let err = (1000..43_000)
            .map(|i| (y[i] - (std::f32::consts::TAU * 440.0 * i as f32 / 44_100.0).sin()).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 0.01, "resample error {err}");
    }
}
