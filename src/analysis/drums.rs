//! Drum transcription: sort hits into kick, snare, closed and open hi-hat,
//! measure velocity, and snap them to a 16-step grid with the song's swing.
//!
//! This is signal processing, not machine learning. It works best on drum
//! loops and drum-heavy parts. In a full mix, bass notes can read as kicks.

use rustfft::{FftPlanner, num_complex::Complex};

use super::groove::nerdseq_groove;
use super::onset::{Onset, fft_size_for};
use super::swing::SwingEstimate;
use super::tempo::TempoEstimate;

pub const STEPS_PER_BAR: usize = 16;
pub const LANE_COUNT: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Lane {
    Kick = 0,
    Snare = 1,
    ClosedHat = 2,
    OpenHat = 3,
}

pub const LANES: [Lane; LANE_COUNT] = [Lane::Kick, Lane::Snare, Lane::ClosedHat, Lane::OpenHat];

impl Lane {
    pub fn label(self) -> &'static str {
        match self {
            Lane::Kick => "KICK",
            Lane::Snare => "SNARE",
            Lane::ClosedHat => "C.HAT",
            Lane::OpenHat => "O.HAT",
        }
    }
    /// General MIDI drum note.
    pub fn gm_note(self) -> u8 {
        match self {
            Lane::Kick => 36,
            Lane::Snare => 38,
            Lane::ClosedHat => 42,
            Lane::OpenHat => 46,
        }
    }
    pub fn index(self) -> usize {
        self as usize
    }
}

/// Frequency bands (Hz): kick, snare body, snare noise, hi-hat.
const BANDS: [(f32, f32); 4] = [(30.0, 150.0), (150.0, 400.0), (1000.0, 5000.0), (6000.0, 16000.0)];

/// Per-frame band data, computed once per clip.
#[derive(Clone, Debug, Default)]
pub struct BandFeatures {
    pub frame_rate: f32,
    pub time_offset: f32,
    /// Mean positive magnitude change per bin, per band.
    pub flux: Vec<[f32; 4]>,
    /// Mean magnitude per bin, per band.
    pub level: Vec<[f32; 4]>,
}

impl BandFeatures {
    fn frame_of(&self, time: f32) -> isize {
        ((time - self.time_offset) * self.frame_rate).round() as isize
    }
}

pub fn band_features(samples: &[f32], sample_rate: u32) -> BandFeatures {
    let n = fft_size_for(sample_rate);
    let hop = n / 4;
    let bins = n / 2 + 1;
    let hz_per_bin = sample_rate as f32 / n as f32;
    let ranges: Vec<(usize, usize)> = BANDS
        .iter()
        .map(|&(lo, hi)| {
            let a = ((lo / hz_per_bin).round() as usize).min(bins);
            let b = ((hi / hz_per_bin).round() as usize).clamp(a, bins);
            (a, b)
        })
        .collect();

    let frames = if samples.len() >= n {
        (samples.len() - n) / hop + 1
    } else {
        0
    };
    let window: Vec<f32> = (0..n)
        .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n as f32).cos())
        .collect();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
    let mut buf = vec![Complex::new(0.0f32, 0.0); n];
    let mut prev = vec![0f32; bins];
    let mut cur = vec![0f32; bins];
    let mut flux = Vec::with_capacity(frames);
    let mut level = Vec::with_capacity(frames);

    for f in 0..frames {
        let start = f * hop;
        for (i, b) in buf.iter_mut().enumerate() {
            *b = Complex::new(samples[start + i] * window[i], 0.0);
        }
        fft.process(&mut buf);
        let mut fl = [0f32; 4];
        let mut lv = [0f32; 4];
        for (band, &(a, b)) in ranges.iter().enumerate() {
            if b <= a {
                continue;
            }
            // Linear magnitude, so quiet bins (leakage) count little.
            for k in a..b {
                let mag = buf[k].norm();
                cur[k] = mag;
                lv[band] += mag;
                if f > 0 {
                    fl[band] += (mag - prev[k]).max(0.0);
                }
            }
            let count = (b - a) as f32;
            fl[band] /= count;
            lv[band] /= count;
        }
        std::mem::swap(&mut prev, &mut cur);
        flux.push(fl);
        level.push(lv);
    }
    BandFeatures {
        frame_rate: sample_rate as f32 / hop as f32,
        time_offset: 0.75 * n as f32 / sample_rate as f32,
        flux,
        level,
    }
}

/// Kick and snare weight on the beats minus on the half-beats. Negative
/// means the beat grid most likely sits on the off-beats.
pub fn beat_vs_offbeat(features: &BandFeatures, tempo: &TempoEstimate, duration: f32) -> f32 {
    let frames = features.flux.len() as isize;
    let weight = |t: f32| {
        let i = features.frame_of(t);
        (i - 2..=i + 2)
            .filter(|j| *j >= 0 && *j < frames)
            .map(|j| {
                let f = features.flux[j as usize];
                f[0] + f[1]
            })
            .fold(0.0f32, f32::max)
    };
    let mut score = 0.0;
    for b in tempo.beats_until(duration) {
        score += weight(b) - weight(b + 0.5 * tempo.beat_period);
    }
    score
}

#[derive(Clone, Copy, Debug)]
pub struct DrumHit {
    pub time: f32,
    pub lane: Lane,
    /// MIDI velocity, 1..=127, relative to the loudest hits of this drum.
    pub velocity: u8,
    /// 16th-note step from the start of bar 00.
    pub step: usize,
    /// Timing error against the grid, in beats (+ = late).
    pub offset: f32,
}

#[derive(Clone, Debug)]
pub struct DrumTranscription {
    pub hits: Vec<DrumHit>,
    /// Which beat (0..3) of the beat grid starts a bar.
    pub bar_offset: usize,
    pub total_steps: usize,
    /// Beat number (counted from the tempo's first beat) where bar 00 starts.
    pub bar00_beat: i64,
    /// Positions of the four 16th steps inside one beat (0..1), with swing.
    pub beat_positions: [f32; 4],
}

/// One cell per step and lane: the velocity, or None for no hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrumPattern {
    pub cells: Vec<[Option<u8>; LANE_COUNT]>,
    /// Hits inside each step and lane (2 or more = a roll; 0 = no hit).
    pub counts: Vec<[u8; LANE_COUNT]>,
}

impl DrumPattern {
    pub fn steps(&self) -> usize {
        self.cells.len()
    }
    /// "x...x..." view of one lane (for tests and logs).
    pub fn lane_string(&self, lane: Lane) -> String {
        self.cells
            .iter()
            .map(|c| if c[lane.index()].is_some() { 'x' } else { '.' })
            .collect()
    }
    pub fn hit_count(&self) -> usize {
        self.cells.iter().flatten().filter(|c| c.is_some()).count()
    }
}

/// The four 16th-step positions inside a beat, from the NerdSEQ groove so
/// that the grid matches what the sequencer plays.
pub fn beat_positions(swing: Option<&SwingEstimate>) -> [f32; 4] {
    let Some(s) = swing else {
        return [0.0, 0.25, 0.5, 0.75];
    };
    let g = nerdseq_groove(s, 6);
    let ticks: Vec<f32> = g.steps.iter().cycle().take(4).map(|&t| t as f32).collect();
    let total: f32 = ticks.iter().sum();
    let mut out = [0f32; 4];
    let mut acc = 0.0;
    for i in 0..4 {
        out[i] = acc / total;
        acc += ticks[i];
    }
    out
}

/// Snap a time to the nearest 16th step. Returns the step counted from the
/// tempo's first beat (4 per beat) and the timing error in beats (+ = late).
pub fn snap_to_grid(time: f32, tempo: &TempoEstimate, positions: &[f32; 4]) -> (i64, f32) {
    let b = (time - tempo.first_beat) / tempo.beat_period;
    let k = b.floor();
    let f = b - k;
    let (mut idx, mut best) = (0usize, f32::MAX);
    for (i, &p) in positions.iter().chain(std::iter::once(&1.0)).enumerate() {
        if (f - p).abs() < best {
            best = (f - p).abs();
            idx = i;
        }
    }
    let (beat, i) = if idx == 4 { (k as i64 + 1, 0) } else { (k as i64, idx) };
    let offset = f - if idx == 4 { 1.0 } else { positions[idx] };
    (beat * 4 + i as i64, offset)
}

fn percentile(values: &mut [f32], p: f32) -> f32 {
    if values.is_empty() {
        return 1e-9;
    }
    values.sort_by(f32::total_cmp);
    let i = ((values.len() - 1) as f32 * p).round() as usize;
    values[i].max(1e-9)
}

/// Split 1-D values into two groups. Returns the threshold between them, or
/// None if they do not form two clear groups.
fn two_means(values: &[f32]) -> Option<f32> {
    if values.len() < 4 {
        return None;
    }
    let (mut lo, mut hi) = values
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        let (mut sl, mut nl, mut sh, mut nh) = (0.0, 0, 0.0, 0);
        for &v in values {
            if v <= mid {
                sl += v;
                nl += 1;
            } else {
                sh += v;
                nh += 1;
            }
        }
        if nl == 0 || nh == 0 {
            return None;
        }
        lo = sl / nl as f32;
        hi = sh / nh as f32;
    }
    (hi - lo > 0.6).then_some(0.5 * (lo + hi))
}

struct Candidate {
    time: f32,
    flux: [f32; 4],
    hat_decay: f32,
}

/// Transcribe drums. `bar_offset` None picks the bar start automatically.
pub fn transcribe(
    features: &BandFeatures,
    onsets: &[Onset],
    tempo: &TempoEstimate,
    swing: Option<&SwingEstimate>,
    bar_offset: Option<usize>,
) -> DrumTranscription {
    let frames = features.flux.len() as isize;
    // Open hats still ring 60 ms later; closed hats are gone.
    let late = (0.06 * features.frame_rate).round() as isize;

    // Quiet hats can hide under loud kicks and snares in the full-band
    // onsets, so also look for peaks in the hi-hat band alone.
    let hat_env = super::onset::OnsetEnvelope {
        values: features.flux.iter().map(|f| f[3]).collect(),
        frame_rate: features.frame_rate,
        time_offset: features.time_offset,
    };
    let mut times: Vec<f32> = onsets.iter().map(|o| o.time).collect();
    for h in super::onset::pick_onsets(&hat_env) {
        if times.iter().all(|t| (t - h.time).abs() > 0.035) {
            times.push(h.time);
        }
    }
    times.sort_by(f32::total_cmp);

    let cands: Vec<Candidate> = times
        .iter()
        .enumerate()
        .filter_map(|(n, &time)| {
            let i = features.frame_of(time);
            // Measure the tail before the next hit starts.
            let gap = times
                .get(n + 1)
                .map(|t| ((t - time) * features.frame_rate * 0.8) as isize)
                .unwrap_or(late);
            let late = late.min(gap);
            if i < 0 || i >= frames {
                return None;
            }
            let mut flux = [0f32; 4];
            for j in (i - 2).max(0)..=(i + 2).min(frames - 1) {
                for (b, f) in flux.iter_mut().enumerate() {
                    *f = f.max(features.flux[j as usize][b]);
                }
            }
            let peak = (i..=(i + 2).min(frames - 1))
                .map(|j| features.level[j as usize][3])
                .fold(0.0f32, f32::max)
                .max(1e-9);
            let tail = if late >= 3 && i + late < frames {
                features.level[(i + late) as usize][3]
            } else {
                0.0
            };
            Some(Candidate {
                time,
                flux,
                hat_decay: tail / peak,
            })
        })
        .collect();

    let scale: Vec<f32> = (0..4)
        .map(|b| percentile(&mut cands.iter().map(|c| c.flux[b]).collect::<Vec<_>>(), 0.9))
        .collect();

    // Snare vs hat: snares have more 1-5 kHz noise compared to the top end.
    let tone = |c: &Candidate| ((c.flux[2] + 1e-6) / (c.flux[3] + 1e-6)).ln();
    let has_top = |c: &Candidate| c.flux[2] / scale[2] >= 0.25 || c.flux[3] / scale[3] >= 0.1;
    // A kick's click has 1-5 kHz energy but almost no top end; a snare on a
    // kick has both. Clicks stay out of the snare/hat split.
    let click = |c: &Candidate| c.flux[0] / scale[0] >= 0.3 && c.flux[3] / scale[3] < 0.25 * c.flux[2] / scale[2];
    let tones: Vec<f32> = cands.iter().filter(|c| has_top(c) && !click(c)).map(tone).collect();
    let split = two_means(&tones).unwrap_or(-0.25);
    if std::env::var_os("NN_DEBUG").is_some() {
        eprintln!("scale {scale:?} split {split}");
        for c in &cands {
            let n: Vec<String> = (0..4).map(|b| format!("{:.2}", c.flux[b] / scale[b])).collect();
            eprintln!("t {:.3} n {:?} tone {:.2} decay {:.2}", c.time, n, tone(c), c.hat_decay);
        }
    }

    // (time, lane, raw strength)
    let mut raw: Vec<(f32, Lane, f32)> = Vec::new();
    for c in &cands {
        if c.flux[0] / scale[0] >= 0.3 {
            raw.push((c.time, Lane::Kick, c.flux[0]));
        }
        if has_top(c) {
            // A snare needs real 1-5 kHz noise, not only a bright top end.
            // Quiet (ghost) snares count too when no kick plays with them.
            let n2 = c.flux[2] / scale[2];
            let alone = c.flux[0] / scale[0] < 0.3;
            if click(c) {
                // only the kick
            } else if (n2 >= 0.28 || (n2 >= 0.06 && alone)) && tone(c) > split {
                raw.push((c.time, Lane::Snare, c.flux[1] + c.flux[2]));
            } else {
                let lane = if c.hat_decay > 0.3 { Lane::OpenHat } else { Lane::ClosedHat };
                raw.push((c.time, lane, c.flux[3]));
            }
        }
    }

    // Velocity relative to the loud hits of the same drum.
    let mut lane_ref = [1e-9f32; LANE_COUNT];
    for lane in LANES {
        let mut v: Vec<f32> = raw.iter().filter(|r| r.1 == lane).map(|r| r.2).collect();
        lane_ref[lane.index()] = percentile(&mut v, 0.9);
    }
    // Open and closed hats share one loudness scale.
    let hat_ref = lane_ref[2].max(lane_ref[3]);
    lane_ref[2] = hat_ref;
    lane_ref[3] = hat_ref;

    let positions = beat_positions(swing);
    let mut hits: Vec<(f32, Lane, u8, i64, f32)> = raw
        .iter()
        .map(|&(time, lane, s)| {
            let velocity = (127.0 * (s / lane_ref[lane.index()]).min(1.0)).round().clamp(1.0, 127.0) as u8;
            let (step, offset) = snap_to_grid(time, tempo, &positions);
            (time, lane, velocity, step, offset)
        })
        .collect();
    // Rolls: a hit less than 0.6 step after the last hit of the same drum
    // joins that hit's step (counted there as a ratchet).
    hits.sort_by(|a, b| a.0.total_cmp(&b.0));
    let roll_gap = 0.6 * tempo.beat_period / 4.0;
    let mut last: [Option<(f32, i64)>; LANE_COUNT] = [None; LANE_COUNT];
    for h in &mut hits {
        let l = h.1.index();
        if let Some((t, s)) = last[l]
            && h.0 - t < roll_gap
        {
            h.3 = s;
        }
        last[l] = Some((h.0, h.3));
    }

    let bar_offset = bar_offset.unwrap_or_else(|| {
        (0..4)
            .max_by_key(|&o| {
                hits.iter()
                    .map(|h| {
                        let s = (h.3 - 4 * o as i64).rem_euclid(STEPS_PER_BAR as i64);
                        match h.1 {
                            Lane::Kick if s == 0 => 2 * h.2 as i64,
                            Lane::Snare if s == 4 || s == 12 => h.2 as i64,
                            _ => 0,
                        }
                    })
                    .sum::<i64>()
            })
            .unwrap_or(0)
    }) % 4;

    for h in &mut hits {
        h.3 -= 4 * bar_offset as i64;
    }
    let min_step = hits.iter().map(|h| h.3).min().unwrap_or(0);
    let base = min_step.div_euclid(STEPS_PER_BAR as i64) * STEPS_PER_BAR as i64;
    let hits: Vec<DrumHit> = hits
        .into_iter()
        .map(|(time, lane, velocity, step, offset)| DrumHit {
            time,
            lane,
            velocity,
            step: (step - base) as usize,
            offset,
        })
        .collect();
    let total_steps = hits.iter().map(|h| h.step + 1).max().unwrap_or(0);
    DrumTranscription {
        hits,
        bar_offset,
        total_steps,
        bar00_beat: bar_offset as i64 + base / 4,
        beat_positions: positions,
    }
}

impl DrumTranscription {
    pub fn bars(&self) -> usize {
        self.total_steps.div_ceil(STEPS_PER_BAR).max(1)
    }

    /// The hits of `bars` bars from `start_bar`, as played.
    pub fn bar_range(&self, start_bar: usize, bars: usize) -> DrumPattern {
        let start = start_bar * STEPS_PER_BAR;
        let len = bars * STEPS_PER_BAR;
        let mut cells = vec![[None; LANE_COUNT]; len];
        let mut counts = vec![[0u8; LANE_COUNT]; len];
        for h in &self.hits {
            if h.step >= start && h.step < start + len {
                let cell = &mut cells[h.step - start][h.lane.index()];
                *cell = Some(cell.map_or(h.velocity, |v: u8| v.max(h.velocity)));
                let n = &mut counts[h.step - start][h.lane.index()];
                *n = n.saturating_add(1);
            }
        }
        DrumPattern { cells, counts }
    }

    /// The typical loop of `bars` bars: a hit is kept when it plays in at
    /// least half of the loops; its velocity is the median.
    pub fn typical_loop(&self, bars: usize) -> DrumPattern {
        let bars = bars.max(1);
        // Count only loops with hits, so a long intro without drums does not
        // hide the groove.
        let all = (self.bars() / bars).max(1);
        let loops = (0..all)
            .filter(|&l| self.hits.iter().any(|h| h.step / (bars * STEPS_PER_BAR) == l))
            .count()
            .max(1);
        let len = bars * STEPS_PER_BAR;
        // (velocity, hits in the step) per step and lane, over all loops
        let mut seen: Vec<[Vec<(u8, u8)>; LANE_COUNT]> = vec![Default::default(); len];
        for l in 0..all {
            let p = self.bar_range(l * bars, bars);
            for (step, cell) in p.cells.iter().enumerate() {
                for lane in 0..LANE_COUNT {
                    if let Some(v) = cell[lane] {
                        seen[step][lane].push((v, p.counts[step][lane]));
                    }
                }
            }
        }
        let mut cells = vec![[None; LANE_COUNT]; len];
        let mut counts = vec![[0u8; LANE_COUNT]; len];
        for (step, lanes) in seen.iter_mut().enumerate() {
            for (lane, v) in lanes.iter_mut().enumerate() {
                if v.len() * 2 >= loops && !v.is_empty() {
                    let mut vel: Vec<u8> = v.iter().map(|x| x.0).collect();
                    let mut n: Vec<u8> = v.iter().map(|x| x.1).collect();
                    vel.sort_unstable();
                    n.sort_unstable();
                    cells[step][lane] = Some(vel[vel.len() / 2]);
                    counts[step][lane] = n[n.len() / 2];
                }
            }
        }
        DrumPattern { cells, counts }
    }
}
