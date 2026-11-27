//! Bass line transcription: pitch tracking (YIN), splitting into notes, and
//! snapping the notes to the drum grid.
//!
//! Works best on the isolated bass stem from Demucs. On a full mix the app
//! low-passes the audio first; kicks can then show as short low notes.

use super::drums::{DrumTranscription, STEPS_PER_BAR, snap_to_grid};
use super::tempo::TempoEstimate;
use crate::audio::AudioClip;

/// Analysis rate is about 4 kHz (the exact value depends on the input rate).
const TARGET_RATE: u32 = 4000;
/// 10 ms frames.
const HOP_SEC: f32 = 0.01;
/// YIN window, about 64 ms (two periods of a low B).
const WIN_SEC: f32 = 0.064;
const MIN_HZ: f32 = 30.0;
const MAX_HZ: f32 = 400.0;
/// YIN threshold on the normalised difference function.
const THRESHOLD: f32 = 0.15;
/// Frames with a best dip above this have no clear pitch.
const UNVOICED: f32 = 0.35;
/// Shortest note kept, in frames (50 ms).
const MIN_FRAMES: usize = 5;
/// Lowest and highest MIDI note kept (B0 to G4).
const MIDI_RANGE: (f32, f32) = (23.0, 67.0);

const NAMES: [&str; 12] = ["C-", "C#", "D-", "D#", "E-", "F-", "F#", "G-", "G#", "A-", "A#", "B-"];

/// Tracker note name, scientific pitch (MIDI 60 = "C-4").
pub fn note_name(midi: u8) -> String {
    format!("{}{}", NAMES[midi as usize % 12], midi as i32 / 12 - 1)
}

/// One bass note in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BassNote {
    pub start: f32,
    pub end: f32,
    pub midi: u8,
    /// 1..=127, relative to the loud notes of the line.
    pub velocity: u8,
    /// The pitch glides into this note from the note before (no new attack).
    pub slide: bool,
}

/// The bass line of a clip, before it is put on the grid.
#[derive(Clone, Debug, Default)]
pub struct BassLine {
    pub notes: Vec<BassNote>,
    /// Tuning offset against A = 440 Hz, in semitones (-0.5..0.5).
    pub tuning: f32,
    /// True when found in an isolated bass stem.
    pub isolated: bool,
}

// ---------------------------------------------------------------- DSP ----

#[derive(Clone, Copy)]
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    z: [f32; 2],
}

impl Biquad {
    fn lowpass(rate: f32, cutoff: f32, q: f32) -> Self {
        let w0 = std::f32::consts::TAU * cutoff / rate;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b0 = (1.0 - cos) / 2.0 / a0;
        Biquad {
            b: [b0, 2.0 * b0, b0],
            a: [-2.0 * cos / a0, (1.0 - alpha) / a0],
            z: [0.0; 2],
        }
    }
    fn run(&mut self, x: f32) -> f32 {
        // Transposed direct form II
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// 8th-order Butterworth low-pass.
pub(crate) fn lowpass(x: &mut [f32], rate: f32, cutoff: f32) {
    for q in [0.5098, 0.6013, 0.9000, 2.5629] {
        let mut f = Biquad::lowpass(rate, cutoff, q);
        for s in x.iter_mut() {
            *s = f.run(*s);
        }
    }
}

/// Low-pass and keep every n-th sample, so the new rate is close to
/// `target`. Returns the samples and the new rate.
pub(crate) fn decimate(x: &[f32], rate: u32, target: u32) -> (Vec<f32>, u32) {
    let n = (rate / target).max(1) as usize;
    let out_rate = rate / n as u32;
    let mut y = x.to_vec();
    if n > 1 {
        lowpass(&mut y, rate as f32, 0.4 * out_rate as f32);
    }
    (y.into_iter().step_by(n).collect(), out_rate)
}

fn percentile(values: &mut [f32], p: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f32::total_cmp);
    values[((values.len() - 1) as f32 * p).round() as usize]
}

/// YIN pitch per frame, in Hz (None = no clear pitch). Frame i starts at
/// sample i * hop.
fn yin(x: &[f32], rate: f32, hop: usize, win: usize) -> Vec<Option<f32>> {
    let tmin = (rate / MAX_HZ).floor().max(2.0) as usize;
    let tmax = (rate / MIN_HZ).ceil() as usize;
    let need = win + tmax + 2;
    if x.len() < need {
        return Vec::new();
    }
    let frames = (x.len() - need) / hop + 1;
    let mut d = vec![0f32; tmax + 2];
    let mut c = vec![1f32; tmax + 2];
    (0..frames)
        .map(|i| {
            let w = &x[i * hop..i * hop + need];
            let head = &w[..win];
            for (tau, dt) in d.iter_mut().enumerate().skip(1) {
                let tail = &w[tau..tau + win];
                *dt = head.iter().zip(tail).map(|(a, b)| (a - b) * (a - b)).sum();
            }
            let mut run = 0.0;
            for tau in 1..d.len() {
                run += d[tau];
                c[tau] = if run > 1e-12 { d[tau] * tau as f32 / run } else { 1.0 };
            }
            let mut pick = None;
            let mut tau = tmin;
            while tau <= tmax {
                if c[tau] < THRESHOLD {
                    while tau < tmax && c[tau + 1] < c[tau] {
                        tau += 1;
                    }
                    pick = Some(tau);
                    break;
                }
                tau += 1;
            }
            let tau = match pick {
                Some(t) => t,
                None => {
                    let t = (tmin..=tmax).min_by(|&a, &b| c[a].total_cmp(&c[b]))?;
                    if c[t] > UNVOICED {
                        return None;
                    }
                    t
                }
            };
            let (a, b, cc) = (c[tau - 1], c[tau], c[tau + 1]);
            let den = a - 2.0 * b + cc;
            let shift = if den > 1e-9 { (0.5 * (a - cc) / den).clamp(-0.5, 0.5) } else { 0.0 };
            Some(rate / (tau as f32 + shift))
        })
        .collect()
}

/// Find the bass line in a clip. `isolated` is true for a Demucs bass stem;
/// otherwise the clip is low-passed hard first.
pub fn track(clip: &AudioClip, isolated: bool) -> BassLine {
    let (mut x, rate) = decimate(&clip.samples, clip.sample_rate, TARGET_RATE);
    if !isolated {
        lowpass(&mut x, rate as f32, 260.0);
    }
    let rate_f = rate as f32;
    let hop = (HOP_SEC * rate_f).round() as usize;
    let win = (WIN_SEC * rate_f).round() as usize;
    let frame_sec = hop as f32 / rate_f;

    // RMS per hop (env[j] covers samples j*hop .. (j+1)*hop).
    let env: Vec<f32> = x
        .chunks(hop)
        .map(|c| (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt())
        .collect();
    let gate = (0.1 * percentile(&mut env.clone(), 0.95)).max(1e-4);
    let env_at = |j: isize| env.get(j.max(0) as usize).copied().unwrap_or(0.0);

    let freqs = yin(&x, rate_f, hop, win);
    let center = (win / 2) / hop; // env index of a frame's centre, minus the frame index
    let n = freqs.len();
    let mut pitch: Vec<Option<f32>> = freqs
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let f = (*f)?;
            let m = 69.0 + 12.0 * (f / 440.0).log2();
            let loud = env_at((i + center) as isize).max(env_at((i + center + 1) as isize));
            (loud >= gate && m >= MIDI_RANGE.0 && m <= MIDI_RANGE.1).then_some(m)
        })
        .collect();
    // Median filter over 5 frames (voiced frames only).
    let raw = pitch.clone();
    for i in 0..n {
        if raw[i].is_none() {
            continue;
        }
        let mut w: Vec<f32> = raw[i.saturating_sub(2)..(i + 3).min(n)].iter().flatten().copied().collect();
        w.sort_by(f32::total_cmp);
        pitch[i] = Some(w[w.len() / 2]);
    }
    let mut devs: Vec<f32> = pitch.iter().flatten().map(|m| m - m.round()).collect();
    let tuning = percentile(&mut devs, 0.5);
    let note: Vec<Option<i32>> = pitch.iter().map(|m| m.map(|m| (m - tuning).round() as i32)).collect();

    // Attacks: the level in the next 40 ms is more than 2x the level in
    // the 40 ms before. 40 ms windows hold at least one bass period, so
    // the waveform itself does not look like an attack.
    let power: Vec<f32> = env.iter().map(|e| e * e).collect();
    let mean_power = |a: usize, b: usize| power[a..b.min(power.len())].iter().sum::<f32>() / (b - a).max(1) as f32;
    let rise: Vec<f32> = (0..power.len())
        .map(|j| {
            if j < 4 {
                return 0.0;
            }
            let after = mean_power(j, j + 4);
            let before = mean_power(j - 4, j);
            if after.sqrt() < gate { 0.0 } else { 0.5 * ((after + 1e-12) / (before + 1e-12)).ln() }
        })
        .collect();
    let mut onset = vec![false; n];
    for j in 4..rise.len().min(n) {
        let lo = j.saturating_sub(4);
        let hi = (j + 5).min(rise.len());
        if rise[j] > 0.7 && rise[lo..hi].iter().all(|&r| r <= rise[j]) {
            onset[j] = true;
        }
    }

    let stable = |i: usize| i + 2 < n && (0..3).all(|k| note[i + k].is_some() && note[i + k] == note[i]);

    struct Seg {
        start: usize,
        last: usize,
        held: Option<i32>,
        /// How the note began: by an attack or a pitch change (true) or
        /// by sound starting after silence (false).
        sharp: bool,
        /// Frame of the attack, when one was found near the start.
        attack: Option<usize>,
    }
    let mut segs: Vec<Seg> = Vec::new();
    let mut cur: Option<Seg> = None;
    let mut gap = 0;
    for i in 0..n {
        if note[i].is_none() {
            if cur.is_some() {
                gap += 1;
                if gap >= 3 {
                    segs.extend(cur.take());
                }
            }
            continue;
        }
        gap = 0;
        let Some(c) = &mut cur else {
            cur = Some(Seg {
                start: i,
                last: i,
                held: stable(i).then_some(note[i].unwrap()),
                sharp: false,
                attack: onset[i].then_some(i),
            });
            continue;
        };
        if c.held.is_none() && stable(i) {
            c.held = note[i];
        }
        let change = c.held.is_some() && note[i] != c.held && stable(i);
        // A pitch change shows a little before the pluck: an attack soon
        // after the start belongs to this note.
        if onset[i] && c.attack.is_none() && i - c.start < 10 && !change {
            c.attack = Some(i);
            c.last = i;
            continue;
        }
        let attack = onset[i] && i - c.start >= MIN_FRAMES;
        if change || attack {
            segs.extend(cur.take());
            cur = Some(Seg {
                start: i,
                last: i,
                held: stable(i).then_some(note[i].unwrap()),
                sharp: true,
                attack: onset[i].then_some(i),
            });
        } else {
            c.last = i;
        }
    }
    segs.extend(cur);

    let mut notes: Vec<(BassNote, f32)> = Vec::new();
    for (k, s) in segs.iter().enumerate() {
        let voiced: Vec<i32> = (s.start..=s.last).filter_map(|i| note[i]).collect();
        if voiced.len() < MIN_FRAMES {
            continue;
        }
        // Most common note in the segment.
        let mut counts = std::collections::HashMap::new();
        for v in &voiced {
            *counts.entry(*v).or_insert(0) += 1;
        }
        let midi = counts.into_iter().max_by_key(|&(v, c)| (c, -v)).map(|(v, _)| v).unwrap_or(0);
        let c0 = (s.start + center) as isize;
        let c1 = (s.last + center) as isize;
        let peak = (c0..=c1.max(c0 + 8)).map(env_at).fold(0.0f32, f32::max).max(1e-9);
        let start = if let Some(j) = s.attack {
            j as f32 * frame_sec
        } else if s.sharp {
            (c0 as f32 + 0.5) * frame_sec
        } else {
            // The sound starts somewhere inside the first window.
            let j = (s.start as isize - 1..=c0 + 3).find(|&j| env_at(j) >= 0.3 * peak).unwrap_or(c0);
            j as f32 * frame_sec
        };
        let next_sharp = segs.get(k + 1).is_some_and(|n| n.sharp && n.start == s.last + 1);
        let end = if next_sharp {
            (s.last + 1 + center) as f32 * frame_sec
        } else {
            let j = (c1 - 4..=c1 + 4).rev().find(|&j| env_at(j) >= 0.25 * peak).unwrap_or(c1);
            (j + 1) as f32 * frame_sec
        };
        let attack = (c0 - 2..c0 + 8).map(env_at).fold(0.0f32, f32::max);
        // A slide: the note follows the one before without a pause or an
        // attack, and the pitch passes through values between the two.
        let slide = k > 0
            && s.sharp
            && s.attack.is_none()
            && segs[k - 1].last + 1 == s.start
            && notes.last().is_some_and(|(p, _): &(BassNote, f32)| {
                let (a, b) = (p.midi as f32, midi as f32);
                let (lo, hi) = (a.min(b) + 0.35, a.max(b) - 0.35);
                hi > lo
                    && (s.start.saturating_sub(8)..(s.start + 8).min(n))
                        .filter(|&i| raw[i].is_some_and(|m| m - tuning > lo && m - tuning < hi))
                        .count()
                        >= 2
            });
        if end > start && (0..=127).contains(&midi) {
            notes.push((BassNote { start, end, midi: midi as u8, velocity: 0, slide }, attack));
        }
    }
    notes.sort_by(|a, b| a.0.start.total_cmp(&b.0.start));
    for i in 1..notes.len() {
        let next = notes[i].0.start;
        let prev = &mut notes[i - 1].0;
        prev.end = prev.end.min(next);
    }
    let vel_ref = percentile(&mut notes.iter().map(|n| n.1).collect::<Vec<_>>(), 0.9).max(1e-9);
    let notes = notes
        .into_iter()
        .filter(|(n, _)| n.end > n.start)
        .map(|(mut n, a)| {
            n.velocity = (127.0 * (a / vel_ref).min(1.0)).round().clamp(1.0, 127.0) as u8;
            n
        })
        .collect();
    BassLine { notes, tuning, isolated }
}

// --------------------------------------------------------------- grid ----

/// One bass note on the 16th grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GridNote {
    /// 16th step from the start of bar 00.
    pub step: usize,
    /// Length in steps (at least 1).
    pub len: usize,
    pub midi: u8,
    pub velocity: u8,
    /// Glide into this note from the note before.
    pub slide: bool,
    /// Gate length in ticks (1-16, 6 ticks per step) for a note shorter
    /// than most of a step; None = the gate stays on until the note ends.
    pub ticks: Option<u8>,
}

/// Ticks per 16th step at the NerdSEQ default groove.
pub const TICKS_PER_STEP: f32 = 6.0;

#[derive(Clone, Debug, Default)]
pub struct BassGrid {
    pub notes: Vec<GridNote>,
    pub bars: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BassCell {
    Empty,
    Note { midi: u8, velocity: u8, slide: bool, ticks: Option<u8> },
    /// The note above still plays.
    Hold,
    /// Note off.
    Off,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BassPattern {
    pub cells: Vec<BassCell>,
}

impl BassPattern {
    fn empty(len: usize) -> Self {
        BassPattern { cells: vec![BassCell::Empty; len] }
    }
    pub fn steps(&self) -> usize {
        self.cells.len()
    }
    /// Put a note that starts at `start` (can be before the pattern) and
    /// lasts `len` steps. A note off follows it when it ends inside.
    fn place(&mut self, start: isize, g: &GridNote) {
        let n = self.cells.len() as isize;
        let end = start + g.len as isize;
        for k in start.max(0)..end.min(n) {
            self.cells[k as usize] = if k == start {
                BassCell::Note { midi: g.midi, velocity: g.velocity, slide: g.slide, ticks: g.ticks }
            } else {
                BassCell::Hold
            };
        }
        if end >= 0 && end < n && self.cells[end as usize] == BassCell::Empty {
            self.cells[end as usize] = BassCell::Off;
        }
    }
    /// Notes with their start step and length in steps.
    pub fn notes(&self) -> Vec<GridNote> {
        let mut out = Vec::new();
        for (s, c) in self.cells.iter().enumerate() {
            if let BassCell::Note { midi, velocity, slide, ticks } = *c {
                let len = self.cells[s + 1..].iter().take_while(|c| **c == BassCell::Hold).count() + 1;
                out.push(GridNote { step: s, len, midi, velocity, slide, ticks });
            }
        }
        out
    }
    /// "E-1 ... === ---" style view (for tests and logs): note name, `===`
    /// for hold, `off` for note off, `...` for empty.
    pub fn text(&self) -> String {
        self.cells
            .iter()
            .map(|c| match c {
                BassCell::Note { midi, .. } => note_name(*midi),
                BassCell::Hold => "===".into(),
                BassCell::Off => "off".into(),
                BassCell::Empty => "...".into(),
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

impl BassLine {
    /// Snap the notes to the drum grid (same bars, swing and bar 00).
    pub fn to_grid(&self, tempo: &TempoEstimate, drums: &DrumTranscription) -> BassGrid {
        let pos = &drums.beat_positions;
        let base = 4 * drums.bar00_beat;
        let step_sec = tempo.beat_period / 4.0;
        let mut notes: Vec<GridNote> = self
            .notes
            .iter()
            .filter_map(|n| {
                let s = snap_to_grid(n.start, tempo, pos).0 - base;
                let e = snap_to_grid(n.end, tempo, pos).0 - base;
                let len = (e - s).max(1) as usize;
                // Staccato: the sound is clearly shorter than its grid length.
                let ticks = (n.end - n.start) / step_sec * TICKS_PER_STEP;
                let short = ticks < (len as f32 * TICKS_PER_STEP - 2.0).min(4.5);
                (s >= 0).then(|| GridNote {
                    step: s as usize,
                    len,
                    midi: n.midi,
                    velocity: n.velocity,
                    slide: n.slide,
                    ticks: short.then(|| ticks.round().clamp(1.0, 16.0) as u8),
                })
            })
            .collect();
        notes.sort_by_key(|n| n.step);
        // One note per step: keep the louder one.
        let mut out: Vec<GridNote> = Vec::with_capacity(notes.len());
        for n in notes {
            match out.last_mut() {
                Some(p) if p.step == n.step => {
                    if n.velocity > p.velocity {
                        *p = n;
                    }
                }
                _ => out.push(n),
            }
        }
        for i in 1..out.len() {
            let next = out[i].step;
            let p = &mut out[i - 1];
            p.len = p.len.min(next - p.step);
        }
        let end = out.iter().map(|n| n.step + n.len).max().unwrap_or(0);
        BassGrid { notes: out, bars: drums.bars().max(end.div_ceil(STEPS_PER_BAR)).max(1) }
    }
}

impl BassGrid {
    /// The notes of `bars` bars from `start_bar`, as played.
    pub fn bar_range(&self, start_bar: usize, bars: usize) -> BassPattern {
        let start = (start_bar * STEPS_PER_BAR) as isize;
        let len = bars * STEPS_PER_BAR;
        let mut p = BassPattern::empty(len);
        for n in &self.notes {
            let rel = n.step as isize - start;
            if rel < len as isize && rel + n.len as isize > 0 {
                p.place(rel, n);
            }
        }
        p
    }

    /// The typical loop of `bars` bars: a note is kept when a note starts
    /// on that step in at least half of the loops. It gets the most common
    /// pitch there, and the median velocity and length of that pitch.
    pub fn typical_loop(&self, bars: usize) -> BassPattern {
        let bars = bars.max(1);
        let len = bars * STEPS_PER_BAR;
        let loops = (self.bars / bars).max(1);
        let mut seen: Vec<Vec<GridNote>> = vec![Vec::new(); len];
        for n in &self.notes {
            if n.step < loops * len {
                seen[n.step % len].push(*n);
            }
        }
        let mut keep: Vec<GridNote> = Vec::new();
        for (step, v) in seen.iter().enumerate() {
            if v.is_empty() || v.len() * 2 < loops {
                continue;
            }
            let mut counts = std::collections::HashMap::new();
            for n in v {
                *counts.entry(n.midi).or_insert(0) += 1;
            }
            let midi = counts.into_iter().max_by_key(|&(m, c)| (c, std::cmp::Reverse(m))).unwrap().0;
            let mut vels: Vec<u8> = v.iter().filter(|n| n.midi == midi).map(|n| n.velocity).collect();
            let mut lens: Vec<usize> = v.iter().filter(|n| n.midi == midi).map(|n| n.len).collect();
            vels.sort_unstable();
            lens.sort_unstable();
            let same: Vec<&GridNote> = v.iter().filter(|n| n.midi == midi).collect();
            let slide = same.iter().filter(|n| n.slide).count() * 2 > same.len();
            let mut ticks: Vec<u8> = same.iter().filter_map(|n| n.ticks).collect();
            ticks.sort_unstable();
            let ticks = (ticks.len() * 2 > same.len()).then(|| ticks[ticks.len() / 2]);
            keep.push(GridNote {
                step,
                len: lens[lens.len() / 2],
                midi,
                velocity: vels[vels.len() / 2],
                slide,
                ticks,
            });
        }
        let mut p = BassPattern::empty(len);
        for i in 0..keep.len() {
            let limit = keep.get(i + 1).map_or(len, |n| n.step) - keep[i].step;
            let n = GridNote { len: keep[i].len.min(limit), ..keep[i] };
            p.place(n.step as isize, &n);
        }
        p
    }
}
