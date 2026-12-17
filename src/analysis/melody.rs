//! Melody and chords: polyphonic note detection with Basic Pitch (Spotify,
//! ICASSP 2022 model, Apache-2.0 licence, see models/basic-pitch-LICENSE.txt),
//! run with tract. The note decoding is a port of basic_pitch.note_creation.
//!
//! Then the notes go on the drum grid in up to 4 voices: the 4 note columns
//! of a NerdSEQ MIDI track.

use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, anyhow};
use tract_onnx::prelude::*;

use super::bass::{BassLine, note_name};
use super::drums::{DrumTranscription, STEPS_PER_BAR, snap_to_grid};
use super::tempo::TempoEstimate;
use crate::audio::AudioClip;
use crate::separate::{Stems, resample};

const MODEL: &[u8] = include_bytes!("../../models/basic-pitch.onnx");
pub const RATE: u32 = 22_050;
const HOP: usize = 256;
/// Samples per model window (2 s minus one hop).
pub const WINDOW: usize = 43_844;
/// Output frames per window.
pub const FRAMES: usize = 172;
pub const KEYS: usize = 88;
pub const CONTOUR_BINS: usize = 264;
const OVERLAP_FRAMES: usize = 30;
const FPS: usize = RATE as usize / HOP; // 86, as Basic Pitch counts it
const MIDI_OFFSET: u8 = 21;

const ONSET_THRESH: f32 = 0.5;
const FRAME_THRESH: f32 = 0.3;
/// Shortest note: 70 ms (basic_pitch uses 128 ms, too long for 16th
/// notes above about 110 BPM).
const MIN_NOTE_FRAMES: usize = 6;
const ENERGY_TOL: usize = 11;
/// A note that starts right where the same key ends is a new attack only
/// with an onset this strong (real attacks are about 0.9; another note's
/// attack shows as 0.5-0.65 on held keys).
const JOIN_ONSET: f32 = 0.7;

/// Voices (note columns) of a NerdSEQ MIDI track.
pub const VOICES: usize = 4;

/// Model output, one row per frame.
#[derive(Clone, Debug, Default)]
pub struct Activations {
    pub note: Vec<[f32; KEYS]>,
    pub onset: Vec<[f32; KEYS]>,
    pub contour: Vec<[f32; CONTOUR_BINS]>,
}

fn model() -> Result<Arc<TypedRunnableModel>> {
    static CELL: OnceLock<Result<Arc<TypedRunnableModel>, String>> = OnceLock::new();
    CELL.get_or_init(|| load().map_err(|e| format!("{e:#}")))
        .clone()
        .map_err(|e| anyhow!(e))
}

fn load() -> Result<Arc<TypedRunnableModel>> {
    let mut m = tract_onnx::onnx()
        .model_for_read(&mut std::io::Cursor::new(MODEL))
        .context("cannot read the note model")?;
    // Outputs in the order note, onset, contour (as basic_pitch asks for them).
    let outs = m.output_outlets()?.to_vec();
    let mut order = Vec::new();
    for name in ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2", "StatefulPartitionedCall:0"] {
        let o = outs
            .iter()
            .copied()
            .find(|o| m.outlet_label(*o) == Some(name) || m.node(o.node).name == name)
            .ok_or_else(|| anyhow!("note model has no output {name}"))?;
        order.push(o);
    }
    m.outputs = order;
    Ok(m.with_input_fact(0, f32::fact([1, WINDOW, 1]).into())?
        .into_optimized()
        .context("cannot prepare the note model")?
        .into_runnable()?)
}

/// Run the model on exactly one window (`WINDOW` samples at 22.05 kHz).
pub fn run_window(x: &[f32]) -> Result<Activations> {
    assert_eq!(x.len(), WINDOW);
    let out = model()?.run(tvec!(Tensor::from_shape(&[1, WINDOW, 1], x)?.into()))?;
    let mut a = Activations::default();
    let get = |i: usize| -> Result<Vec<f32>> { Ok(out[i].try_as_plain_ram()?.as_slice::<f32>()?.to_vec()) };
    let (n, o, c) = (get(0)?, get(1)?, get(2)?);
    for f in 0..FRAMES {
        a.note.push(n[f * KEYS..(f + 1) * KEYS].try_into().unwrap());
        a.onset.push(o[f * KEYS..(f + 1) * KEYS].try_into().unwrap());
        a.contour.push(c[f * CONTOUR_BINS..(f + 1) * CONTOUR_BINS].try_into().unwrap());
    }
    Ok(a)
}

/// Run the model over a whole signal at 22.05 kHz (windows with 30 frames
/// of overlap, as basic_pitch.inference does).
pub fn activations(x: &[f32]) -> Result<Activations> {
    let overlap = OVERLAP_FRAMES * HOP;
    let hop = WINDOW - overlap;
    let mut padded = vec![0f32; overlap / 2];
    padded.extend_from_slice(x);
    let mut all = Activations::default();
    let half = OVERLAP_FRAMES / 2;
    let mut start = 0;
    while start < padded.len() {
        let mut w = vec![0f32; WINDOW];
        let end = (start + WINDOW).min(padded.len());
        w[..end - start].copy_from_slice(&padded[start..end]);
        let a = run_window(&w)?;
        all.note.extend_from_slice(&a.note[half..FRAMES - half]);
        all.onset.extend_from_slice(&a.onset[half..FRAMES - half]);
        all.contour.extend_from_slice(&a.contour[half..FRAMES - half]);
        start += hop;
    }
    let n = x.len() * FPS / RATE as usize;
    all.note.truncate(n);
    all.onset.truncate(n);
    all.contour.truncate(n);
    Ok(all)
}

/// Time in seconds of output frame `f` (basic_pitch model_frames_to_time).
pub fn frame_time(f: usize) -> f32 {
    let annot_frames = (FPS * 2) as f32;
    let window_offset = (HOP as f32 / RATE as f32) * (annot_frames - WINDOW as f32 / HOP as f32) + 0.0018;
    f as f32 * HOP as f32 / RATE as f32 - window_offset * (f as f32 / annot_frames).floor()
}

fn hz_to_key_index(hz: f32) -> isize {
    (69.0 + 12.0 * (hz / 440.0).log2() - MIDI_OFFSET as f32).round() as isize
}

/// (start frame, end frame, MIDI note, amplitude 0-1)
pub type FrameNote = (usize, usize, u8, f32);

/// Note events from the model output (basic_pitch output_to_notes_polyphonic
/// with inferred onsets and the melodia trick).
pub fn decode(a: &Activations, min_hz: f32, max_hz: f32) -> Vec<FrameNote> {
    let n = a.note.len();
    if n < 3 {
        return Vec::new();
    }
    let lo = hz_to_key_index(min_hz).clamp(0, KEYS as isize) as usize;
    let hi = hz_to_key_index(max_hz).clamp(0, KEYS as isize) as usize;
    let mut frames = a.note.clone();
    let mut onsets = a.onset.clone();
    for f in 0..n {
        for k in (0..lo).chain(hi..KEYS) {
            frames[f][k] = 0.0;
            onsets[f][k] = 0.0;
        }
    }
    // Inferred onsets: large rises in the frame activations.
    let max_onset = onsets.iter().flatten().fold(0f32, |m, &v| m.max(v));
    let mut diff = vec![[0f32; KEYS]; n];
    for f in 2..n {
        for k in 0..KEYS {
            let d1 = frames[f][k] - frames[f - 1][k];
            let d2 = frames[f][k] - frames[f - 2][k];
            diff[f][k] = d1.min(d2).max(0.0);
        }
    }
    let max_diff = diff.iter().flatten().fold(0f32, |m, &v| m.max(v));
    if max_diff > 0.0 {
        for f in 0..n {
            for k in 0..KEYS {
                onsets[f][k] = onsets[f][k].max(max_onset * diff[f][k] / max_diff);
            }
        }
    }
    // Onset peaks in time, latest first.
    let mut peaks: Vec<(usize, usize)> = Vec::new();
    for f in 1..n - 1 {
        for k in 0..KEYS {
            let v = onsets[f][k];
            if v > onsets[f - 1][k] && v > onsets[f + 1][k] && v >= ONSET_THRESH {
                peaks.push((f, k));
            }
        }
    }
    peaks.reverse();

    let mut energy = frames.clone();
    let mut notes = Vec::new();
    let clear = |e: &mut Vec<[f32; KEYS]>, f: usize, k: usize| {
        e[f][k] = 0.0;
        if k + 1 < KEYS {
            e[f][k + 1] = 0.0;
        }
        if k > 0 {
            e[f][k - 1] = 0.0;
        }
    };
    let mean = |s: usize, e: usize, k: usize| frames[s..e].iter().map(|r| r[k]).sum::<f32>() / (e - s).max(1) as f32;
    for (start, k) in peaks {
        if start >= n - 1 {
            continue;
        }
        let mut i = start + 1;
        let mut below = 0;
        while i < n - 1 && below < ENERGY_TOL {
            if energy[i][k] < FRAME_THRESH {
                below += 1;
            } else {
                below = 0;
            }
            i += 1;
        }
        i -= below;
        if i - start <= MIN_NOTE_FRAMES {
            continue;
        }
        for f in start..i {
            clear(&mut energy, f, k);
        }
        notes.push((start, i, k as u8 + MIDI_OFFSET, mean(start, i, k)));
    }
    // Melodia trick: notes without a clear onset, from the strongest frame.
    loop {
        let (mut best, mut at) = (FRAME_THRESH, None);
        for (f, row) in energy.iter().enumerate() {
            for (k, &v) in row.iter().enumerate() {
                if v > best {
                    best = v;
                    at = Some((f, k));
                }
            }
        }
        let Some((mid, k)) = at else { break };
        energy[mid][k] = 0.0;
        let mut i = mid + 1;
        let mut below = 0;
        while i < n - 1 && below < ENERGY_TOL {
            if energy[i][k] < FRAME_THRESH {
                below += 1;
            } else {
                below = 0;
            }
            clear(&mut energy, i, k);
            i += 1;
        }
        let end = i - 1 - below;
        let mut i = mid as isize - 1;
        let mut below = 0;
        while i > 0 && below < ENERGY_TOL {
            if energy[i as usize][k] < FRAME_THRESH {
                below += 1;
            } else {
                below = 0;
            }
            clear(&mut energy, i as usize, k);
            i -= 1;
        }
        let start = (i + 1 + below as isize).max(0) as usize;
        if end <= start || end - start <= MIN_NOTE_FRAMES {
            continue;
        }
        notes.push((start, end, k as u8 + MIDI_OFFSET, mean(start, end, k)));
    }
    notes
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MelodyNote {
    pub start: f32,
    pub end: f32,
    pub midi: u8,
    /// 1-127, relative to the loud notes of the clip.
    pub velocity: u8,
}

/// Pitch bend of a note that plays alone, at one model frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BendPoint {
    pub time: f32,
    /// Cents away from the note.
    pub cents: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Melody {
    pub notes: Vec<MelodyNote>,
    /// Pitch bend where one note plays alone (MIDI pitch bend works on the
    /// whole channel, so it is not measured under chords).
    pub bends: Vec<BendPoint>,
    /// True when detected on isolated parts (Demucs other + vocals).
    pub isolated: bool,
}

/// Lowest note kept: on the full mix the bass line is left out.
fn min_hz(isolated: bool) -> f32 {
    if isolated { 60.0 } else { 120.0 }
}
const MAX_HZ: f32 = 4200.0;

/// Find the notes (melody and chords) of a clip.
pub fn transcribe(clip: &AudioClip, isolated: bool) -> Result<Melody> {
    let x = resample(&clip.samples, clip.sample_rate, RATE);
    let a = activations(&x)?;
    Ok(notes_from_activations(&a, &x, isolated))
}

/// Melody from the Demucs stems: the other stem (synths, keys, guitar), or
/// other + vocals when the other stem has no notes. Spoken or half-sung
/// vocals add wrong notes, so they are only the backup.
pub fn transcribe_stems(stems: &Stems, name: &str) -> Result<Melody> {
    let other = stems.mono_clip("other", name).ok_or_else(|| anyhow!("no other stem"))?;
    let m = transcribe(&other, true)?;
    match stems.mono_mix(&["other", "vocals"], name) {
        Some(mix) if m.notes.is_empty() => transcribe(&mix, true),
        _ => Ok(m),
    }
}

/// The lead vocal from the Demucs vocals stem, one note at a time.
pub fn transcribe_vocals(stems: &Stems, name: &str) -> Result<Melody> {
    let vocals = stems.mono_clip("vocals", name).ok_or_else(|| anyhow!("no vocals stem"))?;
    Ok(transcribe(&vocals, true)?.lead())
}

/// Shortest note kept when a louder note cuts it short.
const LEAD_MIN_LEN: f32 = 0.07;

const LEVEL_FFT: usize = 4096;
/// Velocity steps per dB below the loud notes.
const VEL_PER_DB: f32 = 2.5;

/// Level in dB of each note's fundamental over its first 200 ms (`x` at
/// 22.05 kHz). The model's note strength is not the loudness, so the
/// velocity comes from the audio.
fn note_levels(x: &[f32], notes: &[MelodyNote]) -> Vec<f32> {
    use rustfft::{FftPlanner, num_complex::Complex};
    let fft = FftPlanner::<f32>::new().plan_fft_forward(LEVEL_FFT);
    let hz = RATE as f32 / LEVEL_FFT as f32;
    notes
        .iter()
        .map(|n| {
            let s = ((n.start.max(0.0) * RATE as f32) as usize).min(x.len());
            let e = ((n.end.min(n.start + 0.2) * RATE as f32) as usize).clamp(s, x.len());
            let len = (e - s).min(LEVEL_FFT);
            if len < 64 {
                return -120.0;
            }
            let mut buf = vec![Complex::new(0.0f32, 0.0); LEVEL_FFT];
            let mut wsum = 0.0;
            for i in 0..len {
                let w = 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / len as f32).cos();
                buf[i] = Complex::new(x[s + i] * w, 0.0);
                wsum += w;
            }
            fft.process(&mut buf);
            let f0 = 440.0 * 2f32.powf((n.midi as f32 - 69.0) / 12.0);
            let lo = ((f0 * 0.97 / hz).floor() as usize).max(1);
            let hi = ((f0 * 1.03 / hz).ceil() as usize).clamp(lo, LEVEL_FFT / 2);
            let peak = buf[lo..=hi].iter().map(|c| c.norm()).fold(0f32, f32::max) * 2.0 / wsum.max(1e-9);
            20.0 * peak.max(1e-6).log10()
        })
        .collect()
}

/// Overtones of a note, in semitones (harmonics 2 to 8).
const OVERTONES: [u8; 7] = [12, 19, 24, 28, 31, 34, 36];

/// Leave out notes that are only an overtone of a lower note: they start
/// and end with it and are quieter, or they lie inside it and their
/// fundamental is clearly quieter than the lower note (`levels` in dB, one per note). A melody
/// note an octave above a chord note has its own start or end, or its own
/// level.
pub fn drop_overtones(notes: &[FrameNote], levels: &[f32]) -> Vec<FrameNote> {
    (0..notes.len())
        .filter(|&i| {
            let u = notes[i];
            !(0..notes.len()).any(|j| {
                let l = notes[j];
                let same_span = u.0.abs_diff(l.0) <= 4 && u.1 <= l.1 + 4 && u.1 + 12 >= l.1 && levels[i] < levels[j];
                let inside_quiet = u.0 + 4 >= l.0 && u.1 <= l.1 + 4 && levels[i] < levels[j] - OVERTONE_DB;
                u.2 > l.2 && OVERTONES.contains(&(u.2 - l.2)) && (same_span || inside_quiet)
            })
        })
        .map(|i| notes[i])
        .collect()
}

/// Leave out a short note that runs straight into a longer note 1 or 2
/// semitones away: it is the start of a bend into that note (a scoop).
pub fn drop_scoops(notes: &[FrameNote]) -> Vec<FrameNote> {
    notes
        .iter()
        .filter(|u| {
            let len = u.1 - u.0;
            !(len < SCOOP_FRAMES
                && notes.iter().any(|l| {
                    l.2 != u.2 && l.2.abs_diff(u.2) <= 2 && l.0 + 3 >= u.1 && l.0 <= u.1 + 3 && l.0 > u.0 && l.1 - l.0 >= 3 * len
                }))
        })
        .copied()
        .collect()
}

/// Notes shorter than this (about 130 ms) can be a scoop.
const SCOOP_FRAMES: usize = 11;

/// An overtone inside a lower note is at least this much quieter (dB).
const OVERTONE_DB: f32 = 4.0;

/// Join a note to the note of the same key that ends where it starts when
/// the model saw no clear new attack there (for example when another note
/// started).
fn join_split_notes(a: &Activations, notes: &[FrameNote]) -> Vec<FrameNote> {
    let mut sorted = notes.to_vec();
    sorted.sort_by_key(|n| (n.2, n.0));
    let mut out: Vec<FrameNote> = Vec::with_capacity(sorted.len());
    for n in sorted {
        let k = (n.2 - MIDI_OFFSET) as usize;
        let attack = (n.0.saturating_sub(1)..=(n.0 + 1).min(a.onset.len() - 1)).any(|f| a.onset[f][k] >= JOIN_ONSET);
        match out.last_mut() {
            Some(p) if p.2 == n.2 && n.0 <= p.1 + 1 && !attack => {
                let (lp, ln) = ((p.1 - p.0) as f32, (n.1 - n.0) as f32);
                p.3 = (p.3 * lp + n.3 * ln) / (lp + ln).max(1.0);
                p.1 = n.1;
            }
            _ => out.push(n),
        }
    }
    out
}

pub fn notes_from_activations(a: &Activations, x: &[f32], isolated: bool) -> Melody {
    let to_notes = |raw: &[FrameNote]| -> Vec<MelodyNote> {
        raw.iter()
            .map(|&(s, e, midi, _)| MelodyNote { start: frame_time(s), end: frame_time(e), midi, velocity: 100 })
            .collect()
    };
    let joined = join_split_notes(a, &decode(a, min_hz(isolated), MAX_HZ));
    let raw = drop_scoops(&drop_overtones(&joined, &note_levels(x, &to_notes(&joined))));
    let mut notes = to_notes(&raw);
    let levels = note_levels(x, &notes);
    let mut sorted = levels.clone();
    sorted.sort_by(f32::total_cmp);
    let loud = sorted.get(sorted.len() * 9 / 10).or(sorted.last()).copied().unwrap_or(0.0);
    for (n, db) in notes.iter_mut().zip(&levels) {
        n.velocity = (127.0 + VEL_PER_DB * (db - loud)).round().clamp(1.0, 127.0) as u8;
    }
    notes.sort_by(|a, b| a.start.total_cmp(&b.start).then(b.midi.cmp(&a.midi)));
    let bends = bends(a, &raw);
    Melody { notes, bends, isolated }
}

/// Contour bins per semitone; bin 0 is A0 (MIDI 21).
const CONTOUR_PER_SEMITONE: f32 = 3.0;
/// Search range around the note, in contour bins (as basic_pitch).
const BEND_RANGE: isize = 25;
const BEND_MIN_SALIENCE: f32 = 0.3;

/// Pitch bend per frame where exactly one note sounds: the peak of the
/// pitch contour near the note (Gaussian weight, std 5 bins, as
/// basic_pitch get_pitch_bends), refined between bins.
fn bends(a: &Activations, notes: &[FrameNote]) -> Vec<BendPoint> {
    let n = a.contour.len();
    let mut count = vec![0u8; n];
    for nt in notes {
        for f in nt.0..nt.1.min(n) {
            count[f] = count[f].saturating_add(1);
        }
    }
    let mut out = Vec::new();
    for nt in notes {
        let centre = (CONTOUR_PER_SEMITONE * (nt.2 - MIDI_OFFSET) as f32).round() as isize;
        for f in nt.0..nt.1.min(n) {
            if count[f] != 1 {
                continue;
            }
            let row = &a.contour[f];
            let lo = (centre - BEND_RANGE).max(1);
            let hi = (centre + BEND_RANGE).min(CONTOUR_BINS as isize - 2);
            let weight = |k: isize| (-0.5 * ((k - centre) as f32 / 5.0).powi(2)).exp();
            let Some(k) = (lo..=hi).max_by(|&i, &j| (row[i as usize] * weight(i)).total_cmp(&(row[j as usize] * weight(j))))
            else {
                continue;
            };
            let v = row[k as usize];
            if v < BEND_MIN_SALIENCE {
                continue;
            }
            let (l, r) = (row[k as usize - 1], row[k as usize + 1]);
            let den = l - 2.0 * v + r;
            let shift = if den.abs() > 1e-6 { (0.5 * (l - r) / den).clamp(-0.5, 0.5) } else { 0.0 };
            let semis = (k as f32 + shift - centre as f32) / CONTOUR_PER_SEMITONE;
            out.push(BendPoint { time: frame_time(f), cents: 100.0 * semis });
        }
    }
    out.sort_by(|a, b| a.time.total_cmp(&b.time));
    // Bends are measured from the clip's own tuning (and the model reads
    // pitch a little sharp): most frames do not bend, so take the median
    // as zero.
    let mut c: Vec<f32> = out.iter().map(|b| b.cents).collect();
    c.sort_by(f32::total_cmp);
    if let Some(&tuning) = c.get(c.len() / 2) {
        out.iter_mut().for_each(|b| b.cents -= tuning);
    }
    out
}

// --------------------------------------------------------------- grid ----

/// One note on the 16th grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MelodyGridNote {
    pub step: usize,
    pub len: usize,
    pub midi: u8,
    pub velocity: u8,
}

#[derive(Clone, Debug, Default)]
pub struct MelodyGrid {
    pub notes: Vec<MelodyGridNote>,
    /// Pitch bend in cents per step (median of the step), where measured.
    pub bends: std::collections::BTreeMap<usize, i16>,
    pub bars: usize,
}

/// Bends smaller than this (cents) count as no bend.
pub const BEND_DEAD_ZONE: i16 = 30;

/// Cents rounded to 10, and 0 inside the dead zone, so that bars with small
/// differences can share one pattern.
pub fn quantise_bend(cents: f32) -> i16 {
    let c = (cents / 10.0).round() as i16 * 10;
    if c.abs() < BEND_DEAD_ZONE { 0 } else { c.clamp(-200, 200) }
}

fn median_i16(v: &mut [i16]) -> i16 {
    v.sort_unstable();
    v[v.len() / 2]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MelodyCell {
    Empty,
    Note { midi: u8, velocity: u8 },
    /// The note above still plays.
    Hold,
    /// Note off.
    Off,
}

/// Rows of up to 4 voices. Voice 1 holds the highest note when notes
/// start together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MelodyPattern {
    pub rows: Vec<[MelodyCell; VOICES]>,
    /// Pitch bend in cents per row (None = not measured: chord or silence).
    pub bend: Vec<Option<i16>>,
}

impl MelodyPattern {
    pub fn empty(len: usize) -> Self {
        MelodyPattern { rows: vec![[MelodyCell::Empty; VOICES]; len], bend: vec![None; len] }
    }
    /// True when any row bends away from the note.
    pub fn has_bend(&self) -> bool {
        self.bend.iter().any(|b| b.is_some_and(|c| c != 0))
    }
    pub fn steps(&self) -> usize {
        self.rows.len()
    }

    /// Lay out notes (start step relative to the pattern, can be < 0) in
    /// voices. Notes that start together go highest first; each goes to the
    /// free voice whose last note is nearest in pitch (so a line stays in
    /// one column), or the first unused voice. With more than 4 notes at
    /// once, the quietest are left out.
    fn from_notes(len: usize, notes: &[(isize, MelodyGridNote)]) -> Self {
        let mut p = Self::empty(len);
        // More than 4 notes at once: keep the loudest.
        let mut by_vel: Vec<usize> = (0..notes.len()).collect();
        by_vel.sort_by_key(|&i| std::cmp::Reverse(notes[i].1.velocity));
        let mut kept: Vec<(isize, MelodyGridNote)> = Vec::with_capacity(notes.len());
        for i in by_vel {
            let (s, n) = notes[i];
            let e = s + n.len as isize;
            let full = (s..e).any(|k| kept.iter().filter(|(ks, kn)| *ks <= k && k < ks + kn.len as isize).count() >= VOICES);
            if !full {
                kept.push((s, n));
            }
        }
        let mut sorted = kept;
        sorted.sort_by_key(|(s, n)| (*s, std::cmp::Reverse(n.midi)));
        let mut busy_until = [isize::MIN; VOICES];
        let mut last: [Option<u8>; VOICES] = [None; VOICES];
        for (start, n) in sorted {
            let end = start + n.len as isize;
            let Some(v) = (0..VOICES)
                .filter(|&v| busy_until[v] <= start)
                .min_by_key(|&v| last[v].map_or(1000 + v as i32, |m| (m as i32 - n.midi as i32).abs()))
            else {
                continue;
            };
            busy_until[v] = end;
            last[v] = Some(n.midi);
            let rows = len as isize;
            for k in start.max(0)..end.min(rows) {
                p.rows[k as usize][v] = if k == start {
                    MelodyCell::Note { midi: n.midi, velocity: n.velocity }
                } else {
                    MelodyCell::Hold
                };
            }
            if end >= 0 && end < rows && p.rows[end as usize][v] == MelodyCell::Empty {
                p.rows[end as usize][v] = MelodyCell::Off;
            }
        }
        p
    }

    /// Notes with start step and length, all voices.
    pub fn notes(&self) -> Vec<MelodyGridNote> {
        let mut out = Vec::new();
        for v in 0..VOICES {
            for (s, row) in self.rows.iter().enumerate() {
                if let MelodyCell::Note { midi, velocity } = row[v] {
                    let len = self.rows[s + 1..].iter().take_while(|r| r[v] == MelodyCell::Hold).count() + 1;
                    out.push(MelodyGridNote { step: s, len, midi, velocity });
                }
            }
        }
        out.sort_by_key(|n| (n.step, std::cmp::Reverse(n.midi)));
        out
    }

    /// One voice as text: note names, `===` hold, `off`, `...` empty.
    pub fn voice_text(&self, v: usize) -> String {
        self.rows
            .iter()
            .map(|r| match r[v] {
                MelodyCell::Note { midi, .. } => note_name(midi),
                MelodyCell::Hold => "===".into(),
                MelodyCell::Off => "off".into(),
                MelodyCell::Empty => "...".into(),
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Part of a step taken off note ends before they go on the grid.
const END_LAG_STEPS: f32 = 0.1;

impl Melody {
    /// One note at a time (a sung line): where notes overlap, the louder
    /// note wins. A note that a louder one cuts short ends where it starts.
    pub fn lead(&self) -> Melody {
        let mut out: Vec<MelodyNote> = Vec::new();
        for &n in &self.notes {
            match out.last_mut() {
                Some(last) if n.start < last.end => {
                    if n.velocity > last.velocity {
                        last.end = n.start;
                        if last.end - last.start < LEAD_MIN_LEN {
                            out.pop();
                        }
                        out.push(n);
                    }
                }
                _ => out.push(n),
            }
        }
        Melody { notes: out, ..self.clone() }
    }

    /// Leave out low notes that are the bass line leaking into the other
    /// parts: the same note as the bass, or an octave above it, for most of
    /// the note's length.
    pub fn without_bass(&self, bass: &BassLine) -> Melody {
        let notes = self
            .notes
            .iter()
            .filter(|m| {
                m.midi >= 60
                    || !bass.notes.iter().any(|b| {
                        let overlap = m.end.min(b.end) - m.start.max(b.start);
                        (m.midi == b.midi || m.midi == b.midi + 12) && overlap >= 0.5 * (m.end - m.start)
                    })
            })
            .copied()
            .collect();
        Melody { notes, ..self.clone() }
    }

    /// Snap the notes to the drum grid (same bars, swing and bar 00).
    pub fn to_grid(&self, tempo: &TempoEstimate, drums: &DrumTranscription) -> MelodyGrid {
        let pos = &drums.beat_positions;
        let base = 4 * drums.bar00_beat;
        let mut notes: Vec<MelodyGridNote> = self
            .notes
            .iter()
            .filter_map(|n| {
                let s = snap_to_grid(n.start, tempo, pos).0 - base;
                // The model's note ends come about 50 ms late.
                let e = snap_to_grid(n.end - END_LAG_STEPS * tempo.beat_period / 4.0, tempo, pos).0 - base;
                (s >= 0).then(|| MelodyGridNote {
                    step: s as usize,
                    len: (e - s).max(1) as usize,
                    midi: n.midi,
                    velocity: n.velocity,
                })
            })
            .collect();
        notes.sort_by_key(|n| (n.step, n.midi));
        // One note per pitch and step; a repeated pitch ends the one before.
        notes.dedup_by(|b, a| {
            let same = a.step == b.step && a.midi == b.midi;
            if same {
                a.len = a.len.max(b.len);
                a.velocity = a.velocity.max(b.velocity);
            }
            same
        });
        for i in 0..notes.len() {
            let next = notes[i + 1..].iter().find(|m| m.midi == notes[i].midi).map(|m| m.step);
            if let Some(next) = next {
                notes[i].len = notes[i].len.min(next - notes[i].step).max(1);
            }
        }
        // Legato tails: a note that still holds for its last step when the
        // next note of the same line starts (similar loudness, less than an
        // octave away) ends there, so fast lines stay in one column.
        for i in 0..notes.len() {
            let (st, en, midi, vel) = (notes[i].step, notes[i].step + notes[i].len, notes[i].midi, notes[i].velocity);
            if notes[i].len < 2 {
                continue;
            }
            let cut = notes.iter().any(|m| {
                m.step + 1 == en && m.step > st && m.midi != midi && m.midi.abs_diff(midi) < 12 && m.velocity.abs_diff(vel) <= 15
            });
            if cut {
                notes[i].len -= 1;
            }
        }
        let end = notes.iter().map(|n| n.step + n.len).max().unwrap_or(0);
        let mut per_step: std::collections::BTreeMap<usize, Vec<f32>> = Default::default();
        for b in &self.bends {
            let s = snap_to_grid(b.time, tempo, pos).0 - base;
            if s >= 0 {
                per_step.entry(s as usize).or_default().push(b.cents);
            }
        }
        let bends = per_step
            .into_iter()
            .map(|(s, mut v)| {
                v.sort_by(f32::total_cmp);
                (s, quantise_bend(v[v.len() / 2]))
            })
            .collect();
        MelodyGrid { notes, bends, bars: drums.bars().max(end.div_ceil(STEPS_PER_BAR)).max(1) }
    }
}

impl MelodyGrid {
    /// The notes of `bars` bars from `start_bar`, as played.
    pub fn bar_range(&self, start_bar: usize, bars: usize) -> MelodyPattern {
        let start = (start_bar * STEPS_PER_BAR) as isize;
        let len = bars * STEPS_PER_BAR;
        let inside: Vec<(isize, MelodyGridNote)> = self
            .notes
            .iter()
            .map(|n| (n.step as isize - start, *n))
            .filter(|(rel, n)| *rel < len as isize && rel + n.len as isize > 0)
            .collect();
        let mut p = MelodyPattern::from_notes(len, &inside);
        let start = start as usize;
        for (&s, &c) in self.bends.range(start..start + len) {
            p.bend[s - start] = Some(c);
        }
        p
    }

    /// The typical loop of `bars` bars: a pitch is kept on a step when it
    /// starts there in at least half of the loops, with the median velocity
    /// and length.
    pub fn typical_loop(&self, bars: usize) -> MelodyPattern {
        let bars = bars.max(1);
        let len = bars * STEPS_PER_BAR;
        let loops = (self.bars / bars).max(1);
        let mut seen: std::collections::BTreeMap<(usize, u8), Vec<MelodyGridNote>> = Default::default();
        for n in &self.notes {
            if n.step < loops * len {
                seen.entry((n.step % len, n.midi)).or_default().push(*n);
            }
        }
        let mut keep = Vec::new();
        for ((step, midi), v) in seen {
            if v.len() * 2 < loops {
                continue;
            }
            let mut vels: Vec<u8> = v.iter().map(|n| n.velocity).collect();
            let mut lens: Vec<usize> = v.iter().map(|n| n.len).collect();
            vels.sort_unstable();
            lens.sort_unstable();
            let n = MelodyGridNote { step, len: lens[lens.len() / 2].min(len - step), midi, velocity: vels[vels.len() / 2] };
            keep.push((step as isize, n));
        }
        let mut p = MelodyPattern::from_notes(len, &keep);
        // Bend: the median of the loops where it was measured, kept when
        // measured in at least half of the loops.
        let mut seen: Vec<Vec<i16>> = vec![Vec::new(); len];
        for (&s, &c) in &self.bends {
            if s < loops * len {
                seen[s % len].push(c);
            }
        }
        for (s, v) in seen.iter_mut().enumerate() {
            if !v.is_empty() && v.len() * 2 >= loops {
                p.bend[s] = Some(median_i16(v));
            }
        }
        p
    }
}
