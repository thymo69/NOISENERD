//! Build a NerdSEQ project (.NRD) from the drum, bass and melody patterns.
//!
//! Tracks are found by type in the template: drums go to the first
//! Trigger16 track, bass to the first Internal CV/Gate track on the modular
//! outputs, and melody (with chords, up to 4 notes) to the first MIDI track.
//! The melody also goes, as one note at a time, to the next CV/Gate track
//! on the modular outputs (if the template has one). The vocal line goes
//! to the next MIDI track after the melody (track 7 in the built-in template).

use std::collections::HashMap;

use anyhow::{Result, bail};

use crate::analysis::bass::{BassCell, BassPattern};
use crate::analysis::drums::{DrumPattern, LANE_COUNT};
use crate::analysis::melody::{MelodyCell, MelodyPattern, VOICES};
use crate::nrd::{self, COLS, EMPTY, NOTE_OFF, PATTERNS, Project, ROWS, Rows, SONG_ROWS, track_type};

/// Built-in template, an empty project saved on the NerdSEQ: track 1
/// Trigger16 on NSA1, track 2 CV/Gate (modular), track 3 MIDI channel 1,
/// tracks 4-6 CV/Gate, tracks 7-8 MIDI.
const DEFAULT_TEMPLATE: &[u8] = include_bytes!("../templates/NNDEFAULT.NRD");

/// Trigger value for a drum hit: 0x40, the NerdSEQ default (20 ms). Shorter
/// triggers are too short for some modules.
pub const TRIGGER: u8 = 0x40;
/// Trigger column: gate on (stays on).
pub const GATE_ON: u8 = 0xFE;
/// Trigger column: gate off 10 ms, then on (stays on). Retriggers the
/// envelope when a note follows another note without a pause.
pub const GATE_RETRIGGER: u8 = 0x02;
/// Trigger column: gate off.
pub const GATE_OFF: u8 = 0x00;
/// Trigger column: roll of n hits in one step (E2 = 2 … E8 = 8).
pub const RATCHET: u8 = 0xE0;
/// Trigger column: trigger of n ticks (D0 = 1 tick … DF = 16 ticks).
pub const TICKS: u8 = 0xD0;
/// Trigger16 lanes for ghost notes (quiet hits): snare, kick, closed hat.
/// Lanes 1-4 are kick, snare, closed hat, open hat.
pub const GHOST_LANES: [Option<usize>; LANE_COUNT] = [Some(5), Some(4), Some(6), None];
/// Hits below this velocity (about 45 %) are ghost notes.
pub const GHOST_VELOCITY: u8 = 57;
/// CV/Gate FX command: Glide CV, and the glide amount used for slides.
pub const FX_GLIDE_CV: u8 = 0x01;
pub const SLIDE_GLIDE: u16 = 0x040;

pub fn default_template() -> Project {
    Project::parse(DEFAULT_TEMPLATE).expect("built-in template is valid")
}

/// The song to write: one drum, bass and melody pattern per song row.
#[derive(Clone, Default)]
pub struct Song {
    pub drums: Vec<DrumPattern>,
    pub bass: Vec<BassPattern>,
    pub melody: Vec<MelodyPattern>,
    /// The sung line, one note at a time (empty: no vocal track).
    pub vocal: Vec<MelodyPattern>,
    pub bpm: f32,
    /// Groove values, repeated down the groove column (for example [7, 5]).
    pub groove: Vec<u8>,
    /// Mono melody on CV/Gate: true keeps the highest note when notes
    /// overlap, false the lowest.
    pub melody_cv_high: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub drum_track: Option<usize>,
    pub bass_track: Option<usize>,
    pub melody_track: Option<usize>,
    pub melody_cv_track: Option<usize>,
    pub vocal_track: Option<usize>,
    pub patterns: usize,
    pub song_rows: usize,
    pub bpm: u16,
}

impl Report {
    pub fn summary(&self) -> String {
        let t = |o: Option<usize>| o.map_or("-".into(), |t| format!("track {}", t + 1));
        format!(
            "drums on {} (Trigger16), bass on {} (CV/Gate), melody on {} (MIDI) and {} (CV/Gate), vocal on {} (MIDI), {} patterns, {} song rows, {} BPM",
            t(self.drum_track),
            t(self.bass_track),
            t(self.melody_track),
            t(self.melody_cv_track),
            t(self.vocal_track),
            self.patterns,
            self.song_rows,
            self.bpm
        )
    }
}

fn groove_at(groove: &[u8], row: usize) -> u8 {
    if groove.is_empty() { 6 } else { groove[row % groove.len()] }
}

/// Trigger16 pattern. Lanes 1-4: kick, snare, closed hat, open hat.
/// Lanes 5-7: ghost snare, ghost kick, ghost closed hat (quiet hits).
/// A roll inside one step is a ratchet (E2-E8).
pub fn drum_rows(p: &DrumPattern, groove: &[u8]) -> Rows {
    let mut rows: Rows = [[EMPTY; COLS]; ROWS];
    for (i, row) in rows.iter_mut().enumerate() {
        row[18] = 0; // drum matrix
        row[19] = 0;
        row[20] = groove_at(groove, i);
        let Some(cell) = p.cells.get(i) else { continue };
        for lane in 0..LANE_COUNT {
            let Some(vel) = cell[lane] else { continue };
            let count = p.counts.get(i).map_or(1, |c| c[lane]);
            let col = match GHOST_LANES[lane] {
                Some(g) if vel < GHOST_VELOCITY => g,
                _ => lane,
            };
            row[col] = if count >= 2 { RATCHET + count.min(8) } else { TRIGGER };
        }
    }
    rows
}

/// Internal CV/Gate pattern. Note column: the note, or note off. Trigger
/// column: gate on at a note (off-and-on when it follows another note), a
/// gate of n ticks for a short note, nothing for a slide (the gate stays
/// on), gate off at the note off. MOD column (two bytes, 000-FFF):
/// velocity. FX1: Glide CV on slides, and glide 0 on the next note.
pub fn bass_rows(p: &BassPattern, groove: &[u8]) -> Rows {
    let mut rows: Rows = [[EMPTY; COLS]; ROWS];
    let mut sounding = false;
    let mut gliding = false;
    for (i, row) in rows.iter_mut().enumerate() {
        row[20] = groove_at(groove, i);
        match p.cells.get(i) {
            Some(BassCell::Note { midi, velocity, slide, ticks }) => {
                row[0] = midi.saturating_sub(12).min(120); // NerdSEQ 0 = C-0 = MIDI 12
                let slide = *slide && sounding;
                row[3] = match ticks {
                    _ if slide => EMPTY,
                    Some(t) => TICKS + (t.clamp(&1, &16) - 1),
                    // Row 00: the previous pattern can still hold a note.
                    None if sounding || i == 0 => GATE_RETRIGGER,
                    None => GATE_ON,
                };
                let m = mod_value(*velocity);
                // Little endian: low byte first (seen in a pattern the NerdSEQ saved).
                row[4] = (m & 0xFF) as u8;
                row[5] = (m >> 8) as u8;
                if slide || gliding {
                    let g = if slide { SLIDE_GLIDE } else { 0 };
                    row[8] = FX_GLIDE_CV;
                    row[9] = (g >> 8) as u8;
                    row[10] = (g & 0xFF) as u8;
                }
                gliding = slide;
                sounding = ticks.is_none();
            }
            Some(BassCell::Off) => {
                row[0] = NOTE_OFF;
                row[3] = GATE_OFF;
                sounding = false;
            }
            Some(BassCell::Hold) => {}
            _ => sounding = false,
        }
    }
    rows
}

/// MIDI track pattern. Note columns 1-4 (columns 0, 2, 4, 6): the note
/// (NerdSEQ C-0 = MIDI 12) or note off. Velocity columns (1, 3, 5, 7):
/// 01-7F. A new note in a column ends the note before it, so a note off is
/// written only where a pause follows. Voice 1 holds the highest note when
/// notes start together.
///
/// With `pitch_bend` (the song bends somewhere), FX1 gets Pitchbend (PBND)
/// where the bend changes, and back to the centre (2000) at the first note
/// of the pattern and at notes after a bend. The bend range is the synth's
/// (most use ±2 semitones, which this assumes).
pub fn melody_rows(p: &MelodyPattern, groove: &[u8], pitch_bend: bool) -> Rows {
    let mut rows: Rows = [[EMPTY; COLS]; ROWS];
    let mut last: Option<i16> = None;
    for (i, row) in rows.iter_mut().enumerate() {
        row[20] = groove_at(groove, i);
        let Some(cells) = p.rows.get(i) else { continue };
        let starts = cells.iter().any(|c| matches!(c, MelodyCell::Note { .. }));
        let want = match p.bend.get(i).copied().flatten() {
            Some(c) => Some(c),
            None if starts => Some(0),
            None => None,
        };
        if pitch_bend && let Some(c) = want && last != Some(c) {
            let v = pitch_bend_value(c);
            row[9] = FX_PITCHBEND;
            row[10] = (v >> 8) as u8;
            row[11] = (v & 0xFF) as u8;
            last = Some(c);
        }
        for v in 0..VOICES {
            match cells[v] {
                MelodyCell::Note { midi, velocity } => {
                    row[2 * v] = midi.saturating_sub(12).min(120);
                    row[2 * v + 1] = velocity.clamp(1, 127);
                }
                MelodyCell::Off => row[2 * v] = NOTE_OFF,
                MelodyCell::Hold | MelodyCell::Empty => {}
            }
        }
    }
    rows
}

/// The melody one note at a time, as a bass pattern, so that it is written
/// like the bass (note, gate, velocity in MOD). Where notes overlap, the
/// highest (`high`) or lowest sounding note plays; when it ends, a note that
/// still plays takes over.
pub fn melody_mono(p: &MelodyPattern, high: bool) -> BassPattern {
    let mut voice: [Option<(u8, u8, usize)>; VOICES] = [None; VOICES]; // midi, velocity, start row
    let mut prev: Option<(usize, usize)> = None; // voice, start row
    let mut cells = Vec::with_capacity(p.rows.len());
    for (i, row) in p.rows.iter().enumerate() {
        for v in 0..VOICES {
            match row[v] {
                MelodyCell::Note { midi, velocity } => voice[v] = Some((midi, velocity, i)),
                MelodyCell::Hold => {}
                MelodyCell::Off | MelodyCell::Empty => voice[v] = None,
            }
        }
        let pick = (0..VOICES)
            .filter_map(|v| voice[v].map(|(m, vel, s)| (m, vel, s, v)))
            .max_by_key(|&(m, _, s, v)| (if high { m as i16 } else { -(m as i16) }, s, std::cmp::Reverse(v)));
        cells.push(match (pick, prev) {
            (Some((_, _, s, v)), Some(pv)) if pv == (v, s) => BassCell::Hold,
            (Some((midi, velocity, _, _)), _) => BassCell::Note { midi, velocity, slide: false, ticks: None },
            (None, Some(_)) => BassCell::Off,
            (None, None) => BassCell::Empty,
        });
        prev = pick.map(|(_, _, s, v)| (v, s));
    }
    BassPattern { cells }
}

/// MIDI track FX command: Pitchbend (0000-3FFF, 2000 = centre).
pub const FX_PITCHBEND: u8 = 0x00;
/// Pitch bend range of the synth, in cents (±2 semitones).
pub const BEND_RANGE_CENTS: f32 = 200.0;

/// Cents to a pitch bend value (2000 = no bend).
pub fn pitch_bend_value(cents: i16) -> u16 {
    (0x2000 as f32 + cents as f32 / BEND_RANGE_CENTS * 8192.0).round().clamp(0.0, 0x3FFF as f32) as u16
}

/// Velocity 1-127 to a MOD value 0x020-0xFE0 (0-10 V range), in 8 levels
/// so that bars with small velocity changes can share one pattern.
pub fn mod_value(velocity: u8) -> u16 {
    let level = (velocity.clamp(1, 127) as u16 * 8).div_ceil(127); // 1..=8
    (level * 0x200 - 0x20).min(0xFFF)
}

/// Write the song into a copy of `template`. The template's song and
/// patterns are replaced; track setup and all settings stay.
pub fn build(template: &Project, song: &Song) -> Result<(Project, Report)> {
    let mut p = template.clone();
    p.clear_song();
    let drum_track = p.track_of_type(track_type::TRIGGER16);
    let bass_track = (0..nrd::TRACKS)
        .find(|&t| p.track_type[t] == track_type::CV_GATE && p.track_assignment[t] == 0);
    let melody_track = p.track_of_type(track_type::MIDI);
    let melody_cv_track = bass_track.and_then(|b| {
        (b + 1..nrd::TRACKS).find(|&t| p.track_type[t] == track_type::CV_GATE && p.track_assignment[t] == 0)
    });
    let vocal_track = melody_track.and_then(|m| (m + 1..nrd::TRACKS).find(|&t| p.track_type[t] == track_type::MIDI));
    if drum_track.is_none() && !song.drums.is_empty() {
        bail!("the template has no Trigger16 track for the drums");
    }
    if bass_track.is_none() && !song.bass.is_empty() {
        bail!("the template has no CV/Gate track on the modular outputs for the bass");
    }
    let has_melody = song.melody.iter().any(|m| m.rows.iter().flatten().any(|c| *c != MelodyCell::Empty));
    if melody_track.is_none() && has_melody {
        bail!("the template has no MIDI track for the melody");
    }
    let has_vocal = song.vocal.iter().any(|m| m.rows.iter().flatten().any(|c| *c != MelodyCell::Empty));
    if vocal_track.is_none() && has_vocal {
        bail!("the template has no second MIDI track for the vocal");
    }
    let pitch_bend = song.melody.iter().any(|m| m.has_bend());
    let vocal_bend = song.vocal.iter().any(|m| m.has_bend());
    let rows = song.drums.len().max(song.bass.len()).max(song.melody.len()).max(song.vocal.len());
    if rows > SONG_ROWS {
        bail!("the song needs {rows} song rows; the NerdSEQ has {SONG_ROWS}. Use longer patterns or the loop.");
    }

    let mut used: HashMap<(u8, Rows, u8), usize> = HashMap::new();
    let mut next = 0usize;
    let mut counts = [0usize; 5];
    let mut add = |p: &mut Project, ty: u8, rows: Rows, len: usize, kind: usize| -> Result<u8> {
        let len = len.clamp(1, ROWS) as u8;
        if let Some(&i) = used.get(&(ty, rows, len)) {
            return Ok(i as u8);
        }
        if next >= PATTERNS {
            bail!("the song needs more than {PATTERNS} different patterns. Use longer patterns or the loop.");
        }
        let i = next;
        next += 1;
        let label = ["DRUM", "BASS", "MELO", "MECV", "VOCL"][kind];
        p.patterns[i] = nrd::Pattern {
            name: nrd::pattern_name(&format!("{label}{:02X}", counts[kind])),
            length: len,
            clock: 9,
            rows: Some(Box::new(rows)),
        };
        counts[kind] += 1;
        p.set_pattern_nsa(i, ty);
        used.insert((ty, rows, len), i);
        Ok(i as u8)
    };

    for r in 0..rows {
        if let (Some(t), Some(d)) = (drum_track, song.drums.get(r)) {
            let i = add(&mut p, track_type::TRIGGER16, drum_rows(d, &song.groove), d.steps(), 0)?;
            p.song[r][t] = i;
        }
        if let (Some(t), Some(b)) = (bass_track, song.bass.get(r)) {
            let i = add(&mut p, track_type::CV_GATE, bass_rows(b, &song.groove), b.steps(), 1)?;
            p.song[r][t] = i;
        }
        if let (Some(t), Some(m)) = (melody_track, song.melody.get(r))
            && has_melody
        {
            let i = add(&mut p, track_type::MIDI, melody_rows(m, &song.groove, pitch_bend), m.steps(), 2)?;
            p.song[r][t] = i;
        }
        if let (Some(t), Some(m)) = (melody_cv_track, song.melody.get(r))
            && has_melody
        {
            let mono = melody_mono(m, song.melody_cv_high);
            let i = add(&mut p, track_type::CV_GATE, bass_rows(&mono, &song.groove), m.steps(), 3)?;
            p.song[r][t] = i;
        }
        if let (Some(t), Some(m)) = (vocal_track, song.vocal.get(r))
            && has_vocal
        {
            let i = add(&mut p, track_type::MIDI, melody_rows(m, &song.groove, vocal_bend), m.steps(), 4)?;
            p.song[r][t] = i;
        }
    }
    let bpm = song.bpm.round().clamp(20.0, 500.0) as u16;
    p.set_bpm(bpm);
    Ok((p, Report {
        drum_track,
        bass_track,
        melody_track,
        melody_cv_track,
        vocal_track: vocal_track.filter(|_| has_vocal),
        patterns: next,
        song_rows: rows,
        bpm,
    }))
}

/// A NerdSEQ file name (8.3) made from the song name and the tempo:
/// letters and digits only, upper case, for example "NAS1135.NRD".
pub fn file_name(stem: &str, bpm: f32) -> String {
    let bpm = (bpm.round().clamp(20.0, 500.0) as u16).to_string();
    let s: String = stem
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_uppercase())
        .take(8 - bpm.len())
        .collect();
    format!("{}{bpm}.NRD", if s.is_empty() { "NN" } else { &s })
}
