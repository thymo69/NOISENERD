//! Standard MIDI File (type 0) writer for drum, bass, melody and vocal patterns.

use crate::analysis::bass::BassPattern;
use crate::analysis::drums::{DrumPattern, LANES};
use crate::analysis::melody::MelodyPattern;

pub const PPQ: u32 = 480;
const DRUM_TICKS: u32 = 60; // a 32nd note
const DRUM_CHANNEL: u8 = 9; // MIDI channel 10
const BASS_CHANNEL: u8 = 0; // MIDI channel 1
const MELODY_CHANNEL: u8 = 1; // MIDI channel 2
const VOCAL_CHANNEL: u8 = 2; // MIDI channel 3
const STRAIGHT: [f32; 4] = [0.0, 0.25, 0.5, 0.75];

fn vlq(mut v: u32, out: &mut Vec<u8>) {
    let mut bytes = vec![(v & 0x7F) as u8];
    v >>= 7;
    while v > 0 {
        bytes.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    out.extend(bytes.iter().rev());
}

/// Tick of a 16th step. `positions` are the four step positions inside a beat
/// (use `[0.0, 0.25, 0.5, 0.75]` for a straight grid).
pub fn step_tick(step: usize, positions: &[f32; 4]) -> u32 {
    let beat = (step / 4) as u32;
    beat * PPQ + (positions[step % 4] * PPQ as f32).round() as u32
}

/// One note for the writer, in ticks.
#[derive(Clone, Copy, Debug)]
pub struct MidiNote {
    pub on: u32,
    pub off: u32,
    pub key: u8,
    pub velocity: u8,
}

/// Write notes on one channel (0-15) as a MIDI file, with tempo and 4/4.
/// The track ends at tick `end` (or at the last event).
pub fn notes_to_smf(notes: &[MidiNote], channel: u8, bpm: f32, end: u32, name: &str) -> Vec<u8> {
    let ch = channel & 0x0F;
    // (tick, order, bytes): note-offs sort before note-ons at the same tick.
    let mut events: Vec<(u32, u8, [u8; 3])> = Vec::new();
    for n in notes {
        events.push((n.on, 1, [0x90 | ch, n.key & 0x7F, n.velocity.clamp(1, 127)]));
        events.push((n.off.max(n.on + 1), 0, [0x80 | ch, n.key & 0x7F, 0]));
    }
    events.sort_by_key(|e| (e.0, e.1));

    let mut track = Vec::new();
    // Track name
    vlq(0, &mut track);
    track.extend([0xFF, 0x03]);
    vlq(name.len() as u32, &mut track);
    track.extend(name.as_bytes());
    // Tempo
    let uspq = (60_000_000.0 / bpm.max(1.0)).round() as u32;
    vlq(0, &mut track);
    track.extend([0xFF, 0x51, 0x03, (uspq >> 16) as u8, (uspq >> 8) as u8, uspq as u8]);
    // Time signature 4/4
    vlq(0, &mut track);
    track.extend([0xFF, 0x58, 0x04, 0x04, 0x02, 0x18, 0x08]);

    let mut last = 0;
    for (t, _, bytes) in &events {
        vlq(t - last, &mut track);
        track.extend(bytes);
        last = *t;
    }
    let end = end.max(last);
    vlq(end - last, &mut track);
    track.extend([0xFF, 0x2F, 0x00]);

    let mut out = Vec::with_capacity(track.len() + 22);
    out.extend(b"MThd");
    out.extend(6u32.to_be_bytes());
    out.extend(0u16.to_be_bytes()); // format 0
    out.extend(1u16.to_be_bytes()); // one track
    out.extend((PPQ as u16).to_be_bytes());
    out.extend(b"MTrk");
    out.extend((track.len() as u32).to_be_bytes());
    out.extend(track);
    out
}

/// Write a drum pattern as a MIDI file on channel 10 with General MIDI notes.
pub fn drums_to_smf(pattern: &DrumPattern, bpm: f32, positions: &[f32; 4], name: &str) -> Vec<u8> {
    let mut notes = Vec::new();
    for (step, cell) in pattern.cells.iter().enumerate() {
        let t = step_tick(step, positions);
        for lane in LANES {
            if let Some(vel) = cell[lane.index()] {
                notes.push(MidiNote { on: t, off: t + DRUM_TICKS, key: lane.gm_note(), velocity: vel });
            }
        }
    }
    notes_to_smf(&notes, DRUM_CHANNEL, bpm, step_tick(pattern.steps(), &STRAIGHT), name)
}

/// Write a bass pattern as a MIDI file on channel 1.
pub fn bass_to_smf(pattern: &BassPattern, bpm: f32, positions: &[f32; 4], name: &str) -> Vec<u8> {
    let notes: Vec<MidiNote> = pattern
        .notes()
        .iter()
        .map(|n| MidiNote {
            on: step_tick(n.step, positions),
            off: step_tick(n.step + n.len, positions),
            key: n.midi,
            velocity: n.velocity,
        })
        .collect();
    notes_to_smf(&notes, BASS_CHANNEL, bpm, step_tick(pattern.steps(), &STRAIGHT), name)
}

/// Write a melody pattern (all voices) as a MIDI file on channel 2.
pub fn melody_to_smf(pattern: &MelodyPattern, bpm: f32, positions: &[f32; 4], name: &str) -> Vec<u8> {
    pattern_to_smf(pattern, MELODY_CHANNEL, bpm, positions, name)
}

/// Write the vocal line as a MIDI file on channel 3.
pub fn vocal_to_smf(pattern: &MelodyPattern, bpm: f32, positions: &[f32; 4], name: &str) -> Vec<u8> {
    pattern_to_smf(pattern, VOCAL_CHANNEL, bpm, positions, name)
}

fn pattern_to_smf(pattern: &MelodyPattern, channel: u8, bpm: f32, positions: &[f32; 4], name: &str) -> Vec<u8> {
    let notes: Vec<MidiNote> = pattern
        .notes()
        .iter()
        .map(|n| MidiNote {
            on: step_tick(n.step, positions),
            off: step_tick(n.step + n.len, positions),
            key: n.midi,
            velocity: n.velocity,
        })
        .collect();
    notes_to_smf(&notes, channel, bpm, step_tick(pattern.steps(), &STRAIGHT), name)
}
