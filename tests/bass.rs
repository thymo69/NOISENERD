//! Bass line and key tests on synthetic audio.

mod common;

use common::{Inst, SR, add_chord, render, render_bass};
use noisenerd::analysis::bass::{self, BassCell, note_name};
use noisenerd::analysis::key::{self, Key};
use noisenerd::audio::AudioClip;
use noisenerd::{analysis, midi};

fn drum_bar() -> Vec<(usize, Inst, f32)> {
    let mut p = vec![(0, Inst::Kick, 0.8), (10, Inst::Kick, 0.8), (4, Inst::Snare, 0.7), (12, Inst::Snare, 0.7)];
    for s in (0..16).step_by(2) {
        p.push((s, Inst::Hat, 0.35));
    }
    p
}

/// E1 (3 steps), rest, E1, G1, A1 (4 steps), D2, B1. Legato from step 4 on.
fn bass_bar(_bar: usize) -> Vec<(usize, usize, u8, f32)> {
    vec![(0, 3, 28, 0.8), (4, 2, 28, 0.7), (6, 2, 31, 0.7), (8, 4, 33, 0.8), (12, 2, 38, 0.7), (14, 2, 35, 0.7)]
}

const EXPECT: &str = "E-1 === === off E-1 === G-1 === A-1 === === === D-2 === B-1 ===";

fn clip(samples: Vec<f32>) -> AudioClip {
    AudioClip { name: "synthetic".into(), samples, sample_rate: SR, source_channels: 1 }
}

#[test]
fn note_names() {
    assert_eq!(note_name(60), "C-4");
    assert_eq!(note_name(28), "E-1");
    assert_eq!(note_name(37), "C#2");
}

#[test]
fn bass_stem_typical_loop() {
    let drums = render(110.0, 8, 0.5, 0, &drum_bar());
    let a = analysis::analyze(&drums);
    let bass = render_bass(110.0, 0.5, drums.samples.len(), 8, bass_bar);
    let line = bass::track(&clip(bass), true);
    let t = a.tempo.as_ref().unwrap();
    let d = a.drums.as_ref().unwrap();
    let grid = line.to_grid(t, d);
    let p = grid.typical_loop(1);
    assert_eq!(p.text(), EXPECT, "notes {:?}", line.notes);
    assert!(line.tuning.abs() < 0.1, "tuning {}", line.tuning);
    // Every bar is the same, so each bar played matches too.
    for bar in 0..7 {
        assert_eq!(grid.bar_range(bar, 1).text(), EXPECT, "bar {bar} notes {:?}", &line.notes[..12]);
    }
}

#[test]
fn bass_swing_and_detune() {
    // 62% swung 16ths, bass tuned 30 cents flat.
    let drums = render(96.0, 8, 0.62, 0, &drum_bar());
    let a = analysis::analyze(&drums);
    let notes = |_bar: usize| vec![(0, 2, 33, 0.8), (3, 1, 33, 0.6), (6, 2, 36, 0.7), (10, 2, 40, 0.7), (13, 3, 31, 0.7)];
    let raw = render_bass(96.0, 0.62, drums.samples.len(), 8, notes);
    // Detune by resampling 30 cents up in time (plays lower).
    let r = 2f32.powf(0.3 / 12.0);
    let detuned: Vec<f32> = (0..raw.len())
        .map(|i| {
            let x = i as f32 / r;
            let k = x as usize;
            let f = x - k as f32;
            raw.get(k).copied().unwrap_or(0.0) * (1.0 - f) + raw.get(k + 1).copied().unwrap_or(0.0) * f
        })
        .collect();
    // Time is stretched too, so build the tempo grid from stretched drums.
    let _ = a;
    let stretched: Vec<f32> = (0..drums.samples.len())
        .map(|i| drums.samples.get((i as f32 / r) as usize).copied().unwrap_or(0.0))
        .collect();
    let a = analysis::analyze(&clip(stretched));
    let line = bass::track(&clip(detuned), true);
    assert!((line.tuning + 0.3).abs() < 0.08, "tuning {}", line.tuning);
    let grid = line.to_grid(a.tempo.as_ref().unwrap(), a.drums.as_ref().unwrap());
    assert_eq!(
        grid.typical_loop(1).text(),
        "A-1 === off A-1 off ... C-2 === off ... E-2 === off G-1 === ===",
        "notes {:?}",
        line.notes
    );
}

#[test]
fn bass_in_full_mix() {
    let drums = render(110.0, 8, 0.5, 0, &drum_bar());
    let bass = render_bass(110.0, 0.5, drums.samples.len(), 8, bass_bar);
    let mix: Vec<f32> = drums.samples.iter().zip(&bass).map(|(a, b)| a + b).collect();
    let mix = clip(mix);
    let a = analysis::analyze(&mix);
    let line = bass::track(&mix, false);
    let grid = line.to_grid(a.tempo.as_ref().unwrap(), a.drums.as_ref().unwrap());
    let p = grid.typical_loop(1);
    // The pitches at the note starts must be right, even if kicks add noise.
    for (i, want) in [(0, 28), (4, 28), (6, 31), (8, 33), (12, 38), (14, 35)] {
        match p.cells[i] {
            BassCell::Note { midi, .. } => assert_eq!(midi, want, "step {i}: {}", p.text()),
            c => panic!("step {i}: {c:?} in {}", p.text()),
        }
    }
}

#[test]
fn bass_midi_round_trip() {
    let drums = render(110.0, 4, 0.5, 0, &drum_bar());
    let a = analysis::analyze(&drums);
    let bass = render_bass(110.0, 0.5, drums.samples.len(), 4, bass_bar);
    let line = bass::track(&clip(bass), true);
    let p = line.to_grid(a.tempo.as_ref().unwrap(), a.drums.as_ref().unwrap()).typical_loop(1);
    let bytes = midi::bass_to_smf(&p, 110.0, &[0.0, 0.25, 0.5, 0.75], "bass");
    let smf = midly::Smf::parse(&bytes).unwrap();
    let mut tick = 0u32;
    let mut on = Vec::new();
    for ev in &smf.tracks[0] {
        tick += ev.delta.as_int();
        if let midly::TrackEventKind::Midi { channel, message: midly::MidiMessage::NoteOn { key, vel } } = ev.kind
            && vel > 0
        {
            assert_eq!(channel.as_int(), 0);
            on.push((tick / 120, key.as_int()));
        }
    }
    assert_eq!(on, vec![(0, 28), (4, 28), (6, 31), (8, 33), (12, 38), (14, 35)]);
}

fn chords(progression: &[&[u8]]) -> AudioClip {
    let mut buf = vec![0f32; (SR as f32 * 1.2 * progression.len() as f32 * 3.0) as usize];
    for rep in 0..3 {
        for (i, c) in progression.iter().enumerate() {
            let t = 1.2 * (rep * progression.len() + i) as f32;
            add_chord(&mut buf, t, 1.15, c, 0.2);
            add_chord(&mut buf, t, 1.15, &[c[0] - 12], 0.25);
        }
    }
    clip(buf)
}

#[test]
fn key_a_minor() {
    let c = chords(&[&[57, 60, 64], &[62, 65, 69], &[52, 56, 59], &[57, 60, 64]]);
    let k = key::estimate_key(&c, None).unwrap();
    assert_eq!(k.key, Key { tonic: 9, minor: true }, "{} chroma {:?}", k.name(), k.chroma);
}

#[test]
fn key_c_major() {
    let c = chords(&[&[60, 64, 67], &[53, 57, 60], &[55, 59, 62], &[60, 64, 67]]);
    let k = key::estimate_key(&c, None).unwrap();
    assert_eq!(k.key, Key { tonic: 0, minor: false }, "{} chroma {:?}", k.name(), k.chroma);
}

#[test]
fn key_ignores_detune() {
    // C major progression, all notes 35 cents sharp: still C major.
    let mut c = chords(&[&[60, 64, 67], &[53, 57, 60], &[55, 59, 62], &[60, 64, 67]]);
    let r = 2f32.powf(0.35 / 12.0);
    let s = c.samples.clone();
    c.samples = (0..(s.len() as f32 / r) as usize).map(|i| s[((i as f32 * r) as usize).min(s.len() - 1)]).collect();
    let k = key::estimate_key(&c, None).unwrap();
    assert_eq!(k.key, Key { tonic: 0, minor: false }, "{}", k.name());
}
