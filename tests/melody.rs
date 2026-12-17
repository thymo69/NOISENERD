//! Melody and chords: the note model, the grid in 4 voices and the MIDI
//! track in the NerdSEQ project.

mod common;

use common::{Inst, SR, add_chord, render};
use noisenerd::analysis::melody::{self, MelodyCell};
use noisenerd::analysis::{self};
use noisenerd::audio::AudioClip;
use noisenerd::export::{self, Song};
use noisenerd::nrd::{self, Project, track_type};

fn read_f32(name: &str) -> Vec<f32> {
    let b = std::fs::read(format!("tests/data/basic_pitch/{name}")).unwrap();
    b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// The model in tract gives the same output as onnxruntime (reference made
/// with basic-pitch 0.4.0: C4, then E4 + G4).
#[test]
fn model_matches_reference() {
    let x = read_f32("ref_in.f32");
    let a = melody::run_window(&x).unwrap();
    for (name, got) in [
        ("ref_note.f32", a.note.iter().flatten().copied().collect::<Vec<_>>()),
        ("ref_onset.f32", a.onset.iter().flatten().copied().collect()),
        ("ref_contour.f32", a.contour.iter().flatten().copied().collect()),
    ] {
        let want = read_f32(name);
        assert_eq!(got.len(), want.len(), "{name}");
        let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 2e-3, "{name}: max error {err}");
    }
    let notes = melody::notes_from_activations(&a, &x, true).notes;
    let mut pitches: Vec<u8> = notes.iter().map(|n| n.midi).collect();
    pitches.sort_unstable();
    assert_eq!(pitches, vec![60, 64, 67], "{notes:?}");
}

const BPM: f32 = 110.0;
/// (step, steps, notes) of one bar: a lead line over two chords.
const BAR: [(usize, usize, &[u8]); 7] = [
    (0, 2, &[72]),
    (2, 2, &[74]),
    (4, 4, &[76]),
    (8, 2, &[79]),
    (12, 4, &[77]),
    (0, 6, &[60, 64, 67]),
    (8, 6, &[62, 65, 69]),
];

fn song() -> (AudioClip, AudioClip) {
    let mut drums = vec![(0, Inst::Kick, 0.8), (10, Inst::Kick, 0.8), (4, Inst::Snare, 0.7), (12, Inst::Snare, 0.7)];
    for s in (0..16).step_by(2) {
        drums.push((s, Inst::Hat, 0.35));
    }
    let clip = render(BPM, 8, 0.5, 0, &drums);
    let step = 60.0 / BPM / 4.0;
    let mut keys = vec![0f32; clip.samples.len()];
    for bar in 0..8 {
        for (s, len, notes) in BAR {
            let t = 0.15 + (bar * 16 + s) as f32 * step;
            let amp = if notes.len() == 1 { 0.25 } else { 0.12 };
            add_chord(&mut keys, t, len as f32 * step * 0.92, notes, amp);
        }
    }
    let keys = AudioClip { name: "keys".into(), samples: keys, sample_rate: SR, source_channels: 1 };
    (clip, keys)
}

#[test]
fn melody_and_chords_on_the_grid() {
    let (drums, keys) = song();
    let a = analysis::analyze(&drums);
    let (t, d) = (a.tempo.as_ref().unwrap(), a.drums.as_ref().unwrap());
    let m = melody::transcribe(&keys, true).unwrap();
    if std::env::var_os("NN_DEBUG").is_some() {
        for n in &m.notes {
            eprintln!("{:.3}-{:.3} {} {}", n.start, n.end, n.midi, n.velocity);
        }
    }
    let grid = m.to_grid(t, d);
    let p = grid.typical_loop(1);
    let mut got: Vec<(usize, usize, u8)> = p.notes().iter().map(|n| (n.step, n.len, n.midi)).collect();
    got.sort_unstable();
    let mut want: Vec<(usize, usize, u8)> =
        BAR.iter().flat_map(|&(s, len, notes)| notes.iter().map(move |&m| (s, len, m))).collect();
    want.sort_unstable();
    assert_eq!(got, want, "\n{}\n{}\n{}\n{}", p.voice_text(0), p.voice_text(1), p.voice_text(2), p.voice_text(3));
    // Voice 1 holds the lead (the highest note).
    assert_eq!(p.rows[0][0], MelodyCell::Note { midi: 72, velocity: p.notes()[0].velocity });
    assert!(matches!(p.rows[8][0], MelodyCell::Note { midi: 79, .. }));
    // The chord ends on step 6 with note offs.
    assert_eq!(p.rows[6][1..], [MelodyCell::Off; 3]);
    // Lead notes are louder than chord notes.
    let vel = |s: usize, midi: u8| p.notes().iter().find(|n| n.step == s && n.midi == midi).unwrap().velocity;
    assert!(vel(0, 72) > vel(0, 64), "lead {} chord {}", vel(0, 72), vel(0, 64));

    // MIDI track in the project.
    let song = Song {
        drums: vec![d.typical_loop(1)],
        bass: Vec::new(),
        melody: vec![p.clone()],
        bpm: t.bpm,
        groove: vec![6],
        melody_cv_high: true,
        vocal: vec![],
    };
    let (proj, report) = export::build(&export::default_template(), &song).unwrap();
    assert_eq!(report.melody_track, Some(2));
    let proj = Project::parse(&proj.to_bytes()).unwrap();
    let mp = proj.song[0][2] as usize;
    assert_eq!(proj.pattern_nsa(mp), track_type::MIDI);
    let r = proj.patterns[mp].rows.as_ref().unwrap();
    // Row 00: lead C-5 (MIDI 72 = NerdSEQ 60), then G, E, C of the chord.
    assert_eq!([r[0][0], r[0][2], r[0][4], r[0][6]], [60, 55, 52, 48]);
    for c in [1, 3, 5, 7] {
        assert!((1..=0x7F).contains(&r[0][c]), "velocity column {c}: {:02X}", r[0][c]);
    }
    // Held rows stay empty; note offs on row 06 in columns 2-4.
    assert_eq!(r[1][0], nrd::EMPTY);
    assert_eq!([r[6][2], r[6][4], r[6][6]], [nrd::NOTE_OFF; 3]);
    assert_eq!(r[6][3], nrd::EMPTY);
    // Program change, FX, patch and table are empty; groove on every row.
    assert!(r[0][8..20].iter().all(|&b| b == nrd::EMPTY));
    assert_eq!(r[5][20], 6);

    // Mono melody on the next CV/Gate track (track 4): note, gate, MOD.
    assert_eq!(report.melody_cv_track, Some(3));
    let cv = |high: bool| {
        let (proj, _) = export::build(&export::default_template(), &Song { melody_cv_high: high, ..song.clone() }).unwrap();
        let proj = Project::parse(&proj.to_bytes()).unwrap();
        let i = proj.song[0][3] as usize;
        assert_eq!(proj.pattern_nsa(i), track_type::CV_GATE);
        *proj.patterns[i].rows.clone().unwrap()
    };
    for (high, note) in [(true, 60), (false, 48)] {
        let r = cv(high);
        assert_eq!(r[0][0], note, "high {high}");
        assert_eq!(r[0][3], export::GATE_RETRIGGER, "gate on row 00");
        let m = r[0][4] as u16 | (r[0][5] as u16) << 8;
        assert!((0x020..=0xFE0).contains(&m), "MOD {m:03X}");
        for (i, row) in r.iter().enumerate().take(p.steps()) {
            if row[0] != nrd::EMPTY && row[0] != nrd::NOTE_OFF {
                assert!(row[3] != nrd::EMPTY && row[4] != nrd::EMPTY, "row {i}: note without gate or MOD");
            }
        }
    }
}

/// A lead that bends up 60 cents in the middle of a long note: the bend
/// shows on the grid and as PBND in FX1, back to the centre at the next note.
#[test]
fn pitch_bend_on_a_lead_note() {
    let mut drums = vec![(0, Inst::Kick, 0.8), (10, Inst::Kick, 0.8), (4, Inst::Snare, 0.7), (12, Inst::Snare, 0.7)];
    for s in (0..16).step_by(2) {
        drums.push((s, Inst::Hat, 0.35));
    }
    let clip = render(BPM, 8, 0.5, 0, &drums);
    let step = 60.0 / BPM / 4.0;
    let mut lead = vec![0f32; clip.samples.len()];
    // (start step, steps, MIDI, bend in cents at the end, bend from step)
    let notes: [(usize, usize, f32, f32, f32); 2] = [(0, 8, 69.0, 60.0, 4.0), (10, 4, 76.0, 0.0, 0.0)];
    for bar in 0..8 {
        for &(s, len, midi, bend, from) in &notes {
            let t0 = 0.15 + (bar * 16 + s) as f32 * step;
            let n = (len as f32 * step * 0.95 * SR as f32) as usize;
            let i0 = (t0 * SR as f32) as usize;
            let mut phase = 0f32;
            for i in 0..n {
                let tt = i as f32 / SR as f32;
                let in_step = tt / step;
                // Bend over one step, then hold.
                let c = if bend != 0.0 { bend * ((in_step - from).clamp(0.0, 1.0)) } else { 0.0 };
                let f = 440.0 * 2f32.powf((midi + c / 100.0 - 69.0) / 12.0);
                phase += std::f32::consts::TAU * f / SR as f32;
                let env = (tt / 0.01).min(1.0) * ((n - i) as f32 / (0.02 * SR as f32)).min(1.0);
                let mut v = 0.0;
                for k in 1..=4 {
                    v += (phase * k as f32).sin() / (k * k) as f32;
                }
                if let Some(x) = lead.get_mut(i0 + i) {
                    *x += 0.25 * env * v;
                }
            }
        }
    }
    let lead = AudioClip { name: "lead".into(), samples: lead, sample_rate: SR, source_channels: 1 };
    let a = analysis::analyze(&clip);
    let (t, d) = (a.tempo.as_ref().unwrap(), a.drums.as_ref().unwrap());
    let m = melody::transcribe(&lead, true).unwrap();
    let p = m.to_grid(t, d).typical_loop(1);
    assert_eq!(p.voice_text(0).split(' ').next(), Some("A-4"), "{}", p.voice_text(0));
    assert!(matches!(p.rows[10][0], MelodyCell::Note { midi: 76, .. }), "{}", p.voice_text(0));
    assert_eq!(p.bend[1], Some(0), "{:?}", p.bend);
    for s in [6, 7] {
        let c = p.bend[s].unwrap_or(0);
        assert!((40..=80).contains(&c), "step {s}: {c} cents, {:?}", p.bend);
    }
    assert_eq!(p.bend[11], Some(0), "{:?}", p.bend);

    let r = export::melody_rows(&p, &[6], true);
    let pb = |i: usize| (r[i][9] == export::FX_PITCHBEND).then(|| (r[i][10] as u16) << 8 | r[i][11] as u16);
    assert_eq!(pb(0), Some(0x2000), "centre at the first note");
    let bent: Vec<(usize, u16)> = (4..8).filter_map(|i| pb(i).map(|v| (i, v))).collect();
    assert!(bent.iter().any(|&(_, v)| (0x2600..=0x2D00).contains(&v)), "{bent:X?}");
    assert_eq!(pb(10), Some(0x2000), "centre at the next note");
    // Without bends in the song, FX1 stays empty.
    let r = export::melody_rows(&p, &[6], false);
    assert!((0..16).all(|i| r[i][9] == nrd::EMPTY));
}

/// The vocal line is one note at a time (the louder note wins where notes
/// overlap), and goes to the second MIDI track (track 7) in the project.
#[test]
fn vocal_lead_and_track() {
    use noisenerd::analysis::{Melody, MelodyNote};
    let n = |start: f32, end: f32, midi: u8, velocity: u8| MelodyNote { start, end, midi, velocity };
    let m = Melody { notes: vec![n(0.0, 1.0, 60, 100), n(0.5, 1.5, 64, 120), n(0.6, 0.9, 67, 50), n(2.0, 2.5, 62, 90)], ..Default::default() };
    let lead = m.lead();
    assert_eq!(lead.notes, vec![n(0.0, 0.5, 60, 100), n(0.5, 1.5, 64, 120), n(2.0, 2.5, 62, 90)]);

    let mut vocal = melody::MelodyPattern::empty(16);
    vocal.rows[0][0] = MelodyCell::Note { midi: 64, velocity: 100 };
    vocal.rows[4][0] = MelodyCell::Off;
    let song = Song { vocal: vec![vocal], bpm: 120.0, groove: vec![6], ..Default::default() };
    let (proj, report) = export::build(&export::default_template(), &song).unwrap();
    assert_eq!(report.vocal_track, Some(6));
    let proj = Project::parse(&proj.to_bytes()).unwrap();
    let i = proj.song[0][6] as usize;
    assert_eq!(proj.pattern_nsa(i), track_type::MIDI);
    let r = proj.patterns[i].rows.as_ref().unwrap();
    assert_eq!((r[0][0], r[0][1], r[4][0]), (52, 100, nrd::NOTE_OFF));
    // No vocal: no vocal track.
    let (_, report) = export::build(&export::default_template(), &Song { bpm: 120.0, ..Default::default() }).unwrap();
    assert_eq!(report.vocal_track, None);
}
