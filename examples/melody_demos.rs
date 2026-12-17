//! Write three demo songs with different melodies over the same drums,
//! bass and chords (A minor, A F G E, 110 BPM, 8 bars), and run each one
//! through the app the same way the GUI does (Demucs, then drums, bass and
//! melody) to make a NerdSEQ project and a melody MIDI file:
//! demo\demo-melody-N.wav, demo\NNMELN.NRD, demo\NNMELN-melody.mid.
#[path = "../tests/common/mod.rs"]
mod common;

use common::{Inst, SR, add_chord, render, render_bass};
use noisenerd::analysis::{self, bass, melody, nerdseq_groove};
use noisenerd::export::{self, Song};
use noisenerd::midi;
use noisenerd::separate::{Progress, Separator};

const BPM: f32 = 110.0;
const BARS: usize = 8;

/// (start step in the 2-bar phrase, steps, MIDI note, bend in cents at the
/// start that goes to 0 over the first step, vibrato depth in cents)
type Phrase = Vec<(usize, usize, u8, f32, f32)>;

fn lead(buf: &mut [f32], t0: f32, step: f32, notes: &Phrase, amp: f32) {
    for &(s, len, midi, bend, vib) in notes {
        let start = ((t0 + s as f32 * step) * SR as f32) as usize;
        let n = (len as f32 * step * 0.9 * SR as f32) as usize;
        let mut phase = 0f32;
        for i in 0..n {
            let tt = i as f32 / SR as f32;
            let b = bend * (1.0 - (tt / step).min(1.0));
            // Vibrato starts after one step, 5.5 Hz.
            let v = if tt > step { vib * (std::f32::consts::TAU * 5.5 * tt).sin() } else { 0.0 };
            let f = 440.0 * 2f32.powf((midi as f32 + (b + v) / 100.0 - 69.0) / 12.0);
            phase += std::f32::consts::TAU * f / SR as f32;
            let env = (tt / 0.008).min(1.0) * ((n - i) as f32 / (0.015 * SR as f32)).min(1.0) * (1.0 - 0.3 * (tt / 1.5).min(1.0));
            let mut x = 0.0;
            for k in 1..=5 {
                x += (phase * k as f32).sin() / k as f32;
            }
            if let Some(o) = buf.get_mut(start + i) {
                *o += amp * env * x;
            }
        }
    }
}

/// Three melodies, one 2-bar phrase per chord (A, F, G, E).
fn melodies() -> [(&'static str, [Phrase; 4]); 3] {
    [
        (
            "hook: a riff in 8th and quarter notes",
            [
                vec![(0, 2, 76, 0.0, 0.0), (2, 2, 72, 0.0, 0.0), (4, 4, 69, 0.0, 0.0), (10, 2, 72, 0.0, 0.0), (12, 4, 74, 0.0, 0.0), (16, 6, 76, 0.0, 0.0), (24, 4, 72, 0.0, 0.0), (28, 4, 71, 0.0, 0.0)],
                vec![(0, 2, 77, 0.0, 0.0), (2, 2, 72, 0.0, 0.0), (4, 4, 69, 0.0, 0.0), (10, 2, 72, 0.0, 0.0), (12, 4, 74, 0.0, 0.0), (16, 6, 77, 0.0, 0.0), (24, 4, 76, 0.0, 0.0), (28, 4, 74, 0.0, 0.0)],
                vec![(0, 2, 79, 0.0, 0.0), (2, 2, 74, 0.0, 0.0), (4, 4, 71, 0.0, 0.0), (10, 2, 74, 0.0, 0.0), (12, 4, 76, 0.0, 0.0), (16, 6, 79, 0.0, 0.0), (24, 4, 77, 0.0, 0.0), (28, 4, 74, 0.0, 0.0)],
                vec![(0, 2, 76, 0.0, 0.0), (2, 2, 71, 0.0, 0.0), (4, 4, 68, 0.0, 0.0), (10, 2, 71, 0.0, 0.0), (12, 4, 74, 0.0, 0.0), (16, 8, 76, 0.0, 0.0), (26, 2, 74, 0.0, 0.0), (28, 4, 71, 0.0, 0.0)],
            ],
        ),
        (
            "arp: 16th-note arpeggio of the chord, accents on the beat",
            [arp(&[69, 72, 76, 81]), arp(&[65, 69, 72, 77]), arp(&[67, 71, 74, 79]), arp(&[64, 68, 71, 76])],
        ),
        (
            "lead: long notes that bend up into the note, with vibrato",
            [
                vec![(0, 8, 76, -100.0, 25.0), (8, 4, 74, 0.0, 0.0), (12, 4, 72, 0.0, 0.0), (16, 14, 69, -200.0, 30.0)],
                vec![(0, 8, 77, -100.0, 25.0), (8, 4, 76, 0.0, 0.0), (12, 4, 74, 0.0, 0.0), (16, 14, 72, -100.0, 30.0)],
                vec![(0, 8, 79, -200.0, 25.0), (8, 4, 77, 0.0, 0.0), (12, 4, 76, 0.0, 0.0), (16, 14, 74, -100.0, 30.0)],
                vec![(0, 8, 80, -100.0, 25.0), (8, 4, 76, 0.0, 0.0), (12, 4, 74, 0.0, 0.0), (16, 14, 71, -100.0, 30.0)],
            ],
        ),
    ]
}

fn arp(chord: &[u8; 4]) -> Phrase {
    let order = [0, 1, 2, 3, 2, 1];
    (0..32).map(|s| (s, 1, chord[order[s % order.len()]], 0.0, 0.0)).collect()
}

fn backing() -> Vec<f32> {
    let mut drums = vec![(0, Inst::Kick, 0.8), (10, Inst::Kick, 0.8), (4, Inst::Snare, 0.7), (12, Inst::Snare, 0.7)];
    for s in (0..16).step_by(2) {
        drums.push((s, Inst::Hat, 0.3));
    }
    let clip = render(BPM, BARS, 0.5, 0, &drums);
    let roots = [33u8, 29, 31, 28]; // A, F, G, E
    let bass = render_bass(BPM, 0.5, clip.samples.len(), BARS, |bar| {
        let r = roots[(bar / 2) % 4];
        vec![(0, 3, r, 0.8), (4, 2, r, 0.6), (6, 2, r + 12, 0.7), (8, 4, r, 0.8), (12, 2, r + 7, 0.7), (14, 2, r + 3, 0.6)]
    });
    let mut out: Vec<f32> = clip.samples.iter().zip(&bass).map(|(a, b)| a + b).collect();
    let bar_sec = 4.0 * 60.0 / BPM;
    let chords: [&[u8]; 4] = [&[57, 60, 64], &[53, 57, 60], &[55, 59, 62], &[52, 56, 59]];
    for bar in 0..BARS {
        add_chord(&mut out, 0.15 + bar as f32 * bar_sec, bar_sec * 0.95, chords[(bar / 2) % 4], 0.05);
    }
    out
}

fn main() -> anyhow::Result<()> {
    let sep = Separator::load("models/htdemucs.onnx".as_ref())?;
    let step = 60.0 / BPM / 4.0;
    for (n, (what, phrases)) in melodies().iter().enumerate() {
        let n = n + 1;
        let mut out = backing();
        for p in 0..BARS / 2 {
            lead(&mut out, 0.15 + (p * 32) as f32 * step, step, &phrases[p % 4], 0.12);
        }
        let peak = out.iter().fold(0f32, |m, v| m.max(v.abs()));
        let spec = hound::WavSpec { channels: 1, sample_rate: SR, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let wav = format!("demo/demo-melody-{n}.wav");
        let mut w = hound::WavWriter::create(&wav, spec)?;
        for v in &out {
            w.write_sample((v / peak * 0.9 * 32767.0) as i16)?;
        }
        w.finalize()?;

        // The same steps as the GUI with "Isolate parts" on.
        let clip = noisenerd::audio::load_file(wav.as_ref())?;
        let stems = sep.separate(&clip, &Progress::default())?;
        let a = analysis::analyze(&stems.mono_clip("drums", "drums").unwrap());
        let (t, d) = (a.tempo.as_ref().unwrap(), a.drums.as_ref().unwrap());
        let line = bass::track(&stems.mono_clip("bass", "bass").unwrap(), true);
        let bass_grid = line.to_grid(t, d);
        let raw = melody::transcribe_stems(&stems, "keys")?;
        let mel = raw.without_bass(&line).to_grid(t, d);
        let groove = a.swing.as_ref().map(|s| nerdseq_groove(s, 6).steps).unwrap_or(vec![6, 6]);
        let rows = d.bars().div_ceil(2);
        let song = Song {
            drums: (0..rows).map(|i| d.bar_range(i * 2, 2)).collect(),
            bass: (0..rows).map(|i| bass_grid.bar_range(i * 2, 2)).collect(),
            melody: (0..rows).map(|i| mel.bar_range(i * 2, 2)).collect(),
            bpm: t.bpm,
            groove,
            melody_cv_high: true,
            vocal: vec![],
        };
        let (p, report) = export::build(&export::default_template(), &song)?;
        std::fs::write(format!("demo/NNMEL{n}.NRD"), p.to_bytes())?;
        let whole = mel.bar_range(0, mel.bars);
        std::fs::write(
            format!("demo/NNMEL{n}-melody.mid"),
            midi::melody_to_smf(&whole, t.bpm, &d.beat_positions, &format!("NoiseNerd melody {n}")),
        )?;
        println!("NNMEL{n} ({what}): {}", report.summary());
        let first = &song.melody[0];
        for v in 0..melody::VOICES {
            println!("  MEL{}: {}", v + 1, first.voice_text(v));
        }
        let pb: Vec<String> = first.bend.iter().map(|b| b.map_or("..".into(), |c| c.to_string())).collect();
        println!("  PB:   {}", pb.join(" "));
    }
    Ok(())
}
