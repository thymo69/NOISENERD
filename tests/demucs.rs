//! Demucs drum isolation on a synthetic mix (drums + bass + chords).
//! Needs models/htdemucs.onnx; skipped when the file is missing.

mod common;

use common::{Inst, SR, render};
use noisenerd::analysis::{self, Lane};
use noisenerd::separate::{Progress, Separator};

fn model() -> Option<std::path::PathBuf> {
    let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/htdemucs.onnx");
    p.is_file().then_some(p)
}

fn drum_bar() -> Vec<(usize, Inst, f32)> {
    let mut p = vec![(0, Inst::Kick, 0.8), (10, Inst::Kick, 0.8), (4, Inst::Snare, 0.7), (12, Inst::Snare, 0.7)];
    for s in (0..16).step_by(2) {
        p.push((s, Inst::Hat, 0.4));
    }
    p
}

/// Saw bass on 8th-note off-beats (where a kick would fool the band
/// detector) plus a sustained chord.
fn add_music(buf: &mut [f32], bpm: f32) {
    let beat = 60.0 / bpm;
    let notes = [41.2f32, 41.2, 55.0, 49.0];
    let total = buf.len() as f32 / SR as f32;
    let mut t = 0.15 + 0.5 * beat;
    let mut k = 0;
    while t < total {
        let f = notes[(k / 4) % notes.len()];
        let start = (t * SR as f32) as usize;
        let len = (0.4 * beat * SR as f32) as usize;
        for i in 0..len {
            let Some(s) = buf.get_mut(start + i) else { break };
            let tt = i as f32 / SR as f32;
            let saw = 2.0 * (f * tt).fract() - 1.0;
            let env = (1.0 - i as f32 / len as f32).min(1.0) * (1.0 - (-200.0 * tt).exp());
            *s += 0.45 * saw * env;
        }
        t += beat;
        k += 1;
    }
    for (i, s) in buf.iter_mut().enumerate() {
        let tt = i as f32 / SR as f32;
        let chord: f32 = [261.6f32, 329.6, 392.0].iter().map(|f| (std::f32::consts::TAU * f * tt).sin()).sum();
        *s += 0.05 * chord;
    }
}

#[test]
fn isolated_drums_beat_the_full_mix() {
    let Some(path) = model() else {
        eprintln!("models/htdemucs.onnx not found: skipped");
        return;
    };
    let mut clip = render(110.0, 8, 0.5, 0, &drum_bar());
    add_music(&mut clip.samples, 110.0);
    let expected = [
        (Lane::Kick, "x.........x....."),
        (Lane::Snare, "....x.......x..."),
    ];

    let mix = analysis::analyze(&clip);
    let mix_p = mix.drums.as_ref().unwrap().typical_loop(1);
    eprintln!("full mix:  kick {}  snare {}", mix_p.lane_string(Lane::Kick), mix_p.lane_string(Lane::Snare));

    let sep = Separator::load(&path).unwrap();
    let stems = sep.separate(&clip, &Progress::default()).unwrap();
    let drums = stems.mono_clip("drums", "drums").unwrap();
    let a = analysis::analyze(&drums);
    let t = a.tempo.as_ref().unwrap();
    assert!((t.bpm - 110.0).abs() < 0.3, "bpm {}", t.bpm);
    let p = a.drums.as_ref().unwrap().typical_loop(1);
    eprintln!("separated: kick {}  snare {}  hat {}", p.lane_string(Lane::Kick), p.lane_string(Lane::Snare), p.lane_string(Lane::ClosedHat));
    for (lane, want) in expected {
        assert_eq!(p.lane_string(lane), want, "{lane:?}");
    }
    // The bass stem holds the bass, not the drums.
    let bass = stems.mono_clip("bass", "bass").unwrap();
    let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    assert!(rms(&bass.samples) > 0.05, "bass rms {}", rms(&bass.samples));
}
