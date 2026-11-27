//! Write demo/demo-drums-98bpm.wav: a swung drum loop for trying the app.
#[path = "../tests/common/mod.rs"]
mod common;
use common::{Inst, render};

fn main() {
    let mut bar = vec![
        (0, Inst::Kick, 0.85), (7, Inst::Kick, 0.5), (10, Inst::Kick, 0.8),
        (4, Inst::Snare, 0.75), (12, Inst::Snare, 0.75), (15, Inst::Snare, 0.3),
        (14, Inst::OpenHat, 0.45),
    ];
    for s in 0..14 {
        bar.push((s, Inst::Hat, if s % 4 == 0 { 0.5 } else if s % 2 == 0 { 0.35 } else { 0.22 }));
    }
    let clip = render(98.0, 12, 0.6, 0, &bar);
    let spec = hound::WavSpec { channels: 1, sample_rate: clip.sample_rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create("demo/demo-drums-98bpm.wav", spec).unwrap();
    let peak = clip.samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    for s in &clip.samples {
        w.write_sample((s / peak * 0.9 * 32767.0) as i16).unwrap();
    }
    w.finalize().unwrap();
}
