//! Write demo\demo-bass-110bpm.wav: drums plus a bass line in A minor.
#[path = "../tests/common/mod.rs"]
mod common;

use common::{Inst, SR, add_chord, render, render_bass};

fn main() -> anyhow::Result<()> {
    let mut drums = vec![(0, Inst::Kick, 0.8), (10, Inst::Kick, 0.8), (4, Inst::Snare, 0.7), (12, Inst::Snare, 0.7)];
    for s in (0..16).step_by(2) {
        drums.push((s, Inst::Hat, 0.3));
    }
    let bars = 8;
    let clip = render(110.0, bars, 0.5, 0, &drums);
    let roots = [33u8, 29, 31, 28]; // A, F, G, E
    let bass = render_bass(110.0, 0.5, clip.samples.len(), bars, |bar| {
        let r = roots[(bar / 2) % 4];
        vec![(0, 3, r, 0.8), (4, 2, r, 0.6), (6, 2, r + 12, 0.7), (8, 4, r, 0.8), (12, 2, r + 7, 0.7), (14, 2, r + 3, 0.6)]
    });
    let mut out: Vec<f32> = clip.samples.iter().zip(&bass).map(|(a, b)| a + b).collect();
    let bar_sec = 4.0 * 60.0 / 110.0;
    let chords: [&[u8]; 4] = [&[57, 60, 64], &[53, 57, 60], &[55, 59, 62], &[52, 56, 59]];
    for bar in 0..bars {
        add_chord(&mut out, 0.15 + bar as f32 * bar_sec, bar_sec * 0.95, chords[(bar / 2) % 4], 0.08);
    }
    let peak = out.iter().fold(0f32, |m, v| m.max(v.abs()));
    let spec = hound::WavSpec { channels: 1, sample_rate: SR, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    std::fs::create_dir_all("demo")?;
    let mut w = hound::WavWriter::create("demo/demo-bass-110bpm.wav", spec)?;
    for v in out {
        w.write_sample((v / peak * 0.9 * 32767.0) as i16)?;
    }
    w.finalize()?;
    Ok(())
}
