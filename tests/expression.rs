//! Expression: ghost notes, rolls, bass slides and short notes, and how
//! they are written to the NerdSEQ project.

mod common;

use common::{Inst, Rng, SR, add, render};
use noisenerd::analysis::{self, Lane, bass};
use noisenerd::analysis::bass::BassCell;
use noisenerd::audio::AudioClip;
use noisenerd::export;
use noisenerd::nrd::EMPTY;

const BPM: f32 = 100.0;

fn clip(samples: Vec<f32>) -> AudioClip {
    AudioClip { name: "synthetic".into(), samples, sample_rate: SR, source_channels: 1 }
}

/// Kick 0, 10; snare 4, 12; ghost snares 7, 14; 8th hats with a hat roll
/// (two hits) on step 6.
fn groove_with_ghosts() -> AudioClip {
    let mut pat = vec![
        (0, Inst::Kick, 0.8),
        (10, Inst::Kick, 0.8),
        (4, Inst::Snare, 0.8),
        (12, Inst::Snare, 0.8),
        (7, Inst::Snare, 0.18),
        (14, Inst::Snare, 0.18),
    ];
    for s in (0..16).step_by(2) {
        pat.push((s, Inst::Hat, 0.4));
    }
    let mut c = render(BPM, 8, 0.5, 0, &pat);
    // Second hat hit half a step after step 6 (a 32nd-note roll).
    let beat = 60.0 / BPM;
    let mut rng = Rng(5);
    for bar in 0..8 {
        let t = 0.15 + (bar * 4) as f32 * beat + (6.5 / 4.0) * beat;
        add(&mut c.samples, t, Inst::Hat, 0.4, &mut rng);
    }
    c
}

#[test]
fn ghost_snares_and_rolls() {
    let a = analysis::analyze(&groove_with_ghosts());
    let d = a.drums.as_ref().unwrap();
    let p = d.typical_loop(1);
    assert_eq!(p.lane_string(Lane::Snare), "....x..x....x.x.", "snares");
    let s = Lane::Snare.index();
    let loud = p.cells[4][s].unwrap();
    let ghost = p.cells[7][s].unwrap();
    assert!(ghost < export::GHOST_VELOCITY && loud >= export::GHOST_VELOCITY, "loud {loud} ghost {ghost}");
    let h = Lane::ClosedHat.index();
    assert_eq!(p.counts[6][h], 2, "hat roll on step 6");
    assert_eq!(p.counts[2][h], 1);

    let rows = export::drum_rows(&p, &[6]);
    assert_eq!(rows[4][1], export::TRIGGER, "loud snare on lane 2");
    assert_eq!(rows[7][1], EMPTY, "ghost snare not on lane 2");
    assert_eq!(rows[7][4], export::TRIGGER, "ghost snare on lane 5");
    assert_eq!(rows[6][2], export::RATCHET + 2, "hat roll is E2");
    assert_eq!(rows[2][2], export::TRIGGER);
}

/// Saw bass with a glide from A1 to C2 on step 4 (no new attack) and short
/// staccato notes on steps 8 and 10.
fn bass_with_slide() -> Vec<f32> {
    let beat = 60.0 / BPM;
    let step = beat / 4.0;
    let bars = 8;
    let mut buf = vec![0f32; ((0.15 + (bars * 4 + 1) as f32 * beat) * SR as f32) as usize];
    let hz = |m: f32| 440.0 * 2f32.powf((m - 69.0) / 12.0);
    for bar in 0..bars {
        let t0 = 0.15 + (bar * 4) as f32 * beat;
        // Legato A1 (steps 0-4) gliding to C2 (steps 4-7) over 60 ms.
        let (start, end) = (t0, t0 + 7.0 * step);
        let glide_at = t0 + 4.0 * step;
        let mut phase = 0.0f32;
        let n0 = (start * SR as f32) as usize;
        let n1 = (end * SR as f32) as usize;
        for i in n0..n1.min(buf.len()) {
            let t = i as f32 / SR as f32;
            let g = ((t - glide_at) / 0.06).clamp(0.0, 1.0);
            let f = hz(33.0 + 3.0 * g);
            phase += f / SR as f32;
            let tt = t - start;
            let env = (tt / 0.005).min(1.0) * ((end - t) / 0.01).clamp(0.0, 1.0) * (-0.8 * tt).exp();
            let mut v = 0.0;
            for k in 1..=6 {
                v += (std::f32::consts::TAU * phase * k as f32).sin() / k as f32;
            }
            buf[i] += 0.4 * env * v;
        }
        // Staccato E2 on steps 8 and 10: 40 ms each.
        for s in [8.0, 10.0] {
            common::add_bass(&mut buf, t0 + s * step, 0.04, 40, 0.8);
        }
    }
    buf
}

#[test]
fn bass_slide_and_staccato() {
    let mut pat = vec![(0, Inst::Kick, 0.8), (10, Inst::Kick, 0.8), (4, Inst::Snare, 0.8), (12, Inst::Snare, 0.8)];
    for s in (0..16).step_by(2) {
        pat.push((s, Inst::Hat, 0.4));
    }
    let drums = render(BPM, 8, 0.5, 0, &pat);
    let a = analysis::analyze(&drums);
    let line = bass::track(&clip(bass_with_slide()), true);
    let grid = line.to_grid(a.tempo.as_ref().unwrap(), a.drums.as_ref().unwrap());
    let p = grid.typical_loop(1);
    let text = p.text();
    let at = |i: usize| match p.cells[i] {
        BassCell::Note { midi, slide, ticks, .. } => Some((midi, slide, ticks)),
        _ => None,
    };
    assert_eq!(at(0).map(|n| (n.0, n.1)), Some((33, false)), "{text} {:?}", line.notes);
    assert_eq!(at(4).map(|n| (n.0, n.1)), Some((36, true)), "slide into C2: {text} {:?}", line.notes);
    let st = at(8).expect("staccato note on step 8");
    assert_eq!(st.0, 40);
    assert!(st.2.is_some_and(|t| (1..=4).contains(&t)), "short gate {:?}", st.2);

    let rows = export::bass_rows(&p, &[6]);
    assert_eq!(rows[4][3], EMPTY, "no new gate on a slide");
    assert_eq!(rows[4][8], export::FX_GLIDE_CV, "glide FX on the slide");
    assert_eq!(rows[8][8], export::FX_GLIDE_CV, "glide set back to 0 after the slide");
    assert_eq!((rows[8][9], rows[8][10]), (0, 0));
    assert!((export::TICKS..=export::TICKS + 3).contains(&rows[8][3]), "gate ticks {:02X}", rows[8][3]);
}
