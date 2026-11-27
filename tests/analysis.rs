//! Analysis tests on synthetic drum loops with known tempo and swing.

use noisenerd::analysis::{self, SwingGrid, nerdseq_groove, swing::SwingEstimate};
use noisenerd::audio::{self, AudioClip};

const SR: u32 = 44_100;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

#[derive(Clone, Copy)]
enum Drum {
    Kick,
    Snare,
    Hat,
}

fn add_hit(buf: &mut [f32], t: f32, drum: Drum, amp: f32, rng: &mut Rng) {
    let start = (t * SR as f32) as usize;
    let (len_s, decay) = match drum {
        Drum::Kick => (0.25, 18.0),
        Drum::Snare => (0.18, 25.0),
        Drum::Hat => (0.05, 80.0),
    };
    let len = (len_s * SR as f32) as usize;
    for i in 0..len {
        let Some(s) = buf.get_mut(start + i) else { break };
        let tt = i as f32 / SR as f32;
        let env = (-decay * tt).exp();
        let v = match drum {
            Drum::Kick => (std::f32::consts::TAU * (50.0 + 80.0 * (-30.0 * tt).exp()) * tt).sin(),
            Drum::Snare => 0.6 * rng.next() + 0.4 * (std::f32::consts::TAU * 190.0 * tt).sin(),
            Drum::Hat => rng.next(),
        };
        *s += amp * env * v;
    }
}

/// Kick on 1 and 3, snare on 2 and 4, hats on 8ths or 16ths with swing.
fn drum_loop(bpm: f32, seconds: f32, hats_16ths: bool, swing: f32) -> AudioClip {
    let mut buf = vec![0f32; (seconds * SR as f32) as usize];
    let mut rng = Rng(7);
    let beat = 60.0 / bpm;
    let start = 0.137; // the loop does not start at t = 0
    let mut b = 0;
    loop {
        let t0 = start + b as f32 * beat;
        if t0 >= seconds {
            break;
        }
        let drum = if b % 2 == 0 { Drum::Kick } else { Drum::Snare };
        add_hit(&mut buf, t0, drum, 0.8, &mut rng);
        let offs: Vec<f32> = if hats_16ths {
            vec![0.0, swing * 0.5, 0.5, 0.5 + swing * 0.5]
        } else {
            vec![0.0, swing]
        };
        for (i, o) in offs.iter().enumerate() {
            let amp = if i == 0 { 0.35 } else { 0.25 };
            add_hit(&mut buf, t0 + o * beat, Drum::Hat, amp, &mut rng);
        }
        b += 1;
    }
    AudioClip {
        name: "test".into(),
        samples: buf,
        sample_rate: SR,
        source_channels: 1,
    }
}

fn check(bpm: f32, hats_16ths: bool, swing: f32) -> analysis::Analysis {
    let clip = drum_loop(bpm, 20.0, hats_16ths, swing);
    let a = analysis::analyze(&clip);
    let t = a.tempo.as_ref().expect("tempo");
    assert!((t.bpm - bpm).abs() < 0.3, "bpm {} expected {}", t.bpm, bpm);
    let s = a.swing.expect("swing");
    assert!(
        (s.ratio - swing).abs() < 0.03,
        "swing {} expected {} ({:?})",
        s.ratio,
        swing,
        s.grid
    );
    a
}

#[test]
fn straight_eighths_120() {
    let a = check(120.0, false, 0.5);
    assert!(a.swing.unwrap().is_straight());
}

#[test]
fn swung_eighths_96() {
    let a = check(96.0, false, 0.66);
    assert_eq!(a.swing.unwrap().grid, SwingGrid::Eighths);
}

#[test]
fn swung_sixteenths_100() {
    let a = check(100.0, true, 0.58);
    assert_eq!(a.swing.unwrap().grid, SwingGrid::Sixteenths);
}

#[test]
fn straight_sixteenths_140() {
    let a = check(140.0, true, 0.5);
    assert_eq!(a.swing.unwrap().grid, SwingGrid::Sixteenths);
}

#[test]
fn slow_tempo_double_time_can_be_fixed() {
    // At 75 BPM the hats can read as the beat (150 BPM). Double / half time
    // is musically ambiguous, so the GUI has x2 and /2 buttons. Check that
    // the result is one of the two and that /2 gives the right grid.
    for hats_16ths in [false, true] {
        let clip = drum_loop(75.0, 20.0, hats_16ths, 0.5);
        let mut a = analysis::analyze(&clip);
        let bpm = a.tempo.as_ref().unwrap().bpm;
        assert!((bpm - 75.0).abs() < 0.3 || (bpm - 150.0).abs() < 0.3, "bpm {bpm}");
        if bpm > 100.0 {
            a.scale_tempo(0.5);
        }
        assert!((a.tempo.as_ref().unwrap().bpm - 75.0).abs() < 0.3);
        let s = a.swing.unwrap();
        let grid = if hats_16ths { SwingGrid::Sixteenths } else { SwingGrid::Eighths };
        assert_eq!(s.grid, grid);
        assert!(s.is_straight(), "{s:?}");
    }
}

#[test]
fn onset_timing_is_accurate() {
    let mut buf = vec![0f32; SR as usize * 3];
    let mut rng = Rng(1);
    add_hit(&mut buf, 1.0, Drum::Snare, 0.8, &mut rng);
    add_hit(&mut buf, 2.0, Drum::Hat, 0.8, &mut rng);
    let env = analysis::onset::spectral_flux(&buf, SR);
    let onsets = analysis::onset::pick_onsets(&env);
    assert_eq!(onsets.len(), 2, "{onsets:?}");
    assert!((onsets[0].time - 1.0).abs() < 0.015, "{onsets:?}");
    assert!((onsets[1].time - 2.0).abs() < 0.015, "{onsets:?}");
}

#[test]
fn short_clip_has_no_tempo() {
    let clip = drum_loop(120.0, 2.0, false, 0.5);
    assert!(analysis::analyze(&clip).tempo.is_none());
}

#[test]
fn groove_values() {
    let s16 = SwingEstimate { grid: SwingGrid::Sixteenths, ratio: 0.583, offbeat_hits: 10 };
    assert_eq!(nerdseq_groove(&s16, 6).hex(), "07 05");
    assert_eq!(nerdseq_groove(&s16, 12).hex(), "0E 0A");
    let s8 = SwingEstimate { grid: SwingGrid::Eighths, ratio: 0.667, offbeat_hits: 10 };
    assert_eq!(nerdseq_groove(&s8, 6).steps, vec![8, 8, 4, 4]);
    let straight = SwingEstimate { grid: SwingGrid::Sixteenths, ratio: 0.5, offbeat_hits: 10 };
    assert_eq!(nerdseq_groove(&straight, 6).hex(), "06 06");
    assert!((nerdseq_groove(&s8, 6).played_ratio() - 0.6667).abs() < 0.001);
}

#[test]
fn wav_file_loads_as_mono() {
    let dir = std::env::temp_dir().join("noisenerd-test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("stereo.wav");
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: 48_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(&path, spec).unwrap();
    for i in 0..48_000 {
        let v = ((i as f32 * 0.05).sin() * 8000.0) as i16;
        w.write_sample(v).unwrap();
        w.write_sample(-v).unwrap(); // L + R cancel to silence
    }
    w.finalize().unwrap();

    let clip = audio::load_file(&path).unwrap();
    assert_eq!(clip.sample_rate, 48_000);
    assert_eq!(clip.source_channels, 2);
    assert_eq!(clip.samples.len(), 48_000);
    assert!(clip.samples.iter().all(|s| s.abs() < 1e-3));
}
