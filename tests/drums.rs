//! Drum transcription and MIDI export tests on synthetic drum loops.

mod common;

use common::{Inst, render};
use noisenerd::analysis::{self, Lane};
use noisenerd::midi;

/// Kick on 1 and the "and" of 3, snare on 2 and 4, closed hats on 8ths with
/// accents on the beats, open hat on the last off-beat.
fn rock_bar() -> Vec<(usize, Inst, f32)> {
    let mut p = vec![
        (0, Inst::Kick, 0.8),
        (10, Inst::Kick, 0.8),
        (4, Inst::Snare, 0.7),
        (12, Inst::Snare, 0.7),
        (14, Inst::OpenHat, 0.5),
    ];
    for s in (0..14).step_by(2) {
        p.push((s, Inst::Hat, if s % 4 == 0 { 0.5 } else { 0.25 }));
    }
    p
}

#[test]
fn basic_rock_beat() {
    let clip = render(110.0, 8, 0.5, 0, &rock_bar());
    let a = analysis::analyze(&clip);
    let t = a.tempo.as_ref().unwrap();
    assert!((t.bpm - 110.0).abs() < 0.3, "bpm {}", t.bpm);
    let d = a.drums.as_ref().unwrap();
    let p = d.typical_loop(1);
    assert_eq!(p.lane_string(Lane::Kick), "x.........x.....");
    assert_eq!(p.lane_string(Lane::Snare), "....x.......x...");
    // A hat on the same step as a snare merges into the snare hit.
    let hats = p.lane_string(Lane::ClosedHat);
    let expect = "x.x.x.x.x.x.x...";
    for (i, (h, e)) in hats.chars().zip(expect.chars()).enumerate() {
        if i != 4 && i != 12 {
            assert_eq!(h, e, "hats {hats}");
        }
    }
    assert_eq!(p.lane_string(Lane::OpenHat), "..............x.");
    // Accented hats are louder than the off-beat hats.
    let hat = |s: usize| p.cells[s][Lane::ClosedHat.index()].unwrap();
    assert!(hat(0) > hat(2) && hat(8) > hat(6), "hat velocities {:?}", [0, 2, 6, 8].map(hat));
}

#[test]
fn bar_start_found_when_song_starts_on_beat_2() {
    let clip = render(120.0, 8, 0.5, 1, &rock_bar());
    let a = analysis::analyze(&clip);
    let p = a.drums.as_ref().unwrap().typical_loop(1);
    assert_eq!(p.lane_string(Lane::Kick), "x.........x.....");
    assert_eq!(p.lane_string(Lane::Snare), "....x.......x...");
}

#[test]
fn shift_bar_start_rotates_by_one_beat() {
    let clip = render(120.0, 8, 0.5, 0, &rock_bar());
    let mut a = analysis::analyze(&clip);
    a.shift_bar_start();
    let p = a.drums.as_ref().unwrap().typical_loop(1);
    assert_eq!(p.lane_string(Lane::Snare), "x.......x.......");
}

#[test]
fn swung_sixteenth_hats() {
    let mut bar = vec![(0, Inst::Kick, 0.8), (8, Inst::Kick, 0.8), (4, Inst::Snare, 0.7), (12, Inst::Snare, 0.7)];
    for s in 0..16 {
        bar.push((s, Inst::Hat, if s % 2 == 0 { 0.45 } else { 0.3 }));
    }
    let clip = render(96.0, 8, 0.58, 0, &bar);
    let a = analysis::analyze(&clip);
    let s = a.swing.unwrap();
    assert!((s.ratio - 0.58).abs() < 0.03, "swing {s:?}");
    let d = a.drums.as_ref().unwrap();
    let p = d.typical_loop(1);
    assert_eq!(p.lane_string(Lane::Kick), "x.......x.......");
    assert_eq!(p.lane_string(Lane::Snare), "....x.......x...");
    // Hats under the snare can merge into the snare hit; all others must be there.
    let hats = p.lane_string(Lane::ClosedHat);
    for (i, c) in hats.chars().enumerate() {
        if i != 4 && i != 12 {
            assert_eq!(c, 'x', "hats {hats}");
        }
    }
    // Hits sit close to the swung grid.
    let worst = d.hits.iter().map(|h| h.offset.abs()).fold(0.0f32, f32::max);
    assert!(worst < 0.04, "worst timing error {worst} beats");
}

#[test]
fn bar_range_shows_single_bars() {
    let clip = render(110.0, 4, 0.5, 0, &rock_bar());
    let a = analysis::analyze(&clip);
    let d = a.drums.as_ref().unwrap();
    assert_eq!(d.bars(), 4);
    let two = d.bar_range(1, 2);
    assert_eq!(two.steps(), 32);
    assert_eq!(two.lane_string(Lane::Kick), "x.........x.....x.........x.....");
}

#[test]
fn midi_export_round_trip() {
    let clip = render(100.0, 8, 0.58, 0, &rock_bar());
    let a = analysis::analyze(&clip);
    let d = a.drums.as_ref().unwrap();
    let p = d.typical_loop(1);
    let bytes = midi::drums_to_smf(&p, 100.0, &d.beat_positions, "drums");
    let smf = midly::Smf::parse(&bytes).expect("valid MIDI file");
    assert_eq!(smf.tracks.len(), 1);
    assert_eq!(smf.header.timing, midly::Timing::Metrical(480.into()));

    let mut tick = 0u32;
    let mut ons = Vec::new();
    let mut tempo = None;
    for ev in &smf.tracks[0] {
        tick += ev.delta.as_int();
        match ev.kind {
            midly::TrackEventKind::Midi { channel, message: midly::MidiMessage::NoteOn { key, vel } } => {
                assert_eq!(channel.as_int(), 9);
                ons.push((tick, key.as_int(), vel.as_int()));
            }
            midly::TrackEventKind::Meta(midly::MetaMessage::Tempo(t)) => tempo = Some(t.as_int()),
            _ => {}
        }
    }
    assert_eq!(tempo, Some(600_000));
    assert_eq!(ons.len(), p.hit_count());
    assert!(ons.contains(&(0, 36, p.cells[0][0].unwrap())));
    // Swung 8th off-beat hat: step 2 is straight (240), step 14 is the open hat.
    assert!(ons.iter().any(|&(t, k, _)| t == 240 && k == 42));
    assert!(ons.iter().any(|&(t, k, _)| t == 3 * 480 + 240 && k == 46));
}

#[test]
fn midi_swing_positions() {
    let pos = [0.0, 7.0 / 24.0, 0.5, 19.0 / 24.0];
    assert_eq!(midi::step_tick(1, &pos), 140);
    assert_eq!(midi::step_tick(5, &pos), 480 + 140);
    assert_eq!(midi::step_tick(3, &[0.0, 0.25, 0.5, 0.75]), 360);
}

/// A real song: a kick with a bright click on every beat (no top end, so not
/// a snare), snare on 2 and 4, open hats on the off-beats, after one lone
/// kick and 4 bars without drums. The empty bars do not hide the groove.
#[test]
fn kick_click_and_intro_without_drums() {
    use common::SR;
    let bpm = 120.0;
    let mut bar = vec![(4, Inst::Snare, 0.7), (12, Inst::Snare, 0.7)];
    for s in (0..16).step_by(4) {
        bar.push((s, Inst::Kick, 0.8));
        bar.push((s + 2, Inst::OpenHat, 0.4));
    }
    let groove = render(bpm, 4, 0.5, 0, &bar);
    let intro = render(bpm, 1, 0.5, 0, &[(0, Inst::Kick, 0.8)]);
    let bar_len = (4.0 * 60.0 / bpm * SR as f32) as usize;
    let off = 5 * bar_len;
    let mut x = vec![0f32; off + groove.samples.len()];
    x[..intro.samples.len()].copy_from_slice(&intro.samples);
    x[off..].copy_from_slice(&groove.samples);
    // 2.5 kHz click, 6 ms, on each kick of the groove.
    for beat in 0..16 {
        let t0 = off + ((0.15 + beat as f32 * 0.5) * SR as f32) as usize;
        for i in 0..(0.006 * SR as f32) as usize {
            let tt = i as f32 / SR as f32;
            x[t0 + i] += 0.5 * (std::f32::consts::TAU * 2500.0 * tt).sin() * (-500.0 * tt).exp();
        }
    }
    let clip = noisenerd::audio::AudioClip { name: "click".into(), samples: x, sample_rate: SR, source_channels: 1 };
    let a = analysis::analyze(&clip);
    let p = a.drums.as_ref().unwrap().typical_loop(1);
    assert_eq!(p.lane_string(Lane::Kick), "x...x...x...x...");
    assert_eq!(p.lane_string(Lane::Snare), "....x.......x...");
    assert_eq!(p.lane_string(Lane::OpenHat), "..x...x...x...x.");
}
