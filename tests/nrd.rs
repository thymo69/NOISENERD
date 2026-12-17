//! NerdSEQ project files: byte-exact round trips and field checks against
//! the XOR converter's JSON for three projects the NerdSEQ saved.

mod common;

use common::{Inst, render, render_bass};
use noisenerd::analysis;
use noisenerd::analysis::bass;
use noisenerd::export::{self, Song};
use noisenerd::nrd::{self, Project, track_type};
use serde_json::Value;

const NAMES: [&str; 3] = ["ACID", "H0110W3Y", "SIDECHAI"];

fn data(name: &str, ext: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/data/nrd/{name}.{ext}"))
}

fn nums(v: &Value) -> Vec<u8> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u8).collect()
}

/// Expand a compact {fill, rows} grid.
fn grid(v: &Value, rows: usize) -> Vec<Vec<u8>> {
    let fill = nums(&v["fill"]);
    let given = v["rows"].as_array().unwrap();
    (0..rows)
        .map(|i| match given.get(i) {
            Some(r) if !r.is_null() => nums(r),
            _ => fill.clone(),
        })
        .collect()
}

fn load(name: &str) -> (Vec<u8>, Value) {
    let bytes = std::fs::read(data(name, "NRD")).unwrap();
    let json: Value = serde_json::from_str(&std::fs::read_to_string(data(name, "json")).unwrap()).unwrap();
    (bytes, json["data"].clone())
}

#[test]
fn round_trip_is_byte_exact() {
    for name in NAMES {
        let (bytes, _) = load(name);
        let p = Project::parse(&bytes).unwrap();
        assert!(p.to_bytes() == bytes, "{name}: written file differs");
    }
}

#[test]
fn fields_match_converter_json() {
    for name in NAMES {
        let (bytes, d) = load(name);
        let p = Project::parse(&bytes).unwrap();
        let song = grid(&d["sequencerFields"], 256);
        for (r, row) in song.iter().enumerate() {
            assert_eq!(&p.song[r][..], &row[..], "{name} song row {r}");
        }
        assert_eq!(p.track_type.to_vec(), nums(&d["trackType"]), "{name}");
        assert_eq!(p.track_assignment.to_vec(), nums(&d["trackAssignment"]), "{name}");
        let pats = d["patterns"].as_array().unwrap();
        for (i, j) in pats.iter().enumerate() {
            let pat = &p.patterns[i];
            assert_eq!(pat.name.to_vec(), nums(&j["name"]), "{name} pattern {i}");
            assert_eq!(pat.length as u64, j["length"].as_u64().unwrap());
            assert_eq!(pat.clock as u64, j["clock"].as_u64().unwrap());
            match (&pat.rows, j["rows"].is_null()) {
                (None, true) => {}
                (Some(r), false) => {
                    let want = grid(&j["rows"], 64);
                    for (k, row) in r.iter().enumerate() {
                        assert_eq!(&row[..], &want[k][..], "{name} pattern {i} row {k}");
                    }
                }
                _ => panic!("{name} pattern {i}: used/unused differs"),
            }
        }
        let nsa = nums(&d["projectExtra"]["patternNSA"]);
        for (i, v) in nsa.iter().enumerate() {
            assert_eq!(p.pattern_nsa(i), *v, "{name} patternNSA {i}");
        }
        assert_eq!(p.bpm() as u64, d["projectExtra"]["settings"]["selectedBPM"].as_u64().unwrap(), "{name}");
        for t in 0..8 {
            let rec = p.per_track(t);
            let j = &d["projectExtra"]["perTrack"][t];
            assert_eq!(rec[0] as u64, j["trackDivider"].as_u64().unwrap(), "{name} track {t}");
            if let Some(b) = j.get("trigger16") {
                assert_eq!(rec[23..39].to_vec(), nums(&b["matrixDestination"]));
                assert_eq!(rec[39..55].to_vec(), nums(&b["matrixType"]));
            }
        }
    }
}

/// Clear a project, then write its song, patterns and BPM back from the
/// JSON: the result must be the original file.
#[test]
fn writer_rebuilds_projects_from_json() {
    for name in NAMES {
        let (bytes, d) = load(name);
        let mut p = Project::parse(&bytes).unwrap();
        p.clear_song();
        p.set_bpm(120);
        let colours = grid(&d["sequencerExtra"], 256);
        let song = grid(&d["sequencerFields"], 256);
        for r in 0..256 {
            p.song[r].copy_from_slice(&song[r]);
            p.song_colours[r * 8..r * 8 + 8].copy_from_slice(&colours[r]);
        }
        for (i, j) in d["patterns"].as_array().unwrap().iter().enumerate() {
            if j["rows"].is_null() {
                continue;
            }
            let want = grid(&j["rows"], 64);
            let mut rows: nrd::Rows = [[0; nrd::COLS]; nrd::ROWS];
            for (k, row) in rows.iter_mut().enumerate() {
                row.copy_from_slice(&want[k]);
            }
            p.patterns[i].rows = Some(Box::new(rows));
        }
        for (i, v) in nums(&d["projectExtra"]["patternNSA"]).iter().enumerate() {
            p.set_pattern_nsa(i, *v);
        }
        p.set_bpm(d["projectExtra"]["settings"]["selectedBPM"].as_u64().unwrap() as u16);
        assert!(p.to_bytes() == bytes, "{name}: rebuilt file differs");
    }
}

#[test]
fn old_format_is_refused_with_advice() {
    let (mut bytes, _) = load("ACID");
    bytes[16] = 1;
    bytes[17] = 0x27;
    let e = Project::parse(&bytes).unwrap_err().to_string();
    assert!(e.contains("save it again"), "{e}");
}

#[test]
fn export_song_to_tracks() {
    let mut drums = vec![(0, Inst::Kick, 0.8), (10, Inst::Kick, 0.8), (4, Inst::Snare, 0.7), (12, Inst::Snare, 0.7)];
    for s in (0..16).step_by(2) {
        drums.push((s, Inst::Hat, 0.35));
    }
    let clip = render(110.0, 8, 0.5, 0, &drums);
    let a = analysis::analyze(&clip);
    let notes = |_| vec![(0, 3, 28u8, 0.8), (4, 2, 28, 0.7), (6, 2, 31, 0.7), (8, 4, 33, 0.8), (12, 2, 38, 0.7), (14, 2, 35, 0.7)];
    let b = render_bass(110.0, 0.5, clip.samples.len(), 8, notes);
    let line = bass::track(
        &noisenerd::audio::AudioClip { name: "b".into(), samples: b, sample_rate: common::SR, source_channels: 1 },
        true,
    );
    let d = a.drums.as_ref().unwrap();
    let grid = line.to_grid(a.tempo.as_ref().unwrap(), d);
    // Whole song in 1-bar patterns.
    let bars = d.bars();
    let song = Song {
        drums: (0..bars).map(|i| d.bar_range(i, 1)).collect(),
        bass: (0..bars).map(|i| grid.bar_range(i, 1)).collect(),
        melody: Vec::new(),
        bpm: 109.7,
        groove: vec![7, 5],
        melody_cv_high: true,
        vocal: vec![],
    };
    let (p, report) = export::build(&export::default_template(), &song).unwrap();
    assert_eq!(report.drum_track, Some(0));
    assert_eq!(report.bass_track, Some(1));
    assert_eq!(report.melody_track, Some(2));
    assert_eq!(report.bpm, 110);
    assert_eq!(report.song_rows, bars);
    // Same bars reuse the same patterns.
    let used: Vec<(u8, u8)> = p.song[..bars].iter().map(|r| (r[0], r[1])).collect();
    assert!(report.patterns <= 6, "{} patterns: {used:?}", report.patterns);

    // Read the file back.
    let p = Project::parse(&p.to_bytes()).unwrap();
    assert_eq!(p.bpm(), 110);
    assert_eq!(p.track_type[0], track_type::TRIGGER16);
    assert_eq!(p.track_assignment[0], 1); // NSA1
    assert_eq!(p.track_type[1], track_type::CV_GATE);
    assert_eq!(p.track_assignment[1], 0); // modular
    assert_eq!(p.track_type[2], track_type::MIDI);
    assert_eq!(p.track_assignment[2], 5);
    // The template's MIDI settings are kept: channel 1, automation limit 4.
    assert_eq!(p.per_track(2)[31], 4);
    assert_eq!(&p.per_track(2)[41..44], &[255, 255, 255]);
    let row = 3;
    let dp = p.song[row][0] as usize;
    let bp = p.song[row][1] as usize;
    assert_eq!(p.pattern_nsa(dp), track_type::TRIGGER16);
    assert_eq!(p.pattern_nsa(bp), track_type::CV_GATE);
    let dr = p.patterns[dp].rows.as_ref().unwrap();
    let br = p.patterns[bp].rows.as_ref().unwrap();
    assert_eq!(p.patterns[dp].length, 16);
    let kick: Vec<usize> = (0..16).filter(|&i| dr[i][0] == export::TRIGGER).collect();
    let snare: Vec<usize> = (0..16).filter(|&i| dr[i][1] == export::TRIGGER).collect();
    assert_eq!(kick, vec![0, 10]);
    assert_eq!(snare, vec![4, 12]);
    // Bass: E-1 = MIDI 28 = NerdSEQ 16, note off on row 3.
    let notes: Vec<(usize, u8)> = (0..16).filter(|&i| br[i][0] != nrd::EMPTY).map(|i| (i, br[i][0])).collect();
    assert_eq!(notes, vec![(0, 16), (3, nrd::NOTE_OFF), (4, 16), (6, 19), (8, 21), (12, 26), (14, 23)]);
    // Gate: on at notes (off-and-on after a held note), off at the note off.
    let gates: Vec<(usize, u8)> = (0..16).filter(|&i| br[i][3] != nrd::EMPTY).map(|i| (i, br[i][3])).collect();
    assert_eq!(
        gates,
        vec![(0, 0x02), (3, 0x00), (4, 0xFE), (6, 0x02), (8, 0x02), (12, 0x02), (14, 0x02)]
    );
    // MOD: two bytes, 000-FFF.
    for i in [0, 4, 6, 8, 12, 14] {
        let m = br[i][4] as u16 | (br[i][5] as u16) << 8;
        assert!((0x020..=0xFE0).contains(&m), "row {i}: MOD {m:03X}");
    }
    assert_eq!((br[1][4], br[1][5]), (nrd::EMPTY, nrd::EMPTY));
    assert_eq!(dr[0][0], 0x40);
    // Groove column alternates 07 05.
    assert_eq!((0..4).map(|i| dr[i][20]).collect::<Vec<_>>(), vec![7, 5, 7, 5]);
    assert_eq!(br[1][20], 5);
    // Rows after the song are empty.
    assert!(p.song[bars..].iter().all(|r| r.iter().all(|&c| c == nrd::EMPTY)));
}

#[test]
fn file_names_fit_nerdseq() {
    assert_eq!(export::file_name("my song (final).wav", 120.4), "MYSON120.NRD");
    assert_eq!(export::file_name("nas-1", 134.98), "NAS1135.NRD");
    assert_eq!(export::file_name("!!", 90.0), "NN90.NRD");
}
