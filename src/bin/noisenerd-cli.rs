//! Command-line analysis: `noisenerd-cli <audio file>`.
//!
//! `noisenerd-cli <audio file> --out <folder>` runs the full system as the
//! GUI does with "Isolate parts" on (Demucs, then drums, bass, key and
//! melody) and writes a NerdSEQ project (whole song, 2-bar patterns) and
//! MIDI files for drums, bass, melody and vocal into the folder.

use std::path::PathBuf;

use noisenerd::analysis::{self, nerdseq_groove};
use noisenerd::analysis::bass::{self, BassCell, note_name};
use noisenerd::analysis::key;
use noisenerd::analysis::melody::{self, MelodyCell, VOICES};
use noisenerd::audio;

fn main() -> anyhow::Result<()> {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    let Some(path) = args.get(1).map(PathBuf::from) else {
        eprintln!("usage: noisenerd-cli <audio file> [--out <folder>]");
        std::process::exit(2);
    };
    if let Some(i) = args.iter().position(|a| a == "--out") {
        let Some(out) = args.get(i + 1).map(PathBuf::from) else {
            eprintln!("--out needs a folder");
            std::process::exit(2);
        };
        return full(&path, &out);
    }
    let clip = audio::load_file(&path)?;
    println!(
        "{}: {:.1} s, {} Hz, {} ch",
        clip.name,
        clip.duration(),
        clip.sample_rate,
        clip.source_channels
    );
    let a = analysis::analyze(&clip);
    println!("onsets: {}", a.onsets.len());
    match &a.tempo {
        Some(t) => println!(
            "tempo: {:.2} BPM (confidence {:.0}%), first beat at {:.3} s",
            t.bpm,
            t.confidence * 100.0,
            t.first_beat
        ),
        None => println!("tempo: not found (clip too short or no rhythm)"),
    }
    if let Some(s) = &a.swing {
        println!(
            "swing: {:.1}% on {} ({} off-beat hits)",
            s.percent(),
            s.grid.label(),
            s.offbeat_hits
        );
        for base in [6u8, 12] {
            let g = nerdseq_groove(s, base);
            println!(
                "NerdSEQ groove (base {base:02X}): {}  plays {:.1}%",
                g.hex(),
                g.played_ratio() * 100.0
            );
        }
    }
    if let Some(d) = &a.drums {
        let p = d.typical_loop(1);
        println!("drums: {} bars, typical 1-bar loop (velocity hex):", d.bars());
        print!("row ");
        for lane in noisenerd::analysis::drums::LANES {
            print!(" {:>5}", lane.label());
        }
        println!();
        for (row, cell) in p.cells.iter().enumerate() {
            print!("{row:02X}  ");
            for v in cell {
                match v {
                    Some(v) => print!(" {v:>5X}"),
                    None => print!(" {:>5}", "--"),
                }
            }
            println!();
        }
    }
    let line = bass::track(&clip, false);
    if let Some(k) = key::estimate_key(&clip, Some(&line)) {
        println!("key: {} (next best: {})", k.name(), k.runner_up.name());
    }
    if let (Some(t), Some(d)) = (&a.tempo, &a.drums) {
        let grid = line.to_grid(t, d);
        println!(
            "bass: {} notes (from the low end of the mix), tuning {:+.0} cents, typical 1-bar loop:",
            grid.notes.len(),
            line.tuning * 100.0
        );
        for (row, cell) in grid.typical_loop(1).cells.iter().enumerate() {
            let text = match cell {
                BassCell::Note { midi, velocity, slide, ticks } => format!(
                    "{} {velocity:02X}{}{}",
                    note_name(*midi),
                    if *slide { " slide" } else { "" },
                    ticks.map(|t| format!(" {t} ticks")).unwrap_or_default()
                ),
                BassCell::Hold => " |".into(),
                BassCell::Off => "[ ]".into(),
                BassCell::Empty => "---".into(),
            };
            println!("{row:02X}   {text}");
        }
        let m = melody::transcribe(&clip, false)?;
        let mg = m.to_grid(t, d);
        println!("melody: {} notes (from the full mix, above 120 Hz), typical 1-bar loop:", mg.notes.len());
        for (row, cells) in mg.typical_loop(1).rows.iter().enumerate() {
            print!("{row:02X} ");
            for c in cells.iter().take(VOICES) {
                let text = match c {
                    MelodyCell::Note { midi, velocity } => format!("{} {velocity:02X}", note_name(*midi)),
                    MelodyCell::Hold => " |    ".into(),
                    MelodyCell::Off => "[ ]   ".into(),
                    MelodyCell::Empty => "---   ".into(),
                };
                print!("  {text}");
            }
            println!();
        }
    }
    Ok(())
}

/// The whole system, as the GUI with "Isolate parts" on.
fn full(path: &std::path::Path, out: &std::path::Path) -> anyhow::Result<()> {
    use noisenerd::export::{self, Song};
    use noisenerd::midi;
    use noisenerd::separate::{self, Progress, Separator};

    let t0 = std::time::Instant::now();
    let clip = audio::load_file(path)?;
    println!("{}: {:.1} s, {} Hz, {} ch", clip.name, clip.duration(), clip.sample_rate, clip.source_channels);
    let mix = analysis::analyze(&clip);
    // The stems go to <out>/stems; a later run on the same file uses them
    // again and skips Demucs.
    let stem_dir = out.join("stems").join(clip.name.replace(['/', '\\', ':'], "_"));
    let stems = match load_stems(&stem_dir) {
        Some(s) => {
            println!("using the stems in {}", stem_dir.display());
            Some(s)
        }
        None => match separate::find_model() {
            Some(m) => {
                println!("isolating parts with Demucs ({})", m.display());
                let s = Separator::load(&m)?.separate(&clip, &Progress::default())?;
                std::fs::create_dir_all(&stem_dir)?;
                for (name, st) in separate::SOURCES.iter().zip(&s.sources) {
                    separate::write_wav(&stem_dir.join(format!("{name}.wav")), st, separate::MODEL_RATE)?;
                }
                Some(s)
            }
            None => {
                println!("Demucs model not found: using the full mix");
                None
            }
        },
    };
    let name = clip.name.clone();
    let a = match stems.as_ref().and_then(|s| s.mono_clip("drums", "drums")) {
        Some(d) => analysis::analyze(&d),
        None => mix,
    };
    let (Some(t), Some(d)) = (a.tempo.as_ref(), a.drums.as_ref()) else {
        anyhow::bail!("no tempo found");
    };
    println!("tempo: {:.2} BPM (confidence {:.0}%)", t.bpm, t.confidence * 100.0);
    if let Some(s) = &a.swing {
        println!("swing: {:.1}% on {}", s.percent(), s.grid.label());
    }
    let line = match stems.as_ref().and_then(|s| s.mono_clip("bass", "bass")) {
        Some(b) => bass::track(&b, true),
        None => bass::track(&clip, false),
    };
    let harmony = stems.as_ref().and_then(|s| s.mono_mix(&["other", "vocals"], &name));
    if let Some(k) = key::estimate_key(harmony.as_ref().unwrap_or(&clip), Some(&line)) {
        println!("key: {}{}", k.name(), if k.is_close() { format!(" (or {})", k.runner_up.name()) } else { String::new() });
    }
    let mel = match &stems {
        Some(s) => melody::transcribe_stems(s, &name)?,
        None => melody::transcribe(&clip, false)?,
    }
    .without_bass(&line);
    // The sung line from the vocals stem (only with isolated parts).
    let vocal = match &stems {
        Some(s) => melody::transcribe_vocals(s, &name)?,
        None => melody::Melody::default(),
    };
    let bass_grid = line.to_grid(t, d);
    let mel_grid = mel.to_grid(t, d);
    let vocal_grid = vocal.to_grid(t, d);
    println!(
        "{} bars, drum hits {}, bass notes {}, melody notes {} (bend points {}), vocal notes {}",
        d.bars(),
        d.hits.len(),
        bass_grid.notes.len(),
        mel_grid.notes.len(),
        mel.bends.len(),
        vocal_grid.notes.len()
    );
    let groove = a.swing.as_ref().map(|s| nerdseq_groove(s, 6).steps).unwrap_or(vec![6, 6]);
    println!("groove: {:02X?}", groove);

    let p = d.typical_loop(1);
    let bp = bass_grid.typical_loop(1);
    let mp = mel_grid.typical_loop(1);
    println!("typical 1-bar loop:");
    println!("row   KICK SNAR CHAT OHAT | BASS     | MEL1     MEL2     MEL3     MEL4");
    for row in 0..16 {
        print!("{row:02X}  ");
        for v in p.cells[row] {
            match v {
                Some(v) => print!(" {v:>4X}"),
                None => print!(" {:>4}", "--"),
            }
        }
        let cell = |c: &MelodyCell| match c {
            MelodyCell::Note { midi, velocity } => format!("{} {velocity:02X}", note_name(*midi)),
            MelodyCell::Hold => " |      ".into(),
            MelodyCell::Off => "[ ]     ".into(),
            MelodyCell::Empty => "---     ".into(),
        };
        let b = match bp.cells[row] {
            BassCell::Note { midi, velocity, .. } => format!("{} {velocity:02X}", note_name(midi)),
            BassCell::Hold => " |      ".into(),
            BassCell::Off => "[ ]     ".into(),
            BassCell::Empty => "---     ".into(),
        };
        print!(" | {b:<8} |");
        for v in 0..VOICES {
            print!(" {:<8}", cell(&mp.rows[row][v]));
        }
        println!();
    }

    std::fs::create_dir_all(out)?;
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let rows = d.bars().div_ceil(2);
    let song = Song {
        drums: (0..rows).map(|i| d.bar_range(i * 2, 2)).collect(),
        bass: (0..rows).map(|i| bass_grid.bar_range(i * 2, 2)).collect(),
        melody: (0..rows).map(|i| mel_grid.bar_range(i * 2, 2)).collect(),
        vocal: (0..rows).map(|i| vocal_grid.bar_range(i * 2, 2)).collect(),
        bpm: t.bpm,
        groove,
        melody_cv_high: true,
    };
    let (proj, report) = export::build(&export::default_template(), &song)?;
    let nrd = out.join(export::file_name(&stem, t.bpm));
    std::fs::write(&nrd, proj.to_bytes())?;
    println!("wrote {}: {}", nrd.display(), report.summary());
    let pos = d.beat_positions;
    let mut files = vec![
        ("drums", midi::drums_to_smf(&d.bar_range(0, d.bars()), t.bpm, &pos, "NoiseNerd drums")),
        ("bass", midi::bass_to_smf(&bass_grid.bar_range(0, bass_grid.bars), t.bpm, &pos, "NoiseNerd bass")),
        ("melody", midi::melody_to_smf(&mel_grid.bar_range(0, mel_grid.bars), t.bpm, &pos, "NoiseNerd melody")),
    ];
    if !vocal_grid.notes.is_empty() {
        files.push(("vocal", midi::vocal_to_smf(&vocal_grid.bar_range(0, vocal_grid.bars), t.bpm, &pos, "NoiseNerd vocal")));
    }
    for (part, bytes) in files {
        let f = out.join(format!("{stem}-{part}.mid"));
        std::fs::write(&f, bytes)?;
        println!("wrote {}", f.display());
    }
    println!("done in {:.0} s", t0.elapsed().as_secs_f32());
    Ok(())
}

/// Read the four stems that an earlier run wrote, if they are all there.
fn load_stems(dir: &std::path::Path) -> Option<noisenerd::separate::Stems> {
    use noisenerd::separate::{MODEL_RATE, SOURCES, Stems};
    let mut sources = Vec::new();
    for name in SOURCES {
        let mut r = hound::WavReader::open(dir.join(format!("{name}.wav"))).ok()?;
        if r.spec().channels != 2 || r.spec().sample_rate != MODEL_RATE {
            return None;
        }
        let mut st = [Vec::new(), Vec::new()];
        for (i, s) in r.samples::<i16>().enumerate() {
            st[i % 2].push(s.ok()? as f32 / 32767.0);
        }
        sources.push(st);
    }
    Some(Stems { sources })
}
