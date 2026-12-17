//! Write demo\NNDEMO.NRD from demo\demo-bass-110bpm.wav: drums and bass
//! (Demucs bass stem) and melody (Demucs other stem), whole song in
//! 2-bar patterns, built-in template.
use noisenerd::analysis::{self, bass, melody, nerdseq_groove};
use noisenerd::export::{self, Song};
use noisenerd::separate::{Progress, Separator};

fn main() -> anyhow::Result<()> {
    let clip = noisenerd::audio::load_file("demo/demo-bass-110bpm.wav".as_ref())?;
    let a = analysis::analyze(&clip);
    let sep = Separator::load("models/htdemucs.onnx".as_ref())?;
    let stems = sep.separate(&clip, &Progress::default())?;
    let line = bass::track(&stems.mono_clip("bass", "bass").unwrap(), true);
    let (t, d) = (a.tempo.as_ref().unwrap(), a.drums.as_ref().unwrap());
    let grid = line.to_grid(t, d);
    let mel = melody::transcribe_stems(&stems, "keys")?.without_bass(&line).to_grid(t, d);
    let groove = a.swing.as_ref().map(|s| nerdseq_groove(s, 6).steps).unwrap_or(vec![6, 6]);
    let rows = d.bars().div_ceil(2);
    let song = Song {
        drums: (0..rows).map(|i| d.bar_range(i * 2, 2)).collect(),
        bass: (0..rows).map(|i| grid.bar_range(i * 2, 2)).collect(),
        melody: (0..rows).map(|i| mel.bar_range(i * 2, 2)).collect(),
        bpm: t.bpm,
        groove,
        melody_cv_high: true,
        vocal: vec![],
    };
    let (p, report) = export::build(&export::default_template(), &song)?;
    std::fs::write("demo/NNDEMO.NRD", p.to_bytes())?;
    println!("{}", report.summary());
    for (i, b) in song.bass.iter().enumerate().take(2) {
        println!("bass row {i}: {}", b.text());
    }
    Ok(())
}
