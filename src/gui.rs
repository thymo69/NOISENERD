//! Desktop GUI (egui).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use noisenerd::analysis::bass::{self, BassCell, BassLine, BassPattern, note_name};
use noisenerd::analysis::drums::{DrumPattern, LANE_COUNT, LANES};
use noisenerd::analysis::key::{self, KeyEstimate};
use noisenerd::analysis::melody::{self, Melody, MelodyCell, MelodyPattern, VOICES};
use noisenerd::analysis::{self, Analysis, nerdseq_groove};
use noisenerd::audio::{self, AudioClip, InputChoice, LiveRecorder};
use noisenerd::export;
use noisenerd::midi;
use noisenerd::nrd::Project;
use noisenerd::separate::{self, Progress, Separator, Stems};

const ACCENT: Color32 = Color32::from_rgb(0x4F, 0xD1, 0xA5);
const BEAT: Color32 = Color32::from_rgb(0xE8, 0xB0, 0x4A);
const WAVE: Color32 = Color32::from_rgb(0x7A, 0x9C, 0xC6);
const LANE_COLORS: [Color32; LANE_COUNT] = [
    Color32::from_rgb(0xE8, 0x6A, 0x5A),
    Color32::from_rgb(0x6A, 0xB7, 0xE8),
    Color32::from_rgb(0x4F, 0xD1, 0xA5),
    Color32::from_rgb(0xB4, 0x8C, 0xE8),
];
const BASS: Color32 = Color32::from_rgb(0xD8, 0xE0, 0x5A);
const MELODY: Color32 = Color32::from_rgb(0xF0, 0x8C, 0xC8);
const VOCAL: Color32 = Color32::from_rgb(0xFF, 0xD2, 0x5A);
const LIVE_SECONDS: f32 = 6.0;
const PEAK_COLUMNS: usize = 4096;

pub fn run(open: Option<PathBuf>) -> anyhow::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("NoiseNerd")
            .with_inner_size([1100.0, 700.0])
            .with_min_inner_size([640.0, 420.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "NoiseNerd",
        options,
        Box::new(|cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            let mut app = App::default();
            app.model_path = separate::find_model();
            app.demucs = app.model_path.is_some();
            if let Some(path) = open {
                app.open_file(&cc.egui_ctx, path);
            }
            Ok(Box::new(app))
        }),
    )
    .map_err(|e| anyhow::anyhow!("GUI error: {e}"))
}

struct JobResult {
    clip: Arc<AudioClip>,
    mix_analysis: Analysis,
    stems: Option<Arc<Stems>>,
    drum_analysis: Option<Analysis>,
    separator: Option<Arc<Separator>>,
    bass: BassLine,
    key: Option<KeyEstimate>,
    melody: Melody,
    /// The sung line from the vocals stem (empty without isolation).
    vocal: Melody,
    /// Why separation did not run, if it was asked for.
    note: Option<String>,
}

type Job = Receiver<Result<JobResult, String>>;

struct Loaded {
    clip: Arc<AudioClip>,
    /// (min, max) per column over the whole clip.
    peaks: Vec<(f32, f32)>,
    /// Analysis of the full mix.
    mix_analysis: Analysis,
    /// Analysis of the drum stem (Demucs), when separation ran.
    drum_analysis: Option<Analysis>,
    stems: Option<Arc<Stems>>,
    bass: BassLine,
    key: Option<KeyEstimate>,
    melody: Melody,
    vocal: Melody,
    /// Show the drum-stem analysis (true) or the full mix (false).
    use_stem: bool,
}

impl Loaded {
    fn analysis(&self) -> &Analysis {
        match (&self.drum_analysis, self.use_stem) {
            (Some(a), true) => a,
            _ => &self.mix_analysis,
        }
    }
    fn analysis_mut(&mut self) -> &mut Analysis {
        match (&mut self.drum_analysis, self.use_stem) {
            (Some(a), true) => a,
            _ => &mut self.mix_analysis,
        }
    }
}

#[derive(Default)]
struct App {
    loaded: Option<Loaded>,
    recorder: Option<LiveRecorder>,
    job: Option<Job>,
    status: String,
    fine_groove: bool,
    inputs: Option<Vec<InputChoice>>,
    selected_input: usize,
    drums: DrumView,
    /// Isolate drums with Demucs before drum detection.
    demucs: bool,
    model_path: Option<std::path::PathBuf>,
    separator: Option<Arc<Separator>>,
    progress: Option<Progress>,
    /// NerdSEQ project to use as template (None = built-in).
    nrd_template: Option<(PathBuf, Project)>,
}

#[derive(Default)]
struct DrumView {
    /// Show bars from `start_bar` instead of the typical loop.
    single_bars: bool,
    start_bar: usize,
    /// 0 = 1 bar, 1 = 2 bars, 2 = 4 bars.
    length: usize,
    /// Write MIDI on a straight grid (no swing).
    midi_straight: bool,
    /// Mono melody CV track: keep the lowest note where notes overlap
    /// (default: the highest).
    cv_low: bool,
}

impl DrumView {
    fn bars(&self) -> usize {
        1 << self.length.min(2)
    }
}

impl App {
    fn start_job(&mut self, ctx: &egui::Context, work: impl FnOnce() -> Result<AudioClip, String> + Send + 'static) {
        let (tx, rx) = channel();
        let ctx = ctx.clone();
        let model = if self.demucs { self.model_path.clone() } else { None };
        let cached = self.separator.clone();
        let progress = Progress::default();
        self.progress = model.is_some().then(|| progress.clone());
        std::thread::spawn(move || {
            let result = work().map(|clip| {
                let mix_analysis = analysis::analyze(&clip);
                let mut out = JobResult {
                    clip: Arc::new(clip),
                    mix_analysis,
                    stems: None,
                    drum_analysis: None,
                    separator: cached,
                    bass: BassLine::default(),
                    key: None,
                    melody: Melody::default(),
                    vocal: Melody::default(),
                    note: None,
                };
                if let Some(path) = model {
                    let sep = match out.separator.clone() {
                        Some(s) => Ok(s),
                        None => Separator::load(&path).map(Arc::new),
                    };
                    match sep.and_then(|sep| {
                        out.separator = Some(sep.clone());
                        sep.separate(&out.clip, &progress)
                    }) {
                        Ok(stems) => {
                            if let Some(drums) = stems.mono_clip("drums", &format!("{} (drums)", out.clip.name)) {
                                out.drum_analysis = Some(analysis::analyze(&drums));
                            }
                            out.stems = Some(Arc::new(stems));
                        }
                        Err(e) => out.note = Some(format!("Isolation skipped: {e:#}")),
                    }
                }
                // Bass from the bass stem, else from the low end of the mix.
                // Key from the stems without drums, else from the mix.
                let name = &out.clip.name;
                let bass_stem = out.stems.as_ref().and_then(|s| s.mono_clip("bass", &format!("{name} (bass)")));
                out.bass = match &bass_stem {
                    Some(c) => bass::track(c, true),
                    None => bass::track(&out.clip, false),
                };
                let harmony = out.stems.as_ref().and_then(|s| s.mono_mix(&["other", "vocals"], name));
                out.key = key::estimate_key(harmony.as_ref().unwrap_or(&out.clip), Some(&out.bass));
                // Melody and chords from the stems without drums and bass.
                let mel = match &out.stems {
                    Some(s) => melody::transcribe_stems(s, name),
                    None => melody::transcribe(&out.clip, false),
                };
                match mel {
                    Ok(m) => out.melody = m.without_bass(&out.bass),
                    Err(e) => out.note = Some(format!("Melody skipped: {e:#}")),
                }
                if let Some(s) = &out.stems {
                    match melody::transcribe_vocals(s, name) {
                        Ok(v) => out.vocal = v,
                        Err(e) => out.note = Some(format!("Vocal skipped: {e:#}")),
                    }
                }
                out
            });
            let _ = tx.send(result);
            ctx.request_repaint();
        });
        self.job = Some(rx);
        self.status = "Analysing…".into();
    }

    fn open_file(&mut self, ctx: &egui::Context, path: PathBuf) {
        self.status = format!("Loading {}…", path.display());
        self.start_job(ctx, move || audio::load_file(&path).map_err(|e| format!("{e:#}")));
    }

    fn poll_job(&mut self) {
        let Some(rx) = &self.job else { return };
        if let Ok(result) = rx.try_recv() {
            self.job = None;
            self.progress = None;
            match result {
                Ok(r) => {
                    self.status = r.note.clone().unwrap_or_else(|| format!("Loaded {}", r.clip.name));
                    if r.separator.is_some() {
                        self.separator = r.separator.clone();
                    }
                    let peaks = compute_peaks(&r.clip.samples, PEAK_COLUMNS);
                    let use_stem = r.drum_analysis.is_some();
                    self.loaded = Some(Loaded {
                        clip: r.clip,
                        peaks,
                        mix_analysis: r.mix_analysis,
                        drum_analysis: r.drum_analysis,
                        stems: r.stems,
                        bass: r.bass,
                        key: r.key,
                        melody: r.melody,
                        vocal: r.vocal,
                        use_stem,
                    });
                }
                Err(e) => self.status = format!("Error: {e}"),
            }
        }
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("NOISENERD").monospace().strong().color(ACCENT));
            ui.separator();
            let busy = self.job.is_some();
            let recording = self.recorder.is_some();
            if ui
                .add_enabled(!busy && !recording, egui::Button::new("Open audio file…"))
                .clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("Audio", &["wav", "mp3", "flac", "ogg", "aif", "aiff"])
                    .pick_file()
            {
                self.open_file(ui.ctx(), path);
            }
            if recording {
                if ui.button("↺ Restart").on_hover_text("Clear the recording and start again").clicked()
                    && let Some(rec) = &self.recorder
                {
                    rec.reset();
                }
                if ui.button("✕ Cancel").on_hover_text("Stop and throw the recording away").clicked() {
                    self.recorder = None;
                    self.status = "Recording discarded.".into();
                }
                if ui.button(RichText::new("■ Stop and analyse").color(Color32::LIGHT_RED)).clicked()
                    && let Some(rec) = self.recorder.take()
                {
                    let clip = rec.stop();
                    if clip.duration() < 3.0 {
                        self.status = "Recording too short: record at least 3 seconds.".into();
                    } else {
                        self.start_job(ui.ctx(), move || Ok(clip));
                    }
                }
            } else {
                let inputs = self.inputs.get_or_insert_with(audio::list_inputs);
                if self.selected_input >= inputs.len() {
                    self.selected_input = 0;
                }
                let current = inputs
                    .get(self.selected_input)
                    .map(|c| c.label.clone())
                    .unwrap_or_else(|| "No recording device found".into());
                egui::ComboBox::from_id_salt("input")
                    .width(260.0)
                    .selected_text(current)
                    .show_ui(ui, |ui| {
                        for (i, c) in inputs.iter().enumerate() {
                            ui.selectable_value(&mut self.selected_input, i, &c.label);
                        }
                    });
                if ui.button("⟳").on_hover_text("Find devices again").clicked() {
                    self.inputs = None;
                }
                let choice = self.inputs.as_ref().and_then(|v| v.get(self.selected_input)).cloned();
                if ui
                    .add_enabled(!busy && choice.is_some(), egui::Button::new("● Record"))
                    .clicked()
                    && let Some(choice) = choice
                {
                    match LiveRecorder::start(&choice) {
                        Ok(r) => {
                            self.status = format!("Recording from {}", r.device_name);
                            self.recorder = Some(r);
                        }
                        Err(e) => self.status = format!("Error: {e:#}"),
                    }
                }
            }
            ui.separator();
            ui.add_enabled_ui(self.model_path.is_some() && !busy && !recording, |ui| {
                ui.checkbox(&mut self.demucs, "Isolate parts (Demucs)").on_hover_text(match &self.model_path {
                    Some(p) => format!("Separate drums and bass with the HTDemucs model before detection. Slower: about 30-60 s per minute of audio.\nModel: {}", p.display()),
                    None => format!("Model file {} not found. Put it in the models folder next to bin.", separate::MODEL_FILE),
                });
            });
            if !recording
                && self.loaded.is_some()
                && ui.button("✕ Clear").on_hover_text("Remove the loaded audio and results").clicked()
            {
                self.loaded = None;
                self.status.clear();
            }
            ui.separator();
            ui.label(RichText::new(&self.status).weak());
        });
    }

    fn results(&mut self, ui: &mut egui::Ui) {
        let Some(loaded) = &mut self.loaded else {
            ui.add_space(40.0);
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("Open or drop an audio file, or record live input.").size(18.0));
                ui.label(RichText::new("WAV, MP3, FLAC, OGG. Use at least 10 seconds for a good tempo reading.").weak());
            });
            return;
        };
        let clip = &loaded.clip;
        ui.label(
            RichText::new(format!(
                "{}   ·   {:.1} s   ·   {} Hz   ·   {} ch   ·   {} hits found",
                clip.name,
                clip.duration(),
                clip.sample_rate,
                clip.source_channels,
                loaded.analysis().onsets.len()
            ))
            .monospace(),
        );
        ui.add_space(6.0);
        draw_waveform(ui, &loaded.peaks, loaded.analysis(), 180.0);
        if loaded.drum_analysis.is_some() {
            ui.horizontal(|ui| {
                ui.label(RichText::new("SOURCE").monospace().color(ACCENT));
                ui.selectable_value(&mut loaded.use_stem, true, "Isolated drums (Demucs)");
                ui.selectable_value(&mut loaded.use_stem, false, "Full mix");
                if let Some(stems) = loaded.stems.clone() {
                    ui.separator();
                    for name in separate::SOURCES {
                        if ui.small_button(format!("Save {name} WAV…")).clicked()
                            && let Some(path) = rfd::FileDialog::new()
                                .add_filter("WAV", &["wav"])
                                .set_file_name(format!("{name}.wav"))
                                .save_file()
                            && let Some(st) = stems.get(name)
                        {
                            self.status = match separate::write_wav(&path, st, separate::MODEL_RATE) {
                                Ok(()) => format!("Saved {}", path.display()),
                                Err(e) => format!("Error: {e:#}"),
                            };
                        }
                    }
                }
            });
        }
        ui.add_space(10.0);

        let key = loaded.key.clone();
        let a = loaded.analysis_mut();
        egui::Grid::new("results").num_columns(2).spacing([24.0, 10.0]).show(ui, |ui| {
            ui.label(RichText::new("TEMPO").monospace().color(ACCENT));
            match &a.tempo {
                Some(t) => {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("{:.2} BPM", t.bpm)).size(24.0).strong());
                        ui.label(RichText::new(format!("confidence {:.0}%", t.confidence * 100.0)).weak());
                    });
                }
                None => {
                    ui.label("Not found. The clip is too short or has no clear rhythm.");
                }
            }
            ui.end_row();

            if a.tempo.is_some() {
                ui.label("");
                ui.horizontal(|ui| {
                    if ui.button("× 2").on_hover_text("Tempo is half of the real tempo").clicked() {
                        a.scale_tempo(2.0);
                    }
                    if ui.button("÷ 2").on_hover_text("Tempo is double the real tempo").clicked() {
                        a.scale_tempo(0.5);
                    }
                    if ui
                        .button("Shift ½ beat")
                        .on_hover_text("Beat markers sit on the off-beats")
                        .clicked()
                    {
                        a.shift_half_beat();
                    }
                });
                ui.end_row();
            }

            ui.label(RichText::new("SWING").monospace().color(ACCENT));
            match &a.swing {
                Some(s) if s.is_straight() => {
                    ui.label(RichText::new(format!("Straight ({:.0}%)", s.percent())).size(20.0));
                }
                Some(s) => {
                    ui.label(
                        RichText::new(format!("{:.0}% on {}", s.percent(), s.grid.label())).size(20.0),
                    );
                }
                None => {
                    ui.label("Not enough hits to measure.");
                }
            }
            ui.end_row();

            if let Some(s) = &a.swing {
                ui.label(RichText::new("NERDSEQ GROOVE").monospace().color(ACCENT));
                ui.vertical(|ui| {
                    let base = if self.fine_groove { 12 } else { 6 };
                    let g = nerdseq_groove(s, base);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(g.hex()).monospace().size(24.0).color(BEAT));
                        ui.label(
                            RichText::new(format!("repeat down the groove column · plays {:.1}%", g.played_ratio() * 100.0))
                                .weak(),
                        );
                    });
                    ui.checkbox(
                        &mut self.fine_groove,
                        "Fine resolution: base 0C (12 ticks per step, steps play twice as long)",
                    );
                });
                ui.end_row();
            }

            ui.label(RichText::new("KEY").monospace().color(ACCENT));
            match &key {
                Some(k) => {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(k.name()).size(20.0));
                        let note = if k.is_close() {
                            format!("or {} (almost the same match)", k.runner_up.name())
                        } else {
                            format!("next best: {}", k.runner_up.name())
                        };
                        ui.label(RichText::new(note).weak());
                    });
                }
                None => {
                    ui.label("Not found: no clear pitches.");
                }
            }
            ui.end_row();
        });
    }
}

impl App {
    fn drums_ui(&mut self, ui: &mut egui::Ui) {
        let Some(loaded) = &mut self.loaded else { return };
        let bass_line = loaded.bass.clone();
        let melody_line = loaded.melody.clone();
        let vocal_line = loaded.vocal.clone();
        let isolated = loaded.stems.is_some();
        let loaded_name = loaded.clip.name.clone();
        let a = loaded.analysis_mut();
        let view = &mut self.drums;
        ui.horizontal(|ui| {
            ui.label(RichText::new("DRUMS + BASS + MELODY + VOCAL").monospace().color(ACCENT));
            if a.drums.is_none() {
                ui.label("No drum pattern: the tempo was not found.");
            }
        });
        let Some(d) = &a.drums else { return };
        let total_bars = d.bars();

        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut view.single_bars, false, "Typical loop")
                .on_hover_text("The hits that play in most loops of the song");
            ui.selectable_value(&mut view.single_bars, true, "Bars from")
                .on_hover_text("The hits as played, from one bar on");
            if view.single_bars {
                view.start_bar = view.start_bar.min(total_bars.saturating_sub(1));
                ui.add(
                    egui::DragValue::new(&mut view.start_bar)
                        .range(0..=total_bars.saturating_sub(1))
                        .hexadecimal(2, false, true),
                );
                ui.label(RichText::new(format!("of {total_bars:02X}")).weak());
            }
            ui.separator();
            ui.label("Length");
            for (i, label) in ["1 bar", "2 bars", "4 bars"].iter().enumerate() {
                ui.selectable_value(&mut view.length, i, *label);
            }
            ui.separator();
            if ui
                .button("Shift bar start")
                .on_hover_text("Bar 1 starts one beat later. Use it if the kick is not on row 00.")
                .clicked()
            {
                a.shift_bar_start();
            }
        });
        let Some(d) = &a.drums else { return };
        let bars = view.bars();
        let pattern = if view.single_bars {
            d.bar_range(view.start_bar, bars)
        } else {
            d.typical_loop(bars)
        };
        let base = if self.fine_groove { 12 } else { 6 };
        let groove = a
            .swing
            .as_ref()
            .map(|s| nerdseq_groove(s, base).steps)
            .unwrap_or_else(|| vec![base, base]);
        let bass_grid = a.tempo.as_ref().map(|t| bass_line.to_grid(t, d)).unwrap_or_default();
        let bass_pattern = if view.single_bars {
            bass_grid.bar_range(view.start_bar, bars)
        } else {
            bass_grid.typical_loop(bars)
        };
        let melody_grid = a.tempo.as_ref().map(|t| melody_line.to_grid(t, d)).unwrap_or_default();
        let melody_pattern = if view.single_bars {
            melody_grid.bar_range(view.start_bar, bars)
        } else {
            melody_grid.typical_loop(bars)
        };
        let vocal_grid = a.tempo.as_ref().map(|t| vocal_line.to_grid(t, d)).unwrap_or_default();
        let vocal_pattern = if view.single_bars {
            vocal_grid.bar_range(view.start_bar, bars)
        } else {
            vocal_grid.typical_loop(bars)
        };
        let has_vocal = !vocal_grid.notes.is_empty();

        ui.add_space(6.0);
        ui.horizontal_top(|ui| {
            draw_tracker(ui, &pattern, &groove);
            ui.add_space(6.0);
            draw_bass(ui, &bass_pattern);
            ui.add_space(6.0);
            draw_melody(ui, &melody_pattern, VOICES, "MEL", MELODY);
            if has_vocal {
                ui.add_space(6.0);
                draw_melody(ui, &vocal_pattern, 1, "VOX", VOCAL);
            }
            ui.add_space(16.0);
            ui.vertical(|ui| {
                ui.label(RichText::new("HOW TO READ").monospace().color(ACCENT));
                ui.label("Rows are 16th-note steps (00–3F), as on the NerdSEQ.");
                ui.label("Drums: velocity in hex (01–7F). -- is no hit.");
                ui.label("GRV is the groove column value for that row.");
                ui.label("Bass: note (C-2 = MIDI 36) and velocity.");
                ui.label("A line means the note still plays. [ ] is note off.");
                ui.label("EXP: GL = slide (glide into the note), Dx = short gate of x+1 ticks.");
                ui.label("×2 … ×8 = a roll inside one step (ratchet E2-E8 in the .NRD).");
                ui.label(format!(
                    "Drum hits under {:02X} go to ghost lanes in the .NRD: 5 snare, 6 kick, 7 closed hat.",
                    export::GHOST_VELOCITY
                ));
                ui.label("Melody: up to 4 notes at once (the 4 note columns of a MIDI track). Column 1 gets the highest note.");
                ui.label("Vocal: the sung line, one note at a time (VOX), from the isolated vocals.");
                ui.label("PB: pitch bend in cents where one note plays alone (PBND in FX1 in the .NRD, range ±2 semitones).");
                ui.label(RichText::new("A hat on the same step as a snare can merge into the snare.").weak());
                ui.add_space(6.0);
                let source = if bass_line.isolated {
                    "Bass from the isolated bass (Demucs)."
                } else {
                    "Bass from the low end of the full mix. Tick Isolate parts for better results; kicks can show as low notes."
                };
                ui.label(RichText::new(source).weak());
                ui.label(
                    RichText::new(if melody_line.isolated {
                        "Melody from the isolated other parts (Demucs), or other parts and vocals when the other parts have no notes."
                    } else {
                        "Melody from the full mix (notes above 120 Hz). Tick Isolate parts for better results."
                    })
                    .weak(),
                );
                if !isolated {
                    ui.label(RichText::new("Vocal needs Isolate parts (Demucs).").weak());
                } else if !has_vocal {
                    ui.label(RichText::new("No sung notes found in the vocals.").weak());
                }
                if bass_line.tuning.abs() >= 0.1 {
                    ui.label(
                        RichText::new(format!("Tuning: {:+.0} cents from A440.", bass_line.tuning * 100.0)).weak(),
                    );
                }
                ui.add_space(10.0);
                ui.label(RichText::new("MIDI").monospace().color(ACCENT));
                ui.checkbox(&mut view.midi_straight, "Straight grid (no swing)");
                let positions = if view.midi_straight { [0.0, 0.25, 0.5, 0.75] } else { d.beat_positions };
                let bpm = a.tempo.as_ref().map(|t| t.bpm).unwrap_or(120.0);
                enum Save {
                    Drums(DrumPattern),
                    Bass(BassPattern),
                    Melody(MelodyPattern),
                    Vocal(MelodyPattern),
                }
                let mut save: Option<(Save, &str)> = None;
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Drums").color(LANE_COLORS[0]));
                    if ui.button("This pattern…").clicked() {
                        save = Some((Save::Drums(pattern.clone()), "noisenerd-drums-loop.mid"));
                    }
                    if ui.button("Whole song…").clicked() {
                        save = Some((Save::Drums(d.bar_range(0, total_bars)), "noisenerd-drums-song.mid"));
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Bass  ").color(BASS));
                    if ui.button("This pattern…").clicked() {
                        save = Some((Save::Bass(bass_pattern.clone()), "noisenerd-bass-loop.mid"));
                    }
                    if ui.button("Whole song…").clicked() {
                        save = Some((Save::Bass(bass_grid.bar_range(0, bass_grid.bars)), "noisenerd-bass-song.mid"));
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Melody").color(MELODY));
                    if ui.button("This pattern…").clicked() {
                        save = Some((Save::Melody(melody_pattern.clone()), "noisenerd-melody-loop.mid"));
                    }
                    if ui.button("Whole song…").clicked() {
                        save = Some((Save::Melody(melody_grid.bar_range(0, melody_grid.bars)), "noisenerd-melody-song.mid"));
                    }
                });
                if has_vocal {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Vocal ").color(VOCAL));
                        if ui.button("This pattern…").clicked() {
                            save = Some((Save::Vocal(vocal_pattern.clone()), "noisenerd-vocal-loop.mid"));
                        }
                        if ui.button("Whole song…").clicked() {
                            save = Some((Save::Vocal(vocal_grid.bar_range(0, vocal_grid.bars)), "noisenerd-vocal-song.mid"));
                        }
                    });
                }
                if let Some((p, name)) = save
                    && let Some(path) = rfd::FileDialog::new().add_filter("MIDI", &["mid"]).set_file_name(name).save_file()
                {
                    let bytes = match p {
                        Save::Drums(p) => midi::drums_to_smf(&p, bpm, &positions, "NoiseNerd drums"),
                        Save::Bass(p) => midi::bass_to_smf(&p, bpm, &positions, "NoiseNerd bass"),
                        Save::Melody(p) => midi::melody_to_smf(&p, bpm, &positions, "NoiseNerd melody"),
                        Save::Vocal(p) => midi::vocal_to_smf(&p, bpm, &positions, "NoiseNerd vocal"),
                    };
                    self.status = match std::fs::write(&path, bytes) {
                        Ok(()) => format!("Saved {}", path.display()),
                        Err(e) => format!("Error: cannot save MIDI: {e}"),
                    };
                }
                ui.label(RichText::new("Drums: channel 10, GM notes kick 36, snare 38, closed hat 42, open hat 46.").weak());
                ui.label(RichText::new("Bass: channel 1. Melody: channel 2. Vocal: channel 3.").weak());

                ui.add_space(10.0);
                ui.label(RichText::new("NERDSEQ PROJECT (.NRD)").monospace().color(ACCENT));
                let tname = match &self.nrd_template {
                    Some((path, _)) => path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                    None => "built-in (T1 Trigger16 NSA1, T2 CV/Gate, T3 MIDI, T4 CV/Gate melody, T7 MIDI vocal)".into(),
                };
                ui.horizontal(|ui| {
                    ui.label(format!("Template: {tname}"));
                    if ui.small_button("Choose…").on_hover_text(
                        "Use one of your NerdSEQ projects as template. Its track setup and settings stay; the song and patterns are replaced.",
                    ).clicked()
                        && let Some(path) = rfd::FileDialog::new().add_filter("NerdSEQ project", &["nrd", "NRD"]).pick_file()
                    {
                        match std::fs::read(&path).map_err(anyhow::Error::from).and_then(|b| Project::parse(&b)) {
                            Ok(p) => {
                                self.status = format!("Template: {}", path.display());
                                self.nrd_template = Some((path, p));
                            }
                            Err(e) => self.status = format!("Error: cannot use template: {e:#}"),
                        }
                    }
                    if self.nrd_template.is_some() && ui.small_button("Built-in").clicked() {
                        self.nrd_template = None;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Melody CV/Gate (one note at a time):");
                    ui.selectable_value(&mut view.cv_low, false, "High note");
                    ui.selectable_value(&mut view.cv_low, true, "Low note");
                })
                .response
                .on_hover_text("Which note the CV/Gate melody track plays where notes overlap.");
                let mut song: Option<export::Song> = None;
                let bpm_f = a.tempo.as_ref().map(|t| t.bpm).unwrap_or(120.0);
                ui.horizontal(|ui| {
                    if ui.button("Save this pattern…").on_hover_text("One drum, bass, melody and vocal pattern on song row 00").clicked() {
                        song = Some(export::Song {
                            drums: vec![pattern.clone()],
                            bass: vec![bass_pattern.clone()],
                            melody: vec![melody_pattern.clone()],
                            vocal: vec![vocal_pattern.clone()],
                            bpm: bpm_f,
                            groove: groove.clone(),
                            melody_cv_high: !view.cv_low,
                        });
                    }
                    if ui
                        .button("Save whole song…")
                        .on_hover_text(format!("The song in patterns of {bars} bar(s), one song row each. Same bars share a pattern."))
                        .clicked()
                    {
                        let rows = total_bars.div_ceil(bars);
                        song = Some(export::Song {
                            drums: (0..rows).map(|i| d.bar_range(i * bars, bars)).collect(),
                            bass: (0..rows).map(|i| bass_grid.bar_range(i * bars, bars)).collect(),
                            melody: (0..rows).map(|i| melody_grid.bar_range(i * bars, bars)).collect(),
                            vocal: (0..rows).map(|i| vocal_grid.bar_range(i * bars, bars)).collect(),
                            bpm: bpm_f,
                            groove: groove.clone(),
                            melody_cv_high: !view.cv_low,
                        });
                    }
                });
                if let Some(song) = song {
                    let template = match &self.nrd_template {
                        Some((_, p)) => p.clone(),
                        None => export::default_template(),
                    };
                    let stem = loaded_name.rsplit_once('.').map_or(loaded_name.as_str(), |(s, _)| s).to_string();
                    match export::build(&template, &song) {
                        Ok((p, report)) => {
                            if let Some(path) = rfd::FileDialog::new()
                                .add_filter("NerdSEQ project", &["NRD"])
                                .set_file_name(export::file_name(&stem, bpm_f))
                                .save_file()
                            {
                                self.status = match std::fs::write(&path, p.to_bytes()) {
                                    Ok(()) => format!("Saved {}: {}", path.display(), report.summary()),
                                    Err(e) => format!("Error: cannot save project: {e}"),
                                };
                            }
                        }
                        Err(e) => self.status = format!("Error: {e:#}"),
                    }
                }
                ui.label(RichText::new("Drums: trigger lanes 1-4 (kick, snare, closed hat, open hat). Bass: note, gate in the trigger column, velocity in the MOD column. Melody: MIDI track, notes and velocities in columns 1-4, and one note at a time on the next CV/Gate track (track 4 in the built-in template), written like the bass. Vocal: the next MIDI track after the melody (track 7 in the built-in template), note column 1. BPM is rounded to a whole number.").weak());
            });
        });
    }
}

/// Tracker-style grid: row number, one column per drum, groove column.
fn draw_tracker(ui: &mut egui::Ui, p: &DrumPattern, groove: &[u8]) {
    let font = FontId::monospace(13.0);
    let row_h = 18.0;
    let row_w = 34.0;
    let col_w = 62.0;
    let cols = LANE_COUNT + 1;
    let size = Vec2::new(row_w + col_w * cols as f32, row_h * (p.steps() + 1) as f32);
    let (resp, painter) = ui.allocate_painter(size, Sense::hover());
    let r = resp.rect;
    painter.rect_filled(r, 4.0, Color32::from_gray(16));
    let dim = Color32::from_gray(70);
    let col_x = |c: usize| r.left() + row_w + col_w * c as f32;

    // Header
    for (c, lane) in LANES.iter().enumerate() {
        painter.text(
            Pos2::new(col_x(c) + col_w * 0.5, r.top() + row_h * 0.5),
            Align2::CENTER_CENTER,
            lane.label(),
            font.clone(),
            LANE_COLORS[c],
        );
    }
    painter.text(
        Pos2::new(col_x(LANE_COUNT) + col_w * 0.5, r.top() + row_h * 0.5),
        Align2::CENTER_CENTER,
        "GRV",
        font.clone(),
        BEAT,
    );

    for (row, cell) in p.cells.iter().enumerate() {
        let y = r.top() + row_h * (row + 1) as f32;
        let row_rect = Rect::from_min_size(Pos2::new(r.left(), y), Vec2::new(r.width(), row_h));
        if row % 16 == 0 {
            painter.rect_filled(row_rect, 0.0, Color32::from_gray(36));
        } else if row % 4 == 0 {
            painter.rect_filled(row_rect, 0.0, Color32::from_gray(26));
        }
        let mid_y = y + row_h * 0.5;
        painter.text(
            Pos2::new(r.left() + 6.0, mid_y),
            Align2::LEFT_CENTER,
            format!("{row:02X}"),
            font.clone(),
            if row % 4 == 0 { BEAT } else { Color32::from_gray(120) },
        );
        for (c, lane) in LANES.iter().enumerate() {
            let cx = col_x(c) + col_w * 0.5;
            match cell[lane.index()] {
                Some(v) => {
                    let frac = v as f32 / 127.0;
                    let bar = Rect::from_min_size(
                        Pos2::new(col_x(c) + 6.0, y + 3.0),
                        Vec2::new((col_w - 12.0) * frac, row_h - 6.0),
                    );
                    painter.rect_filled(bar, 2.0, LANE_COLORS[c].gamma_multiply(0.30));
                    let n = p.counts.get(row).map_or(1, |c| c[lane.index()]);
                    let text = if n >= 2 { format!("{v:02X}×{n}") } else { format!("{v:02X}") };
                    painter.text(Pos2::new(cx, mid_y), Align2::CENTER_CENTER, text, font.clone(), Color32::WHITE);
                }
                None => {
                    painter.text(Pos2::new(cx, mid_y), Align2::CENTER_CENTER, "--", font.clone(), dim);
                }
            }
        }
        let g = groove[row % groove.len().max(1)];
        painter.text(
            Pos2::new(col_x(LANE_COUNT) + col_w * 0.5, mid_y),
            Align2::CENTER_CENTER,
            format!("{g:02X}"),
            font.clone(),
            BEAT.gamma_multiply(0.8),
        );
    }
}

/// Bass track: note and velocity columns, rows in line with `draw_tracker`.
fn draw_bass(ui: &mut egui::Ui, p: &BassPattern) {
    let font = FontId::monospace(13.0);
    let row_h = 18.0;
    let note_w = 52.0;
    let vel_w = 40.0;
    let gate_w = 40.0;
    let size = Vec2::new(note_w + vel_w + gate_w, row_h * (p.steps() + 1) as f32);
    let (resp, painter) = ui.allocate_painter(size, Sense::hover());
    let r = resp.rect;
    painter.rect_filled(r, 4.0, Color32::from_gray(16));
    let dim = Color32::from_gray(70);
    let nx = r.left() + note_w * 0.5;
    let vx = r.left() + note_w + vel_w * 0.5;
    let gx = r.left() + note_w + vel_w + gate_w * 0.5;
    painter.text(Pos2::new(nx, r.top() + row_h * 0.5), Align2::CENTER_CENTER, "BASS", font.clone(), BASS);
    painter.text(Pos2::new(vx, r.top() + row_h * 0.5), Align2::CENTER_CENTER, "VEL", font.clone(), BASS);
    painter.text(Pos2::new(gx, r.top() + row_h * 0.5), Align2::CENTER_CENTER, "EXP", font.clone(), BASS);
    for (row, cell) in p.cells.iter().enumerate() {
        let y = r.top() + row_h * (row + 1) as f32;
        let row_rect = Rect::from_min_size(Pos2::new(r.left(), y), Vec2::new(r.width(), row_h));
        if row % 16 == 0 {
            painter.rect_filled(row_rect, 0.0, Color32::from_gray(36));
        } else if row % 4 == 0 {
            painter.rect_filled(row_rect, 0.0, Color32::from_gray(26));
        }
        let mid_y = y + row_h * 0.5;
        match *cell {
            BassCell::Note { midi, velocity, slide, ticks } => {
                let exp = if slide {
                    "GL".to_string()
                } else {
                    ticks.map(|t| format!("D{:X}", t.clamp(1, 16) - 1)).unwrap_or_else(|| "--".into())
                };
                let color = if exp == "--" { dim } else { BASS };
                painter.text(Pos2::new(gx, mid_y), Align2::CENTER_CENTER, exp, font.clone(), color);
                let bar = Rect::from_min_size(Pos2::new(r.left() + 4.0, y + 2.0), Vec2::new(note_w - 8.0, row_h - 2.0));
                painter.rect_filled(bar, 2.0, BASS.gamma_multiply(0.25));
                painter.text(Pos2::new(nx, mid_y), Align2::CENTER_CENTER, note_name(midi), font.clone(), Color32::WHITE);
                painter.text(Pos2::new(vx, mid_y), Align2::CENTER_CENTER, format!("{velocity:02X}"), font.clone(), Color32::WHITE);
            }
            BassCell::Hold => {
                painter.line_segment(
                    [Pos2::new(nx, y), Pos2::new(nx, y + row_h)],
                    Stroke::new(3.0, BASS.gamma_multiply(0.45)),
                );
                painter.text(Pos2::new(vx, mid_y), Align2::CENTER_CENTER, "--", font.clone(), dim);
            }
            BassCell::Off => {
                painter.text(Pos2::new(nx, mid_y), Align2::CENTER_CENTER, "[ ]", font.clone(), BASS);
                painter.text(Pos2::new(vx, mid_y), Align2::CENTER_CENTER, "--", font.clone(), dim);
            }
            BassCell::Empty => {
                painter.text(Pos2::new(nx, mid_y), Align2::CENTER_CENTER, "---", font.clone(), dim);
                painter.text(Pos2::new(vx, mid_y), Align2::CENTER_CENTER, "--", font.clone(), dim);
            }
        }
    }
}

/// Melody voices: note and velocity for the first `voices` note columns.
fn draw_melody(ui: &mut egui::Ui, p: &MelodyPattern, voices: usize, label: &str, color: Color32) {
    let font = FontId::monospace(13.0);
    let row_h = 18.0;
    let note_w = 40.0;
    let vel_w = 26.0;
    let col_w = note_w + vel_w;
    let pb_w = 40.0;
    let pb_x = col_w * voices as f32 + pb_w * 0.5;
    let size = Vec2::new(col_w * voices as f32 + pb_w, row_h * (p.steps() + 1) as f32);
    let (resp, painter) = ui.allocate_painter(size, Sense::hover());
    let r = resp.rect;
    painter.rect_filled(r, 4.0, Color32::from_gray(16));
    let dim = Color32::from_gray(70);
    for v in 0..voices {
        let x = r.left() + col_w * v as f32;
        let name = if voices == 1 { label.to_string() } else { format!("{label}{}", v + 1) };
        painter.text(Pos2::new(x + col_w * 0.5, r.top() + row_h * 0.5), Align2::CENTER_CENTER, name, font.clone(), color);
    }
    painter.text(Pos2::new(r.left() + pb_x, r.top() + row_h * 0.5), Align2::CENTER_CENTER, "PB", font.clone(), color);
    for (row, cells) in p.rows.iter().enumerate() {
        let y = r.top() + row_h * (row + 1) as f32;
        let (pb, pb_color) = match p.bend.get(row).copied().flatten() {
            Some(c) if c != 0 => (format!("{c:+}"), Color32::WHITE),
            _ => ("--".to_string(), Color32::from_gray(70)),
        };
        let row_rect = Rect::from_min_size(Pos2::new(r.left(), y), Vec2::new(r.width(), row_h));
        if row % 16 == 0 {
            painter.rect_filled(row_rect, 0.0, Color32::from_gray(36));
        } else if row % 4 == 0 {
            painter.rect_filled(row_rect, 0.0, Color32::from_gray(26));
        }
        let mid_y = y + row_h * 0.5;
        painter.text(Pos2::new(r.left() + pb_x, mid_y), Align2::CENTER_CENTER, pb, font.clone(), pb_color);
        for (v, cell) in cells.iter().enumerate().take(voices) {
            let x = r.left() + col_w * v as f32;
            let nx = x + note_w * 0.5;
            let vx = x + note_w + vel_w * 0.5;
            match *cell {
                MelodyCell::Note { midi, velocity } => {
                    let bar = Rect::from_min_size(Pos2::new(x + 3.0, y + 2.0), Vec2::new(note_w - 6.0, row_h - 2.0));
                    painter.rect_filled(bar, 2.0, color.gamma_multiply(0.25));
                    painter.text(Pos2::new(nx, mid_y), Align2::CENTER_CENTER, note_name(midi), font.clone(), Color32::WHITE);
                    painter.text(Pos2::new(vx, mid_y), Align2::CENTER_CENTER, format!("{velocity:02X}"), font.clone(), Color32::WHITE);
                }
                MelodyCell::Hold => {
                    painter.line_segment(
                        [Pos2::new(nx, y), Pos2::new(nx, y + row_h)],
                        Stroke::new(3.0, color.gamma_multiply(0.45)),
                    );
                }
                MelodyCell::Off => {
                    painter.text(Pos2::new(nx, mid_y), Align2::CENTER_CENTER, "[ ]", font.clone(), color);
                }
                MelodyCell::Empty => {
                    painter.text(Pos2::new(nx, mid_y), Align2::CENTER_CENTER, "---", font.clone(), dim);
                }
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_job();

        let dropped: Vec<PathBuf> = ui.ctx().input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect());
        if let Some(path) = dropped.into_iter().next()
            && self.job.is_none()
            && self.recorder.is_none()
        {
            self.open_file(ui.ctx(), path);
        }

        egui::Panel::top("toolbar").show(ui, |ui| {
            ui.add_space(4.0);
            self.toolbar(ui);
            ui.add_space(4.0);
        });
        egui::CentralPanel::default().show(ui, |ui| {
            if let Some(rec) = &self.recorder {
                ui.label(
                    RichText::new(format!("● REC  {:.1} s", rec.seconds()))
                        .monospace()
                        .size(18.0)
                        .color(Color32::LIGHT_RED),
                );
                let tail = rec.tail(LIVE_SECONDS);
                let recent = &tail[tail.len().saturating_sub(rec.sample_rate as usize / 10)..];
                let peak = recent.iter().fold(0.0f32, |m, s| m.max(s.abs()));
                ui.horizontal(|ui| {
                    ui.label("Level");
                    ui.add(egui::ProgressBar::new(peak.min(1.0)).desired_width(240.0));
                    if peak < 1e-4 {
                        ui.label(RichText::new("No signal. Is the music playing and the volume up? Check the device in the list.").color(Color32::LIGHT_RED));
                    }
                });
                let width = ui.available_width().max(1.0) as usize;
                let peaks = compute_peaks(&tail, width);
                draw_peaks(ui, &peaks, 180.0);
                ui.ctx().request_repaint();
            } else if self.job.is_some() {
                ui.add_space(40.0);
                ui.vertical_centered(|ui| {
                    ui.spinner();
                    ui.label(&self.status);
                    if let Some(p) = &self.progress {
                        let f = p.fraction();
                        ui.add_space(8.0);
                        ui.label("Separating drums and bass with Demucs…");
                        ui.add(egui::ProgressBar::new(f).desired_width(320.0).show_percentage());
                        if ui.button("Cancel isolation").clicked() {
                            p.cancel();
                        }
                    }
                });
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
            } else {
                egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    self.results(ui);
                    if self.loaded.is_some() {
                        ui.add_space(14.0);
                        ui.separator();
                        self.drums_ui(ui);
                    }
                });
            }
        });
    }
}

fn compute_peaks(samples: &[f32], columns: usize) -> Vec<(f32, f32)> {
    if samples.is_empty() || columns == 0 {
        return Vec::new();
    }
    let per = samples.len().div_ceil(columns).max(1);
    samples
        .chunks(per)
        .map(|c| {
            c.iter()
                .fold((f32::MAX, f32::MIN), |(lo, hi), &s| (lo.min(s), hi.max(s)))
        })
        .collect()
}

fn draw_peaks(ui: &mut egui::Ui, peaks: &[(f32, f32)], height: f32) -> Rect {
    let (resp, painter) = ui.allocate_painter(Vec2::new(ui.available_width(), height), Sense::hover());
    let rect = resp.rect;
    painter.rect_filled(rect, 4.0, Color32::from_gray(18));
    let mid = rect.center().y;
    let half = rect.height() * 0.45;
    let w = rect.width().max(1.0) as usize;
    let gain = peaks
        .iter()
        .map(|p| p.0.abs().max(p.1.abs()))
        .fold(0.0f32, f32::max)
        .max(1e-6)
        .recip();
    for x in 0..w {
        let (lo, hi) = peak_range(peaks, x, w);
        let px = rect.left() + x as f32 + 0.5;
        painter.line_segment(
            [Pos2::new(px, mid - hi * gain * half), Pos2::new(px, mid - lo * gain * half - 1.0)],
            Stroke::new(1.0, WAVE),
        );
    }
    rect
}

/// Combine the stored peak columns that fall under pixel column `x` of `w`.
fn peak_range(peaks: &[(f32, f32)], x: usize, w: usize) -> (f32, f32) {
    if peaks.is_empty() {
        return (0.0, 0.0);
    }
    let a = x * peaks.len() / w;
    let b = ((x + 1) * peaks.len() / w).max(a + 1).min(peaks.len());
    peaks[a.min(peaks.len() - 1)..b]
        .iter()
        .fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p.0), hi.max(p.1)))
}

fn draw_waveform(ui: &mut egui::Ui, peaks: &[(f32, f32)], a: &Analysis, height: f32) {
    let rect = draw_peaks(ui, peaks, height);
    let painter = ui.painter_at(rect);
    let to_x = |t: f32| rect.left() + t / a.duration * rect.width();

    if let Some(d) = &a.drums {
        // One thin row per drum along the bottom.
        for h in &d.hits {
            let x = to_x(h.time);
            let lane = h.lane.index();
            let y = rect.bottom() - 4.0 - 6.0 * (LANE_COUNT - 1 - lane) as f32;
            painter.line_segment([Pos2::new(x, y - 4.0), Pos2::new(x, y)], Stroke::new(1.5, LANE_COLORS[lane]));
        }
    } else {
        for o in &a.onsets {
            let x = to_x(o.time);
            painter.line_segment(
                [Pos2::new(x, rect.bottom() - 4.0 - 10.0 * o.strength), Pos2::new(x, rect.bottom() - 2.0)],
                Stroke::new(1.0, ACCENT),
            );
        }
    }
    if let Some(t) = &a.tempo {
        let bar00 = a.drums.as_ref().map(|d| d.bar00_beat).unwrap_or(0);
        let beats = t.beats_until(a.duration);
        let px_per_beat = rect.width() / beats.len().max(1) as f32;
        for (i, b) in beats.iter().enumerate() {
            let rel = i as i64 - bar00;
            let bar = rel.rem_euclid(4) == 0;
            if !bar && px_per_beat < 4.0 {
                continue;
            }
            let x = to_x(*b);
            let color = if bar { BEAT } else { BEAT.gamma_multiply(0.35) };
            painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], Stroke::new(1.0, color));
            if bar && rel >= 0 && px_per_beat * 4.0 > 24.0 {
                painter.text(
                    Pos2::new(x + 3.0, rect.top() + 2.0),
                    Align2::LEFT_TOP,
                    format!("{:02X}", rel / 4),
                    FontId::monospace(10.0),
                    BEAT,
                );
            }
        }
    }
}
