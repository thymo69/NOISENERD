# NoiseNerd

Audio to project engine for the NerdSeq eurorack sequencer (best sequencer).
Listen to music and get what you need to rebuild it on a NerdSEQ.

**Status: step 4 of the plan, bass, key and melody.** The app reads tempo,
swing and song key, gives NerdSEQ groove-column values, and writes out the
drum part (kick, snare, closed and open hi-hat with velocity), the bass line
(notes, lengths, velocity) and the melody with chords (up to 4 notes at
once) as a NerdSEQ-style tracker grid, as MIDI, and as a NerdSEQ project
file (`.NRD`) that the NerdSEQ loads directly.

## Run it (Windows)

1. Download the Windows zip from the GitHub **Releases** page and unzip
   it. Open the `bin` folder and double-click `noisenerd.exe`. It needs
   64-bit Windows 10 or 11, works offline and needs no install.
2. Click **Open audio file…** (or drag a file onto the window).
   WAV, MP3, FLAC and OGG work. Use at least 10 seconds.
3. Or pick a source in the device list and click **Record**, play the
   music, then click **Stop and analyse**. The list has every recording
   device (mic, line-in, audio interface, virtual mixer inputs). The
   **System audio … (loopback)** entries record what an output device plays,
   so you can analyse audio from any app on your PC. They come first, with
   your default output (usually the speakers) on top, so to capture a song
   from a music app, start it playing and click **Record**. The level bar shows if
   sound arrives. Click ⟳ after you plug in a device.
   While recording, **↺ Restart** clears the recording and keeps going, and
   **✕ Cancel** stops and throws it away. **✕ Clear** removes a loaded
   result.

To try it fast, open `demo\demo-drums-98bpm.wav` (98 BPM, swung 16th hats,
ghost snare, open hat) or `demo\demo-104bpm-swing62.wav` (swung 8ths).

Windows SmartScreen can warn about an unsigned app. Click
**More info → Run anyway**.

## What you see

- **Waveform** with bar numbers in hex (00, 01, …), beat lines and a green
  tick for each detected hit.
- **Tempo** in BPM. If the value is half or double the real tempo, click
  **× 2** or **÷ 2**. If the bar lines sit on the off-beats, click
  **Shift ½ beat**.
- **Swing** in percent (50% = straight, 67% = triplet feel), on 8th or 16th
  notes.
- **NerdSEQ groove**: values to type into the groove column, in hex. Repeat
  them down the column. Example: `07 05` on 16ths means step lengths
  7, 5, 7, 5, …  Tick **Fine resolution** for base 0C (12 ticks per step)
  values. They give finer swing steps, but each step then lasts 12 ticks
  instead of 6, so the pattern plays at half speed unless you adjust the
  clock (see the manual: Groove column and Default Groove Ticks).

- **Key**, for example `A minor`. The next best key shows next to it; it is
  often the relative major or minor, which uses the same notes.

## Part isolation (Demucs)

With **Isolate parts (Demucs)** ticked (top bar), the app first splits the
song into drums, bass, other and vocals with the HTDemucs model. It finds
the drum hits in the drum stem, the bass notes in the bass stem, and the key
in the other and vocal stems. This stops bass notes from showing as kicks,
keys or guitar from showing as hats, and kicks from showing as bass notes.

- It needs `models\htdemucs.onnx` (next to the `bin` folder). The model
  (90 MB) is not in the repository: get it from the zip on the GitHub
  **Releases** page, which also holds the ready-to-run app, or make it
  with the tools below.
- It takes about 30–60 seconds per minute of audio on a 4-core PC. A
  progress bar and **Cancel isolation** button show while it runs.
- After loading, **SOURCE** switches between **Isolated drums** and
  **Full mix**, and the **Save … WAV** buttons save each stem (44.1 kHz
  stereo).
- Untick the box for fast results on drum loops and breaks.

HTDemucs is by Meta AI (MIT licence, `models\htdemucs-LICENSE.txt`). The app runs it in pure Rust (tract);
no Python is needed. `tools\export_htdemucs.py` and `tools\shrink_onnx.py`
made the model file from the official `955717e8-8726e21a.th` checkpoint.

## Drums, bass and melody

Below the tempo results is the **DRUMS + BASS + MELODY** section:

- **Typical loop** shows the hits that play in at least half of the loops of
  the song, with the median velocity. **Bars from** shows the bars as
  played, from the bar number you pick (hex).
- **Length**: 1, 2 or 4 bars (16, 32 or 64 rows, NerdSEQ rows 00–3F).
- The grid: one row per 16th step. Each drum column shows the velocity in
  hex (01–7F), or `--` for no hit. **GRV** is the groove column value for
  that row (the swing).
- The **BASS** track next to it shows the note (`E-1`, `C#2`; C-4 is
  MIDI 60) and the velocity in hex. A line under a note means it still
  plays; `[ ]` is a note off; `---` is an empty row. The typical loop keeps
  a note when a note starts on that row in at least half of the loops, with
  the most common pitch there.
- The **MEL1–MEL4** columns show the melody and chords: up to 4 notes at
  once, each with its velocity, the same way as the bass. When notes start
  together, MEL1 gets the highest note (usually the lead). The notes come
  from Basic Pitch, a small note-detection network by Spotify (Apache-2.0
  licence, built into the app), run on the isolated other parts when
  **Isolate parts** is on (other parts and vocals when the other parts
  have no notes: spoken or half-sung vocals add wrong notes), else on the full mix above 120 Hz.
  Overtones of a note are left out, and so are low notes that are the
  bass leaking into the other parts, and short scoops into a bent note.
  A line stays in one column where it can, and with more than 4 notes at
  once the quietest are left out. The velocity comes from the loudness of
  each note's fundamental.
- If the bass is tuned away from A440 (more than 10 cents), the tuning
  shows below the help text.
- **Shift bar start**: use it if row 00 is not beat 1 of the bar.
- **MIDI**, for drums and for bass: **This pattern…** or **Whole song…**.
  Drums are on channel 10 with General MIDI notes (kick 36, snare 38, closed
  hat 42, open hat 46). Bass is on channel 1, melody on channel 2. The swing is in the note
  timing, unless you tick **Straight grid**.
- The waveform shows each drum hit as a small coloured mark along the
  bottom (kick red, snare blue, closed hat green, open hat purple).

Without Demucs it works best on drum loops, breaks and drum-heavy parts; in a
full mix, bass notes can show as kicks, and kicks can show as short low bass
notes. With Demucs, full songs work much better. A hat on the same step as a
snare can merge into the snare.

## NerdSEQ project (.NRD)

In the **NERDSEQ PROJECT** box (right of the grid):

- **Save this pattern…** writes the grid you see as one drum and one bass
  pattern on song row 00.
- **Save whole song…** cuts the song into patterns of the selected length
  (1, 2 or 4 bars), one song row each. Bars that are the same share one
  pattern. The NerdSEQ has room for 175 patterns and 256 song rows; use 4-bar
  patterns for long songs.
- The save dialog suggests a name made from the song name and the tempo,
  for example `NAS1135.NRD` (8 letters and digits at most, as the NerdSEQ
  needs).
- Drums go to the first **Trigger16** track: trigger lanes 1–4 are kick,
  snare, closed hat and open hat (trigger value 40, the NerdSEQ default).
  Ghost notes (quiet hits, below about 45 % velocity) go to their own lanes
  so you can patch them to a quieter sound: lane 5 ghost snare, lane 6 ghost
  kick, lane 7 ghost closed hat. A roll inside one step is a ratchet
  (`E2` to `E8`).
- Bass goes to the first **Internal CV/Gate** track on the modular outputs:
  the note, and a note off where the note ends. The trigger column holds the
  gate: `FE` (gate on) at a note after a pause, `02` (gate off for 10 ms,
  then on, so the envelope starts again) at a note that follows another
  note, and `00` (gate off) at the note off. The MOD column holds the
  velocity, 020 to FE0 in 8 levels. A slide (a pitch change with no new
  attack) keeps the gate on and gets FX1 Glide CV `01 040`; the next note
  after a slide gets glide `000`. A short (staccato) note gets a gate of n
  ticks (`D0` = 1 tick to `DF` = 16 ticks) in place of a gate on.
- Timing pushes inside a step (microtiming) are not written: the NerdSEQ has
  trigger delay only as a track setting, not per row.
- The melody goes to the first **MIDI** track: notes in note columns 1–4
  and velocities (01–7F) in the velocity columns. A new note in a column
  ends the note before it, so a note off (`[ ]`) is written only before a
  pause. Where one note plays alone and its pitch bends (more than 30
  cents), FX1 gets Pitchbend (`PBND`, 2000 = centre), and back to 2000 at
  the next note. This assumes a bend range of ±2 semitones on the synth.
  The **PB** column in the melody view shows the bend in cents. Program change, FX, patch and table stay empty; the MIDI channel
  and other settings come from the template (built-in: channel 1).
- The groove column gets the swing values on every row. The BPM is rounded
  to a whole number (the NerdSEQ has no fractions).
- **Template**: the project file is a copy of a template with the song and
  patterns replaced. All track settings, mappings and other settings come
  from the template. The built-in template is an empty project saved on the
  NerdSEQ: track 1 Trigger16 on NSA1 (drums), track 2 CV/Gate (bass), track
  3 MIDI on channel 1 (melody, later), tracks 4–6 CV/Gate, tracks 7–8 MIDI. Click **Choose…** to use one of
  your own projects instead. It must be saved by firmware 3.3 (format 3.03);
  load and save older projects on the NerdSEQ first.
- Save to the SD card with a name of up to 8 letters and digits (the app
  suggests one).

The reader and writer are tested byte for byte against projects saved by the
NerdSEQ and the XOR converter's JSON of the same projects.

## Melody demos

`demo\demo-melody-1.wav` to `-3.wav` are the same drums, bass and chord pad
(A minor, A F G E, 110 BPM) with three different melodies: 1 a riff in 8th
and quarter notes, 2 a 16th-note arpeggio, 3 long notes that bend up into
the note, with vibrato. `demo\NNMEL1.NRD` to `NNMEL3.NRD` are what the app
makes from them with **Isolate parts** on (2-bar patterns), and
`NNMELn-melody.mid` is the melody alone. The lead is in MEL1; the chord pad
fills MEL2-MEL4.

## Command line

`bin\noisenerd-cli.exe song.wav` prints the same results as text, including
the key and the typical 1-bar drum and bass loops (no Demucs).

## Build from source

Install Rust from <https://rustup.rs>, then in this folder:

```
cargo run --release              # the GUI
cargo run --release --bin noisenerd-cli -- song.wav
cargo test --release             # tests on synthetic drums, bass and chords
cargo run --release --example make_demo   # writes demo\demo-drums-98bpm.wav
cargo run --release --example melody_demos  # 3 melody demos: wav, .NRD, .mid
```

## Limits now

- Drum sorting (kick / snare / hat) uses frequency bands. Demucs isolates
  the drums first, but it does not label the single drums.
- The bass is one note at a time. Chords on the bass, slides and fast
  repeated notes on the same pitch without a pause can merge into one note.
- Melody: a note an octave or a fifth above another note, which starts and
  ends with it, is taken as an overtone and left out. Pitch bend is
  measured per step (in 10-cent steps), so fast vibrato averages out. It is
  not measured under chords, because MIDI pitch bend moves the whole
  channel. The MIDI slide functions (S0-S9) and bends in the .mid file are
  not written yet.
- One fixed tempo for the whole clip. Songs that speed up or slow down get
  an average tempo.
- Double time / half time is a guess (16th hats at 75 BPM sound like 8th hats
  at 150 BPM). Use × 2 / ÷ 2.

## Licence

MIT, see `LICENSE`. The models keep their own licences: HTDemucs (MIT,
`models/htdemucs-LICENSE.txt`) and Basic Pitch (Apache-2.0,
`models/basic-pitch-LICENSE.txt`).
