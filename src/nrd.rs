//! NerdSEQ project files (.NRD), format 3.03 as written by firmware 3.3.
//!
//! Layout (all sizes in bytes):
//! - `NerdSEQ Project ` (16) + version 0x03 0x03
//! - `Sequencer Data  ` (16): song grid 256×8, reserved grid 256×8, colour
//!   grid 256×8, track extra (32), track hardware assignment (8), track
//!   type (8)
//! - `Pattern Data    ` (16): bitmap of used patterns (22, LSB first), the
//!   rows of each used pattern in index order (64×21 each), then name (8),
//!   length and clock for all 175 patterns
//! - `Patch Data`, `Table Data`, `Project Extra` and the rest: kept as they
//!   are, apart from the few Project Extra fields below.
//!
//! The app writes a project by loading a template that the NerdSEQ saved and
//! changing only the song data. That keeps every track setting exactly as
//! the device made it.

use anyhow::{Result, bail, ensure};

pub const PATTERNS: usize = 175;
pub const ROWS: usize = 64;
pub const COLS: usize = 21;
pub const TRACKS: usize = 8;
pub const SONG_ROWS: usize = 256;

const MAGIC: &[u8; 16] = b"NerdSEQ Project ";
const VERSION: [u8; 2] = [3, 3];
const SEQ_TAG: &[u8; 16] = b"Sequencer Data  ";
const PAT_TAG: &[u8; 16] = b"Pattern Data    ";
const PATCH_TAG: &[u8] = b"Patch Data";
const EXTRA_TAG: &[u8] = b"Project Extra";
const GRID: usize = SONG_ROWS * TRACKS;
const BITMAP: usize = PATTERNS.div_ceil(8); // 22

// Offsets inside Project Extra, counted from the start of its tag.
const PX_PATTERN_NSA: usize = 16 + 144 + 32;
const PX_BPM: usize = 16 + 384;
const PX_PER_TRACK: usize = 1192;
pub const PER_TRACK_SIZE: usize = 652;

/// Track types (`trackType`).
pub mod track_type {
    pub const CV_GATE: u8 = 10;
    pub const TRIGGER16: u8 = 13;
    pub const MIDI: u8 = 15;
    pub const NONE: u8 = 255;
}

/// Pattern cell values.
pub const EMPTY: u8 = 255;
pub const NOTE_OFF: u8 = 254;

pub type Rows = [[u8; COLS]; ROWS];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pattern {
    pub name: [u8; 8],
    pub length: u8,
    pub clock: u8,
    /// None = unused slot.
    pub rows: Option<Box<Rows>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Project {
    /// Song grid: `song[row][track]` = pattern number, 254 stop, 255 empty.
    pub song: Vec<[u8; TRACKS]>,
    pub song_reserved: Vec<u8>,
    /// Sequencer cell colours.
    pub song_colours: Vec<u8>,
    pub track_extra: [u8; 32],
    pub track_assignment: [u8; TRACKS],
    pub track_type: [u8; TRACKS],
    pub patterns: Vec<Pattern>,
    /// Patch Data, Table Data and the start of Project Extra up to its tag.
    middle: Vec<u8>,
    /// Project Extra (from its tag) to the end of the file.
    extra: Vec<u8>,
}

fn take<'a>(b: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8]> {
    ensure!(*pos + n <= b.len(), "file ends early at byte {}", *pos);
    let s = &b[*pos..*pos + n];
    *pos += n;
    Ok(s)
}

fn find(b: &[u8], tag: &[u8], from: usize) -> Option<usize> {
    b.get(from..)?.windows(tag.len()).position(|w| w == tag).map(|i| i + from)
}

impl Project {
    pub fn parse(b: &[u8]) -> Result<Project> {
        let mut p = 0;
        if take(b, &mut p, 16)? != MAGIC {
            bail!("not a NerdSEQ project file");
        }
        let ver = take(b, &mut p, 2)?;
        if ver != VERSION {
            bail!(
                "project format {}.{:02} is not supported: load it on the NerdSEQ (firmware 3.3) and save it again",
                ver[0],
                ver[1]
            );
        }
        ensure!(take(b, &mut p, 16)? == SEQ_TAG, "sequencer section missing");
        let song = take(b, &mut p, GRID)?.chunks(TRACKS).map(|c| c.try_into().unwrap()).collect();
        let song_reserved = take(b, &mut p, GRID)?.to_vec();
        let song_colours = take(b, &mut p, GRID)?.to_vec();
        let track_extra = take(b, &mut p, 32)?.try_into()?;
        let track_assignment = take(b, &mut p, TRACKS)?.try_into()?;
        let track_type = take(b, &mut p, TRACKS)?.try_into()?;
        ensure!(take(b, &mut p, 16)? == PAT_TAG, "pattern section missing");
        let bitmap = take(b, &mut p, BITMAP)?.to_vec();
        let used: Vec<bool> = (0..PATTERNS).map(|i| bitmap[i / 8] >> (i % 8) & 1 == 1).collect();
        let mut rows = Vec::with_capacity(PATTERNS);
        for &u in &used {
            rows.push(if u {
                let raw = take(b, &mut p, ROWS * COLS)?;
                let mut r: Rows = [[0; COLS]; ROWS];
                for (i, row) in r.iter_mut().enumerate() {
                    row.copy_from_slice(&raw[i * COLS..(i + 1) * COLS]);
                }
                Some(Box::new(r))
            } else {
                None
            });
        }
        let mut patterns = Vec::with_capacity(PATTERNS);
        for r in rows {
            let m = take(b, &mut p, 10)?;
            patterns.push(Pattern { name: m[..8].try_into()?, length: m[8], clock: m[9], rows: r });
        }
        ensure!(b[p..].starts_with(PATCH_TAG), "patch section missing at byte {p}");
        let Some(px) = find(b, EXTRA_TAG, p) else { bail!("project extra section missing") };
        ensure!(b.len() - px > PX_PER_TRACK + TRACKS * PER_TRACK_SIZE, "project extra section too short");
        Ok(Project {
            song,
            song_reserved,
            song_colours,
            track_extra,
            track_assignment,
            track_type,
            patterns,
            middle: b[p..px].to_vec(),
            extra: b[px..].to_vec(),
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32_000 + self.extra.len());
        out.extend(MAGIC);
        out.extend(VERSION);
        out.extend(SEQ_TAG);
        for r in &self.song {
            out.extend(r);
        }
        out.extend(&self.song_reserved);
        out.extend(&self.song_colours);
        out.extend(self.track_extra);
        out.extend(self.track_assignment);
        out.extend(self.track_type);
        out.extend(PAT_TAG);
        let mut bitmap = [0u8; BITMAP];
        for (i, pat) in self.patterns.iter().enumerate() {
            if pat.rows.is_some() {
                bitmap[i / 8] |= 1 << (i % 8);
            }
        }
        out.extend(bitmap);
        for pat in &self.patterns {
            if let Some(r) = &pat.rows {
                for row in r.iter() {
                    out.extend(row);
                }
            }
        }
        for pat in &self.patterns {
            out.extend(pat.name);
            out.push(pat.length);
            out.push(pat.clock);
        }
        out.extend(&self.middle);
        out.extend(&self.extra);
        out
    }

    /// Track type each pattern was made for (255 = unused).
    pub fn pattern_nsa(&self, i: usize) -> u8 {
        self.extra[PX_PATTERN_NSA + i]
    }
    pub fn set_pattern_nsa(&mut self, i: usize, v: u8) {
        self.extra[PX_PATTERN_NSA + i] = v;
    }
    pub fn bpm(&self) -> u16 {
        u16::from_le_bytes([self.extra[PX_BPM], self.extra[PX_BPM + 1]])
    }
    /// Tempo in whole BPM (the NerdSEQ stores no fraction).
    pub fn set_bpm(&mut self, bpm: u16) {
        self.extra[PX_BPM..PX_BPM + 2].copy_from_slice(&bpm.clamp(20, 500).to_le_bytes());
    }
    /// The per-track settings record (type-specific body included).
    pub fn per_track(&self, t: usize) -> &[u8] {
        let o = PX_PER_TRACK + t * PER_TRACK_SIZE;
        &self.extra[o..o + PER_TRACK_SIZE]
    }
    pub fn set_per_track(&mut self, t: usize, record: &[u8]) {
        let o = PX_PER_TRACK + t * PER_TRACK_SIZE;
        self.extra[o..o + PER_TRACK_SIZE].copy_from_slice(record);
    }

    /// Remove the song and all patterns (track setup and settings stay).
    pub fn clear_song(&mut self) {
        for r in &mut self.song {
            *r = [EMPTY; TRACKS];
        }
        for i in 0..PATTERNS {
            self.patterns[i].rows = None;
            self.set_pattern_nsa(i, 255);
        }
    }

    /// First track of the given type, if any.
    pub fn track_of_type(&self, ty: u8) -> Option<usize> {
        self.track_type.iter().position(|&t| t == ty)
    }
}

/// Pattern name from text: ASCII upper case, 8 bytes, zero padded.
pub fn pattern_name(s: &str) -> [u8; 8] {
    let mut n = [0u8; 8];
    for (o, c) in n.iter_mut().zip(s.bytes().filter(u8::is_ascii_graphic)) {
        *o = c.to_ascii_uppercase();
    }
    n
}
