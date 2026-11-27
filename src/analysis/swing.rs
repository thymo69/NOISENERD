//! Swing: how late the off-beat notes land, on an 8th or 16th grid.

use super::onset::Onset;
use super::tempo::TempoEstimate;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwingGrid {
    Eighths,
    Sixteenths,
}

impl SwingGrid {
    pub fn label(self) -> &'static str {
        match self {
            SwingGrid::Eighths => "8th notes",
            SwingGrid::Sixteenths => "16th notes",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SwingEstimate {
    pub grid: SwingGrid,
    /// Position of the off-beat inside its pair: 0.5 = straight, 0.667 = triplet swing.
    pub ratio: f32,
    /// Number of off-beat hits the estimate is based on.
    pub offbeat_hits: usize,
}

impl SwingEstimate {
    pub fn percent(&self) -> f32 {
        self.ratio * 100.0
    }
    pub fn is_straight(&self) -> bool {
        self.ratio < 0.53
    }
}

fn weighted_median(mut v: Vec<(f32, f32)>) -> f32 {
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f32 = v.iter().map(|p| p.1).sum();
    let mut acc = 0.0;
    for (x, w) in &v {
        acc += w;
        if acc >= total * 0.5 {
            return *x;
        }
    }
    v.last().map(|p| p.0).unwrap_or(0.5)
}

pub fn estimate_swing(onsets: &[Onset], tempo: &TempoEstimate) -> Option<SwingEstimate> {
    if onsets.len() < 8 {
        return None;
    }
    let pos: Vec<(f32, f32)> = onsets
        .iter()
        .map(|o| {
            let frac = ((o.time - tempo.first_beat) / tempo.beat_period).rem_euclid(1.0);
            (frac, o.strength.max(1e-3))
        })
        .collect();
    let total: f32 = pos.iter().map(|p| p.1).sum();
    // Hits in the first quarter of the beat only happen with 16th-note parts.
    let first_quarter: f32 = pos
        .iter()
        .filter(|p| p.0 > 0.12 && p.0 < 0.42)
        .map(|p| p.1)
        .sum();
    let grid = if first_quarter / total > 0.10 {
        SwingGrid::Sixteenths
    } else {
        SwingGrid::Eighths
    };

    // Phase inside one note pair: 0 = on the grid, ~0.5..0.75 = off-beat.
    let offbeats: Vec<(f32, f32)> = pos
        .iter()
        .map(|&(frac, w)| {
            let u = match grid {
                SwingGrid::Eighths => frac,
                SwingGrid::Sixteenths => (frac * 2.0).rem_euclid(1.0),
            };
            (u, w)
        })
        .filter(|p| p.0 >= 0.40 && p.0 <= 0.85)
        .collect();

    let offbeat_hits = offbeats.len();
    let ratio = if offbeat_hits < 4 {
        0.5
    } else {
        weighted_median(offbeats).clamp(0.5, 0.75)
    };
    Some(SwingEstimate {
        grid,
        ratio,
        offbeat_hits,
    })
}
