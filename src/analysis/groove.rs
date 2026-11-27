//! Convert swing to NerdSEQ groove-column values.
//!
//! NerdSEQ plays each pattern step for a number of ticks (the groove column).
//! The default is 6 ticks per step (24 ppqn, one step = one 16th note).
//! Swing is made by alternating values, for example 07 05 07 05.

use super::swing::{SwingEstimate, SwingGrid};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Groove {
    /// Ticks for a straight step (6 = NerdSEQ default).
    pub base_ticks: u8,
    /// Ticks per step; the pattern repeats over the steps.
    pub steps: Vec<u8>,
}

impl Groove {
    /// Values as NerdSEQ shows them, for example "07 05".
    pub fn hex(&self) -> String {
        self.steps
            .iter()
            .map(|s| format!("{s:02X}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The swing ratio that these whole-tick values actually play.
    pub fn played_ratio(&self) -> f32 {
        let total: u32 = self.steps.iter().map(|&s| s as u32).sum();
        let first_half: u32 = self.steps[..self.steps.len() / 2]
            .iter()
            .map(|&s| s as u32)
            .sum();
        first_half as f32 / total as f32
    }
}

pub fn nerdseq_groove(swing: &SwingEstimate, base_ticks: u8) -> Groove {
    let base = base_ticks.max(1) as f32;
    let steps = match swing.grid {
        SwingGrid::Sixteenths => {
            let pair = 2.0 * base;
            let a = (pair * swing.ratio).round().clamp(1.0, pair - 1.0);
            vec![a as u8, (pair - a) as u8]
        }
        SwingGrid::Eighths => {
            // One 8th note = two 16th steps.
            let quad = 4.0 * base;
            let first = (quad * swing.ratio).round().clamp(2.0, quad - 2.0) as u8;
            let second = quad as u8 - first;
            vec![
                first.div_ceil(2),
                first / 2,
                second.div_ceil(2),
                second / 2,
            ]
        }
    };
    Groove { base_ticks, steps }
}
