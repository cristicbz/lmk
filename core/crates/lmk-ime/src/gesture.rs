//! Glide detection for one letter-key press.
//!
//! A press on a letter key becomes a glide once it has moved at least `threshold` key widths from
//! where it went down AND is over another key. Until then it is an ordinary press (tap, rollover,
//! long-press popup).

use serde::{Deserialize, Serialize};

/// A sampled gesture point: `x` in key widths, `y` in rows (keyboard layout units), `t` in ms.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlidePoint {
    /// Horizontal position in key widths.
    pub x: f64,
    /// Vertical position in keyboard rows.
    pub y: f64,
    /// Sample timestamp in milliseconds.
    pub t: f64,
}

// Minimum travel (key widths) before a press can turn into a glide.
pub(crate) const GLIDE_THRESHOLD: f64 = 0.6;

// Tracks a single pointer press to decide whether and when it becomes a glide gesture.
#[derive(Clone, Debug)]
pub(crate) struct GlideTracker {
    start_key: String,
    aspect: f64,
    threshold: f64,
    points: Vec<GlidePoint>,
    active: bool,
}

impl GlideTracker {
    // Starts tracking a press on `start_key` at `(x, y, t)` with default `GLIDE_THRESHOLD`.
    // `aspect` is `row_height / key_width` (to measure travel isotropically in key widths).
    pub(crate) fn new(start_key: impl Into<String>, x: f64, y: f64, t: f64, aspect: f64) -> Self {
        Self::with_threshold(start_key, x, y, t, aspect, GLIDE_THRESHOLD)
    }

    // Starts tracking a press with an explicit travel `threshold` (key widths).
    pub(crate) fn with_threshold(
        start_key: impl Into<String>,
        x: f64,
        y: f64,
        t: f64,
        aspect: f64,
        threshold: f64,
    ) -> Self {
        Self { start_key: start_key.into(), aspect, threshold, points: vec![GlidePoint { x, y, t }], active: false }
    }

    #[cfg(test)]
    pub(crate) fn start_key(&self) -> &str {
        &self.start_key
    }

    // Row height / key width ratio used to measure isotropic travel.
    pub(crate) fn aspect(&self) -> f64 {
        self.aspect
    }

    // True once the press has turned into a glide.
    pub(crate) fn active(&self) -> bool {
        self.active
    }

    // Every sampled position (consecutive identical `(x, y)` points deduplicated).
    pub(crate) fn points(&self) -> &[GlidePoint] {
        &self.points
    }

    // Travel from the first point, in key widths.
    pub(crate) fn travel(&self, x: f64, y: f64) -> f64 {
        let p0 = self.points[0];
        (x - p0.x).hypot((y - p0.y) * self.aspect)
    }

    // Records a sample; `key` is the identity of the key under it (`None`: off any key).
    // Returns `true` on the exact sample that turns the press into a glide.
    pub(crate) fn move_to(&mut self, x: f64, y: f64, t: f64, key: Option<&str>) -> bool {
        let last = *self.points.last().expect("points always contains start point");
        if last.x != x || last.y != y {
            self.points.push(GlidePoint { x, y, t });
        }
        if self.active {
            return false;
        }
        if let Some(k) = key
            && k != self.start_key
            && self.travel(x, y) >= self.threshold
        {
            self.active = true;
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gesture_travel_within_key_never_starts_glide() {
        let mut g = GlideTracker::new("char:a", 1.0, 1.5, 0.0, 1.35);
        assert_eq!(g.start_key(), "char:a");
        assert!(!g.move_to(1.3, 1.5, 10.0, Some("char:a")));
        assert!(!g.move_to(1.45, 1.6, 20.0, Some("char:a")));
        assert!(!g.active());
    }

    #[test]
    fn gesture_another_key_not_far_enough() {
        let mut g = GlideTracker::new("char:a", 1.45, 1.5, 0.0, 1.35);
        assert!(!g.move_to(1.55, 1.5, 10.0, Some("char:s")));
        assert!(!g.active());
    }

    #[test]
    fn gesture_far_enough_and_over_another_key_starts_once() {
        let mut g = GlideTracker::new("char:a", 1.0, 1.5, 0.0, 1.35);
        assert!(!g.move_to(1.4, 1.5, 10.0, Some("char:a")));
        assert!(g.move_to(1.6, 1.5, 20.0, Some("char:s")));
        assert!(g.active());
        assert!(!g.move_to(2.6, 1.5, 30.0, Some("char:d")));
        let xs: Vec<f64> = g.points().iter().map(|p| p.x).collect();
        assert_eq!(xs, vec![1.0, 1.4, 1.6, 2.6]);
    }

    #[test]
    fn gesture_vertical_travel_measured_in_key_widths() {
        let mut g = GlideTracker::new("char:t", 4.5, 0.5, 0.0, 1.4);
        assert!(!g.move_to(4.5, 0.9, 10.0, Some("char:g")));
        assert!((g.travel(4.5, 0.9) - 0.56).abs() < 1e-9);
        assert!(g.move_to(4.5, 1.0, 20.0, Some("char:g")));
    }

    #[test]
    fn gesture_off_key_does_not_start_and_dedups_repeated_samples() {
        let mut g = GlideTracker::new("char:q", 0.5, 0.5, 0.0, 1.35);
        assert!(!g.move_to(0.5, -1.0, 10.0, None));
        assert!(!g.move_to(0.5, -1.0, 11.0, None));
        assert_eq!(g.points().len(), 2);
        assert_eq!(GLIDE_THRESHOLD, 0.6);
    }
}
