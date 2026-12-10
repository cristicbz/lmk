//! Client-side spatial tap model v1 and Touch Model v2.

use std::collections::HashMap;
use std::f64::consts::PI;

use lmk_core::align::logaddexp;
use serde::{Deserialize, Serialize};

use crate::client_text::upper_char;
use crate::protocol::{BarGeom, CharCentre, TapSrc};

pub(crate) const SIGMA_TOUCH: f64 = 0.42;
pub(crate) const SIGMA_MOUSE: f64 = 0.22;
pub(crate) const MIN_P: f64 = 0.01;
pub(crate) const MAX_KEYS: usize = 8;

// Default Gaussian sigma (key widths) for pointer sources.
pub(crate) fn sigma_for(src: TapSrc) -> f64 {
    match src {
        TapSrc::Mouse => SIGMA_MOUSE,
        TapSrc::Touch | TapSrc::Pen | TapSrc::Exact => SIGMA_TOUCH,
    }
}

fn single_char(s: &str) -> Option<char> {
    let mut it = s.chars();
    match (it.next(), it.next()) {
        (Some(c), None) => Some(c),
        _ => None,
    }
}

// Client tap distribution over characters, with optional Touch Model v2 `space` log-probability.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Tap {
    // `(char, natural-log probability)` sorted descending by probability; chars already carry case.
    pub(crate) keys: Vec<(char, f64)>,
    pub(crate) src: TapSrc,
    // Touch model v2: `log P(space | press)` when `>= ln(MIN_P)` (or always present on a space press).
    pub(crate) space: Option<f64>,
}

impl Tap {
    // Most probable character of the tap (`None` if empty).
    pub(crate) fn argmax_char(&self) -> Option<char> {
        self.keys.first().map(|(c, _)| *c)
    }

    // Converts to `lmk_core::Tap`.
    pub(crate) fn to_core_tap(&self) -> Option<lmk_core::Tap> {
        (!self.keys.is_empty()).then(|| lmk_core::Tap::new(self.keys.clone(), self.src.to_core()))
    }
}

// Converts client taps into typed `lmk_core::Tap`s and optional Touch Model v2 space log-probs.
pub(crate) fn core_taps_and_spaces(taps: &[Tap]) -> (Vec<lmk_core::Tap>, Vec<Option<f64>>) {
    let mut core_taps = Vec::with_capacity(taps.len());
    let mut spaces = Vec::with_capacity(taps.len());
    for tap in taps {
        if let Some(ct) = tap.to_core_tap() {
            core_taps.push(ct);
            spaces.push(tap.space.filter(|&sp| sp <= 0.0));
        }
    }
    (core_taps, spaces)
}

fn normalise(kept: Vec<(char, f64)>, upper: bool) -> Vec<(char, f64)> {
    let s: f64 = kept.iter().map(|(_, p)| *p).sum();
    kept.into_iter()
        .map(|(ch, p)| {
            let c = if upper { upper_char(ch) } else { ch };
            (c, (p / s).ln())
        })
        .collect()
}

// v1 isotropic Gaussian tap distribution around `(x, y)` (x in key widths, y in rows).
pub(crate) fn spatial_tap(x: f64, y: f64, chars: &[CharCentre], src: TapSrc, upper: bool, sigma: Option<f64>) -> Tap {
    let sigma = sigma.unwrap_or_else(|| sigma_for(src));
    let inv = 1.0 / (2.0 * sigma * sigma);
    let mut order: Vec<char> = Vec::with_capacity(chars.len());
    let mut logits: HashMap<char, f64> = HashMap::with_capacity(chars.len());
    let mut max_l = f64::NEG_INFINITY;
    for k in chars {
        let Some(ch) = single_char(&k.ch) else {
            continue;
        };
        let dx = x - f64::from(k.cx);
        let dy = y - f64::from(k.cy);
        let l = -(dx * dx + dy * dy) * inv;
        if let Some(prev) = logits.get_mut(&ch) {
            *prev = logaddexp(*prev, l);
        } else {
            order.push(ch);
            logits.insert(ch, l);
        }
        if l > max_l {
            max_l = l;
        }
    }
    let mut z = 0.0f64;
    let mut probs: Vec<(char, f64)> = Vec::with_capacity(order.len());
    for ch in order {
        let l = logits[&ch];
        let p = (l - max_l).exp();
        z += p;
        probs.push((ch, p));
    }
    for (_, p) in &mut probs {
        *p /= z;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let kept: Vec<(char, f64)> = probs
        .into_iter()
        .enumerate()
        .filter(|(i, (_, p))| *i == 0 || *p >= MIN_P)
        .take(MAX_KEYS)
        .map(|(_, kv)| kv)
        .collect();
    Tap { keys: normalise(kept, upper), src, space: None }
}

// Exact single-key tap (`logp = 0.0`).
pub(crate) fn exact_tap(ch: char) -> Tap {
    Tap { keys: vec![(ch, 0.0)], src: TapSrc::Exact, space: None }
}

// Mid-word rescue for sloppy taps on `,` / `.` that carry at least `min_letter_mass` of letter mass.
pub(crate) fn prefer_letter(tap: &Tap, min_letter_mass: f64) -> Option<Tap> {
    if tap.src == TapSrc::Exact {
        return None;
    }
    let top = tap.keys.first()?;
    if lmk_core::unicode::is_letter(top.0) {
        return None;
    }
    let letters: Vec<&(char, f64)> = tap.keys.iter().filter(|(c, _)| lmk_core::unicode::is_letter(*c)).collect();
    if letters.is_empty() {
        return None;
    }
    let mass: f64 = letters.iter().map(|(_, l)| l.exp()).sum();
    if mass < min_letter_mass {
        return None;
    }
    let log_mass = mass.ln();
    Some(Tap { keys: letters.into_iter().map(|&(c, l)| (c, l - log_mass)).collect(), src: tap.src, space: tap.space })
}

// ---------------------------------------------------------------------------
// Touch model v2
// ---------------------------------------------------------------------------

// Optional per-key Gaussian overrides in `TouchV2`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct KeyGaussOverride {
    #[serde(default)]
    pub(crate) dx: Option<f64>,
    #[serde(default)]
    pub(crate) dy: Option<f64>,
    #[serde(default)]
    pub(crate) sx: Option<f64>,
    #[serde(default)]
    pub(crate) sy: Option<f64>,
    #[serde(default)]
    pub(crate) rho: Option<f64>,
}

// One Gaussian component of the space-bar mixture (relative to bar centre).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct SpaceComponent {
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) sx: f64,
    pub(crate) sy: f64,
    pub(crate) rho: f64,
    pub(crate) w: f64,
}

// Insertion policy for Touch Model v2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TouchInsert {
    #[default]
    Hit,
    Argmax,
}

// Touch Model v2 parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct TouchV2 {
    pub(crate) sx: f64,
    pub(crate) sy: f64,
    pub(crate) dx: f64,
    pub(crate) dy: f64,
    pub(crate) tilt: f64,
    #[serde(default)]
    pub(crate) keys: HashMap<String, KeyGaussOverride>,
    pub(crate) space: Vec<SpaceComponent>,
    pub(crate) space_prior: f64,
    pub(crate) insert: TouchInsert,
    pub(crate) merge_min: f64,
}

impl Default for TouchV2 {
    fn default() -> Self {
        Self {
            sx: SIGMA_TOUCH,
            sy: SIGMA_TOUCH,
            dx: 0.0,
            dy: 0.0,
            tilt: 0.0,
            keys: HashMap::new(),
            space: vec![
                SpaceComponent { x: -1.0, y: 0.2, sx: 0.7, sy: 0.3, rho: 0.0, w: 0.4 },
                SpaceComponent { x: 1.0, y: 0.2, sx: 0.7, sy: 0.3, rho: 0.0, w: 0.6 },
            ],
            space_prior: 0.0,
            insert: TouchInsert::Hit,
            merge_min: 0.3,
        }
    }
}

// Posterior log-probabilities over char keys and the space bar.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TouchPosterior {
    pub(crate) letters: Vec<(char, f64)>,
    pub(crate) space: f64,
}

fn log_norm2(dx: f64, dy: f64, sx: f64, sy: f64, rho: f64) -> f64 {
    let one = 1.0 - rho * rho;
    let zx = dx / sx;
    let zy = dy / sy;
    -0.5 * ((zx * zx - 2.0 * rho * zx * zy + zy * zy) / one) - (2.0 * PI * sx * sy * one.sqrt()).ln()
}

// Computes `log P(char | press)` per distinct char and `log P(space | press)` under `m`.
pub(crate) fn touch_posterior(x: f64, y: f64, chars: &[CharCentre], bar: BarGeom, m: &TouchV2) -> TouchPosterior {
    let mut order: Vec<char> = Vec::with_capacity(chars.len());
    let mut ll: HashMap<char, f64> = HashMap::with_capacity(chars.len());
    for k in chars {
        let Some(ch) = single_char(&k.ch) else {
            continue;
        };
        let o = m.keys.get(&k.ch).copied().unwrap_or_default();
        let cx = f64::from(k.cx);
        let cy = f64::from(k.cy);
        let side = if cx < 5.0 {
            -1.0
        } else if cx > 5.0 {
            1.0
        } else {
            0.0
        };
        let l = log_norm2(
            x - (cx + o.dx.unwrap_or(m.dx)),
            y - (cy + o.dy.unwrap_or(m.dy)),
            o.sx.unwrap_or(m.sx),
            o.sy.unwrap_or(m.sy),
            o.rho.unwrap_or(side * m.tilt),
        );
        if let Some(prev) = ll.get_mut(&ch) {
            *prev = logaddexp(*prev, l);
        } else {
            order.push(ch);
            ll.insert(ch, l);
        }
    }
    let bx = f64::from(bar.x0 + bar.x1) * 0.5;
    let by = f64::from(bar.y0 + bar.y1) * 0.5;
    let mut ls = f64::NEG_INFINITY;
    for c in &m.space {
        if c.w > 0.0 {
            ls = logaddexp(ls, c.w.ln() + log_norm2(x - (bx + c.x), y - (by + c.y), c.sx, c.sy, c.rho));
        }
    }
    ls += m.space_prior;
    let mut z = ls;
    for ch in &order {
        z = logaddexp(z, ll[ch]);
    }
    let letters = order
        .into_iter()
        .map(|ch| {
            let l = ll[&ch] - z;
            (ch, l)
        })
        .collect();
    TouchPosterior { letters, space: ls - z }
}

// Result of evaluating a press under Touch Model v2.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PosteriorPress {
    pub(crate) space: bool,
    pub(crate) tap: Tap,
    pub(crate) space_logp: f64,
}

// Evaluates a press under `TouchV2`: space vs letter decision, renormalised letter tap, and `log P(space | press)`.
pub(crate) fn posterior_press(
    x: f64,
    y: f64,
    chars: &[CharCentre],
    bar: BarGeom,
    m: &TouchV2,
    src: TapSrc,
    upper: bool,
    on_bar: bool,
) -> PosteriorPress {
    let post = touch_posterior(x, y, chars, bar, m);
    let best_l = post.letters.iter().map(|(_, l)| *l).fold(f64::NEG_INFINITY, f64::max);
    let space = match m.insert {
        TouchInsert::Argmax => post.space > best_l,
        TouchInsert::Hit => on_bar,
    };
    let mut kept: Vec<(char, f64)> = post.letters.into_iter().map(|(ch, l)| (ch, (l - best_l).exp())).collect();
    kept.sort_by(|a, b| b.1.total_cmp(&a.1));
    let z: f64 = kept.iter().map(|(_, p)| *p).sum();
    let pruned: Vec<(char, f64)> = kept
        .into_iter()
        .enumerate()
        .filter(|(i, (_, p))| *i == 0 || *p / z >= MIN_P)
        .take(MAX_KEYS)
        .map(|(_, kv)| kv)
        .collect();
    let tap = Tap { keys: normalise(pruned, upper), src, space: None };
    PosteriorPress { space, tap, space_logp: post.space }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::layout::{Layout, bar_geom, layer_geometry};
    use crate::protocol::{CharCentre, TapSrc};

    fn load_layout() -> Layout {
        let raw =
            std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../shared/layout.json"))
                .expect("read layout.json");
        Layout::from_json(&raw).expect("parse layout.json")
    }

    fn centre<'a>(chars: &'a [CharCentre], ch: &str) -> &'a CharCentre {
        chars.iter().find(|k| k.ch == ch).expect("char centre")
    }

    fn assert_close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "expected {a} ≈ {b} (diff {}, tol {tol})", (a - b).abs());
    }

    #[test]
    fn spatial_tap_press_on_key_centre_sorted_pruned_normalised() {
        let layout = load_layout();
        let letters = layer_geometry(&layout, "letters").unwrap();
        let e = centre(&letters.chars, "e");
        let t = spatial_tap(f64::from(e.cx), f64::from(e.cy), &letters.chars, TapSrc::Touch, false, None);
        assert_eq!(t.src, TapSrc::Touch);
        assert_eq!(t.keys[0].0, 'e');
        assert!(t.keys.len() <= MAX_KEYS);
        let sum: f64 = t.keys.iter().map(|(_, l)| l.exp()).sum();
        assert_close(sum, 1.0, 1e-9);
        for i in 1..t.keys.len() {
            assert!(t.keys[i].1 <= t.keys[i - 1].1);
        }
        let p_e = t.keys[0].1.exp();
        let p_w = t.keys.iter().find(|&&(c, _)| c == 'w').unwrap().1.exp();
        assert_close(p_w / p_e, (-1.0f64 / (2.0 * 0.42 * 0.42)).exp(), 1e-6);
    }

    #[test]
    fn spatial_tap_keys_below_1_percent_dropped_before_renormalising() {
        let layout = load_layout();
        let letters = layer_geometry(&layout, "letters").unwrap();
        let e = centre(&letters.chars, "e");
        let t = spatial_tap(f64::from(e.cx), f64::from(e.cy), &letters.chars, TapSrc::Touch, false, None);
        assert!(!t.keys.iter().any(|&(c, _)| c == 'p'));
        for (_, l) in &t.keys {
            assert!(l.exp() >= MIN_P);
        }
    }

    #[test]
    fn mouse_sigma_is_sharper_than_touch() {
        let layout = load_layout();
        let letters = layer_geometry(&layout, "letters").unwrap();
        let g = centre(&letters.chars, "g");
        let x = f64::from(g.cx) + 0.3;
        let y = f64::from(g.cy);
        let touch = spatial_tap(x, y, &letters.chars, TapSrc::Touch, false, None);
        let mouse = spatial_tap(x, y, &letters.chars, TapSrc::Mouse, false, None);
        assert!(mouse.keys[0].1 > touch.keys[0].1);
        assert!(mouse.keys.len() < touch.keys.len());
    }

    #[test]
    fn y_is_measured_in_rows() {
        let layout = load_layout();
        let letters = layer_geometry(&layout, "letters").unwrap();
        let g = centre(&letters.chars, "g");
        let t = spatial_tap(f64::from(g.cx), f64::from(g.cy) + 0.5, &letters.chars, TapSrc::Touch, false, None);
        let p = |ch: char| t.keys.iter().find(|&&(c, _)| c == ch).map_or(0.0, |(_, l)| l.exp());
        assert!(p('g') > 0.1);
        assert!(p('v') + p('b') > 0.1);
    }

    #[test]
    fn shift_uppercases_keys() {
        let layout = load_layout();
        let letters = layer_geometry(&layout, "letters").unwrap();
        let e = centre(&letters.chars, "e");
        let t = spatial_tap(f64::from(e.cx), f64::from(e.cy), &letters.chars, TapSrc::Touch, true, None);
        let chars: Vec<char> = t.keys.iter().map(|&(c, _)| c).collect();
        assert!(chars.contains(&'E'));
        assert!(chars.contains(&'W'));
        assert!(chars.contains(&'R'));
    }

    #[test]
    fn prefer_letter_rescues_sloppy_punct_and_leaves_clean_or_non_screen_alone() {
        let mk = |ks: &[(char, f64)], src: TapSrc| Tap {
            keys: ks.iter().map(|&(c, p)| (c, p.ln())).collect(),
            src,
            space: None,
        };
        let r = prefer_letter(&mk(&[('.', 0.55), ('m', 0.35), ('n', 0.1)], TapSrc::Touch), 0.25).unwrap();
        let cs: Vec<char> = r.keys.iter().map(|&(c, _)| c).collect();
        assert_eq!(cs, vec!['m', 'n']);
        assert_close(r.keys[0].1.exp() + r.keys[1].1.exp(), 1.0, 1e-6);

        assert_eq!(prefer_letter(&mk(&[('.', 0.9), ('m', 0.1)], TapSrc::Touch), 0.25), None);
        assert_eq!(prefer_letter(&mk(&[('m', 0.6), ('.', 0.4)], TapSrc::Touch), 0.25), None);
        assert_eq!(prefer_letter(&mk(&[('.', 1.0)], TapSrc::Exact), 0.25), None);
    }

    #[test]
    fn touch_v2_posterior_sums_to_1() {
        let layout = load_layout();
        let letters = layer_geometry(&layout, "letters").unwrap();
        let bar = bar_geom(&letters).unwrap();
        let m = TouchV2::default();
        for (x, y) in [(6.0, 2.5), (6.0, 3.05), (5.0, 3.6), (0.5, 0.5), (9.0, 3.9)] {
            let p = touch_posterior(x, y, &letters.chars, bar, &m);
            let sum: f64 = p.letters.iter().map(|(_, l)| l.exp()).sum::<f64>() + p.space.exp();
            assert_close(sum, 1.0, 1e-9);
        }
    }

    #[test]
    fn touch_v2_p_space_grows_down_the_bar_and_border_is_inside_bar() {
        let layout = load_layout();
        let letters = layer_geometry(&layout, "letters").unwrap();
        let bar = bar_geom(&letters).unwrap();
        let m = TouchV2::default();
        let ps: Vec<f64> = [2.6, 2.95, 3.05, 3.2, 3.35, 3.5, 3.7]
            .iter()
            .map(|&y| touch_posterior(6.0, y, &letters.chars, bar, &m).space.exp())
            .collect();
        for i in 1..ps.len() {
            assert!(ps[i] > ps[i - 1], "ps[{i}]={} <= ps[{}]={}", ps[i], i - 1, ps[i - 1]);
        }
        assert!(ps[0] < 0.01);
        assert!(ps[2] < 0.5);
        assert!(ps[4] > 0.5);
    }

    #[test]
    fn touch_v2_default_letters_equal_v1_and_carry_p_space_near_bar() {
        let layout = load_layout();
        let letters = layer_geometry(&layout, "letters").unwrap();
        let bar = bar_geom(&letters).unwrap();
        let m = TouchV2::default();
        let r = posterior_press(6.0, 2.9, &letters.chars, bar, &m, TapSrc::Touch, false, false);
        let v1 = spatial_tap(6.0, 2.9, &letters.chars, TapSrc::Touch, false, None);
        assert!(!r.space);
        let r_chars: Vec<char> = r.tap.keys.iter().map(|&(c, _)| c).collect();
        let v1_chars: Vec<char> = v1.keys.iter().map(|&(c, _)| c).collect();
        assert_eq!(r_chars, v1_chars);
        for (rk, vk) in r.tap.keys.iter().zip(v1.keys.iter()) {
            assert_close(rk.1, vk.1, 1e-9);
        }
        assert!(r.space_logp.exp() > 0.01);
    }

    #[test]
    fn touch_v2_insert_hit_vs_argmax_and_space_prior() {
        let layout = load_layout();
        let letters = layer_geometry(&layout, "letters").unwrap();
        let bar = bar_geom(&letters).unwrap();
        let m = TouchV2::default();
        let hit = posterior_press(6.0, 3.05, &letters.chars, bar, &m, TapSrc::Touch, false, true);
        assert!(hit.space);
        assert_eq!(hit.tap.keys[0].0, 'b');

        let argmax = TouchV2 { insert: TouchInsert::Argmax, ..TouchV2::default() };
        assert!(!posterior_press(6.0, 3.05, &letters.chars, bar, &argmax, TapSrc::Touch, false, true).space);
        assert!(posterior_press(6.0, 3.6, &letters.chars, bar, &argmax, TapSrc::Touch, false, true).space);

        let sharp = TouchV2 { space_prior: 4.0, ..argmax };
        assert!(posterior_press(6.0, 3.05, &letters.chars, bar, &sharp, TapSrc::Touch, false, true).space);
    }

    #[test]
    fn touch_v2_per_key_offsets_move_letter_gaussians() {
        let layout = load_layout();
        let letters = layer_geometry(&layout, "letters").unwrap();
        let bar = bar_geom(&letters).unwrap();
        let base = TouchV2::default();
        let mut shifted = TouchV2::default();
        shifted.keys.insert("b".into(), KeyGaussOverride { dy: Some(0.3), ..Default::default() });
        let a = touch_posterior(6.0, 2.95, &letters.chars, bar, &base);
        let b = touch_posterior(6.0, 2.95, &letters.chars, bar, &shifted);
        let pb = |p: &TouchPosterior| p.letters.iter().find(|&&(c, _)| c == 'b').unwrap().1.exp();
        assert!(pb(&b) > pb(&a));
    }
}
