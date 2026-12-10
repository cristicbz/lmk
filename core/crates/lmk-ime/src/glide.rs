//! Glide (swipe) decoder and lexicon manager.
//!
//! Pipeline for one gesture (points in key widths / rows, like the tap model):
//! 1. Isotropic coordinates (`y * row_height / key_width`), resampled to `n` points by arc length.
//! 2. Candidates: words whose first key is near the first point and last key near the last point
//!    (indexed by first + last key), and every key of which lies within `tunnel` of the path.
//! 3. Location channel: monotone DP alignment of the word's keys to the resampled points.
//! 4. Shape channel (SHARK2): both curves resampled, centred and scaled to unit size; mean
//!    distance of corresponding points.
//! 5. `geo = -(location + w_shape * shape)`; unigram score `geo + w_prior * ln f`; with the LM:
//!    `geo + w_lm * lm + w_prior_lm * ln f + w_accent * accent_gap - cap_penalty`.

use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use lmk_core::unicode::{fold_char, is_mark};
use lmk_num::LossyFrom;
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

pub(crate) use crate::gesture::GlidePoint;

/// Words kept per language (frequency order).
pub const GLIDE_WORDS: usize = 40_000;

// LM score assumed for a word the LM could not score.
pub(crate) const UNSCORED_LM: f64 = -50.0;

// Relative frequency of an elided form, as a share of its base word's.
const ELISION_SHARE: f64 = 0.15;

/// Key centre of a letter key (layout units: `cx` in key widths, `cy` in rows).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlideKey {
    /// Lowercase ASCII letter character.
    pub ch: char,
    /// Horizontal centre in key-width units.
    pub cx: f64,
    /// Vertical centre in row units.
    pub cy: f64,
}

/// Tuning parameters for glide decoding and LM rescoring.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlideParams {
    /// Resampled points per gesture.
    pub n: usize,
    /// Start key candidates: keys within this distance (key widths) of the first point.
    pub start_radius: f64,
    /// End key candidates: keys within this distance (key widths) of the last point.
    pub end_radius: f64,
    /// Every key of a candidate must lie within this distance of the path (key widths).
    pub tunnel: f64,
    /// Gaussian scale (key widths): first key vs first point.
    pub sigma_start: f64,
    /// Gaussian scale (key widths): last key vs last point.
    pub sigma_end: f64,
    /// Gaussian scale (key widths): inner key hits.
    pub sigma_hit: f64,
    /// Path points between two hits vs the straight segment between the two keys.
    pub sigma_seg: f64,
    /// Weight of the shape channel (normalised mean distance, unit-size curves).
    pub w_shape: f64,
    /// Unigram weight without the LM (`geo + w_prior * ln f`).
    pub w_prior: f64,
    /// LM weight when rescoring (`geo + w_lm * lm + w_prior_lm * ln f`).
    pub w_lm: f64,
    /// Unigram weight when rescoring with the LM.
    pub w_prior_lm: f64,
    /// Accent variants: weight of `ln f - max ln f` among accent variants (with the LM).
    pub w_accent: f64,
    /// A capitalised variant must beat the lexicon's lower case by this much score.
    pub cap_penalty: f64,
    /// Words kept after geometry (shown without the LM, base of `rank`).
    pub keep: usize,
    /// Capitalised variants ranked by the LM for the best `cap_variants` words.
    pub cap_variants: usize,
}

/// Default glide decoding parameters.
pub const DEFAULT_GLIDE: GlideParams = GlideParams {
    n: 48,
    start_radius: 1.1,
    end_radius: 1.3,
    tunnel: 1.7,
    sigma_start: 0.4,
    sigma_end: 0.5,
    sigma_hit: 0.6,
    sigma_seg: 0.35,
    w_shape: 4.0,
    w_prior: 0.6,
    w_lm: 0.75,
    w_prior_lm: 0.2,
    w_accent: 0.5,
    cap_penalty: 1.5,
    keep: 32,
    cap_variants: 12,
};

impl Default for GlideParams {
    fn default() -> Self {
        DEFAULT_GLIDE
    }
}

#[inline]
fn letter_index(ch: char) -> Option<u8> {
    if ch.is_ascii_lowercase() { Some((ch as u8) - b'a') } else { None }
}

// Key sequence of a word: folded letters (`é -> e`, `ł -> l`, `ß -> s`, `æ -> a`, `œ -> o`),
// apostrophes / hyphens skipped, repeated keys collapsed. `None` when a char has no letter key
// (digits, other scripts, `·`).
pub(crate) fn word_keys(word: &str) -> Option<Vec<u8>> {
    let mut out: Vec<u8> = Vec::with_capacity(word.len());
    for ch in word.chars() {
        if matches!(ch, '\'' | '’' | '-') {
            continue;
        }
        if ch.is_ascii() {
            let k = if ch.is_ascii_lowercase() {
                (ch as u8) - b'a'
            } else if ch.is_ascii_uppercase() {
                (ch as u8) - b'A'
            } else {
                return None;
            };
            if out.last() != Some(&k) {
                out.push(k);
            }
            continue;
        }
        let folded = fold_char(ch);
        let bytes = folded.as_bytes();
        if bytes.len() == 1 && bytes[0].is_ascii_lowercase() {
            let k = bytes[0] - b'a';
            if out.last() != Some(&k) {
                out.push(k);
            }
        } else if bytes.len() == 2 && bytes[0].is_ascii_lowercase() && bytes[1].is_ascii_lowercase() {
            for &b in bytes {
                let k = b - b'a';
                if out.last() != Some(&k) {
                    out.push(k);
                }
            }
        } else {
            return None;
        }
    }
    Some(out)
}

// ------------------------------------------------------------------------------------ lexicon

// One word stored inside a `Template`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct GlideWord {
    pub(crate) text: String,
    // Natural log of the word's relative frequency in its language.
    pub(crate) logf: f64,
    pub(crate) lang: String,
}

// Words sharing the same collapsed key sequence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Template {
    pub(crate) keys: Vec<u8>,
    pub(crate) words: Vec<GlideWord>,
    // Highest `logf` among `words`.
    pub(crate) best: f64,
}

// Apostrophe forms the lexicons split apart: whole words with an estimated relative frequency.
pub(crate) const CONTRACTIONS: &[(&str, &[(&str, f64)])] = &[
    (
        "en",
        &[
            ("I'm", 4e-3),
            ("don't", 4e-3),
            ("it's", 3e-3),
            ("I'll", 1.5e-3),
            ("can't", 1.5e-3),
            ("that's", 1.5e-3),
            ("you're", 1.2e-3),
            ("didn't", 1e-3),
            ("I've", 8e-4),
            ("won't", 6e-4),
            ("let's", 6e-4),
            ("doesn't", 5e-4),
            ("isn't", 5e-4),
            ("we're", 5e-4),
            ("they're", 4e-4),
            ("I'd", 4e-4),
            ("you'll", 3e-4),
            ("there's", 4e-4),
            ("wasn't", 3e-4),
            ("he's", 4e-4),
            ("she's", 3e-4),
            ("what's", 4e-4),
            ("haven't", 2e-4),
            ("couldn't", 2e-4),
            ("wouldn't", 2e-4),
            ("shouldn't", 8e-5),
            ("aren't", 1.5e-4),
            ("we'll", 1.5e-4),
            ("you've", 1.5e-4),
            ("we've", 1e-4),
            ("they'll", 6e-5),
            ("he'll", 6e-5),
            ("she'll", 4e-5),
            ("it'll", 6e-5),
            ("weren't", 5e-5),
            ("hasn't", 5e-5),
            ("hadn't", 4e-5),
            ("who's", 8e-5),
            ("where's", 8e-5),
            ("how's", 3e-5),
            ("here's", 1e-4),
            ("you'd", 8e-5),
            ("he'd", 5e-5),
            ("she'd", 3e-5),
            ("we'd", 4e-5),
            ("they'd", 3e-5),
            ("ain't", 5e-5),
            ("y'all", 1e-5),
            ("o'clock", 3e-5),
            ("that'll", 2e-5),
            ("there'll", 5e-6),
            ("mustn't", 1e-5),
            ("needn't", 5e-6),
            ("could've", 2e-5),
            ("would've", 2e-5),
            ("should've", 2e-5),
            ("ma'am", 3e-5),
        ],
    ),
    ("nl", &[("'s", 1e-4), ("z'n", 1e-4), ("d'r", 3e-5)]),
    ("pt", &[("d'água", 5e-6)]),
];

// Elided articles / pronouns joined to the next word with an apostrophe (fr `c'est`, it `l'ho`):
// `(prefix, how many of the most frequent vowel- or h-initial words it is joined to)`.
pub(crate) const ELISIONS: &[(&str, &[(&str, usize)])] = &[
    (
        "fr",
        &[
            ("l'", 4000),
            ("d'", 4000),
            ("j'", 1200),
            ("m'", 1200),
            ("n'", 1200),
            ("s'", 1200),
            ("t'", 800),
            ("c'", 150),
            ("qu'", 300),
            ("jusqu'", 40),
            ("lorsqu'", 40),
            ("puisqu'", 40),
        ],
    ),
    (
        "it",
        &[
            ("l'", 4000),
            ("d'", 1500),
            ("un'", 1500),
            ("c'", 150),
            ("dell'", 1000),
            ("all'", 1000),
            ("nell'", 800),
            ("sull'", 500),
            ("dall'", 500),
            ("quest'", 300),
            ("quell'", 300),
            ("com'", 100),
            ("dov'", 100),
        ],
    ),
    ("ca", &[("l'", 3000), ("d'", 2000), ("m'", 600), ("n'", 600), ("s'", 600), ("t'", 400)]),
];

// Contractions list for `lang` (empty slice if none).
pub(crate) fn contractions_for(lang: &str) -> &'static [(&'static str, f64)] {
    CONTRACTIONS.iter().find(|&&(l, _)| l == lang).map_or(&[], |&(_, list)| list)
}

// Elisions list for `lang` (empty slice if none).
pub(crate) fn elisions_for(lang: &str) -> &'static [(&'static str, usize)] {
    ELISIONS.iter().find(|&&(l, _)| l == lang).map_or(&[], |&(_, list)| list)
}

#[inline]
fn is_elidable_start(w: &str) -> bool {
    matches!(
        w.chars().next(),
        Some(
            'a' | 'e'
                | 'i'
                | 'o'
                | 'u'
                | 'h'
                | 'y'
                | 'à'
                | 'â'
                | 'ä'
                | 'é'
                | 'è'
                | 'ê'
                | 'ë'
                | 'î'
                | 'ï'
                | 'ô'
                | 'ö'
                | 'ù'
                | 'û'
                | 'ü'
                | 'œ'
                | 'æ'
        )
    )
}

#[inline]
fn nfc_fast(w: &str) -> String {
    if w.is_ascii() { w.to_owned() } else { w.nfc().collect() }
}

// Parses `word\tcount` lines into `(word, ln relative frequency)` for the first `max_words`
// usable rows (total frequency is summed across every valid row in `tsv`).
pub(crate) fn parse_tsv(tsv: &str, max_words: usize) -> Vec<(String, f64)> {
    let mut rows: Vec<(String, f64)> = Vec::with_capacity(max_words.min(65_536));
    let mut total = 0.0_f64;
    for line in tsv.split('\n') {
        let Some(tab) = line.find('\t') else {
            continue;
        };
        if tab == 0 {
            continue;
        }
        let Ok(count) = line[tab + 1..].trim().parse::<f64>() else {
            continue;
        };
        if count > 0.0 && count.is_finite() {
            total += count;
            if rows.len() < max_words {
                rows.push((nfc_fast(&line[..tab]), count));
            }
        }
    }
    if rows.is_empty() {
        return Vec::new();
    }
    let log_total = total.ln();
    for (_, c) in &mut rows {
        *c = c.ln() - log_total;
    }
    rows
}

/// One language's glide index: words grouped by key sequence, bucketed by `first * 26 + last`.
#[derive(Clone, Debug)]
pub struct GlideIndex {
    lang: String,
    buckets: Vec<Vec<Template>>,
    by_keys: HashMap<Vec<u8>, (usize, usize)>,
    size: usize,
}

impl GlideIndex {
    /// Creates an empty index for `lang`.
    pub fn new(lang: impl Into<String>) -> Self {
        Self { lang: lang.into(), buckets: vec![Vec::new(); 26 * 26], by_keys: HashMap::new(), size: 0 }
    }

    /// Builds an index from `word\tcount` lines (frequency order), keeping the top `max_words`.
    pub fn from_tsv(lang: impl Into<String>, tsv: &str, max_words: usize) -> Self {
        let mut idx = Self::new(lang);
        let rows = parse_tsv(tsv, max_words);
        idx.add_all(&rows);
        idx
    }

    /// Builds an index from gzipped (or plain UTF-8) TSV bytes, keeping the top `max_words`.
    pub fn from_tsv_gz(lang: impl Into<String>, data: &[u8], max_words: usize) -> Result<Self, String> {
        let text = if data.len() >= 2 && data[0] == 0x1f && data[1] == 0x8b {
            let mut out = String::new();
            flate2::read::GzDecoder::new(data)
                .read_to_string(&mut out)
                .map_err(|e| format!("gunzip glide lexicon: {e}"))?;
            out
        } else {
            String::from_utf8(data.to_vec()).map_err(|e| format!("utf8 glide lexicon: {e}"))?
        };
        Ok(Self::from_tsv(lang, &text, max_words))
    }

    /// Adds `(word, ln f)` pairs plus the language's contractions and elisions.
    pub fn add_all(&mut self, words: &[(String, f64)]) {
        for (w, lf) in words {
            self.add(w, *lf);
        }
        for &(w, f) in contractions_for(&self.lang) {
            self.add(w, f.ln());
        }
        let elisions = elisions_for(&self.lang);
        if !elisions.is_empty() {
            let most = elisions.iter().map(|&(_, n)| n).max().unwrap_or(0);
            let share = ELISION_SHARE.ln();
            let mut n = 0usize;
            for (w, lf) in words {
                if n >= most {
                    break;
                }
                if !is_elidable_start(w) {
                    continue;
                }
                for &(prefix, upto) in elisions {
                    if n < upto {
                        self.add(&format!("{prefix}{w}"), *lf + share);
                    }
                }
                n += 1;
            }
        }
    }

    /// Adds a single word and its natural-log relative frequency.
    pub fn add(&mut self, text: &str, logf: f64) {
        let Some(keys) = word_keys(text) else {
            return;
        };
        if keys.len() < 2 {
            return;
        }
        let (bucket_idx, slot_idx) = if let Some(&loc) = self.by_keys.get(&keys) {
            loc
        } else {
            let b = keys[0] as usize * 26 + *keys.last().expect("len >= 2") as usize;
            let s = self.buckets[b].len();
            self.buckets[b].push(Template { keys: keys.clone(), words: Vec::new(), best: f64::NEG_INFINITY });
            self.by_keys.insert(keys, (b, s));
            (b, s)
        };
        let t = &mut self.buckets[bucket_idx][slot_idx];
        if let Some(same) = t.words.iter_mut().find(|w| w.text == text) {
            if logf > same.logf {
                same.logf = logf;
            }
        } else {
            t.words.push(GlideWord { text: text.to_owned(), logf, lang: self.lang.clone() });
            self.size += 1;
        }
        if logf > t.best {
            t.best = logf;
        }
    }

    /// Language code of this index.
    pub fn lang(&self) -> &str {
        &self.lang
    }

    #[cfg(test)]
    pub(crate) fn size(&self) -> usize {
        self.size
    }

    #[cfg(test)]
    pub(crate) fn templates(&self) -> usize {
        self.by_keys.len()
    }
}

// Manages lazily loaded `GlideIndex` instances per language code from a directory of
// `<code>.tsv.gz` files. Indexes are stored in `Arc<GlideIndex>` so background-loaded tables
// can be cloned and installed into the foreground session in O(1).
#[derive(Debug)]
pub(crate) struct GlideLexicons {
    dir: Option<PathBuf>,
    max_words: usize,
    ready: HashMap<String, Arc<GlideIndex>>,
}

impl GlideLexicons {
    // Creates a lexicon manager backed by an optional directory of `<code>.tsv.gz` files.
    pub(crate) fn new(dir: Option<PathBuf>, max_words: usize) -> Self {
        Self { dir, max_words, ready: HashMap::new() }
    }

    // Updates the asset directory (existing loaded indexes stay cached).
    pub(crate) fn set_dir(&mut self, dir: Option<PathBuf>) {
        self.dir = dir;
    }

    // Configured lexicon directory, if any.
    pub(crate) fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    // Directly inserts a shared pre-built index in O(1) without copying or disk I/O.
    pub(crate) fn insert_arc(&mut self, index: Arc<GlideIndex>) {
        let code = index.lang().to_owned();
        self.ready.insert(code, index);
    }

    // Loads `code` from `<dir>/<code>.tsv.gz` if not already cached, returning a shared `Arc`.
    // Failed loads are not cached so a subsequent call retries.
    pub(crate) fn load_one_arc(&mut self, code: &str) -> Result<Arc<GlideIndex>, String> {
        if let Some(idx) = self.ready.get(code) {
            return Ok(Arc::clone(idx));
        }
        if code.is_empty() || !code.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
            return Err(format!("invalid language code '{code}'"));
        }
        let Some(dir) = &self.dir else {
            return Err("lexicons directory is not configured".to_owned());
        };
        let path = dir.join(format!("{code}.tsv.gz"));
        let bytes = std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let idx = Arc::new(GlideIndex::from_tsv_gz(code, &bytes, self.max_words)?);
        self.ready.insert(code.to_owned(), Arc::clone(&idx));
        Ok(idx)
    }

    // Returns the loaded indexes among `codes` (in the requested order).
    pub(crate) fn indexes<S: AsRef<str>>(&self, codes: &[S]) -> Vec<&GlideIndex> {
        codes.iter().filter_map(|c| self.ready.get(c.as_ref()).map(Arc::as_ref)).collect()
    }

    // Sorted list of loaded language codes.
    pub(crate) fn loaded_codes(&self) -> Vec<&str> {
        let mut codes: Vec<&str> = self.ready.keys().map(String::as_str).collect();
        codes.sort_unstable();
        codes
    }
}

// ----------------------------------------------------------------------------------- geometry

// Points in isotropic units (key widths on both axes).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Pts {
    pub(crate) x: Vec<f64>,
    pub(crate) y: Vec<f64>,
}

// Resamples a polyline to `n` points equally spaced by arc length.
pub(crate) fn resample(xs: &[f64], ys: &[f64], n: usize) -> Pts {
    let m = xs.len().min(ys.len());
    let mut ox = vec![0.0_f64; n];
    let mut oy = vec![0.0_f64; n];
    if m == 0 || n == 0 {
        return Pts { x: ox, y: oy };
    }
    let mut cum = vec![0.0_f64; m];
    for i in 1..m {
        cum[i] = cum[i - 1] + (xs[i] - xs[i - 1]).hypot(ys[i] - ys[i - 1]);
    }
    let total = cum[m - 1];
    if total <= 1e-9 || m == 1 || n == 1 {
        ox.fill(xs[0]);
        oy.fill(ys[0]);
        return Pts { x: ox, y: oy };
    }
    let denom = f64::lossy_from(n - 1);
    let mut j = 1usize;
    for i in 0..n {
        let s = (total * f64::lossy_from(i)) / denom;
        while j < m - 1 && cum[j] < s {
            j += 1;
        }
        let seg = cum[j] - cum[j - 1];
        let f = if seg > 0.0 { ((s - cum[j - 1]) / seg).clamp(0.0, 1.0) } else { 0.0 };
        ox[i] = xs[j - 1] + f * (xs[j] - xs[j - 1]);
        oy[i] = ys[j - 1] + f * (ys[j] - ys[j - 1]);
    }
    Pts { x: ox, y: oy }
}

fn path_length(p: &Pts) -> f64 {
    let mut s = 0.0_f64;
    for i in 1..p.x.len() {
        s += (p.x[i] - p.x[i - 1]).hypot(p.y[i] - p.y[i - 1]);
    }
    s
}

// Squared distance from `(px, py)` to the segment `(ax, ay)-(bx, by)`.
#[inline]
fn seg_dist2(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = bx - ax;
    let dy = by - ay;
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { (((px - ax) * dx + (py - ay) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let ex = ax + t * dx - px;
    let ey = ay + t * dy - py;
    ex * ex + ey * ey
}

// Centres and scales to unit size (largest bounding-box side = 1), SHARK2's shape normalisation.
fn normalise(p: &Pts) -> Pts {
    let n = p.x.len();
    if n == 0 {
        return Pts { x: Vec::new(), y: Vec::new() };
    }
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut x0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y0 = f64::INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for i in 0..n {
        let x = p.x[i];
        let y = p.y[i];
        cx += x;
        cy += y;
        if x < x0 {
            x0 = x;
        }
        if x > x1 {
            x1 = x;
        }
        if y < y0 {
            y0 = y;
        }
        if y > y1 {
            y1 = y;
        }
    }
    cx /= f64::lossy_from(n);
    cy /= f64::lossy_from(n);
    let s = (x1 - x0).max(y1 - y0).max(1e-6);
    let mut ox = vec![0.0_f64; n];
    let mut oy = vec![0.0_f64; n];
    for i in 0..n {
        ox[i] = (p.x[i] - cx) / s;
        oy[i] = (p.y[i] - cy) / s;
    }
    Pts { x: ox, y: oy }
}

// A prepared gesture: resampled isotropic points and per-key distances.
#[derive(Clone, Debug)]
pub(crate) struct Gesture {
    pub(crate) pts: Pts,
    pub(crate) shape: Pts,
    pub(crate) length: f64,
    // Key centres in isotropic units, indexed like `"abcdefghijklmnopqrstuvwxyz"` (`NaN` when absent).
    pub(crate) kx: [f64; 26],
    pub(crate) ky: [f64; 26],
    // Minimum distance of each key to the path.
    pub(crate) dmin: [f64; 26],
}

// Prepares raw layout-unit gesture samples for scoring against `keys`.
pub(crate) fn prepare_gesture(points: &[GlidePoint], keys: &[GlideKey], aspect: f64, n: usize) -> Gesture {
    let mut xs = Vec::with_capacity(points.len());
    let mut ys = Vec::with_capacity(points.len());
    for p in points {
        let y = p.y * aspect;
        if xs.last() == Some(&p.x) && ys.last() == Some(&y) {
            continue;
        }
        xs.push(p.x);
        ys.push(y);
    }
    let pts = resample(&xs, &ys, n);
    let mut kx = [f64::NAN; 26];
    let mut ky = [f64::NAN; 26];
    for k in keys {
        if let Some(i) = letter_index(k.ch) {
            kx[i as usize] = k.cx;
            ky[i as usize] = k.cy * aspect;
        }
    }
    let mut dmin = [f64::INFINITY; 26];
    if !pts.x.is_empty() {
        for k in 0..26 {
            let x = kx[k];
            let y = ky[k];
            if x.is_nan() {
                continue;
            }
            let dx0 = pts.x[0] - x;
            let dy0 = pts.y[0] - y;
            let mut best = dx0 * dx0 + dy0 * dy0;
            for i in 1..pts.x.len() {
                let d = seg_dist2(x, y, pts.x[i - 1], pts.y[i - 1], pts.x[i], pts.y[i]);
                if d < best {
                    best = d;
                }
            }
            dmin[k] = best.sqrt();
        }
    }
    let shape = normalise(&pts);
    let length = path_length(&pts);
    Gesture { pts, shape, length, kx, ky, dmin }
}

#[inline]
fn start_cost(g: &Gesture, k: u8, p: &GlideParams) -> f64 {
    let dx = g.pts.x[0] - g.kx[k as usize];
    let dy = g.pts.y[0] - g.ky[k as usize];
    (dx * dx + dy * dy) / (2.0 * p.sigma_start * p.sigma_start)
}

#[inline]
fn end_cost(g: &Gesture, k: u8, p: &GlideParams) -> f64 {
    let last = g.pts.x.len() - 1;
    let dx = g.pts.x[last] - g.kx[k as usize];
    let dy = g.pts.y[last] - g.ky[k as usize];
    (dx * dx + dy * dy) / (2.0 * p.sigma_end * p.sigma_end)
}

fn location_cost_with_buf(
    g: &Gesture,
    keys: &[u8],
    p: &GlideParams,
    limit: f64,
    prev: &mut [f64],
    cur: &mut [f64],
) -> f64 {
    let n = g.pts.x.len();
    let m = keys.len();
    if n == 0 || m == 0 {
        return f64::INFINITY;
    }
    let px = &g.pts.x;
    let py = &g.pts.y;
    let hs = 1.0 / (2.0 * p.sigma_hit * p.sigma_hit);
    let start = start_cost(g, keys[0], p);
    if m == 1 {
        return start;
    }
    let end = end_cost(g, keys[m - 1], p);
    let step = g.length / f64::lossy_from(n.saturating_sub(1).max(1));
    let ss = step / (2.0 * p.sigma_seg * p.sigma_seg);
    prev[..n].fill(f64::INFINITY);
    prev[0] = start;
    let mut prev_slice = &mut prev[..n];
    let mut cur_slice = &mut cur[..n];
    for i in 1..m {
        let ax = g.kx[keys[i - 1] as usize];
        let ay = g.ky[keys[i - 1] as usize];
        let bx = g.kx[keys[i] as usize];
        let by = g.ky[keys[i] as usize];
        let dx_seg = bx - ax;
        let dy_seg = by - ay;
        let l2 = dx_seg * dx_seg + dy_seg * dy_seg;
        let inv_l2 = if l2 > 0.0 { 1.0 / l2 } else { 0.0 };
        let last = i == m - 1;
        let mut s_acc = 0.0_f64;
        let mut best = f64::INFINITY;
        let mut row_min = f64::INFINITY;
        for j in 0..n {
            let pxj = px[j];
            let pyj = py[j];
            let t = (((pxj - ax) * dx_seg + (pyj - ay) * dy_seg) * inv_l2).clamp(0.0, 1.0);
            let ex = ax + t * dx_seg - pxj;
            let ey = ay + t * dy_seg - pyj;
            let c = (ex * ex + ey * ey) * ss;
            let via = s_acc + best;
            let stay = prev_slice[j];
            let reach = if via < stay { via } else { stay };
            let val = if last {
                if j == n - 1 { reach + end } else { f64::INFINITY }
            } else {
                let dx = pxj - bx;
                let dy = pyj - by;
                reach + (dx * dx + dy * dy) * hs
            };
            cur_slice[j] = val;
            if val < row_min {
                row_min = val;
            }
            s_acc += c;
            let cand = prev_slice[j] - s_acc;
            if cand < best {
                best = cand;
            }
        }
        std::mem::swap(&mut prev_slice, &mut cur_slice);
        if row_min > limit {
            return f64::INFINITY;
        }
    }
    prev_slice[n - 1]
}

// Location channel: minimum over monotone alignments of `keys` to the resampled points
// (first key at point 0, last key at point `n - 1`) of hit costs + segment-adherence costs.
// Lower is better; returns `f64::INFINITY` early if every path exceeds `limit`.
#[cfg(test)]
pub(crate) fn location_cost(g: &Gesture, keys: &[u8], p: &GlideParams, limit: f64) -> f64 {
    let n = g.pts.x.len();
    let mut prev = vec![0.0_f64; n];
    let mut cur = vec![0.0_f64; n];
    location_cost_with_buf(g, keys, p, limit, &mut prev, &mut cur)
}

// Shape channel: mean Euclidean distance between the normalised gesture and the word's
// normalised key polyline.
pub(crate) fn shape_cost(g: &Gesture, keys: &[u8]) -> f64 {
    let n = g.pts.x.len();
    if n == 0 || keys.is_empty() {
        return f64::INFINITY;
    }
    let xs: Vec<f64> = keys.iter().map(|&k| g.kx[k as usize]).collect();
    let ys: Vec<f64> = keys.iter().map(|&k| g.ky[k as usize]).collect();
    let t = normalise(&resample(&xs, &ys, n));
    let mut s = 0.0_f64;
    for i in 0..n {
        s += (t.x[i] - g.shape.x[i]).hypot(t.y[i] - g.shape.y[i]);
    }
    s / f64::lossy_from(n)
}

// ------------------------------------------------------------------------------------ decoding

/// Case mode applied to decoded glide candidates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpperMode {
    /// Leave decoded candidate lowercase (subject to capitalised LM variants).
    None,
    /// Capitalise the first letter of decoded candidates.
    First,
    /// Uppercase decoded candidates.
    All,
}

/// One decoded candidate word.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlideCandidate {
    /// As it would be committed (case applied).
    pub text: String,
    /// Lexicon form.
    pub base: String,
    /// Source lexicon language code.
    pub lang: String,
    /// Combined location + shape geometry score.
    pub geo: f64,
    /// Natural log relative lexicon frequency.
    pub logf: f64,
    /// A capitalised variant of a lower-case lexicon word (names, German nouns).
    pub cap: bool,
    /// `ln f - max ln f` among candidates that differ only by accents (`<= 0`).
    pub accent_gap: f64,
    /// LM score once ranked (`None`: not ranked).
    pub lm: Option<f64>,
    /// Final combined ranking score.
    pub score: f64,
}

/// Timing and search work summary for one geometric glide decode.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlideTiming {
    /// Elapsed decode duration in milliseconds.
    pub ms: f64,
    /// Total bucket templates scanned.
    pub templates: usize,
    /// Templates evaluated with full DP alignment.
    pub scored: usize,
}

/// Result of geometric glide decoding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlideDecoding {
    /// Best `keep` words by `geo + w_prior * ln f`, best first (shown without the LM).
    pub candidates: Vec<GlideCandidate>,
    /// Words to send to LM `rank`: `candidates` plus capitalised variants (`<= 64` words).
    pub rank: Vec<GlideCandidate>,
    /// Performance counters for this decode.
    pub timing: GlideTiming,
}

// Case- and accent-folded form (apostrophes / hyphens kept): accent variants share it.
fn accent_key(w: &str) -> String {
    w.to_lowercase().nfd().filter(|&c| !is_mark(c)).collect()
}

// Upper-cases one char without changing its length (`ß -> ẞ`, keeps chars that expand).
pub(crate) fn upper_char(ch: char) -> char {
    if ch == 'ß' {
        return 'ẞ';
    }
    let mut u = ch.to_uppercase();
    match (u.next(), u.next()) {
        (Some(c), None) => c,
        _ => ch,
    }
}

fn upper_first(w: &str) -> String {
    let mut chars = w.chars();
    let Some(f) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(w.len() + 2);
    out.push(upper_char(f));
    out.push_str(chars.as_str());
    out
}

// Applies shift / caps casing to a decoded word.
pub(crate) fn apply_case(w: &str, mode: UpperMode) -> String {
    match mode {
        UpperMode::All => w.to_uppercase(),
        UpperMode::First => upper_first(w),
        UpperMode::None => w.to_owned(),
    }
}

// Combined score with the LM (`None`: no LM, geometry + unigram score).
pub(crate) fn final_score(c: &GlideCandidate, lm: Option<f64>, p: &GlideParams) -> f64 {
    match lm {
        None => c.geo + p.w_prior * c.logf - if c.cap { 50.0 } else { 0.0 },
        Some(lm_val) => {
            c.geo + p.w_lm * lm_val + p.w_prior_lm * c.logf + p.w_accent * c.accent_gap
                - if c.cap { p.cap_penalty } else { 0.0 }
        }
    }
}

// Keys near `(x, y)`, nearest first (always includes at least the nearest available key).
fn keys_near(g: &Gesture, x: f64, y: f64, radius: f64) -> Vec<u8> {
    let mut out: Vec<(u8, f64)> = Vec::new();
    let mut best_k: Option<u8> = None;
    let mut best_d = f64::INFINITY;
    for k in 0..26u8 {
        let kx = g.kx[k as usize];
        if kx.is_nan() {
            continue;
        }
        let d = (kx - x).hypot(g.ky[k as usize] - y);
        if d <= radius {
            out.push((k, d));
        }
        if d < best_d {
            best_d = d;
            best_k = Some(k);
        }
    }
    if out.is_empty()
        && let Some(k) = best_k
    {
        out.push((k, best_d));
    }
    out.sort_by(|a, b| a.1.total_cmp(&b.1));
    out.into_iter().map(|(k, _)| k).collect()
}

/// Geometric decoding over the given `indexes` (selected languages). Candidates are ranked by
/// `geo + w_prior * ln f`; `rank` lists up to 64 words to send to the LM.
pub fn decode_glide<I: Borrow<GlideIndex>>(
    points: &[GlidePoint],
    keys: &[GlideKey],
    aspect: f64,
    indexes: &[I],
    upper: UpperMode,
    p: &GlideParams,
) -> GlideDecoding {
    let t0 = Instant::now();
    if points.is_empty() || keys.is_empty() || p.n == 0 {
        return GlideDecoding {
            candidates: Vec::new(),
            rank: Vec::new(),
            timing: GlideTiming { ms: t0.elapsed().as_secs_f64() * 1000.0, templates: 0, scored: 0 },
        };
    }
    let g = prepare_gesture(points, keys, aspect, p.n);
    let n = p.n;
    let starts = keys_near(&g, g.pts.x[0], g.pts.y[0], p.start_radius);
    let ends = keys_near(&g, g.pts.x[n - 1], g.pts.y[n - 1], p.end_radius);
    let pool = (p.keep * 4).max(64);
    let hs = 1.0 / (2.0 * p.sigma_hit * p.sigma_hit);

    // Keep the best `pool` templates by `-loc + w_prior * best` (ascending sorted pool).
    let mut heap: Vec<(&Template, f64, f64)> = Vec::with_capacity(pool);
    let mut seen = 0usize;
    let mut scored = 0usize;
    let tunnel = p.tunnel;
    let mut prev_buf = vec![0.0_f64; n];
    let mut cur_buf = vec![0.0_f64; n];

    for idx_ref in indexes {
        let idx = idx_ref.borrow();
        for &s in &starts {
            let sc = start_cost(&g, s, p);
            for &e in &ends {
                let bucket = &idx.buckets[s as usize * 26 + e as usize];
                seen += bucket.len();
                let se = sc + end_cost(&g, e, p);
                for t in bucket {
                    let ks = &t.keys;
                    let mut lb = se;
                    let mut ok = true;
                    for &inner in &ks[1..ks.len() - 1] {
                        let d = g.dmin[inner as usize];
                        if d > tunnel {
                            ok = false;
                            break;
                        }
                        lb += d * d * hs;
                    }
                    if !ok {
                        continue;
                    }
                    let limit = if heap.len() >= pool { p.w_prior * t.best - heap[0].2 } else { f64::INFINITY };
                    if lb >= limit {
                        continue;
                    }
                    scored += 1;
                    let loc = location_cost_with_buf(&g, ks, p, limit, &mut prev_buf, &mut cur_buf);
                    if !loc.is_finite() {
                        continue;
                    }
                    let item_key = -loc + p.w_prior * t.best;
                    if heap.len() < pool {
                        heap.push((t, loc, item_key));
                        if heap.len() == pool {
                            heap.sort_by(|a, b| a.2.total_cmp(&b.2));
                        }
                    } else if item_key > heap[0].2 {
                        heap[0] = (t, loc, item_key);
                        let mut i = 0;
                        while i + 1 < heap.len() && heap[i].2 > heap[i + 1].2 {
                            heap.swap(i, i + 1);
                            i += 1;
                        }
                    }
                }
            }
        }
    }

    // Insertion-ordered map by text (matches JS `Map` deterministic iteration order).
    let mut cands_all: Vec<GlideCandidate> = Vec::new();
    let mut by_text: HashMap<String, usize> = HashMap::new();
    for (t, loc, _) in heap {
        let geo = -loc - if p.w_shape == 0.0 { 0.0 } else { p.w_shape * shape_cost(&g, &t.keys) };
        for w in &t.words {
            let text = apply_case(&w.text, upper);
            let score = geo + p.w_prior * w.logf;
            if let Some(&slot) = by_text.get(&text) {
                if cands_all[slot].score >= score {
                    continue;
                }
                cands_all[slot] = GlideCandidate {
                    text,
                    base: w.text.clone(),
                    lang: w.lang.clone(),
                    geo,
                    logf: w.logf,
                    cap: false,
                    accent_gap: 0.0,
                    lm: None,
                    score,
                };
            } else {
                let slot = cands_all.len();
                by_text.insert(text.clone(), slot);
                cands_all.push(GlideCandidate {
                    text,
                    base: w.text.clone(),
                    lang: w.lang.clone(),
                    geo,
                    logf: w.logf,
                    cap: false,
                    accent_gap: 0.0,
                    lm: None,
                    score,
                });
            }
        }
    }

    cands_all.sort_by(|a, b| b.score.total_cmp(&a.score));
    cands_all.truncate(p.keep);
    let mut candidates = cands_all;
    let mut rank = candidates.clone();

    if upper == UpperMode::None {
        let cap_n = if indexes.iter().any(|i| i.borrow().lang() == "de") { p.keep } else { p.cap_variants };
        for c in candidates.iter().take(cap_n) {
            let cap = upper_first(&c.text);
            if cap != c.text && !by_text.contains_key(&cap) && rank.len() < 64 {
                let mut cap_cand = c.clone();
                cap_cand.text = cap;
                cap_cand.cap = true;
                cap_cand.score = final_score(&cap_cand, None, p);
                rank.push(cap_cand);
            }
        }
    }

    let mut top: HashMap<String, f64> = HashMap::new();
    for c in &rank {
        let k = accent_key(&c.text);
        top.entry(k)
            .and_modify(|v| {
                if c.logf > *v {
                    *v = c.logf;
                }
            })
            .or_insert(c.logf);
    }
    for c in &mut rank {
        c.accent_gap = c.logf - top[&accent_key(&c.text)];
    }
    for (cand, r) in candidates.iter_mut().zip(rank.iter()) {
        cand.accent_gap = r.accent_gap;
    }

    GlideDecoding {
        candidates,
        rank,
        timing: GlideTiming { ms: t0.elapsed().as_secs_f64() * 1000.0, templates: seen, scored },
    }
}

// Combines geometry with LM scores for `d.rank` (same order; non-finite or `<= -1e8` = not
// scored). Best first, deduplicated by `text`.
pub(crate) fn rescore(d: &GlideDecoding, lm: &[f64], p: &GlideParams) -> Vec<GlideCandidate> {
    let mut out: Vec<GlideCandidate> = d
        .rank
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let v = lm.get(i).copied();
            let ok = v.is_some_and(|x| x.is_finite() && x > -1e8);
            let mut item = c.clone();
            item.lm = if ok { v } else { None };
            item.score = final_score(c, if ok { v } else { Some(UNSCORED_LM) }, p);
            item
        })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut seen = HashSet::new();
    out.retain(|c| seen.insert(c.text.clone()));
    out
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;
    use std::time::Instant;

    use super::*;
    use crate::gesture::GlidePoint;

    fn shared_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").join("shared")
    }

    fn layout_keys() -> &'static [GlideKey] {
        static KEYS: OnceLock<Vec<GlideKey>> = OnceLock::new();
        KEYS.get_or_init(|| {
            let raw = std::fs::read_to_string(shared_dir().join("layout.json")).expect("read shared/layout.json");
            let val: serde_json::Value = serde_json::from_str(&raw).expect("parse layout.json");
            let rows = val["layers"]["letters"].as_array().expect("letters layer array");
            let mut keys = Vec::new();
            for (r, row) in rows.iter().enumerate() {
                let mut x = 0.0_f64;
                for spec in row.as_array().expect("row array") {
                    let w = if let Some(gap) = spec.get("gap").and_then(serde_json::Value::as_f64) {
                        gap
                    } else {
                        spec.get("w").and_then(serde_json::Value::as_f64).unwrap_or(1.0)
                    };
                    if let Some(k) = spec.get("k").and_then(|v| v.as_str()) {
                        let ch = k.chars().next().expect("non-empty key");
                        keys.push(GlideKey { ch, cx: x + w / 2.0, cy: f64::lossy_from(r) + 0.5 });
                    }
                    x += w;
                }
            }
            keys
        })
    }

    const ASPECT: f64 = 1.35;

    fn key_of(ch: char) -> GlideKey {
        layout_keys().iter().copied().find(|k| k.ch == ch).expect("letter key exists")
    }

    fn k_seq(s: &str) -> Vec<u8> {
        s.bytes().map(|b| b - b'a').collect()
    }

    fn clean_path(word: &str) -> Vec<GlidePoint> {
        let ks: Vec<GlideKey> =
            word_keys(word).expect("glidable word").into_iter().map(|i| key_of((b'a' + i) as char)).collect();
        let mut out = vec![GlidePoint { x: ks[0].cx, y: ks[0].cy, t: 0.0 }];
        for i in 1..ks.len() {
            let a = ks[i - 1];
            let b = ks[i];
            for j in 1..=8 {
                let f = f64::from(j) / 8.0;
                out.push(GlidePoint {
                    x: a.cx + (b.cx - a.cx) * f,
                    y: a.cy + (b.cy - a.cy) * f,
                    t: f64::lossy_from(out.len() * 8),
                });
            }
        }
        out
    }

    fn tiny_index(words: &[(&str, f64)], lang: &str) -> GlideIndex {
        let mut idx = GlideIndex::new(lang);
        let rows: Vec<(String, f64)> = words.iter().map(|&(w, f)| (w.to_owned(), f.ln())).collect();
        idx.add_all(&rows);
        idx
    }

    fn en_index() -> &'static GlideIndex {
        static EN: OnceLock<GlideIndex> = OnceLock::new();
        EN.get_or_init(|| {
            let gz = std::fs::read(shared_dir().join("lexicon/en.tsv.gz")).expect("read shared/lexicon/en.tsv.gz");
            GlideIndex::from_tsv_gz("en", &gz, GLIDE_WORDS).expect("load en glide lexicon")
        })
    }

    fn fr_index() -> &'static GlideIndex {
        static FR: OnceLock<GlideIndex> = OnceLock::new();
        FR.get_or_init(|| {
            let gz = std::fs::read(shared_dir().join("lexicon/fr.tsv.gz")).expect("read shared/lexicon/fr.tsv.gz");
            GlideIndex::from_tsv_gz("fr", &gz, GLIDE_WORDS).expect("load fr glide lexicon")
        })
    }

    #[derive(Clone, Copy)]
    struct GestureStyle {
        start_sigma: f64,
        key_sigma: f64,
        end_sigma: f64,
        corner: f64,
        overshoot: f64,
        jitter: f64,
        speed: f64,
        slowdown: f64,
        hz: f64,
    }

    const CAREFUL: GestureStyle = GestureStyle {
        start_sigma: 0.15,
        key_sigma: 0.15,
        end_sigma: 0.2,
        corner: 0.15,
        overshoot: 0.05,
        jitter: 0.02,
        speed: 14.0,
        slowdown: 0.3,
        hz: 120.0,
    };

    const SLOPPY: GestureStyle = GestureStyle {
        start_sigma: 0.3,
        key_sigma: 0.3,
        end_sigma: 0.35,
        corner: 0.32,
        overshoot: 0.2,
        jitter: 0.05,
        speed: 24.0,
        slowdown: 0.5,
        hz: 60.0,
    };

    struct Rng(u32);

    impl Rng {
        fn new(seed: u32) -> Self {
            Self(seed)
        }

        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x6d2b_79f5);
            let mut t = self.0;
            t = (t ^ (t >> 15)).wrapping_mul(t | 1);
            t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 0x3d));
            f64::from(t ^ (t >> 14)) / 4_294_967_296.0
        }

        fn gauss(&mut self) -> f64 {
            let u = self.next().max(1e-12);
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * self.next()).cos()
        }
    }

    fn hash_seed(s: &str) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        for u in s.encode_utf16() {
            h ^= u32::from(u);
            h = h.wrapping_mul(0x0100_0193);
        }
        h
    }

    fn synth_gesture(
        word: &str,
        keys: &[GlideKey],
        aspect: f64,
        style: GestureStyle,
        rng: &mut Rng,
    ) -> Option<Vec<GlidePoint>> {
        let seq = word_keys(word)?;
        if seq.len() < 2 {
            return None;
        }
        let centre: HashMap<char, (f64, f64)> = keys.iter().map(|k| (k.ch, (k.cx, k.cy * aspect))).collect();
        let mut via: Vec<(f64, f64)> = Vec::with_capacity(seq.len());
        for (i, &k) in seq.iter().enumerate() {
            let &(cx, cy) = centre.get(&((b'a' + k) as char))?;
            let s = if i == 0 {
                style.start_sigma
            } else if i == seq.len() - 1 {
                style.end_sigma
            } else {
                style.key_sigma
            };
            via.push((cx + s * rng.gauss(), cy + s * rng.gauss()));
        }

        let a = via[via.len() - 2];
        let b = via[via.len() - 1];
        let raw_len = (b.0 - a.0).hypot(b.1 - a.1);
        let len = if raw_len == 0.0 { 1.0 } else { raw_len };
        let over = rng.gauss().abs() * style.overshoot;
        let tail = (b.0 + ((b.0 - a.0) / len) * over, b.1 + ((b.1 - a.1) / len) * over);

        let mut dense: Vec<(f64, f64)> = vec![via[0]];
        for i in 1..via.len() - 1 {
            let p0 = via[i - 1];
            let p1 = via[i];
            let p2 = via[i + 1];
            let r = style.corner;
            let ca = (p1.0 + (p0.0 - p1.0) * r, p1.1 + (p0.1 - p1.1) * r);
            let cb = (p1.0 + (p2.0 - p1.0) * r, p1.1 + (p2.1 - p1.1) * r);
            for k in 0..=12 {
                let t = f64::from(k) / 12.0;
                let u = 1.0 - t;
                dense.push((
                    u * u * ca.0 + 2.0 * u * t * p1.0 + t * t * cb.0,
                    u * u * ca.1 + 2.0 * u * t * p1.1 + t * t * cb.1,
                ));
            }
        }
        dense.push(b);
        if over > 1e-6 {
            dense.push(tail);
        }

        let mut cum = Vec::with_capacity(dense.len());
        cum.push(0.0_f64);
        for i in 1..dense.len() {
            cum.push(cum[i - 1] + (dense[i].0 - dense[i - 1].0).hypot(dense[i].1 - dense[i - 1].1));
        }
        let total = *cum.last().unwrap();
        let via_s: Vec<f64> = via
            .iter()
            .map(|&v| {
                let mut best = 0.0;
                let mut bd = f64::INFINITY;
                for (i, &d) in dense.iter().enumerate() {
                    let dd = (d.0 - v.0).hypot(d.1 - v.1);
                    if dd < bd {
                        bd = dd;
                        best = cum[i];
                    }
                }
                best
            })
            .collect();

        let speed_at = |s: f64| -> f64 {
            let mut d = f64::INFINITY;
            for &v in &via_s {
                d = d.min((s - v).abs());
            }
            let f = (d / 0.8).min(1.0);
            let smooth = f * f * (3.0 - 2.0 * f);
            style.speed * (style.slowdown + (1.0 - style.slowdown) * smooth)
        };

        let point_at = |s: f64| -> (f64, f64) {
            let mut i = 1usize;
            while i < cum.len() - 1 && cum[i] < s {
                i += 1;
            }
            let seg = cum[i] - cum[i - 1];
            let f = if seg > 0.0 { ((s - cum[i - 1]) / seg).clamp(0.0, 1.0) } else { 0.0 };
            let p = dense[i - 1];
            let q = dense[i];
            (p.0 + f * (q.0 - p.0), p.1 + f * (q.1 - p.1))
        };

        let dt = 1.0 / style.hz;
        let mut out = Vec::new();
        let mut s = 0.0_f64;
        let mut t = 0.0_f64;
        loop {
            let (x, y) = point_at(s);
            let jx = if out.is_empty() { 0.0 } else { style.jitter * rng.gauss() };
            let jy = if out.is_empty() { 0.0 } else { style.jitter * rng.gauss() };
            out.push(GlidePoint { x: x + jx, y: (y + jy) / aspect, t: t * 1000.0 });
            if s >= total {
                break;
            }
            for _ in 0..4 {
                s += (speed_at(s) * dt) / 4.0;
            }
            s = s.min(total);
            t += dt;
        }
        Some(out)
    }

    #[test]
    fn glide_word_keys_folding_and_rejections() {
        assert_eq!(word_keys("hello"), Some(k_seq("helo")));
        assert_eq!(word_keys("don't"), Some(k_seq("dont")));
        assert_eq!(word_keys("don’t"), Some(k_seq("dont")));
        assert_eq!(word_keys("într-o"), Some(k_seq("intro")));
        assert_eq!(word_keys("Straße"), Some(k_seq("strase")));
        assert_eq!(word_keys("STRAẞE"), Some(k_seq("strase")));
        assert_eq!(word_keys("łódź"), Some(k_seq("lodz")));
        assert_eq!(word_keys("aaa"), Some(k_seq("a")));
        assert_eq!(word_keys("æon"), Some(k_seq("aon")));
        assert_eq!(word_keys("cœur"), Some(k_seq("cour")));
        assert_eq!(word_keys("ø"), Some(k_seq("o")));
        assert_eq!(word_keys("đ"), Some(k_seq("d")));
        assert_eq!(word_keys("b2b"), None);
        assert_eq!(word_keys("col·legi"), None);
        assert_eq!(word_keys("我们"), None);
    }

    #[test]
    fn glide_geometry_resample_location_shape() {
        let r = resample(&[0.0, 3.0, 3.0], &[0.0, 0.0, 4.0], 8);
        assert_eq!(r.x[0], 0.0);
        assert!((r.x[7] - 3.0).abs() < 1e-9);
        assert!((r.y[7] - 4.0).abs() < 1e-9);
        let d = |i: usize| (r.x[i + 1] - r.x[i]).hypot(r.y[i + 1] - r.y[i]);
        assert!((d(0) - 1.0).abs() < 1e-9);
        assert!((d(6) - 1.0).abs() < 1e-9);

        let g = prepare_gesture(&clean_path("hello"), layout_keys(), ASPECT, 64);
        let own = location_cost(&g, &k_seq("helo"), &DEFAULT_GLIDE, f64::INFINITY);
        assert!(own < 0.1, "own={own}");
        assert!(location_cost(&g, &k_seq("ho"), &DEFAULT_GLIDE, f64::INFINITY) > own + 3.0);
        assert!(location_cost(&g, &k_seq("hlo"), &DEFAULT_GLIDE, f64::INFINITY) > own + 3.0);
        assert!(location_cost(&g, &k_seq("help"), &DEFAULT_GLIDE, f64::INFINITY) > own + 1.0);

        let g2 = prepare_gesture(&clean_path("stop"), layout_keys(), ASPECT, 64);
        assert!(
            location_cost(&g2, &k_seq("spot"), &DEFAULT_GLIDE, f64::INFINITY)
                > location_cost(&g2, &k_seq("stop"), &DEFAULT_GLIDE, f64::INFINITY) + 3.0
        );

        assert_eq!(location_cost(&g, &k_seq("qwerty"), &DEFAULT_GLIDE, 1.0), f64::INFINITY);

        let scaled: Vec<GlidePoint> = clean_path("hello")
            .into_iter()
            .map(|p| GlidePoint { x: p.x * 0.8 + 0.4, y: p.y * 0.8 + 0.3, t: p.t })
            .collect();
        let gs = prepare_gesture(&scaled, layout_keys(), ASPECT, 64);
        assert!(shape_cost(&gs, &k_seq("helo")) < 0.02);
        assert!(shape_cost(&gs, &k_seq("help")) > shape_cost(&gs, &k_seq("helo")));
        assert!(shape_cost(&gs, &k_seq("hold")) > 0.05);
    }

    #[test]
    fn glide_decode_tiny_lexicon_and_repeats() {
        let idx = tiny_index(
            &[("hello", 1e-3), ("help", 1e-3), ("hell", 5e-4), ("world", 1e-3), ("word", 1e-3), ("wold", 1e-6)],
            "en",
        );
        assert_eq!(
            decode_glide(&clean_path("hello"), layout_keys(), ASPECT, &[&idx], UpperMode::None, &DEFAULT_GLIDE)
                .candidates[0]
                .text,
            "hello"
        );
        assert_eq!(
            decode_glide(&clean_path("world"), layout_keys(), ASPECT, &[&idx], UpperMode::None, &DEFAULT_GLIDE)
                .candidates[0]
                .text,
            "world"
        );
        assert_eq!(
            decode_glide(&clean_path("word"), layout_keys(), ASPECT, &[&idx], UpperMode::None, &DEFAULT_GLIDE)
                .candidates[0]
                .text,
            "word"
        );

        let rep = tiny_index(&[("hello", 1e-3), ("helo", 1e-7)], "en");
        let d = decode_glide(&clean_path("hello"), layout_keys(), ASPECT, &[&rep], UpperMode::None, &DEFAULT_GLIDE);
        let top2: Vec<&str> = d.candidates.iter().take(2).map(|c| c.text.as_str()).collect();
        assert_eq!(top2, vec!["hello", "helo"]);
        assert_eq!(d.candidates[0].geo, d.candidates[1].geo);
    }

    #[test]
    fn glide_case_modes_and_apply_case() {
        let idx = tiny_index(&[("paris", 1e-4)], "en");
        assert_eq!(
            decode_glide(&clean_path("paris"), layout_keys(), ASPECT, &[&idx], UpperMode::First, &DEFAULT_GLIDE)
                .candidates[0]
                .text,
            "Paris"
        );
        assert_eq!(
            decode_glide(&clean_path("paris"), layout_keys(), ASPECT, &[&idx], UpperMode::All, &DEFAULT_GLIDE)
                .candidates[0]
                .text,
            "PARIS"
        );
        let d = decode_glide(&clean_path("paris"), layout_keys(), ASPECT, &[&idx], UpperMode::None, &DEFAULT_GLIDE);
        let cand_texts: Vec<&str> = d.candidates.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(cand_texts, vec!["paris"]);
        let rank_pairs: Vec<(&str, bool)> = d.rank.iter().map(|c| (c.text.as_str(), c.cap)).collect();
        assert_eq!(rank_pairs, vec![("paris", false), ("Paris", true)]);
        assert_eq!(apply_case("éte", UpperMode::First), "Éte");
        assert_eq!(apply_case("ßa", UpperMode::First), "ẞa");
    }

    #[test]
    fn glide_contractions_elisions_rescore_and_accents() {
        let en = tiny_index(&[("dont", 1e-7)], "en");
        let d = decode_glide(&clean_path("dont"), layout_keys(), ASPECT, &[&en], UpperMode::None, &DEFAULT_GLIDE);
        assert_eq!(d.candidates[0].text, "don't");
        assert!(d.candidates.iter().any(|c| c.text == "dont"));

        let fr = tiny_index(&[("est", 2e-2), ("homme", 1e-3)], "fr");
        assert!(
            decode_glide(&clean_path("cest"), layout_keys(), ASPECT, &[&fr], UpperMode::None, &DEFAULT_GLIDE)
                .candidates
                .iter()
                .any(|c| c.text == "c'est")
        );
        assert_eq!(
            decode_glide(&clean_path("lhomme"), layout_keys(), ASPECT, &[&fr], UpperMode::None, &DEFAULT_GLIDE)
                .candidates[0]
                .text,
            "l'homme"
        );

        let idx = tiny_index(&[("hello", 1e-3), ("helo", 1e-7)], "en");
        let d = decode_glide(&clean_path("hello"), layout_keys(), ASPECT, &[&idx], UpperMode::None, &DEFAULT_GLIDE);
        let lm: Vec<f64> = d
            .rank
            .iter()
            .map(|c| match c.text.as_str() {
                "helo" => -1.0,
                "Hello" => -9.0,
                _ => -12.0,
            })
            .collect();
        assert_eq!(rescore(&d, &lm, &DEFAULT_GLIDE)[0].text, "helo");

        let close: Vec<f64> = d
            .rank
            .iter()
            .map(|c| match c.text.as_str() {
                "Hello" => -5.0,
                "hello" => -5.5,
                _ => -20.0,
            })
            .collect();
        assert_eq!(rescore(&d, &close, &DEFAULT_GLIDE)[0].text, "hello");

        let clear: Vec<f64> = d
            .rank
            .iter()
            .map(|c| match c.text.as_str() {
                "Hello" => -2.0,
                "hello" => -6.0,
                _ => -20.0,
            })
            .collect();
        assert_eq!(rescore(&d, &clear, &DEFAULT_GLIDE)[0].text, "Hello");

        let unscored: Vec<f64> = d.rank.iter().map(|c| if c.text == "hello" { -1e9 } else { -3.0 }).collect();
        assert_ne!(rescore(&d, &unscored, &DEFAULT_GLIDE)[0].text, "hello");

        let ro = tiny_index(&[("diseară", 1e-4), ("diseara", 1e-5)], "ro");
        let dr = decode_glide(&clean_path("diseara"), layout_keys(), ASPECT, &[&ro], UpperMode::None, &DEFAULT_GLIDE);
        let lm_ro: Vec<f64> = dr
            .rank
            .iter()
            .map(|c| match c.text.as_str() {
                "diseara" => -10.0,
                "diseară" => -10.6,
                _ => -30.0,
            })
            .collect();
        assert_eq!(rescore(&dr, &lm_ro, &DEFAULT_GLIDE)[0].text, "diseară");
    }

    #[test]
    fn glide_real_en_and_fr_lexicons_synthetic_gestures() {
        let en = en_index();
        let careful_words =
            ["hello", "world", "thanks", "tomorrow", "morning", "because", "people", "really", "should", "weekend"];
        let mut ok = 0usize;
        for w in careful_words {
            let mut rng = Rng::new(hash_seed(w));
            let g = synth_gesture(w, layout_keys(), ASPECT, CAREFUL, &mut rng).expect("synth gesture");
            let d = decode_glide(&g, layout_keys(), ASPECT, &[en], UpperMode::None, &DEFAULT_GLIDE);
            if d.candidates.first().is_some_and(|c| c.text == w) {
                ok += 1;
            }
        }
        assert!(ok >= 9, "careful EN top-1 = {ok}/10");

        let sloppy_words = ["hello", "world", "thanks", "tomorrow", "morning", "because", "people", "really"];
        let mut found = 0usize;
        for w in sloppy_words {
            let mut rng = Rng::new(hash_seed(&format!("s{w}")));
            let g = synth_gesture(w, layout_keys(), ASPECT, SLOPPY, &mut rng).expect("synth gesture");
            let d = decode_glide(&g, layout_keys(), ASPECT, &[en], UpperMode::None, &DEFAULT_GLIDE);
            if d.rank.iter().any(|c| c.text == w) {
                found += 1;
            }
        }
        assert!(found >= 7, "sloppy EN recall = {found}/8");

        let d = decode_glide(&clean_path("should"), layout_keys(), ASPECT, &[en], UpperMode::None, &DEFAULT_GLIDE);
        assert!(d.rank.len() <= 64);
        assert!(d.candidates.len() <= DEFAULT_GLIDE.keep);
        assert!(d.timing.scored > 0);

        let fr = fr_index();
        assert_eq!(en.size(), 40_002);
        assert_eq!(en.templates(), 38_947);
        assert_eq!(fr.size(), 54_122);
        assert_eq!(fr.templates(), 48_683);

        let g_tom =
            synth_gesture("tomorrow", layout_keys(), ASPECT, CAREFUL, &mut Rng::new(hash_seed("tomorrow"))).unwrap();
        let d_tom = decode_glide(&g_tom, layout_keys(), ASPECT, &[en], UpperMode::None, &DEFAULT_GLIDE);
        let expected_tom = [
            ("tomorrow", -7.689_233_f64, -2.845_295_f64),
            ("tommie", -17.669_581, -8.879_047),
            ("roomie", -19.377_582, -10.808_541),
            ("rookie", -24.432_063, -17.296_828),
            ("ronnie", -27.750_215, -20.879_852),
        ];
        for (i, &(word, exp_score, exp_geo)) in expected_tom.iter().enumerate() {
            assert_eq!(d_tom.candidates[i].text, word);
            assert!((d_tom.candidates[i].score - exp_score).abs() < 1e-5);
            assert!((d_tom.candidates[i].geo - exp_geo).abs() < 1e-5);
        }

        let fr_words = ["bonjour", "demain", "beaucoup", "toujours", "merci", "maison", "c'est", "l'homme"];
        let mut fr_found = 0usize;
        for w in fr_words {
            let mut rng = Rng::new(hash_seed(&format!("fr:{w}")));
            let g = synth_gesture(w, layout_keys(), ASPECT, CAREFUL, &mut rng).expect("synth gesture");
            let d = decode_glide(&g, layout_keys(), ASPECT, &[fr], UpperMode::None, &DEFAULT_GLIDE);
            if d.rank.iter().any(|c| c.text == w) {
                fr_found += 1;
            }
        }
        assert!(fr_found >= 7, "careful FR recall = {fr_found}/8");

        let mut de_words = Vec::new();
        for i in 0..20_u8 {
            let ch = (b'a' + (i % 26)) as char;
            let w = format!("ha{ch}s");
            de_words.push((w, 1e-3 / f64::from(i + 1)));
        }
        let de_refs: Vec<(&str, f64)> = de_words.iter().map(|(w, f)| (w.as_str(), *f)).collect();
        let de_idx = tiny_index(&de_refs, "de");
        let d_de =
            decode_glide(&clean_path("haus"), layout_keys(), ASPECT, &[&de_idx], UpperMode::None, &DEFAULT_GLIDE);
        let cap_count = d_de.rank.iter().filter(|c| c.cap).count();
        assert!(cap_count > 0 && d_de.rank.len() <= 64);

        let fr_gz = std::fs::read(shared_dir().join("lexicon/fr.tsv.gz")).unwrap();
        let from_gz = GlideIndex::from_tsv_gz("fr", &fr_gz, 5000).unwrap();
        let mut fr_text = String::new();
        std::io::Read::read_to_string(&mut flate2::read::GzDecoder::new(&fr_gz[..]), &mut fr_text).unwrap();
        let from_plain = GlideIndex::from_tsv("fr", &fr_text, 5000);
        assert_eq!(from_gz.size(), from_plain.size());
        assert_eq!(from_gz.templates(), from_plain.templates());
    }

    #[test]
    fn glide_index_parse_tsv_and_lexicon_manager() {
        let idx = GlideIndex::from_tsv("en", "the\t100\nx2\t50\na\t40\nhello\t10\nrare\t1\n", 3);
        assert_eq!(idx.size(), 1 + contractions_for("en").len());
        let d = decode_glide(&clean_path("the"), layout_keys(), ASPECT, &[&idx], UpperMode::None, &DEFAULT_GLIDE);
        assert_eq!(d.candidates[0].text, "the");

        let tsv = "the\t100\r\nnai\u{0308}ve\t50\n\tx\nnone\n\nzero\t0\ncafe\u{0301}\t40\nrare\t10";
        let parsed3 = parse_tsv(tsv, 3);
        let total = 200.0_f64;
        assert_eq!(parsed3.len(), 3);
        assert_eq!(parsed3[0].0, "the");
        assert!((parsed3[0].1 - (100.0_f64.ln() - total.ln())).abs() < 1e-12);
        assert_eq!(parsed3[1].0, "naïve");
        assert!((parsed3[1].1 - (50.0_f64.ln() - total.ln())).abs() < 1e-12);
        assert_eq!(parsed3[2].0, "café");
        assert!((parsed3[2].1 - (40.0_f64.ln() - total.ln())).abs() < 1e-12);

        let all_words: Vec<String> = parse_tsv(tsv, 99).into_iter().map(|(w, _)| w).collect();
        assert_eq!(all_words, vec!["the", "naïve", "café", "rare"]);

        let plain = GlideIndex::from_tsv_gz("en", b"hello\t100\nworld\t50\n", 10).expect("plain utf8");
        assert_eq!(plain.size(), 2 + contractions_for("en").len());

        let mut mgr = GlideLexicons::new(Some(shared_dir().join("lexicon")), GLIDE_WORDS);
        assert!(mgr.loaded_codes().is_empty());
        assert!(mgr.load_one_arc("en").unwrap().size() > 30_000);
        assert!(mgr.load_one_arc("fr").is_ok());
        assert!(mgr.load_one_arc("nonexistent").is_err());
        assert_eq!(mgr.loaded_codes(), vec!["en", "fr"]);
        assert_eq!(mgr.indexes(&["fr", "nonexistent", "en"]).len(), 2);
        assert_eq!(mgr.indexes(&["fr", "en"])[0].lang(), "fr");
        assert!(mgr.load_one_arc("../etc/passwd").is_err());
    }

    #[test]
    fn glide_synth_gesture_determinism_and_endpoints() {
        let a = synth_gesture("world", layout_keys(), ASPECT, CAREFUL, &mut Rng::new(7)).unwrap();
        let b = synth_gesture("world", layout_keys(), ASPECT, CAREFUL, &mut Rng::new(7)).unwrap();
        assert_eq!(a, b);
        let w = key_of('w');
        let d = key_of('d');
        assert!((a[0].x - w.cx).hypot((a[0].y - w.cy) * ASPECT) < 0.8);
        let last = *a.last().unwrap();
        assert!((last.x - d.cx).hypot((last.y - d.cy) * ASPECT) < 1.0);
        assert!(last.t > 100.0);
        assert!(synth_gesture("a", layout_keys(), ASPECT, CAREFUL, &mut Rng::new(1)).is_none());
    }

    #[test]
    fn glide_en_40k_decode_latency_benchmark() {
        let en = en_index();
        let words = [
            "hello",
            "world",
            "thanks",
            "tomorrow",
            "morning",
            "because",
            "people",
            "really",
            "should",
            "weekend",
            "something",
            "different",
            "important",
            "together",
            "remember",
            "question",
            "beautiful",
            "everyone",
            "possible",
            "actually",
            "problem",
            "thought",
            "believe",
            "through",
            "between",
        ];
        let mut gestures = Vec::with_capacity(words.len() * 4);
        for (i, &w) in words.iter().enumerate() {
            for (j, style) in [CAREFUL, SLOPPY, CAREFUL, SLOPPY].into_iter().enumerate() {
                let mut rng = Rng::new(hash_seed(&format!("bench:{w}:{i}:{j}")));
                gestures.push(synth_gesture(w, layout_keys(), ASPECT, style, &mut rng).unwrap());
            }
        }
        for g in gestures.iter().take(5) {
            let _ = decode_glide(g, layout_keys(), ASPECT, &[en], UpperMode::None, &DEFAULT_GLIDE);
        }
        let mut times_ms = Vec::with_capacity(gestures.len());
        for g in &gestures {
            let t0 = Instant::now();
            let d = decode_glide(g, layout_keys(), ASPECT, &[en], UpperMode::None, &DEFAULT_GLIDE);
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            assert!(!d.candidates.is_empty());
        }
        times_ms.sort_by(f64::total_cmp);
        let mean_ms = times_ms.iter().sum::<f64>() / f64::lossy_from(times_ms.len());
        let p50_ms = times_ms[times_ms.len() / 2];
        let p95_ms = times_ms[(times_ms.len() * 95) / 100];
        eprintln!(
            "[glide_bench] EN 40k ({} words, {} templates), N={} gestures: mean={mean_ms:.3} ms, p50={p50_ms:.3} ms, p95={p95_ms:.3} ms",
            en.size(),
            en.templates(),
            times_ms.len()
        );
        assert!(p95_ms < 50.0, "p95={p95_ms:.3} ms");
    }
}
