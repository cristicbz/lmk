//! Tap alignment:
//! candidate chars × taps edit-distance DP with the human error model (vowel confusions,
//! doubled letters, first-letter edits, skipped apostrophes, transpositions, case and accent
//! penalties). Rows are built incrementally, one candidate char at a time, and memoised by
//! word prefix. Floating-point operations follow the Python order so results agree to the
//! last bit on the same libm.

use std::collections::HashMap;
use std::rc::Rc;

use crate::unicode::{eq_lower, fold_char, has_lower_mapping, is_unaccented, lower_char};

/// Negative infinity sentinel for unattainable alignment scores.
pub const NEG_INF: f64 = f64::NEG_INFINITY;

/// Penalties (all `<= 0`), see the Python `Penalties` dataclass for their meaning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Penalties {
    /// Penalty for a case mismatch (`a` vs `A`).
    pub case: f64,
    /// Penalty for a diacritic difference (`e` vs `é`).
    pub accent: f64,
    /// Penalty per skipped target letter.
    pub skip_char: f64,
    /// Penalty per extra stray tap.
    pub extra_tap: f64,
    /// Penalty for swapping two adjacent letters.
    pub transpose: f64,
    /// Omit one of a doubled letter (occured) / tap a letter twice (untill).
    pub double_letter: f64,
    /// Vowel-for-vowel spelling confusion (definately).
    pub vowel: f64,
    /// Extra cost of a skip / extra tap at the first letter.
    pub first_edit: f64,
    /// Skipping an apostrophe (dont → don't).
    pub apostrophe: f64,
    /// Cost per completion char after every tap is consumed (0: free completion).
    pub tail_char: f64,
    /// Search heuristic: estimated LM cost per still-unconsumed tap (optimistic bound only).
    pub future_tap: f64,
}

impl Default for Penalties {
    fn default() -> Self {
        Self {
            case: -2.0,
            accent: -1.5,
            skip_char: -5.0,
            extra_tap: -5.0,
            transpose: -5.0,
            double_letter: -1.5,
            vowel: -2.5,
            first_edit: -2.0,
            apostrophe: -0.5,
            tail_char: 0.0,
            future_tap: 0.0,
        }
    }
}

impl Penalties {
    fn all(&self) -> [f64; 11] {
        [
            self.case,
            self.accent,
            self.skip_char,
            self.extra_tap,
            self.transpose,
            self.future_tap,
            self.double_letter,
            self.vowel,
            self.first_edit,
            self.tail_char,
            self.apostrophe,
        ]
    }
}

/// Where a tap came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TapSrc {
    /// Soft on-screen finger tap (fuzzy distribution).
    Touch,
    /// Mouse click on virtual key.
    Mouse,
    /// Stylus/pen tap.
    Pen,
    /// Hardware keyboard press.
    Physical,
    /// Deliberate long-pressed accented key.
    Exact,
}

impl TapSrc {
    /// Parses a wire tap-source tag.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "touch" => Self::Touch,
            "mouse" => Self::Mouse,
            "pen" => Self::Pen,
            "physical" => Self::Physical,
            "exact" => Self::Exact,
            _ => return None,
        })
    }

    /// Returns the canonical wire tag for this tap source.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Touch => "touch",
            Self::Mouse => "mouse",
            Self::Pen => "pen",
            Self::Physical => "physical",
            Self::Exact => "exact",
        }
    }
}

/// One key press: a distribution over chars (natural-log probabilities, any order).
#[derive(Clone, Debug, PartialEq)]
pub struct Tap {
    /// Candidate characters and their natural-log probabilities.
    pub keys: Vec<(char, f64)>,
    /// Input source that produced this tap.
    pub src: TapSrc,
}

impl Tap {
    /// Constructs a validated tap with at least one key distribution entry.
    pub fn new(keys: Vec<(char, f64)>, src: TapSrc) -> Self {
        assert!(!keys.is_empty(), "a tap needs at least one key");
        Self { keys, src }
    }

    /// Most likely char (the first one on ties).
    pub fn argmax(&self) -> char {
        let mut best = self.keys[0];
        for &kv in &self.keys[1..] {
            if kv.1 > best.1 {
                best = kv;
            }
        }
        best.0
    }

    /// Highest key log-probability.
    pub fn best(&self) -> f64 {
        self.keys.iter().map(|kv| kv.1).fold(NEG_INF, py_max)
    }
}

/// Python `max(a, b)`: `b` only when strictly greater.
#[inline]
pub fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Python `min(a, b)` (`b` only when strictly smaller).
#[inline]
pub fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Python's built-in `sum()` of floats (CPython >= 3.12: Neumaier-compensated, starting from
/// the int 0). Needed for bit parity with the server.
pub fn py_sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut it = xs.into_iter();
    let Some(first) = it.next() else {
        return 0.0;
    };
    let mut f = 0.0 + first;
    let mut c = 0.0;
    for x in it {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}

/// `log Σ e^x` over the finite-or-`+inf` values (Python `align.logsumexp`).
pub fn logsumexp(xs: impl IntoIterator<Item = f64>) -> f64 {
    let xs: Vec<f64> = xs.into_iter().filter(|&x| x != NEG_INF).collect();
    let Some(&first) = xs.first() else {
        return NEG_INF;
    };
    let m = xs[1..].iter().copied().fold(first, py_max);
    m + py_sum(xs.iter().map(|&x| (x - m).exp())).ln()
}

/// `log(e^a + e^b)`.
pub fn logaddexp(a: f64, b: f64) -> f64 {
    if a == NEG_INF {
        return b;
    }
    if b == NEG_INF {
        return a;
    }
    let m = py_max(a, b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Word-internal punctuation (apostrophes, hyphen): cheap to skip (`APOSTROPHES` in Python).
#[inline]
pub fn is_word_punct(c: char) -> bool {
    matches!(c, '\'' | '’' | '-')
}

const VOWELS: [&str; 6] = ["a", "e", "i", "o", "u", "y"];

#[inline]
fn case_differs(a: char, b: char) -> bool {
    has_lower_mapping(a) != has_lower_mapping(b)
}

/// Added log score for matching candidate char `cand` against tap key `key` (`None`: no
/// match). Identical → 0; differ only in case → `case`; unaccented key with equal folds →
/// `accent` (+ `case`); both vowels (unaccented key) → `vowel` (+ `case`).
pub fn char_relation(cand: char, key: char, pen: &Penalties) -> Option<f64> {
    if cand == key {
        return Some(0.0);
    }
    if eq_lower(cand, key) {
        return Some(pen.case);
    }
    let case = if case_differs(cand, key) { pen.case } else { 0.0 };
    let (fc, fk) = (fold_char(cand), fold_char(key));
    let unaccented = is_unaccented(key);
    if unaccented && fc == fk {
        return Some(pen.accent + case);
    }
    if unaccented && VOWELS.contains(&fc.as_str()) && VOWELS.contains(&fk.as_str()) {
        return Some(pen.vowel + case);
    }
    None
}

/// logsumexp over the tap's keys of `key_logp + relation` (`-inf` when no key relates).
pub fn tap_match(cand: char, tap: &Tap, pen: &Penalties) -> f64 {
    logsumexp(tap.keys.iter().filter_map(|&(key, kp)| char_relation(cand, key, pen).map(|rel| kp + rel)))
}

/// DP state after a word prefix.
#[derive(Clone, Debug, PartialEq)]
pub struct AlignEntry {
    /// Accumulated word prefix text.
    pub word: String,
    /// `DP[i][0..=n]` for `i = len(word)`.
    pub row: Rc<[f64]>,
    /// `DP[i-1][..]`.
    pub prev: Option<Rc<[f64]>>,
    /// `max over i' <= i of DP[i'][n]`: the spatial score if the word ended here.
    pub best_full: f64,
    /// Search heuristic: optimistic final spatial score (incl. the future-tap LM estimate).
    pub opt: f64,
    /// Most promising number of consumed taps.
    pub jstar: usize,
    /// Admissible upper bound on the final spatial score.
    pub bound: f64,
}

/// Incremental aligner for one tap sequence and penalties.
#[derive(Debug)]
pub struct Aligner {
    taps: Vec<Tap>,
    pen: Penalties,
    n: usize,
    extra: Vec<f64>,
    suffix: Vec<f64>,
    suffix0: Vec<f64>,
    matches: HashMap<(char, usize), f64>,
    memo: HashMap<String, Rc<AlignEntry>>,
    root: Rc<AlignEntry>,
}

impl Aligner {
    /// Errors when a penalty is positive.
    pub fn new(taps: &[Tap], pen: Penalties) -> Result<Self, String> {
        if pen.all().iter().any(|&p| p > 0.0) {
            return Err("penalties must be <= 0".into());
        }
        let taps = taps.to_vec();
        let n = taps.len();
        let am: Vec<String> = taps.iter().map(|t| lower_char(t.argmax())).collect();
        let extra: Vec<f64> = (0..n)
            .map(|j| {
                (if j >= 1 && am[j] == am[j - 1] { pen.double_letter } else { pen.extra_tap })
                    + if j == 0 { pen.first_edit } else { 0.0 }
            })
            .collect();
        let best: Vec<f64> =
            taps.iter().enumerate().map(|(j, t)| py_max(t.best() + pen.future_tap, extra[j])).collect();
        let suffix: Vec<f64> = (0..=n).map(|j| py_sum(best[j..].iter().copied())).collect();
        let mass: Vec<f64> = taps.iter().map(|t| py_max(t.best(), logsumexp(t.keys.iter().map(|kv| kv.1)))).collect();
        let best0: Vec<f64> = mass.iter().enumerate().map(|(j, &m)| py_max(m, extra[j])).collect();
        let suffix0: Vec<f64> = (0..=n).map(|j| py_sum(best0[j..].iter().copied())).collect();
        let mut acc = vec![0.0];
        for &x in &extra {
            let last = *acc.last().expect("non-empty");
            acc.push(last + x);
        }
        let row0: Rc<[f64]> = acc.into();
        let mut al = Self {
            taps,
            pen,
            n,
            extra,
            suffix,
            suffix0,
            matches: HashMap::new(),
            memo: HashMap::new(),
            root: Rc::new(AlignEntry {
                word: String::new(),
                row: row0.clone(),
                prev: None,
                best_full: 0.0,
                opt: 0.0,
                jstar: 0,
                bound: 0.0,
            }),
        };
        let best_full = row0[n];
        let root = Rc::new(al.make_entry(String::new(), row0, None, best_full));
        al.root = root.clone();
        al.memo.insert(String::new(), root);
        Ok(al)
    }

    /// Taps aligned by this instance.
    pub fn taps(&self) -> &[Tap] {
        &self.taps
    }

    /// Error-model penalties active for this aligner.
    pub fn penalties(&self) -> &Penalties {
        &self.pen
    }

    /// Cost of dropping tap `j` (cheap double tap / dearer at the first letter).
    pub fn extra(&self) -> &[f64] {
        &self.extra
    }

    /// Optimistic per-suffix bound incl. the future-tap estimate.
    pub fn suffix(&self) -> &[f64] {
        &self.suffix
    }

    /// Admissible per-suffix bound.
    pub fn suffix0(&self) -> &[f64] {
        &self.suffix0
    }

    /// Entry of the empty word.
    pub fn root(&self) -> Rc<AlignEntry> {
        self.root.clone()
    }

    fn match_score(&mut self, c: char, j: usize) -> f64 {
        if let Some(&v) = self.matches.get(&(c, j)) {
            return v;
        }
        let v = tap_match(c, &self.taps[j], &self.pen);
        self.matches.insert((c, j), v);
        v
    }

    fn make_entry(&self, word: String, row: Rc<[f64]>, prev: Option<Rc<[f64]>>, best_full: f64) -> AlignEntry {
        let n = self.n;
        let (suf, suf0) = (&self.suffix, &self.suffix0);
        let cur: Vec<f64> = (0..=n).map(|j| row[j] + suf[j]).collect();
        let mut jstar = 0;
        for j in 1..=n {
            if cur[j] > cur[jstar] {
                jstar = j;
            }
        }
        let first_max = |v: &mut dyn Iterator<Item = f64>| {
            let first = v.next().expect("n + 1 >= 1 values");
            v.fold(first, py_max)
        };
        let mut opt = py_max(best_full, cur[jstar]);
        let mut bound = py_max(best_full, first_max(&mut (0..=n).map(|j| row[j] + suf0[j])));
        if let Some(p) = &prev {
            let tp = self.pen.transpose;
            opt = py_max(opt, first_max(&mut (0..=n).map(|j| p[j] + suf[j])) + tp);
            bound = py_max(bound, first_max(&mut (0..=n).map(|j| p[j] + suf0[j])) + tp);
        }
        AlignEntry { word, row, prev, best_full, opt, jstar, bound }
    }

    /// Entry of `word` (memoised; builds missing prefixes).
    pub fn entry(&mut self, word: &str) -> Rc<AlignEntry> {
        if let Some(e) = self.memo.get(word) {
            return e.clone();
        }
        let (last_start, _) = word.char_indices().next_back().expect("non-empty: the root is memoised");
        let parent = self.entry(&word[..last_start]);
        let e = Rc::new(self.extend(&parent, word));
        self.memo.insert(word.to_owned(), e.clone());
        e
    }

    fn extend(&mut self, parent: &AlignEntry, word: &str) -> AlignEntry {
        let pen = self.pen;
        let n = self.n;
        let mut rev = word.chars().rev();
        let c = rev.next().expect("non-empty");
        let c_prev = rev.next();
        let i = word.chars().count();
        let prev = parent.row.clone();
        let prev2 = parent.prev.clone();
        let skip = if is_word_punct(c) {
            pen.apostrophe
        } else if i >= 2 && eq_lower(c, c_prev.expect("i >= 2")) {
            pen.double_letter
        } else {
            pen.skip_char + if i == 1 { pen.first_edit } else { 0.0 }
        };
        let mut r = vec![NEG_INF; n + 1];
        r[0] = prev[0] + skip;
        for j in 1..=n {
            let mut v = prev[j - 1] + self.match_score(c, j - 1);
            let s = prev[j] + skip;
            if s > v {
                v = s;
            }
            let e = r[j - 1] + self.extra[j - 1];
            if e > v {
                v = e;
            }
            if i >= 2
                && j >= 2
                && let Some(p2) = &prev2
            {
                let cp = c_prev.expect("i >= 2");
                let t = p2[j - 2] + pen.transpose + self.match_score(cp, j - 1) + self.match_score(c, j - 2);
                if t > v {
                    v = t;
                }
            }
            r[j] = v;
        }
        let tail = if n > 0 { pen.tail_char } else { 0.0 };
        let best_full = py_max(parent.best_full + tail, r[n]);
        self.make_entry(word.to_owned(), r.into(), Some(prev), best_full)
    }

    /// Final spatial score of a complete candidate: `max_i DP[i][n_taps]` (free completion).
    pub fn spatial(&mut self, word: &str) -> f64 {
        self.entry(word).best_full
    }

    /// Whole-word alignment `DP[len(word)][n_taps]` (untapped trailing chars cost
    /// `skip_char`): what pressing space means, used for autocorrect.
    pub fn full(&mut self, word: &str) -> f64 {
        let n = self.n;
        self.entry(word).row[n]
    }
}

/// Spatial score of `word` against `taps`.
pub fn spatial_score(word: &str, taps: &[Tap], pen: Penalties) -> f64 {
    Aligner::new(taps, pen).expect("valid penalties").spatial(word)
}
