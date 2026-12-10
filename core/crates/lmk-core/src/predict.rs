//! The model-free parts of prediction: tap parsing and
//! normalisation, language/mode selection, the suggestion filter, and the autocorrect
//! decision with its lexicon gates.

use std::collections::{HashMap, HashSet};

use unicode_normalization::UnicodeNormalization;

use crate::align::{NEG_INF, Tap, TapSrc, is_word_punct, logaddexp};
use crate::lexicon::Lexicons;
use crate::params::Params;
use crate::text::{Mode, context_word, detect_mode, plausible_correction, sentence_start};
use crate::unicode::{fold, is_letter, is_upper, lower, lower_char};

/// The required autocorrect margin never drops below this.
pub const AC_MARGIN_FLOOR: f64 = 0.5;
/// `oov_margin` at or above this turns its rule off (the rules before it: misspelling bonus or
/// the base margin for unknown literals).
pub const OOV_MARGIN_OFF: f64 = 100.0;
/// Keys read per tap (more are ignored).
pub const MAX_KEYS: usize = 16;

/// A scored word candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    /// Candidate word text (without leading whitespace).
    pub text: String,
    /// Leading whitespace before the word (`""` or `" "`).
    pub lead: String,
    /// Language-model log-probability of the word.
    pub lm: f64,
    /// Prefix alignment (free completion).
    pub spatial: f64,
    /// Whole-word alignment (what pressing space means).
    pub full: f64,
    /// log P(word boundary | word).
    pub end: f64,
}

impl Candidate {
    /// Combined prefix ranking score (`lm + spatial`).
    pub fn total(&self) -> f64 {
        self.lm + self.spatial
    }

    /// Combined whole-word autocorrect score (`lm + full`).
    pub fn ac_total(&self) -> f64 {
        self.lm + self.full
    }
}

/// `round(x, 3)` with non-finite values mapped to ±1e9 (the server's JSON rounding).
pub fn round3(x: f64) -> f64 {
    if x.is_nan() || x == NEG_INF {
        return -1e9;
    }
    if x.is_infinite() {
        return 1e9;
    }
    // shortest-repr correctly rounded decimal, half-even on the exact binary value (= Python)
    format!("{x:.3}").parse().expect("formatted float")
}

/// A key's log-probability as received (JSON numbers; `None` = not a number).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KeyLogp {
    /// Numeric log-probability.
    Num(f64),
    /// Non-numeric sentinel rejected during request parsing.
    NotNumber,
}

/// Validates one tap's keys like the server's `parse_request`: NFC single chars, finite or
/// `-inf` log-probs (`-inf` keys dropped, positive values clamped to 0), duplicates merged and
/// the mass renormalised when it exceeds 1, sorted by probability (stable).
pub fn parse_tap(index: usize, keys: &[(String, KeyLogp)], src: &str) -> Result<Tap, String> {
    if keys.is_empty() {
        return Err(format!("tap {index}: keys must be a non-empty list"));
    }
    let mut out: Vec<(char, f64)> = Vec::new();
    for (ch, lp) in keys.iter().take(MAX_KEYS) {
        let KeyLogp::Num(lp) = *lp else {
            return Err(format!("tap {index}: each key must be [char, logp]"));
        };
        let nfc: String = ch.nfc().collect();
        let mut it = nfc.chars();
        let (Some(c), None) = (it.next(), it.next()) else {
            return Err(format!("tap {index}: key {nfc:?} is not a single char"));
        };
        if lp.is_nan() || lp == f64::INFINITY {
            return Err(format!("tap {index}: invalid logp"));
        }
        if lp == NEG_INF {
            continue;
        }
        out.push((c, lp.min(0.0)));
    }
    if out.is_empty() {
        return Err(format!("tap {index}: no usable keys"));
    }
    let src = TapSrc::parse(src)
        .ok_or_else(|| format!("tap {index}: src must be one of touch, mouse, pen, physical, exact"))?;
    Ok(Tap::new(merge_keys(&out), src))
}

/// Merges duplicate chars (logaddexp, first-seen order) and renormalises when the mass
/// exceeds 1, then sorts by log-probability descending (stable).
pub fn merge_keys(keys: &[(char, f64)]) -> Vec<(char, f64)> {
    let mut merged: Vec<(char, f64)> = Vec::new();
    for &(c, lp) in keys {
        match merged.iter_mut().find(|m| m.0 == c) {
            Some(m) => m.1 = logaddexp(m.1, lp),
            None => merged.push((c, logaddexp(NEG_INF, lp))),
        }
    }
    let mut total = NEG_INF;
    for m in &merged {
        total = logaddexp(total, m.1);
    }
    let shift = if total > 0.0 { total } else { 0.0 };
    let mut out: Vec<(char, f64)> = merged.into_iter().map(|(c, lp)| (c, lp - shift)).collect();
    out.sort_by(|a, b| (-a.1).partial_cmp(&-b.1).unwrap_or(std::cmp::Ordering::Equal));
    out
}

// Drops word-internal punctuation (apostrophes, hyphens): dont ~ don't, intro ~ într-o.
fn strip_apostrophes(w: &str) -> String {
    w.chars().filter(|&c| !is_word_punct(c)).collect()
}

/// A long-pressed accented letter (an exact one-key tap whose char carries a diacritic) is
/// deliberate: autocorrect must never drop it.
pub fn keeps_deliberate_accents(taps: &[Tap], target: &str) -> bool {
    let mut need: HashMap<String, usize> = HashMap::new();
    for t in taps {
        if t.src == TapSrc::Exact && t.keys.len() == 1 {
            let ch = lower_char(t.keys[0].0);
            if fold(&ch) != ch {
                *need.entry(ch).or_insert(0) += 1;
            }
        }
    }
    if need.is_empty() {
        return true;
    }
    let mut have: HashMap<char, usize> = HashMap::new();
    for c in lower(target).chars() {
        *have.entry(c).or_insert(0) += 1;
    }
    need.iter().all(|(c, &k)| {
        let mut it = c.chars();
        let n = match (it.next(), it.next()) {
            (Some(ch), None) => have.get(&ch).copied().unwrap_or(0),
            _ => 0,
        };
        n >= k
    })
}

/// An autocorrect recommendation.
#[derive(Clone, Debug, PartialEq)]
pub struct Autocorrect {
    /// Replacement word text.
    pub text: String,
    /// `ac_total(target) - ac_total(literal)` (unrounded).
    pub margin: f64,
}

// Python `max(a, b)` for the margin floor (`b` only when strictly greater).
#[inline]
fn floor_margin(need: f64) -> f64 {
    crate::align::py_max(AC_MARGIN_FLOOR, need)
}

/// Which lexicon rule of [`required_margin`] set a candidate's required margin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarginRule {
    /// A known literal capitalised mid-sentence (a name): + `name_margin`.
    Name,
    /// A literal capitalised mid-sentence that is unknown or rarer than `name_ppm`: never
    /// replaced.
    NameBlocked,
    /// Apostrophes / hyphens only: − `unknown_bonus`.
    Punct,
    /// No lexicon for the selection: the base margin.
    NoLexicon,
    /// Accents only, the target `accent_dominance`× more frequent: − `unknown_bonus`.
    AccentBonus,
    /// Accents only: the base margin.
    Accent,
    /// A literal in no selected lexicon that is a word of the text (a name or a rare word the
    /// user typed before): + `known_margin`, like a known word.
    ContextWord,
    /// A literal in no selected lexicon and not a word of the text: `oov_margin` (+
    /// `no_context_margin` at a text start; may be negative: corrected unless it clearly wins).
    Oov,
    /// A rare literal (< `rare_ppm`), the target `dominance`× more frequent: − `unknown_bonus`.
    Misspelling,
    /// A misspelling whose target is `typo_dominance`× more frequent: `oov_margin`, like a word
    /// in no lexicon.
    Typo,
    /// A known literal (≥ `known_ppm`): + `known_margin`.
    Known,
    /// None of the above (an unknown literal): the base margin.
    Plain,
}

impl MarginRule {
    /// Wire name of this margin rule.
    pub fn as_str(self) -> &'static str {
        match self {
            MarginRule::Name => "name",
            MarginRule::NameBlocked => "name_blocked",
            MarginRule::Punct => "punct",
            MarginRule::NoLexicon => "no_lexicon",
            MarginRule::AccentBonus => "accent_bonus",
            MarginRule::Accent => "accent",
            MarginRule::ContextWord => "context_word",
            MarginRule::Oov => "oov",
            MarginRule::Misspelling => "misspelling",
            MarginRule::Typo => "typo",
            MarginRule::Known => "known",
            MarginRule::Plain => "plain",
        }
    }
}

/// The margin `cand` must beat the literal by (`None`: never replace the literal with it).
/// Gated per candidate, so a cheap fix (dont → don't, intro → într-o) is not blocked by a
/// likelier but riskier rival (wont: want / went / won't). `Engine._required_margin`.
pub fn required_margin<S: AsRef<str>>(
    base: f64,
    context: &str,
    lit: &Candidate,
    cand: &Candidate,
    languages: &[S],
    language: &str,
    p: &Params,
    lex: &Lexicons,
) -> Option<f64> {
    margin_rule(base, context, lit, cand, languages, language, p, lex).0
}

/// [`required_margin`] and the rule that set it.
pub fn margin_rule<S: AsRef<str>>(
    base: f64,
    context: &str,
    lit: &Candidate,
    cand: &Candidate,
    languages: &[S],
    language: &str,
    p: &Params,
    lex: &Lexicons,
) -> (Option<f64>, MarginRule) {
    let punct_only = lower(&strip_apostrophes(&lit.text)) == lower(&strip_apostrophes(&cand.text));
    let has_letters = context.chars().any(is_letter);
    let name = !punct_only
        && lit.text.chars().next().is_some_and(is_upper)
        && has_letters
        && !sentence_start(context)
        && language != "de";
    let need = base;
    if name {
        // a capitalised mid-sentence word is likely a name: never replace an unknown one; a
        // known one needs more
        if lex.has_any(languages) && lex.ppm(&lit.text, languages) < crate::align::py_max(p.known_ppm, p.name_ppm) {
            return (None, MarginRule::NameBlocked);
        }
        return (Some(need + p.name_margin), MarginRule::Name);
    }
    let has_lex = lex.has_any(languages);
    let f_lit = if has_lex { lex.ppm(&lit.text, languages) } else { 0.0 };
    let unknown = has_lex && f_lit < p.known_ppm;
    let ctx_word = unknown && context_word(context, &lit.text);
    // no word of the selection or the text: corrected unless the literal clearly wins (a wanted
    // unknown word costs a tap on the left slot); the cheaper fixes below never need more
    let oov = (unknown && !ctx_word && p.oov_margin < OOV_MARGIN_OFF)
        .then_some(p.oov_margin + if has_letters { 0.0 } else { p.no_context_margin });
    let cheaper = |m: f64| oov.map_or(m, |o| crate::align::py_min(m, o));
    if punct_only {
        // apostrophes / hyphens only: the lexicon and casual typing drop them
        return (Some(cheaper(floor_margin(need - p.unknown_bonus))), MarginRule::Punct);
    }
    if !has_lex {
        return (Some(need), MarginRule::NoLexicon);
    }
    if ctx_word {
        // a word of the text the lexicon lacks (a name, a rare word typed before): known
        return (Some(need + p.known_margin), MarginRule::ContextWord);
    }
    let f_c = lex.ppm(&cand.text, languages);
    if fold(&strip_apostrophes(&lit.text)) == fold(&strip_apostrophes(&cand.text)) {
        // accents (and punctuation) only: the frequency ratio is the evidence
        if f_c >= p.accent_dominance * crate::align::py_max(f_lit, p.known_ppm) {
            return (Some(cheaper(floor_margin(need - p.unknown_bonus))), MarginRule::AccentBonus);
        }
        return (Some(cheaper(need)), MarginRule::Accent);
    }
    if let Some(o) = oov {
        return (Some(o), MarginRule::Oov);
    }
    if f_lit < p.rare_ppm && f_c >= p.dominance * crate::align::py_max(f_lit, p.known_ppm) {
        // unknown or rare spelling of a much more frequent word (wierd, seperate)
        let need = floor_margin(need - p.unknown_bonus);
        if p.typo_dominance > 0.0
            && f_c >= p.typo_dominance * crate::align::py_max(f_lit, p.known_ppm)
            && p.oov_margin < OOV_MARGIN_OFF
        {
            // so much rarer than the target that it is a typo the subtitle lexicons kept (probly,
            // teh, jsut: 10^4-10^5 x; rare real words next to a frequent one are 20-150 x): like
            // a word in no lexicon
            let o = p.oov_margin + if has_letters { 0.0 } else { p.no_context_margin };
            return (Some(crate::align::py_min(need, o)), MarginRule::Typo);
        }
        return (Some(need), MarginRule::Misspelling);
    }
    if f_lit >= p.known_ppm {
        return (Some(need + p.known_margin), MarginRule::Known); // a real word (meat vs meet)
    }
    (Some(need), MarginRule::Plain)
}

/// Why a candidate cannot be the correction before any margin applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcGate {
    /// The literal itself, or only a case variant of it.
    Literal,
    /// `lm < autocorrect_min_lm`.
    MinLm,
    /// Implausible length (`plausible_correction`).
    Length,
    /// It drops a long-pressed accent (`keeps_deliberate_accents`).
    Accent,
    /// The literal is an unknown capitalised mid-sentence word (a name).
    Name,
}

impl AcGate {
    /// Wire name of this exclusion gate.
    pub fn as_str(self) -> &'static str {
        match self {
            AcGate::Literal => "literal",
            AcGate::MinLm => "min_lm",
            AcGate::Length => "length",
            AcGate::Accent => "accent",
            AcGate::Name => "name",
        }
    }
}

/// One candidate of an autocorrect decision, explained (the local engine's `explain`).
#[derive(Clone, Debug, PartialEq)]
pub struct AcExplain {
    /// Evaluated candidate.
    pub cand: Candidate,
    /// `ac_total(cand) - ac_total(literal)`.
    pub margin: f64,
    /// The required margin (`None` when gated).
    pub need: Option<f64>,
    /// Margin rule applied, when not statically gated.
    pub rule: Option<MarginRule>,
    /// Exclusion gate hit, if any.
    pub gate: Option<AcGate>,
}

/// The base required margin of a decision in `context`.
pub fn base_margin(context: &str, p: &Params) -> f64 {
    p.autocorrect_margin + if context.chars().any(is_letter) { 0.0 } else { p.no_context_margin }
}

// The gate that excludes `c` before any margin, as in [`autocorrect`] (`None`: it qualifies).
fn static_gate(taps: &[Tap], p: &Params, lit: &Candidate, lit_lower: &str, c: &Candidate) -> Option<AcGate> {
    if c.text == lit.text || lower(&c.text) == lit_lower {
        Some(AcGate::Literal)
    } else if c.lm < p.autocorrect_min_lm {
        Some(AcGate::MinLm)
    } else if !plausible_correction(&lit.text, &c.text) {
        Some(AcGate::Length)
    } else if !keeps_deliberate_accents(taps, &c.text) {
        Some(AcGate::Accent)
    } else {
        None
    }
}

/// Every candidate of an autocorrect decision with its margin, required margin, rule and gate
/// (what [`autocorrect`] computes, for the local engine's `explain` and the eval's analysis).
pub fn explain_autocorrect<S: AsRef<str>>(
    context: &str,
    taps: &[Tap],
    p: &Params,
    lit: &Candidate,
    cands: &[Candidate],
    languages: &[S],
    language: &str,
    lex: &Lexicons,
) -> Vec<AcExplain> {
    let base = base_margin(context, p);
    let lit_lower = lower(&lit.text);
    cands
        .iter()
        .map(|c| {
            let margin = c.ac_total() - lit.ac_total();
            let mut gate = static_gate(taps, p, lit, &lit_lower, c);
            let (mut need, mut rule) = (None, None);
            if gate.is_none() {
                let (n, r) = margin_rule(base, context, lit, c, languages, language, p, lex);
                (need, rule) = (n, Some(r));
                if n.is_none() {
                    gate = Some(AcGate::Name);
                }
            }
            AcExplain { cand: c.clone(), margin, need, rule, gate }
        })
        .collect()
}

/// Autocorrect decision rule over the shown suggestions: every qualifying
/// candidate gets its own required margin (lexicon gates of `languages`; `language` is the
/// detected language) and the one with the largest surplus `ac_total(c) - ac_total(lit) -
/// required(c)` wins when that surplus is >= 0. `Engine._autocorrect`.
pub fn autocorrect<S: AsRef<str>>(
    context: &str,
    taps: &[Tap],
    p: &Params,
    lit: &Candidate,
    shown: &[Candidate],
    languages: &[S],
    language: &str,
    lex: &Lexicons,
) -> Option<Autocorrect> {
    let base = base_margin(context, p);
    let lit_lower = lower(&lit.text);
    let mut best: Option<&Candidate> = None;
    let (mut best_surplus, mut best_margin) = (NEG_INF, NEG_INF);
    let mut surpluses: Vec<f64> = Vec::new();
    for c in shown {
        if static_gate(taps, p, lit, &lit_lower, c).is_some() {
            continue;
        }
        let Some(need) = required_margin(base, context, lit, c, languages, language, p, lex) else {
            continue;
        };
        let margin = c.ac_total() - lit.ac_total();
        let surplus = margin - need;
        surpluses.push(surplus);
        if surplus > best_surplus {
            best = Some(c);
            best_surplus = surplus;
            best_margin = margin;
        }
    }
    let best = best?;
    if best_surplus < 0.0 {
        return None;
    }
    // ambiguity guard (off by default): the winner must clear the runner-up by `runner_up`
    surpluses.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    if surpluses.len() > 1 && surpluses[0] - surpluses[1] < p.runner_up {
        return None;
    }
    Some(Autocorrect { text: best.text.clone(), margin: best_margin })
}

/// The decision part of a prediction.
#[derive(Clone, Debug, PartialEq)]
pub struct Prediction {
    /// Active prediction mode (`words` or `chunks`).
    pub mode: Mode,
    /// Detected language code.
    pub language: String,
    /// Suggestions shown (at most `n`, deduplicated, weak endings dropped).
    pub shown: Vec<Candidate>,
    /// Forced literal interpretation of the taps, if scored.
    pub literal: Option<Candidate>,
    /// Autocorrect decision, if triggered.
    pub autocorrect: Option<Autocorrect>,
}

/// The case shape of a word: `MUCH` (at least 2 upper-case chars, nothing lower-case), `Much`
/// / `McDonald` (an upper-case first char), or `much` / `iPhone`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaseShape {
    /// Two or more uppercase characters and no lowercase ones.
    Upper,
    /// Uppercase leading character.
    Title,
    /// Lowercase leading character.
    Lower,
}

/// Classifies the casing shape of `w`.
pub fn case_shape(w: &str) -> CaseShape {
    if w.chars().filter(|&c| is_upper(c)).count() >= 2 && w.to_uppercase() == w {
        return CaseShape::Upper;
    }
    if w.chars().next().is_some_and(is_upper) { CaseShape::Title } else { CaseShape::Lower }
}

/// A word of a selected language's lexicon (`>= known_ppm`). The lexicons split words at
/// apostrophes (didn't -> didn + t; hyphenated words are whole), so a word with apostrophes
/// also counts when every part does (one trailing apostrophe allowed: students', goin'; not
/// please'').
pub fn lexicon_word<S: AsRef<str>>(lex: &Lexicons, word: &str, languages: &[S], known_ppm: f64) -> bool {
    const SEP: [char; 2] = ['\'', '’'];
    if lex.ppm(word, languages) >= known_ppm {
        return true;
    }
    if !word.contains(SEP) {
        return false;
    }
    let mut parts: Vec<&str> = word.split(SEP).collect();
    if parts.last() == Some(&"") {
        parts.pop();
    }
    !parts.is_empty() && parts.iter().all(|x| !x.is_empty() && lex.ppm(x, languages) >= known_ppm)
}

/// The suggestions (`Engine._shown`): the best `n` candidates (sorted by total) without the
/// strip junk. In words mode, a suggestion other than the literal is dropped when
/// * its word ending is weak (`P(boundary) < min_end_prob`): LM babble ("Multimed");
/// * it is a case variant of a better suggestion (Much after much) whose case is not justified:
///   Title case at a sentence start, or the literal's own case shape;
/// * it is not a word of any selected language's lexicon and scores more than `junk_margin`
///   below the best suggestion ("Thank you so mich" -> muchfor).
pub fn shown_suggestions<S: AsRef<str>>(
    context: &str,
    mode: Mode,
    lit_text: Option<&str>,
    candidates: &[Candidate],
    n: usize,
    languages: &[S],
    p: &Params,
    lex: &Lexicons,
) -> Vec<Candidate> {
    let words = mode == Mode::Words;
    let min_end = if p.min_end_prob > 0.0 { p.min_end_prob.ln() } else { NEG_INF };
    let lex_ok = words && lex.has_any(languages);
    let lit_shape = lit_text.filter(|t| !t.is_empty()).map(case_shape);
    let at_start = sentence_start(context);
    let mut shown: Vec<Candidate> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut lowered: HashSet<String> = HashSet::new();
    for c in candidates {
        if seen.contains(c.text.as_str()) {
            continue;
        }
        if words && Some(c.text.as_str()) != lit_text {
            if c.end < min_end {
                continue;
            }
            if lowered.contains(&lower(&c.text)) {
                let shape = case_shape(&c.text);
                if Some(shape) != lit_shape && !(at_start && shape == CaseShape::Title) {
                    continue;
                }
            }
            if lex_ok
                && !shown.is_empty()
                && c.total() < shown[0].total() - p.junk_margin
                && !lexicon_word(lex, &c.text, languages, p.known_ppm)
            {
                continue;
            }
        }
        seen.insert(&c.text);
        lowered.insert(lower(&c.text));
        shown.push(c.clone());
        if shown.len() >= n {
            break;
        }
    }
    shown
}

/// The candidates that may autocorrect: the `n` shown, or the best `autocorrect_depth`
/// suggestions when that is more (the strip shows the target in its centre).
pub fn autocorrect_candidates<S: AsRef<str>>(
    context: &str,
    mode: Mode,
    lit: &Candidate,
    candidates: &[Candidate],
    n: usize,
    languages: &[S],
    p: &Params,
    lex: &Lexicons,
    shown: &[Candidate],
) -> Vec<Candidate> {
    let depth = p.autocorrect_depth;
    if depth <= n {
        return shown.to_vec();
    }
    shown_suggestions(context, mode, Some(&lit.text), candidates, depth, languages, p, lex)
}

/// Language selection, mode, suggestion filter and autocorrect for a request whose search
/// produced `candidates` (best first) and `literal`. Mirrors `Engine.predict` around the
/// model search: `context` is NFC-normalised here; `requested` is the request's `languages`.
pub fn finish<S: AsRef<str>>(
    context: &str,
    taps: &[Tap],
    n: usize,
    p: &Params,
    requested: &[S],
    lex: &Lexicons,
    candidates: &[Candidate],
    literal: Option<&Candidate>,
) -> Result<Prediction, String> {
    let context: String = context.nfc().collect();
    let mut req_langs: Vec<&str> = Vec::new();
    for l in requested {
        if !req_langs.contains(&l.as_ref()) {
            req_langs.push(l.as_ref());
        }
    }
    let languages = lex.resolve(&req_langs)?;
    let typed: String = taps.iter().map(Tap::argmax).collect();
    let language = lex.detect(&context, &languages, &typed);
    let mode = detect_mode(&context, !taps.is_empty());
    let lit_text = literal.map(|l| l.text.as_str());
    let shown = shown_suggestions(&context, mode, lit_text, candidates, n, &languages, p, lex);
    let mut ac = None;
    if let Some(lit) = literal
        && lit.lm > NEG_INF
        && !shown.is_empty()
        && taps.len() >= 2
    {
        let gate: Vec<String> = if req_langs.is_empty() { vec![language.clone()] } else { languages.clone() };
        let eligible = autocorrect_candidates(&context, mode, lit, candidates, n, &languages, p, lex, &shown);
        ac = autocorrect(&context, taps, p, lit, &eligible, &gate, &language, lex);
    }
    Ok(Prediction { mode, language, shown, literal: literal.cloned(), autocorrect: ac })
}
