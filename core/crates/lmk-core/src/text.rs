//! Shared text segmentation and UTF-8 / truncation helpers. Indices are in chars (Unicode scalar
//! values), not bytes.

use crate::align::is_word_punct;
use crate::unicode::{is_continua, is_space, is_word_char, lower};

/// Prediction mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// One whole word up to the next word boundary.
    Words,
    /// Short continuations for scripts without spaces.
    Chunks,
}

impl Mode {
    /// Canonical wire string (`"words"` or `"chunks"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Words => "words",
            Self::Chunks => "chunks",
        }
    }
}

/// The last `n` chars of `s` (Python `s[-n:]`).
pub fn last_chars(s: &str, n: usize) -> &str {
    match s.char_indices().rev().nth(n.saturating_sub(1)) {
        Some((i, _)) if n > 0 => &s[i..],
        _ if n == 0 => "",
        _ => s,
    }
}

/// `chunks` when there are no taps and the last letter/mark/digit of the context (looking
/// past whitespace, punctuation and symbols, within the last 64 chars) is `CONTINUA`.
pub fn detect_mode(context: &str, has_taps: bool) -> Mode {
    if has_taps {
        return Mode::Words;
    }
    for ch in last_chars(context, 64).chars().rev() {
        let cont = is_continua(ch);
        if is_word_char(ch) || cont {
            return if cont { Mode::Chunks } else { Mode::Words };
        }
    }
    Mode::Words
}

/// Decodes `data` as UTF-8 allowing an incomplete final sequence: `(complete chars, pending
/// bytes)`, or `None` when `data` is invalid.
pub fn utf8_split(data: &[u8]) -> Option<(String, Vec<u8>)> {
    match std::str::from_utf8(data) {
        Ok(s) => Some((s.to_owned(), Vec::new())),
        Err(e) if e.error_len().is_none() => {
            let head = std::str::from_utf8(&data[..e.valid_up_to()]).ok()?;
            Some((head.to_owned(), data[e.valid_up_to()..].to_vec()))
        }
        Err(_) => None,
    }
}

/// Drops up to 3 leading UTF-8 continuation bytes.
pub fn strip_continuation(data: &[u8]) -> &[u8] {
    let n = data.iter().take(3).take_while(|&&b| (0x80..0xC0).contains(&b)).count();
    &data[n..]
}

/// The first complete char of `data`; `None` when it starts with an incomplete or invalid
/// sequence.
pub fn first_char(data: &[u8]) -> Option<char> {
    let &b0 = data.first()?;
    let n = match b0 {
        0x00..=0x7F => return Some(b0 as char),
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return None,
    };
    if data.len() < n {
        return None;
    }
    std::str::from_utf8(&data[..n]).ok()?.chars().next()
}

/// Char index where the kept context starts, stable while text is appended: the cut moves in
/// multiples of `step` chars, then advances past the next whitespace run (when one starts
/// within `snap_window` chars) so the kept text starts at a word.
pub fn truncation_start(text: &str, max_chars: usize, step: usize, snap_window: usize) -> usize {
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();
    if len <= max_chars {
        return 0;
    }
    let cut = ((len - max_chars) / step + 1) * step;
    let limit = len.min(cut + snap_window);
    let mut i = cut;
    while i < limit && !is_space(chars[i]) {
        i += 1;
    }
    if i >= limit {
        return cut;
    }
    while i < len && is_space(chars[i]) {
        i += 1;
    }
    i
}

const RO_MARKERS: &[char] = &['ă', 'Ă', 'ț', 'Ț', 'ș', 'Ș', 'ţ', 'Ţ'];

/// The recent context (last 400 chars) contains a Romanian-only letter.
pub fn ro_hint(context: &str) -> bool {
    last_chars(context, 400).chars().any(|c| RO_MARKERS.contains(&c))
}

/// Comma-below spelling: `ţ→ț` always; `ş→ș` when the word or the context is Romanian.
pub fn canonical_ro(word: &str, ro: bool) -> String {
    let st = ro || word.chars().any(|c| RO_MARKERS.contains(&c));
    word.chars()
        .map(|c| match c {
            'ţ' => 'ț',
            'Ţ' => 'Ț',
            'ş' if st => 'ș',
            'Ş' if st => 'Ș',
            c => c,
        })
        .collect()
}

/// Autocorrect only replaces a word with one of similar length: at most one dropped tap and
/// two missed letters, and never a one-letter word for a longer literal.
pub fn plausible_correction(literal: &str, target: &str) -> bool {
    let (n, m) = (literal.chars().count(), target.chars().count());
    if m < 2 && 2 <= n {
        return false;
    }
    n <= m + 1 && m <= n + 2
}

/// A word typed now starts a sentence: empty context, or the last non-space char (looking
/// past closing quotes/brackets) ends a sentence or a line.
pub fn sentence_start(context: &str) -> bool {
    for ch in context.chars().rev() {
        if ch == '\n' {
            return true;
        }
        if is_space(ch) || "\"'”’»)]".contains(ch) {
            continue;
        }
        return ".!?…\n".contains(ch);
    }
    true
}

/// `word` is a word of `context`: a maximal WORD_CHAR run without its leading and trailing
/// apostrophes / hyphens, compared lower-cased (names and rare words the user typed: the
/// device search's side lexicon). Python `text.context_word`.
pub fn context_word(context: &str, word: &str) -> bool {
    let target = lower(word);
    if target.is_empty() {
        return false;
    }
    let hit = |run: &str| lower(run.trim_matches(is_word_punct)) == target;
    let mut start: Option<usize> = None;
    for (i, c) in context.char_indices() {
        if is_word_char(c) {
            start.get_or_insert(i);
        } else if let Some(s) = start.take()
            && hit(&context[s..i])
        {
            return true;
        }
    }
    start.is_some_and(|s| hit(&context[s..]))
}
