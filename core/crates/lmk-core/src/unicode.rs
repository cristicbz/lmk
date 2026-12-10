//! Character classes matching Python's Unicode semantics.
//!
//! | here | Python |
//! |---|---|
//! | [`is_letter`] | `str.isalpha` (general category L*) |
//! | [`is_space`] | `str.isspace` (White_Space plus U+001C..U+001F, bidi class B/S) |
//! | [`is_upper`] | `str.isupper` on one char (Uppercase property) |
//! | [`is_word_char`] | `regex` `[\p{L}\p{M}\p{N}'’\-]` (`WORD_CHAR`) |
//! | [`is_continua`] | `regex` `\p{Script=Han\|Hiragana\|…}` (`CONTINUA`) |
//! | [`fold`] / [`fold_char`] | `text.fold` |
//!
//! The Rust tables (Unicode 18) are newer than the server's (Python 3.12: Unicode 15.0); the
//! parity test checks every code point assigned in 15.0 against a dump from Python.

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::canonical_combining_class;
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};
use unicode_script::{Script, UnicodeScript};

/// General category L* (Python `str.isalpha`).
#[inline]
pub fn is_letter(c: char) -> bool {
    c.general_category_group() == GeneralCategoryGroup::Letter
}

/// General category M*.
#[inline]
pub fn is_mark(c: char) -> bool {
    c.general_category_group() == GeneralCategoryGroup::Mark
}

/// General category N*.
#[inline]
pub fn is_number(c: char) -> bool {
    c.general_category_group() == GeneralCategoryGroup::Number
}

/// Python `str.isspace` for one char.
#[inline]
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python `str.isupper` for one char.
#[inline]
pub fn is_upper(c: char) -> bool {
    c.is_uppercase()
}

/// Word characters: letters, marks, digits, apostrophes, hyphen.
#[inline]
pub fn is_word_char(c: char) -> bool {
    c == '\'' || c == '’' || c == '-' || {
        let g = c.general_category_group();
        g == GeneralCategoryGroup::Letter || g == GeneralCategoryGroup::Mark || g == GeneralCategoryGroup::Number
    }
}

/// Continua scripts written without spaces between words.
#[inline]
pub fn is_continua(c: char) -> bool {
    if c.is_ascii() {
        return false;
    }
    matches!(
        c.script(),
        Script::Han
            | Script::Hiragana
            | Script::Katakana
            | Script::Thai
            | Script::Lao
            | Script::Khmer
            | Script::Myanmar
            | Script::Tibetan
    )
}

/// A char that may appear inside a predicted word: `WORD_CHAR` and not `CONTINUA`.
#[inline]
pub fn is_word_body(c: char) -> bool {
    is_word_char(c) && !is_continua(c)
}

/// Python `str.lower()` (full case mapping, final-sigma rule).
pub fn lower(s: &str) -> String {
    s.to_lowercase()
}

/// Python `c.lower()` for one char (may be several chars: `İ` → `i̇`).
pub fn lower_char(c: char) -> String {
    c.to_lowercase().collect()
}

/// Lower-cased chars equal (Python `a.lower() == b.lower()` on single chars).
#[inline]
pub fn eq_lower(a: char, b: char) -> bool {
    a == b || a.to_lowercase().eq(b.to_lowercase())
}

/// `c != c.lower()` (the char changes when lower-cased).
#[inline]
pub fn has_lower_mapping(c: char) -> bool {
    !c.to_lowercase().eq(std::iter::once(c))
}

// Extra single-char folds required by the protocol (after lower-casing), plus the curly
// apostrophe so a typed ASCII apostrophe matches `’`.
#[inline]
fn fold_map(c: char) -> char {
    match c {
        'ł' => 'l',
        'ø' | 'œ' => 'o',
        'đ' => 'd',
        'ı' => 'i',
        'ß' => 's',
        'æ' => 'a',
        '’' => '\'',
        c => c,
    }
}

fn fold_lowered(lowered: &str) -> String {
    lowered.nfd().filter(|&ch| canonical_combining_class(ch) == 0 && !is_mark(ch)).map(fold_map).collect()
}

/// `text.fold`: lower-case, NFD, drop combining marks, then the protocol's extra folds.
pub fn fold(s: &str) -> String {
    fold_lowered(&lower(s))
}

/// [`fold`] of one char.
pub fn fold_char(c: char) -> String {
    if c.is_ascii() {
        return c.to_ascii_lowercase().to_string();
    }
    fold_lowered(&lower_char(c))
}

/// True when folding `c` only changes its case (`e`, `E`, `'`; not `é`, `ł`, `’`).
pub fn is_unaccented(c: char) -> bool {
    if c.is_ascii() {
        return true;
    }
    fold_char(c) == lower_char(c)
}
