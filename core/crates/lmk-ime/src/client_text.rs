//! Client-side text model: UAX #29 grapheme
//! boundaries, word boundaries, auto-capitalisation, English fixed capitals, and UTF-8 <-> UTF-16
//! index conversion helpers for Android `InputConnection`.

use unicode_segmentation::UnicodeSegmentation;

use crate::protocol::AutoCapMode;

// Emoji presentation marks (VS15/VS16 and combining enclosing keycap) that match `\p{M}`
// in `WORD_CHAR` but belong to the preceding emoji, never to a word.
#[inline]
pub(crate) fn is_emoji_mark(c: char) -> bool {
    matches!(c, '\u{FE0E}' | '\u{FE0F}' | '\u{20E3}')
}

// Word-internal punctuation that never starts a word (stripped from the front of the current word).
#[inline]
pub(crate) fn is_leading_word_punct(c: char) -> bool {
    matches!(c, '\'' | '’' | '-')
}

// Client `isWordChar`: `WORD_CHAR`, not `CONTINUA`, and not an emoji presentation mark.
#[inline]
pub(crate) fn is_word_char(c: char) -> bool {
    lmk_core::unicode::is_word_body(c) && !is_emoji_mark(c)
}

// Whitespace matching JS `/\s/u`.
#[inline]
pub(crate) fn is_space(c: char) -> bool {
    c.is_whitespace() || c == '\u{FEFF}'
}

// ---------------------------------------------------------------------------
// UTF-8 <-> UTF-16 index helpers
// ---------------------------------------------------------------------------

// Length of `s` in UTF-16 code units.
#[inline]
pub(crate) fn utf16_len(s: &str) -> usize {
    s.encode_utf16().count()
}

// Converts a UTF-8 byte index in `s` (clamped to char boundary) to UTF-16 code units.
pub(crate) fn byte_to_utf16(s: &str, byte_idx: usize) -> usize {
    let idx = clamp_byte_boundary(s, byte_idx);
    s[..idx].encode_utf16().count()
}

// Clamps a byte index into `[0, s.len()]` and snaps back to a valid UTF-8 char boundary.
pub(crate) fn clamp_byte_boundary(s: &str, byte_idx: usize) -> usize {
    let mut i = byte_idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

// ---------------------------------------------------------------------------
// Code point helpers (UTF-8 byte offsets)
// ---------------------------------------------------------------------------

// Start byte index of the code point that ends at `byte_idx`.
pub(crate) fn prev_cp(s: &str, byte_idx: usize) -> usize {
    let i = clamp_byte_boundary(s, byte_idx);
    if i == 0 {
        return 0;
    }
    s[..i].char_indices().next_back().map_or(0, |(idx, _)| idx)
}

// End byte index of the code point that starts at `byte_idx`.
pub(crate) fn next_cp(s: &str, byte_idx: usize) -> usize {
    let i = clamp_byte_boundary(s, byte_idx);
    if i >= s.len() {
        return s.len();
    }
    s[i..].chars().next().map_or(s.len(), |c| i + c.len_utf8())
}

// The code point immediately before `byte_idx`, if any.
pub(crate) fn cp_before(s: &str, byte_idx: usize) -> Option<char> {
    let i = clamp_byte_boundary(s, byte_idx);
    s[..i].chars().next_back()
}

// ---------------------------------------------------------------------------
// Word & caret splitting
// ---------------------------------------------------------------------------

// Start byte index of the current word ending at `caret` (leading apostrophes / hyphens stripped).
pub(crate) fn word_start(text: &str, caret: usize) -> usize {
    let caret = clamp_byte_boundary(text, caret);
    let mut i = caret;
    while i > 0 {
        let p = prev_cp(text, i);
        let ch = text[p..i].chars().next().expect("non-empty UTF-8 char slice");
        if !is_word_char(ch) {
            break;
        }
        i = p;
    }
    while i < caret {
        let ch = text[i..caret].chars().next().expect("non-empty UTF-8 char slice");
        if !is_leading_word_punct(ch) {
            break;
        }
        i += ch.len_utf8();
    }
    i
}

// End byte index of the word containing `caret` (extends over word chars after `caret`).
pub(crate) fn word_end(text: &str, caret: usize) -> usize {
    let mut i = clamp_byte_boundary(text, caret);
    while i < text.len() {
        let ch = text[i..].chars().next().expect("non-empty UTF-8 tail");
        if !is_word_char(ch) {
            break;
        }
        i += ch.len_utf8();
    }
    i
}

// ---------------------------------------------------------------------------
// Fixed capitals & auto-capitalisation
// ---------------------------------------------------------------------------

/// English `"i"` and its contractions (`i'm`, `i'll`, `i'd`, `i've`, straight or curly apostrophe)
/// become capitalised wherever they stand.
pub fn fixed_capital(word: &str, language: Option<&str>) -> Option<String> {
    if language != Some("en") {
        return None;
    }
    let rest = word.strip_prefix('i')?;
    if rest.is_empty() {
        return Some("I".to_string());
    }
    let mut chars = rest.chars();
    let apos = chars.next()?;
    if apos != '\'' && apos != '’' {
        return None;
    }
    let tail = chars.as_str();
    if matches!(tail, "m" | "ll" | "d" | "ve") { Some(format!("I{rest}")) } else { None }
}

// Auto-capitalise at text start, after newline, and after `. `, `! `, `? `, `… ` (one or more spaces).
pub(crate) fn auto_cap_at(text: &str, caret: usize) -> bool {
    let mut i = clamp_byte_boundary(text, caret);
    let mut saw_space = false;
    while i > 0 {
        let p = prev_cp(text, i);
        let ch = text[p..i].chars().next().expect("non-empty UTF-8 slice before caret");
        if matches!(ch, ' ' | '\u{00a0}' | '\t') {
            i = p;
            saw_space = true;
        } else {
            break;
        }
    }
    if i == 0 {
        return true;
    }
    let c = cp_before(text, i).expect("i > 0 guarantees a preceding code point");
    if c == '\n' {
        return true;
    }
    saw_space && matches!(c, '.' | '!' | '?' | '…')
}

// Evaluates auto-capitalisation according to Android `EditorFlags.auto_cap`.
pub(crate) fn auto_cap_for_mode(text: &str, caret: usize, mode: AutoCapMode) -> bool {
    let caret = clamp_byte_boundary(text, caret);
    match mode {
        AutoCapMode::None => false,
        AutoCapMode::Characters => true,
        AutoCapMode::Words => word_start(text, caret) == caret,
        AutoCapMode::Sentences => auto_cap_at(text, caret),
    }
}

// ---------------------------------------------------------------------------
// Extended grapheme clusters (UAX #29) & word/line boundaries
// ---------------------------------------------------------------------------

// Byte index of the extended grapheme cluster boundary before `byte_idx`.
pub(crate) fn prev_grapheme(s: &str, byte_idx: usize) -> usize {
    let i = clamp_byte_boundary(s, byte_idx);
    if i == 0 {
        return 0;
    }
    // Scan from a safe ASCII whitespace anchor at least 64 bytes before `i` so very large
    // buffers stay O(1) while preserving regional-indicator flag pair parity.
    let mut from = clamp_byte_boundary(s, i.saturating_sub(64));
    while from > 0 {
        let p = prev_cp(s, from);
        let ch = s[p..from].chars().next().expect("non-empty UTF-8 char slice");
        if ch.is_ascii_whitespace() {
            break;
        }
        from = p;
    }
    let mut last = 0usize;
    for (idx, _) in s[from..i].grapheme_indices(true) {
        last = idx;
    }
    from + last
}

// Byte index of the extended grapheme cluster boundary after `byte_idx`.
pub(crate) fn next_grapheme(s: &str, byte_idx: usize) -> usize {
    let i = clamp_byte_boundary(s, byte_idx);
    if i >= s.len() {
        return s.len();
    }
    // Anchor at a safe whitespace boundary before `i` so regional-indicator pairs stay accurate.
    let mut from = i;
    while from > 0 {
        let p = prev_cp(s, from);
        let ch = s[p..from].chars().next().expect("non-empty UTF-8 char slice");
        if ch.is_ascii_whitespace() {
            break;
        }
        from = p;
    }
    for (idx, g) in s[from..].grapheme_indices(true) {
        let start = from + idx;
        let end = start + g.len();
        if end > i {
            return end;
        }
    }
    next_cp(s, i)
}

// Ctrl+Backspace / Ctrl+Left target: skip whitespace, then a word or a run of symbols.
pub(crate) fn prev_word_boundary(s: &str, byte_idx: usize) -> usize {
    let mut j = clamp_byte_boundary(s, byte_idx);
    while j > 0 && cp_before(s, j).is_some_and(is_space) {
        j = prev_cp(s, j);
    }
    if j == 0 {
        return 0;
    }
    let word = cp_before(s, j).is_some_and(is_word_char);
    while j > 0 {
        let c = cp_before(s, j).expect("j > 0 guarantees a preceding code point");
        if is_space(c) || is_word_char(c) != word {
            break;
        }
        j = prev_cp(s, j);
    }
    j
}

// Upper-case one char without changing its code-point length (`ß -> ẞ`, keep chars that expand).
pub(crate) fn upper_char(ch: char) -> char {
    if ch == 'ß' {
        return 'ẞ';
    }
    let mut up = ch.to_uppercase();
    match (up.next(), up.next()) {
        (Some(c), None) => c,
        _ => ch,
    }
}

// Upper-case a single-code-point string via `upper_char` (multi-char strings returned unchanged).
pub(crate) fn upper_str(s: &str) -> String {
    let mut it = s.chars();
    match (it.next(), it.next()) {
        (Some(c), None) => upper_char(c).to_string(),
        _ => s.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::AutoCapMode;

    #[test]
    fn word_chars_and_continua() {
        for c in ['a', 'é', 'ß', '7', '\'', '’', '\u{0301}', '-'] {
            assert!(is_word_char(c), "expected {c:?} to be word char");
        }
        for c in [' ', ',', '.', '/', '–', '中', 'ひ', 'カ', 'ก'] {
            assert!(!is_word_char(c), "expected {c:?} not to be word char");
        }
        let s = "Am fost într-o";
        assert_eq!(&s[word_start(s, s.len())..], "într-o");
        let s2 = "a -b";
        assert_eq!(&s2[word_start(s2, s2.len())..], "b");
    }

    #[test]
    fn word_start_and_end_cases() {
        for c in ['a', 'é', 'ß', '7', '\'', '’', '\u{0301}', '-'] {
            assert!(is_word_char(c), "expected {c:?} to be word char");
        }
        for c in [' ', ',', '.', '/', '–', '中', 'ひ', 'カ', 'ก'] {
            assert!(!is_word_char(c), "expected {c:?} not to be word char");
        }
        let s = "Am fost într-o";
        assert_eq!(&s[word_start(s, s.len())..], "într-o");
        let s2 = "a -b";
        assert_eq!(&s2[word_start(s2, s2.len())..], "b");

        let cup = "I would like a cup of te";
        assert_eq!(word_start(cup, cup.len()), 22);
        assert_eq!(&cup[22..], "te");
        assert_eq!(word_start("Hello,", 6), 6);
        assert_eq!(word_start("", 0), 0);
        assert_eq!(word_start("don't", 5), 0);
        let cafe = "café";
        assert_eq!(word_start(cafe, cafe.len()), 0);
    }

    #[test]
    fn leading_apostrophes_stripped_into_context() {
        let s = "say 'hel";
        assert_eq!(word_start(s, s.len()), 5);
        assert_eq!(&s[5..], "hel");
        let s2 = "’’";
        assert_eq!(word_start(s2, s2.len()), s2.len());
    }

    #[test]
    fn continua_chars_end_the_word() {
        let s = "我们abc";
        let start = "我们".len();
        assert_eq!(word_start(s, s.len()), start);
        assert_eq!(&s[start..], "abc");
        assert_eq!(word_start("我们", "我们".len()), "我们".len());
    }

    #[test]
    fn text_after_caret_excluded_from_word_but_word_end_extends() {
        let t = "hello world";
        assert_eq!(word_start(t, 3), 0);
        assert_eq!(&t[..3], "hel");
        assert_eq!(word_end(t, 3), 5);
        assert_eq!(word_end(t, 5), 5);
    }

    #[test]
    fn astral_chars_and_utf16_never_split() {
        let t = "a😀b";
        assert_eq!(utf16_len(t), 4);
        let b_pos = "a😀".len();
        assert_eq!(byte_to_utf16(t, b_pos), 3);
        assert_eq!(prev_grapheme(t, b_pos), 1);
        assert_eq!(next_grapheme(t, 1), b_pos);

        let f = "x🇪🇺";
        assert_eq!(prev_grapheme(f, f.len()), 1);
    }

    #[test]
    fn auto_capitalisation_cases() {
        let cases = [
            ("", true),
            ("Hello. ", true),
            ("Hello! ", true),
            ("Why?  ", true),
            ("line\n", true),
            ("Hello.", false),
            ("Hello ", false),
            ("e.g. x", false),
            ("   ", true),
        ];
        for (text, want) in cases {
            assert_eq!(auto_cap_at(text, text.len()), want, "auto_cap_at({text:?})");
        }
        assert!(!auto_cap_for_mode("", 0, AutoCapMode::None));
        assert!(auto_cap_for_mode("abc", 3, AutoCapMode::Characters));
        assert!(auto_cap_for_mode("hello ", 6, AutoCapMode::Words));
        assert!(!auto_cap_for_mode("hello w", 7, AutoCapMode::Words));
    }

    #[test]
    fn fixed_capital_cases() {
        let cases = [
            ("i", Some("en"), Some("I")),
            ("i'm", Some("en"), Some("I'm")),
            ("i’ll", Some("en"), Some("I’ll")),
            ("i'd", Some("en"), Some("I'd")),
            ("i've", Some("en"), Some("I've")),
            ("I", Some("en"), None),
            ("it", Some("en"), None),
            ("in", Some("en"), None),
            ("i's", Some("en"), None),
            ("i", Some("ro"), None),
            ("i", Some("de"), None),
            ("i", None, None),
        ];
        for (word, lang, want) in cases {
            assert_eq!(fixed_capital(word, lang).as_deref(), want, "fixed_capital({word:?}, {lang:?})");
        }
    }

    #[test]
    fn prev_word_boundary_cases() {
        let t = "Hello, big world  ";
        assert_eq!(prev_word_boundary(t, t.len()), 11);
        assert_eq!(prev_word_boundary(t, 11), 7);
        assert_eq!(prev_word_boundary(t, 6), 5);
        assert_eq!(prev_word_boundary(t, 5), 0);
    }

    #[test]
    fn upper_char_keeps_single_char() {
        assert_eq!(upper_char('ß'), 'ẞ');
        assert_eq!(upper_char('é'), 'É');
        assert_eq!(upper_char('ŉ'), 'ŉ');
        assert_eq!(upper_char('1'), '1');
    }

    #[test]
    fn emoji_grapheme_clusters_stay_whole() {
        let clusters: [(&str, String); 9] = [
            ("family (ZWJ)", "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}\u{1F466}".into()),
            ("handshake two tones (ZWJ)", "\u{1FAF1}\u{1F3FB}\u{200D}\u{1FAF2}\u{1F3FC}".into()),
            (
                "kiss tones + VS16 (ZWJ)",
                "\u{1F469}\u{1F3FB}\u{200D}\u{2764}\u{FE0F}\u{200D}\u{1F48B}\u{200D}\u{1F468}\u{1F3FC}".into(),
            ),
            ("skin tone", "\u{1F44B}\u{1F3FD}".into()),
            ("VS16", "\u{2764}\u{FE0F}".into()),
            ("keycap", "1\u{FE0F}\u{20E3}".into()),
            ("flag (regional indicators)", "\u{1F1F7}\u{1F1F4}".into()),
            ("tag sequence flag", "\u{1F3F4}\u{E0067}\u{E0062}\u{E0065}\u{E006E}\u{E0067}\u{E007F}".into()),
            ("e + combining acute", "e\u{0301}".into()),
        ];
        for (name, g) in clusters {
            let s = format!("ab {g}");
            assert_eq!(prev_grapheme(&s, s.len()), 3, "prev_grapheme failed for {name}");
            assert_eq!(next_grapheme(&s, 3), s.len(), "next_grapheme failed for {name}");
        }

        let ro = "\u{1F1F7}\u{1F1F4}";
        let de = "\u{1F1E9}\u{1F1EA}";
        let s = format!("{ro}{de}");
        assert_eq!(prev_grapheme(&s, s.len()), ro.len());
        assert_eq!(prev_grapheme(&s, ro.len()), 0);
    }

    #[test]
    fn emoji_presentation_marks_never_start_a_current_word() {
        for c in ['\u{FE0F}', '\u{FE0E}', '\u{20E3}'] {
            assert!(!is_word_char(c));
        }
        let heart = "\u{2764}\u{FE0F}";
        let s1 = format!("I {heart}");
        assert_eq!(word_start(&s1, s1.len()), s1.len());
        let key = "1\u{FE0F}\u{20E3}";
        let s2 = format!("No {key}");
        assert_eq!(word_start(&s2, s2.len()), s2.len());
        let s3 = format!("{heart}hi");
        assert_eq!(word_start(&s3, s3.len()), heart.len());
        assert_eq!(&s3[heart.len()..], "hi");
        let cafe = "café";
        assert_eq!(word_start(cafe, cafe.len()), 0);
    }
}
