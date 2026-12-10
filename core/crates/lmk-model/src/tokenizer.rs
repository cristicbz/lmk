//! Qwen2/Qwen3 byte-level BPE tokenizer, reproducing HF `tokenizers` exactly (fixture-tested
//! on the eval corpus, every lexicon word in 4 forms and random Unicode).
//!
//! Pipeline (as `tokenizer.json` of Qwen3-ASR specifies):
//! 1. **added tokens** are split out of the raw text first (leftmost-longest match). With
//!    `match_special = false` (the server's `encode_special_tokens = True`), *special* added
//!    tokens such as `<|endoftext|>` typed by the user are plain text; non-special ones (`<think>`,
//!    `<asr_text>` …) are still matched, as in HF.
//! 2. **NFC** normalisation of each remaining segment.
//! 3. **pre-tokenizer**: the Qwen2 split regex
//!    `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
//!    hand-implemented (leftmost-first alternation incl. its backtracking), with character
//!    classes probed from HF's Oniguruma (`tokenizer_tables.rs`).
//! 4. **byte-level BPE** per piece: bytes → byte tokens, then repeatedly merge the adjacent pair
//!    with the lowest merge rank (leftmost on ties).

use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};

use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

use crate::tokenizer_tables as tables;

/// The pre-tokenizer regex this implementation reproduces (checked against the file).
pub const QWEN2_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// FxHash-style hasher for integer keys (merge table lookups dominate BPE time).
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.write_u64(u64::from(v));
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

pub(crate) type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// Errors loading `tokenizer.bin`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenizerError {
    /// Missing or invalid tokenizer binary magic bytes.
    BadMagic,
    /// Unsupported tokenizer binary format version.
    BadVersion(u32),
    /// Buffer ended unexpectedly while decoding tokenizer tables.
    Truncated,
    /// Corrupt or inconsistent token/merge/normalizer table metadata.
    BadData(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => write!(f, "not a tokenizer.bin (bad magic)"),
            Self::BadVersion(v) => write!(f, "unsupported tokenizer.bin version {v}"),
            Self::Truncated => write!(f, "tokenizer.bin truncated"),
            Self::BadData(s) => write!(f, "tokenizer.bin: {s}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

#[derive(Clone, Debug)]
struct Added {
    id: u32,
    special: bool,
    content: Box<[u8]>,
}

/// A loaded byte-level BPE tokenizer.
#[derive(Clone, Debug)]
pub struct Tokenizer {
    tokens: Vec<Box<[u8]>>,
    byte_ids: [u32; 256],
    // (left, right) → (rank, merged id)
    merges: FxMap<u64, (u32, u32)>,
    added: Vec<Added>,
    added_first: [bool; 256],
    by_bytes: FxMap<Box<[u8]>, u32>,
    eos: u32,
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.b.len().saturating_sub(self.p)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], TokenizerError> {
        let end = self.p.checked_add(n).ok_or(TokenizerError::Truncated)?;
        let s = self.b.get(self.p..end).ok_or(TokenizerError::Truncated)?;
        self.p = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, TokenizerError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("take(4) returns exact 4-byte slice")))
    }
    fn u16(&mut self) -> Result<u16, TokenizerError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().expect("take(2) returns exact 2-byte slice")))
    }
    fn u8(&mut self) -> Result<u8, TokenizerError> {
        Ok(self.take(1)?[0])
    }
}

#[inline]
fn pair(a: u32, b: u32) -> u64 {
    (u64::from(a) << 32) | u64::from(b)
}

impl Tokenizer {
    /// Parses `tokenizer.bin` written by `tools/lmkconv` (`lmkconv.tokbin`).
    pub fn from_bytes(data: &[u8]) -> Result<Self, TokenizerError> {
        let mut r = Reader { b: data, p: 0 };
        if r.take(4)? != b"LMKT" {
            return Err(TokenizerError::BadMagic);
        }
        let version = r.u32()?;
        if version != 1 {
            return Err(TokenizerError::BadVersion(version));
        }
        let n_vocab = usize::try_from(r.u32()?).map_err(|_| TokenizerError::Truncated)?;
        let n_merges = usize::try_from(r.u32()?).map_err(|_| TokenizerError::Truncated)?;
        let n_added = usize::try_from(r.u32()?).map_err(|_| TokenizerError::Truncated)?;
        let eos = r.u32()?;
        let rlen = usize::try_from(r.u32()?).map_err(|_| TokenizerError::Truncated)?;
        let regex = r.take(rlen)?;
        if regex != QWEN2_REGEX.as_bytes() {
            return Err(TokenizerError::BadData(format!(
                "pre-tokenizer regex {:?} is not the Qwen2 one",
                String::from_utf8_lossy(regex)
            )));
        }
        let nlen = usize::try_from(r.u32()?).map_err(|_| TokenizerError::Truncated)?;
        if r.take(nlen)? != b"NFC" {
            return Err(TokenizerError::BadData("normalizer is not NFC".into()));
        }
        // Validate minimum encoded sizes before pre-allocating tables so corrupt headers cannot OOM.
        let min_vocab = n_vocab.checked_mul(2).ok_or(TokenizerError::Truncated)?;
        let min_merges = n_merges.checked_mul(8).ok_or(TokenizerError::Truncated)?;
        let min_added = n_added.checked_mul(8).ok_or(TokenizerError::Truncated)?;
        let min_total = min_vocab
            .checked_add(min_merges)
            .and_then(|v| v.checked_add(min_added))
            .ok_or(TokenizerError::Truncated)?;
        if min_total > r.remaining() {
            return Err(TokenizerError::Truncated);
        }
        let mut tokens = Vec::with_capacity(n_vocab);
        for _ in 0..n_vocab {
            let len = r.u16()? as usize;
            tokens.push(Box::<[u8]>::from(r.take(len)?));
        }
        let mut by_bytes: FxMap<Box<[u8]>, u32> = FxMap::default();
        let mut byte_ids = [u32::MAX; 256];
        for (i, t) in tokens.iter().enumerate() {
            if !t.is_empty() {
                let id = u32::try_from(i).map_err(|_| TokenizerError::BadData("vocab overflow".into()))?;
                by_bytes.entry(t.clone()).or_insert(id);
                if t.len() == 1 {
                    byte_ids[usize::from(t[0])] = id;
                }
            }
        }
        if byte_ids.contains(&u32::MAX) {
            return Err(TokenizerError::BadData("missing single-byte tokens".into()));
        }
        let mut merges: FxMap<u64, (u32, u32)> = FxMap::default();
        merges.reserve(n_merges);
        let mut buf = Vec::new();
        for rank in 0..n_merges {
            let (a, b) = (r.u32()?, r.u32()?);
            let ta = tokens.get(a as usize).ok_or(TokenizerError::Truncated)?;
            let tb = tokens.get(b as usize).ok_or(TokenizerError::Truncated)?;
            buf.clear();
            buf.extend_from_slice(ta);
            buf.extend_from_slice(tb);
            let m = *by_bytes
                .get(buf.as_slice())
                .ok_or_else(|| TokenizerError::BadData(format!("merge {rank}: result not in vocab")))?;
            let rank_u32 = u32::try_from(rank).map_err(|_| TokenizerError::BadData("merge rank overflow".into()))?;
            merges.entry(pair(a, b)).or_insert((rank_u32, m));
        }
        let mut added = Vec::with_capacity(n_added);
        let mut added_first = [false; 256];
        for _ in 0..n_added {
            let id = r.u32()?;
            let flags = r.u8()?;
            let len = r.u16()? as usize;
            let content = Box::<[u8]>::from(r.take(len)?);
            if content.is_empty() {
                return Err(TokenizerError::BadData("empty added token".into()));
            }
            added_first[content[0] as usize] = true;
            added.push(Added { id, special: flags & 1 != 0, content });
        }
        // the added-token table is tried in order: keep longest first so a scan finds the
        // longest match at a position (leftmost-longest, as HF's aho-corasick)
        added.sort_by(|a, b| b.content.len().cmp(&a.content.len()).then(a.id.cmp(&b.id)));
        Ok(Self { tokens, byte_ids, merges, added, added_first, by_bytes, eos })
    }

    /// Number of token ids (`0..n`), including added tokens.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether the vocabulary is empty.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// `<|endoftext|>`.
    pub fn eos(&self) -> u32 {
        self.eos
    }

    /// Raw bytes of a token (UTF-8 fragments for byte-level tokens; the content of added
    /// tokens; empty for unused / out-of-range ids).
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.tokens.get(id as usize).map_or(&[], |t| t)
    }

    /// The id of a regular or added token with exactly these bytes.
    pub fn token_id(&self, bytes: &[u8]) -> Option<u32> {
        self.by_bytes.get(bytes).copied()
    }

    /// Whether `id` is an added (special or control) token.
    pub fn is_added(&self, id: u32) -> bool {
        self.added.iter().any(|a| a.id == id)
    }

    /// Concatenated bytes of `ids`.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter().flat_map(|&i| self.token_bytes(i).iter().copied()).collect()
    }

    /// Where the pre-tokenizer would start the piece of a word appended to `text`: the byte
    /// offset `b` of the start of the last piece of `text + "x"` (a probe letter outside every
    /// contraction). For every word whose first char [`Tokenizer::splits_like_letter`],
    /// `encode(text + word) == encode(&text[..b]) ++ encode(&text[b..] + word)`: the pieces
    /// before `b` end at `b` whatever letter follows (letter runs would take the probe too;
    /// punctuation and whitespace runs, digits and contractions stop before a letter or look
    /// no further), and the scan from `b` has no lookbehind. `None` when the split is unknown:
    /// `text` is not NFC (normalization could cross the boundary) or holds the first byte of an
    /// added token (added tokens split the text before the pre-tokenizer).
    pub fn word_split(&self, text: &str) -> Option<usize> {
        if text.bytes().any(|b| self.added_first[b as usize]) {
            return None;
        }
        if !(text.is_ascii() || is_nfc_quick(text.chars()) == IsNormalized::Yes) {
            return None;
        }
        let probe = format!("{text}x");
        let cs: Vec<(usize, char)> = probe.char_indices().collect();
        let (mut i, mut last) = (0, 0);
        while i < cs.len() {
            last = i;
            i = piece_end(&cs, i);
        }
        Some(cs[last].0)
    }

    /// Whether a word starting with `c` splits like the probe of [`Tokenizer::word_split`]:
    /// a letter (`\p{L}`, the pre-tokenizer's class) that NFC never composes with what precedes
    /// it (quick check Yes).
    pub fn splits_like_letter(&self, c: char) -> bool {
        is_letter(c) && (c.is_ascii() || is_nfc_quick(std::iter::once(c)) == IsNormalized::Yes)
    }

    /// Encodes `text` the way the server does (`encode_special_tokens = True`: special tokens
    /// typed as text are not matched).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_into(text, false, &mut out);
        out
    }

    /// Encodes `text`, appending to `out`. `match_special`: also split out *special* added
    /// tokens (HF's default `encode_special_tokens = False`).
    pub fn encode_into(&self, text: &str, match_special: bool, out: &mut Vec<u32>) {
        let b = text.as_bytes();
        let mut start = 0;
        let mut i = 0;
        while i < b.len() {
            if self.added_first[b[i] as usize]
                && let Some(a) =
                    self.added.iter().find(|a| (match_special || !a.special) && b[i..].starts_with(&a.content))
            {
                self.encode_plain(&text[start..i], out);
                out.push(a.id);
                i += a.content.len();
                start = i;
                continue;
            }
            i += 1;
        }
        self.encode_plain(&text[start..], out);
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let normalized;
        let text = if text.is_ascii() || is_nfc_quick(text.chars()) == IsNormalized::Yes {
            text
        } else {
            normalized = text.nfc().collect::<String>();
            normalized.as_str()
        };
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let mut i = 0;
        let mut syms = Vec::new();
        while i < chars.len() {
            let j = piece_end(&chars, i);
            debug_assert!(j > i);
            let a = chars[i].0;
            let e = chars.get(j).map_or(text.len(), |c| c.0);
            self.bpe(&text.as_bytes()[a..e], &mut syms, out);
            i = j;
        }
    }

    // Byte-level BPE of one pre-tokenized piece.
    fn bpe(&self, piece: &[u8], syms: &mut Vec<u32>, out: &mut Vec<u32>) {
        syms.clear();
        syms.extend(piece.iter().map(|&b| self.byte_ids[b as usize]));
        while syms.len() > 1 {
            let mut best = (u32::MAX, 0usize, 0u32);
            for i in 0..syms.len() - 1 {
                if let Some(&(rank, m)) = self.merges.get(&pair(syms[i], syms[i + 1]))
                    && rank < best.0
                {
                    best = (rank, i, m);
                }
            }
            if best.0 == u32::MAX {
                break;
            }
            syms[best.1] = best.2;
            syms.remove(best.1 + 1);
        }
        out.extend_from_slice(syms);
    }
}

#[inline]
fn in_ranges(t: &[(u32, u32)], c: char) -> bool {
    let c = c as u32;
    t.binary_search_by(|&(a, b)| {
        if b < c {
            std::cmp::Ordering::Less
        } else if a > c {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    })
    .is_ok()
}

#[inline]
fn is_letter(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    in_ranges(&tables::LETTER, c)
}

#[inline]
fn is_number(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    in_ranges(&tables::NUMBER, c)
}

#[inline]
fn is_space(c: char) -> bool {
    if c.is_ascii() {
        return matches!(c, '\t'..='\r' | ' ');
    }
    in_ranges(&tables::SPACE, c)
}

#[inline]
fn is_crlf(c: char) -> bool {
    c == '\r' || c == '\n'
}

// `[^\s\p{L}\p{N}]`
#[inline]
fn is_other(c: char) -> bool {
    !is_space(c) && !is_letter(c) && !is_number(c)
}

// End (exclusive, char index) of the regex match starting at char `i` (the regex matches at
// every position, so pieces tile the text).
pub(crate) fn piece_end(cs: &[(usize, char)], i: usize) -> usize {
    let n = cs.len();
    let at = |k: usize| cs[k].1;
    let c = at(i);
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if c == '\'' && i + 1 < n {
        let c1 = at(i + 1);
        if i + 2 < n {
            let c2 = at(i + 2);
            if (tables::EQ_RV.contains(&c1) && tables::EQ_E.contains(&c2))
                || (tables::EQ_L.contains(&c1) && tables::EQ_L.contains(&c2))
            {
                return i + 3;
            }
        }
        if tables::EQ_1.contains(&c1) {
            return i + 2;
        }
    }
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    let letters_from = |mut j: usize| {
        while j < n && is_letter(at(j)) {
            j += 1;
        }
        j
    };
    if is_letter(c) {
        return letters_from(i + 1);
    }
    if !is_crlf(c) && !is_number(c) && i + 1 < n && is_letter(at(i + 1)) {
        return letters_from(i + 2);
    }
    // 3. \p{N}
    if is_number(c) {
        return i + 1;
    }
    // 4. ' ?[^\s\p{L}\p{N}]+[\r\n]*'
    let j0 = if c == ' ' && i + 1 < n && is_other(at(i + 1)) { i + 1 } else { i };
    if is_other(at(j0)) {
        let mut j = j0 + 1;
        while j < n && is_other(at(j)) {
            j += 1;
        }
        while j < n && is_crlf(at(j)) {
            j += 1;
        }
        return j;
    }
    // c is whitespace from here on
    debug_assert!(is_space(c));
    let mut j = i + 1;
    while j < n && is_space(at(j)) {
        j += 1;
    }
    // 5. \s*[\r\n]+ : up to the last CR/LF of the whitespace run
    if let Some(p) = (i..j).rev().find(|&p| is_crlf(at(p))) {
        return p + 1;
    }
    // 6. \s+(?!\S)
    if j == n {
        return j;
    }
    if j - i >= 2 {
        return j - 1;
    }
    // 7. \s+
    j
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(s: &str) -> Vec<&str> {
        let cs: Vec<(usize, char)> = s.char_indices().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < cs.len() {
            let j = piece_end(&cs, i);
            let e = cs.get(j).map_or(s.len(), |c| c.0);
            out.push(&s[cs[i].0..e]);
            i = j;
        }
        out
    }

    #[test]
    fn pretokenizer_examples() {
        assert_eq!(pieces("Hello world"), ["Hello", " world"]);
        assert_eq!(pieces("I'm don't WE'LL"), ["I", "'m", " don", "'t", " WE", "'LL"]);
        assert_eq!(pieces("  hello"), [" ", " hello"]);
        assert_eq!(pieces("a  "), ["a", "  "]);
        assert_eq!(pieces("x \n\n y"), ["x", " \n\n", " y"]);
        assert_eq!(pieces("2024!!"), ["2", "0", "2", "4", "!!"]);
        assert_eq!(pieces("a, b"), ["a", ",", " b"]);
        assert_eq!(pieces("end.\n"), ["end", ".\n"]);
        assert_eq!(pieces("\tfoo"), ["\tfoo"]);
        assert_eq!(pieces("'sa"), ["'s", "a"]);
    }
}
