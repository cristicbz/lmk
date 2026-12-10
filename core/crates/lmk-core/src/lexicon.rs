//! Selectable languages and word-frequency lexicons:
//! language detection over the user's selection, prompt headers, and the frequency queries
//! behind the autocorrect gates.

use std::collections::{HashMap, HashSet};
use std::io::Read;

use lmk_num::LossyFrom;
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

use crate::text::{canonical_ro, last_chars};
use crate::unicode::{is_continua, is_letter, is_mark};

/// Words considered by [`Lexicons::detect`].
pub const DETECT_WORDS: usize = 9;
/// Recency weight per word of distance.
pub const RECENCY: f64 = 0.76;
/// Prior for the primary language.
pub const PRIMARY_PRIOR: f64 = 0.65;

/// Prompt header style sent to the language model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HeaderStyle {
    /// No language header prefix.
    None = 0,
    /// English header (`"<Name> text:\n"`).
    English = 1,
    /// Localized prompt header in the language itself.
    #[default]
    Native = 2,
}

impl HeaderStyle {
    /// Numeric wire representation (`0`, `1`, or `2`).
    pub fn code(self) -> u8 {
        self as u8
    }
}

impl TryFrom<u8> for HeaderStyle {
    type Error = String;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::English),
            2 => Ok(Self::Native),
            _ => Err(format!("header_style {value} must be 0, 1, or 2")),
        }
    }
}

impl<'de> Deserialize<'de> for HeaderStyle {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let code = u8::deserialize(deserializer)?;
        Self::try_from(code).map_err(serde::de::Error::custom)
    }
}

/// One language definition parsed from `shared/languages.json`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct CatalogEntry {
    /// BCP-47 / ISO short code (e.g. `"en"`, `"ro"`).
    pub code: String,
    /// English display name.
    pub name: String,
    /// Native autonym (falls back to `name` when absent).
    #[serde(default)]
    pub native: Option<String>,
    /// Short space-bar badge (falls back to uppercase `code` when absent).
    #[serde(default)]
    pub short: Option<String>,
    /// Whether a companion frequency lexicon file exists.
    #[serde(default)]
    pub lexicon: bool,
    /// Localized prompt header line.
    #[serde(default)]
    pub prompt: String,
    /// Language-specific non-ASCII alphabet characters for long-press filtering.
    #[serde(default)]
    pub letters: Option<String>,
}

fn default_selection() -> Vec<String> {
    vec!["en".to_owned()]
}

/// Canonical `shared/languages.json` catalog parsed via strict schema deserialization.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct LanguageCatalog {
    /// All selectable languages in catalog display order.
    pub languages: Vec<CatalogEntry>,
    /// Default language selection codes when preferences are empty.
    #[serde(default = "default_selection")]
    pub default: Vec<String>,
}

impl LanguageCatalog {
    /// Decodes a `languages.json` byte slice strictly via serde and validates catalog entries.
    pub fn from_json(json: &[u8]) -> Result<Self, String> {
        let mut catalog: Self = serde_json::from_slice(json).map_err(|e| format!("languages.json: {e}"))?;
        let mut seen = HashSet::with_capacity(catalog.languages.len());
        for entry in &mut catalog.languages {
            entry.code = entry.code.trim().to_owned();
            if entry.code.is_empty() {
                return Err("languages.json contains an empty language code".to_string());
            }
            if !seen.insert(entry.code.clone()) {
                return Err(format!("languages.json contains duplicate language code {:?}", entry.code));
            }
            entry.name = entry.name.trim().to_owned();
            entry.native = entry.native.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned);
            entry.short = entry.short.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned);
        }
        if catalog.languages.is_empty() {
            return Err("languages.json has no valid languages".to_string());
        }
        Ok(catalog)
    }
}

/// One selectable language (`shared/languages.json`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Language {
    /// BCP-47 / ISO short code (e.g. `"en"`, `"ro"`).
    pub code: String,
    /// English name (prompt header style 1).
    pub name: String,
    /// Autonym in the language itself.
    pub native: String,
    /// Short uppercase spacebar badge.
    pub short: String,
    /// Whether a companion frequency lexicon file exists.
    pub has_lexicon: bool,
    /// Header written in the language itself (style 2).
    pub prompt: String,
}

/// Lexicon key: NFC, lower-case, curly apostrophe folded, Romanian comma-below.
pub fn norm_word(word: &str) -> String {
    if is_norm_key(word) {
        return word.to_owned();
    }
    let nfc: String = word.nfc().collect();
    let w = nfc.to_lowercase().replace('’', "'");
    if w.contains(['ş', 'ţ']) { canonical_ro(&w, true) } else { w }
}

// `word` is its own [`norm_word`] (no allocation needed): NFC, every char its own lower case,
// no curly apostrophe, no cedilla ş / ţ. Most lexicon lines are.
fn is_norm_key(word: &str) -> bool {
    if word.is_ascii() {
        return !word.bytes().any(|b| b.is_ascii_uppercase());
    }
    word.chars().all(|c| {
        let mut l = c.to_lowercase();
        l.next() == Some(c) && l.next().is_none() && !matches!(c, '’' | 'ş' | 'ţ')
    }) && unicode_normalization::is_nfc_quick(word.chars()) == unicode_normalization::IsNormalized::Yes
}

/// Languages plus per-language word counts.
#[derive(Clone, Debug, Default)]
pub struct Lexicons {
    /// Catalog of known selectable languages.
    pub languages: Vec<Language>,
    /// Default language selection list.
    pub default: Vec<String>,
    counts: HashMap<String, HashMap<String, u64>>,
    totals: HashMap<String, f64>,
    /// `"{name} text:\n"`; empty disables headers.
    pub header_format: String,
}

/// Extracts word tokens from `text` (`[\p{L}\p{M}][\p{L}\p{M}'’\-]*`).
pub fn words(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in text.char_indices() {
        let lm = is_letter(c) || is_mark(c);
        match start {
            None if lm => start = Some(i),
            Some(s) if !(lm || c == '\'' || c == '’' || c == '-') => {
                out.push(&text[s..i]);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push(&text[s..]);
    }
    out
}

impl Lexicons {
    /// Languages without counts (add them with [`Lexicons::add`]).
    pub fn new(languages: Vec<Language>, default: Vec<String>) -> Self {
        Self {
            languages,
            default,
            counts: HashMap::new(),
            totals: HashMap::new(),
            header_format: "{name} text:\n".into(),
        }
    }

    /// Sets the word counts of `code` (keys are normalised with [`norm_word`] and merged).
    pub fn add<S: AsRef<str>>(&mut self, code: &str, rows: impl IntoIterator<Item = (S, u64)>) {
        let mut merged: HashMap<String, u64> = HashMap::new();
        for (w, c) in rows {
            *merged.entry(norm_word(w.as_ref())).or_insert(0) += c;
        }
        self.set_counts(code, merged);
    }

    // Sets the (already normalised and merged) word counts of `code`.
    fn set_counts(&mut self, code: &str, merged: HashMap<String, u64>) {
        let total = f64::lossy_from(merged.values().sum::<u64>());
        self.totals.insert(code.to_owned(), if total == 0.0 { 1.0 } else { total });
        self.counts.insert(code.to_owned(), merged);
    }

    /// Languages (no counts) from the bytes of `shared/languages.json`.
    pub fn from_meta_json(json: &[u8]) -> Result<Self, String> {
        let cat = LanguageCatalog::from_json(json)?;
        let langs = cat
            .languages
            .into_iter()
            .map(|entry| {
                let native = entry.native.unwrap_or_else(|| entry.name.clone());
                let short = entry.short.unwrap_or_else(|| entry.code.to_uppercase());
                Language {
                    code: entry.code,
                    name: entry.name,
                    native,
                    short,
                    has_lexicon: entry.lexicon,
                    prompt: entry.prompt,
                }
            })
            .collect();
        Ok(Self::new(langs, cat.default))
    }

    /// Adds word counts for `code` from a gzipped `word<TAB>count` lexicon stream.
    pub fn add_tsv_gz(&mut self, code: &str, gz: &[u8]) -> Result<(), String> {
        let mut text = String::new();
        flate2::read::GzDecoder::new(gz).read_to_string(&mut text).map_err(|e| format!("lexicon {code}: {e}"))?;
        let mut merged: HashMap<String, u64> = HashMap::with_capacity(text.bytes().filter(|&b| b == b'\n').count());
        for line in text.lines() {
            let mut parts = line.split('\t');
            let (Some(w), Some(c)) = (parts.next(), parts.next()) else { continue };
            if !c.is_empty() && c.bytes().all(|b| b.is_ascii_digit()) {
                *merged.entry(norm_word(w)).or_insert(0) += c.parse::<u64>().map_err(|e| e.to_string())?;
            }
        }
        self.set_counts(code, merged);
        Ok(())
    }

    /// Loads `shared/languages.json` and, with `with_counts`, `shared/lexicon/<code>.tsv.gz`.
    pub fn load(shared: &std::path::Path, with_counts: bool) -> std::io::Result<Self> {
        let bad = |m: String| std::io::Error::new(std::io::ErrorKind::InvalidData, m);
        let mut lex = Self::from_meta_json(&std::fs::read(shared.join("languages.json"))?).map_err(bad)?;
        if with_counts {
            for lang in lex.languages.clone() {
                let path = shared.join("lexicon").join(format!("{}.tsv.gz", lang.code));
                if lang.has_lexicon && path.is_file() {
                    lex.add_tsv_gz(&lang.code, &std::fs::read(path)?).map_err(bad)?;
                }
            }
        }
        Ok(lex)
    }

    /// Drops the word counts of `code` (reclaiming memory when a language is deselected).
    pub fn remove(&mut self, code: &str) -> bool {
        self.totals.remove(code);
        self.counts.remove(code).is_some()
    }

    /// Word counts of `code` (normalised keys), if loaded.
    pub fn counts(&self, code: &str) -> Option<&HashMap<String, u64>> {
        self.counts.get(code)
    }

    /// Looks up language metadata by ISO code.
    pub fn language(&self, code: &str) -> Option<&Language> {
        self.languages.iter().find(|l| l.code == code)
    }

    /// Words in the lexicon of `code`.
    pub fn size(&self, code: &str) -> usize {
        self.counts.get(code).map_or(0, HashMap::len)
    }

    /// Total count of `code` (1.0 when empty).
    pub fn total(&self, code: &str) -> Option<f64> {
        self.totals.get(code).copied()
    }

    /// Validated, de-duplicated selection (primary first). Empty → every language with a
    /// lexicon, English first. Unknown codes are an error.
    pub fn resolve<S: AsRef<str>>(&self, selected: &[S]) -> Result<Vec<String>, String> {
        let mut out: Vec<String> = Vec::new();
        for c in selected {
            let c = c.as_ref();
            if self.language(c).is_none() {
                return Err(format!("unknown language '{c}'"));
            }
            if !out.iter().any(|o| o == c) {
                out.push(c.to_owned());
            }
        }
        if out.is_empty() {
            out = self.languages.iter().filter(|l| l.has_lexicon).map(|l| l.code.clone()).collect();
            if let Some(i) = out.iter().position(|c| c == "en") {
                let en = out.remove(i);
                out.insert(0, en);
            }
        }
        Ok(out)
    }

    /// Raw corpus occurrence count of `word` in `code`.
    pub fn count(&self, code: &str, word: &str) -> u64 {
        self.counts.get(code).and_then(|t| t.get(&norm_word(word))).copied().unwrap_or(0)
    }

    /// `word` has at least `min_count` occurrences in one of `codes`.
    pub fn known<S: AsRef<str>>(&self, word: &str, codes: &[S], min_count: u64) -> bool {
        let k = norm_word(word);
        codes.iter().any(|c| self.counts.get(c.as_ref()).and_then(|t| t.get(&k)).copied().unwrap_or(0) >= min_count)
    }

    /// Highest frequency (per million words) of `word` among `codes`' lexicons.
    pub fn ppm<S: AsRef<str>>(&self, word: &str, codes: &[S]) -> f64 {
        let k = norm_word(word);
        let mut best: Option<f64> = None;
        for c in codes {
            let c = c.as_ref();
            if let Some(t) = self.counts.get(c) {
                let v = f64::lossy_from(t.get(&k).copied().unwrap_or(0)) * 1e6 / self.totals[c];
                best = Some(match best {
                    Some(b) if v <= b => b,
                    _ => v,
                });
            }
        }
        best.unwrap_or(0.0)
    }

    /// Whether any of `codes` has loaded lexicon counts.
    pub fn has_any<S: AsRef<str>>(&self, codes: &[S]) -> bool {
        codes.iter().any(|c| self.counts.contains_key(c.as_ref()))
    }

    /// Language of the recent text among `selected` (primary first): lexicon log-frequency of
    /// the last words with recency weights and a prior for the primary language. The word
    /// being typed (`current`) counts only at a text start (fewer than 2 context words).
    pub fn detect<S: AsRef<str>>(&self, context: &str, selected: &[S], current: &str) -> String {
        let Some(primary) = selected.first().map(AsRef::as_ref) else {
            return "en".into();
        };
        if selected.len() == 1 {
            return primary.to_owned();
        }
        if selected.iter().any(|s| s.as_ref() == "zh") {
            for ch in last_chars(context, 64).chars().rev() {
                if is_letter(ch) {
                    if is_continua(ch) {
                        return "zh".into();
                    }
                    break;
                }
            }
        }
        let mut ws: Vec<String> = words(last_chars(context, 400)).into_iter().map(norm_word).collect();
        if current.chars().count() >= 2 && ws.len() < 2 {
            ws.push(norm_word(current));
        }
        let ws = &ws[ws.len().saturating_sub(DETECT_WORDS)..];
        let lexed: Vec<&str> = selected.iter().map(AsRef::as_ref).filter(|c| self.counts.contains_key(*c)).collect();
        let ws: Vec<&String> = ws.iter().filter(|w| lexed.iter().any(|c| self.counts[*c].contains_key(*w))).collect();
        if ws.is_empty() || lexed.is_empty() {
            return primary.to_owned();
        }
        let mut best = primary;
        let mut best_score = f64::NEG_INFINITY;
        for c in selected.iter().map(AsRef::as_ref) {
            let Some(table) = self.counts.get(c) else { continue };
            let total = self.totals[c];
            let mut score = if c == primary { PRIMARY_PRIOR } else { 0.0 };
            for (k, w) in ws.iter().enumerate() {
                let weight = RECENCY.powf(f64::lossy_from(ws.len() - 1 - k));
                score += weight * ((f64::lossy_from(table.get(*w).copied().unwrap_or(0)) + 0.2) / total).ln();
            }
            if score > best_score {
                best = c;
                best_score = score;
            }
        }
        best.to_owned()
    }

    /// Formats the prompt header line for `code` according to `style`.
    pub fn header(&self, code: &str, style: HeaderStyle) -> String {
        if style == HeaderStyle::None || self.header_format.is_empty() {
            return String::new();
        }
        let lang = self.language(code);
        if style == HeaderStyle::Native
            && let Some(l) = lang.filter(|l| !l.prompt.is_empty())
        {
            return format!("{}\n", l.prompt);
        }
        self.header_format.replace("{name}", lang.map_or("English", |l| l.name.as_str()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_word_fast_path_matches_the_full_normalisation() {
        let full = |w: &str| {
            let nfc: String = w.nfc().collect();
            let w = nfc.to_lowercase().replace('’', "'");
            if w.contains(['ş', 'ţ']) { canonical_ro(&w, true) } else { w }
        };
        for w in [
            "the",
            "The",
            "THE",
            "don't",
            "don’t",
            "café",
            "cafe\u{301}",
            "mulțumesc",
            "mulţumesc",
            "Şi",
            "şi",
            "straße",
            "İstanbul",
            "ΟΔΟΣ",
            "οδός",
            "ǅ",
            "ǆ",
            "ﬁne",
            "Ångström",
            "A\u{30a}ngström",
            "",
            "x-y",
            "日本",
        ] {
            assert_eq!(norm_word(w), full(w), "{w:?}");
        }
    }

    #[test]
    fn add_tsv_gz_equals_add_of_its_lines() {
        use std::io::Write;
        let tsv =
            "the\t50\nThe\t7\ndon’t\t5\ndon't\t4\ncafe\u{301}\t3\ncafé\t2\nşi\t9\nși\t1\nbad line\nx\t\nΟΔΟΣ\t2\n";
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(tsv.as_bytes()).unwrap();
        let gz = enc.finish().unwrap();
        let mut a = Lexicons::default();
        a.add_tsv_gz("xx", &gz).unwrap();
        let rows: Vec<(&str, u64)> = tsv
            .lines()
            .filter_map(|l| l.split_once('\t'))
            .filter(|(_, c)| !c.is_empty())
            .map(|(w, c)| (w, c.parse().unwrap()))
            .collect();
        let mut b = Lexicons::default();
        b.add("xx", rows);
        assert_eq!(a.counts("xx"), b.counts("xx"));
        assert_eq!(a.total("xx"), b.total("xx"));
        assert_eq!(a.count("xx", "the"), 57);
        assert_eq!(a.count("xx", "și"), 10);
        assert_eq!(a.count("xx", "café"), 5);
    }

    #[test]
    fn language_catalog_rejects_empty_and_duplicate_codes() {
        assert!(LanguageCatalog::from_json(br#"{"languages":[]}"#).is_err());
        assert!(LanguageCatalog::from_json(br#"{"languages":[{"code":"  ","name":"Empty"}]}"#).is_err());
        assert!(
            LanguageCatalog::from_json(
                br#"{"languages":[{"code":"en","name":"English"},{"code":" en ","name":"Dup"}]}"#,
            )
            .is_err()
        );
        let parsed = LanguageCatalog::from_json(
            br#"{"languages":[{"code":" en ","name":" English ","native":"   ","short":"  "}]}"#,
        )
        .unwrap();
        assert_eq!(parsed.languages[0].code, "en");
        assert_eq!(parsed.languages[0].name, "English");
        assert_eq!(parsed.languages[0].native, None);
        assert_eq!(parsed.languages[0].short, None);
    }
}
