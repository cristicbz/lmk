//! Emoji search and LM ranking:
//! keyword data (CLDR names + keywords per language, catalog order), accent/case-folded
//! tap-tolerant AND prefix search, in-context LM scoring of the candidates' token spellings
//! over a token trie, the out-of-context association and the fallback.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use lmk_core::align::{Aligner, NEG_INF, Penalties, Tap, logaddexp, py_max};
use lmk_core::text::utf8_split;
use lmk_core::unicode::{fold_char, is_continua, is_letter, is_mark, is_number, is_space, is_word_char};
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

use crate::LanguageModel;
use crate::engine::{Engine, EngineError};
use crate::rows::{ModelDecoder, Work};
use crate::trie::{EndMode, TokenTrie, score_trie};
use crate::util::{Lru, sort_desc_by};
use crate::vocab::Vocab;

/// Unicode variation selector-16 (emoji presentation).
pub const VS16: char = '\u{fe0f}';
/// Maximum character length allowed for an emoji search query.
pub const MAX_QUERY_CHARS: usize = 64;
/// Maximum number of emoji results a single request may ask for.
pub const MAX_N: usize = 256;
/// CJK names have no spaces: index this many suffixes (substring search).
pub const CONTINUA_SUFFIXES: usize = 8;
// Bytes that continue the emoji before them (ZWJ, VS16, tag sequences).
const CONTINUATIONS: [&[u8]; 4] = [b"\xe2\x80\x8d", b"\xef\xb8\x8f", b"\xf3\xa0\x80", b"\xf3\xa0\x81"];

/// Out-of-context templates for the fallback / association (`{query}`, `{header}`).
pub const TEMPLATES: [&str; 5] = [
    "{header}{query} ",
    "Emoji for \"{query}\": ",
    "dance = 💃\ntree = 🌳\nbook = 📖\n{query} = ",
    "{header}\"{query}\" in emoji: ",
    "dance = 💃\nBaum = 🌳\nlivre = 📖\n{query} = ",
];

/// Ranking knobs (`EmojiParams`); every field may be overridden per request.
#[derive(Clone, Debug, PartialEq)]
pub struct EmojiParams {
    /// Weight applied to keyword match quality relative to LM log-probabilities.
    pub match_weight: f64,
    /// Base penalty applied to prefix matches vs exact keyword matches.
    pub prefix: f64,
    /// Per-extra-character penalty for prefix matches.
    pub prefix_char: f64,
    /// Penalty applied when matching a keyword rather than the primary name.
    pub keyword: f64,
    /// Base penalty applied to tap-aligned fuzzy keyword matches.
    pub tap: f64,
    /// Scale multiplier applied to tap spatial delta scores.
    pub tap_scale: f64,
    /// Maximum tap spatial margin below literal before discarding a match.
    pub tap_threshold: f64,
    /// Minimum match count before invoking out-of-context LM fallback.
    pub fallback_below: usize,
    /// Maximum number of fallback candidates appended from template LM scoring.
    pub fallback_n: usize,
    /// Index into [`TEMPLATES`] for fallback/association prompts.
    pub template: usize,
    /// Enables continuation-aware end-of-emoji penalty scoring.
    pub end: bool,
    /// Omits VS16 modifiers when generating alternate emoji spellings.
    pub bare: bool,
    /// Enables in-context LM scoring of emoji candidates.
    pub lm: bool,
    /// Enables keyword/name search matching for non-empty queries.
    pub search: bool,
    /// Maximum decoder steps during trie scoring.
    pub max_steps: usize,
    /// Pruning log-probability margin relative to the n-th best candidate.
    pub margin: f64,
    /// Weight of out-of-context query association LM scoring.
    pub assoc: f64,
    /// Minimum trailing query word length before computing association scores.
    pub assoc_chars: usize,
}

impl Default for EmojiParams {
    fn default() -> Self {
        Self {
            match_weight: 2.0,
            prefix: -0.5,
            prefix_char: -0.05,
            keyword: -0.3,
            tap: -1.0,
            tap_scale: 1.0,
            tap_threshold: -5.5,
            fallback_below: 8,
            fallback_n: 16,
            template: 3,
            end: false,
            bare: false,
            lm: true,
            search: true,
            max_steps: 48,
            margin: 6.0,
            assoc: 1.0,
            assoc_chars: 4,
        }
    }
}

/// Validated partial override of [`EmojiParams`].
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmojiParamsPatch {
    /// Override for [`EmojiParams::match_weight`].
    pub match_weight: Option<f64>,
    /// Override for [`EmojiParams::prefix`].
    pub prefix: Option<f64>,
    /// Override for [`EmojiParams::prefix_char`].
    pub prefix_char: Option<f64>,
    /// Override for [`EmojiParams::keyword`].
    pub keyword: Option<f64>,
    /// Override for [`EmojiParams::tap`].
    pub tap: Option<f64>,
    /// Override for [`EmojiParams::tap_scale`].
    pub tap_scale: Option<f64>,
    /// Override for [`EmojiParams::tap_threshold`].
    pub tap_threshold: Option<f64>,
    /// Override for [`EmojiParams::fallback_below`].
    pub fallback_below: Option<usize>,
    /// Override for [`EmojiParams::fallback_n`].
    pub fallback_n: Option<usize>,
    /// Override for [`EmojiParams::template`].
    pub template: Option<usize>,
    /// Override for [`EmojiParams::end`].
    pub end: Option<bool>,
    /// Override for [`EmojiParams::bare`].
    pub bare: Option<bool>,
    /// Override for [`EmojiParams::lm`].
    pub lm: Option<bool>,
    /// Override for [`EmojiParams::search`].
    pub search: Option<bool>,
    /// Override for [`EmojiParams::max_steps`].
    pub max_steps: Option<usize>,
    /// Override for [`EmojiParams::margin`].
    pub margin: Option<f64>,
    /// Override for [`EmojiParams::assoc`].
    pub assoc: Option<f64>,
    /// Override for [`EmojiParams::assoc_chars`].
    pub assoc_chars: Option<usize>,
}

impl EmojiParams {
    /// Returns a copy with all present fields from `patch` validated and applied.
    pub fn apply_patch(&self, patch: &EmojiParamsPatch) -> Result<EmojiParams, String> {
        let mut p = self.clone();
        let nonpos = |k: &str, x: f64| -> Result<f64, String> {
            if !x.is_finite() || x > 0.0 {
                return Err(format!("param {k} must be <= 0"));
            }
            Ok(x)
        };
        let unit100 = |k: &str, x: f64| -> Result<f64, String> {
            if !x.is_finite() || !(0.0..=100.0).contains(&x) {
                return Err(format!("param {k} must be in [0, 100]"));
            }
            Ok(x)
        };
        let bounded = |k: &str, v: usize, lo: usize, hi: usize| -> Result<usize, String> {
            if !(lo..=hi).contains(&v) {
                return Err(format!("param {k} must be an integer in [{lo}, {hi}]"));
            }
            Ok(v)
        };
        if let Some(x) = patch.match_weight {
            p.match_weight = unit100("match_weight", x)?;
        }
        if let Some(x) = patch.prefix {
            p.prefix = nonpos("prefix", x)?;
        }
        if let Some(x) = patch.prefix_char {
            p.prefix_char = nonpos("prefix_char", x)?;
        }
        if let Some(x) = patch.keyword {
            p.keyword = nonpos("keyword", x)?;
        }
        if let Some(x) = patch.tap {
            p.tap = nonpos("tap", x)?;
        }
        if let Some(x) = patch.tap_scale {
            p.tap_scale = unit100("tap_scale", x)?;
        }
        if let Some(x) = patch.tap_threshold {
            p.tap_threshold = nonpos("tap_threshold", x)?;
        }
        if let Some(x) = patch.fallback_below {
            p.fallback_below = bounded("fallback_below", x, 0, 256)?;
        }
        if let Some(x) = patch.fallback_n {
            p.fallback_n = bounded("fallback_n", x, 0, 64)?;
        }
        if let Some(x) = patch.template {
            p.template = bounded("template", x, 0, 4)?;
        }
        if let Some(b) = patch.end {
            p.end = b;
        }
        if let Some(b) = patch.bare {
            p.bare = b;
        }
        if let Some(b) = patch.lm {
            p.lm = b;
        }
        if let Some(b) = patch.search {
            p.search = b;
        }
        if let Some(x) = patch.max_steps {
            p.max_steps = bounded("max_steps", x, 1, 256)?;
        }
        if let Some(x) = patch.margin {
            p.margin = unit100("margin", x)?;
        }
        if let Some(x) = patch.assoc {
            p.assoc = unit100("assoc", x)?;
        }
        if let Some(x) = patch.assoc_chars {
            p.assoc_chars = bounded("assoc_chars", x, 0, 64)?;
        }
        Ok(p)
    }
}

/// One emoji's localized CLDR name and keyword list in `keywords/<lang>.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct EmojiKeywordEntry {
    /// Localized CLDR short name.
    #[serde(default)]
    pub name: String,
    /// Associated search keywords in the language.
    #[serde(default)]
    pub keywords: Vec<String>,
}

/// Deserialized keyword map from NFC emoji string to [`EmojiKeywordEntry`].
pub type EmojiLangKeywords = HashMap<String, EmojiKeywordEntry>;

#[derive(Deserialize)]
struct CatalogJsonEntry {
    #[serde(default)]
    e: String,
}

#[derive(Deserialize)]
struct CatalogJsonFile {
    #[serde(default)]
    emoji: Vec<CatalogJsonEntry>,
}

// ------------------------------------------------------------------------------------ data
/// `text.fold` per char over a whole (NFC) string.
pub fn fold_text(s: &str) -> String {
    s.nfc().map(fold_char).collect()
}

fn ligatures(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            'œ' => out.push_str("oe"),
            'Œ' => out.push_str("OE"),
            'æ' => out.push_str("ae"),
            'Æ' => out.push_str("AE"),
            'ß' => out.push_str("ss"),
            c => out.push(c),
        }
    }
    out
}

// Runs of `[\p{L}\p{M}\p{N}']`.
fn folded_words(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, c) in s.char_indices() {
        let w = is_letter(c) || is_mark(c) || is_number(c) || c == '\'';
        match (w, start) {
            (true, None) => start = Some(i),
            (false, Some(st)) => {
                out.push(&s[st..i]);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(st) = start {
        out.push(&s[st..]);
    }
    out
}

/// Searchable folded words of a name or keyword (`emoji.index_words`).
pub fn index_words(text: &str) -> Vec<String> {
    let folded = fold_text(text);
    let spelled = fold_text(&ligatures(text));
    let src = if spelled == folded { folded } else { format!("{folded} {spelled}") };
    let mut out = Vec::new();
    for w in folded_words(&src) {
        out.push(w.to_owned());
        if w.contains('\'') {
            out.extend(w.split('\'').filter(|p| !p.is_empty()).map(str::to_owned));
        }
        if w.chars().any(is_continua) {
            let chars: Vec<char> = w.chars().collect();
            for i in 1..chars.len().min(CONTINUA_SUFFIXES) {
                out.push(chars[i..].iter().collect());
            }
        }
    }
    out
}

#[derive(Debug, Default)]
struct TrieNode {
    children: Vec<(char, usize)>,
    end: bool,
}

/// One language's names and keywords, indexed by folded word.
#[derive(Debug)]
pub struct LangIndex {
    /// BCP-47 / ISO language code.
    pub code: String,
    /// Map from emoji id to localized CLDR name.
    pub names: HashMap<usize, String>,
    /// Folded word to `[(emoji id, word is in the name)]`.
    pub postings: HashMap<String, Vec<(usize, bool)>>,
    /// Sorted folded words (prefix ranges by binary search).
    pub words: Vec<String>,
    trie: Vec<TrieNode>,
}

impl LangIndex {
    /// Builds a keyword/name index for `code` from localized keyword entries and an emoji id map.
    pub fn build(code: &str, table: &EmojiLangKeywords, eid: &HashMap<String, usize>) -> Self {
        let mut names = HashMap::new();
        let mut postings: HashMap<String, Vec<(usize, bool)>> = HashMap::new();
        let mut order: Vec<String> = Vec::new();
        let mut post = |w: String, i: usize, in_name: bool| {
            let v = postings.entry(w.clone()).or_insert_with(|| {
                order.push(w);
                Vec::new()
            });
            match v.iter_mut().find(|e| e.0 == i) {
                Some(e) => e.1 |= in_name,
                None => v.push((i, in_name)),
            }
        };
        for (e, entry) in table {
            let e: String = e.nfc().collect();
            let Some(&i) = eid.get(&e) else { continue };
            if !entry.name.is_empty() {
                names.insert(i, entry.name.clone());
                for w in index_words(&entry.name) {
                    post(w, i, true);
                }
            }
            for kw in &entry.keywords {
                for w in index_words(kw) {
                    post(w, i, false);
                }
            }
        }
        let mut trie = vec![TrieNode::default()];
        for w in &order {
            let mut node = 0;
            for ch in w.chars() {
                node = if let Some(c) = trie[node].children.iter().find(|c| c.0 == ch) {
                    c.1
                } else {
                    let n = trie.len();
                    trie.push(TrieNode::default());
                    trie[node].children.push((ch, n));
                    n
                };
            }
            trie[node].end = true;
        }
        let mut words = order;
        words.sort();
        LangIndex { code: code.to_owned(), names, postings, words, trie }
    }

    /// Indexed words starting with `w` (including `w`).
    pub fn prefixed(&self, w: &str) -> Vec<&str> {
        let lo = self.words.partition_point(|x| x.as_str() < w);
        self.words[lo..].iter().take_while(|x| x.starts_with(w)).map(String::as_str).collect()
    }

    /// Words whose spatial score (taps = a prefix of the word) is >= `thr`: depth-first over
    /// the char trie, pruned by the aligner's admissible bound.
    pub fn tap_words(&self, aligner: &mut Aligner, thr: f64) -> Vec<(String, f64)> {
        let mut out = Vec::new();
        let mut stack: Vec<(usize, String)> = vec![(0, String::new())];
        while let Some((node, prefix)) = stack.pop() {
            for &(ch, child) in &self.trie[node].children {
                let mut w = prefix.clone();
                w.push(ch);
                let ent = aligner.entry(&w);
                if ent.bound < thr {
                    continue;
                }
                if self.trie[child].end && ent.best_full >= thr {
                    out.push((w.clone(), ent.best_full));
                }
                stack.push((child, w));
            }
        }
        out
    }
}

/// The emoji set (catalog order) and the per-language keyword indexes (built lazily).
#[derive(Debug)]
pub struct EmojiData {
    /// Ordered emoji strings in catalog presentation order.
    pub emojis: Vec<String>,
    /// Reverse index from NFC emoji string to its position in `emojis`.
    pub eid: HashMap<String, usize>,
    tables: Vec<(String, Arc<EmojiLangKeywords>)>,
    indexes: HashMap<String, Option<LangIndex>>,
}

/// Extracts non-empty NFC-normalized emoji strings in catalog presentation order.
pub fn parse_catalog_order(catalog: &[u8]) -> Result<Vec<String>, String> {
    let parsed: CatalogJsonFile = serde_json::from_slice(catalog).map_err(|e| format!("emoji catalog: {e}"))?;
    Ok(parsed.emoji.into_iter().filter(|d| !d.e.is_empty()).map(|d| d.e.nfc().collect()).collect())
}

impl EmojiData {
    /// Builds an emoji index from pre-parsed catalog order and `keywords/<lang>.json` tables.
    pub fn from_catalog_order(order: &[String], tables: Vec<(String, Arc<EmojiLangKeywords>)>) -> Self {
        let mut emojis = Vec::with_capacity(order.len());
        let mut seen = HashSet::with_capacity(order.len());
        for entry in order {
            let normalized: String = entry.nfc().collect();
            if !normalized.is_empty() && seen.insert(normalized.clone()) {
                emojis.push(normalized);
            }
        }
        if let Some((_, en)) = tables.iter().find(|t| t.0 == "en") {
            let mut extras = Vec::new();
            for key in en.keys() {
                let normalized: String = key.nfc().collect();
                if seen.insert(normalized.clone()) {
                    extras.push(normalized);
                }
            }
            extras.sort();
            emojis.extend(extras);
        }
        let eid = emojis.iter().enumerate().map(|(i, e)| (e.clone(), i)).collect();
        EmojiData { emojis, eid, tables, indexes: HashMap::new() }
    }

    /// With an explicit emoji order (tests).
    pub fn with_order(emojis: Vec<String>, tables: Vec<(String, Arc<EmojiLangKeywords>)>) -> Self {
        let eid = emojis.iter().enumerate().map(|(i, e)| (e.clone(), i)).collect();
        EmojiData { emojis, eid, tables, indexes: HashMap::new() }
    }

    /// Loads `shared/emoji` (catalog + keyword tables).
    pub fn load(dir: &std::path::Path) -> std::io::Result<Self> {
        let order = match std::fs::read(dir.join("catalog.json")) {
            Ok(bytes) => {
                parse_catalog_order(&bytes).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e),
        };
        let mut files: Vec<_> = std::fs::read_dir(dir.join("keywords"))?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "json") && p.file_stem().is_some_and(|s| s != "manifest"))
            .collect();
        files.sort();
        let mut tables = Vec::new();
        for p in files {
            let kw: EmojiLangKeywords = serde_json::from_slice(&std::fs::read(&p)?)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
            tables.push((
                p.file_stem().expect("keyword json path has a file stem").to_string_lossy().into_owned(),
                Arc::new(kw),
            ));
        }
        Ok(Self::from_catalog_order(&order, tables))
    }

    /// Returns (building on first demand) the keyword index for `code`.
    pub fn index(&mut self, code: &str) -> Option<&LangIndex> {
        if !self.indexes.contains_key(code) {
            let idx = self.tables.iter().find(|t| t.0 == code).map(|(c, t)| LangIndex::build(c, t, &self.eid));
            self.indexes.insert(code.to_owned(), idx);
        }
        self.indexes[code].as_ref()
    }

    /// Returns the first localized name found for emoji id `i` across `langs`.
    pub fn name(&mut self, i: usize, langs: &[String]) -> String {
        for code in langs {
            if let Some(n) = self.index(code).and_then(|ix| ix.names.get(&i)) {
                return n.clone();
            }
        }
        String::new()
    }
}

// ---------------------------------------------------------------------------------- search
/// Ranked keyword match for a single emoji candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct Match {
    /// Index into `EmojiData::emojis`.
    pub eid: usize,
    /// Sum over query words of the best match quality (<= 0).
    pub quality: f64,
    /// Match classifications (`"exact"`, `"prefix"`, or `"tap"`) per query word.
    pub kinds: Vec<&'static str>,
    /// Matched localized name or keyword tokens.
    pub words: Vec<String>,
    /// Language of the first query word's match.
    pub lang: String,
}

/// Folded query words (runs of word chars, hyphen excluded) with their taps (one per query
/// char, else none).
pub fn query_words(query: &str, taps: Option<&[Tap]>) -> Vec<(String, Option<Vec<Tap>>)> {
    let chars: Vec<char> = query.chars().collect();
    let use_taps = taps.is_some_and(|t| !t.is_empty() && t.len() == chars.len());
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for i in 0..=chars.len() {
        if i < chars.len() && is_word_char(chars[i]) && chars[i] != '-' {
            start.get_or_insert(i);
            continue;
        }
        if let Some(s) = start.take() {
            let w = fold_text(&chars[s..i].iter().collect::<String>());
            if !w.is_empty() {
                out.push((w, if use_taps { taps.map(|t| t[s..i].to_vec()) } else { None }));
            }
        }
    }
    out
}

/// Case- and accent-free tap: keys folded (é, E → e) and merged (logaddexp).
pub fn fold_tap(tap: &Tap) -> Tap {
    let mut merged: Vec<(char, f64)> = Vec::new();
    for &(ch, lp) in &tap.keys {
        let f = fold_char(ch);
        let mut it = f.chars();
        let (Some(fc), None) = (it.next(), it.next()) else { continue };
        match merged.iter_mut().find(|m| m.0 == fc) {
            Some(m) => m.1 = logaddexp(m.1, lp),
            None => merged.push((fc, logaddexp(NEG_INF, lp))),
        }
    }
    if merged.is_empty() {
        return tap.clone();
    }
    sort_desc_by(&mut merged, |kv| kv.1);
    Tap::new(merged, tap.src)
}

type WordBest = HashMap<usize, (f64, &'static str, String, String)>;

fn word_matches(
    data: &mut EmojiData,
    langs: &[String],
    w: &str,
    wtaps: Option<&[Tap]>,
    p: &EmojiParams,
    pen: Penalties,
) -> WordBest {
    let mut best: WordBest = HashMap::new();
    let mut offer = |ix: &LangIndex, word: &str, q: f64, kind: &'static str| {
        for &(i, in_name) in &ix.postings[word] {
            let qi = q + if in_name { 0.0 } else { p.keyword };
            if best.get(&i).is_none_or(|cur| qi > cur.0) {
                best.insert(i, (qi, kind, word.to_owned(), ix.code.clone()));
            }
        }
    };
    let mut aligner = None;
    let mut lit = 0.0;
    if let Some(wt) = wtaps
        && w.chars().count() >= 2
    {
        let folded: Vec<Tap> = wt.iter().map(fold_tap).collect();
        let mut al = Aligner::new(&folded, pen).expect("valid penalties");
        lit = al.spatial(&folded.iter().map(Tap::argmax).collect::<String>());
        aligner = Some(al);
    }
    let wlen = w.chars().count();
    for code in langs {
        let Some(ix) = data.index(code) else { continue };
        for word in ix.prefixed(w) {
            if word == w {
                offer(ix, word, 0.0, "exact");
            } else {
                let extra =
                    f64::from(u8::try_from((word.chars().count() - wlen).min(10)).expect("clamped <= 10 fits in u8"));
                offer(ix, word, p.prefix + p.prefix_char * extra, "prefix");
            }
        }
        if let Some(al) = aligner.as_mut() {
            for (word, sp) in ix.tap_words(al, lit + p.tap_threshold) {
                if !word.starts_with(w) {
                    let d = sp - lit;
                    let d = if d < 0.0 { d } else { 0.0 };
                    offer(ix, &word, p.tap + p.tap_scale * d, "tap");
                }
            }
        }
    }
    best
}

/// Emoji whose names/keywords match every query word (AND), best match quality first, then
/// catalog order (`emoji.search`).
pub fn search(
    data: &mut EmojiData,
    query: &str,
    taps: Option<&[Tap]>,
    langs: &[String],
    p: &EmojiParams,
    pen: Penalties,
) -> Vec<Match> {
    let words = query_words(query, taps);
    if words.is_empty() {
        return Vec::new();
    }
    let mut total: Option<Vec<Match>> = None;
    for (w, wt) in &words {
        let best = word_matches(data, langs, w, wt.as_deref(), p, pen);
        total = Some(match total {
            None => {
                let mut v: Vec<Match> = best
                    .into_iter()
                    .map(|(i, (q, k, wd, lg))| Match { eid: i, quality: q, kinds: vec![k], words: vec![wd], lang: lg })
                    .collect();
                v.sort_by_key(|m| m.eid);
                v
            }
            Some(prev) => prev
                .into_iter()
                .filter_map(|mut m| {
                    let b = best.get(&m.eid)?;
                    m.quality += b.0;
                    m.kinds.push(b.1);
                    m.words.push(b.2.clone());
                    Some(m)
                })
                .collect(),
        });
        if total.as_ref().is_some_and(Vec::is_empty) {
            return Vec::new();
        }
    }
    let mut out = total.unwrap_or_default();
    out.sort_by(|a, b| b.quality.partial_cmp(&a.quality).unwrap_or(std::cmp::Ordering::Equal).then(a.eid.cmp(&b.eid)));
    out
}

/// Validated emoji search/ranking request.
#[derive(Clone, Debug, PartialEq)]
pub struct EmojiRequest {
    /// Preceding editor text before the cursor.
    pub context: String,
    /// Search query string entered in emoji search mode.
    pub query: String,
    /// Optional touch tap distributions aligned with `query` characters.
    pub taps: Vec<Tap>,
    /// Active language codes (empty uses engine defaults).
    pub languages: Vec<String>,
    /// Maximum number of emoji suggestions to return.
    pub n: usize,
    /// Enables per-candidate and reply debug breakdowns.
    pub debug: bool,
    /// Validated emoji scoring and fallback parameters.
    pub params: EmojiParams,
}

#[derive(Clone, Debug)]
struct Scored {
    eid: usize,
    lm: Option<f64>,
    bound: f64,
    quality: f64,
    m: Option<Match>,
    src: &'static str,
    assoc: Option<f64>,
    assoc_bound: f64,
}

/// Per-candidate debug fields returned when `EmojiRequest::debug` is true.
#[derive(Clone, Debug, PartialEq)]
pub struct EmojiHitDebug {
    /// Candidate source (`"lm"`, `"match"`, or `"fallback"`).
    pub src: &'static str,
    /// Whether the LM score came from exact trie completion rather than a bound.
    pub exact_lm: bool,
    /// Trie upper bound from context LM scoring.
    pub bound: f64,
    /// Out-of-context template association log-probability score, if computed.
    pub assoc: Option<f64>,
    /// Matched query word kinds (`"exact"`, `"prefix"`, `"tap"`).
    pub kinds: Vec<&'static str>,
    /// Matched localized keywords.
    pub words: Vec<String>,
    /// Language code of the keyword match.
    pub lang: String,
}

/// Top-level debug payload returned when `EmojiRequest::debug` is true.
#[derive(Clone, Debug, PartialEq)]
pub struct EmojiReplyDebug {
    /// Detected language code used for scoring and localization.
    pub language: String,
    /// Resolved parameters active for the request.
    pub params: EmojiParams,
}

/// Ranked emoji candidate returned inside [`EmojiReply`].
#[derive(Clone, Debug, PartialEq)]
pub struct EmojiHit {
    /// Canonical emoji sequence without skin-tone modifiers.
    pub emoji: String,
    /// Localized display name from the best matching language.
    pub name: String,
    /// Combined relevance and LM score.
    pub score: f64,
    /// Context LM log-probability when LM scoring is active.
    pub lm: Option<f64>,
    /// Query search match quality score.
    pub quality: f64,
    /// Optional per-hit debug breakdown when `EmojiRequest::debug` is true.
    pub debug: Option<EmojiHitDebug>,
}

/// Timing and trie search breakdown for a single LM scoring stage inside [`EmojiTimingInfo`].
#[derive(Clone, Debug, PartialEq)]
pub struct EmojiPhaseTiming {
    /// Stage label (`"lm"`, `"assoc"`, or `"fallback"`).
    pub phase: &'static str,
    /// Combined prefill and scoring time in milliseconds.
    pub ms: f64,
    /// Prefix prefill duration in milliseconds.
    pub prefill_ms: f64,
    /// Trie scoring duration in milliseconds.
    pub score_ms: f64,
    /// Decoder steps executed in this stage.
    pub steps: usize,
    /// Batched model passes executed in this stage.
    pub passes: usize,
    /// Total node count in the scored token trie.
    pub nodes: usize,
    /// True if the stage snapshot hit the prefix cache.
    pub cache_hit: bool,
    /// Model rows evaluated during this stage.
    pub rows: usize,
}

/// Timing and model work breakdown for [`EmojiReply`].
#[derive(Clone, Debug, PartialEq)]
pub struct EmojiTimingInfo {
    /// Total call duration in milliseconds.
    pub total_ms: f64,
    /// Catalog keyword search duration in milliseconds.
    pub search_ms: f64,
    /// Active LM scoring stage timings.
    pub phases: Vec<EmojiPhaseTiming>,
    /// Low-level model work counters.
    pub work: Work,
}

/// Typed emoji ranking reply returned by [`Engine::emoji`].
#[derive(Clone, Debug, PartialEq)]
pub struct EmojiReply {
    /// Normalized query echoed from the request.
    pub query: String,
    /// Ranked emoji hits (up to `EmojiRequest::n`).
    pub results: Vec<EmojiHit>,
    /// Timing and work breakdown.
    pub timing: EmojiTimingInfo,
    /// Optional top-level debug metadata when `EmojiRequest::debug` is true.
    pub debug: Option<EmojiReplyDebug>,
}

impl Scored {
    fn new(eid: usize, lm: Option<f64>, bound: f64) -> Self {
        Scored { eid, lm, bound, quality: 0.0, m: None, src: "lm", assoc: None, assoc_bound: NEG_INF }
    }

    fn ctx_bound(&self) -> f64 {
        self.lm.unwrap_or(self.bound)
    }
}

/// Emoji state on top of an engine: data, spelling and trie caches.
#[derive(Debug)]
pub struct EmojiService {
    /// Loaded catalog and per-language keyword indexes.
    pub data: EmojiData,
    /// Default ranking parameters used when a request omits overrides.
    pub defaults: EmojiParams,
    paths: Lru<(Vec<u8>, &'static str), SpellingCache>,
    full_tries: Lru<(Vec<u8>, bool, bool, bool), std::rc::Rc<OwnedTrie>>,
    end_ids: Option<Vec<u32>>,
}

// Canonical token paths per emoji text (one cache per R and lead).
type SpellingCache = std::rc::Rc<std::cell::RefCell<HashMap<String, Vec<u32>>>>;
// A trie and the owner (candidate) of each of its items.
type OwnedTrie = (TokenTrie, Vec<usize>);
// `{emoji id: (exact lm, bound)}` and the candidates in first-item order.
type CandScores = (HashMap<usize, (Option<f64>, f64)>, Vec<usize>);

// Cache key of R for spellings: every R that ends in a word char shares one entry.
const WORD_R: &[u8] = b"<word-char R>";

impl EmojiService {
    /// Creates an emoji ranking service wrapping `data` and default parameters.
    pub fn new(data: EmojiData) -> Self {
        Self { data, defaults: EmojiParams::default(), paths: Lru::new(16), full_tries: Lru::new(8), end_ids: None }
    }

    fn end_ids(&mut self, vocab: &Vocab) -> Vec<u32> {
        self.end_ids
            .get_or_insert_with(|| {
                let n = u32::try_from(vocab.n_model).expect("vocab size fits in u32");
                (0..n)
                    .filter(|&i| {
                        let tb = vocab.tok(i);
                        !tb.is_empty()
                            && vocab.regular[i as usize]
                            && CONTINUATIONS
                                .iter()
                                .any(|s| tb.starts_with(s) || (tb.len() < s.len() && s.starts_with(tb)))
                    })
                    .collect()
            })
            .clone()
    }

    /// `(cache key for R, R's own token, text that precedes lead + emoji)`.
    pub fn head(vocab: &Vocab, rem: &[u8]) -> (Vec<u8>, Option<u32>, String) {
        if rem.is_empty() {
            return (Vec::new(), None, String::new());
        }
        let rtext = match utf8_split(rem) {
            Some((s, p)) if p.is_empty() => Some(s),
            _ => None,
        };
        let rid = vocab.id_of(rem);
        let word_end = rtext.as_ref().is_none_or(|t| t.chars().next_back().is_some_and(is_word_char));
        if word_end && rid.is_some() {
            return (WORD_R.to_vec(), rid, String::new());
        }
        (rem.to_vec(), None, rtext.unwrap_or_default())
    }

    /// Token path of R + lead + emoji for each emoji (canonical tokenization), or empty.
    pub fn spellings(&mut self, vocab: &Vocab, rem: &[u8], lead: &'static str, emojis: &[&str]) -> Vec<Vec<u32>> {
        let (rkey, rid, prefix) = Self::head(vocab, rem);
        let key = (rkey, lead);
        let cache = if let Some(c) = self.paths.get(&key) {
            c
        } else {
            let c = std::rc::Rc::new(std::cell::RefCell::new(HashMap::new()));
            self.paths.put(key, c.clone());
            c
        };
        let mut cache = cache.borrow_mut();
        let want_head: &[u8] = if rid.is_some() { b"" } else { rem };
        for &e in emojis {
            if !cache.contains_key(e) {
                let ids = vocab.encode(&format!("{prefix}{lead}{e}"));
                let mut want = want_head.to_vec();
                want.extend_from_slice(lead.as_bytes());
                want.extend_from_slice(e.as_bytes());
                let path = if vocab.decode_bytes(&ids) == want { ids } else { Vec::new() };
                cache.insert(e.to_owned(), path);
            }
        }
        emojis
            .iter()
            .map(|e| {
                let p = &cache[*e];
                if p.is_empty() {
                    return Vec::new();
                }
                let mut out: Vec<u32> = rid.into_iter().collect();
                out.extend_from_slice(p);
                out
            })
            .collect()
    }

    fn variants(e: &str, bare: bool) -> Vec<String> {
        let b: String = e.chars().filter(|&c| c != VS16).collect();
        if !bare || b == e || b.is_empty() { vec![e.to_owned()] } else { vec![e.to_owned(), b] }
    }

    /// Trie over every spelling (leads × variants) of the candidates; owner per item.
    pub fn build_trie(
        &mut self,
        vocab: &Vocab,
        rem: &[u8],
        lead_allowed: bool,
        cands: &[usize],
        end: bool,
        bare: bool,
    ) -> (TokenTrie, Vec<usize>) {
        let leads: &[&'static str] = if lead_allowed { &["", " "] } else { &[""] };
        let mut per: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
        for &lead in leads {
            let variants: Vec<(usize, String)> = cands
                .iter()
                .flat_map(|&c| Self::variants(&self.data.emojis[c], bare).into_iter().map(move |v| (c, v)))
                .collect();
            let refs: Vec<&str> = variants.iter().map(|v| v.1.as_str()).collect();
            let sp = self.spellings(vocab, rem, lead, &refs);
            for ((c, _), path) in variants.iter().zip(sp) {
                if !path.is_empty() {
                    per.entry(*c).or_default().push(path);
                }
            }
        }
        let mut trie = TokenTrie::new();
        let mut owner = Vec::new();
        for &c in cands {
            let mut paths: Vec<Vec<u32>> = per.remove(&c).unwrap_or_default();
            // set + sort by length (equal lengths: by tokens, where Python's set order is
            // arbitrary; only the float summation order can differ)
            paths.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
            paths.dedup();
            let mut kept: Vec<Vec<u32>> = Vec::new();
            for pth in paths {
                if !end && kept.iter().any(|k| pth.starts_with(k)) {
                    continue;
                }
                trie.add(&pth);
                kept.push(pth);
                owner.push(c);
            }
        }
        (trie, owner)
    }

    fn full_trie(
        &mut self,
        vocab: &Vocab,
        rem: &[u8],
        lead_allowed: bool,
        end: bool,
        bare: bool,
    ) -> std::rc::Rc<(TokenTrie, Vec<usize>)> {
        let (rkey, rid, _) = Self::head(vocab, rem);
        let key = (rkey, lead_allowed, end, bare);
        let hit = if let Some(h) = self.full_tries.get(&key) {
            h
        } else {
            let all: Vec<usize> = (0..self.data.emojis.len()).collect();
            let h = std::rc::Rc::new(self.build_trie(vocab, rem, lead_allowed, &all, end, bare));
            self.full_tries.put(key.clone(), h.clone());
            h
        };
        match rid {
            Some(r) if hit.0.children[0].first().is_some_and(|c| c.0 != r) => {
                let mut t = (*hit).clone();
                t.0.retarget_root(r);
                let t = std::rc::Rc::new(t);
                self.full_tries.put(key, t.clone());
                t
            }
            _ => hit,
        }
    }
}

#[derive(Clone, Copy)]
struct EmojiScoreInput<'a> {
    phase: &'static str,
    prefix: &'a [u32],
    rem: &'a [u8],
    lead_allowed: bool,
    cands: Option<&'a [usize]>,
    bonus: &'a HashMap<usize, f64>,
    n: usize,
    margin: Option<f64>,
}

type LmScores = (HashMap<usize, (Option<f64>, f64)>, Vec<usize>, EmojiPhaseTiming);

impl<M: LanguageModel> Engine<M> {
    /// Loads the emoji data (catalog + keyword tables).
    pub fn set_emoji_data(&mut self, data: EmojiData) {
        self.emoji = Some(EmojiService::new(data));
    }

    // `{emoji id: (exact lm or None, bound)}` for the candidates (None = whole catalog).
    fn emoji_lm_scores(&mut self, input: EmojiScoreInput<'_>, p: &EmojiParams, cancel: &dyn Fn() -> bool) -> LmScores {
        let t0 = Instant::now();
        let (snap, hit, prefilled) = self.snapshot(input.prefix);
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let svc = self.emoji.as_mut().expect("emoji service present in emoji_lm_scores");
        let tr = match input.cands {
            None => svc.full_trie(&self.vocab, input.rem, input.lead_allowed, p.end, p.bare),
            Some(c) => std::rc::Rc::new(svc.build_trie(&self.vocab, input.rem, input.lead_allowed, c, p.end, p.bare)),
        };
        let end_mode = if p.end { EndMode::NotContinued(svc.end_ids(&self.vocab)) } else { EndMode::None };
        let (trie, owner) = (&tr.0, &tr.1);
        let item_bonus: Vec<f64> = owner.iter().map(|c| input.bonus.get(c).copied().unwrap_or(0.0)).collect();
        let mut dec = ModelDecoder::new(&mut self.model, &snap, self.cfg.max_gen);
        let sc = score_trie(
            &mut dec,
            trie,
            owner,
            &item_bonus,
            input.n,
            &end_mode,
            cancel,
            p.max_steps.clamp(1, 256),
            input.margin.unwrap_or(p.margin),
        );
        let mut work = dec.work;
        work.prefill_tokens += prefilled;
        self.last_work.add(work);
        let mut out: HashMap<usize, (Option<f64>, f64)> = HashMap::new();
        let mut order = Vec::new();
        for (item, &c) in owner.iter().enumerate() {
            let ex = sc.exact[item];
            let (mut lm, bd) = *out.get(&c).unwrap_or_else(|| {
                order.push(c);
                &(None, NEG_INF)
            });
            if !ex.is_nan() {
                lm = Some(match lm {
                    None => ex,
                    Some(v) => logaddexp(v, ex),
                });
            }
            out.insert(c, (lm, py_max(bd, sc.bound[item])));
        }
        let score_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let phase = EmojiPhaseTiming {
            phase: input.phase,
            ms: prefill_ms + score_ms,
            prefill_ms,
            score_ms,
            steps: sc.steps,
            passes: sc.passes,
            nodes: trie.n_nodes(),
            cache_hit: hit,
            rows: work.rows,
        };
        (out, order, phase)
    }

    fn emoji_template(&mut self, query: &str, language: &str, template: usize) -> (Vec<u32>, Vec<u8>) {
        let header = self.lex.header(language, self.params.header_style);
        let q = query.trim_matches(is_space);
        let mut text = String::new();
        let t = TEMPLATES[template];
        let mut rest = t;
        while let Some(i) = rest.find('{') {
            text.push_str(&rest[..i]);
            let r = &rest[i..];
            if let Some(r2) = r.strip_prefix("{query}") {
                text.push_str(q);
                rest = r2;
            } else if let Some(r2) = r.strip_prefix("{header}") {
                text.push_str(&header);
                rest = r2;
            } else {
                text.push('{');
                rest = &r[1..];
            }
        }
        text.push_str(rest);
        let ids = self.vocab.encode(&text);
        let last = *ids.last().expect("templates are non-empty");
        (ids[..ids.len() - 1].to_vec(), self.vocab.tok(last).to_vec())
    }

    /// Searches and LM-ranks emoji candidates for `req`.
    pub fn emoji(&mut self, req: &EmojiRequest, cancel: &dyn Fn() -> bool) -> Result<EmojiReply, EngineError> {
        if self.emoji.is_none() {
            return Err(EngineError::Invalid("emoji data not loaded".into()));
        }
        self.last_work = Work::default();
        let t0 = Instant::now();
        let p = &req.params;
        let context: String = req.context.nfc().collect();
        let languages = self.lex.resolve(&req.languages)?;
        let words = query_words(&req.query, None);
        let mut phases = Vec::new();
        let mut scored: Vec<Scored>;
        let language = self.lex.detect(&context, &languages, "");
        let mut search_langs: Vec<String> = Vec::new();
        let push_uniq = |v: &mut Vec<String>, c: &str| {
            if !v.iter().any(|x| x == c) {
                v.push(c.to_owned());
            }
        };
        if req.languages.is_empty() {
            let q_lang = self.lex.detect(&format!("{context} {}", req.query), &languages, "");
            for c in [q_lang.as_str(), language.as_str(), "en"] {
                push_uniq(&mut search_langs, c);
            }
        } else {
            for c in languages.iter().map(String::as_str).chain(["en"]) {
                push_uniq(&mut search_langs, c);
            }
        }
        let mut name_langs = vec![language.clone()];
        for c in &search_langs {
            push_uniq(&mut name_langs, c);
        }
        let mut t_search = 0.0;
        let w = p.match_weight;
        let check = || if cancel() { Err(EngineError::Cancelled) } else { Ok(()) };
        if words.is_empty() {
            if p.lm {
                let (prefix, rem, lead) = self.emoji_context(&context, &language);
                let empty_bonus = HashMap::new();
                let (lms, order, ph) = self.emoji_lm_scores(
                    EmojiScoreInput {
                        phase: "lm",
                        prefix: &prefix,
                        rem: &rem,
                        lead_allowed: lead,
                        cands: None,
                        bonus: &empty_bonus,
                        n: req.n,
                        margin: None,
                    },
                    p,
                    cancel,
                );
                phases.push(ph);
                scored = order.iter().map(|c| Scored::new(*c, lms[c].0, lms[c].1)).collect();
            } else {
                scored = (0..self.emoji.as_ref().expect("emoji service validated non-none at entry").data.emojis.len())
                    .map(|c| Scored::new(c, None, 0.0))
                    .collect();
            }
        } else {
            let ts = Instant::now();
            let pen = self.params.penalties();
            let matches = if p.search {
                let data = &mut self.emoji.as_mut().expect("emoji service validated non-none at entry").data;
                search(data, &req.query, Some(&req.taps), &search_langs, p, pen)
            } else {
                Vec::new()
            };
            t_search = ts.elapsed().as_secs_f64() * 1000.0;
            scored = matches
                .iter()
                .map(|m| Scored {
                    quality: m.quality,
                    m: Some(m.clone()),
                    src: "match",
                    ..Scored::new(m.eid, None, NEG_INF)
                })
                .collect();
            let cands: Vec<usize> = matches.iter().map(|m| m.eid).collect();
            if p.lm && !matches.is_empty() {
                check()?;
                let (prefix, rem, lead) = self.emoji_context(&context, &language);
                let bonus: HashMap<usize, f64> = matches.iter().map(|m| (m.eid, w * m.quality)).collect();
                let (lms, _, ph) = self.emoji_lm_scores(
                    EmojiScoreInput {
                        phase: "lm",
                        prefix: &prefix,
                        rem: &rem,
                        lead_allowed: lead,
                        cands: Some(&cands),
                        bonus: &bonus,
                        n: req.n,
                        margin: None,
                    },
                    p,
                    cancel,
                );
                phases.push(ph);
                for sc in &mut scored {
                    (sc.lm, sc.bound) = lms.get(&sc.eid).copied().unwrap_or((None, NEG_INF));
                }
            }
            let tpl_idx = p.template.min(4);
            let mut template: Option<(Vec<u32>, Vec<u8>)> = None;
            if p.lm && ((p.assoc > 0.0 && !matches.is_empty()) || matches.len() < p.fallback_below) {
                let fb_lang = self.lex.detect(&req.query, &languages, "");
                template = Some(self.emoji_template(&req.query, &fb_lang, tpl_idx));
            }
            let complete = words.last().expect("else branch guarantees non-empty query words").0.chars().count()
                >= p.assoc_chars
                || matches.iter().any(|m| m.kinds.last() == Some(&"exact"));
            let use_assoc = p.assoc > 0.0 && !matches.is_empty() && complete;
            let need_fb = template.is_some()
                && p.fallback_n > 0
                && matches.len() < p.fallback_below
                && (complete || matches.is_empty());
            let mut fl: Option<CandScores> = None;
            if let Some((tp, trem)) = &template {
                if use_assoc && need_fb {
                    // few matches: one catalog pass gives both the association (a large bonus
                    // keeps the matches first, so exact) and the fallback
                    check()?;
                    let bonus: HashMap<usize, f64> = scored.iter().map(|sc| (sc.eid, 100.0)).collect();
                    let n = scored.len() + p.fallback_n;
                    let (l, order, ph) = self.emoji_lm_scores(
                        EmojiScoreInput {
                            phase: "assoc",
                            prefix: tp,
                            rem: trem,
                            lead_allowed: false,
                            cands: None,
                            bonus: &bonus,
                            n,
                            margin: Some(f64::INFINITY),
                        },
                        p,
                        cancel,
                    );
                    phases.push(ph);
                    for sc in &mut scored {
                        (sc.assoc, sc.assoc_bound) = l.get(&sc.eid).copied().unwrap_or((None, NEG_INF));
                    }
                    fl = Some((l, order));
                } else if use_assoc {
                    check()?;
                    let a = p.assoc;
                    let bonus: HashMap<usize, f64> =
                        scored.iter().map(|sc| (sc.eid, (sc.ctx_bound() + w * sc.quality) / a)).collect();
                    let (al, _, ph) = self.emoji_lm_scores(
                        EmojiScoreInput {
                            phase: "assoc",
                            prefix: tp,
                            rem: trem,
                            lead_allowed: false,
                            cands: Some(&cands),
                            bonus: &bonus,
                            n: req.n,
                            margin: None,
                        },
                        p,
                        cancel,
                    );
                    phases.push(ph);
                    for sc in &mut scored {
                        (sc.assoc, sc.assoc_bound) = al.get(&sc.eid).copied().unwrap_or((None, NEG_INF));
                    }
                }
                if need_fb {
                    let seen: HashSet<usize> = scored.iter().map(|sc| sc.eid).collect();
                    if fl.is_none() {
                        check()?;
                        let n = p.fallback_n + seen.len();
                        let empty_bonus = HashMap::new();
                        let (l, order, ph) = self.emoji_lm_scores(
                            EmojiScoreInput {
                                phase: "fallback",
                                prefix: tp,
                                rem: trem,
                                lead_allowed: false,
                                cands: None,
                                bonus: &empty_bonus,
                                n,
                                margin: None,
                            },
                            p,
                            cancel,
                        );
                        phases.push(ph);
                        fl = Some((l, order));
                    }
                    let (l, order) = fl.as_ref().expect("first-pass scores initialized when fl is None");
                    let mut fb: Vec<(usize, f64)> =
                        order.iter().filter_map(|c| l[c].0.filter(|_| !seen.contains(c)).map(|lm| (*c, lm))).collect();
                    sort_desc_by(&mut fb, |t| t.1);
                    fb.truncate(p.fallback_n);
                    scored.extend(
                        fb.into_iter().map(|(c, lm)| Scored { src: "fallback", ..Scored::new(c, Some(lm), lm) }),
                    );
                }
            }
        }
        check()?;
        let ranked = rank(scored, req.n, p);
        let mut results = Vec::with_capacity(ranked.len());
        for (sc, score) in ranked {
            let mut langs: Vec<String> = sc.m.as_ref().map_or_default(|m| vec![m.lang.clone()]);
            langs.extend(name_langs.iter().cloned());
            let svc = self.emoji.as_mut().expect("emoji service validated non-none at entry");
            let m = sc.m.as_ref();
            let debug = req.debug.then(|| EmojiHitDebug {
                src: sc.src,
                exact_lm: sc.lm.is_some(),
                bound: sc.bound,
                assoc: sc.assoc,
                kinds: m.map_or_default(|m| m.kinds.clone()),
                words: m.map_or_default(|m| m.words.clone()),
                lang: m.map_or_default(|m| m.lang.clone()),
            });
            results.push(EmojiHit {
                emoji: svc.data.emojis[sc.eid].clone(),
                name: svc.data.name(sc.eid, &langs),
                score,
                lm: p.lm.then(|| sc.ctx_bound()),
                quality: sc.quality,
                debug,
            });
        }
        let debug = req.debug.then(|| EmojiReplyDebug { language, params: p.clone() });
        Ok(EmojiReply {
            query: req.query.clone(),
            results,
            timing: EmojiTimingInfo {
                total_ms: t0.elapsed().as_secs_f64() * 1000.0,
                search_ms: t_search,
                phases,
                work: self.last_work,
            },
            debug,
        })
    }

    fn emoji_context(&mut self, context: &str, language: &str) -> (Vec<u32>, Vec<u8>, bool) {
        let (prefix, rem) = self.prepare_context(context, language, self.params.header_style);
        let lead = context.chars().next_back().is_some_and(|c| !is_space(c));
        (prefix, rem, lead)
    }
}

// Matches (or the empty-query catalog) by lm + weight × match (+ assoc), exactly scored ones
// first; then the fallback by its template lm, below every match (`EmojiService._rank`).
fn rank(scored: Vec<Scored>, n: usize, p: &EmojiParams) -> Vec<(Scored, f64)> {
    let w = p.match_weight;
    let score = |sc: &Scored| -> f64 {
        if !p.lm {
            return w * sc.quality;
        }
        let mut v = sc.ctx_bound() + w * sc.quality;
        if sc.src == "match" && (sc.assoc.is_some() || sc.assoc_bound > NEG_INF) {
            v += p.assoc * sc.assoc.unwrap_or(sc.assoc_bound);
        }
        v
    };
    let (mut main, fb): (Vec<Scored>, Vec<Scored>) = scored.into_iter().partition(|sc| sc.src != "fallback");
    if p.lm {
        main.sort_by(|a, b| {
            (b.lm.is_some())
                .cmp(&a.lm.is_some())
                .then(score(b).partial_cmp(&score(a)).unwrap_or(std::cmp::Ordering::Equal))
                .then(a.eid.cmp(&b.eid))
        });
    } else {
        main.sort_by(|a, b| {
            b.quality.partial_cmp(&a.quality).unwrap_or(std::cmp::Ordering::Equal).then(a.eid.cmp(&b.eid))
        });
    }
    let mut out: Vec<(Scored, f64)> = main.into_iter().take(n).map(|sc| (sc.clone(), score(&sc))).collect();
    let floor = out.iter().map(|x| x.1).fold(f64::INFINITY, |m, v| if v < m { v } else { m });
    if out.len() < n && !fb.is_empty() {
        let top = fb[0].lm.unwrap_or(0.0);
        let start = (if floor.is_finite() { floor } else { 0.0 }) - 1.0;
        let k = n - out.len();
        for sc in fb.into_iter().take(k) {
            let lm = sc.lm.unwrap_or(top);
            out.push((sc, start + (lm - top)));
        }
    }
    out
}
