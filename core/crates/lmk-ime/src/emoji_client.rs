//! Emoji catalog, lookups, recents, tone memory, query editor, and local search fallback.

use std::collections::{BTreeMap, HashMap, HashSet};

use lmk_core::unicode::{is_letter, is_mark, is_number};
use lmk_core::{Tap, TapSrc};
use lmk_num::LossyFrom;
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

// One emoji category in `shared/emoji/catalog.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct EmojiGroup {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) icon: String,
}

// One base emoji entry in `shared/emoji/catalog.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct CatalogEmoji {
    // Fully-qualified base emoji (no skin tone).
    #[serde(rename = "e")]
    pub(crate) emoji: String,
    // Group id.
    #[serde(rename = "g")]
    pub(crate) group: String,
    // CLDR short name.
    #[serde(rename = "n")]
    pub(crate) name: String,
    // Emoji version that introduced it.
    #[serde(rename = "v", default, skip_serializing_if = "Option::is_none")]
    pub(crate) version: Option<f64>,
    // Skin-tone variants: 5 (light..dark), or 25 for two people (5x5, row-major).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tones: Option<Vec<String>>,
    // Newest Emoji version among the tones, when newer than `version`.
    #[serde(rename = "tv", default, skip_serializing_if = "Option::is_none")]
    pub(crate) tones_version: Option<f64>,
}

// Top-level structure of `shared/emoji/catalog.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct EmojiCatalogData {
    pub(crate) version: String,
    pub(crate) groups: Vec<EmojiGroup>,
    pub(crate) emoji: Vec<CatalogEmoji>,
}

impl EmojiCatalogData {
    // Parses `shared/emoji/catalog.json` content.
    pub(crate) fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    // Non-empty NFC emoji strings in catalog presentation order.
    pub(crate) fn order(&self) -> Vec<String> {
        self.emoji.iter().filter(|it| !it.emoji.is_empty()).map(|it| it.emoji.nfc().collect()).collect()
    }
}

// One search or "for this message" emoji recommendation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct EmojiResult {
    #[serde(rename = "e")]
    pub(crate) emoji: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) lm: Option<f64>,
    #[serde(rename = "match", default, skip_serializing_if = "Option::is_none")]
    pub(crate) match_score: Option<f64>,
}

// Lookup key: an emoji without VS16 presentation selectors (`\u{FE0F}`).
pub(crate) fn emoji_key(e: &str) -> String {
    e.replace('\u{FE0F}', "")
}

// True if `e` contains a Fitzpatrick skin-tone modifier (`U+1F3FB..=U+1F3FF`).
pub(crate) fn has_tone(e: &str) -> bool {
    e.chars().any(|c| ('\u{1F3FB}'..='\u{1F3FF}').contains(&c))
}

// Filters `data` to emoji supported up to `max_version` (`None` keeps all).
// Emoji newer than `max_version` are dropped; tones newer than `max_version` are stripped
// while keeping the base emoji.
pub(crate) fn supported_catalog(data: &EmojiCatalogData, max_version: Option<f64>) -> EmojiCatalogData {
    let Some(max_v) = max_version else {
        return data.clone();
    };
    let mut emoji = Vec::with_capacity(data.emoji.len());
    let mut used = HashSet::new();
    for it in &data.emoji {
        if it.version.unwrap_or(0.0) > max_v {
            continue;
        }
        let item = if it.tones.is_some() && it.tones_version.or(it.version).unwrap_or(0.0) > max_v {
            CatalogEmoji {
                emoji: it.emoji.clone(),
                group: it.group.clone(),
                name: it.name.clone(),
                version: it.version,
                tones: None,
                tones_version: None,
            }
        } else {
            it.clone()
        };
        used.insert(item.group.clone());
        emoji.push(item);
    }
    let groups = data.groups.iter().filter(|g| used.contains(&g.id)).cloned().collect();
    EmojiCatalogData { version: data.version.clone(), groups, emoji }
}

// Pre-parsed localized emoji keyword table (`emoji_key -> folded search terms`), built on a
// background thread so installing it into `EmojiIndex` does zero disk I/O, JSON parsing,
// or Unicode normalization under the foreground mutex.
#[derive(Clone, Debug, Default)]
pub(crate) struct ParsedEmojiKeywords {
    entries: Vec<(String, Vec<String>)>,
}

impl ParsedEmojiKeywords {
    // Extracts and folds localized names and keywords from a parsed keyword table.
    pub(crate) fn from_keywords(table: &lmk_search::emoji::EmojiLangKeywords) -> Self {
        let mut entries = Vec::with_capacity(table.len());
        for (raw_e, entry) in table {
            let mut terms: Vec<String> = Vec::new();
            let f = fold_emoji(&entry.name);
            if !f.is_empty() {
                terms.push(f);
            }
            for kw in &entry.keywords {
                let f = fold_emoji(kw);
                if !f.is_empty() && !terms.contains(&f) {
                    terms.push(f);
                }
            }
            if !terms.is_empty() {
                entries.push((emoji_key(raw_e), terms));
            }
        }
        Self { entries }
    }

    // Parses and folds a raw `keywords/<code>.json` string off the foreground thread.
    pub(crate) fn from_json(raw_json: &str) -> Option<Self> {
        serde_json::from_str::<lmk_search::emoji::EmojiLangKeywords>(raw_json)
            .ok()
            .map(|table| Self::from_keywords(&table))
    }
}

// Catalog lookups: groups in order, any emoji (base or tone variant) -> its entry,
// plus optional per-language localized CLDR names & keywords (`shared/emoji/keywords/<code>.json`).
#[derive(Clone, Debug)]
pub(crate) struct EmojiIndex {
    all: Vec<CatalogEmoji>,
    entries: HashMap<String, usize>,
    folded: Vec<String>,
    // Per-language localized folded search terms per catalog emoji index (`code -> idx -> terms`).
    localized: HashMap<String, HashMap<usize, Vec<String>>>,
}

impl EmojiIndex {
    // Builds an index over `data`.
    pub(crate) fn new(data: &EmojiCatalogData) -> Self {
        let all = data.emoji.clone();
        let mut entries = HashMap::with_capacity(all.len() * 2);
        let mut folded = Vec::with_capacity(all.len());

        for (i, it) in all.iter().enumerate() {
            entries.insert(emoji_key(&it.emoji), i);
            if let Some(tones) = &it.tones {
                for t in tones {
                    entries.insert(emoji_key(t), i);
                }
            }
            folded.push(fold_emoji(&it.name));
        }

        Self { all, entries, folded, localized: HashMap::new() }
    }

    // Installs a pre-parsed localized keyword table (zero disk I/O, JSON parsing, or folding).
    pub(crate) fn add_parsed_keywords(&mut self, code: &str, parsed: &ParsedEmojiKeywords) {
        let mut per_idx: HashMap<usize, Vec<String>> = HashMap::with_capacity(parsed.entries.len());
        for (key, terms) in &parsed.entries {
            if let Some(&idx) = self.entries.get(key) {
                per_idx.insert(idx, terms.clone());
            }
        }
        self.localized.insert(code.to_owned(), per_idx);
    }

    // Localized folded terms for catalog index `i` across `languages` (falling back to all loaded
    // languages when `languages` is empty).
    fn localized_terms<'a>(&'a self, i: usize, languages: &[String]) -> Vec<&'a str> {
        let mut out = Vec::new();
        if languages.is_empty() {
            for map in self.localized.values() {
                if let Some(ts) = map.get(&i) {
                    out.extend(ts.iter().map(String::as_str));
                }
            }
        } else {
            for code in languages {
                if let Some(ts) = self.localized.get(code.as_str()).and_then(|m| m.get(&i)) {
                    out.extend(ts.iter().map(String::as_str));
                }
            }
            if !languages.iter().any(|c| c == "en")
                && let Some(ts) = self.localized.get("en").and_then(|m| m.get(&i))
            {
                out.extend(ts.iter().map(String::as_str));
            }
        }
        out
    }

    // All base emoji in catalog order.
    pub(crate) fn all(&self) -> &[CatalogEmoji] {
        &self.all
    }

    // The entry of a base emoji or of one of its tone variants (ignoring VS16 differences).
    pub(crate) fn entry(&self, e: &str) -> Option<&CatalogEmoji> {
        self.entries.get(&emoji_key(e)).map(|&i| &self.all[i])
    }

    // The base (tone-free, as in the catalog) of `e`; `e` itself when unknown.
    pub(crate) fn base<'a>(&'a self, e: &'a str) -> &'a str {
        self.entry(e).map_or(e, |it| it.emoji.as_str())
    }

    // Folded CLDR short name of the `i`-th catalog emoji.
    pub(crate) fn folded_name(&self, i: usize) -> &str {
        self.folded.get(i).map_or("", String::as_str)
    }
}

// ---------- recents ----------

// Maximum number of recent emoji kept.
pub(crate) const RECENTS_MAX: usize = 40;

// Most recent first; one entry per base emoji (the latest tone wins); capped to `max`.
pub(crate) fn push_recent<F, S>(list: &[String], e: &str, base_of: F, max: usize) -> Vec<String>
where
    F: Fn(&str) -> S,
    S: AsRef<str>,
{
    if max == 0 {
        return Vec::new();
    }
    let b = base_of(e);
    let b_str = b.as_ref();
    let mut out = Vec::with_capacity((list.len() + 1).min(max));
    out.push(e.to_owned());
    for x in list {
        if out.len() >= max {
            break;
        }
        if x != e && base_of(x).as_ref() != b_str {
            out.push(x.clone());
        }
    }
    out
}

// Recently used emoji list (most recent first, deduplicated per base emoji).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Recents {
    items: Vec<String>,
    max: usize,
}

impl Default for Recents {
    fn default() -> Self {
        Self::new(RECENTS_MAX)
    }
}

impl Recents {
    // Creates an empty recents list capped at `max`.
    pub(crate) fn new(max: usize) -> Self {
        Self { items: Vec::new(), max }
    }

    // Creates a recents list from existing items (drops empty strings, caps to `max`).
    pub(crate) fn from_items(items: Vec<String>, max: usize) -> Self {
        let items = items.into_iter().filter(|s| !s.is_empty()).take(max).collect();
        Self { items, max }
    }

    // Current recent emoji, most recent first.
    pub(crate) fn list(&self) -> &[String] {
        &self.items
    }

    // Records `e` as most recent, deduplicating by `base_of`.
    pub(crate) fn add<F, S>(&mut self, e: &str, base_of: F)
    where
        F: Fn(&str) -> S,
        S: AsRef<str>,
    {
        self.items = push_recent(&self.items, e, base_of, self.max);
    }

    // Records `e` as most recent, deduplicating by catalog base emoji in `index`.
    pub(crate) fn add_with_index(&mut self, e: &str, index: &EmojiIndex) {
        self.add(e, |x| index.base(x).to_owned());
    }

    // Records `e` using identity base lookup.
    pub(crate) fn add_raw(&mut self, e: &str) {
        self.add(e, str::to_owned);
    }
}

// ---------- remembered skin tones ----------

// Remembered skin-tone variant per base emoji (`base -> variant`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ToneMemory {
    map: BTreeMap<String, String>,
}

impl ToneMemory {
    // Creates a tone memory from an existing map.
    pub(crate) fn from_map(map: HashMap<String, String>) -> Self {
        Self { map: map.into_iter().collect() }
    }

    // Remembers `variant` for `base`; picking `base` itself forgets the preference.
    pub(crate) fn set(&mut self, base: &str, variant: &str) {
        if variant == base {
            self.map.remove(base);
        } else {
            self.map.insert(base.to_owned(), variant.to_owned());
        }
    }

    // What to show / insert for `it`: the remembered variant when it is still a valid tone of `it`.
    pub(crate) fn display<'a>(&'a self, it: &'a CatalogEmoji) -> &'a str {
        if let Some(v) = self.map.get(&it.emoji)
            && it.tones.as_ref().is_some_and(|ts| ts.iter().any(|t| t == v))
        {
            return v.as_str();
        }
        it.emoji.as_str()
    }
}

// Display form of any emoji: a base emoji gets its remembered tone; an already-toned or unknown
// emoji stays unchanged.
pub(crate) fn with_tone<'a>(index: &'a EmojiIndex, tones: &'a ToneMemory, e: &'a str) -> &'a str {
    if has_tone(e) {
        return e;
    }
    if let Some(it) = index.entry(e)
        && emoji_key(&it.emoji) == emoji_key(e)
    {
        return tones.display(it);
    }
    e
}

// ---------- tone popup geometry ----------

// One cell in the skin-tone picker popup (`row 0` = bottom, next to the finger).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ToneCell {
    pub(crate) emoji: String,
    pub(crate) col: usize,
    pub(crate) row: usize,
}

// Layout of the tone popup: `[base, 5 tones]` in row 0; two-person emoji (25 tones) place the
// base at `(0, 0)` and the 5×5 grid above (rows `5..=1` top-down for person 1, cols `0..=4` for person 2).
pub(crate) fn tone_cells(it: &CatalogEmoji) -> Vec<ToneCell> {
    let tones = it.tones.as_deref().unwrap_or(&[]);
    if tones.len() == 25 {
        let mut out = Vec::with_capacity(26);
        out.push(ToneCell { emoji: it.emoji.clone(), col: 0, row: 0 });
        for (i, t) in tones.iter().enumerate() {
            out.push(ToneCell { emoji: t.clone(), col: i % 5, row: 5 - (i / 5) });
        }
        return out;
    }
    let mut out = Vec::with_capacity(1 + tones.len());
    out.push(ToneCell { emoji: it.emoji.clone(), col: 0, row: 0 });
    for (i, t) in tones.iter().enumerate() {
        out.push(ToneCell { emoji: t.clone(), col: i + 1, row: 0 });
    }
    out
}

// ---------- search field ----------

fn exact_tap(ch: char) -> Tap {
    Tap::new(vec![(ch, 0.0)], TapSrc::Exact)
}

// Emoji search field editor: stores `(char, Tap)` pairs with a code-point caret.
#[derive(Clone, Debug, Default)]
pub(crate) struct QueryEditor {
    chars: Vec<(char, Tap)>,
    pos: usize,
}

impl QueryEditor {
    // Creates an empty query editor.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    // Current query text.
    pub(crate) fn text(&self) -> String {
        self.chars.iter().map(|(c, _)| *c).collect()
    }

    // Caret position as a UTF-16 code-unit index into `Self::text`.
    pub(crate) fn caret_utf16(&self) -> usize {
        self.chars[..self.pos].iter().map(|(c, _)| c.len_utf16()).sum()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.chars.len()
    }

    // True when the query is empty.
    pub(crate) fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    // One tap per code point; spaces (and chars typed without a tap) are exact taps.
    pub(crate) fn taps(&self) -> Vec<Tap> {
        self.chars.iter().map(|(ch, tap)| if *ch == ' ' { exact_tap(' ') } else { tap.clone() }).collect()
    }

    // Inserts typed text at the caret (NFC normalised; `\n`, `\r`, `\t` stripped; single char
    // uses `tap` if given, multi-char text gets exact taps).
    pub(crate) fn type_str(&mut self, s: &str, tap: Option<Tap>) {
        let cps: Vec<char> = s.nfc().filter(|&c| !matches!(c, '\n' | '\r' | '\t')).collect();
        if cps.is_empty() {
            return;
        }
        let add: Vec<(char, Tap)> = if cps.len() == 1
            && let Some(t) = tap
        {
            vec![(cps[0], t)]
        } else {
            cps.into_iter().map(|ch| (ch, exact_tap(ch))).collect()
        };
        let added = add.len();
        self.chars.splice(self.pos..self.pos, add);
        self.pos += added;
    }

    // Deletes one code point before the caret.
    pub(crate) fn backspace(&mut self) -> bool {
        if self.pos == 0 {
            return false;
        }
        self.pos -= 1;
        self.chars.remove(self.pos);
        true
    }

    #[cfg(test)]
    pub(crate) fn delete_forward(&mut self) -> bool {
        if self.pos >= self.chars.len() {
            return false;
        }
        self.chars.remove(self.pos);
        true
    }

    // Deletes back to the previous word start (spaces first, then non-spaces).
    pub(crate) fn delete_word_back(&mut self) -> bool {
        let mut i = self.pos;
        while i > 0 && self.chars[i - 1].0 == ' ' {
            i -= 1;
        }
        while i > 0 && self.chars[i - 1].0 != ' ' {
            i -= 1;
        }
        if i == self.pos {
            return false;
        }
        self.chars.drain(i..self.pos);
        self.pos = i;
        true
    }

    // Moves the caret by `n` code points (clamped to `0..=len`).
    pub(crate) fn step(&mut self, n: isize) {
        self.pos = self.pos.saturating_add_signed(n).min(self.chars.len());
    }

    // Empties the query and resets the caret to 0.
    pub(crate) fn clear(&mut self) {
        self.chars.clear();
        self.pos = 0;
    }
}

// ---------- local provider ----------

// Case- and accent-folded text for emoji name matching (lower-case, NFD without `\p{M}`,
// ligatures `ß/œ/æ` expanded, and Romanian `ș/ț/ş/ţ` folded to `s/t`).
pub(crate) fn fold_emoji(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.to_lowercase().nfd() {
        if is_mark(c) {
            continue;
        }
        match c {
            'ß' => out.push_str("ss"),
            'œ' => out.push_str("oe"),
            'æ' => out.push_str("ae"),
            'ș' | 'ş' => out.push('s'),
            'ț' | 'ţ' => out.push('t'),
            _ => out.push(c),
        }
    }
    out
}

fn split_words(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c: char| !(is_letter(c) || is_number(c))).filter(|w| !w.is_empty())
}

const STOPWORDS: &[&str] = &[
    "and", "the", "for", "with", "you", "are", "was", "but", "not", "all", "any", "can", "her", "his", "our", "out",
    "one", "too", "this", "that", "have", "from", "they", "will", "what", "just", "like", "get", "got", "its", "it's",
    "lets", "let's", "there", "here", "then", "than", "some", "very",
];

// Emoji often used without context: the local "for this message" tail.
pub(crate) const POPULAR: &[&str] = &[
    "😂", "❤️", "🤣", "😍", "😊", "🙏", "👍", "😭", "🥰", "😘", "🔥", "🎉", "😁", "😉", "👏", "💯", "✨", "🥺", "😅",
    "🙂", "😎", "🤔", "😢", "💪",
];

#[inline]
fn round3(x: f64) -> f64 {
    ((x * 1000.0) + 0.5).floor() / 1000.0
}

fn score_phrase(phrase: &str, words: &[&str]) -> Option<f64> {
    let name_words: Vec<&str> = split_words(phrase).collect();
    let mut m = 0.0_f64;
    for &w in words {
        if name_words.contains(&w) {
            continue;
        }
        if name_words.iter().any(|x| x.starts_with(w)) {
            m -= 0.5;
        } else if phrase.contains(w) {
            m -= 1.5;
        } else {
            return None;
        }
    }
    m -= 0.05 * f64::lossy_from(name_words.len().saturating_sub(words.len()));
    Some(m)
}

// Local search (fallback / lexicon-only mode): matches catalog short names and localized
// keywords for `languages`; whole words beat prefixes beat substrings; recently used emoji get
// a boost; ties keep catalog order.
pub(crate) fn local_search_for_langs<S: AsRef<str>>(
    index: &EmojiIndex,
    query: &str,
    recents: &[S],
    languages: &[String],
    n: usize,
) -> Vec<EmojiResult> {
    let folded_q = fold_emoji(query);
    let words: Vec<&str> = split_words(&folded_q).collect();
    if words.is_empty() || n == 0 {
        return Vec::new();
    }
    let mut recent_rank: HashMap<&str, usize> = HashMap::with_capacity(recents.len());
    for (i, e) in recents.iter().enumerate() {
        recent_rank.insert(index.base(e.as_ref()), i);
    }
    let mut scored: Vec<(usize, f64)> = Vec::new();
    for (i, it) in index.all().iter().enumerate() {
        let mut best: Option<f64> = score_phrase(index.folded_name(i), &words);
        for term in index.localized_terms(i, languages) {
            if let Some(m) = score_phrase(term, &words) {
                // Slight preference for primary name over secondary keyword while keeping strong exact matches high.
                let adjusted = m - 0.1;
                best = Some(match best {
                    Some(b) if b >= adjusted => b,
                    _ => adjusted,
                });
            }
        }
        let Some(m) = best else {
            continue;
        };
        let boost = match recent_rank.get(it.emoji.as_str()) {
            None => 0.0,
            Some(&r) => 1.0 + 1.0 / (1.0 + f64::lossy_from(r)),
        };
        scored.push((i, round3(m + boost)));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored
        .into_iter()
        .take(n)
        .map(|(i, score)| {
            let it = &index.all()[i];
            EmojiResult {
                emoji: it.emoji.clone(),
                name: Some(it.name.clone()),
                score: Some(score),
                lm: None,
                match_score: Some(score),
            }
        })
        .collect()
}

// Local "for this message": emoji named by the last words of `context` (in catalog English or
// localized keywords for `languages`), then `recents`, then `POPULAR`, deduplicated by base emoji.
pub(crate) fn local_for_message_for_langs<S: AsRef<str>>(
    index: &EmojiIndex,
    context: &str,
    recents: &[S],
    languages: &[String],
    n: usize,
) -> Vec<EmojiResult> {
    let mut out: Vec<EmojiResult> = Vec::with_capacity(n);
    let mut seen: HashSet<String> = HashSet::with_capacity(n);

    let mut push = |e: &str, score: f64| {
        if out.len() >= n {
            return;
        }
        let it = index.entry(e);
        let b = it.map_or(e, |x| x.emoji.as_str());
        if !seen.insert(b.to_owned()) {
            return;
        }
        out.push(EmojiResult {
            emoji: b.to_owned(),
            name: it.map(|x| x.name.clone()),
            score: Some(round3(score)),
            lm: None,
            match_score: None,
        });
    };

    let folded_ctx = fold_emoji(context);
    let filtered: Vec<&str> =
        split_words(&folded_ctx).filter(|w| w.chars().count() >= 3 && !STOPWORDS.contains(w)).collect();
    let start = filtered.len().saturating_sub(6);
    for (k, &w) in filtered[start..].iter().rev().enumerate() {
        let w_len = w.chars().count();
        let word_hit = |phrase: &str| {
            split_words(phrase)
                .any(|x| x == w || (w_len >= 4 && x.starts_with(w)) || (x.chars().count() >= 5 && w.starts_with(x)))
        };
        for (i, it) in index.all().iter().enumerate() {
            let hit = word_hit(index.folded_name(i)) || index.localized_terms(i, languages).into_iter().any(word_hit);
            if hit {
                push(&it.emoji, -1.0 - f64::lossy_from(k));
            }
        }
    }
    for (i, e) in recents.iter().enumerate() {
        push(e.as_ref(), -8.0 - f64::lossy_from(i) * 0.1);
    }
    for (i, &e) in POPULAR.iter().enumerate() {
        push(e, -14.0 - f64::lossy_from(i) * 0.1);
    }
    out
}

// Answers an emoji request locally: non-empty query -> `local_search_for_langs`, empty query ->
// `local_for_message_for_langs`. Result count `n` defaults to 48 when 0 and is clamped to `1..=96`.
pub(crate) fn answer_locally_for_langs<S: AsRef<str>>(
    index: &EmojiIndex,
    context: &str,
    query: &str,
    recents: &[S],
    languages: &[String],
    n: usize,
) -> Vec<EmojiResult> {
    let cap = if n == 0 { 48 } else { n }.clamp(1, 96);
    if query.trim().is_empty() {
        local_for_message_for_langs(index, context, recents, languages, cap)
    } else {
        local_search_for_langs(index, query, recents, languages, cap)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;

    use lmk_core::{Tap, TapSrc};

    use super::*;

    fn shared_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").join("shared")
    }

    fn emoji_catalog() -> &'static EmojiCatalogData {
        static CAT: OnceLock<EmojiCatalogData> = OnceLock::new();
        CAT.get_or_init(|| {
            let raw = std::fs::read_to_string(shared_dir().join("emoji/catalog.json"))
                .expect("read shared/emoji/catalog.json");
            EmojiCatalogData::from_json(&raw).expect("parse emoji catalog")
        })
    }

    fn emoji_index() -> &'static EmojiIndex {
        static IDX: OnceLock<EmojiIndex> = OnceLock::new();
        IDX.get_or_init(|| EmojiIndex::new(emoji_catalog()))
    }

    const WAVE: &str = "\u{1F44B}";
    const HANDSHAKE: &str = "\u{1F91D}";
    const HEART: &str = "\u{2764}\u{FE0F}";
    const FAMILY: &str = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}\u{1F466}";

    fn touch_tap(ch: char) -> Tap {
        Tap::new(vec![(ch, 0.8_f64.ln()), ('x', 0.2_f64.ln())], TapSrc::Touch)
    }

    fn exact_tap(ch: char) -> Tap {
        Tap::new(vec![(ch, 0.0)], TapSrc::Exact)
    }

    #[test]
    fn emoji_catalog_structure_and_tones() {
        let cat = emoji_catalog();
        let idx = emoji_index();

        assert_eq!(cat.version, "16.0");
        let group_ids: Vec<&str> = cat.groups.iter().map(|g| g.id.as_str()).collect();
        assert_eq!(
            group_ids,
            vec!["smileys", "people", "animals", "food", "travel", "activities", "objects", "symbols", "flags"]
        );
        assert_eq!(cat.groups[0].id, "smileys");
        assert_eq!(cat.groups[0].name, "Smileys & Emotion");
        assert_eq!(cat.groups[0].icon, "\u{1F600}");
        for g in &cat.groups {
            assert!(idx.entry(&g.icon).is_some(), "missing icon for {}", g.id);
        }

        assert_eq!(cat.emoji.len(), 1906);
        assert_eq!(cat.emoji[0].emoji, "\u{1F600}");
        let mut last = 0usize;
        let mut variants = 0usize;
        for it in &cat.emoji {
            let g = group_ids.iter().position(|&id| id == it.group).unwrap();
            assert!(g >= last);
            last = g;
            assert!(!has_tone(&it.emoji));
            if let Some(tones) = &it.tones {
                assert!(tones.len() == 5 || tones.len() == 25);
                variants += tones.len();
            }
        }
        assert_eq!(cat.emoji.len() + variants, 3781);
        assert_ne!(idx.entry("\u{1F3FB}").map(|e| e.emoji.as_str()), Some("\u{1F3FB}"));

        let tones_cp = [0x1F3FB, 0x1F3FC, 0x1F3FD, 0x1F3FE, 0x1F3FF];
        let expected_wave_tones: Vec<String> =
            tones_cp.iter().map(|&t| format!("{WAVE}{}", char::from_u32(t).unwrap())).collect();
        assert_eq!(idx.entry(WAVE).unwrap().tones.as_ref().unwrap(), &expected_wave_tones);

        let hs = idx.entry(HANDSHAKE).unwrap().tones.as_ref().unwrap();
        assert_eq!(hs.len(), 25);
        assert_eq!(hs[0], "\u{1F91D}\u{1F3FB}");
        assert_eq!(hs[1], "\u{1FAF1}\u{1F3FB}\u{200D}\u{1FAF2}\u{1F3FC}");
        assert_eq!(hs[24], "\u{1F91D}\u{1F3FF}");
        assert!(idx.entry(FAMILY).unwrap().tones.is_none());
    }

    #[test]
    fn emoji_index_lookups_and_supported_catalog() {
        let cat = emoji_catalog();
        let idx = emoji_index();

        assert_eq!(idx.base("\u{1F44B}\u{1F3FD}"), WAVE);
        assert_eq!(idx.base("\u{1FAF1}\u{1F3FB}\u{200D}\u{1FAF2}\u{1F3FC}"), HANDSHAKE);
        assert_eq!(idx.entry("\u{2764}").unwrap().emoji, HEART);
        assert_eq!(emoji_key(HEART), "\u{2764}");
        assert_eq!(idx.base("not an emoji"), "not an emoji");

        assert_eq!(supported_catalog(cat, None), *cat);
        let old = supported_catalog(cat, Some(13.0));
        assert!(old.emoji.iter().all(|it| it.version.unwrap_or(0.0) <= 13.0));
        assert!(old.emoji.len() < cat.emoji.len());
        let hs = old.emoji.iter().find(|it| it.emoji == HANDSHAKE).unwrap();
        assert!(hs.tones.is_none());
        let w = old.emoji.iter().find(|it| it.emoji == WAVE).unwrap();
        assert_eq!(w.tones.as_ref().unwrap().len(), 5);
        assert_eq!(old.groups.len(), 9);
    }

    #[test]
    fn emoji_recents_and_tone_memory_and_tone_cells() {
        let idx = emoji_index();
        let base = |e: &str| idx.base(e).to_owned();

        let mut l: Vec<String> = Vec::new();
        l = push_recent(&l, "\u{1F600}", base, RECENTS_MAX);
        l = push_recent(&l, WAVE, base, RECENTS_MAX);
        l = push_recent(&l, "\u{1F600}", base, RECENTS_MAX);
        assert_eq!(l, vec!["\u{1F600}", WAVE]);
        l = push_recent(&l, "\u{1F44B}\u{1F3FD}", base, RECENTS_MAX);
        assert_eq!(l, vec!["\u{1F44B}\u{1F3FD}", "\u{1F600}"]);

        let many: Vec<&str> = emoji_catalog().emoji.iter().take(60).map(|it| it.emoji.as_str()).collect();
        let mut big: Vec<String> = Vec::new();
        for &e in &many {
            big = push_recent(&big, e, base, RECENTS_MAX);
        }
        assert_eq!(big.len(), RECENTS_MAX);
        assert_eq!(big[0], *many.last().unwrap());

        let local_idx = EmojiIndex::new(emoji_catalog());
        let mut r = Recents::new(3);
        r.add_with_index(HEART, &local_idx);
        r.add_with_index(WAVE, &local_idx);
        assert_eq!(r.list(), &[WAVE, HEART]);
        assert_eq!(Recents::from_items(vec![String::new(), HEART.into()], RECENTS_MAX).list(), &[HEART]);

        let mut t = ToneMemory::default();
        let wave = idx.entry(WAVE).unwrap();
        assert_eq!(t.display(wave), WAVE);
        t.set(WAVE, "\u{1F44B}\u{1F3FE}");
        assert_eq!(t.display(wave), "\u{1F44B}\u{1F3FE}");
        t.set(WAVE, WAVE);
        assert_eq!(t.display(wave), WAVE);

        let mut t2 = ToneMemory::default();
        t2.set(WAVE, "\u{1F44B}\u{1F3FB}");
        assert_eq!(with_tone(idx, &t2, WAVE), "\u{1F44B}\u{1F3FB}");
        assert_eq!(with_tone(idx, &t2, "\u{1F44B}\u{1F3FF}"), "\u{1F44B}\u{1F3FF}");
        assert_eq!(with_tone(idx, &t2, HEART), HEART);
        assert_eq!(with_tone(idx, &t2, "x"), "x");
        let stale = ToneMemory::from_map([(WAVE.to_owned(), HEART.to_owned())].into_iter().collect());
        assert_eq!(stale.display(wave), WAVE);

        let one = tone_cells(wave);
        let coords: Vec<(usize, usize)> = one.iter().map(|c| (c.col, c.row)).collect();
        assert_eq!(coords, vec![(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]);
        assert_eq!(one[0].emoji, WAVE);

        let hs = idx.entry(HANDSHAKE).unwrap();
        let two = tone_cells(hs);
        assert_eq!(two.len(), 26);
        assert_eq!(two[0], ToneCell { emoji: HANDSHAKE.to_owned(), col: 0, row: 0 });
        assert_eq!(two[5], ToneCell { emoji: hs.tones.as_ref().unwrap()[4].clone(), col: 4, row: 5 });
        assert_eq!(two[25], ToneCell { emoji: "\u{1F91D}\u{1F3FF}".to_owned(), col: 4, row: 1 });
    }

    #[test]
    fn emoji_query_editor_operations_and_utf16_caret() {
        let mut q = QueryEditor::new();
        q.type_str("p", Some(touch_tap('p')));
        q.type_str("i", Some(touch_tap('i')));
        q.type_str(" ", Some(touch_tap(' ')));
        q.type_str("z", Some(touch_tap('z')));
        assert_eq!(q.text(), "pi z");
        assert_eq!(q.taps(), vec![touch_tap('p'), touch_tap('i'), exact_tap(' '), touch_tap('z')]);
        assert_eq!(q.caret_utf16(), 4);

        let mut q = QueryEditor::new();
        for c in "red heart".chars() {
            q.type_str(&c.to_string(), Some(touch_tap(c)));
        }
        assert!(q.delete_word_back());
        assert_eq!(q.text(), "red ");
        assert!(q.delete_word_back());
        assert_eq!(q.text(), "");
        assert!(!q.backspace());

        for c in "cat".chars() {
            q.type_str(&c.to_string(), Some(touch_tap(c)));
        }
        q.step(-1);
        q.type_str("r", Some(touch_tap('r')));
        assert_eq!(q.text(), "cart");
        assert_eq!(q.caret_utf16(), 3);
        assert!(q.backspace());
        assert_eq!(q.text(), "cat");
        q.step(-3);
        assert!(q.delete_forward());
        assert_eq!(q.text(), "at");
        q.step(-5);
        assert_eq!(q.caret_utf16(), 0);
        q.step(99);
        assert_eq!(q.caret_utf16(), 2);
        q.clear();
        assert_eq!(q.text(), "");
        assert_eq!(q.caret_utf16(), 0);
        assert!(q.taps().is_empty());

        let mut q = QueryEditor::new();
        q.type_str("ş\n\u{1D4B3}a", None);
        assert_eq!(q.text(), "ş\u{1D4B3}a");
        assert_eq!(q.len(), 3);
        assert_eq!(q.caret_utf16(), 4);
        assert_eq!(q.taps(), vec![exact_tap('ş'), exact_tap('\u{1D4B3}'), exact_tap('a')]);
        q.step(-1);
        assert_eq!(q.caret_utf16(), 3);
    }

    #[test]
    fn emoji_local_search_and_for_message() {
        let idx = emoji_index();
        let empty_recents: &[&str] = &[];

        assert_eq!(fold_emoji("Piñata ÉTÉ"), "pinata ete");
        let piz = local_search_for_langs(idx, "piz", empty_recents, &[], 5);
        assert_eq!(piz[0].emoji, "\u{1F355}");
        assert_eq!(piz[0].score, Some(-0.5));
        assert_eq!(local_search_for_langs(idx, "PIZZA", empty_recents, &[], 5)[0].emoji, "\u{1F355}");
        assert_eq!(local_search_for_langs(idx, "pinata", empty_recents, &[], 5)[0].emoji, "\u{1FA85}");

        let red = local_search_for_langs(idx, "red heart", empty_recents, &[], 10);
        assert_eq!(red[0].emoji, HEART);
        assert!(red.iter().all(|r| {
            let n = r.name.as_deref().unwrap();
            n.contains("red") && n.contains("heart")
        }));
        assert!(local_search_for_langs(idx, "cat", empty_recents, &[], 3).iter().any(|r| r.emoji == "\u{1F408}"));
        assert!(local_search_for_langs(idx, "zzqx", empty_recents, &[], 5).is_empty());
        assert!(local_search_for_langs(idx, "  ", empty_recents, &[], 5).is_empty());
        assert_eq!(local_search_for_langs(idx, "face", empty_recents, &[], 7).len(), 7);

        let purple = "\u{1F49C}";
        let plain = local_search_for_langs(idx, "heart", empty_recents, &[], 30);
        assert_ne!(plain[0].emoji, purple);
        assert_eq!(local_search_for_langs(idx, "heart", &[purple], &[], 30)[0].emoji, purple);

        let r = local_for_message_for_langs(idx, "I'm so hungry, let's get pizza", &[WAVE], &[], 12);
        assert_eq!(r[0].emoji, "\u{1F355}");
        assert_eq!(r[0].score, Some(-1.0));
        assert_eq!(r[1].emoji, WAVE);
        assert_eq!(r[1].score, Some(-8.0));
        assert_eq!(r[2].score, Some(-14.0));
        assert_eq!(r[3].score, Some(-14.1));
        assert_eq!(r[4].score, Some(-14.2));
        assert_eq!(r[5].score, Some(-14.3));
        assert!(r.iter().any(|x| x.emoji == WAVE));
        assert_eq!(r.len(), 12);
        let uniq: HashSet<&str> = r.iter().map(|x| x.emoji.as_str()).collect();
        assert_eq!(uniq.len(), 12);

        let empty = local_for_message_for_langs(idx, "", empty_recents, &[], 4);
        let top4: Vec<&str> = empty.iter().map(|x| x.emoji.as_str()).collect();
        assert_eq!(top4, vec!["\u{1F602}", HEART, "\u{1F923}", "\u{1F60D}"]);
        assert_eq!(POPULAR.len(), 24);

        assert_eq!(answer_locally_for_langs(idx, "pizza", "", empty_recents, &[], 3)[0].emoji, "\u{1F355}");
        assert_eq!(answer_locally_for_langs(idx, "", "wav", empty_recents, &[], 3)[0].emoji, WAVE);
        assert_eq!(answer_locally_for_langs(idx, "", "face", empty_recents, &[], 0).len(), 48);
    }
}
