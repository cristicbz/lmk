//! Keyboard layout geometry, long-press popups, and language catalog / selection.

use std::collections::{BTreeMap, HashMap, HashSet};

use lmk_num::{LossyFrom, SaturatingFrom};
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

use crate::client_text::upper_str;
use crate::protocol::{
    BarGeom, CharCentre, KeyAction, LanguageCatalogEntry, LayoutKeyInfo, LayoutKeyRole, LayoutResponse, PopupAction,
    PopupEntry, SpaceLabelPart,
};

// ---------------------------------------------------------------------------
// layout.ts
// ---------------------------------------------------------------------------

/// One key specification inside `shared/layout.json` `layers.<name>`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum KeySpec {
    /// Character key producing `k`.
    Char {
        /// Key character.
        k: String,
        /// Relative width in standard key widths (defaults to `1.0`).
        #[serde(default)]
        w: Option<f32>,
    },
    /// Non-interactive horizontal spacer.
    Gap {
        /// Spacer width in standard key widths.
        gap: f32,
    },
    /// Functional action key.
    Action {
        /// Semantic key action.
        action: KeyAction,
        /// Relative width in standard key widths (defaults to `1.0`).
        #[serde(default)]
        w: Option<f32>,
        /// Target layer name for [`KeyAction::Layer`].
        #[serde(default)]
        to: Option<String>,
        /// Custom display label overriding the default icon.
        #[serde(default)]
        label: Option<String>,
    },
}

/// Long-press action item (e.g. `{"action": "dictate", "label": "🎤"}` on `,`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LongpressActionItem {
    /// Action identifier triggered on release.
    pub action: PopupAction,
    /// Display glyph shown inside the popup cell.
    pub label: String,
}

/// One entry in `layout.json` `longpress.<key>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LongpressItem {
    /// Plain character/string alternative.
    Text(String),
    /// Functional long-press action item.
    Action(LongpressActionItem),
}

impl LongpressItem {
    /// Returns the plain text value if this item is [`LongpressItem::Text`].
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s.as_str()),
            Self::Action(_) => None,
        }
    }

    /// Returns the action payload if this item is [`LongpressItem::Action`].
    pub fn as_action(&self) -> Option<&LongpressActionItem> {
        match self {
            Self::Action(a) => Some(a),
            Self::Text(_) => None,
        }
    }
}

/// Parsed `shared/layout.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Layout {
    /// Human-readable layout identifier.
    pub name: String,
    /// Map from layer name to rows of key specifications.
    pub layers: BTreeMap<String, Vec<Vec<KeySpec>>>,
    /// Map from key label to long-press popup items.
    #[serde(default)]
    pub longpress: BTreeMap<String, Vec<LongpressItem>>,
}

impl Layout {
    /// Parses and validates a serialized `layout.json` string.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let layout: Self = serde_json::from_str(json).map_err(|e| format!("invalid layout.json: {e}"))?;
        for (layer, rows) in &layout.layers {
            for row in rows {
                for spec in row {
                    if let KeySpec::Char { k, .. } = spec
                        && k.chars().count() != 1
                    {
                        return Err(format!(
                            "invalid layout.json: char key {k:?} in layer {layer:?} must be a single code point"
                        ));
                    }
                }
            }
        }
        Ok(layout)
    }
}

/// Key kind for placed keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyKind {
    /// Character insertion key.
    Char,
    /// Functional action key.
    Action,
    /// Horizontal spacer gap.
    Gap,
}

/// A key placed in layout units: `x` in key widths (row = 10 units), `y` in rows.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyGeom {
    /// Structural key role.
    pub kind: KeyKind,
    /// Key character label (empty for action/gap keys).
    pub ch: String,
    /// Semantic action for [`KeyKind::Action`].
    pub action: Option<KeyAction>,
    /// Target layer name for [`KeyAction::Layer`].
    pub to: Option<String>,
    /// Custom action display label.
    pub label: Option<String>,
    /// Zero-based row index from top.
    pub row: usize,
    /// Key width in key-width units.
    pub width: f32,
    /// Left edge in key-width units.
    pub x0: f32,
    /// Right edge in key-width units.
    pub x1: f32,
    /// Horizontal centre in key-width units.
    pub cx: f32,
    /// Vertical centre in row units.
    pub cy: f32,
}

/// Computed geometry of one keyboard layer.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerGeom {
    /// Layer identifier.
    pub name: String,
    /// Placed keys grouped into rows.
    pub rows: Vec<Vec<KeyGeom>>,
    /// All non-gap keys on the layer.
    pub keys: Vec<KeyGeom>,
    /// Character key centres used by spatial touch and glide decoding.
    pub chars: Vec<CharCentre>,
}

/// Computes placed geometry for `name` in `layout`.
pub fn layer_geometry(layout: &Layout, name: &str) -> Result<LayerGeom, String> {
    let spec = layout.layers.get(name).ok_or_else(|| format!("unknown layer {name}"))?;
    let mut rows = Vec::with_capacity(spec.len());
    let mut keys = Vec::new();
    let mut chars = Vec::new();
    for (r, row_spec) in spec.iter().enumerate() {
        let mut x = 0.0f32;
        let mut row = Vec::with_capacity(row_spec.len());
        for k in row_spec {
            let (kind, ch, action, to, label, w) = match k {
                KeySpec::Gap { gap } => (KeyKind::Gap, String::new(), None, None, None, *gap),
                KeySpec::Char { k, w } => (KeyKind::Char, k.clone(), None, None, None, w.unwrap_or(1.0)),
                KeySpec::Action { action, w, to, label } => {
                    (KeyKind::Action, String::new(), Some(*action), to.clone(), label.clone(), w.unwrap_or(1.0))
                }
            };
            let g = KeyGeom {
                kind,
                ch,
                action,
                to,
                label,
                row: r,
                width: w,
                x0: x,
                x1: x + w,
                cx: x + w * 0.5,
                cy: f32::lossy_from(r) + 0.5,
            };
            x += w;
            if g.kind != KeyKind::Gap {
                if g.kind == KeyKind::Char {
                    chars.push(CharCentre { ch: g.ch.clone(), cx: g.cx, cy: g.cy });
                }
                keys.push(g.clone());
            }
            row.push(g);
        }
        rows.push(row);
    }
    Ok(LayerGeom { name: name.to_string(), rows, keys, chars })
}

// Key under `(x, y)` (x in key widths, y in rows). Outside points clamp; gaps belong to the nearest real key.
pub(crate) fn hit_test(g: &LayerGeom, x: f32, y: f32) -> Option<&KeyGeom> {
    if g.rows.is_empty() {
        return None;
    }
    let r = usize::saturating_from(y.floor().max(0.0)).min(g.rows.len() - 1);
    let row = &g.rows[r];
    let mut best: Option<&KeyGeom> = None;
    let mut best_d = f32::INFINITY;
    for k in row {
        if k.kind == KeyKind::Gap {
            continue;
        }
        let d = if x < k.x0 {
            k.x0 - x
        } else if x >= k.x1 {
            x - k.x1
        } else {
            0.0
        };
        if d < best_d {
            best_d = d;
            best = Some(k);
        }
    }
    best
}

// Space-bar rectangle on a layer (key widths, rows), if present.
pub(crate) fn bar_geom(g: &LayerGeom) -> Option<BarGeom> {
    g.keys.iter().find(|k| k.kind == KeyKind::Action && k.action == Some(KeyAction::Space)).map(|k| BarGeom {
        x0: k.x0,
        x1: k.x1,
        y0: f32::lossy_from(k.row),
        y1: f32::lossy_from(k.row + 1),
    })
}

// Text long-press alternatives of a key (action items omitted), or `None` if empty.
#[cfg(test)]
pub(crate) fn longpress_for(layout: &Layout, ch: &str) -> Option<Vec<String>> {
    let list = layout.longpress.get(ch).or_else(|| layout.longpress.get(&ch.to_lowercase()))?;
    let alts: Vec<String> = list.iter().filter_map(|x| x.as_text().map(str::to_owned)).collect();
    if alts.is_empty() { None } else { Some(alts) }
}

// ---------------------------------------------------------------------------
// longpress.ts
// ---------------------------------------------------------------------------

pub(crate) const LETTERS_LAYER: &str = "letters";
// Letter rows that carry symbol hints (row 3 holds `?123 , emoji space . enter`).
pub(crate) const HINT_ROWS: usize = 3;

// Single Unicode letter (`^\p{L}$`).
pub(crate) fn is_letter(ch: &str) -> bool {
    let mut it = ch.chars();
    match (it.next(), it.next()) {
        (Some(c), None) => lmk_core::unicode::is_letter(c),
        _ => false,
    }
}

// The layer that the first `layer` action key of `from` switches to (the `?123` key), or `None`.
pub(crate) fn symbol_layer_of<'a>(layout: &'a Layout, from: &str) -> Option<&'a str> {
    let rows = layout.layers.get(from)?;
    for row in rows {
        for k in row {
            if let KeySpec::Action { action: KeyAction::Layer, to: Some(target), .. } = k
                && layout.layers.contains_key(target.as_str())
            {
                return Some(target.as_str());
            }
        }
    }
    None
}

fn char_keys(row: &[KeySpec]) -> Vec<&str> {
    row.iter()
        .filter_map(|k| match k {
            KeySpec::Char { k, .. } => Some(k.as_str()),
            _ => None,
        })
        .collect()
}

// Letter -> symbol by position across rows `0..rows` of `from` and its symbol layer.
pub(crate) fn symbol_hints(layout: &Layout, from: &str, rows: usize) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let Some(to) = symbol_layer_of(layout, from) else { return out };
    let (Some(a), Some(b)) = (layout.layers.get(from), layout.layers.get(to)) else { return out };
    let n = rows.min(a.len()).min(b.len());
    for r in 0..n {
        let syms = char_keys(&b[r]);
        for (i, ch) in char_keys(&a[r]).into_iter().enumerate() {
            if let Some(&s) = syms.get(i)
                && is_letter(ch)
                && !out.contains_key(ch)
            {
                out.insert(ch.to_string(), s.to_string());
            }
        }
    }
    out
}

// Accented alternatives of a letter key used by the selected languages, in `layout.json` order.
// `letters == None` disables filtering (some selected language has no described letter set).
pub(crate) fn accents_for(layout: &Layout, ch: &str, letters: Option<&HashSet<String>>) -> Vec<String> {
    let Some(raw) = layout.longpress.get(ch).or_else(|| layout.longpress.get(&ch.to_lowercase())) else {
        return Vec::new();
    };
    let texts = raw.iter().filter_map(|x| x.as_text());
    match letters {
        Some(set) => texts.filter(|a| set.contains(&a.to_lowercase())).map(str::to_owned).collect(),
        None => texts.map(str::to_owned).collect(),
    }
}

// Context needed to compute long-press popups, corner hints, and "more" dots.
#[derive(Clone, Debug)]
pub(crate) struct PopupContext<'a> {
    pub(crate) layout: &'a Layout,
    pub(crate) hints: &'a HashMap<String, String>,
    pub(crate) letters: Option<&'a HashSet<String>>,
}

fn is_letter_key(layer: &str, ch: &str) -> bool {
    layer == LETTERS_LAYER && is_letter(ch)
}

// Popup entries for key `ch` on `layer`, in display order (first = default).
pub(crate) fn popup_entries(ctx: &PopupContext<'_>, layer: &str, ch: &str, upper: bool) -> Vec<PopupEntry> {
    let up = |s: &str| if upper { upper_str(s) } else { s.to_string() };
    if !is_letter_key(layer, ch) {
        return ctx.layout.longpress.get(ch).map_or_default(|list| {
            list.iter()
                .map(|item| match item {
                    LongpressItem::Action(a) => PopupEntry { text: a.label.clone(), action: Some(a.action) },
                    LongpressItem::Text(s) => PopupEntry { text: up(s), action: None },
                })
                .collect()
        });
    }
    let mut out = Vec::new();
    if let Some(sym) = ctx.hints.get(ch) {
        out.push(PopupEntry { text: sym.clone(), action: None });
    }
    for a in accents_for(ctx.layout, ch, ctx.letters) {
        let u = up(&a);
        if !out.iter().any(|e| e.text == u) {
            out.push(PopupEntry { text: u, action: None });
        }
    }
    out
}

// Popup display strings for key `ch` on `layer`.
#[cfg(test)]
pub(crate) fn popup_items(ctx: &PopupContext<'_>, layer: &str, ch: &str, upper: bool) -> Vec<String> {
    popup_entries(ctx, layer, ch, upper).into_iter().map(|e| e.text).collect()
}

// Corner hint of a key: symbol on letter keys, action label on keys whose first popup item is an action.
pub(crate) fn hint_for(ctx: &PopupContext<'_>, layer: &str, ch: &str) -> Option<String> {
    if is_letter_key(layer, ch) {
        return ctx.hints.get(ch).cloned();
    }
    let first = ctx.layout.longpress.get(ch)?.first()?;
    first.as_action().map(|a| a.label.clone())
}

// Whether a key shows the "more" dot (accents beyond symbol hint, or popup entries beyond corner hint).
pub(crate) fn has_alts_mark(ctx: &PopupContext<'_>, layer: &str, ch: &str) -> bool {
    if !is_letter_key(layer, ch) {
        let n = ctx.layout.longpress.get(ch).map_or(0, Vec::len);
        return n > usize::from(hint_for(ctx, layer, ch).is_some());
    }
    !accents_for(ctx.layout, ch, ctx.letters).is_empty()
}

// Builds the wire `LayoutResponse` for `layer`, annotated with language-filtered hints and dots.
pub(crate) fn build_layout_response(geom: &LayerGeom, ctx: &PopupContext<'_>) -> LayoutResponse {
    let rows = geom
        .rows
        .iter()
        .map(|row| {
            row.iter()
                .map(|k| {
                    let role = match k.kind {
                        KeyKind::Char => LayoutKeyRole::Char {
                            ch: k.ch.clone(),
                            hint: hint_for(ctx, &geom.name, &k.ch),
                            has_alts: has_alts_mark(ctx, &geom.name, &k.ch),
                        },
                        KeyKind::Action => LayoutKeyRole::Action {
                            action: k.action.expect("action key must carry a KeyAction"),
                            to: k.to.clone(),
                            label: k.label.clone(),
                        },
                        KeyKind::Gap => LayoutKeyRole::Gap,
                    };
                    LayoutKeyInfo { role, width: k.width, x0: k.x0, x1: k.x1, cx: k.cx, cy: k.cy }
                })
                .collect()
        })
        .collect();
    LayoutResponse { name: geom.name.clone(), rows }
}

// ---------------------------------------------------------------------------
// languages.ts
// ---------------------------------------------------------------------------

// Metadata of one supported language from `shared/languages.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LanguageInfo {
    pub(crate) code: String,
    pub(crate) name: String,
    pub(crate) native: String,
    pub(crate) short: String,
    pub(crate) has_lexicon: bool,
    pub(crate) letters: Option<String>,
}

impl LanguageInfo {
    pub(crate) fn to_catalog_entry(&self) -> LanguageCatalogEntry {
        LanguageCatalogEntry {
            code: self.code.clone(),
            name: self.name.clone(),
            native: self.native.clone(),
            short: self.short.clone(),
            has_lexicon: self.has_lexicon,
        }
    }
}

// Parsed `shared/languages.json` catalog + default selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LanguageCatalog {
    pub(crate) languages: Vec<LanguageInfo>,
    pub(crate) default: Vec<String>,
}

impl LanguageCatalog {
    pub(crate) fn from_json(json: &str) -> Result<Self, String> {
        let parsed = lmk_core::LanguageCatalog::from_json(json.as_bytes())?;
        let mut languages = Vec::with_capacity(parsed.languages.len());
        for entry in parsed.languages {
            let native = entry.native.unwrap_or_else(|| entry.name.clone());
            let short = entry.short.unwrap_or_else(|| entry.code.to_uppercase());
            let letters = entry.letters.map(|s| s.nfc().collect::<String>());
            languages.push(LanguageInfo {
                code: entry.code,
                name: entry.name,
                native,
                short,
                has_lexicon: entry.lexicon,
                letters,
            });
        }
        Ok(Self { languages, default: parsed.default })
    }

    pub(crate) fn lexicon_codes(&self) -> Vec<String> {
        self.languages.iter().filter(|l| l.has_lexicon).map(|l| l.code.clone()).collect()
    }
}

// Lower-case union of the selected languages' `letters`, or `None` if any selected code lacks `letters`.
pub(crate) fn selected_letters(catalog: &[LanguageInfo], sel: &[String]) -> Option<HashSet<String>> {
    let by_code: HashMap<&str, &LanguageInfo> = catalog.iter().map(|l| (l.code.as_str(), l)).collect();
    let mut out = HashSet::new();
    for code in sel {
        let letters = by_code.get(code.as_str())?.letters.as_deref()?;
        for ch in letters.chars() {
            out.insert(ch.to_lowercase().collect());
        }
    }
    Some(out)
}

// Valid selection for `catalog`: known codes only, deduplicated, order kept, never empty.
pub(crate) fn sanitize_selection(sel: &[String], catalog: &[LanguageInfo], fallback: &[String]) -> Vec<String> {
    let known: HashSet<&str> = catalog.iter().map(|l| l.code.as_str()).collect();
    let pick = |list: &[String]| -> Vec<String> {
        let mut out = Vec::new();
        for c in list {
            if known.contains(c.as_str()) && !out.contains(c) {
                out.push(c.clone());
            }
        }
        out
    };
    let a = pick(sel);
    if !a.is_empty() {
        return a;
    }
    let b = pick(fallback);
    if !b.is_empty() {
        return b;
    }
    if let Some(first) = catalog.first() {
        return vec![first.code.clone()];
    }
    fallback.iter().take(1).cloned().collect()
}

pub(crate) const MORE_CODE: &str = "+";

// Space-bar label parts (up to `max` codes, default 4; overflow collapsed into `"+k"`).
pub(crate) fn space_label_parts(
    sel: &[String],
    catalog: &[LanguageInfo],
    detected: Option<&str>,
    max: usize,
) -> Vec<SpaceLabelPart> {
    let by_code: HashMap<&str, &LanguageInfo> = catalog.iter().map(|l| (l.code.as_str(), l)).collect();
    let part = |code: &str| SpaceLabelPart {
        code: code.to_string(),
        text: by_code.get(code).map_or_else(|| code.to_uppercase(), |l| l.short.clone()),
        on: detected == Some(code),
    };
    if sel.len() <= max {
        return sel.iter().map(|c| part(c)).collect();
    }
    let mut keep: HashSet<&str> = HashSet::new();
    keep.insert(sel[0].as_str());
    if let Some(det) = detected
        && sel.iter().any(|c| c == det)
    {
        keep.insert(det);
    }
    for c in sel {
        if keep.len() >= max.saturating_sub(1) {
            break;
        }
        keep.insert(c.as_str());
    }
    let shown: Vec<&String> = sel.iter().filter(|c| keep.contains(c.as_str())).collect();
    let extra = sel.len().saturating_sub(shown.len());
    let mut out: Vec<SpaceLabelPart> = shown.iter().map(|c| part(c)).collect();
    out.push(SpaceLabelPart { code: MORE_CODE.to_string(), text: format!("+{extra}"), on: false });
    out
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap, HashSet};
    use std::path::PathBuf;

    use super::*;
    use crate::protocol::CharCentre;

    fn shared_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../shared")
    }

    fn load_layout() -> Layout {
        let raw = std::fs::read_to_string(shared_dir().join("layout.json")).expect("read layout.json");
        Layout::from_json(&raw).expect("parse layout.json")
    }

    fn load_catalog() -> LanguageCatalog {
        let raw = std::fs::read_to_string(shared_dir().join("languages.json")).expect("read languages.json");
        LanguageCatalog::from_json(&raw).expect("parse languages.json")
    }

    fn lang(code: &str) -> LanguageInfo {
        LanguageInfo {
            code: code.into(),
            name: code.into(),
            native: code.into(),
            short: code.to_uppercase(),
            has_lexicon: true,
            letters: None,
        }
    }

    fn sv(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| (*s).to_string()).collect()
    }

    fn texts(layout: &Layout, ch: &str) -> Vec<String> {
        layout.longpress.get(ch).map_or_default(|l| l.iter().filter_map(|x| x.as_text().map(str::to_owned)).collect())
    }

    fn centre<'a>(chars: &'a [CharCentre], ch: &str) -> &'a CharCentre {
        chars.iter().find(|k| k.ch == ch).expect("char centre")
    }

    #[test]
    fn bundled_catalog_and_letters() {
        let cat = load_catalog();
        assert_eq!(cat.default, vec!["en"]);
        assert_eq!(cat.languages[0].code, "en");
        assert_eq!(cat.languages[0].letters.as_deref(), Some(""));
        let ro = cat.languages.iter().find(|l| l.code == "ro").unwrap();
        assert_eq!(ro.native, "Română");
        assert_eq!(ro.letters.as_deref(), Some("ăâîșț"));
        assert!(cat.languages.iter().all(|l| l.letters.is_some()));
    }

    #[test]
    fn selected_letters_union_and_none_on_unknown() {
        let cat = load_catalog();
        assert_eq!(selected_letters(&cat.languages, &sv(&["en"])), Some(HashSet::new()));
        let ro_set: HashSet<String> = "ăâîșț".chars().map(|c| c.to_string()).collect();
        assert_eq!(selected_letters(&cat.languages, &sv(&["ro"])), Some(ro_set));
        let rode_set: HashSet<String> = "ăâîșțäöüß".chars().map(|c| c.to_string()).collect();
        assert_eq!(selected_letters(&cat.languages, &sv(&["ro", "de"])), Some(rode_set));
        assert_eq!(selected_letters(&cat.languages, &sv(&["en", "zz"])), None);
    }

    #[test]
    fn catalog_from_json_validates_entries() {
        assert!(LanguageCatalog::from_json("null").is_err());
        assert!(LanguageCatalog::from_json("\"en\"").is_err());
        assert!(LanguageCatalog::from_json(r#"{"languages":[]}"#).is_err());
        assert!(LanguageCatalog::from_json(r#"{"languages":[{"code":"","name":"Bad"}]}"#).is_err());

        let cat = LanguageCatalog::from_json(
            r#"{"languages":[{"code":"en","name":"English","native":"English","short":"EN"},{"code":"ro","name":"Romanian"}]}"#,
        )
        .unwrap();
        assert_eq!(cat.languages.len(), 2);
        assert_eq!(cat.default, vec!["en"]);
        assert_eq!(cat.languages[1].native, "Romanian");
        assert_eq!(cat.languages[1].short, "RO");
    }

    #[test]
    fn sanitize_selection_filters_and_falls_back() {
        let cat: Vec<LanguageInfo> = ["en", "ro", "fr", "de", "es", "it"].into_iter().map(lang).collect();
        let dflt = sv(&["en"]);
        assert_eq!(sanitize_selection(&sv(&["ro", "xx", "en", "ro"]), &cat, &dflt), sv(&["ro", "en"]));
        assert_eq!(sanitize_selection(&[], &cat, &dflt), sv(&["en"]));
        assert_eq!(sanitize_selection(&sv(&["xx"]), &cat, &sv(&["de"])), sv(&["de"]));
        assert_eq!(sanitize_selection(&[], &[lang("fr"), lang("de")], &dflt), sv(&["fr"]));
    }

    #[test]
    fn space_bar_label_parts() {
        let bundled = load_catalog();
        let cat: Vec<LanguageInfo> = ["en", "ro", "fr", "de", "es", "it"].into_iter().map(lang).collect();
        let format_parts = |parts: &[SpaceLabelPart]| -> String {
            let mut s = String::new();
            for (i, p) in parts.iter().enumerate() {
                if i > 0 {
                    s.push_str(if p.code == MORE_CODE { " " } else { " · " });
                }
                s.push_str(&p.text);
            }
            s
        };

        let p = space_label_parts(&sv(&["en", "ro"]), &cat, Some("ro"), 4);
        assert_eq!(format_parts(&p), "EN · RO");
        assert_eq!(p.iter().map(|x| x.on).collect::<Vec<_>>(), vec![false, true]);
        assert_eq!(format_parts(&space_label_parts(&sv(&["en"]), &bundled.languages, Some("en"), 4)), "EN");
        assert_eq!(format_parts(&space_label_parts(&sv(&["zh", "en"]), &bundled.languages, None, 4)), "中 · EN");

        assert!(!space_label_parts(&sv(&["en", "ro"]), &cat, None, 4).iter().any(|x| x.on));
        assert!(!space_label_parts(&sv(&["en", "ro"]), &cat, Some("fr"), 4).iter().any(|x| x.on));
        assert_eq!(format_parts(&space_label_parts(&sv(&["xx"]), &cat, None, 4)), "XX");

        let sel = sv(&["en", "ro", "fr", "de", "es", "it"]);
        let a = space_label_parts(&sel, &cat, None, 4);
        assert_eq!(format_parts(&a), "EN · RO · FR +3");
        let b = space_label_parts(&sel, &cat, Some("it"), 4);
        assert_eq!(format_parts(&b), "EN · RO · IT +3");
        assert_eq!(b.iter().find(|x| x.on).unwrap().code, "it");
        assert_eq!(format_parts(&space_label_parts(&sel[..4], &cat, Some("de"), 4)), "EN · RO · FR · DE");
    }

    #[test]
    fn symbol_hints_derived_from_layout_by_position() {
        let layout = load_layout();
        assert_eq!(symbol_layer_of(&layout, LETTERS_LAYER), Some("symbols"));
        assert_eq!(symbol_layer_of(&layout, "symbols"), Some("symbols2"));

        let hints = symbol_hints(&layout, LETTERS_LAYER, HINT_ROWS);
        let row = |s: &str| s.chars().map(|c| hints[&c.to_string()].as_str()).collect::<Vec<_>>().join(" ");
        assert_eq!(row("qwertyuiop"), "1 2 3 4 5 6 7 8 9 0");
        assert_eq!(row("asdfghjkl"), "@ # $ _ & - + ( )");
        assert_eq!(row("zxcvbnm"), "* \" ' : ; ! ?");
        assert_eq!(hints.len(), 26);
        assert!(!hints.values().any(|v| v == "/"));
        assert!(!hints.contains_key(","));
        assert!(!hints.contains_key("."));
    }

    #[test]
    fn symbol_hints_custom_layout() {
        let mut layers = BTreeMap::new();
        layers.insert(
            "letters".to_string(),
            vec![
                vec![
                    KeySpec::Char { k: "a".into(), w: None },
                    KeySpec::Gap { gap: 0.5 },
                    KeySpec::Char { k: "b".into(), w: None },
                    KeySpec::Char { k: "c".into(), w: None },
                ],
                vec![
                    KeySpec::Action { action: KeyAction::Shift, w: None, to: None, label: None },
                    KeySpec::Char { k: "d".into(), w: None },
                    KeySpec::Char { k: "-".into(), w: None },
                    KeySpec::Char { k: "e".into(), w: None },
                ],
                vec![KeySpec::Char { k: "f".into(), w: None }],
                vec![
                    KeySpec::Char { k: "g".into(), w: None },
                    KeySpec::Action {
                        action: KeyAction::Layer,
                        w: None,
                        to: Some("nums".into()),
                        label: Some("?123".into()),
                    },
                ],
            ],
        );
        layers.insert(
            "nums".to_string(),
            vec![
                vec![KeySpec::Char { k: "1".into(), w: None }, KeySpec::Char { k: "2".into(), w: None }],
                vec![
                    KeySpec::Action { action: KeyAction::Layer, w: None, to: Some("letters".into()), label: None },
                    KeySpec::Char { k: "x".into(), w: None },
                    KeySpec::Char { k: "y".into(), w: None },
                    KeySpec::Char { k: "z".into(), w: None },
                ],
                vec![],
                vec![KeySpec::Char { k: "9".into(), w: None }],
            ],
        );
        let layout = Layout { name: "t".into(), layers, longpress: BTreeMap::new() };
        let h = symbol_hints(&layout, LETTERS_LAYER, HINT_ROWS);
        let expected: HashMap<String, String> =
            [("a", "1"), ("b", "2"), ("d", "x"), ("e", "z")].into_iter().map(|(k, v)| (k.into(), v.into())).collect();
        assert_eq!(h, expected);
    }

    #[test]
    fn accents_filtered_by_selected_languages_and_shift() {
        let layout = load_layout();
        let cat = load_catalog();
        let hints = symbol_hints(&layout, LETTERS_LAYER, HINT_ROWS);
        let items = |langs: Option<&[&str]>, ch: &str, upper: bool, layer: &str| {
            let letters = langs.and_then(|ls| {
                let v: Vec<String> = ls.iter().map(|s| (*s).to_string()).collect();
                selected_letters(&cat.languages, &v)
            });
            let ctx = PopupContext { layout: &layout, hints: &hints, letters: letters.as_ref() };
            popup_items(&ctx, layer, ch, upper)
        };

        assert_eq!(items(Some(&["en"]), "e", false, "letters"), vec!["3"]);
        assert_eq!(items(Some(&["en"]), "a", false, "letters"), vec!["@"]);
        assert_eq!(items(Some(&["en"]), "s", false, "letters"), vec!["#"]);
        assert_eq!(items(Some(&["en"]), "q", false, "letters"), vec!["1"]);
        assert_eq!(items(Some(&["en"]), "m", false, "letters"), vec!["?"]);

        assert_eq!(items(Some(&["fr", "ro"]), "e", false, "letters"), vec!["3", "é", "è", "ê", "ë"]);
        assert_eq!(items(Some(&["ro"]), "s", false, "letters"), vec!["#", "ș"]);
        assert_eq!(items(Some(&["de"]), "s", false, "letters"), vec!["#", "ß"]);
        assert_eq!(items(Some(&["ro", "de"]), "s", false, "letters"), vec!["#", "ß", "ș"]);
        assert_eq!(items(Some(&["ro"]), "a", false, "letters"), vec!["@", "â", "ă"]);
        assert_eq!(items(Some(&["ro"]), "t", false, "letters"), vec!["5", "ț"]);
        assert_eq!(items(Some(&["ca"]), "l", false, "letters"), vec![")", "·"]);
        assert_eq!(items(Some(&["pl"]), "l", false, "letters"), vec![")", "ł"]);
        assert_eq!(items(Some(&["tr"]), "i", false, "letters"), vec!["8", "ı"]);

        assert_eq!(items(Some(&["ro", "de"]), "s", true, "letters"), vec!["#", "ẞ", "Ș"]);
        assert_eq!(items(Some(&["fr"]), "e", true, "letters"), vec!["3", "É", "È", "Ê", "Ë"]);
        assert_eq!(items(Some(&["en"]), "m", true, "letters"), vec!["?"]);
        assert_eq!(items(Some(&["tr"]), "i", true, "letters"), vec!["8", "I"]);

        let set: HashSet<String> = ["è".to_string()].into_iter().collect();
        assert_eq!(accents_for(&layout, "E", Some(&set)), vec!["è"]);
        let mut all_e = vec!["3".to_string()];
        all_e.extend(texts(&layout, "e"));
        assert_eq!(items(None, "e", false, "letters"), all_e);

        assert_eq!(items(Some(&["en"]), ".", false, "letters"), texts(&layout, "."));
        assert_eq!(items(Some(&["en"]), ",", false, "letters"), vec!["🎤"]);
        let en_set = selected_letters(&cat.languages, &["en".into()]);
        let ctx_en = PopupContext { layout: &layout, hints: &hints, letters: en_set.as_ref() };
        assert_eq!(
            popup_entries(&ctx_en, "letters", ",", true),
            vec![PopupEntry { text: "🎤".into(), action: Some(PopupAction::Dictate) }]
        );
        assert_eq!(
            popup_entries(&ctx_en, "symbols", ",", false),
            vec![PopupEntry { text: "🎤".into(), action: Some(PopupAction::Dictate) }]
        );
        assert_eq!(popup_entries(&ctx_en, "letters", "e", false)[0], PopupEntry { text: "3".into(), action: None });
        assert_eq!(items(Some(&["en"]), "1", false, "symbols"), vec!["¹", "½", "⅓", "¼"]);
        assert_eq!(items(Some(&["en"]), "$", false, "symbols"), vec!["€", "£", "¥", "¢"]);
        assert!(items(Some(&["en"]), "~", false, "symbols2").is_empty());
        assert_eq!(items(Some(&["en"]), "e", false, "symbols"), texts(&layout, "e"));

        let all_lp: HashSet<String> = layout.longpress.keys().flat_map(|k| texts(&layout, k)).collect();
        for lang in &cat.languages {
            if let Some(letters) = &lang.letters {
                for ch in letters.chars() {
                    assert!(all_lp.contains(&ch.to_string()), "lang {} missing {ch:?}", lang.code);
                }
            }
        }
    }

    #[test]
    fn key_marks_hints_and_dots() {
        let layout = load_layout();
        let cat = load_catalog();
        let hints = symbol_hints(&layout, LETTERS_LAYER, HINT_ROWS);
        let en = selected_letters(&cat.languages, &["en".into()]);
        let fr = selected_letters(&cat.languages, &["fr".into()]);
        let de = selected_letters(&cat.languages, &["de".into()]);
        let ctx_en = PopupContext { layout: &layout, hints: &hints, letters: en.as_ref() };
        let ctx_fr = PopupContext { layout: &layout, hints: &hints, letters: fr.as_ref() };
        let ctx_de = PopupContext { layout: &layout, hints: &hints, letters: de.as_ref() };

        assert_eq!(hint_for(&ctx_en, "letters", "q").as_deref(), Some("1"));
        assert_eq!(hint_for(&ctx_en, "letters", "."), None);
        assert_eq!(hint_for(&ctx_en, "symbols", "1"), None);
        assert_eq!(hint_for(&ctx_en, "letters", ",").as_deref(), Some("🎤"));
        assert_eq!(hint_for(&ctx_en, "symbols", ",").as_deref(), Some("🎤"));

        assert_eq!(longpress_for(&layout, ","), None);
        assert_eq!(longpress_for(&layout, ".").unwrap(), texts(&layout, "."));

        assert!(!has_alts_mark(&ctx_en, "letters", "e"));
        assert!(has_alts_mark(&ctx_fr, "letters", "e"));
        assert!(!has_alts_mark(&ctx_fr, "letters", "s"));
        assert!(has_alts_mark(&ctx_de, "letters", "s"));
        assert!(!has_alts_mark(&ctx_en, "letters", "q"));
        assert!(has_alts_mark(&ctx_en, "letters", "."));
        assert!(!has_alts_mark(&ctx_en, "letters", ","));
        assert!(has_alts_mark(&ctx_en, "symbols", "1"));
        assert!(!has_alts_mark(&ctx_en, "symbols", "~"));
    }

    #[test]
    fn every_row_of_every_layer_sums_to_10_units() {
        let layout = load_layout();
        for name in layout.layers.keys() {
            let g = layer_geometry(&layout, name).unwrap();
            for row in &g.rows {
                let last = row.last().unwrap();
                assert!((f64::from(last.x1) - 10.0).abs() <= 1e-6);
            }
        }
    }

    #[test]
    fn letters_layer_char_keys_26_letters_plus_comma_and_dot() {
        let layout = load_layout();
        let letters = layer_geometry(&layout, "letters").unwrap();
        assert_eq!(letters.chars.len(), 28);
        assert_eq!(centre(&letters.chars, "q"), &CharCentre { ch: "q".into(), cx: 0.5, cy: 0.5 });
        assert_eq!(centre(&letters.chars, "a"), &CharCentre { ch: "a".into(), cx: 1.0, cy: 1.5 });
        assert_eq!(centre(&letters.chars, "z"), &CharCentre { ch: "z".into(), cx: 2.0, cy: 2.5 });
    }

    #[test]
    fn hit_test_gaps_belong_to_nearest_key_and_outside_points_clamp() {
        let layout = load_layout();
        let letters = layer_geometry(&layout, "letters").unwrap();
        assert_eq!(hit_test(&letters, 0.2, 1.5).unwrap().ch, "a");
        assert_eq!(hit_test(&letters, 9.9, 1.5).unwrap().ch, "l");
        assert_eq!(hit_test(&letters, 0.5, -0.4).unwrap().ch, "q");
        assert_eq!(hit_test(&letters, 5.0, 9.0).unwrap().action, Some(KeyAction::Space));
        assert_eq!(hit_test(&letters, 0.3, 2.5).unwrap().action, Some(KeyAction::Shift));
        assert_eq!(hit_test(&letters, 0.3, 3.5).unwrap().to.as_deref(), Some("symbols"));
    }

    #[test]
    fn longpress_alternatives() {
        let layout = load_layout();
        assert_eq!(longpress_for(&layout, "e").unwrap()[0], "é");
        assert_eq!(longpress_for(&layout, "E").unwrap()[0], "é");
        assert_eq!(longpress_for(&layout, "q"), None);
    }

    #[test]
    fn layout_from_json_rejects_multi_codepoint_char_key() {
        let json = r#"{"name":"bad","layers":{"letters":[[{"k":"ab"}]]}}"#;
        assert!(Layout::from_json(json).is_err());
    }
}
