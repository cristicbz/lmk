//! Static data of the fused first-token search (`fused.rs`), per language selection:
//!
//! * [`Forms`]: every lexicon word of the selected languages (lower case as stored) plus its
//!   Title-case form, plus the glide decoder's contractions and elisions,
//!   with a frequency in words per million (the highest over the selected languages);
//! * [`CharTrie`]: a char trie of the forms for the tap-alignment DP, one DP column per tap
//!   (`align.py`'s recurrences, so a keystroke costs one pass over the trie);
//! * [`PathIndex`]: the canonical token path of `R + lead + form` for every form, sorted (a
//!   token trie: every node is a contiguous range of the sorted forms) with prefix sums of
//!   `ppm^tau`, so the unigram split below a node is two lookups.

use std::collections::HashMap;
use std::rc::Rc;

use std::time::Instant;

use lmk_core::align::{NEG_INF, Penalties, Tap, is_word_punct, tap_match};
use lmk_core::unicode::{eq_lower, is_word_body, lower_char};
use lmk_num::{LossyFrom, SaturatingFrom};

use crate::util::Lru;
use crate::vocab::Vocab;

/// Longest form (chars).
pub const MAX_FORM_CHARS: usize = 32;
/// Longest token path of a form.
pub const MAX_PATH_TOKENS: usize = 16;
/// Elided forms get this share of the base word's frequency.
pub const ELISION_SHARE: f64 = 0.15;
/// Lexicon words per language the search proposes (the most frequent): the rest of a lexicon
/// only informs the autocorrect gates (a rare word that is in the lexicon is no typo). The
/// default of `FusedKnobs::search_words` (request knob `fused_search_words`).
pub const SEARCH_WORDS: usize = 50_000;

/// Apostrophe contractions split apart by the lexicons, with their share of the words.
pub const CONTRACTIONS: &[(&str, &[(&str, f64)])] = &[
    (
        "en",
        &[
            ("I'm", 4e-3),
            ("don't", 4e-3),
            ("it's", 3e-3),
            ("I'll", 1.5e-3),
            ("can't", 1.5e-3),
            ("that's", 1.5e-3),
            ("you're", 1.2e-3),
            ("didn't", 1e-3),
            ("I've", 8e-4),
            ("won't", 6e-4),
            ("let's", 6e-4),
            ("doesn't", 5e-4),
            ("isn't", 5e-4),
            ("we're", 5e-4),
            ("they're", 4e-4),
            ("I'd", 4e-4),
            ("you'll", 3e-4),
            ("there's", 4e-4),
            ("wasn't", 3e-4),
            ("he's", 4e-4),
            ("she's", 3e-4),
            ("what's", 4e-4),
            ("haven't", 2e-4),
            ("couldn't", 2e-4),
            ("wouldn't", 2e-4),
            ("shouldn't", 8e-5),
            ("aren't", 1.5e-4),
            ("we'll", 1.5e-4),
            ("you've", 1.5e-4),
            ("we've", 1e-4),
            ("they'll", 6e-5),
            ("he'll", 6e-5),
            ("she'll", 4e-5),
            ("it'll", 6e-5),
            ("weren't", 5e-5),
            ("hasn't", 5e-5),
            ("hadn't", 4e-5),
            ("who's", 8e-5),
            ("where's", 8e-5),
            ("how's", 3e-5),
            ("here's", 1e-4),
            ("you'd", 8e-5),
            ("he'd", 5e-5),
            ("she'd", 3e-5),
            ("we'd", 4e-5),
            ("they'd", 3e-5),
            ("ain't", 5e-5),
            ("y'all", 1e-5),
            ("o'clock", 3e-5),
            ("that'll", 2e-5),
            ("there'll", 5e-6),
            ("mustn't", 1e-5),
            ("needn't", 5e-6),
            ("could've", 2e-5),
            ("would've", 2e-5),
            ("should've", 2e-5),
            ("ma'am", 3e-5),
        ],
    ),
    ("nl", &[("'s", 1e-4), ("z'n", 1e-4), ("d'r", 3e-5)]),
    ("pt", &[("d'água", 5e-6)]),
];

/// `glide.ts` `ELISIONS`: elided article / pronoun -> how many of the most frequent vowel- or
/// h-initial words it joins (in this order).
pub const ELISIONS: &[(&str, &[(&str, usize)])] = &[
    (
        "fr",
        &[
            ("l'", 4000),
            ("d'", 4000),
            ("j'", 1200),
            ("m'", 1200),
            ("n'", 1200),
            ("s'", 1200),
            ("t'", 800),
            ("c'", 150),
            ("qu'", 300),
            ("jusqu'", 40),
            ("lorsqu'", 40),
            ("puisqu'", 40),
        ],
    ),
    (
        "it",
        &[
            ("l'", 4000),
            ("d'", 1500),
            ("un'", 1500),
            ("c'", 150),
            ("dell'", 1000),
            ("all'", 1000),
            ("nell'", 800),
            ("sull'", 500),
            ("dall'", 500),
            ("quest'", 300),
            ("quell'", 300),
            ("com'", 100),
            ("dov'", 100),
        ],
    ),
    ("ca", &[("l'", 3000), ("d'", 2000), ("m'", 600), ("n'", 600), ("s'", 600), ("t'", 400)]),
];

fn elidable(w: &str) -> bool {
    w.chars().next().is_some_and(|c| "aeiouhyàâäéèêëîïôöùûüœæ".contains(c))
}

/// A word the engine could predict: word-body chars, at most 32 chars, no leading or trailing
/// hyphen, no `--` (`lexcands.valid_form`).
pub fn valid_form(w: &str) -> bool {
    let n = w.chars().count();
    if n == 0 || n > MAX_FORM_CHARS || w.starts_with('-') || w.ends_with('-') || w.contains("--") {
        return false;
    }
    w.chars().all(is_word_body)
}

/// Python `w[:1].upper() + w[1:]`.
pub fn title(w: &str) -> String {
    let mut it = w.chars();
    match it.next() {
        None => String::new(),
        Some(c) => c.to_uppercase().chain(it).collect(),
    }
}

/// `(word, ppm)` of one language: the [`SEARCH_WORDS`] most frequent lexicon words by frequency
/// (ties by word: the Python server keeps the file order), then contractions and elisions
/// (`lexcands.language_words`).
pub fn language_words(lex: &lmk_core::Lexicons, code: &str) -> Vec<(String, f64)> {
    language_words_n(lex, code, SEARCH_WORDS)
}

/// [`language_words`] with the `n` most frequent lexicon words.
pub fn language_words_n(lex: &lmk_core::Lexicons, code: &str, n: usize) -> Vec<(String, f64)> {
    let mut out: Vec<(String, f64)> = Vec::new();
    let counts = lex.counts(code).filter(|c| !c.is_empty());
    if let (Some(counts), Some(total)) = (counts, lex.total(code)) {
        let mut words: Vec<(&String, u64)> = counts.iter().map(|(w, &c)| (w, c)).collect();
        let by = |a: &(&String, u64), b: &(&String, u64)| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0));
        if words.len() > n {
            words.select_nth_unstable_by(n, by);
            words.truncate(n);
        }
        words.sort_unstable_by(by);
        out = words.into_iter().map(|(w, c)| (w.clone(), f64::lossy_from(c) * 1e6 / total)).collect();
    }
    if let Some((_, list)) = CONTRACTIONS.iter().find(|(c, _)| *c == code) {
        out.extend(list.iter().map(|&(w, f)| (w.to_owned(), f * 1e6)));
    }
    if let Some((_, el)) = ELISIONS.iter().find(|(c, _)| *c == code)
        && counts.is_some()
    {
        let most = el.iter().map(|e| e.1).max().unwrap_or(0);
        let mut n = 0;
        let mut extra: Vec<(String, f64)> = Vec::new();
        for (w, ppm) in &out {
            if n >= most {
                break;
            }
            if !elidable(w) {
                continue;
            }
            for &(e, upto) in *el {
                if n < upto {
                    extra.push((format!("{e}{w}"), ppm * ELISION_SHARE));
                }
            }
            n += 1;
        }
        out.extend(extra);
    }
    out
}

/// The words of the text before the caret (the device context after its cap), counted
/// incrementally: the *side lexicon* of the fused search (context words that are no form of the
/// selection become candidates). A context that extends the last one (the user went on typing)
/// is scanned from where the last scan stopped; any other context (an edit, a caret move, the
/// truncation window moving) is scanned again from its start. Only complete words count (a word
/// followed by a separator: the word at the caret is still being typed).
#[derive(Debug, Default)]
pub struct SideLex {
    // The text scanned so far: a prefix of the last context, ending after a separator.
    text: String,
    // Word -> (count, first occurrence), insertion order = first occurrence.
    counts: HashMap<String, u32>,
    order: Vec<String>,
    /// Full scans (a context that does not extend the last one).
    pub rebuilds: usize,
    /// Incremental scans (a context that appends to the last one).
    pub appends: usize,
}

// A word char of the side lexicon's word pattern `[\p{L}\p{M}][\p{L}\p{M}'’-]*`.
fn side_word_char(c: char) -> bool {
    lmk_core::unicode::is_letter(c) || lmk_core::unicode::is_mark(c) || matches!(c, '\'' | '’' | '-')
}

/// The complete words of `seg` (which ends after a separator, or is empty): letter- or
/// mark-initial runs of letters, marks, apostrophes and hyphens, trailing hyphens dropped.
pub fn side_words(seg: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in seg.char_indices() {
        let lm = lmk_core::unicode::is_letter(c) || lmk_core::unicode::is_mark(c);
        match start {
            None if lm => start = Some(i),
            Some(st) if !(lm || matches!(c, '\'' | '’' | '-')) => {
                out.push(seg[st..i].trim_end_matches('-'));
                start = None;
            }
            _ => {}
        }
    }
    out
}

impl SideLex {
    /// Brings the counts to the complete words of `text`; returns the words scanned.
    pub fn update(&mut self, text: &str) -> usize {
        // the scannable part ends after the last char that is no word char
        let cut = text.char_indices().rev().find(|&(_, c)| !side_word_char(c)).map_or(0, |(i, c)| i + c.len_utf8());
        let from = if text.starts_with(self.text.as_str()) && self.text.len() <= cut {
            self.appends += 1;
            self.text.len()
        } else {
            self.rebuilds += 1;
            self.counts.clear();
            self.order.clear();
            0
        };
        let words = side_words(&text[from..cut]);
        for w in &words {
            if let Some(c) = self.counts.get_mut(*w) {
                *c += 1;
            } else {
                self.counts.insert((*w).to_owned(), 1);
                self.order.push((*w).to_owned());
            }
        }
        self.text.clear();
        self.text.push_str(&text[..cut]);
        words.len()
    }

    /// `(word, count)` in first-occurrence order.
    pub fn words(&self) -> impl Iterator<Item = (&str, u32)> {
        self.order.iter().map(|w| (w.as_str(), self.counts[w]))
    }

    /// Number of distinct words observed in the context prefix.
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Returns `true` if no complete words have been recorded.
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }
}

// Skip kinds of a trie node's char.
const KIND_GENERIC: u8 = 0;
const KIND_APOS: u8 = 1;
const KIND_DOUBLE: u8 = 2;
const KIND_FIRST: u8 = 3;

/// The char trie of the forms, nodes in DFS order (parents first). Node 0 is the root.
#[derive(Debug, Default)]
pub struct CharTrie {
    /// Parent node index for each node.
    pub parent: Vec<u32>,
    /// The parent's parent (`u32::MAX` above depth 2).
    pub grand: Vec<u32>,
    /// Index into `chars`.
    pub ch: Vec<u16>,
    /// Skip penalty classification (`KIND_*`).
    pub kind: Vec<u8>,
    /// The node of every form.
    pub form_node: Vec<u32>,
    /// Unique character table indexed by `ch`.
    pub chars: Vec<char>,
    /// The form ending at each node (`u32::MAX`: none).
    pub node_form: Vec<u32>,
    /// Nodes are numbered in preorder (the forms are inserted sorted): node `v`'s subtree is
    /// `v..end[v]`.
    pub end: Vec<u32>,
    /// Unique char -> index into `chars`.
    pub char_index: HashMap<char, u16>,
    /// Char class (bit 0..=63) of each unique char: the 63 most frequent chars get their own
    /// bit, the rest share bit 63.
    pub char_bit: Vec<u8>,
    /// Per node: the char classes in its strict subtree (the descendants' chars).
    pub below: Vec<u64>,
    /// The fields the shortlist scan reads per node, packed (one cache line per node).
    pub hot: Vec<Hot>,
}

/// A trie node's fields as the DP scan reads them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hot {
    /// Bitmask of character classes occurring in strict descendants.
    pub below: u64,
    /// Parent node index.
    pub parent: u32,
    /// Preorder exclusive end index of this node's subtree.
    pub end: u32,
    /// Terminating form index at this node (`u32::MAX` if none).
    pub form: u32,
    /// Grandparent node index (`u32::MAX` near root).
    pub grand: u32,
    /// Character table index for the incoming edge.
    pub ch: u16,
    /// Skip classification (`KIND_*`) for this node.
    pub kind: u8,
}

impl CharTrie {
    /// Builds a preorder char trie over `forms`.
    pub fn build(forms: &[String]) -> Self {
        let mut sorted: Vec<u32> = (0..u32::try_from(forms.len()).expect("forms count fits in u32")).collect();
        sorted.sort_unstable_by(|&a, &b| forms[a as usize].cmp(&forms[b as usize]));
        let mut t = CharTrie {
            parent: vec![0],
            grand: vec![u32::MAX],
            ch: vec![0],
            kind: vec![KIND_GENERIC],
            form_node: vec![0; forms.len()],
            chars: vec!['\0'],
            node_form: Vec::new(),
            end: Vec::new(),
            char_index: HashMap::new(),
            char_bit: Vec::new(),
            below: Vec::new(),
            hot: Vec::new(),
        };
        let mut cidx: HashMap<char, u16> = HashMap::new();
        // sorted forms: the path of the previous form is the only one that can be extended
        let mut stack: Vec<(char, u32)> = Vec::new(); // (char, node) along the previous form
        for &fi in &sorted {
            let w: Vec<char> = forms[fi as usize].chars().collect();
            let common = stack.iter().zip(&w).take_while(|(s, c)| s.0 == **c).count();
            stack.truncate(common);
            let mut node = stack.last().map_or(0, |s| s.1);
            for (i, &c) in w.iter().enumerate().skip(common) {
                let ci = *cidx.entry(c).or_insert_with(|| {
                    t.chars.push(c);
                    u16::try_from(t.chars.len() - 1).expect("unique chars fit in u16")
                });
                let kind = if is_word_punct(c) {
                    KIND_APOS
                } else if i >= 1 && eq_lower(c, w[i - 1]) {
                    KIND_DOUBLE
                } else if i == 0 {
                    KIND_FIRST
                } else {
                    KIND_GENERIC
                };
                let id = u32::try_from(t.parent.len()).expect("trie node count fits in u32");
                t.parent.push(node);
                t.grand.push(if i >= 1 { t.parent[node as usize] } else { u32::MAX });
                t.ch.push(ci);
                t.kind.push(kind);
                stack.push((c, id));
                node = id;
            }
            t.form_node[fi as usize] = node;
        }
        let n = t.parent.len();
        t.node_form = vec![u32::MAX; n];
        for (f, &v) in t.form_node.iter().enumerate() {
            t.node_form[v as usize] = u32::try_from(f).expect("form index fits in u32");
        }
        t.end = (0..u32::try_from(n).expect("trie node count fits in u32")).map(|v| v + 1).collect();
        for v in (1..n).rev() {
            let p = t.parent[v] as usize;
            t.end[p] = t.end[p].max(t.end[v]);
        }
        t.char_index = cidx;
        let mut freq = vec![0usize; t.chars.len()];
        for &c in &t.ch[1..] {
            freq[c as usize] += 1;
        }
        let mut by: Vec<usize> = (0..t.chars.len()).collect();
        by.sort_by_key(|&c| (std::cmp::Reverse(freq[c]), c));
        t.char_bit = vec![63; t.chars.len()];
        for (rank, &c) in by.iter().enumerate().take(63) {
            t.char_bit[c] = u8::try_from(rank).expect("take(63) bounds rank < 63");
        }
        t.below = vec![0; n];
        for v in (1..n).rev() {
            let p = t.parent[v] as usize;
            t.below[p] |= t.below[v] | (1u64 << t.char_bit[t.ch[v] as usize]);
        }
        t.hot = (0..n)
            .map(|v| Hot {
                below: t.below[v],
                parent: t.parent[v],
                end: t.end[v],
                form: t.node_form[v],
                grand: t.grand[v],
                ch: t.ch[v],
                kind: t.kind[v],
            })
            .collect();
        t
    }

    /// Total number of nodes in the trie (including root).
    pub fn len(&self) -> usize {
        self.parent.len()
    }

    /// Returns `true` if the trie contains only the root node.
    pub fn is_empty(&self) -> bool {
        self.parent.len() <= 1
    }
}

/// The surface forms of a language selection.
#[derive(Debug, Default)]
pub struct Forms {
    /// Selected language codes used to build these forms.
    pub langs: Vec<String>,
    /// Deduplicated surface word forms.
    pub forms: Vec<String>,
    /// Maximum unigram frequency per form in words per million.
    pub ppm: Vec<f64>,
    /// Natural logarithm of `ppm` per form.
    pub log_ppm: Vec<f64>,
    /// Reverse lookup from form text to index.
    pub index: HashMap<String, u32>,
    /// Preorder char trie over `forms`.
    pub trie: CharTrie,
    /// Form indices by frequency (ppm desc, then index): the order token-path indexes are
    /// built in, so a partial index holds the most frequent forms.
    pub by_freq: Vec<u32>,
}

impl Forms {
    /// `BaseLex.build`: the forms of `langs` (first insertion order, highest ppm).
    pub fn build(lex: &lmk_core::Lexicons, langs: &[String]) -> Self {
        Self::build_n(lex, langs, SEARCH_WORDS)
    }

    /// [`Forms::build`] with the `n` most frequent words of each language's lexicon.
    pub fn build_n(lex: &lmk_core::Lexicons, langs: &[String], n: usize) -> Self {
        let mut index: HashMap<String, u32> = HashMap::new();
        let mut forms: Vec<String> = Vec::new();
        let mut ppm: Vec<f64> = Vec::new();
        for code in langs {
            for (w, f) in language_words_n(lex, code, n) {
                let t = title(&w);
                for form in [w, t] {
                    match index.get(&form) {
                        Some(&i) => {
                            if f > ppm[i as usize] {
                                ppm[i as usize] = f;
                            }
                        }
                        None => {
                            if valid_form(&form) && f > 0.0 {
                                index
                                    .insert(form.clone(), u32::try_from(forms.len()).expect("forms count fits in u32"));
                                forms.push(form);
                                ppm.push(f);
                            }
                        }
                    }
                }
            }
        }
        let log_ppm = ppm.iter().map(|p| p.ln()).collect();
        let trie = CharTrie::build(&forms);
        let mut by_freq: Vec<u32> = (0..u32::try_from(forms.len()).expect("forms count fits in u32")).collect();
        by_freq.sort_by(|&a, &b| ppm[b as usize].total_cmp(&ppm[a as usize]).then(a.cmp(&b)));
        Self { langs: langs.to_vec(), forms, ppm, log_ppm, index, trie, by_freq }
    }

    /// Number of surface forms in this selection.
    pub fn len(&self) -> usize {
        self.forms.len()
    }

    /// Returns `true` when there are no forms.
    pub fn is_empty(&self) -> bool {
        self.forms.is_empty()
    }
}

/// Token paths of `prefix + form` (prefix = R + lead) for the forms, sorted into trie order.
/// Paths live in one token arena (`span` per form); an empty span is no valid path (too long,
/// or not tokenized yet in a partial index).
#[derive(Debug)]
pub struct PathIndex {
    /// The text the paths start with.
    pub prefix: Vec<u8>,
    toks: Vec<u32>,
    // Per form: `start << 5 | len` in `toks` (len <= MAX_PATH_TOKENS).
    span: Vec<u32>,
    /// Valid forms sorted by path (lexicographic, shorter first; ties by form index).
    pub order: Vec<u32>,
    /// `cum[i]` = Σ ppm^tau of `order[..i]` (numpy cumsum order).
    pub cum: Vec<f64>,
    /// Unigram frequency exponent used in `cum`.
    pub tau: f64,
    /// Every form was tokenized (false: a partial index, see [`IndexBuild::snapshot`]).
    pub complete: bool,
}

fn valid_len(n: usize) -> bool {
    n > 0 && n <= MAX_PATH_TOKENS
}

impl PathIndex {
    /// The whole index at once (every form tokenized now).
    pub fn build(vocab: &Vocab, forms: &Forms, prefix: &[u8], tau: f64) -> Self {
        let mut b = IndexBuild::new(prefix, forms.len());
        b.step(vocab, forms, usize::MAX, &|| false);
        b.finish(forms, tau)
    }

    /// The path of form `fi` (empty: none).
    #[inline]
    pub fn path(&self, fi: usize) -> &[u32] {
        path_of(&self.toks, &self.span, u32::try_from(fi).expect("form index fits in u32"))
    }

    // An index of sorted valid forms (`order`): sums their frequencies.
    fn from_sorted(
        prefix: Vec<u8>,
        toks: Vec<u32>,
        span: Vec<u32>,
        order: Vec<u32>,
        forms: &Forms,
        tau: f64,
        complete: bool,
    ) -> Self {
        let mut ix = Self { prefix, toks, span, order, cum: Vec::new(), tau, complete };
        ix.sum(forms);
        ix
    }

    fn sum(&mut self, forms: &Forms) {
        let mut cum = Vec::with_capacity(self.order.len() + 1);
        let mut acc = 0.0f64;
        cum.push(0.0);
        for &i in &self.order {
            let g = if self.tau == 1.0 { forms.ppm[i as usize] } else { forms.ppm[i as usize].powf(self.tau) };
            acc += g;
            cum.push(acc);
        }
        self.cum = cum;
    }

    /// The index of `prefix = text[..b] ++ g` from `shared`, the index of `g` (see
    /// [`Encoder::word_split`](crate::vocab::Encoder::word_split)): a form whose first char
    /// splits like a letter (`letter`) has the path `pre ++ shared.path` (`pre` = the tokens of
    /// `text[..b]`), the others are tokenized here (`prefix + form`). Exactly
    /// [`PathIndex::build`] of `prefix` when `shared` is complete; O(forms), no tokenization of
    /// the letter forms. A partial `shared` gives a partial index.
    pub fn derive(
        shared: &PathIndex,
        pre: &[u32],
        prefix: &[u8],
        vocab: &Vocab,
        forms: &Forms,
        letter: &[bool],
        tau: f64,
    ) -> Self {
        let n = forms.len();
        let text = String::from_utf8_lossy(prefix);
        let mut toks: Vec<u32> = Vec::with_capacity(shared.toks.len() + shared.order.len() * pre.len() + 64);
        let mut span = vec![0u32; n];
        let mut lets: Vec<u32> = Vec::with_capacity(shared.order.len());
        for &fi in &shared.order {
            let f = fi as usize;
            if !letter[f] {
                continue;
            }
            let s = shared.path(f);
            if !valid_len(pre.len() + s.len()) {
                continue;
            }
            span[f] = pack(toks.len(), pre.len() + s.len());
            toks.extend_from_slice(pre);
            toks.extend_from_slice(s);
            lets.push(fi);
        }
        // (the forms that do not start with a letter: a few apostrophe forms, tokenized exactly)
        let mut others: Vec<u32> = Vec::new();
        for (f, &l) in letter.iter().enumerate() {
            if l {
                continue;
            }
            let ids = vocab.encode(&format!("{text}{}", forms.forms[f]));
            if valid_len(ids.len()) {
                span[f] = pack(toks.len(), ids.len());
                toks.extend_from_slice(&ids);
                others.push(u32::try_from(f).expect("form index fits in u32"));
            }
        }
        let mut ix = Self {
            prefix: prefix.to_vec(),
            toks,
            span,
            order: Vec::new(),
            cum: Vec::new(),
            tau,
            complete: shared.complete,
        };
        let key = |ix: &Self, a: u32, b: u32| ix.path(a as usize).cmp(ix.path(b as usize)).then(a.cmp(&b));
        others.sort_unstable_by(|&a, &b| key(&ix, a, b));
        // merge (the letter forms share `pre`: their order is the shared order)
        let mut order = Vec::with_capacity(lets.len() + others.len());
        let (mut i, mut j) = (0, 0);
        while i < lets.len() || j < others.len() {
            let take_l = j == others.len() || (i < lets.len() && key(&ix, lets[i], others[j]).is_lt());
            if take_l {
                order.push(lets[i]);
                i += 1;
            } else {
                order.push(others[j]);
                j += 1;
            }
        }
        ix.order = order;
        ix.sum(forms);
        ix
    }

    /// Sorted range `[lo, hi)` of the forms whose path starts with `node`.
    pub fn range(&self, node: &[u32]) -> (usize, usize) {
        let lo = self.order.partition_point(|&i| self.path(i as usize) < node);
        let hi = lo + self.order[lo..].partition_point(|&i| self.path(i as usize).starts_with(node));
        (lo, hi)
    }

    /// log Σ ppm^tau over a sorted range (`-inf` when empty).
    pub fn log_sum(&self, lo: usize, hi: usize) -> f64 {
        let s = self.cum[hi] - self.cum[lo];
        if s > 0.0 { s.ln() } else { NEG_INF }
    }

    /// log Σ ppm^tau over the forms whose path starts with `node`.
    pub fn prefix_log_sum(&self, node: &[u32]) -> f64 {
        let (lo, hi) = self.range(node);
        self.log_sum(lo, hi)
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        self.toks.len() * 4 + self.span.len() * 4 + self.order.len() * 4 + self.cum.len() * 8
    }
}

/// A [`PathIndex`] built a slice at a time: forms are tokenized in frequency order
/// (`Forms::by_freq`), so [`IndexBuild::snapshot`] is a usable partial index of the most frequent
/// forms at any point, and no step need take longer than its slice.
#[derive(Debug)]
pub struct IndexBuild {
    /// Prefix bytes shared by every path built here.
    pub prefix: Vec<u8>,
    text: String,
    /// Forms tokenized so far (a prefix of `by_freq`).
    pub done: usize,
    toks: Vec<u32>,
    span: Vec<u32>,
    // The valid forms tokenized so far, sorted by (path, index): each step merges its own
    // sorted forms in, so finishing costs no sort.
    sorted: Vec<u32>,
}

// A span (start, len) of a token arena, packed.
#[inline]
fn pack(start: usize, len: usize) -> u32 {
    debug_assert!(len <= MAX_PATH_TOKENS && start < 1 << 27);
    let start = u32::try_from(start).expect("arena start fits in u32");
    let len = u32::try_from(len).expect("path len fits in u32");
    (start << 5) | len
}

// The path of form `f` in a token arena.
#[inline]
fn path_of<'a>(toks: &'a [u32], span: &[u32], f: u32) -> &'a [u32] {
    let x = span[f as usize];
    let a = (x >> 5) as usize;
    &toks[a..a + (x & 31) as usize]
}

// `(path, index)` order of two forms of an arena.
#[inline]
fn path_cmp(toks: &[u32], span: &[u32], a: u32, b: u32) -> std::cmp::Ordering {
    path_of(toks, span, a).cmp(path_of(toks, span, b)).then(a.cmp(&b))
}

impl IndexBuild {
    /// Starts an incremental token-path build for `n_forms` forms under `prefix`.
    pub fn new(prefix: &[u8], n_forms: usize) -> Self {
        Self {
            prefix: prefix.to_vec(),
            text: String::from_utf8_lossy(prefix).into_owned(),
            done: 0,
            toks: Vec::with_capacity(n_forms * 3),
            span: vec![0; n_forms],
            sorted: Vec::with_capacity(n_forms),
        }
    }

    /// Tokenizes up to `n` more forms, checking `stop` every 256; returns whether every form is
    /// tokenized.
    pub fn step(&mut self, vocab: &Vocab, forms: &Forms, n: usize, stop: &dyn Fn() -> bool) -> bool {
        let end = self.done.saturating_add(n).min(forms.len());
        let mut s = String::with_capacity(self.text.len() + 40);
        let mut fresh: Vec<u32> = Vec::new();
        while self.done < end {
            if self.done.is_multiple_of(256) && self.done > 0 && stop() {
                break;
            }
            let f = forms.by_freq[self.done] as usize;
            s.clear();
            s.push_str(&self.text);
            s.push_str(&forms.forms[f]);
            let ids = vocab.encode(&s);
            if valid_len(ids.len()) {
                self.span[f] = pack(self.toks.len(), ids.len());
                self.toks.extend_from_slice(&ids);
                fresh.push(u32::try_from(f).expect("form index fits in u32"));
            }
            self.done += 1;
        }
        // merge the step's forms into the sorted ones (binary search per form, runs copied)
        let (toks, span) = (&self.toks, &self.span);
        fresh.sort_unstable_by(|&a, &b| path_cmp(toks, span, a, b));
        if self.sorted.is_empty() {
            self.sorted = fresh;
        } else if !fresh.is_empty() {
            let old = std::mem::take(&mut self.sorted);
            let mut out = Vec::with_capacity(old.len() + fresh.len());
            let mut i = 0;
            for &f in &fresh {
                let pos = i + old[i..].partition_point(|&o| path_cmp(toks, span, o, f).is_lt());
                out.extend_from_slice(&old[i..pos]);
                out.push(f);
                i = pos;
            }
            out.extend_from_slice(&old[i..]);
            self.sorted = out;
        }
        self.done >= forms.len()
    }

    /// Returns `true` when every form has been tokenized.
    pub fn complete(&self, forms: &Forms) -> bool {
        self.done >= forms.len()
    }

    /// The index (complete when every form is tokenized).
    pub fn finish(self, forms: &Forms, tau: f64) -> PathIndex {
        let complete = self.complete(forms);
        PathIndex::from_sorted(self.prefix, self.toks, self.span, self.sorted, forms, tau, complete)
    }

    /// A partial index of the forms tokenized so far (the others have no path).
    pub fn snapshot(&self, forms: &Forms, tau: f64) -> PathIndex {
        let complete = self.complete(forms);
        PathIndex::from_sorted(
            self.prefix.clone(),
            self.toks.clone(),
            self.span.clone(),
            self.sorted.clone(),
            forms,
            tau,
            complete,
        )
    }
}

/// Complete shared indexes kept per selection (by glued text: " ", "", ",", ".", "(", ... ;
/// ~26 B per form each: 2.5 MB for one language, 5 MB for two; the old per-`R + lead` cache
/// held 8 of ~60 B per form). A text with ( ) : ; ! ? " - / ... uses ~13.
pub const SHARED_INDEXES: usize = 16;
// Derived indexes kept (by `R + lead`, e.g. ", " or "\n": a shared index with a token prefix).
const DERIVED_INDEXES: usize = 4;
// Index builds in progress at most (the oldest is dropped).
const MAX_BUILDS: usize = 3;
// Forms tokenized per idle slice (~10 ms on device).
const IDLE_SLICE_FORMS: usize = 1024;

/// Token-path index work of a request (`timing.fused.index`).
#[derive(Clone, Copy, Debug, Default)]
pub struct IndexWork {
    /// Forms tokenized inside the request.
    pub forms: usize,
    /// Time spent (ms) tokenizing inside the request.
    pub ms: f64,
    /// Indexes derived from a shared one.
    pub derived: usize,
    /// Requests served from a partial index.
    pub partial: usize,
    /// The word switched from a partial to the complete index.
    pub upgraded: bool,
}

/// The token-path indexes of a selection's forms. Paths of `R + lead + form` depend on
/// `R + lead` only through the pre-tokenizer piece the form starts (`Vocab::word_split`): a
/// *shared* index per glued text `g` ("" , " ", "(", ...) holds `encode(g + form)`, and the
/// index of any `R + lead` ending in `g` is derived from it by prefixing the tokens before the
/// piece (`PathIndex::derive`, no tokenization). Shared indexes are built a slice at a time.
#[derive(Debug)]
pub struct PathIndexes {
    /// Underlying form set shared by all path indexes.
    pub forms: Rc<Forms>,
    // Per form: its first char splits like a letter (`Vocab::splits_like_letter`).
    letter: Vec<bool>,
    shared: Lru<(Vec<u8>, u64), Rc<PathIndex>>,
    derived: Lru<(Vec<u8>, u64), Rc<PathIndex>>,
    // Shared indexes being built (oldest first).
    builds: Vec<(Vec<u8>, u64, IndexBuild)>,
    // PREWARM_KEYS started by idle work (each once per selection: no idle churn).
    prewarmed: usize,
    /// Forms tokenized in total (idle included).
    pub tokenized: usize,
    /// Complete shared indexes built so far.
    pub built: usize,
}

impl PathIndexes {
    /// Creates a lazy token-path index manager for `forms` and `vocab`.
    pub fn new(forms: Rc<Forms>, vocab: &Vocab) -> Self {
        let letter =
            forms.forms.iter().map(|f| f.chars().next().is_some_and(|c| vocab.splits_like_letter(c))).collect();
        Self {
            forms,
            letter,
            shared: Lru::new(SHARED_INDEXES),
            derived: Lru::new(DERIVED_INDEXES),
            builds: Vec::new(),
            prewarmed: 0,
            tokenized: 0,
            built: 0,
        }
    }

    /// (complete shared indexes, builds in progress).
    pub fn state(&self) -> (usize, usize) {
        (self.shared.len(), self.builds.len())
    }

    /// The builds in progress, oldest first: (glued text, forms tokenized).
    pub fn building(&self) -> Vec<(&[u8], usize)> {
        self.builds.iter().map(|b| (b.0.as_slice(), b.2.done)).collect()
    }

    /// `(tokens before the piece, glued text g)` of the text `R + lead`: `g` is the text of the
    /// piece a form starts, the shared index's key. Without a known split (the toy
    /// vocabularies): `g` = the whole text, nothing shared.
    pub fn split(vocab: &Vocab, prefix: &[u8]) -> (Vec<u32>, Vec<u8>) {
        let text = String::from_utf8_lossy(prefix);
        if let Some(b) = vocab.word_split(&text).filter(|&b| b > 0 && text.as_bytes() == prefix) {
            let pre = vocab.encode(&text[..b]);
            // (a check of the split on the probe itself)
            let mut chk = pre.clone();
            chk.extend(vocab.encode(&format!("{}x", &text[b..])));
            if chk == vocab.encode(&format!("{text}x")) {
                return (pre, prefix[b..].to_vec());
            }
        }
        (Vec::new(), prefix.to_vec())
    }

    /// The complete index of `R + lead` if it can be had without tokenizing (cached, or derived
    /// from a complete shared index).
    pub fn ready(&mut self, vocab: &Vocab, prefix: &[u8], tau: f64, work: &mut IndexWork) -> Option<Rc<PathIndex>> {
        let key = (prefix.to_vec(), tau.to_bits());
        if let Some(p) = self.derived.get(&key) {
            return Some(p);
        }
        let (pre, g) = Self::split(vocab, prefix);
        let s = self.shared.get(&(g, tau.to_bits()))?;
        if pre.is_empty() {
            return Some(s);
        }
        let d = Rc::new(PathIndex::derive(&s, &pre, prefix, vocab, &self.forms, &self.letter, tau));
        work.derived += 1;
        self.derived.put(key, d.clone());
        Some(d)
    }

    /// The index of `R + lead`: ready, or its shared index's build advanced by at most
    /// `*budget` forms (spent from it; `stop` is checked every 256 forms) and, when still
    /// incomplete, a partial index of the forms tokenized so far. `None`: stopped.
    pub fn index(
        &mut self,
        vocab: &Vocab,
        prefix: &[u8],
        tau: f64,
        budget: &mut usize,
        stop: &dyn Fn() -> bool,
        work: &mut IndexWork,
    ) -> Option<Rc<PathIndex>> {
        if let Some(p) = self.ready(vocab, prefix, tau, work) {
            return Some(p);
        }
        let (pre, g) = Self::split(vocab, prefix);
        let t0 = Instant::now();
        let i = self.start_build(&g, tau);
        let forms = self.forms.clone();
        let b = &mut self.builds[i].2;
        let before = b.done;
        let complete = b.step(vocab, &forms, *budget, stop);
        let n = b.done - before;
        *budget = budget.saturating_sub(n);
        self.tokenized += n;
        work.forms += n;
        let shared = if complete {
            let (g, t, b) = self.builds.remove(i);
            let s = Rc::new(b.finish(&forms, tau));
            self.shared.put((g, t), s.clone());
            self.built += 1;
            s
        } else if stop() {
            work.ms += t0.elapsed().as_secs_f64() * 1000.0;
            return None;
        } else {
            work.partial += 1;
            Rc::new(self.builds[i].2.snapshot(&forms, tau))
        };
        work.ms += t0.elapsed().as_secs_f64() * 1000.0;
        if pre.is_empty() {
            return Some(shared);
        }
        let d = Rc::new(PathIndex::derive(&shared, &pre, prefix, vocab, &forms, &self.letter, tau));
        work.derived += 1;
        if d.complete {
            self.derived.put((prefix.to_vec(), tau.to_bits()), d.clone());
        }
        Some(d)
    }

    // The position of the build of `g` in `builds` (started when missing).
    fn start_build(&mut self, g: &[u8], tau: f64) -> usize {
        let t = tau.to_bits();
        if let Some(i) = self.builds.iter().position(|b| b.0 == g && b.1 == t) {
            return i;
        }
        if self.builds.len() >= MAX_BUILDS {
            // (the oldest build of a word's own glued text goes first, see `lettered`)
            let drop = self.builds.iter().position(|b| lettered(&b.0)).unwrap_or(0);
            self.builds.remove(drop);
        }
        self.builds.push((g.to_vec(), t, IndexBuild::new(g, self.forms.len())));
        self.builds.len() - 1
    }

    /// One idle slice: advances the oldest build of a glued text without letters, else starts the
    /// next PREWARM_KEYS build, else advances the oldest build left (finishing a build when
    /// done). True: it did some work.
    pub fn idle(&mut self, vocab: &Vocab, tau: f64) -> bool {
        let mut pick = self.builds.iter().position(|b| !lettered(&b.0));
        if pick.is_none() {
            while let Some(k) = PREWARM_KEYS.get(self.prewarmed) {
                self.prewarmed += 1;
                let (_, g) = Self::split(vocab, k.as_bytes());
                if !self.shared.contains(&(g.clone(), tau.to_bits())) {
                    pick = Some(self.start_build(&g, tau));
                    break;
                }
            }
        }
        let Some(i) = pick.or(if self.builds.is_empty() { None } else { Some(0) }) else { return false };
        let (_, t, b) = &mut self.builds[i];
        let tau = f64::from_bits(*t);
        let forms = self.forms.clone();
        let before = b.done;
        let complete = b.step(vocab, &forms, IDLE_SLICE_FORMS, &|| false);
        self.tokenized += b.done - before;
        if complete {
            let (g, t, b) = self.builds.remove(i);
            self.shared.put((g, t), Rc::new(b.finish(&forms, tau)));
            self.built += 1;
        }
        true
    }
}

// A glued text holding a letter or digit: a context ending in a word with the lead "" (the
// caret right after a word: a form would continue it), unique to that word, so its build goes
// after the reusable ones (in idle) and first when builds are dropped.
fn lettered(g: &[u8]) -> bool {
    String::from_utf8_lossy(g).chars().any(char::is_alphanumeric)
}

/// Glued texts whose shared path indexes idle time builds ahead (a slice per idle call): a
/// word after a space, at a text start / a line start / after " (" / a digit, and glued to
/// ",", ".", "(", "\"" (the next-word request right after such a mark has the lead "").
pub const PREWARM_KEYS: [&str; 6] = [" ", "", ",", ".", "(", "\""];

/// Work counters of one [`TrieDp::shortlist`] scan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScanStats {
    /// Trie nodes visited (the rest were skipped as whole subtrees).
    pub visited: usize,
    /// DP cells computed (a node's columns are computed when it is first visited, then one
    /// per tap while it stays relevant).
    pub cells: usize,
    /// Visited nodes whose subtree was skipped by the parent's bound.
    pub cut_pre: usize,
    /// Visited nodes whose subtree was skipped by their own bound.
    pub cut: usize,
}

/// The tap DP over a [`CharTrie`] (`align.py`'s recurrences, = [`lmk_core::align::Aligner`] in
/// f32), computed **lazily**: a node's DP cells exist only once a shortlist scan visited it,
/// and the scan skips every subtree that cannot hold one of the `k` best forms by
/// `total = lm + spatial`. Skipped nodes are caught up (their missing columns computed from
/// their parent's) when a later keystroke visits them, so the cells of visited nodes are
/// exactly the dense DP's and the shortlist is exactly the dense one (the same forms, the same
/// order; the guarantee is exact, see [`TrieDp::shortlist`]).
///
/// Columns are kept per tap (a backspace drops one); `update` keeps the common tap prefix.
#[derive(Debug, Default)]
pub struct TrieDp {
    /// Active tap distributions matched by columns `1..=taps.len()`.
    pub taps: Vec<Tap>,
    pen: Option<Penalties>,
    n_nodes: usize,
    // Column 0 (no tap): the sum of skips along the path.
    c0: Vec<f32>,
    // `cols[c - 1][v]` = DP[node v][after c taps], valid for `c <= lc[v]`.
    cols: Vec<Vec<f32>>,
    pool: Vec<Vec<f32>>,
    // Per node: its columns' state and the scan's values (packed: one cache line per node).
    st: Vec<St>,
    // Nodes with `lc > 0`.
    touched: Vec<u32>,
    // Match scores per tap per unique char: f32 (the DP) and f64 (the exact rescoring).
    mtabs: Vec<Vec<f32>>,
    /// Per-tap match scores in `f64` precision for exact rescoring.
    pub m64: Vec<Vec<f64>>,
    // Extra-tap cost of each tap (f32 / f64).
    extra: Vec<f32>,
    /// Extra-tap cost per tap in `f64` precision.
    pub extra64: Vec<f64>,

    // Per tap: char classes whose best match score exceeds `LEVELS[0]` / `LEVELS[1]` (the
    // remaining-taps bound, see `bound_terms`).
    good: Vec<[u64; 2]>,
    // `char_relation` per (candidate char, key), cached (it folds strings).
    rel: HashMap<(char, char), Option<f64>>,
    /// Diagnostics from the last [`TrieDp::shortlist`] scan.
    pub stats: ScanStats,
}

// A node's DP state. `lc`: tap columns computed (parents always have at least their
// children's). `tb`: a bound on the cells of the node's strict descendants after `lc` taps
// (see `TrieDp::bound_terms`). Per scan: `pm` = max of the current column over the ancestors
// (incl. the node), `bf` = the same with the completion cost `tail_char` (the spatial score of
// a form ending there), `sb` = the subtree's spatial bound `max(pm, tb)`.
#[derive(Clone, Copy, Debug)]
struct St {
    tb: f32,
    pm: f32,
    bf: f32,
    sb: f32,
    lc: u8,
}

// Slack added to the descendants' bound: it sums the per-tap gains in another order than the
// DP's chains (f32 rounding, a few ulps; the bound is otherwise exact).
const SLACK: f32 = 1e-3;

// Match-score levels of the remaining-taps bound: a tap none of whose class-mates in a
// subtree scores above `LEVELS[0]` gains at most `LEVELS[0]` there, ... (see
// `TrieDp::bound_terms`).
const LEVELS: [f32; 2] = [-0.75, -3.0];

impl TrieDp {
    /// Brings the taps to `taps` (keeps the common prefix: columns of later taps are dropped and
    /// will be recomputed lazily). Returns the number of new taps.
    pub fn update(&mut self, trie: &CharTrie, taps: &[Tap], pen: Penalties) -> usize {
        let n_nodes = trie.len();
        if self.pen != Some(pen) || self.n_nodes != n_nodes || self.c0.len() != n_nodes {
            self.pen = Some(pen);
            self.n_nodes = n_nodes;
            self.taps.clear();
            self.mtabs.clear();
            self.good.clear();
            self.m64.clear();
            self.extra.clear();
            self.extra64.clear();
            self.rel.clear();
            let skip = skips(&pen);
            let mut c0 = vec![0f32; n_nodes];
            for v in 1..n_nodes {
                c0[v] = c0[trie.parent[v] as usize] + skip[trie.kind[v] as usize];
            }
            self.st = c0.iter().map(|&h| St { tb: h, pm: 0.0, bf: 0.0, sb: 0.0, lc: 0 }).collect();
            self.c0 = c0;
            self.touched.clear();
            self.pool.extend(self.cols.drain(..).filter(|c| c.len() == n_nodes));
            self.pool.retain(|c| c.len() == n_nodes);
        }
        let common = self.taps.iter().zip(taps).take_while(|(a, b)| a == b).count();
        if common < self.taps.len() {
            self.truncate(trie, common);
        }
        let mut added = 0;
        for tap in &taps[common..] {
            self.push(trie, tap, &pen);
            added += 1;
        }
        added
    }

    fn truncate(&mut self, trie: &CharTrie, t: usize) {
        self.taps.truncate(t);
        self.mtabs.truncate(t);
        self.good.truncate(t);
        self.m64.truncate(t);
        self.extra.truncate(t);
        self.extra64.truncate(t);
        while self.cols.len() > t {
            let c = self.cols.pop().expect("loop condition ensures cols.len() > t");
            self.pool.push(c);
        }
        let touched = std::mem::take(&mut self.touched);
        let t_u8 = u8::try_from(t).unwrap_or(u8::MAX);
        for &v in &touched {
            let v = v as usize;
            let l_u8 = self.st[v].lc.min(t_u8);
            self.st[v].lc = l_u8;
            self.st[v].tb = self.c0[v];
            for c in 1..=usize::from(l_u8) {
                self.bound_terms(trie, v, c);
            }
        }
        self.touched = touched.into_iter().filter(|&v| self.st[v as usize].lc > 0).collect();
    }

    fn push(&mut self, trie: &CharTrie, tap: &Tap, pen: &Penalties) {
        let j = self.taps.len(); // the new tap's index
        let lower_arg = |t: &Tap| lower_char(t.argmax());
        let x =
            if j >= 1 && lower_arg(tap) == lower_arg(&self.taps[j - 1]) { pen.double_letter } else { pen.extra_tap }
                + if j == 0 { pen.first_edit } else { 0.0 };
        let rel = &mut self.rel;
        // (= lmk_core::align::tap_match, with the char relations cached)
        let m64: Vec<f64> = trie
            .chars
            .iter()
            .map(|&c| {
                lmk_core::align::logsumexp(tap.keys.iter().filter_map(|&(key, kp)| {
                    rel.entry((c, key)).or_insert_with(|| lmk_core::align::char_relation(c, key, pen)).map(|r| kp + r)
                }))
            })
            .collect();
        let m32: Vec<f32> = m64.iter().map(|&v| f32::saturating_from(v)).collect();
        let mut good = [0u64; 2];
        for (ci, &x) in m32.iter().enumerate().skip(1) {
            for (l, &lev) in LEVELS.iter().enumerate() {
                if x > lev {
                    good[l] |= 1u64 << trie.char_bit[ci];
                }
            }
        }
        self.good.push(good);
        self.mtabs.push(m32);
        self.m64.push(m64);
        self.extra.push(f32::saturating_from(x));
        self.extra64.push(x);
        self.taps.push(tap.clone());
        let buf = match self.pool.pop() {
            Some(b) => b,
            None => vec![0f32; self.n_nodes],
        };
        self.cols.push(buf);
    }

    #[inline]
    fn col(&self, c: usize, v: usize) -> f32 {
        if c == 0 { self.c0[v] } else { self.cols[c - 1][v] }
    }

    // Folds cell `c` of `v` into the bound on its strict descendants' cells: every path to one
    // passes a cell `(v, j)` (or swaps over `v` from its parent, landing on a child) and must
    // still consume the later taps among the descendants, each gaining at most `gain(t)`
    // (penalties and tap log-probs are <= 0). So after `c` taps the bound is
    // `max_j (col[j][v] + gain(j..c))` and the swaps' terms, kept incrementally:
    // `tb(c) = max(tb(c-1) + gain(c-1), col[c][v], col[c-2][parent] + transpose +
    // m[c-1][ch v] + gain(c-2))`.
    #[inline]
    fn bound_terms(&mut self, trie: &CharTrie, v: usize, c: usize) {
        let h = &trie.hot[v];
        let mut tb = self.st[v].tb + self.gain(c - 1, h.below);
        let x = self.col(c, v);
        if x > tb {
            tb = x;
        }
        if c >= 2 && v != 0 {
            let t = self.col(c - 2, h.parent as usize)
                + f32::saturating_from(self.pen.map_or(0.0, |p| p.transpose))
                + self.mtabs[c - 1][h.ch as usize]
                + self.gain(c - 2, h.below);
            if t > tb {
                tb = t;
            }
        }
        self.st[v].tb = tb;
    }

    // Computes the missing columns of `v` up to `n` (its parent and grandparent have theirs).
    #[inline]
    fn catch_up(&mut self, trie: &CharTrie, v: usize, n: usize, skip: &[f32; 4], transpose: f32) {
        let l = self.st[v].lc as usize;
        if l >= n {
            return;
        }
        let h = trie.hot[v];
        if l == 0 {
            self.touched.push(u32::try_from(v).expect("node index fits in u32"));
        }
        for c in l + 1..=n {
            let x = if v == 0 {
                self.col(c - 1, 0) + self.extra[c - 1]
            } else {
                // (the order of the dense recurrence: match, skip, extra tap, swap)
                let p = h.parent as usize;
                let ci = h.ch as usize;
                let m = &self.mtabs[c - 1];
                let mut best = self.col(c - 1, p) + m[ci];
                let s = self.col(c, p) + skip[h.kind as usize];
                if s > best {
                    best = s;
                }
                let e = self.col(c - 1, v) + self.extra[c - 1];
                if e > best {
                    best = e;
                }
                if c >= 2 {
                    let g = h.grand;
                    if g != u32::MAX {
                        let t = self.col(c - 2, g as usize)
                            + transpose
                            + m[trie.hot[p].ch as usize]
                            + self.mtabs[c - 2][ci];
                        if t > best {
                            best = t;
                        }
                    }
                }
                best
            };
            self.cols[c - 1][v] = x;
            self.st[v].lc = u8::try_from(c).expect("tap count fits in u8");
            self.bound_terms(trie, v, c);
            self.stats.cells += 1;
        }
    }

    // The most a path can gain consuming tap `t` among the descendants of a node whose subtree
    // holds the char classes `below`: a match (at most the best match score of those classes,
    // bounded by the levels), an extra tap, or half a swap (each swapped char is a descendant
    // too, the swap penalty <= 0); all <= 0.
    #[inline]
    fn gain(&self, t: usize, below: u64) -> f32 {
        let g = &self.good[t];
        let m = if below & g[0] != 0 {
            0.0
        } else if below & g[1] != 0 {
            LEVELS[0]
        } else {
            LEVELS[1]
        };
        let x = self.extra[t];
        if x > m { x } else { m }
    }

    /// The `k` best forms by `lm[f] + spatial(f)` (value desc, then index asc), spatial = the
    /// DP's best full alignment over the form's prefixes (completion is free), for the taps of
    /// the last [`TrieDp::update`] (at least one).
    ///
    /// `maxlm[v]` must bound `lm` of every form in `v`'s subtree from above. A subtree is
    /// skipped when `maxlm[v]` plus a bound on its forms' spatial scores is below the current
    /// k-th best total (the larger of the `seeds`' k-th best and the forms seen so far): the
    /// forms below `v` score at most the ancestors' current cells (`pm`, free completion) or a
    /// descendant's cell, which is bounded by `v`'s cells plus the most the remaining taps can
    /// gain among the subtree's chars (`bound_terms`; no DP move gains score: penalties and tap
    /// log-probs are <= 0). A node is first tested with its parent's bound (no cells computed).
    /// So no form that could be among the `k` best is skipped: the result is the dense
    /// shortlist exactly (the same forms, the same order); `prune = false` visits every node.
    pub fn shortlist(
        &mut self,
        trie: &CharTrie,
        lm: &[f64],
        maxlm: &[f64],
        seeds: &[u32],
        k: usize,
        prune: bool,
    ) -> Vec<usize> {
        let n = self.taps.len();
        assert!(n >= 1, "shortlist needs taps");
        let pen = self.pen.expect("TrieDp::update must run before shortlist");
        let skip = skips(&pen);
        let transpose = f32::saturating_from(pen.transpose);
        let tail = f32::saturating_from(pen.tail_char);
        self.stats = ScanStats::default();
        let by = |a: &(f64, u32), b: &(f64, u32)| {
            b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1))
        };
        // a lower bound on the k-th best total: the seeds' (e.g. the last shortlist)
        let mut theta = NEG_INF;
        if prune && seeds.len() >= k && k > 0 {
            let mut tots: Vec<f64> = Vec::with_capacity(seeds.len());
            let mut path: Vec<usize> = Vec::new();
            for &f in seeds {
                let f = f as usize;
                if f >= lm.len() || lm[f] == NEG_INF {
                    continue;
                }
                path.clear();
                let mut v = trie.form_node[f] as usize;
                while v != 0 {
                    path.push(v);
                    v = trie.hot[v].parent as usize;
                }
                self.catch_up(trie, 0, n, &skip, transpose);
                let mut b = self.col(n, 0);
                for &v in path.iter().rev() {
                    self.catch_up(trie, v, n, &skip, transpose);
                    let x = self.col(n, v);
                    let bt = b + tail;
                    b = if bt > x { bt } else { x };
                }
                tots.push(lm[f] + f64::from(b));
            }
            if tots.len() >= k {
                tots.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                theta = tots[k - 1];
            }
        }
        // the k best so far (root: the worst kept, whose total bounds the rest)
        let mut heap: std::collections::BinaryHeap<Worse> = std::collections::BinaryHeap::with_capacity(k + 1);
        let mut thr = NEG_INF;
        self.catch_up(trie, 0, n, &skip, transpose);
        let c_root = self.col(n, 0);
        {
            let r = &mut self.st[0];
            r.pm = c_root;
            r.bf = c_root;
            r.sb = c_root.max(r.tb + SLACK);
        }
        let n_nodes = trie.len();
        let hot = &trie.hot;
        let mut visited = 1;
        let mut v = 1usize;
        while v < n_nodes {
            let h = hot[v];
            let p = h.parent as usize;
            if prune {
                let th = if thr > theta { thr } else { theta };
                // the parent's bound covers this node's cells: skip without computing them
                if maxlm[v] + f64::from(self.st[p].sb) < th {
                    self.stats.cut_pre += 1;
                    v = h.end as usize;
                    continue;
                }
            }
            self.catch_up(trie, v, n, &skip, transpose);
            let x = self.col(n, v);
            let sp = self.st[p];
            let pm = if sp.pm > x { sp.pm } else { x };
            let b = sp.bf + tail;
            let bf = if b > x { b } else { x };
            // (the forms below: the ancestors' cells (pm, incl. this node's) or a descendant's)
            let tb = self.st[v].tb + SLACK;
            let sb = if pm > tb { pm } else { tb };
            visited += 1;
            let mut cut = false;
            if prune {
                let th = if thr > theta { thr } else { theta };
                cut = maxlm[v] + f64::from(sb) < th;
            }
            {
                let s = &mut self.st[v];
                s.pm = pm;
                s.bf = bf;
                s.sb = sb;
            }
            if cut {
                self.stats.cut += 1;
                v = h.end as usize;
                continue;
            }
            let f = h.form;
            if f != u32::MAX {
                let l = lm[f as usize];
                if l != NEG_INF {
                    let tot = l + f64::from(bf);
                    if tot != NEG_INF && k > 0 {
                        let e = Worse(tot, f);
                        if heap.len() < k {
                            heap.push(e);
                        } else if e < *heap.peek().expect("shortlist heap non-empty once len == k") {
                            heap.pop();
                            heap.push(e);
                        }
                        if heap.len() == k {
                            thr = heap.peek().expect("shortlist heap non-empty once len == k").0;
                        }
                    }
                }
            }
            v += 1;
        }
        self.stats.visited = visited;
        let mut buf: Vec<(f64, u32)> = heap.into_iter().map(|w| (w.0, w.1)).collect();
        buf.sort_unstable_by(by);
        buf.into_iter().map(|x| x.1 as usize).collect()
    }

    /// The spatial score (best full alignment over the prefixes) of the form at `v`, valid after
    /// a scan that visited `v`.
    pub fn spatial_at(&self, v: usize) -> f32 {
        self.st[v].bf
    }

    /// DP cell of `v` after the last tap, if computed (tests).
    pub fn cell(&self, v: usize) -> Option<f32> {
        let n = self.taps.len();
        (self.st[v].lc as usize >= n).then(|| self.col(n, v))
    }

    /// Bytes held by the columns.
    pub fn bytes(&self) -> usize {
        (self.cols.len() + self.pool.len()) * self.n_nodes * 4 + self.n_nodes * 21
    }
}

/// The exact alignment scores of words against the taps of a [`TrieDp`]: bit-identical to
/// [`lmk_core::align::Aligner`]'s `spatial` / `full` (the same f64 operations in the same
/// order), without its per-prefix memo (no allocation per word; the match scores come from the
/// DP's per-tap tables).
#[derive(Debug)]
pub struct FastAlign<'a> {
    dp: &'a TrieDp,
    trie: &'a CharTrie,
    pen: Penalties,
    n: usize,
    row0: Vec<f64>,
    tail: f64,
    // Match scores of chars outside the trie, per tap.
    other: HashMap<char, Vec<f64>>,
    rows: [Vec<f64>; 3],
}

impl<'a> FastAlign<'a> {
    /// Creates an exact aligner reusing precomputed match and extra-tap tables from `dp`.
    pub fn new(dp: &'a TrieDp, trie: &'a CharTrie) -> Self {
        let pen = dp.pen.unwrap_or_default();
        let n = dp.taps.len();
        let mut row0 = vec![0.0];
        for &x in &dp.extra64 {
            let last = *row0.last().expect("DP row0 initialized with 0.0");
            row0.push(last + x);
        }
        let tail = if n > 0 { pen.tail_char } else { 0.0 };
        Self {
            dp,
            trie,
            pen,
            n,
            row0,
            tail,
            other: HashMap::new(),
            rows: [vec![0.0; n + 1], vec![0.0; n + 1], vec![0.0; n + 1]],
        }
    }

    fn matches(&mut self, c: char) -> MatchRef {
        if let Some(&ci) = self.trie.char_index.get(&c) {
            MatchRef::Trie(ci as usize)
        } else {
            if !self.other.contains_key(&c) {
                let v = self.dp.taps.iter().map(|t| tap_match(c, t, &self.pen)).collect();
                self.other.insert(c, v);
            }
            MatchRef::Other(c)
        }
    }

    #[inline]
    fn m(&self, r: MatchRef, j: usize) -> f64 {
        match r {
            MatchRef::Trie(ci) => self.dp.m64[j][ci],
            MatchRef::Other(c) => self.other[&c][j],
        }
    }

    /// `(Aligner::spatial(word), Aligner::full(word))`.
    pub fn spatial_full(&mut self, word: &str) -> (f64, f64) {
        let n = self.n;
        let pen = self.pen;
        let [mut p2, mut prev, mut cur] = std::mem::take(&mut self.rows);
        prev.copy_from_slice(&self.row0);
        let mut best_full = self.row0[n];
        let mut c_prev: Option<(char, MatchRef)> = None;
        let mut i = 0usize;
        for c in word.chars() {
            i += 1;
            let mc = self.matches(c);
            let skip = if is_word_punct(c) {
                pen.apostrophe
            } else if i >= 2 && eq_lower(c, c_prev.expect("c_prev populated for i >= 2").0) {
                pen.double_letter
            } else {
                pen.skip_char + if i == 1 { pen.first_edit } else { 0.0 }
            };
            cur[0] = prev[0] + skip;
            for j in 1..=n {
                let mut v = prev[j - 1] + self.m(mc, j - 1);
                let s = prev[j] + skip;
                if s > v {
                    v = s;
                }
                let e = cur[j - 1] + self.dp.extra64[j - 1];
                if e > v {
                    v = e;
                }
                if i >= 2 && j >= 2 {
                    let cp = c_prev.expect("c_prev populated for i >= 2").1;
                    let t = p2[j - 2] + pen.transpose + self.m(cp, j - 1) + self.m(mc, j - 2);
                    if t > v {
                        v = t;
                    }
                }
                cur[j] = v;
            }
            let b = best_full + self.tail;
            best_full = if cur[n] > b { cur[n] } else { b };
            std::mem::swap(&mut p2, &mut prev);
            std::mem::swap(&mut prev, &mut cur);
            c_prev = Some((c, mc));
        }
        let full = prev[n];
        self.rows = [p2, prev, cur];
        (best_full, full)
    }
}

// A shortlist entry ordered by "worse": a lower total, then (ties) a higher form index (the
// dense shortlist keeps the lower index), so a max-heap's root is the worst kept entry.
#[derive(Clone, Copy, Debug)]
struct Worse(f64, u32);

impl PartialEq for Worse {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == std::cmp::Ordering::Equal
    }
}
impl Eq for Worse {}
impl PartialOrd for Worse {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Worse {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.total_cmp(&self.0).then(self.1.cmp(&o.1))
    }
}

#[derive(Clone, Copy, Debug)]
enum MatchRef {
    Trie(usize),
    Other(char),
}

fn skips(pen: &Penalties) -> [f32; 4] {
    [
        f32::saturating_from(pen.skip_char),
        f32::saturating_from(pen.apostrophe),
        f32::saturating_from(pen.double_letter),
        f32::saturating_from(pen.skip_char + pen.first_edit),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use lmk_core::align::{Aligner, TapSrc};

    fn tap(keys: &[(char, f64)]) -> Tap {
        Tap::new(keys.to_vec(), TapSrc::Touch)
    }

    #[test]
    fn trie_dp_matches_the_aligner() {
        let forms: Vec<String> =
            ["the", "they", "there", "teh", "hello", "help", "don't", "I'm", "off", "œuvre", "a", "aa"]
                .iter()
                .map(ToString::to_string)
                .collect();
        let trie = CharTrie::build(&forms);
        let pen = Penalties::default();
        let taps = [
            tap(&[('t', -0.2), ('r', -2.0), ('y', -2.5)]),
            tap(&[('e', -0.3), ('w', -1.8)]),
            tap(&[('h', -0.4), ('g', -1.5), ('j', -2.0)]),
            tap(&[('y', -0.5), ('t', -1.2)]),
            tap(&[('y', -0.6), ('u', -1.0)]),
        ];
        let mut dp = TrieDp::default();
        let lm = vec![0.0; forms.len()];
        let maxlm = vec![0.0; trie.len()];
        for n in [1usize, 2, 3, 5, 2, 4] {
            dp.update(&trie, &taps[..n], pen);
            // (no pruning: every node visited)
            dp.shortlist(&trie, &lm, &maxlm, &[], forms.len(), false);
            let mut al = Aligner::new(&taps[..n], pen).unwrap();
            let mut fa = FastAlign::new(&dp, &trie);
            for (f, w) in forms.iter().enumerate() {
                let node = trie.form_node[f] as usize;
                let want = al.spatial(w);
                let got = f64::from(dp.spatial_at(node));
                assert!((want - got).abs() < 1e-4 || (want == NEG_INF && got == NEG_INF), "{w} n={n}: {want} vs {got}");
                let want_full = al.full(w);
                let got_full = f64::from(dp.cell(node).unwrap());
                assert!((want_full - got_full).abs() < 1e-4, "{w} full n={n}: {want_full} vs {got_full}");
                // the fast exact aligner: bit-identical
                assert_eq!(fa.spatial_full(w), (want, want_full), "{w} n={n}");
            }
            for w in ["", "x", "Zürich", "tthe", "hllo", "dont"] {
                assert_eq!(fa.spatial_full(w), (al.spatial(w), al.full(w)), "{w} n={n}");
            }
        }
        // other taps of the same count (a one-letter word, then the next word's first tap; a
        // corrected last tap): the columns of the replaced taps must not be reused
        for other in [vec![tap(&[('h', -0.1)])], vec![taps[0].clone(), tap(&[('o', -0.2), ('i', -1.9)])]] {
            dp.update(&trie, &other, pen);
            dp.shortlist(&trie, &lm, &maxlm, &[], forms.len(), false);
            let mut al = Aligner::new(&other, pen).unwrap();
            for (f, w) in forms.iter().enumerate() {
                let got = f64::from(dp.spatial_at(trie.form_node[f] as usize));
                assert!((al.spatial(w) - got).abs() < 1e-4, "{w}: {} vs {got}", al.spatial(w));
            }
        }
    }

    // A tiny deterministic generator (tests only).
    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        *seed >> 33
    }

    // The pruned shortlist is the dense one (the same forms in the same order) for random
    // forms, LMs and taps, typed and backspaced; its cells equal the dense cells.
    #[test]
    fn pruned_shortlist_equals_the_dense_one() {
        let mut seed = 7u64;
        let alpha: Vec<char> = "abcdeéhilnorstuT'".chars().collect();
        let mut forms: Vec<String> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        while forms.len() < 3000 {
            let len = 1 + usize::try_from(lcg(&mut seed) % 8).unwrap();
            let w: String =
                (0..len).map(|_| alpha[usize::try_from(lcg(&mut seed) % alpha.len() as u64).unwrap()]).collect();
            if seen.insert(w.clone()) {
                forms.push(w);
            }
        }
        let trie = CharTrie::build(&forms);
        let pen = Penalties::default();
        let mut pruned = TrieDp::default();
        let mut dense = TrieDp::default();
        let keys: Vec<char> = "abcdehilnorstu".chars().collect();
        let mut taps: Vec<Tap> = Vec::new();
        let mut seeds: Vec<u32> = Vec::new();
        let (mut visited, mut total) = (0usize, 0usize);
        for step in 0..60 {
            // lm: mostly rare words, a few frequent ones (like a lexicon); NEG_INF: invalid
            let lm: Vec<f64> = (0..forms.len())
                .map(|_| match lcg(&mut seed) % 20 {
                    0 => NEG_INF,
                    1 => -1.0 - f64::lossy_from(lcg(&mut seed) % 50) / 10.0,
                    _ => -8.0 - f64::lossy_from(lcg(&mut seed) % 200) / 10.0,
                })
                .collect();
            let mut maxlm = vec![NEG_INF; trie.len()];
            for (f, &v) in trie.form_node.iter().enumerate() {
                maxlm[v as usize] = lm[f];
            }
            for v in (1..trie.len()).rev() {
                let p = trie.parent[v] as usize;
                maxlm[p] = maxlm[p].max(maxlm[v]);
            }
            if step % 7 == 6 && !taps.is_empty() {
                taps.pop();
            } else if taps.len() < 9 {
                let c = keys[usize::try_from(lcg(&mut seed) % keys.len() as u64).unwrap()];
                let o = keys[usize::try_from(lcg(&mut seed) % keys.len() as u64).unwrap()];
                taps.push(tap(&[(c, -0.3), (o, -1.4)]));
            } else {
                taps.clear();
                taps.push(tap(&[('t', 0.0)]));
            }
            pruned.update(&trie, &taps, pen);
            dense.update(&trie, &taps, pen);
            for k in [1usize, 5, 48] {
                let a = pruned.shortlist(&trie, &lm, &maxlm, &seeds, k, true);
                visited += pruned.stats.visited;
                let b = dense.shortlist(&trie, &lm, &maxlm, &[], k, false);
                total += dense.stats.visited;
                assert_eq!(a, b, "step {step} k {k} taps {}", taps.len());
                for &f in &a {
                    let v = trie.form_node[f] as usize;
                    assert_eq!(pruned.cell(v).map(f32::to_bits), dense.cell(v).map(f32::to_bits));
                    assert_eq!(pruned.spatial_at(v).to_bits(), dense.spatial_at(v).to_bits());
                }
                if k == 48 {
                    seeds = a.iter().map(|&f| u32::try_from(f).unwrap()).collect();
                }
            }
        }
        assert!(visited < total, "{visited} of {total} nodes visited");
    }

    #[test]
    fn side_lexicon_is_incremental() {
        let mut s = SideLex::default();
        s.update("Ich habe die Zugtickets ");
        assert_eq!(s.words().collect::<Vec<_>>(), vec![("Ich", 1), ("habe", 1), ("die", 1), ("Zugtickets", 1)]);
        assert_eq!((s.rebuilds, s.appends), (0, 1));
        // the user goes on typing: only the new words are scanned; the word at the caret waits
        assert_eq!(s.update("Ich habe die Zugtickets gekauft, die Zugt"), 2);
        assert_eq!(s.words().find(|w| w.0 == "die"), Some(("die", 2)));
        assert_eq!(s.words().find(|w| w.0 == "Zugt"), None);
        assert_eq!((s.rebuilds, s.appends), (0, 2));
        assert_eq!(s.update("Ich habe die Zugtickets gekauft, die Zugtickets. "), 1);
        assert_eq!(s.words().find(|w| w.0 == "Zugtickets"), Some(("Zugtickets", 2)));
        // an edit (another text): rebuilt
        s.update("Wir nehmen den Zug - morgen l'homme don't ");
        assert_eq!(s.rebuilds, 1);
        let w: Vec<&str> = s.words().map(|w| w.0).collect();
        assert_eq!(w, vec!["Wir", "nehmen", "den", "Zug", "morgen", "l'homme", "don't"]);
        assert_eq!(side_words("x-ray- 2024 ab12 "), vec!["x-ray", "ab"]);
    }

    #[test]
    fn forms_and_title_case() {
        assert_eq!(title("ßa"), "SSa");
        assert!(valid_form("don't"));
        assert!(!valid_form("-ab"));
        assert!(!valid_form("a--b"));
        assert!(!valid_form("a b"));
        assert!(!valid_form(&"a".repeat(33)));
    }
}
