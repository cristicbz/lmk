//! Token id ↔ bytes tables, token classes and string-constraint lookups for search.
//! Masks are kept as sorted id lists: the search only ever scans the allowed ids of a row.

use std::collections::HashMap;
use std::fmt;

use lmk_core::text::{first_char, strip_continuation, utf8_split};
use lmk_core::unicode::{fold_char, is_word_body, lower_char};
use lmk_num::SaturatingFrom;

/// Chars of each token kept for the tap-aware candidate tables.
pub const CODE_CHARS: usize = 6;

/// Text → token ids (the model's tokenizer; the toy vocabularies use greedy longest match).
pub trait Encoder {
    /// Encodes `text` into model token ids.
    fn encode(&self, text: &str) -> Vec<u32>;

    /// The pre-tokenizer's split before a word appended to `text` (lmk-model's
    /// `Tokenizer::word_split`): a byte offset `b` such that for every word whose first char
    /// [`Encoder::splits_like_letter`], `encode(text + word) == encode(text[..b]) ++
    /// encode(text[b..] + word)`. `None` (the default): unknown, nothing is shared.
    fn word_split(&self, _text: &str) -> Option<usize> {
        None
    }

    /// See [`Encoder::word_split`].
    fn splits_like_letter(&self, _c: char) -> bool {
        false
    }
}

impl<F: Fn(&str) -> Vec<u32>> Encoder for F {
    fn encode(&self, text: &str) -> Vec<u32> {
        self(text)
    }
}

/// Metadata for one unique vocabulary character (`Vocab::chars`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CharInfo {
    /// Padding slot at index 0 for tokens shorter than `CODE_CHARS`.
    Pad,
    /// Single Unicode scalar value and its precomputed 1-to-1 mappings.
    Char {
        /// Scalar value represented by this slot.
        code: char,
        /// 1-to-1 lowercase mapping, or `None` when lowercasing expands to multiple chars.
        lower: Option<char>,
        /// 1-to-1 folded mapping, or `None` when folding expands to multiple chars.
        fold: Option<char>,
        /// `true` when `lower != Some(code)`.
        upper: bool,
        /// `true` when `fold` is an ASCII vowel (`a e i o u y`).
        vowel: bool,
    },
}

/// Vocabulary tables of one model.
pub struct Vocab {
    /// Bytes per model id (padding / special rows → their content or empty).
    pub tok_bytes: Vec<Box<[u8]>>,
    /// End-of-sequence token id.
    pub eos: u32,
    /// Rows of the LM head (>= tokenizer size).
    pub n_model: usize,
    /// Ordinary BPE tokens (not special, not padding).
    pub regular: Vec<bool>,
    /// Ids the LM may emit (regular + EOS).
    pub lm_valid: Vec<bool>,
    /// First char is not a word-body char (+ EOS).
    pub boundary: Vec<bool>,
    /// `word_k0` per token (its length for non-regular tokens).
    pub k0: Vec<u16>,
    /// The whole token can continue a word.
    pub word: Vec<bool>,
    /// `" "` followed by word-compatible bytes (incl. `" "` itself).
    pub space_word: Vec<bool>,
    /// The first `CODE_CHARS` chars of each token as indices into `chars` (0 = padding).
    pub char_ids: Vec<[u32; CODE_CHARS]>,
    /// Distinct chars of `char_ids` (index 0: padding).
    pub chars: Vec<CharInfo>,
    bytes_to_id: HashMap<Box<[u8]>, u32>,
    // Regular token ids sorted by bytes.
    sorted_ids: Vec<u32>,
    /// Maximum byte length among regular tokens.
    pub max_len: usize,
    encoder: Box<dyn Encoder>,
    /// Sorted id lists of the boundary static mask.
    pub boundary_ids: Vec<u32>,
    /// Sorted id list of tokens that continue a word.
    pub word_ids: Vec<u32>,
    /// Sorted id list of tokens that continue or space-prefix a word.
    pub wordsp_ids: Vec<u32>,
    /// Sorted id list of ordinary BPE tokens.
    pub regular_ids: Vec<u32>,
}

impl fmt::Debug for Vocab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Vocab").field("n_model", &self.n_model).field("eos", &self.eos).finish_non_exhaustive()
    }
}

/// Smallest byte offset `k` such that `tb[k..]` can be part of a word: after dropping leading
/// UTF-8 continuation bytes, the bytes decode (allowing an incomplete final sequence) to
/// word-body chars only. Monotone in `k`.
pub fn word_k0(tb: &[u8]) -> usize {
    for k in 0..=tb.len() {
        let body = strip_continuation(&tb[k..]);
        if let Some((s, _)) = utf8_split(body)
            && s.chars().all(is_word_body)
        {
            return k;
        }
    }
    tb.len()
}

fn single(s: &str) -> Option<char> {
    let mut it = s.chars();
    match (it.next(), it.next()) {
        (Some(c), None) => Some(c),
        _ => None,
    }
}

impl CharInfo {
    fn of(c: char) -> Self {
        let lower = single(&lower_char(c));
        let fold = single(&fold_char(c));
        Self::Char {
            code: c,
            lower,
            fold,
            upper: lower != Some(c),
            vowel: matches!(fold, Some('a' | 'e' | 'i' | 'o' | 'u' | 'y')),
        }
    }
}

impl Vocab {
    /// Builds every table from raw token bytes (`regular` marks ordinary BPE tokens).
    pub fn from_tokens(tok_bytes: Vec<Box<[u8]>>, regular: Vec<bool>, eos: u32, encoder: Box<dyn Encoder>) -> Self {
        let n = tok_bytes.len();
        assert_eq!(regular.len(), n);
        let mut lm_valid = regular.clone();
        lm_valid[eos as usize] = true;
        let mut k0 = vec![0u16; n];
        let mut boundary = vec![false; n];
        let mut first_byte = vec![-1i16; n];
        let mut char_ids = vec![[0u32; CODE_CHARS]; n];
        let mut chars = vec![CharInfo::Pad];
        let mut char_index: HashMap<char, u32> = HashMap::new();
        for i in 0..n {
            let tb = &tok_bytes[i];
            if !regular[i] {
                k0[i] = u16::saturating_from(tb.len());
                continue;
            }
            first_byte[i] = tb.first().map_or(-1, |&b| i16::from(b));
            k0[i] = u16::saturating_from(word_k0(tb));
            let fc = first_char(tb);
            boundary[i] = fc.is_some_and(|c| !is_word_body(c));
            if !tb.is_empty()
                && !(0x80..0xC0).contains(&tb[0])
                && let Some((s, _)) = utf8_split(tb)
            {
                for (j, c) in s.chars().take(CODE_CHARS).enumerate() {
                    let id = *char_index.entry(c).or_insert_with(|| {
                        chars.push(CharInfo::of(c));
                        u32::try_from(chars.len() - 1).expect("vocab char count fits in u32")
                    });
                    char_ids[i][j] = id;
                }
            }
        }
        boundary[eos as usize] = true;
        let lengths: Vec<usize> = tok_bytes.iter().map(|t| t.len()).collect();
        let word: Vec<bool> = (0..n).map(|i| regular[i] && k0[i] == 0 && lengths[i] > 0).collect();
        let space_word: Vec<bool> = (0..n).map(|i| regular[i] && first_byte[i] == 0x20 && k0[i] <= 1).collect();
        let mut bytes_to_id = HashMap::new();
        let mut sorted_ids: Vec<u32> = Vec::new();
        for i in 0..n {
            if regular[i] {
                let id = u32::try_from(i).expect("vocab size fits in u32");
                bytes_to_id.insert(tok_bytes[i].clone(), id);
                sorted_ids.push(id);
            }
        }
        // Python sorts (bytes, id) pairs
        sorted_ids.sort_by(|&a, &b| tok_bytes[a as usize].cmp(&tok_bytes[b as usize]).then(a.cmp(&b)));
        let max_len = (0..n).filter(|&i| regular[i]).map(|i| lengths[i]).max().unwrap_or(0);
        let n_u32 = u32::try_from(n).expect("vocab size fits in u32");
        let ids = |m: &[bool]| (0..n_u32).filter(|&i| m[i as usize]).collect::<Vec<u32>>();
        let wordsp: Vec<bool> = (0..n).map(|i| word[i] || space_word[i]).collect();
        Self {
            boundary_ids: ids(&boundary),
            word_ids: ids(&word),
            wordsp_ids: ids(&wordsp),
            regular_ids: ids(&regular),
            tok_bytes,
            eos,
            n_model: n,
            regular,
            lm_valid,
            boundary,
            k0,
            word,
            space_word,
            char_ids,
            chars,
            bytes_to_id,
            sorted_ids,
            max_len,
            encoder,
        }
    }

    /// Tables from a Hugging Face `tokenizer.json` (byte-level BPE vocab + added tokens),
    /// padded to `n_model` rows (the LM head size). EOS is `<|endoftext|>`.
    pub fn from_tokenizer_json(json: &[u8], n_model: usize, encoder: Box<dyn Encoder>) -> Result<Self, String> {
        let tj: serde_json::Value = serde_json::from_slice(json).map_err(|e| format!("tokenizer.json: {e}"))?;
        let dec = byte_decoder();
        let mut tok_bytes: Vec<Box<[u8]>> = vec![Box::default(); n_model];
        let mut regular = vec![false; n_model];
        let vocab = tj["model"]["vocab"].as_object().ok_or("tokenizer.json: model.vocab missing")?;
        for (s, i) in vocab {
            let i = usize::try_from(i.as_u64().ok_or("tokenizer.json: bad id")?)
                .map_err(|_| "tokenizer.json: id out of range")?;
            if i < n_model {
                let bytes: Option<Vec<u8>> = s.chars().map(|c| dec.get(&c).copied()).collect();
                tok_bytes[i] = bytes.ok_or_else(|| format!("tokenizer.json: token {s:?} is not byte-level"))?.into();
                regular[i] = true;
            }
        }
        let mut eos = None;
        for t in tj["added_tokens"].as_array().map_or_default(Vec::as_slice) {
            let (Some(i), Some(content)) = (t["id"].as_u64(), t["content"].as_str()) else { continue };
            let Ok(i) = usize::try_from(i) else { continue };
            if i < n_model {
                tok_bytes[i] = content.as_bytes().into();
                regular[i] = false;
                if content == "<|endoftext|>" {
                    eos = Some(u32::try_from(i).map_err(|_| "tokenizer.json: eos id out of range")?);
                }
            }
        }
        let eos = eos.ok_or("tokenizer.json: no <|endoftext|> token")?;
        Ok(Self::from_tokens(tok_bytes, regular, eos, encoder))
    }

    /// Encodes `text` using the configured [`Encoder`].
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encoder.encode(text)
    }

    /// [`Encoder::word_split`].
    pub fn word_split(&self, text: &str) -> Option<usize> {
        self.encoder.word_split(text)
    }

    /// [`Encoder::splits_like_letter`].
    pub fn splits_like_letter(&self, c: char) -> bool {
        self.encoder.splits_like_letter(c)
    }

    /// Returns the raw byte sequence for token `id`.
    pub fn tok(&self, id: u32) -> &[u8] {
        &self.tok_bytes[id as usize]
    }

    /// Looks up the regular token id matching `bytes`.
    pub fn id_of(&self, bytes: &[u8]) -> Option<u32> {
        self.bytes_to_id.get(bytes).copied()
    }

    /// Concatenates the byte sequences for `ids`.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter().flat_map(|&i| self.tok(i).iter().copied()).collect()
    }

    /// Regular tokens that are non-empty prefixes of `rem` (including `rem` itself), shortest
    /// first.
    pub fn prefix_tokens(&self, rem: &[u8]) -> Vec<u32> {
        (1..=rem.len().min(self.max_len)).filter_map(|n| self.id_of(&rem[..n])).collect()
    }

    /// Regular tokens whose bytes start with `rem`, in byte order.
    pub fn extending_tokens(&self, rem: &[u8]) -> &[u32] {
        let lo = self.sorted_ids.partition_point(|&i| &*self.tok_bytes[i as usize] < rem);
        let hi = match prefix_upper(rem) {
            None => self.sorted_ids.len(),
            Some(up) => self.sorted_ids.partition_point(|&i| *self.tok_bytes[i as usize] < *up),
        };
        &self.sorted_ids[lo..hi.max(lo)]
    }

    /// Sorted ids of the tokens consistent with the healing remainder `rem`: prefixes of `rem`,
    /// and tokens that start with `rem` and continue with word-compatible bytes (or, when
    /// `lead_allowed`, a single space then word-compatible bytes). In chunks mode any tail is
    /// allowed. (`Vocab.heal_mask`.)
    pub fn heal_ids(&self, rem: &[u8], lead_allowed: bool, chunks: bool) -> Vec<u32> {
        let mut out = self.prefix_tokens(rem);
        let r = rem.len();
        for &i in self.extending_tokens(rem) {
            let ok = chunks || {
                let k0 = self.k0[i as usize] as usize;
                k0 <= r || (lead_allowed && self.tok_bytes[i as usize].get(r) == Some(&0x20) && k0 <= r + 1)
            };
            if ok {
                out.push(i);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

// Smallest byte string greater than every string starting with `prefix` (`None` if none).
fn prefix_upper(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut p = prefix.to_vec();
    while p.last() == Some(&0xFF) {
        p.pop();
    }
    let last = p.last_mut()?;
    *last += 1;
    Some(p)
}

/// Inverse of GPT-2's `bytes_to_unicode` (the byte-level BPE alphabet).
pub fn byte_decoder() -> HashMap<char, u8> {
    let mut bs: Vec<u32> = (u32::from('!')..=u32::from('~')).collect();
    bs.extend(u32::from('¡')..=u32::from('¬'));
    bs.extend(u32::from('®')..=u32::from('ÿ'));
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.iter()
        .zip(&cs)
        .map(|(&b, &c)| {
            (
                char::from_u32(c).expect("GPT-2 byte-to-unicode code point is a valid scalar"),
                u8::try_from(b).expect("byte < 256"),
            )
        })
        .collect()
}
