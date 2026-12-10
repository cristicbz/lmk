//! Byte-vocabulary lexicon fallback model for lightweight non-neural prediction and emoji ranking.

use std::collections::HashMap;
use std::rc::Rc;

use lmk_num::{LossyFrom, SaturatingFrom};

use crate::LanguageModel;
use crate::vocab::Vocab;

/// End-of-sequence token bytes shared by the byte-level and scripted toy vocabularies.
pub const EOS: &[u8] = b"<|endoftext|>";

/// Byte-level vocabulary tokens (`EOS`, every single byte, and selected multi-byte emoji pieces).
pub fn byte_tokens() -> Vec<Vec<u8>> {
    let multi: [&[u8]; 11] = [
        b" ",
        b"Hi",
        b" \xf0\x9f",
        b"\xf0\x9f",
        b" \xe2\x9d\xa4",
        b"\xe2\x9d\xa4\xef\xb8\x8f",
        b"\xef\xb8\x8f",
        b"\xe2\x80\x8d",
        b"\xe2\x80",
        b"\x8d\x95",
        b"\x8e\x82",
    ];
    let mut tokens = vec![EOS.to_vec()];
    tokens.extend((0..=255u8).map(|b| vec![b]));
    tokens.extend(multi.iter().filter(|m| m.len() > 1).map(|m| m.to_vec()));
    tokens
}

/// Greedy longest-match byte encoder over `tokens` up to `max_piece` bytes per token.
pub fn greedy_encoder(tokens: &[Vec<u8>], max_piece: usize) -> impl Fn(&str) -> Vec<u32> + 'static {
    let ids: HashMap<Vec<u8>, u32> = tokens
        .iter()
        .enumerate()
        .filter(|(_, t)| &t[..] != EOS)
        .map(|(i, t)| (t.clone(), u32::try_from(i).expect("token id fits in u32")))
        .collect();
    move |text: &str| {
        let data = text.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i < data.len() {
            let mut n = (data.len() - i).min(max_piece);
            loop {
                assert!(n > 0, "vocabulary cannot encode byte slice {:?}", &data[i..]);
                if let Some(&id) = ids.get(&data[i..i + n]) {
                    out.push(id);
                    i += n;
                    break;
                }
                n -= 1;
            }
        }
        out
    }
}

pub(crate) fn vocab_from_pieces(tokens: Vec<Vec<u8>>, max_piece: usize) -> Vocab {
    let n = tokens.len();
    let mut regular = vec![true; n];
    regular[0] = false;
    let enc = greedy_encoder(&tokens, max_piece);
    Vocab::from_tokens(tokens.into_iter().map(Into::into).collect(), regular, 0, Box::new(enc))
}

/// Constructs the byte-level [`Vocab`] used by [`LexiconLm`] and byte-level search fixtures.
pub fn byte_vocab() -> Vocab {
    vocab_from_pieces(byte_tokens(), 8)
}

fn word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'\'' || b == b'-' || b >= 0x80
}

/// Lexicon-frequency [`LanguageModel`] over [`byte_vocab`], assigning next-byte log-probabilities
/// from word-frequency prefix mass with a uniform floor so out-of-lexicon typos remain reachable.
#[derive(Debug)]
pub struct LexiconLm {
    tok_bytes: Vec<Box<[u8]>>,
    lm_valid: Vec<bool>,
    byte_id: Vec<u32>,
    words: Vec<Vec<u8>>,
    cum: Vec<f64>,
    /// Maximum active batch capacity for decoder steps.
    pub capacity: usize,
    rows: Vec<Vec<u8>>,
    out: Vec<f32>,
    kept: Option<Vec<bool>>,
    /// Decoder steps executed so far.
    pub steps: usize,
}

impl LexiconLm {
    /// Creates a lexicon-backed language model over byte-level `vocab`.
    pub fn new(vocab: &Vocab) -> Self {
        let mut byte_id = vec![0u32; 256];
        let n = u32::try_from(vocab.n_model).expect("vocab size fits in u32");
        for i in 0..n {
            let t = vocab.tok(i);
            if t.len() == 1 && vocab.regular[i as usize] {
                byte_id[t[0] as usize] = i;
            }
        }
        Self {
            tok_bytes: vocab.tok_bytes.clone(),
            lm_valid: vocab.lm_valid.clone(),
            byte_id,
            words: Vec::new(),
            cum: vec![0.0],
            capacity: 64,
            rows: Vec::new(),
            out: Vec::new(),
            kept: None,
            steps: 0,
        }
    }

    /// Rebuilds the sorted lowercase prefix table from the primary (or first populated) lexicon.
    pub fn set_lexicons(&mut self, lex: &lmk_core::Lexicons) {
        let mut pairs: Vec<(Vec<u8>, f64)> =
            lex.languages.iter().filter_map(|l| lex.counts(&l.code)).max_by_key(|m| m.len()).map_or_default(|counts| {
                counts
                    .iter()
                    .filter(|(w, _)| !w.is_empty())
                    .map(|(w, &c)| (w.as_bytes().to_vec(), f64::lossy_from(c)))
                    .collect()
            });
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        self.words.clear();
        self.cum.clear();
        self.cum.push(0.0);
        let mut acc = 0.0;
        for (w, c) in pairs {
            self.words.push(w);
            acc += c;
            self.cum.push(acc);
        }
    }

    fn span(&self, prefix: &[u8]) -> (usize, usize) {
        let lo = self.words.partition_point(|w| w.as_slice() < prefix);
        let mut end = prefix.to_vec();
        while let Some(&last) = end.last() {
            if last < 255 {
                *end.last_mut().expect("non-empty prefix upper bound") = last + 1;
                let hi = self.words[lo..].partition_point(|w| w.as_slice() < end.as_slice()) + lo;
                return (lo, hi);
            }
            end.pop();
        }
        (lo, self.words.len())
    }

    fn mass(&self, lo: usize, hi: usize) -> f64 {
        self.cum[hi] - self.cum[lo]
    }

    fn logprobs(&self, text: &[u8]) -> Vec<f32> {
        let mut p = vec![0.0f64; self.tok_bytes.len()];
        let mut add = |b: u8, m: f64| p[self.byte_id[b as usize] as usize] += m;
        let ws = text.iter().rposition(|&b| !word_byte(b)).map_or(0, |i| i + 1);
        let cur = &text[ws..];
        let lower: Vec<u8> = cur.iter().map(u8::to_ascii_lowercase).collect();
        if lower.is_empty() {
            let trimmed = text.iter().rposition(|&b| b != b' ').map_or(&[][..], |i| &text[..=i]);
            let sentence = trimmed.is_empty() || matches!(trimmed.last(), Some(b'.' | b'!' | b'?'));
            let after_word = text.ends_with(b" ") && !sentence;
            if !after_word || self.words.is_empty() {
                let total = self.mass(0, self.words.len());
                let mut i = 0;
                while i < self.words.len() && total > 0.0 {
                    let fb = self.words[i].first().copied().unwrap_or(b' ');
                    let j = i + self.words[i..].partition_point(|x| x.first().copied().unwrap_or(b' ') <= fb);
                    let m = 0.97 * self.mass(i, j) / total;
                    if sentence && fb.is_ascii_lowercase() {
                        add(fb.to_ascii_uppercase(), 0.8 * m);
                        add(fb, 0.2 * m);
                    } else {
                        add(fb, m);
                    }
                    i = j;
                }
            } else {
                add(b' ', 0.9);
                add(b'\n', 0.07);
            }
        } else {
            let (lo, hi) = self.span(&lower);
            let total = self.mass(lo, hi);
            if total > 0.0 {
                let mut i = lo;
                if self.words[lo] == lower {
                    let m = 0.97 * self.mass(lo, lo + 1) / total;
                    add(b' ', 0.9 * m);
                    add(b'.', 0.05 * m);
                    add(b',', 0.02 * m);
                    i += 1;
                }
                let k = lower.len();
                while i < hi {
                    let nb = self.words[i][k];
                    let j = i + self.words[i..hi].partition_point(|w| w.get(k).copied() == Some(nb));
                    let m = 0.97 * self.mass(i, j) / total;
                    if k == 0 && cur[0].is_ascii_uppercase() && nb.is_ascii_lowercase() {
                        add(nb.to_ascii_uppercase(), m);
                    } else {
                        add(nb, m);
                    }
                    i = j;
                }
            }
        }
        let n_valid = f64::lossy_from(self.lm_valid.iter().filter(|&&x| x).count());
        let assigned: f64 = p.iter().sum();
        let rest = (1.0 - assigned).max(0.0);
        p.iter()
            .enumerate()
            .map(|(i, &x)| {
                if !self.lm_valid[i] || self.kept.as_ref().is_some_and(|k| !k[i]) {
                    return f32::NEG_INFINITY;
                }
                f32::saturating_from(((x + rest / n_valid).max(1e-30)).ln())
            })
            .collect()
    }
}

/// Snapshot of [`LexiconLm`]: decoded prefix bytes and their next-token log-probabilities.
#[derive(Clone, Debug)]
pub struct LexSnapshot(Rc<(Vec<u8>, Vec<f32>)>);

impl LanguageModel for LexiconLm {
    type Snapshot = LexSnapshot;

    fn vocab_size(&self) -> usize {
        self.tok_bytes.len()
    }

    fn prefill(&mut self, tokens: &[u32], base: Option<&LexSnapshot>) -> LexSnapshot {
        let mut text = base.map_or_default(|b| b.0.0.clone());
        for &t in tokens {
            text.extend_from_slice(&self.tok_bytes[t as usize]);
        }
        let lp = self.logprobs(&text);
        LexSnapshot(Rc::new((text, lp)))
    }

    fn snapshot_logprobs<'a>(&'a self, s: &'a LexSnapshot) -> &'a [f32] {
        &s.0.1
    }

    fn begin(&mut self, s: &LexSnapshot) {
        self.rows = vec![s.0.0.clone()];
    }

    fn step(&mut self, parents: &[usize], tokens: &[u32]) -> &[f32] {
        self.steps += 1;
        let rows: Vec<Vec<u8>> = parents
            .iter()
            .zip(tokens)
            .map(|(&p, &t)| {
                let mut r = self.rows[p].clone();
                r.extend_from_slice(&self.tok_bytes[t as usize]);
                r
            })
            .collect();
        self.out.clear();
        for r in &rows {
            let lp = self.logprobs(r);
            self.out.extend_from_slice(&lp);
        }
        self.rows = rows;
        &self.out
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn set_kept(&mut self, kept: Option<&[u32]>) {
        self.kept = kept.map(|k| {
            let mut m = vec![false; self.tok_bytes.len()];
            for &i in k {
                m[i as usize] = true;
            }
            m
        });
    }
}

/// Builds an [`crate::Engine`] over [`LexiconLm`] using the byte vocabulary and given lexicons.
pub fn lexicon_engine(lex: lmk_core::Lexicons) -> crate::Engine<LexiconLm> {
    let vocab = byte_vocab();
    let mut lm = LexiconLm::new(&vocab);
    lm.set_lexicons(&lex);
    let mut eng = crate::Engine::new(lm, vocab, lex);
    eng.model_name = "lexicon".into();
    eng.lexicon_hook = Some(Box::new(|m: &mut LexiconLm, lex: &lmk_core::Lexicons| m.set_lexicons(lex)));
    eng
}
