//! Scripted toy [`LanguageModel`] for deterministic search, autocorrect, glide, and emoji parity
//! tests without loading model weights.

use std::collections::HashMap;
use std::rc::Rc;

use lmk_core::align::py_sum;
use lmk_num::{LossyFrom, SaturatingFrom};

use crate::LanguageModel;
use crate::lexicon_lm::vocab_from_pieces;
pub use crate::lexicon_lm::{EOS, byte_tokens, byte_vocab, greedy_encoder};
use crate::vocab::Vocab;

/// Word-level token list matching the golden test fixture table.
pub fn word_tokens() -> Vec<Vec<u8>> {
    let mut t: Vec<Vec<u8>> = [
        &b"<|endoftext|>"[..],
        b" ",
        b"  ",
        b",",
        b".",
        b"!",
        b"\n",
        b"a",
        b"e",
        b"t",
        b"z",
        b"s",
        b"h",
        b"o",
        b"c",
        b"f",
        b"u",
        b"p",
        b"l",
        b"w",
        b"r",
        b"d",
        b"H",
        b"T",
        b"I",
        b" a",
        b" cup",
        b" of",
        b" t",
        b" te",
        b" tea",
        b" teas",
        b"tea",
        b"te",
        b" the",
        b" coffee",
        b" Tea",
        b" caf",
        b"caf",
        b" I",
        b"Hello",
        b"ello",
        b" world",
        b" w",
        b"or",
        b"ld",
    ]
    .iter()
    .map(|b| b.to_vec())
    .collect();
    let e = "é".as_bytes();
    t.push(e.to_vec());
    t.push(e[..1].to_vec());
    t.push(e[1..].to_vec());
    for s in ["我", "很", "好", "高兴", "。", "高", "兴"] {
        t.push(s.as_bytes().to_vec());
    }
    t
}

/// Word-level vocabulary matching the golden test fixture suite.
pub fn word_vocab() -> Vocab {
    vocab_from_pieces(word_tokens(), usize::MAX)
}

/// Distribution table mapping byte prefix to listed `(token_bytes, probability)` entries.
pub type Table = HashMap<Vec<u8>, Vec<(Vec<u8>, f64)>>;

/// Toy snapshot pairing decoded prefix bytes with next-token log-probabilities.
#[derive(Clone, Debug)]
pub struct ToySnapshot(Rc<(Vec<u8>, Vec<f32>)>);

impl ToySnapshot {
    /// Decoded prefix bytes represented by this snapshot.
    pub fn text(&self) -> &[u8] {
        &self.0.0
    }
}

/// FNV-1a 64 digest matching the parity fixture generator's jitter weights.
pub fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Scripted toy LM for deterministic fixture replay.
#[derive(Debug)]
pub struct ToyLm {
    tok_bytes: Vec<Box<[u8]>>,
    lm_valid: Vec<bool>,
    eos: u32,
    ids: HashMap<Vec<u8>, u32>,
    table: Table,
    /// Enables deterministic FNV-1a jitter weights for unlisted tokens.
    pub jitter: bool,
    /// Maximum active batch capacity for decoder steps.
    pub capacity: usize,
    rows: Vec<Vec<u8>>,
    out: Vec<f32>,
    cache: HashMap<Vec<u8>, Rc<Vec<f32>>>,
    kept: Option<Vec<bool>>,
    /// Decoder steps executed so far.
    pub steps: usize,
    /// Total decoder rows evaluated so far.
    pub rows_total: usize,
    /// Total tokens processed during prefill calls so far.
    pub prefill_tokens: usize,
}

impl ToyLm {
    /// Creates a scripted toy LM for `vocab` and probability `table`.
    pub fn new(vocab: &Vocab, table: Table) -> Self {
        let n = u32::try_from(vocab.n_model).expect("vocab size fits in u32");
        let ids = (0..n).filter(|&i| vocab.regular[i as usize]).map(|i| (vocab.tok(i).to_vec(), i)).collect();
        Self {
            tok_bytes: vocab.tok_bytes.clone(),
            lm_valid: vocab.lm_valid.clone(),
            eos: vocab.eos,
            ids,
            table,
            jitter: false,
            capacity: 40,
            rows: Vec::new(),
            out: Vec::new(),
            cache: HashMap::new(),
            kept: None,
            steps: 0,
            rows_total: 0,
            prefill_tokens: 0,
        }
    }

    /// Returns a builder copy with jitter enabled or disabled.
    #[must_use]
    pub fn with_jitter(mut self, jitter: bool) -> Self {
        self.jitter = jitter;
        self
    }

    /// Computes or retrieves cached next-token log-probabilities for `text`.
    pub fn logprobs(&mut self, text: &[u8]) -> Rc<Vec<f32>> {
        if let Some(v) = self.cache.get(text) {
            return v.clone();
        }
        let v = self.tok_bytes.len();
        let mut probs = vec![0.0f64; v];
        let listed = self.table.get(text).map_or_default(Vec::as_slice);
        for (tb, p) in listed {
            let i = if &tb[..] == EOS { self.eos } else { self.ids[tb] };
            probs[i as usize] = *p;
        }
        let rest = 1.0 - py_sum(listed.iter().map(|x| x.1));
        let others: Vec<usize> = (0..v).filter(|&i| self.lm_valid[i] && probs[i] == 0.0).collect();
        if self.jitter {
            let w: Vec<f64> = others
                .iter()
                .map(|&i| {
                    let mut key = text.to_vec();
                    key.push(b'#');
                    key.extend(i.to_string().bytes());
                    f64::from(u32::try_from(1000 + fnv1a(&key) % 997).expect("jitter term bounded below 2000"))
                })
                .collect();
            let total: f64 = w.iter().sum();
            for (&i, &wi) in others.iter().zip(&w) {
                probs[i] = rest * wi / total;
            }
        } else {
            let share = rest / f64::lossy_from(others.len());
            for &i in &others {
                probs[i] = share;
            }
        }
        let mut lp: Vec<f32> = probs.iter().map(|&p| f32::saturating_from(p.ln())).collect();
        if let Some(k) = &self.kept {
            for (i, x) in lp.iter_mut().enumerate() {
                if !k[i] {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
        let rc = Rc::new(lp);
        self.cache.insert(text.to_vec(), rc.clone());
        rc
    }

    fn text_of(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter().filter(|&&i| i != self.eos).flat_map(|&i| self.tok_bytes[i as usize].iter().copied()).collect()
    }
}

impl LanguageModel for ToyLm {
    type Snapshot = ToySnapshot;

    fn vocab_size(&self) -> usize {
        self.tok_bytes.len()
    }

    fn prefill(&mut self, tokens: &[u32], base: Option<&ToySnapshot>) -> ToySnapshot {
        self.prefill_tokens += tokens.len();
        let mut text = base.map_or_default(|b| b.text().to_vec());
        text.extend(self.text_of(tokens));
        let lp = self.logprobs(&text);
        ToySnapshot(Rc::new((text, (*lp).clone())))
    }

    fn snapshot_logprobs<'a>(&'a self, s: &'a ToySnapshot) -> &'a [f32] {
        &s.0.1
    }

    fn begin(&mut self, s: &ToySnapshot) {
        self.rows = vec![s.text().to_vec()];
    }

    fn step(&mut self, parents: &[usize], tokens: &[u32]) -> &[f32] {
        assert_eq!(parents.len(), tokens.len());
        assert!(tokens.len() <= self.capacity, "{} rows > capacity {}", tokens.len(), self.capacity);
        self.steps += 1;
        self.rows_total += tokens.len();
        let rows: Vec<Vec<u8>> = parents
            .iter()
            .zip(tokens)
            .map(|(&p, &t)| {
                let mut r = self.rows[p].clone();
                r.extend_from_slice(&self.tok_bytes[t as usize]);
                r
            })
            .collect();
        let v = self.tok_bytes.len();
        let mut out = Vec::with_capacity(rows.len() * v);
        for r in &rows {
            out.extend_from_slice(&self.logprobs(r));
        }
        self.rows = rows;
        self.out = out;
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
        self.cache.clear();
    }
}
