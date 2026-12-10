//! String-constraint masks (sorted id lists) and the tap-aware approximate spatial scores of
//! token chars (`Engine.heal_mask`, `Engine.tap_char_scores`), with their caches.

use std::rc::Rc;

use half::f16;
use lmk_core::Params;
use lmk_core::align::Tap;
use lmk_core::unicode::{fold_char, is_unaccented, lower_char};
use lmk_num::SaturatingFrom;

use crate::util::Lru;
use crate::vocab::{CharInfo, Vocab};

// Approximate cost of a char that matches no key (tap tables only).
pub(crate) const SOFT_PENALTY_FLOOR: f32 = -12.0;

type TapKey = (Vec<(char, u64)>, u64, u64, u64);

// Per tap: the score of every distinct vocabulary char against the tap, RELATIVE to the
// tap's best key (0 = as good as the best key; 0 for padding; SOFT_PENALTY_FLOOR when no
// key relates), rounded to f16 like the server's GPU table.
#[derive(Debug)]
pub(crate) struct TapScores {
    pub(crate) per_char: Vec<f32>,
}

impl TapScores {
    #[inline]
    pub(crate) fn get(&self, char_id: u32) -> f32 {
        self.per_char[char_id as usize]
    }

    pub(crate) fn build(vocab: &Vocab, tap: &Tap, p: &Params) -> Self {
        struct Key {
            kc: char,
            kl: Option<char>,
            kf: Option<char>,
            kp: f32,
            ku: bool,
            kv: bool,
        }
        let single = |s: &str| {
            let mut it = s.chars();
            match (it.next(), it.next()) {
                (Some(c), None) => Some(c),
                _ => None,
            }
        };
        let keys: Vec<Key> = tap
            .keys
            .iter()
            .map(|&(ch, lp)| {
                let lo = lower_char(ch);
                let fo = fold_char(ch);
                let una = is_unaccented(ch);
                Key {
                    kc: ch,
                    kl: single(&lo),
                    kf: single(&fo).filter(|_| una),
                    kp: f32::saturating_from(lp),
                    ku: lo != ch.to_string(),
                    kv: matches!(fo.as_str(), "a" | "e" | "i" | "o" | "u" | "y") && una,
                }
            })
            .collect();
        let case = f32::saturating_from(p.case_penalty);
        let accent = f32::saturating_from(p.accent_penalty);
        let vowel = f32::saturating_from(p.vowel);
        let best = f32::saturating_from(tap.best());
        let mut vals: Vec<f32> = vec![0.0; keys.len()];
        let per_char = vocab
            .chars
            .iter()
            .map(|&ci| {
                let CharInfo::Char { code, lower, fold, upper, vowel: is_vow } = ci else {
                    return 0.0;
                };
                for (v, k) in vals.iter_mut().zip(&keys) {
                    let ident = code == k.kc;
                    let lower_eq = k.kl.is_some() && lower == k.kl;
                    let case_m = lower_eq && !ident;
                    let acc_m = k.kf.is_some() && fold == k.kf && !lower_eq;
                    let vow_m = is_vow && k.kv && !lower_eq && !acc_m;
                    let case_x = if upper ^ k.ku { case } else { 0.0 };
                    *v = if ident {
                        k.kp
                    } else if case_m {
                        k.kp + case
                    } else if acc_m {
                        k.kp + accent + case_x
                    } else if vow_m {
                        k.kp + vowel + case_x
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                // torch.logsumexp: max (0 when infinite), Σ exp(x - max), log + max
                let mut m = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                if m.is_infinite() {
                    m = 0.0;
                }
                let s: f32 = vals.iter().map(|&x| (x - m).exp()).sum();
                let lse = s.ln() + m;
                f16::from_f32((lse - best).max(SOFT_PENALTY_FLOOR)).to_f32()
            })
            .collect();
        TapScores { per_char }
    }
}

// Mask id lists and per-tap scores, cached across requests (`Engine.init_tables`). Cheap to
// clone (shared lists; the clone gets its own small caches).
#[derive(Clone, Debug)]
pub(crate) struct Masks {
    pub(crate) word: Rc<[u32]>,
    pub(crate) wordsp: Rc<[u32]>,
    pub(crate) regular: Rc<[u32]>,
    pub(crate) boundary: Rc<[u32]>,
    pub(crate) boundary_dense: Rc<[f32]>,
    kept: Option<Rc<Vec<bool>>>,
    heal: Lru<(Vec<u8>, bool, bool), Rc<[u32]>>,
    taps: Lru<TapKey, Rc<TapScores>>,
}

impl Masks {
    pub(crate) fn new(vocab: &Vocab, kept: Option<&[u32]>) -> Self {
        let kept = kept.map(|k| {
            let mut m = vec![false; vocab.n_model];
            for &i in k {
                if (i as usize) < m.len() {
                    m[i as usize] = true;
                }
            }
            Rc::new(m)
        });
        let filt = |ids: &[u32]| -> Rc<[u32]> {
            match &kept {
                None => ids.into(),
                Some(k) => ids.iter().copied().filter(|&i| k[i as usize]).collect(),
            }
        };
        let boundary: Rc<[u32]> = filt(&vocab.boundary_ids);
        let mut dense = vec![0.0f32; vocab.n_model];
        for &i in boundary.iter() {
            dense[i as usize] = 1.0;
        }
        Self {
            boundary_dense: dense.into(),
            word: filt(&vocab.word_ids),
            wordsp: filt(&vocab.wordsp_ids),
            regular: filt(&vocab.regular_ids),
            boundary,
            heal: Lru::new(64),
            taps: Lru::new(48),
            kept,
        }
    }

    pub(crate) fn heal(&mut self, vocab: &Vocab, rem: &[u8], lead_allowed: bool, chunks: bool) -> Rc<[u32]> {
        let key = (rem.to_vec(), lead_allowed, chunks);
        if let Some(m) = self.heal.get(&key) {
            return m;
        }
        let mut ids = crate::prof!("heal", vocab.heal_ids(rem, lead_allowed, chunks));
        if let Some(k) = &self.kept {
            ids.retain(|&i| k[i as usize]);
        }
        let m: Rc<[u32]> = ids.into();
        self.heal.put(key, m.clone());
        m
    }

    pub(crate) fn tap_scores(&mut self, vocab: &Vocab, tap: &Tap, p: &Params) -> Rc<TapScores> {
        let key: TapKey = (
            tap.keys.iter().map(|&(c, lp)| (c, lp.to_bits())).collect(),
            p.case_penalty.to_bits(),
            p.accent_penalty.to_bits(),
            p.vowel.to_bits(),
        );
        if let Some(s) = self.taps.get(&key) {
            return s;
        }
        let s = Rc::new(crate::prof!("tapscores", TapScores::build(vocab, tap, p)));
        self.taps.put(key, s.clone());
        s
    }
}
