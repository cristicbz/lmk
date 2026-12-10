//! Shared `lmk-model` adapter, kept-token bitmap union helpers, and on-device default
//! engine/search knobs used by `lmk-ime`.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use lmk_num::SaturatingFrom;

use crate::LanguageModel;

/// The sorted union of equal-sized kept-token bitmaps (`keep/always.bin` + `keep/<code>.bin`,
/// bit `i` LSB first = token id `i`); empty slice = no restriction (`Ok(None)`).
pub fn kept_union_slices(maps: &[&[u8]]) -> Result<Option<Vec<u32>>, String> {
    if maps.is_empty() {
        return Ok(None);
    }
    let per = maps[0].len();
    if per == 0 || maps.iter().any(|m| m.len() != per) {
        return Err("kept-token bitmaps must be non-empty and equal length".to_string());
    }
    let mut union = vec![0u8; per];
    for m in maps {
        for (u, &b) in union.iter_mut().zip(*m) {
            *u |= b;
        }
    }
    let mut ids = Vec::new();
    for (byte, &b) in union.iter().enumerate() {
        for bit in 0..8 {
            if (b >> bit) & 1 == 1 {
                let id = byte
                    .checked_mul(8)
                    .and_then(|v| v.checked_add(bit))
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| "kept-token bitmap exceeds u32 token id range".to_string())?;
                ids.push(id);
            }
        }
    }
    Ok(Some(ids))
}

/// Rows per decode step the engine's searches may ask for (the fused search's decoder
/// reports 64; the full search uses beams + literal beams + word slots = 28).
pub const CAPACITY: usize = 64;

/// Model-call accounting of one request.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ModelStats {
    /// Time spent in `prefill` calls (ms).
    pub prefill_ms: f64,
    /// Number of `prefill` calls recorded.
    pub prefill_calls: u32,
    /// Total tokens processed across `prefill` calls.
    pub prefill_tokens: u32,
    /// Time spent in `begin` and `step` calls (ms).
    pub step_ms: f64,
    /// Number of decoder steps recorded.
    pub steps: u32,
    /// Total decoder rows evaluated across steps.
    pub rows: u32,
    /// Tokens of the last snapshot a decode began from or a prefill produced.
    pub ctx_tokens: u32,
    /// KV segments of that snapshot's chain.
    pub segments: u32,
}

thread_local! {
    #[cfg_attr(
        target_os = "android",
        expect(
            clippy::missing_const_for_thread_local,
            reason = "Android os TLS macro expansion emits non-const wrapper despite const {}"
        )
    )]
    static STATS: Cell<ModelStats> = const { Cell::new(ModelStats {
        prefill_ms: 0.0, prefill_calls: 0, prefill_tokens: 0, step_ms: 0.0, steps: 0, rows: 0,
        ctx_tokens: 0, segments: 0,
    }) };
}

fn stat(f: impl FnOnce(&mut ModelStats)) {
    STATS.with(|c| {
        let mut s = c.get();
        f(&mut s);
        c.set(s);
    });
}

/// The model accounting since the last call (resets it).
pub fn take_stats() -> ModelStats {
    STATS.with(|c| c.replace(ModelStats::default()))
}

/// Snapshot metadata read by [`Timed`] for thread-local model statistics.
pub trait TimedSnapshot {
    /// Number of tokens covered by the KV snapshot.
    fn len(&self) -> usize;
    /// Returns `true` when the snapshot covers zero tokens.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Number of KV chain segments owned by the snapshot.
    fn segments(&self) -> usize;
}

impl TimedSnapshot for lmk_model::Snapshot {
    fn len(&self) -> usize {
        self.len()
    }
    fn segments(&self) -> usize {
        self.segments()
    }
}

impl TimedSnapshot for lmk_model::RemappedSnapshot {
    fn len(&self) -> usize {
        self.len()
    }
    fn segments(&self) -> usize {
        self.segments()
    }
}

/// Adapter recording thread-local timing and token statistics via [`take_stats`] around any
/// `lmk_model::LanguageModel` (both [`lmk_model::Qwen3Model`] and [`lmk_model::RemappedModel`]).
#[derive(Debug)]
pub struct Timed<M> {
    /// Underlying loaded model backend.
    pub model: M,
}

impl<M> Timed<M> {
    /// Wraps `model` with timing accounting.
    pub fn new(model: M) -> Self {
        Self { model }
    }
}

impl<M> Timed<M>
where
    M: LanguageModel,
    M::Snapshot: TimedSnapshot,
{
    fn timed_prefill(&mut self, tokens: &[u32], base: Option<&M::Snapshot>, kv: bool) -> M::Snapshot {
        let t0 = Instant::now();
        let s = if kv {
            LanguageModel::prefill_kv(&mut self.model, tokens, base)
        } else {
            LanguageModel::prefill(&mut self.model, tokens, base)
        };
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        stat(|st| {
            st.prefill_ms += ms;
            st.prefill_calls += 1;
            st.prefill_tokens += u32::saturating_from(tokens.len());
            st.ctx_tokens = u32::saturating_from(TimedSnapshot::len(&s));
            st.segments = u32::saturating_from(TimedSnapshot::segments(&s));
        });
        s
    }
}

impl<M> LanguageModel for Timed<M>
where
    M: LanguageModel,
    M::Snapshot: TimedSnapshot,
{
    type Snapshot = M::Snapshot;

    fn vocab_size(&self) -> usize {
        LanguageModel::vocab_size(&self.model)
    }
    fn prefill(&mut self, tokens: &[u32], base: Option<&Self::Snapshot>) -> Self::Snapshot {
        self.timed_prefill(tokens, base, false)
    }
    fn prefill_kv(&mut self, tokens: &[u32], base: Option<&Self::Snapshot>) -> Self::Snapshot {
        self.timed_prefill(tokens, base, true)
    }
    fn snapshot_logprobs<'a>(&'a self, s: &'a Self::Snapshot) -> &'a [f32] {
        LanguageModel::snapshot_logprobs(&self.model, s)
    }
    fn snapshot_other_logp(&self, s: &Self::Snapshot) -> f32 {
        LanguageModel::snapshot_other_logp(&self.model, s)
    }
    fn begin(&mut self, s: &Self::Snapshot) {
        LanguageModel::begin(&mut self.model, s);
        stat(|st| {
            st.ctx_tokens = u32::saturating_from(TimedSnapshot::len(s));
            st.segments = u32::saturating_from(TimedSnapshot::segments(s));
        });
    }
    fn step(&mut self, parents: &[usize], tokens: &[u32]) -> &[f32] {
        let t0 = Instant::now();
        let out = LanguageModel::step(&mut self.model, parents, tokens);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        stat(|st| {
            st.step_ms += ms;
            st.steps += 1;
            st.rows += u32::saturating_from(tokens.len());
        });
        out
    }
    fn capacity(&self) -> usize {
        LanguageModel::capacity(&self.model)
    }
    fn set_kept(&mut self, kept: Option<&[u32]>) {
        LanguageModel::set_kept(&mut self.model, kept);
    }
    fn score(&mut self, tokens: &[u32], base: Option<&Self::Snapshot>) -> (Self::Snapshot, Vec<f32>) {
        let t0 = Instant::now();
        let (s, lp) = LanguageModel::score(&mut self.model, tokens, base);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        stat(|st| {
            st.prefill_ms += ms;
            st.prefill_calls += 1;
            st.prefill_tokens += u32::saturating_from(tokens.len());
        });
        (s, lp)
    }
    fn score_calls(&self, n: usize) -> usize {
        LanguageModel::score_calls(&self.model, n)
    }
    fn step_multi<'a>(&'a mut self, rows: &[crate::MultiRow<'_, Self::Snapshot>]) -> crate::Multi<'a, Self::Snapshot> {
        let n: usize = rows.iter().map(|r| r.tokens.len()).sum();
        let deepest = rows.iter().map(|r| r.base).max_by_key(|b| TimedSnapshot::len(*b));
        let ctx = deepest
            .map(|b| (u32::saturating_from(TimedSnapshot::len(b)), u32::saturating_from(TimedSnapshot::segments(b))));
        let t0 = Instant::now();
        let out = LanguageModel::step_multi(&mut self.model, rows);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        stat(|st| {
            st.step_ms += ms;
            st.steps += 1;
            st.rows += u32::saturating_from(n);
            if let Some((tokens, segments)) = ctx {
                st.ctx_tokens = tokens;
                st.segments = segments;
            }
        });
        out
    }
}

#[derive(Debug)]
struct FamilySlot {
    model_id: String,
    model: Timed<lmk_model::RemappedModel>,
    cache: Option<crate::engine::SnapshotCache<lmk_model::RemappedSnapshot>>,
}

/// Multiplexes per-language tiny distilled students (`RemappedModel`) inside ONE shared
/// [`crate::Engine`], so all loaded languages share a single `Vocab`, `Masks`, `Lexicons`,
/// `Forms`/`CharTrie`/`PathIndexes`, and `EmojiService`.
#[derive(Debug)]
pub struct TinyFamilyModel {
    slots: HashMap<String, FamilySlot>,
    active_lang: String,
    vocab_size: usize,
}

impl TinyFamilyModel {
    /// Creates a multiplexer initialized with one primary `lang` slot and `model`.
    pub fn new(lang: String, model_id: String, model: lmk_model::RemappedModel) -> Self {
        let vocab_size = LanguageModel::vocab_size(&model);
        let mut slots = HashMap::new();
        slots.insert(lang.clone(), FamilySlot { model_id, model: Timed::new(model), cache: None });
        Self { slots, active_lang: lang, vocab_size }
    }

    /// Returns `true` when `lang` has a loaded slot.
    pub fn contains(&self, lang: &str) -> bool {
        self.slots.contains_key(lang)
    }

    /// Currently routed active language code.
    pub fn active_lang(&self) -> &str {
        &self.active_lang
    }

    /// Identifier of the model backing the active language slot.
    pub fn active_model_id(&self) -> Option<&str> {
        self.slots.get(&self.active_lang).map(|slot| slot.model_id.as_str())
    }

    /// Updates the inference worker thread count across every loaded slot.
    pub fn set_threads(&mut self, n: usize) {
        for slot in self.slots.values_mut() {
            slot.model.model.set_threads(n);
        }
    }

    /// Total estimated resident weight memory in bytes across all slots.
    pub fn resident_bytes(&self) -> u64 {
        self.slots.values().map(|slot| u64::try_from(slot.model.model.resident_bytes()).unwrap_or(u64::MAX)).sum()
    }

    /// Returns loaded model ids ordered by `selected` preference first, then remaining slots.
    pub fn loaded_models_in_order(&self, selected: &[String]) -> Vec<String> {
        let mut out = Vec::with_capacity(self.slots.len());
        for code in selected {
            if let Some(slot) = self.slots.get(code) {
                out.push(slot.model_id.clone());
            }
        }
        for (code, slot) in &self.slots {
            if !selected.contains(code) {
                out.push(slot.model_id.clone());
            }
        }
        out
    }

    fn insert_slot_inner(&mut self, lang: String, model_id: String, model: lmk_model::RemappedModel) {
        self.slots.insert(lang, FamilySlot { model_id, model: Timed::new(model), cache: None });
    }

    fn active(&self) -> &Timed<lmk_model::RemappedModel> {
        &self.slots.get(&self.active_lang).expect("active language slot is loaded in TinyFamilyModel").model
    }

    fn active_mut(&mut self) -> &mut Timed<lmk_model::RemappedModel> {
        &mut self.slots.get_mut(&self.active_lang).expect("active language slot is loaded in TinyFamilyModel").model
    }
}

impl crate::Engine<TinyFamilyModel> {
    /// Inserts or replaces the `lang` slot after verifying matching vocabulary size, clearing
    /// cached state when replacing the active slot.
    pub fn insert_slot(
        &mut self,
        lang: String,
        model_id: String,
        model: lmk_model::RemappedModel,
    ) -> Result<(), String> {
        let new_vocab = LanguageModel::vocab_size(&model);
        let expected_vocab = self.model.vocab_size();
        if new_vocab != expected_vocab {
            return Err(format!(
                "tiny model '{model_id}' for '{lang}' has vocab size {new_vocab}, expected {expected_vocab}"
            ));
        }
        let is_active = self.model.active_lang == lang;
        self.model.insert_slot_inner(lang, model_id.clone(), model);
        if is_active {
            self.cache = crate::engine::SnapshotCache::new(self.cfg.cache_entries);
            self.forget_words();
            self.model_name = model_id;
        }
        Ok(())
    }

    /// Switches the active slot to `lang`, swapping KV caches and clearing transient word state.
    pub fn activate_slot(&mut self, lang: &str) -> bool {
        if !self.model.contains(lang) {
            return false;
        }
        if self.model.active_lang != lang {
            let prev_lang = self.model.active_lang.clone();
            let next_cache = self
                .model
                .slots
                .get_mut(lang)
                .and_then(|slot| slot.cache.take())
                .unwrap_or_else(|| crate::engine::SnapshotCache::new(self.cfg.cache_entries));
            let old_cache = std::mem::replace(&mut self.cache, next_cache);
            if let Some(prev_slot) = self.model.slots.get_mut(&prev_lang) {
                prev_slot.cache = Some(old_cache);
            }
            self.model.active_lang.clear();
            self.model.active_lang.push_str(lang);
            self.forget_words();
        }
        if let Some(id) = self.model.active_model_id() {
            self.model_name = id.to_owned();
        }
        true
    }

    /// Retains only slots in `keep`, returning `(None, true)` if no slots remain so a
    /// [`TinyFamilyModel`] engine can never exist without an active slot.
    pub fn retain_slots(mut self: Box<Self>, keep: &[String]) -> (Option<Box<Self>>, bool) {
        let prev_active = self.model.active_lang.clone();
        let before_len = self.model.slots.len();
        self.model.slots.retain(|lang, _| keep.iter().any(|k| k == lang));
        if self.model.slots.is_empty() {
            return (None, before_len > 0);
        }
        let evicted = self.model.slots.len() < before_len;
        if !self.model.slots.contains_key(&prev_active)
            && let Some(next) = keep
                .iter()
                .find(|k| self.model.slots.contains_key(*k))
                .cloned()
                .or_else(|| self.model.slots.keys().min().cloned())
        {
            self.model.active_lang.clone_from(&next);
            self.cache = self
                .model
                .slots
                .get_mut(&next)
                .and_then(|slot| slot.cache.take())
                .unwrap_or_else(|| crate::engine::SnapshotCache::new(self.cfg.cache_entries));
            self.forget_words();
            if let Some(id) = self.model.active_model_id() {
                id.clone_into(&mut self.model_name);
            }
        }
        (Some(self), evicted)
    }
}

impl LanguageModel for TinyFamilyModel {
    type Snapshot = lmk_model::RemappedSnapshot;

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }
    fn prefill(&mut self, tokens: &[u32], base: Option<&Self::Snapshot>) -> Self::Snapshot {
        self.active_mut().prefill(tokens, base)
    }
    fn prefill_kv(&mut self, tokens: &[u32], base: Option<&Self::Snapshot>) -> Self::Snapshot {
        self.active_mut().prefill_kv(tokens, base)
    }
    fn snapshot_logprobs<'a>(&'a self, s: &'a Self::Snapshot) -> &'a [f32] {
        self.active().snapshot_logprobs(s)
    }
    fn snapshot_other_logp(&self, s: &Self::Snapshot) -> f32 {
        self.active().snapshot_other_logp(s)
    }
    fn begin(&mut self, s: &Self::Snapshot) {
        self.active_mut().begin(s);
    }
    fn step(&mut self, parents: &[usize], tokens: &[u32]) -> &[f32] {
        self.active_mut().step(parents, tokens)
    }
    fn capacity(&self) -> usize {
        self.active().capacity()
    }
    fn set_kept(&mut self, kept: Option<&[u32]>) {
        for slot in self.slots.values_mut() {
            slot.model.set_kept(kept);
        }
    }
    fn score(&mut self, tokens: &[u32], base: Option<&Self::Snapshot>) -> (Self::Snapshot, Vec<f32>) {
        self.active_mut().score(tokens, base)
    }
    fn score_calls(&self, n: usize) -> usize {
        self.active().score_calls(n)
    }
    fn step_multi<'a>(&'a mut self, rows: &[crate::MultiRow<'_, Self::Snapshot>]) -> crate::Multi<'a, Self::Snapshot> {
        self.active_mut().step_multi(rows)
    }
}

/// `Arc`-backed tokenizer encoder for [`crate::Vocab`].
#[derive(Debug)]
pub struct TokEncoder(pub Arc<lmk_model::Tokenizer>);

impl crate::Encoder for TokEncoder {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.0.encode(text)
    }
    fn word_split(&self, text: &str) -> Option<usize> {
        self.0.word_split(text)
    }
    fn splits_like_letter(&self, c: char) -> bool {
        self.0.splits_like_letter(c)
    }
}

/// Builds [`crate::Vocab`] from a shared parsed [`lmk_model::Tokenizer`], padded to `n` rows.
pub fn vocab_from_tokenizer(tok: Arc<lmk_model::Tokenizer>, n: usize) -> crate::Vocab {
    let n_u32 = u32::try_from(n).expect("vocab size fits in u32");
    let tok_bytes: Vec<Box<[u8]>> =
        (0..n_u32).map(|i| if (i as usize) < tok.len() { tok.token_bytes(i).into() } else { Box::default() }).collect();
    let regular: Vec<bool> = (0..n_u32).map(|i| (i as usize) < tok.len() && !tok.is_added(i)).collect();
    crate::Vocab::from_tokens(tok_bytes, regular, tok.eos(), Box::new(TokEncoder(tok)))
}

/// 128-bit fingerprint of tokenizer bytes for sharing `Arc<Tokenizer>` across tiny-model slots.
pub fn bytes_fingerprint(bytes: &[u8]) -> (usize, u64, u64) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
    for &b in bytes {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0100_0000_01b3);
        h2 = h2.rotate_left(7) ^ u64::from(b).wrapping_mul(0xff51_afd7_ed55_8ccd);
    }
    (bytes.len(), h1, h2)
}

/// The on-device context limits: the last 1,000-1,500 chars (500-char steps, 8-token idle
/// prewarm slices) and at most 400 tokens (128-token steps).
pub fn device_config() -> crate::engine::EngineConfig {
    crate::engine::EngineConfig {
        max_context_chars: 1500,
        context_step_chars: 500,
        max_context_tokens: 400,
        context_step_tokens: 128,
        prewarm_tokens: 8,
        ..Default::default()
    }
}

/// The on-device default fused first-token search knobs (`V4 m=8 +S`, k=3 / pl k=4, MERGE + SPLIT).
pub fn device_fused_knobs() -> crate::FusedKnobs {
    crate::FusedKnobs {
        k: 3,
        k_lang: vec![("pl".into(), 4)],
        build_sync: 2048,
        merge: true,
        split: true,
        split_rescore: 1,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::kept_union_slices;

    #[test]
    fn kept_union_slices_handles_valid_and_invalid_bitmaps() {
        assert_eq!(kept_union_slices(&[]).unwrap(), None);
        let a = [0b0000_0001u8, 0b0000_0010];
        let b = [0b0000_0010u8, 0b1000_0010];
        let expected = Some(vec![0, 1, 9, 15]);
        assert_eq!(kept_union_slices(&[&a, &b]).unwrap(), expected);
        assert!(kept_union_slices(&[&a[..1], &b]).is_err());
        assert!(kept_union_slices(&[&[]]).is_err());
    }
}
