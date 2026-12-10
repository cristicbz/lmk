//! Emoji panel state, local catalog search, tone memory, and typed LM emoji requests.

use std::sync::PoisonError;
use std::time::Instant;

use unicode_normalization::UnicodeNormalization;

use super::{ImeSession, SessionState};
use crate::emoji_client::{answer_locally_for_langs, supported_catalog, tone_cells, with_tone};
use crate::protocol::{
    ActionOutcome, EmojiCatalogGroup, EmojiCatalogItem, EmojiCatalogResponse, EmojiMode, EmojiQueryState,
    EmojiResultItem, EmojiToneCell, EngineState, ImeEvent,
};
use crate::worker::{EmojiSubmission, EngineWorker};

impl SessionState {
    pub(super) fn emoji_query_state(&self) -> Option<EmojiQueryState> {
        if self.emoji_mode != EmojiMode::Search {
            return None;
        }
        Some(EmojiQueryState {
            text: self.emoji_query.text(),
            caret_utf16: u32::try_from(self.emoji_query.caret_utf16()).unwrap_or(u32::MAX),
        })
    }

    pub(super) fn schedule_emoji(
        &mut self,
        worker: &EngineWorker,
        raw_query: &str,
        taps: &[lmk_core::Tap],
        for_message: bool,
        emit_events: &mut Vec<ImeEvent>,
    ) {
        let context = self.editor.text_before_caret().to_string();
        let n = if for_message { 24 } else { 48 };
        let q_wire = if for_message { "" } else { raw_query };

        if let Some(idx) = &self.emoji_index {
            let t0 = Instant::now();
            let local = answer_locally_for_langs(idx, &context, q_wire, self.emoji_recents.list(), &self.languages, n);
            let timing_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
            let results: Vec<EmojiResultItem> = local
                .into_iter()
                .map(|r| EmojiResultItem {
                    emoji: with_tone(idx, &self.emoji_tones, &r.emoji).to_string(),
                    name: r.name,
                    score: r.score,
                })
                .collect();
            emit_events.push(ImeEvent::EmojiResults {
                query: q_wire.to_string(),
                for_message,
                results,
                from_lm: false,
                timing_ms,
            });
        }

        let has_neural_lm = self.engine_status.state == EngineState::Ready && self.engine_status.has_neural_lm;
        if !self.flags.predictions_enabled || !has_neural_lm {
            return;
        }
        let key = format!("{}\u{0002}{context}\u{0001}{q_wire}", self.languages.join(","));
        let req = lmk_search::EmojiRequest {
            context,
            query: q_wire.nfc().collect(),
            taps: if for_message { Vec::new() } else { taps.to_vec() },
            languages: self.languages.clone(),
            n,
            debug: self.debug,
            params: lmk_search::EmojiParams::default(),
        };
        let seq = worker.submit_emoji(EmojiSubmission { input_gen: self.input_gen, key, for_message, req });
        self.emoji_req_seq = seq;
    }

    pub(super) fn emoji_catalog_response(&self, max_version: Option<f32>) -> EmojiCatalogResponse {
        if let Some(data) = &self.emoji_catalog_data {
            let filtered = supported_catalog(data, max_version.map(f64::from));
            let groups = filtered
                .groups
                .into_iter()
                .map(|g| EmojiCatalogGroup { id: g.id, name: g.name, icon: g.icon })
                .collect();
            let items = filtered
                .emoji
                .iter()
                .map(|it| EmojiCatalogItem {
                    emoji: it.emoji.clone(),
                    display: self.emoji_tones.display(it).to_string(),
                    group: it.group.clone(),
                    name: it.name.clone(),
                    has_tones: it.tones.as_ref().is_some_and(|t| !t.is_empty()),
                })
                .collect();
            EmojiCatalogResponse { groups, items, recents: self.emoji_recents.list().to_vec() }
        } else {
            EmojiCatalogResponse { groups: Vec::new(), items: Vec::new(), recents: self.emoji_recents.list().to_vec() }
        }
    }

    pub(super) fn emoji_tones_for(&self, emoji: &str) -> Vec<EmojiToneCell> {
        self.emoji_index
            .as_ref()
            .and_then(|idx| idx.entry(emoji))
            .filter(|it| it.tones.as_ref().is_some_and(|t| !t.is_empty()))
            .map_or_default(|it| {
                tone_cells(it)
                    .into_iter()
                    .map(|c| EmojiToneCell {
                        emoji: c.emoji,
                        col: u8::try_from(c.col).unwrap_or(u8::MAX),
                        row: u8::try_from(c.row).unwrap_or(u8::MAX),
                    })
                    .collect()
            })
    }
}

#[uniffi::export]
impl ImeSession {
    /// Switches the emoji panel mode (`Off`, `Grid`, `Search`) and emits immediate results.
    pub fn set_emoji_mode(&self, mode: EmojiMode) -> ActionOutcome {
        self.run_outcome(|st, worker, emit_events| {
            st.emoji_mode = mode;
            match mode {
                EmojiMode::Off => {
                    st.emoji_query.clear();
                    worker.cancel_emoji();
                }
                EmojiMode::Grid | EmojiMode::Search => {
                    st.emoji_query.clear();
                    st.schedule_emoji(worker, "", &[], true, emit_events);
                }
            }
            st.build_outcome(Vec::new(), None, 0)
        })
    }

    /// Clears the emoji search query and refreshes "for this message" recommendations.
    pub fn emoji_clear_query(&self) -> ActionOutcome {
        self.run_outcome(|st, worker, emit_events| {
            st.emoji_query.clear();
            if st.emoji_mode == EmojiMode::Search {
                st.schedule_emoji(worker, "", &[], true, emit_events);
            }
            st.build_outcome(Vec::new(), None, 0)
        })
    }

    /// Remembers `variant` as the preferred skin tone for `base`.
    pub fn emoji_set_tone(&self, base: &str, variant: &str) {
        let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.emoji_tones.set(base, variant);
    }
}

impl ImeSession {
    pub(super) fn refresh_emoji_query(&self, st: &mut SessionState, emit_events: &mut Vec<ImeEvent>) {
        let raw_q = st.emoji_query.text();
        let for_msg = raw_q.trim().is_empty();
        let taps = if for_msg { Vec::new() } else { st.emoji_query.taps() };
        st.schedule_emoji(self.worker(), &raw_q, &taps, for_msg, emit_events);
    }

    pub(super) fn handle_emoji_query_insert(
        &self,
        st: &mut SessionState,
        s: &str,
        tap: Option<lmk_core::Tap>,
        emit_events: &mut Vec<ImeEvent>,
    ) -> ActionOutcome {
        st.emoji_query.type_str(s, tap);
        self.refresh_emoji_query(st, emit_events);
        st.build_outcome(Vec::new(), None, 0)
    }

    pub(super) fn handle_emoji_query_backspace(
        &self,
        st: &mut SessionState,
        emit_events: &mut Vec<ImeEvent>,
    ) -> ActionOutcome {
        if st.emoji_query.backspace() {
            self.refresh_emoji_query(st, emit_events);
        }
        st.build_outcome(Vec::new(), None, 0)
    }

    pub(super) fn handle_emoji_query_delete_word(
        &self,
        st: &mut SessionState,
        emit_events: &mut Vec<ImeEvent>,
    ) -> ActionOutcome {
        if st.emoji_query.delete_word_back() {
            self.refresh_emoji_query(st, emit_events);
        }
        st.build_outcome(Vec::new(), None, 0)
    }
}
