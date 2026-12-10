//! Synchronous typing, touch/space/backspace, suggestion pick, glide, and predict scheduling.

use std::sync::PoisonError;
use std::time::{Duration, Instant};

use lmk_num::LossyFrom;
use unicode_normalization::UnicodeNormalization;

use super::{ImeSession, LATE_AUTOCORRECT_MS, LateDecision, MergeTracker, PendingGlideRank, SessionState};
use crate::client_text as T;
use crate::editor::{BackspaceResult, Commit, PendingCorrection, SpaceResult, glide_lead, is_sentence_punct};
use crate::gesture::GlideTracker;
use crate::glide::{DEFAULT_GLIDE, UpperMode, decode_glide};
use crate::layout::{KeyKind, LETTERS_LAYER, bar_geom, hit_test, is_letter, space_label_parts};
use crate::protocol::{
    ActionOutcome, AsyncEditReason, CharCentre, EditOp, EditorFlags, EditorSnapshot, EmojiMode, GlideSample, HapticCue,
    ImeAction, ImeError, ImeEvent, ShiftMode, StripMode, StripSlotKind, StripState, TapSrc, TouchInput,
};
use crate::strip::{SlotData, arrange_slots, autocorrect_target, glide_slots};
use crate::taps::{MIN_P, Tap, core_taps_and_spaces, exact_tap, posterior_press, prefer_letter, spatial_tap};
use crate::worker::{ControlOp, EngineWorker, PredictSubmission, StateKey};

impl SessionState {
    pub(super) fn state_key(&mut self) -> StateKey {
        let (before, hist) = self.editor.state_key_parts();
        StateKey::compute_hist(&self.languages, before, hist)
    }

    pub(super) fn rule_language(&self) -> Option<&str> {
        self.detected.as_deref().or_else(|| self.languages.first().map(String::as_str))
    }

    pub(super) fn is_glide_strip_active(&self) -> bool {
        self.emoji_mode == EmojiMode::Off
            && self.glided_word.as_deref().is_some_and(|w| self.editor.glided_word() == Some(w))
    }

    pub(super) fn glide_keys(&self) -> Vec<crate::glide::GlideKey> {
        let chars: &[CharCentre] = if let Some(ov) = &self.char_centres_override {
            ov.as_slice()
        } else if let Some(geom) = self.layers.get(LETTERS_LAYER) {
            geom.chars.as_slice()
        } else {
            &[]
        };
        let mut out = Vec::with_capacity(26);
        for c in chars {
            let mut it = c.ch.chars();
            if let (Some(ch), None) = (it.next(), it.next()) {
                let lc = ch.to_ascii_lowercase();
                if lc.is_ascii_lowercase() {
                    out.push(crate::glide::GlideKey { ch: lc, cx: f64::from(c.cx), cy: f64::from(c.cy) });
                }
            }
        }
        out
    }

    pub(super) fn strip_stale(&self) -> bool {
        if self.is_glide_strip_active() {
            return false;
        }
        self.reply.is_some()
            && (self.reply_context.as_deref() != Some(self.editor.context())
                || self.reply_languages_gen != self.languages_gen)
    }

    pub(super) fn merge_eligible(&mut self) -> bool {
        if !self.flags.predictions_enabled || !self.flags.autocorrect_enabled {
            return false;
        }
        let Some(m) = &self.merge_info else {
            return false;
        };
        self.editor.context() == m.expect
            && !self.editor.current_word().is_empty()
            && self.editor.has_screen_tap()
            && !self.editor.is_suppressed()
    }

    pub(super) fn merge_target(&mut self) -> Option<String> {
        if !self.merge_eligible() {
            return None;
        }
        let key = self.state_key();
        if self.reply_key != Some(key) || self.editor.caret() != self.editor.word_end() {
            return None;
        }
        self.reply.as_ref()?.merge.as_ref().map(|m| m.text.clone())
    }

    pub(super) fn recompute_strip(&mut self) {
        if !self.flags.predictions_enabled {
            self.slots = [None, None, None];
            return;
        }
        if self.is_glide_strip_active()
            && let Some(w) = &self.glided_word
        {
            self.slots = glide_slots(w, &self.glide_alternatives);
            return;
        }
        let current_key = self.state_key();
        let current = self.reply_key == Some(current_key);
        let gate = current
            && self.flags.autocorrect_enabled
            && self.editor.caret() == self.editor.word_end()
            && self.editor.has_screen_tap()
            && !self.editor.is_suppressed();

        let active_ac = if gate && self.reply.is_some() {
            self.merge_target()
                .or_else(|| autocorrect_target(self.reply.as_ref(), &self.reply_word, self.allow_ac_completions))
                .or_else(|| T::fixed_capital(&self.reply_word, self.rule_language()))
        } else {
            None
        };
        let word_for_strip = if self.reply_context.as_deref() == Some(self.editor.context()) {
            self.editor.current_word().to_string()
        } else {
            self.reply_word.clone()
        };
        self.slots = arrange_slots(self.reply.as_ref(), &word_for_strip, active_ac.as_deref());
    }

    pub(super) fn build_strip_state(&self) -> StripState {
        if !self.flags.predictions_enabled {
            return StripState::default();
        }
        let mode = self.reply.as_ref().map_or(StripMode::Words, |r| match r.mode {
            lmk_core::text::Mode::Words => StripMode::Words,
            lmk_core::text::Mode::Chunks => StripMode::Chunks,
        });
        StripState {
            left: self.slots[0].as_ref().map(SlotData::to_strip_slot),
            center: self.slots[1].as_ref().map(SlotData::to_strip_slot),
            right: self.slots[2].as_ref().map(SlotData::to_strip_slot),
            stale: self.strip_stale(),
            detected_language: self.detected.clone(),
            mode,
        }
    }

    pub(super) fn auto_shift(&self) -> bool {
        if self.emoji_mode == EmojiMode::Search {
            return false;
        }
        T::auto_cap_for_mode(self.editor.text(), self.editor.caret(), self.flags.auto_cap)
    }

    pub(super) fn build_outcome(
        &mut self,
        edits: Vec<EditOp>,
        haptic: Option<HapticCue>,
        foreground_us: u32,
    ) -> ActionOutcome {
        self.state_seq += 1;
        ActionOutcome {
            edits,
            strip: self.build_strip_state(),
            auto_shift: self.auto_shift(),
            undo: self.editor.undo_info(),
            emoji_query: self.emoji_query_state(),
            haptic,
            foreground_us,
            state_seq: self.state_seq,
            input_gen: self.input_gen,
            pending_async_edits: self.unacked_async_edits.iter().cloned().collect(),
            emoji_mode: self.emoji_mode,
        }
    }

    pub(super) fn commit_async_edit(&mut self, edits: Vec<EditOp>, reason: AsyncEditReason) -> ImeEvent {
        self.next_async_seq += 1;
        let async_seq = self.next_async_seq;
        self.state_seq += 1;
        let state_seq = self.state_seq;
        let input_gen = self.input_gen;
        if self.unacked_async_edits.len() >= super::MAX_UNACKED_ASYNC_EDITS {
            self.unacked_async_edits.pop_front();
        }
        self.unacked_async_edits.push_back(crate::protocol::SequencedAsyncEdit {
            async_seq,
            edits: edits.clone(),
            reason,
        });
        ImeEvent::AsyncEdit {
            async_seq,
            state_seq,
            input_gen,
            edits,
            strip: self.build_strip_state(),
            auto_shift: self.auto_shift(),
            undo: self.editor.undo_info(),
            reason,
        }
    }

    pub(super) fn clear_predict_state(&mut self, worker: &EngineWorker) {
        self.late = None;
        worker.unpin_predict();
        self.reply = None;
        self.reply_key = None;
        self.reply_word.clear();
        self.reply_context = None;
        self.last_sent_key = None;
        self.merge_info = None;
        self.glide_tracker = None;
        if self.glide_rank.take().is_some() {
            worker.cancel_rank();
        }
        self.glided_word = None;
        self.glide_alternatives.clear();
    }

    pub(super) fn prune_stale_late(&mut self, worker: &EngineWorker) {
        if let Some(late) = &self.late
            && !self.editor.is_pending(late.mark.id)
        {
            self.late = None;
            worker.unpin_predict();
        }
    }

    pub(super) fn schedule_predict(&mut self, worker: &EngineWorker, force: bool) {
        if !self.flags.predictions_enabled {
            return;
        }
        let key = self.state_key();
        if !force && self.last_sent_key == Some(key) {
            return;
        }
        self.last_sent_key = Some(key);
        let context = self.editor.context().to_string();
        let word = self.editor.current_word().to_string();
        let taps = self.editor.taps();
        let same_word =
            self.last_predict_ctx.as_deref() == Some(context.as_str()) && self.last_predict_langs == self.languages;
        self.last_predict_ctx = Some(context.clone());
        self.last_predict_langs = self.languages.clone();

        let merge = if self.merge_eligible() {
            self.merge_info.as_ref().and_then(|m| {
                let press = m.press.to_core_tap()?;
                let press_space = m.press.space.filter(|&sp| sp <= 0.0)?;
                let (m_taps, _) = core_taps_and_spaces(&m.taps);
                (!m_taps.is_empty()).then(|| lmk_search::MergeInfo {
                    context: m.context.as_str().nfc().collect(),
                    taps: m_taps,
                    press,
                    press_space,
                })
            })
        } else {
            None
        };
        let (core_taps, tap_space) = core_taps_and_spaces(&taps);
        let req = lmk_search::PredictRequest {
            context,
            taps: core_taps,
            n: 3,
            debug: self.debug,
            params: lmk_core::Params::default(),
            languages: self.languages.clone(),
            language: None,
            search: None,
            fused_patch: None,
            explain: usize::from(self.debug),
            tap_space,
            merge,
        };
        let seq = worker.submit_predict(PredictSubmission {
            same_word,
            input_gen: self.input_gen,
            languages_gen: self.languages_gen,
            state_key: key,
            word,
            req,
        });
        self.inflight_predict_key = Some(key);
        self.inflight_predict_gen = seq;
        self.latest_predict_gen = seq;
    }
}

impl ImeSession {
    pub(super) fn try_run_outcome<E, F>(&self, f: F) -> Result<ActionOutcome, E>
    where
        F: FnOnce(&mut SessionState, &EngineWorker, &mut Vec<ImeEvent>) -> Result<ActionOutcome, E>,
    {
        let t0 = Instant::now();
        let mut emit_events = Vec::new();
        let outcome = {
            let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            let worker = self.worker();
            let mut outcome = f(&mut st, worker, &mut emit_events)?;
            let elapsed_us = u32::try_from(t0.elapsed().as_micros()).unwrap_or(u32::MAX);
            outcome.foreground_us = elapsed_us;
            st.record_foreground_us(elapsed_us);
            outcome
        };
        for ev in emit_events {
            self.inner.listener.on_event(ev);
        }
        Ok(outcome)
    }

    pub(super) fn run_outcome<F>(&self, f: F) -> ActionOutcome
    where
        F: FnOnce(&mut SessionState, &EngineWorker, &mut Vec<ImeEvent>) -> ActionOutcome,
    {
        let Ok(outcome) =
            self.try_run_outcome::<std::convert::Infallible, _>(|st, worker, emit| Ok(f(st, worker, emit)));
        outcome
    }
}

#[uniffi::export]
impl ImeSession {
    /// Hard-resets shadow editor state for a newly focused input field.
    pub fn start_input(&self, snapshot: &EditorSnapshot, flags: EditorFlags) -> ActionOutcome {
        self.run_outcome(|st, worker, emit_events| {
            st.input_gen += 1;
            st.unacked_async_edits.clear();
            st.cancel_active_dictation(worker, emit_events);
            st.editor.start_input(
                &snapshot.before_cursor,
                &snapshot.selected,
                &snapshot.after_cursor,
                snapshot.sel_start_utf16,
                snapshot.sel_end_utf16,
            );
            st.flags = flags;
            st.clear_predict_state(worker);
            st.slots = [None, None, None];
            st.emoji_mode = EmojiMode::Off;
            st.emoji_query.clear();
            worker.cancel_emoji();
            let field_empty =
                snapshot.before_cursor.is_empty() && snapshot.selected.is_empty() && snapshot.after_cursor.is_empty();
            let had_detected = st.detected.is_some();
            if field_empty || snapshot.before_cursor.trim().is_empty() {
                st.detected = None;
                st.space_label = space_label_parts(&st.languages, &st.catalog.languages, None, 4);
                worker.send_control(ControlOp::ResetRouter);
                if field_empty || had_detected {
                    emit_events.push(ImeEvent::LanguagesUpdated {
                        selected: st.languages.clone(),
                        detected: None,
                        space_label: st.space_label.clone(),
                    });
                }
            }
            if flags.predictions_enabled {
                st.schedule_predict(worker, true);
            } else {
                worker.cancel_predictions();
            }
            st.build_outcome(Vec::new(), None, 0)
        })
    }

    /// Echo-suppressed context synchronization from Android `onUpdateSelection`.
    pub fn sync_context(&self, snapshot: &EditorSnapshot) -> ActionOutcome {
        self.run_outcome(|st, worker, _emit| {
            let synced = st.editor.sync_context(
                &snapshot.before_cursor,
                &snapshot.selected,
                &snapshot.after_cursor,
                snapshot.sel_start_utf16,
                snapshot.sel_end_utf16,
            );
            if synced {
                st.unacked_async_edits.clear();
                st.clear_predict_state(worker);
                st.recompute_strip();
                if st.flags.predictions_enabled {
                    st.schedule_predict(worker, true);
                } else {
                    worker.cancel_predictions();
                }
            }
            st.build_outcome(Vec::new(), None, 0)
        })
    }

    /// Acknowledges that the host has applied all asynchronous edits up to `async_seq`.
    pub fn ack_async_edit(&self, async_seq: u64) {
        let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        while st.unacked_async_edits.front().is_some_and(|e| e.async_seq <= async_seq) {
            st.unacked_async_edits.pop_front();
        }
    }

    /// Cancels in-flight predictions/dictation/emoji requests and wipes editor text on blur.
    pub fn finish_input(&self) -> ActionOutcome {
        self.run_outcome(|st, worker, emit_events| {
            st.input_gen += 1;
            st.unacked_async_edits.clear();
            st.cancel_active_dictation(worker, emit_events);
            st.editor.start_input("", "", "", 0, 0);
            st.clear_predict_state(worker);
            worker.cancel_predictions();
            st.slots = [None, None, None];
            st.last_predict_ctx = None;
            st.inflight_predict_key = None;
            st.emoji_mode = EmojiMode::Off;
            st.emoji_query.clear();
            worker.cancel_emoji();
            st.build_outcome(Vec::new(), None, 0)
        })
    }

    /// Executes a synchronous typing or editing [`ImeAction`] and returns an [`ActionOutcome`].
    pub fn act(&self, action: ImeAction) -> Result<ActionOutcome, ImeError> {
        self.try_run_outcome(|st, worker, emit_events| match action {
            ImeAction::Touch { input } => {
                if input.timestamp_ms > 0 {
                    st.last_action_ms = input.timestamp_ms;
                }
                self.handle_touch_point(st, &input, emit_events)
            }
            ImeAction::ExactChar { ch, timestamp_ms } => {
                if timestamp_ms > 0 {
                    st.last_action_ms = timestamp_ms;
                }
                let smart = st.flags.smart_space;
                let mut chars = ch.chars();
                let tap = match (chars.next(), chars.next()) {
                    (Some(c), None) => Some(exact_tap(c)),
                    _ => None,
                };
                Ok(self.handle_type_char(st, &ch, tap, smart, timestamp_ms, emit_events))
            }
            ImeAction::Space { timestamp_ms } => {
                if timestamp_ms > 0 {
                    st.last_action_ms = timestamp_ms;
                }
                if st.emoji_mode == EmojiMode::Search {
                    Ok(self.handle_emoji_query_insert(st, " ", None, emit_events))
                } else {
                    let smart = st.flags.smart_space;
                    Ok(self.handle_space_or_punct(st, " ", smart, None, timestamp_ms))
                }
            }
            ImeAction::Backspace => {
                if st.emoji_mode == EmojiMode::Search {
                    Ok(self.handle_emoji_query_backspace(st, emit_events))
                } else {
                    let (res, edits) = st.editor.backspace();
                    let haptic = match res {
                        BackspaceResult::Undo | BackspaceResult::Glide => Some(HapticCue::Undo),
                        BackspaceResult::Deleted | BackspaceResult::None => None,
                    };
                    Ok(self.finish_edit(st, edits, haptic))
                }
            }
            ImeAction::DeleteWordBack => {
                if st.emoji_mode == EmojiMode::Search {
                    Ok(self.handle_emoji_query_delete_word(st, emit_events))
                } else {
                    let (_, edits) = st.editor.delete_word_back();
                    Ok(self.finish_edit(st, edits, None))
                }
            }
            ImeAction::Enter => {
                if st.emoji_mode == EmojiMode::Search {
                    st.emoji_mode = EmojiMode::Grid;
                    st.emoji_query.clear();
                    st.schedule_emoji(worker, "", &[], true, emit_events);
                    Ok(st.build_outcome(Vec::new(), None, 0))
                } else if st.flags.enter_is_action {
                    Ok(st.build_outcome(vec![EditOp::PerformEditorAction], None, 0))
                } else {
                    let edits = st.editor.type_char("\n", exact_tap('\n'));
                    Ok(self.finish_edit(st, edits, None))
                }
            }
            ImeAction::CaretStep { delta_graphemes } => {
                if st.emoji_mode == EmojiMode::Search {
                    let delta = isize::try_from(delta_graphemes).unwrap_or(if delta_graphemes < 0 {
                        isize::MIN
                    } else {
                        isize::MAX
                    });
                    st.emoji_query.step(delta);
                    Ok(st.build_outcome(Vec::new(), None, 0))
                } else {
                    let edits = st.editor.caret_step(delta_graphemes);
                    Ok(self.finish_edit(st, edits, None))
                }
            }
            ImeAction::PickSuggestion { slot } => Ok(self.handle_pick_suggestion(st, slot)),
            ImeAction::EmojiInsert { emoji } => {
                let edits = st.editor.insert_text(&emoji);
                let state: &mut SessionState = st;
                if let Some(idx) = &state.emoji_index {
                    state.emoji_recents.add_with_index(&emoji, idx);
                } else {
                    state.emoji_recents.add_raw(&emoji);
                }
                Ok(self.finish_edit(st, edits, Some(HapticCue::Tick)))
            }
        })
    }

    /// Starts tracking a potential glide on `start_key`.
    pub fn glide_start(&self, start_key: String, x: f32, y: f32, t_ms: i64, aspect: f32) -> bool {
        let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        if aspect > 0.0 {
            st.aspect = aspect;
        }
        if st.emoji_mode != EmojiMode::Off || st.glide_lexicons.indexes(&st.languages).is_empty() {
            st.glide_tracker = None;
            return false;
        }
        let eff_aspect = if aspect > 0.0 { f64::from(aspect) } else { f64::from(st.aspect) };
        st.glide_tracker =
            Some(GlideTracker::new(start_key, f64::from(x), f64::from(y), f64::lossy_from(t_ms), eff_aspect));
        true
    }

    /// Appends one live swipe trajectory sample.
    pub fn glide_move(&self, x: f32, y: f32, t_ms: i64) -> bool {
        let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        let st: &mut SessionState = &mut st;
        let Some(tracker) = st.glide_tracker.as_mut() else {
            return false;
        };
        let key_id = st
            .layers
            .get(LETTERS_LAYER)
            .and_then(|g| hit_test(g, x, y))
            .filter(|k| k.kind == KeyKind::Char)
            .map(|k| k.ch.as_str());
        tracker.move_to(f64::from(x), f64::from(y), f64::lossy_from(t_ms), key_id)
    }

    /// Appends a batch of historical/current swipe samples in a single FFI crossing.
    pub fn glide_move_batch(&self, samples: &[GlideSample]) -> bool {
        if samples.is_empty() {
            return false;
        }
        let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        let st: &mut SessionState = &mut st;
        let Some(tracker) = st.glide_tracker.as_mut() else {
            return false;
        };
        let geom = st.layers.get(LETTERS_LAYER);
        let mut crossed = false;
        for s in samples {
            let key_id =
                geom.and_then(|g| hit_test(g, s.x, s.y)).filter(|k| k.kind == KeyKind::Char).map(|k| k.ch.as_str());
            if tracker.move_to(f64::from(s.x), f64::from(s.y), f64::lossy_from(s.t_ms), key_id) {
                crossed = true;
            }
        }
        crossed
    }

    /// Ends an active glide: runs geometric decode, commits best word, queues LM `rank`.
    pub fn glide_end(&self, shift_mode: ShiftMode, shift_held: bool, aspect: f32) -> ActionOutcome {
        self.run_outcome(|st, worker, _emit| {
            if aspect > 0.0 {
                st.aspect = aspect;
            }
            let Some(tracker) = st.glide_tracker.take() else {
                return st.build_outcome(Vec::new(), None, 0);
            };
            if !tracker.active() || st.emoji_mode != EmojiMode::Off {
                return st.build_outcome(Vec::new(), None, 0);
            }

            let keys = st.glide_keys();
            let indexes = st.glide_lexicons.indexes(&st.languages);
            if keys.is_empty() || indexes.is_empty() {
                return st.build_outcome(Vec::new(), None, 0);
            }

            let lead = glide_lead(st.editor.text(), st.editor.caret());
            let context = format!("{}{lead}", st.editor.text_before_caret());
            let kb_upper = shift_mode != ShiftMode::Off || shift_held;
            let upper = if shift_mode == ShiftMode::Caps {
                UpperMode::All
            } else if kb_upper || (!lead.is_empty() && T::auto_cap_for_mode(&context, context.len(), st.flags.auto_cap))
            {
                UpperMode::First
            } else {
                UpperMode::None
            };
            let eff_aspect = if aspect > 0.0 { f64::from(aspect) } else { tracker.aspect() };
            let decoding = decode_glide(tracker.points(), &keys, eff_aspect, &indexes, upper, &DEFAULT_GLIDE);
            let Some(best) = decoding.candidates.first() else {
                return st.build_outcome(Vec::new(), None, 0);
            };

            let best_text = best.text.clone();
            let alts: Vec<String> = decoding.candidates.iter().map(|c| c.text.clone()).collect();
            let edits = st.editor.commit_glide(lead, &best_text);
            st.glided_word = Some(best_text);
            st.glide_alternatives = alts;
            st.merge_info = None;

            st.prune_stale_late(worker);
            st.recompute_strip();

            if st.flags.predictions_enabled && !decoding.rank.is_empty() {
                st.glide_seq += 1;
                let glide_key = st.glide_seq.to_string();
                let words: Vec<String> = decoding.rank.iter().map(|c| c.text.clone()).collect();
                let req = lmk_search::RankRequest { context, words, languages: st.languages.clone(), language: None };
                let seq = worker.submit_rank(st.input_gen, glide_key.clone(), req);
                st.glide_rank = Some(PendingGlideRank { seq, key: glide_key, decoding, picked: false });
            } else {
                st.glide_rank = None;
                st.schedule_predict(worker, false);
            }

            st.build_outcome(edits, Some(HapticCue::Tick), 0)
        })
    }

    /// Cancels an active glide without committing.
    pub fn glide_cancel(&self) {
        let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.glide_tracker = None;
    }
}

enum TouchOutcome {
    Space(Option<Tap>),
    Char(String, Tap),
}

impl ImeSession {
    fn handle_touch_point(
        &self,
        st: &mut SessionState,
        input: &TouchInput,
        emit_events: &mut Vec<ImeEvent>,
    ) -> Result<ActionOutcome, ImeError> {
        let touch = {
            let Some(geom) = st.layers.get(&input.layer) else {
                return Err(ImeError::UnknownLayer { layer: input.layer.clone() });
            };
            let is_letters = input.layer == LETTERS_LAYER;
            let chars: &[CharCentre] =
                if is_letters && let Some(ov) = &st.char_centres_override { ov.as_slice() } else { &geom.chars };
            let bar = if is_letters { st.space_bar_override.or_else(|| bar_geom(geom)) } else { bar_geom(geom) };

            let hit_is_letter =
                hit_test(geom, input.x, input.y).is_some_and(|k| k.kind == KeyKind::Char && is_letter(&k.ch));
            let use_v2 = st.touch_v2_enabled
                && is_letters
                && matches!(input.src, TapSrc::Touch | TapSrc::Pen)
                && (input.on_bar || hit_is_letter);

            if use_v2 && let Some(bar) = bar {
                let pp = posterior_press(
                    f64::from(input.x),
                    f64::from(input.y),
                    chars,
                    bar,
                    &st.touch_v2,
                    input.src,
                    input.upper,
                    input.on_bar,
                );
                if pp.space {
                    let mut press = pp.tap;
                    press.space = Some(pp.space_logp);
                    TouchOutcome::Space(Some(press))
                } else {
                    let mut tap = pp.tap;
                    if pp.space_logp >= MIN_P.ln() {
                        tap.space = Some(pp.space_logp);
                    }
                    let ch = tap.argmax_char().map_or_else(String::new, |c| c.to_string());
                    TouchOutcome::Char(ch, tap)
                }
            } else if input.on_bar {
                TouchOutcome::Space(None)
            } else {
                let tap = spatial_tap(f64::from(input.x), f64::from(input.y), chars, input.src, input.upper, None);
                let ch = tap.argmax_char().map_or_else(String::new, |c| c.to_string());
                TouchOutcome::Char(ch, tap)
            }
        };

        match touch {
            TouchOutcome::Space(press) => {
                if st.emoji_mode == EmojiMode::Search {
                    Ok(self.handle_emoji_query_insert(st, " ", None, emit_events))
                } else {
                    let smart = st.flags.smart_space;
                    Ok(self.handle_space_or_punct(st, " ", smart, press, input.timestamp_ms))
                }
            }
            TouchOutcome::Char(ch, tap) => {
                let smart = st.flags.smart_space;
                Ok(self.handle_type_char(st, &ch, Some(tap), smart, input.timestamp_ms, emit_events))
            }
        }
    }

    fn handle_type_char(
        &self,
        st: &mut SessionState,
        ch: &str,
        mut tap: Option<Tap>,
        smart: bool,
        timestamp_ms: i64,
        emit_events: &mut Vec<ImeEvent>,
    ) -> ActionOutcome {
        let mut ch_owned = ch.to_string();
        if st.emoji_mode == EmojiMode::Search {
            if !st.emoji_query.is_empty()
                && let Some(cur_tap) = tap.as_ref()
                && let Some(lt) = prefer_letter(cur_tap, 0.25)
            {
                if let Some(c) = lt.argmax_char() {
                    ch_owned = c.to_string();
                }
                tap = Some(lt);
            }
            return self.handle_emoji_query_insert(st, &ch_owned, tap.as_ref().and_then(Tap::to_core_tap), emit_events);
        }
        if !st.editor.current_word().is_empty()
            && let Some(cur_tap) = tap.as_ref()
            && let Some(lt) = prefer_letter(cur_tap, 0.25)
        {
            if let Some(c) = lt.argmax_char() {
                ch_owned = c.to_string();
            }
            tap = Some(lt);
        }
        if is_sentence_punct(&ch_owned) {
            return self.handle_space_or_punct(st, &ch_owned, smart, None, timestamp_ms);
        }
        let edits = match tap {
            Some(t) => st.editor.type_char(&ch_owned, t),
            None => st.editor.insert_text(&ch_owned),
        };
        self.finish_edit(st, edits, None)
    }

    fn handle_space_or_punct(
        &self,
        st: &mut SessionState,
        ch: &str,
        smart: bool,
        press: Option<Tap>,
        timestamp_ms: i64,
    ) -> ActionOutcome {
        let smart_punct = smart && ch != " " && st.editor.auto_space_at() == Some(st.editor.caret());
        let word = st.editor.current_word().to_string();
        let ctx0 = st.editor.context().to_string();
        let taps0 = st.editor.taps();
        let screen = st.editor.has_screen_tap();

        let merge_word = if ch == " " { st.merge_target() } else { None };
        let merge_eligible_now = ch == " " && st.merge_eligible();
        let info = st.merge_info.take();
        let late_merge = if merge_eligible_now { info.as_ref().filter(|i| ctx0 == i.expect).cloned() } else { None };

        if let (Some(joined), Some(info)) = (merge_word, &info)
            && let Some(edits) = st.editor.merge_space(info.start, &joined, timestamp_ms)
        {
            return self.finish_edit(st, edits, Some(HapticCue::Confirm));
        }

        let mut correction: Option<String> = None;
        let mut mark: Option<PendingCorrection> = None;
        let mut deferred_key: Option<StateKey> = None;
        let mut deferred_gen: u64 = 0;

        if !smart_punct
            && !word.is_empty()
            && st.editor.caret() == st.editor.word_end()
            && screen
            && !st.editor.is_suppressed()
            && st.flags.predictions_enabled
            && st.flags.autocorrect_enabled
        {
            let key = st.state_key();
            let cap = T::fixed_capital(&word, st.rule_language());
            if st.reply_key == Some(key) {
                let lm = autocorrect_target(st.reply.as_ref(), &word, st.allow_ac_completions);
                correction = lm.or(cap);
            } else if cap.is_some() {
                correction = cap;
            } else if st.inflight_predict_key == Some(key)
                && st.late.is_none()
                && st.reply_context.as_deref() == Some(ctx0.as_str())
            {
                mark = st.editor.defer_correction(ch);
                deferred_key = Some(key);
                deferred_gen = st.inflight_predict_gen;
            }
        }

        if mark.is_some() && deferred_gen > 0 {
            let deadline = Instant::now() + Duration::from_millis(LATE_AUTOCORRECT_MS);
            self.worker().pin_predict(deferred_gen, deadline);
        }

        let edits = if ch == " " {
            let (res, edits) = st.editor.space(correction.as_deref(), smart, timestamp_ms);
            if st.touch_v2_enabled
                && let Some(press_tap) = press
                && let Some(sp) = press_tap.space
                && !word.is_empty()
                && screen
                && matches!(res, SpaceResult::Space | SpaceResult::Corrected)
                && (1.0 - sp.exp()) >= st.touch_v2.merge_min
            {
                st.merge_info = Some(MergeTracker {
                    start: ctx0.len(),
                    context: ctx0,
                    taps: taps0,
                    press: press_tap,
                    expect: st.editor.text_before_caret().to_string(),
                });
            }
            edits
        } else {
            st.editor.punct(ch, correction.as_deref(), smart)
        };

        if let (Some(mark), Some(key)) = (mark, deferred_key) {
            st.late = Some(LateDecision { mark, key, seq: deferred_gen, merge: late_merge });
        }

        self.finish_edit(st, edits, None)
    }

    fn handle_pick_suggestion(&self, st: &mut SessionState, slot_idx: u8) -> ActionOutcome {
        if slot_idx >= 3 || !st.flags.predictions_enabled || st.strip_stale() {
            return st.build_outcome(Vec::new(), None, 0);
        }
        let Some(slot) = st.slots[slot_idx as usize].clone() else {
            return st.build_outcome(Vec::new(), None, 0);
        };
        if slot.kind == StripSlotKind::Glide {
            if let Some(edits) = st.editor.replace_glide(&slot.text, false) {
                st.glided_word = Some(slot.text);
                if let Some(ref mut pr) = st.glide_rank {
                    pr.picked = true;
                }
                return self.finish_edit(st, edits, Some(HapticCue::Confirm));
            }
            return st.build_outcome(Vec::new(), None, 0);
        }
        if slot.bold && st.merge_target().as_deref() == Some(slot.text.as_str()) {
            let smart = st.flags.smart_space;
            let ts = st.last_action_ms;
            let mut out = self.handle_space_or_punct(st, " ", smart, None, ts);
            out.haptic = Some(HapticCue::Confirm);
            return out;
        }
        let edits = st.editor.commit(&Commit { lead: slot.lead, text: slot.text, trail: slot.trail });
        self.finish_edit(st, edits, Some(HapticCue::Confirm))
    }

    pub(super) fn finish_edit(
        &self,
        st: &mut SessionState,
        edits: Vec<EditOp>,
        haptic: Option<HapticCue>,
    ) -> ActionOutcome {
        let worker = self.worker();
        if !st.is_glide_strip_active() {
            st.glided_word = None;
            st.glide_alternatives.clear();
            if st.glide_rank.take().is_some() {
                worker.cancel_rank();
            }
        }
        st.prune_stale_late(worker);
        st.recompute_strip();
        st.schedule_predict(worker, false);
        st.build_outcome(edits, haptic, 0)
    }
}
