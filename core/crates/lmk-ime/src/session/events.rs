//! Background worker callback sink mapping typed engine results into [`ImeEvent`]s.

use std::sync::{PoisonError, Weak};

use super::dictation::DictationState;
use super::{SessionInner, WorkerSink};
use crate::emoji_client::with_tone;
use crate::glide::{DEFAULT_GLIDE, rescore};
use crate::layout::space_label_parts;
use crate::protocol::{AsyncEditReason, EmojiMode, EmojiResultItem, ImeEvent};
use crate::strip::autocorrect_target;
use crate::worker::{DictationFinalResult, EmojiJobResult, EngineStatusSnapshot, LoadedAssets, PredictJobResult};

pub(super) struct SessionWorkerSink(pub(super) Weak<SessionInner>);

impl WorkerSink for SessionWorkerSink {
    fn on_predict_reply(&self, res: PredictJobResult) {
        let Some(inner) = self.0.upgrade() else { return };
        let event_opt = {
            let mut st = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            st.record_predict_ms(res.elapsed_ms);
            if res.input_gen != st.input_gen {
                return;
            }

            if st.late.as_ref().is_some_and(|l| l.key == res.state_key) {
                let Some(late) = st.late.take() else {
                    return;
                };
                if let Some(worker) = inner.worker.get() {
                    worker.unpin_predict();
                }
                let joined = late.merge.as_ref().and_then(|_| res.reply.merge.as_ref().map(|m| m.text.clone()));
                let target = autocorrect_target(Some(&res.reply), &late.mark.word, st.allow_ac_completions);

                let mut applied_edits = None;
                if let (Some(joined), Some(merge_info)) = (joined, late.merge) {
                    if let Some(edits) = st.editor.apply_late_merge(late.mark.id, merge_info.start, &joined) {
                        applied_edits = Some((edits, AsyncEditReason::LateMerge));
                    }
                } else if let Some(target) = target
                    && let Some(edits) = st.editor.apply_late_correction(late.mark.id, &target)
                {
                    applied_edits = Some((edits, AsyncEditReason::LateAutocorrect));
                }
                if let Some((edits, reason)) = applied_edits {
                    st.recompute_strip();
                    if let Some(worker) = inner.worker.get() {
                        st.schedule_predict(worker, true);
                    }
                    Some(st.commit_async_edit(edits, reason))
                } else {
                    st.editor.forget_correction(late.mark.id);
                    None
                }
            } else if !st.flags.predictions_enabled || res.languages_gen != st.languages_gen {
                None
            } else {
                let current_key = st.state_key();
                let is_current = res.any_gen >= st.latest_predict_gen || res.state_key == current_key;
                let is_lagging = !is_current
                    && res.context == st.editor.context()
                    && res.languages == st.languages
                    && !st.is_glide_strip_active();
                if is_current || is_lagging {
                    if is_current && !res.reply.language.is_empty() {
                        st.detected = Some(res.reply.language.clone());
                        st.space_label =
                            space_label_parts(&st.languages, &st.catalog.languages, st.detected.as_deref(), 4);
                    }
                    st.reply = Some(res.reply);
                    st.reply_key = Some(res.state_key);
                    st.reply_word = res.word;
                    st.reply_context = Some(res.context);
                    st.reply_languages_gen = res.languages_gen;
                    st.recompute_strip();
                    st.state_seq += 1;
                    Some(ImeEvent::StripUpdated {
                        state_seq: st.state_seq,
                        input_gen: st.input_gen,
                        strip: st.build_strip_state(),
                        detected_language: st.detected.clone(),
                        space_label: st.space_label.clone(),
                        timing: res.timing,
                    })
                } else {
                    None
                }
            }
        };
        if let Some(ev) = event_opt {
            inner.listener.on_event(ev);
        }
    }

    fn on_rank_reply(&self, seq: u64, input_gen: u64, key: String, reply: lmk_search::RankReply) {
        let Some(inner) = self.0.upgrade() else { return };
        let event_opt = {
            let mut st = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            if input_gen != st.input_gen || !st.glide_rank.as_ref().is_some_and(|pr| pr.seq == seq && pr.key == key) {
                return;
            }
            let Some(pending) = st.glide_rank.take() else {
                return;
            };
            if !st.is_glide_strip_active() || reply.scores.len() != pending.decoding.rank.len() {
                if let Some(worker) = inner.worker.get() {
                    st.schedule_predict(worker, false);
                }
                return;
            }
            let rescored = rescore(&pending.decoding, &reply.scores, &DEFAULT_GLIDE);
            if rescored.is_empty() {
                if let Some(worker) = inner.worker.get() {
                    st.schedule_predict(worker, false);
                }
                return;
            }
            st.glide_alternatives = rescored.iter().map(|c| c.text.clone()).collect();
            let top_text = rescored[0].text.clone();
            if !pending.picked
                && st.glided_word.as_deref() != Some(top_text.as_str())
                && let Some(edits) = st.editor.replace_glide(&top_text, true)
                && !edits.is_empty()
            {
                st.glided_word = Some(top_text);
                st.recompute_strip();
                if let Some(worker) = inner.worker.get() {
                    st.schedule_predict(worker, true);
                }
                Some(st.commit_async_edit(edits, AsyncEditReason::GlideLmReplace))
            } else {
                st.recompute_strip();
                if let Some(worker) = inner.worker.get() {
                    st.schedule_predict(worker, false);
                }
                st.state_seq += 1;
                Some(ImeEvent::StripUpdated {
                    state_seq: st.state_seq,
                    input_gen: st.input_gen,
                    strip: st.build_strip_state(),
                    detected_language: st.detected.clone(),
                    space_label: st.space_label.clone(),
                    timing: None,
                })
            }
        };
        if let Some(ev) = event_opt {
            inner.listener.on_event(ev);
        }
    }

    fn on_emoji_reply(&self, res: EmojiJobResult) {
        let Some(inner) = self.0.upgrade() else { return };
        let ev_opt = {
            let st = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            if res.input_gen != st.input_gen || st.emoji_mode == EmojiMode::Off || res.seq < st.emoji_req_seq {
                return;
            }
            let cur_q = st.emoji_query.text();
            if res.for_message {
                if st.emoji_mode == EmojiMode::Search && !cur_q.trim().is_empty() {
                    return;
                }
            } else if st.emoji_mode != EmojiMode::Search || cur_q != res.reply.query {
                return;
            }
            let results: Vec<EmojiResultItem> = res
                .reply
                .results
                .iter()
                .map(|r| {
                    let emoji = match &st.emoji_index {
                        Some(idx) => with_tone(idx, &st.emoji_tones, &r.emoji).to_string(),
                        None => r.emoji.clone(),
                    };
                    EmojiResultItem { emoji, name: (!r.name.is_empty()).then(|| r.name.clone()), score: Some(r.score) }
                })
                .collect();
            let timing_ms = if res.reply.timing.total_ms > 0.0 { res.reply.timing.total_ms } else { res.elapsed_ms };
            Some(ImeEvent::EmojiResults {
                query: res.reply.query,
                for_message: res.for_message,
                results,
                from_lm: true,
                timing_ms,
            })
        };
        if let Some(ev) = ev_opt {
            inner.listener.on_event(ev);
        }
    }

    fn on_engine_status(&self, status: EngineStatusSnapshot) {
        let Some(inner) = self.0.upgrade() else { return };
        let ev = {
            let mut st = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            st.engine_status = status.clone();
            ImeEvent::EngineStatus {
                state: status.state,
                stage: status.stage,
                loaded_bytes: status.loaded_bytes,
                total_bytes: status.total_bytes,
                model_id: status.model_id,
                loaded_models: status.loaded_models,
                backend: Some(status.backend),
                threads: status.threads,
                kept_tokens: status.kept_tokens,
                dictation_available: status.dictation_available,
                memory_bytes: status.memory_bytes,
                error: status.error,
            }
        };
        inner.listener.on_event(ev);
    }

    fn on_assets_loaded(&self, assets: LoadedAssets) {
        let Some(inner) = self.0.upgrade() else { return };
        let mut emit_events = Vec::new();
        {
            let mut st = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            for idx in assets.glide_lexicons {
                st.glide_lexicons.insert_arc(idx);
            }
            let mut emoji_updated = false;
            if let Some(idx) = st.emoji_index.as_mut() {
                for (code, parsed) in &assets.emoji_keywords {
                    idx.add_parsed_keywords(code, parsed);
                    emoji_updated = true;
                }
            }
            if emoji_updated && st.emoji_mode != EmojiMode::Off {
                let for_message = st.emoji_mode == EmojiMode::Grid || st.emoji_query.is_empty();
                let raw_q = st.emoji_query.text();
                let taps = st.emoji_query.taps();
                if let Some(worker) = inner.worker.get() {
                    st.schedule_emoji(worker, &raw_q, &taps, for_message, &mut emit_events);
                }
            }
        }
        for ev in emit_events {
            inner.listener.on_event(ev);
        }
    }

    fn on_late_deadline_expired(&self, pinned_seq: u64) {
        let Some(inner) = self.0.upgrade() else { return };
        let mut st = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(late) = &st.late
            && late.seq == pinned_seq
        {
            let id = late.mark.id;
            st.late = None;
            st.editor.forget_correction(id);
            if let Some(worker) = inner.worker.get() {
                st.schedule_predict(worker, false);
            }
        }
    }

    fn on_dictation_loading(&self, id: u64, input_gen: u64, progress: f32) {
        let Some(inner) = self.0.upgrade() else { return };
        let ev_opt = {
            let st = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            if input_gen != st.input_gen
                || st.dictation.id != id
                || !matches!(st.dictation.state, DictationState::Loading { .. })
            {
                None
            } else {
                Some(st.dictation.current_event(Some(progress), None, None))
            }
        };
        if let Some(ev) = ev_opt {
            inner.listener.on_event(ev);
        }
    }

    fn on_dictation_recording(&self, id: u64, input_gen: u64) {
        let Some(inner) = self.0.upgrade() else { return };
        let ev_opt = {
            let mut st = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            if input_gen != st.input_gen || st.dictation.id != id {
                None
            } else {
                let prev = std::mem::replace(&mut st.dictation.state, DictationState::Idle);
                match prev {
                    DictationState::Loading { started, resampler, last_meter, audio_samples } => {
                        st.dictation.state = DictationState::Recording {
                            started,
                            resampler,
                            partial: String::new(),
                            last_meter,
                            last_sec: 0,
                            audio_samples,
                        };
                        Some(st.dictation.current_event(None, None, None))
                    }
                    r @ DictationState::Recording { .. } => {
                        st.dictation.state = r;
                        Some(st.dictation.current_event(None, None, None))
                    }
                    other => {
                        st.dictation.state = other;
                        None
                    }
                }
            }
        };
        if let Some(ev) = ev_opt {
            inner.listener.on_event(ev);
        }
    }

    fn on_dictation_partial(&self, id: u64, input_gen: u64, partial: String) {
        let Some(inner) = self.0.upgrade() else { return };
        let ev_opt = {
            let mut st = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            if input_gen != st.input_gen || st.dictation.id != id {
                None
            } else if let DictationState::Recording { partial: cur, .. } = &mut st.dictation.state {
                cur.clone_from(&partial);
                Some(st.dictation.current_event(None, None, None))
            } else {
                None
            }
        };
        if let Some(ev) = ev_opt {
            inner.listener.on_event(ev);
        }
    }

    fn on_dictation_final(&self, res: DictationFinalResult) {
        let Some(inner) = self.0.upgrade() else { return };
        let mut events: Vec<ImeEvent> = Vec::with_capacity(2);
        {
            let mut st = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            if res.input_gen != st.input_gen || st.dictation.id != res.id {
                return;
            }
            st.dictation.reset_idle();

            if let Some(edits) = st.editor.insert_dictation(&res.text, res.language.as_deref())
                && !edits.is_empty()
            {
                st.merge_info = None;
                st.glided_word = None;
                st.glide_alternatives.clear();
                if let Some(worker) = inner.worker.get() {
                    if st.glide_rank.take().is_some() {
                        worker.cancel_rank();
                    }
                    st.prune_stale_late(worker);
                    st.recompute_strip();
                    st.schedule_predict(worker, true);
                } else {
                    st.recompute_strip();
                }
                events.push(st.commit_async_edit(edits, AsyncEditReason::DictationInsert));
            }
            events.push(st.dictation.current_event(None, None, Some(res.timing)));
        }
        for ev in events {
            inner.listener.on_event(ev);
        }
    }

    fn on_dictation_error(&self, id: u64, input_gen: u64, error: String) {
        let Some(inner) = self.0.upgrade() else { return };
        let ev_opt = {
            let mut st = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            if input_gen != st.input_gen || st.dictation.id != id {
                None
            } else {
                st.dictation.reset_error();
                Some(st.dictation.current_event(None, Some(error), None))
            }
        };
        if let Some(ev) = ev_opt {
            inner.listener.on_event(ev);
        }
    }
}
