//! Dictation lifecycle, PCM resampling, and audio forwarding to `EngineWorker`.

use std::sync::PoisonError;
use std::time::Instant;

use lmk_num::SaturatingFrom;

use super::{ImeSession, SessionState};
use crate::dictation_dsp::{DICTATION_RATE, MAX_DICTATION_MS, Resampler, level_to_meter, rms_i16};
use crate::protocol::{DictationOptions, DictationPhase, DictationTiming, ImeError, ImeEvent};
use crate::worker::{DictateOp, EngineWorker};

#[derive(Default)]
pub(super) struct DictationSession {
    pub(super) id: u64,
    pub(super) state: DictationState,
}

#[derive(Default)]
pub(super) enum DictationState {
    #[default]
    Idle,
    Loading {
        started: Instant,
        resampler: Resampler,
        last_meter: f32,
        audio_samples: u64,
    },
    Recording {
        started: Instant,
        resampler: Resampler,
        partial: String,
        last_meter: f32,
        last_sec: u64,
        audio_samples: u64,
    },
    Finishing {
        started: Instant,
        partial: String,
        audio_samples: u64,
    },
    Error,
}

impl DictationSession {
    pub(super) fn phase(&self) -> DictationPhase {
        match self.state {
            DictationState::Idle => DictationPhase::Idle,
            DictationState::Loading { .. } => DictationPhase::LoadingModel,
            DictationState::Recording { .. } => DictationPhase::Recording,
            DictationState::Finishing { .. } => DictationPhase::Finishing,
            DictationState::Error => DictationPhase::Error,
        }
    }

    pub(super) fn elapsed_ms(&self) -> u64 {
        let (started, samples) = match &self.state {
            DictationState::Loading { started, audio_samples, .. }
            | DictationState::Recording { started, audio_samples, .. }
            | DictationState::Finishing { started, audio_samples, .. } => (*started, *audio_samples),
            DictationState::Idle | DictationState::Error => return 0,
        };
        let audio_ms = samples * 1000 / u64::from(DICTATION_RATE);
        let wall_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        audio_ms.max(wall_ms)
    }

    pub(super) fn partial(&self) -> &str {
        match &self.state {
            DictationState::Recording { partial, .. } | DictationState::Finishing { partial, .. } => partial.as_str(),
            DictationState::Idle | DictationState::Loading { .. } | DictationState::Error => "",
        }
    }

    pub(super) fn reset_idle(&mut self) {
        self.state = DictationState::Idle;
    }

    pub(super) fn reset_error(&mut self) {
        self.state = DictationState::Error;
    }

    pub(super) fn transition_to_finishing(&mut self) -> Option<Vec<f32>> {
        let prev = std::mem::replace(&mut self.state, DictationState::Idle);
        match prev {
            DictationState::Loading { started, mut resampler, audio_samples, .. } => {
                let tail = resampler.flush();
                self.state = DictationState::Finishing {
                    started,
                    partial: String::new(),
                    audio_samples: audio_samples + tail.len() as u64,
                };
                Some(tail)
            }
            DictationState::Recording { started, mut resampler, partial, audio_samples, .. } => {
                let tail = resampler.flush();
                self.state =
                    DictationState::Finishing { started, partial, audio_samples: audio_samples + tail.len() as u64 };
                Some(tail)
            }
            other => {
                self.state = other;
                None
            }
        }
    }

    pub(super) fn meter(&self) -> f32 {
        match &self.state {
            DictationState::Loading { last_meter, .. } | DictationState::Recording { last_meter, .. } => *last_meter,
            DictationState::Idle | DictationState::Finishing { .. } | DictationState::Error => 0.0,
        }
    }

    pub(super) fn current_event(
        &self,
        loading_progress: Option<f32>,
        error: Option<String>,
        timing: Option<DictationTiming>,
    ) -> ImeEvent {
        let phase = self.phase();
        let elapsed_ms = if phase == DictationPhase::Error {
            0
        } else {
            timing.as_ref().map_or_else(
                || self.elapsed_ms(),
                |t| {
                    if !t.audio_ms.is_finite() || t.audio_ms <= 0.0 {
                        0
                    } else {
                        u64::saturating_from(t.audio_ms.min(1e15))
                    }
                },
            )
        };
        let is_idle_or_err = matches!(phase, DictationPhase::Idle | DictationPhase::Error);
        ImeEvent::Dictation {
            phase,
            partial: self.partial().to_owned(),
            elapsed_ms,
            meter: self.meter(),
            loading_progress: if is_idle_or_err { None } else { loading_progress },
            error: if phase == DictationPhase::Idle { None } else { error },
            timing: if phase == DictationPhase::Error { None } else { timing },
        }
    }

    pub(super) fn cancel_if_active(&mut self, worker: &EngineWorker, emit_events: &mut Vec<ImeEvent>) {
        if self.phase() != DictationPhase::Idle {
            let old_id = self.id;
            self.id += 1;
            worker.cancel_dictation(old_id);
            self.reset_idle();
            emit_events.push(self.current_event(None, None, None));
        }
    }
}

impl SessionState {
    pub(super) fn cancel_active_dictation(&mut self, worker: &EngineWorker, emit_events: &mut Vec<ImeEvent>) {
        self.dictation.cancel_if_active(worker, emit_events);
    }
}

#[uniffi::export]
impl ImeSession {
    /// Starts streaming dictation (lazily loading `audio.lmq4` if installed and unloaded).
    pub fn dictation_start(&self, options: DictationOptions) {
        let mut emit_events = Vec::new();
        {
            let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            let worker = self.worker();
            if !st.engine_status.dictation_available && !st.engine_status.dictation_loaded {
                st.dictation.reset_error();
                emit_events.push(st.dictation.current_event(
                    None,
                    Some("Dictation unavailable (audio encoder not installed)".to_string()),
                    None,
                ));
            } else {
                if matches!(
                    st.dictation.phase(),
                    DictationPhase::LoadingModel | DictationPhase::Recording | DictationPhase::Finishing
                ) {
                    worker.cancel_dictation(st.dictation.id);
                }
                st.dictation.id += 1;
                let id = st.dictation.id;
                let rate = if options.sample_rate > 0 { options.sample_rate } else { DICTATION_RATE };
                let resampler = Resampler::new(rate, DICTATION_RATE);
                let started = Instant::now();
                let loading_progress = if st.engine_status.dictation_loaded {
                    st.dictation.state = DictationState::Recording {
                        started,
                        resampler,
                        partial: String::new(),
                        last_meter: 0.0,
                        last_sec: 0,
                        audio_samples: 0,
                    };
                    None
                } else {
                    st.dictation.state =
                        DictationState::Loading { started, resampler, last_meter: 0.0, audio_samples: 0 };
                    Some(0.0)
                };

                let context = st.editor.text_before_caret().to_string();
                let languages = st.languages.clone();
                let input_gen = st.input_gen;
                worker.start_dictation(DictateOp::Start {
                    id,
                    input_gen,
                    context,
                    languages,
                    partial_s: options.partial_s,
                    final_prefix: options.final_prefix,
                });

                emit_events.push(st.dictation.current_event(loading_progress, None, None));
            }
        }
        for ev in emit_events {
            self.inner.listener.on_event(ev);
        }
    }

    /// Streams raw 16-bit signed little-endian mono PCM bytes and returns the RMS meter.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "UniFFI maps Vec<u8> to Kotlin ByteArray whereas &[u8] requires a direct ByteBuffer"
    )]
    pub fn push_audio_pcm(&self, pcm_le16: Vec<u8>, sample_rate: u32) -> Result<f32, ImeError> {
        if !pcm_le16.len().is_multiple_of(2) {
            return Err(ImeError::InvalidAudio {
                reason: format!("PCM16 byte length {} must be even", pcm_le16.len()),
            });
        }
        let pcm: Vec<i16> = pcm_le16.as_chunks::<2>().0.iter().map(|&b| i16::from_le_bytes(b)).collect();
        Ok(self.push_audio_pcm_i16(&pcm, sample_rate))
    }

    /// Stops recording, flushes the resampler tail, and runs final dictation decode.
    pub fn dictation_stop(&self) {
        let mut emit_events = Vec::new();
        {
            let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            let worker = self.worker();
            let id = st.dictation.id;
            if let Some(tail) = st.dictation.transition_to_finishing() {
                worker.stop_dictation(id, &tail);
                emit_events.push(st.dictation.current_event(None, None, None));
            } else if !matches!(st.dictation.state, DictationState::Finishing { .. }) {
                st.dictation.reset_idle();
                emit_events.push(st.dictation.current_event(None, None, None));
            }
        }
        for ev in emit_events {
            self.inner.listener.on_event(ev);
        }
    }

    /// Cancels active dictation without inserting text and resets dictation state to `Idle`.
    pub fn dictation_cancel(&self) {
        let ev = {
            let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            let id = st.dictation.id;
            st.dictation.id += 1;
            self.worker().cancel_dictation(id);
            st.dictation.reset_idle();
            st.dictation.current_event(None, None, None)
        };
        self.inner.listener.on_event(ev);
    }
}

impl ImeSession {
    /// Streams raw `i16` mono PCM directly without packing to bytes.
    pub fn push_audio_pcm_i16(&self, pcm: &[i16], sample_rate: u32) -> f32 {
        let meter = if pcm.is_empty() { 0.0 } else { level_to_meter(rms_i16(pcm)) };
        if pcm.is_empty() {
            return 0.0;
        }
        let emit_opt = {
            let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            let id = st.dictation.id;
            let rate = if sample_rate > 0 { sample_rate } else { DICTATION_RATE };
            let resampled = match &mut st.dictation.state {
                DictationState::Loading { resampler, last_meter, audio_samples, .. }
                | DictationState::Recording { resampler, last_meter, audio_samples, .. } => {
                    if resampler.in_rate() != rate {
                        *resampler = Resampler::new(rate, DICTATION_RATE);
                    }
                    let samples_16k = resampler.process_i16(pcm);
                    *audio_samples += samples_16k.len() as u64;
                    *last_meter = meter;
                    Some(samples_16k)
                }
                DictationState::Idle | DictationState::Finishing { .. } | DictationState::Error => None,
            };
            if let Some(samples_16k) = resampled {
                let worker = self.worker();
                worker.push_dictation_audio(id, &samples_16k);

                let elapsed_ms = st.dictation.elapsed_ms();
                if elapsed_ms >= MAX_DICTATION_MS
                    && let Some(tail) = st.dictation.transition_to_finishing()
                {
                    worker.stop_dictation(id, &tail);
                    Some(ImeEvent::Dictation {
                        phase: DictationPhase::Finishing,
                        partial: st.dictation.partial().to_string(),
                        elapsed_ms: MAX_DICTATION_MS,
                        meter,
                        loading_progress: None,
                        error: None,
                        timing: None,
                    })
                } else if let DictationState::Recording { last_sec, .. } = &mut st.dictation.state
                    && elapsed_ms / 1000 > *last_sec
                {
                    *last_sec = elapsed_ms / 1000;
                    Some(st.dictation.current_event(None, None, None))
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(ev) = emit_opt {
            self.inner.listener.on_event(ev);
        }
        meter
    }
}
