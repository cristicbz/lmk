//! Shadow editing buffer with UTF-16 `EditOp` diff emission, tap history, autocorrect/merge/split/
//! glide/dictation undo, smart punctuation/double-space, late in-place corrections, and an
//! `onUpdateSelection` echo-suppression ring buffer.

use std::collections::VecDeque;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use lmk_num::SaturatingFrom;
use unicode_normalization::UnicodeNormalization;

use crate::client_text as T;
use crate::protocol::{EditOp, FallbackKey, UndoInfo, UndoKind};
use crate::taps::{Tap, exact_tap};

// Punctuation that triggers autocorrect and smart-space handling.
pub(crate) fn is_sentence_punct(ch: &str) -> bool {
    matches!(ch, "." | "," | "!" | "?" | ";" | ":")
}

// Two space-key taps at most this far apart produce `". "` (AOSP LatinIME: 1100 ms).
pub(crate) const DOUBLE_SPACE_MS: i64 = 1100;

const ECHO_RING_CAP: usize = 16;

// One character of the current word and the tap that produced it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HistEntry {
    pub(crate) ch: char,
    pub(crate) tap: Tap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CorrectionKind {
    Split,
    Merge,
}

#[derive(Clone, Debug)]
struct Correction {
    start: usize,
    literal: Vec<HistEntry>,
    corrected: String,
    trigger: String,
    end: usize,
    kind: Option<CorrectionKind>,
    original: Option<String>,
    last_word: Option<(usize, Vec<HistEntry>)>,
}

// A word ended before its autocorrect decision arrived.
#[derive(Clone, Debug)]
pub(crate) struct PendingCorrection {
    pub(crate) id: u64,
    pub(crate) start: usize,
    pub(crate) word: String,
    pub(crate) literal: Vec<HistEntry>,
    pub(crate) trigger: String,
}

#[derive(Clone, Debug)]
struct GlideMark {
    start: usize,
    lead: String,
    word: String,
    own_trail: bool,
}

#[derive(Clone, Debug)]
struct DictatedMark {
    start: usize,
    inserted: String,
    caret: usize,
    skip_space: bool,
}

#[derive(Clone, Copy, Debug)]
struct SpaceKey {
    at: usize,
    time_ms: i64,
}

#[derive(Clone, Debug)]
struct Suppress {
    start: usize,
    text: String,
}

// Parameters for committing a suggestion slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Commit {
    pub(crate) lead: String,
    pub(crate) text: String,
    pub(crate) trail: String,
}

// Outcome of `Editor::space`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpaceResult {
    Space,
    Corrected,
    Period,
    Kept,
}

// Outcome of `Editor::backspace`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BackspaceResult {
    Undo,
    Glide,
    Deleted,
    None,
}

pub(crate) use crate::dictation_dsp::format_transcript;

// Leading space before a glided word at `caret` (byte offset).
pub(crate) fn glide_lead(text: &str, caret: usize) -> &'static str {
    let caret = T::clamp_byte_boundary(text, caret);
    if caret == 0 {
        return "";
    }
    let Some(c) = T::cp_before(text, caret) else {
        return "";
    };
    if T::is_space(c)
        || matches!(c, '\'' | '’' | '-' | '(' | '[' | '{' | '"' | '“' | '‘' | '«' | '„' | '¿' | '¡' | '/' | '@' | '#')
    {
        ""
    } else {
        " "
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EchoState {
    sel_start_utf16: u32,
    sel_end_utf16: u32,
    before_tail_hash: u64,
    after_head_hash: u64,
    selected_hash: u64,
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

fn hash_before_tail(s: &str) -> u64 {
    let start = T::clamp_byte_boundary(s, s.len().saturating_sub(32));
    hash_bytes(&s.as_bytes()[start..])
}

fn hash_after_head(s: &str) -> u64 {
    let end = T::clamp_byte_boundary(s, s.len().min(32));
    hash_bytes(&s.as_bytes()[..end])
}

struct BeginSaved {
    correction: Option<Correction>,
    auto_space: Option<usize>,
    glide: Option<GlideMark>,
    space_key: Option<SpaceKey>,
}

// Shadow editor tracking surrounding text, selection, tap history, undo, late corrections,
// and echo suppression while emitting atomic UTF-16 `EditOp`s on every mutation.
#[derive(Clone, Debug)]
pub(crate) struct Editor {
    text: String,
    // Selection start (UTF-8 byte offset); equals `sel_end` when collapsed.
    caret: usize,
    // Selection end (UTF-8 byte offset; always `>= caret`).
    sel_end: usize,
    // Document-absolute UTF-16 offset corresponding to byte 0 of `self.text`.
    doc_base_utf16: u32,
    auto_space_at: Option<usize>,
    space_key: Option<SpaceKey>,
    pub(crate) version: u64,
    hist: Vec<HistEntry>,
    hist_start: usize,
    correction: Option<Correction>,
    suppress: Option<Suppress>,
    glide_mark: Option<GlideMark>,
    dictated: Option<DictatedMark>,
    pending: Vec<PendingCorrection>,
    next_pending_id: u64,
    echo_ring: VecDeque<EchoState>,
}

impl Default for Editor {
    fn default() -> Self {
        Self::new("", None)
    }
}

impl Editor {
    pub(crate) fn new(text: &str, caret_byte: Option<usize>) -> Self {
        let mut e = Self {
            text: String::new(),
            caret: 0,
            sel_end: 0,
            doc_base_utf16: 0,
            auto_space_at: None,
            space_key: None,
            version: 0,
            hist: Vec::new(),
            hist_start: 0,
            correction: None,
            suppress: None,
            glide_mark: None,
            dictated: None,
            pending: Vec::new(),
            next_pending_id: 1,
            echo_ring: VecDeque::with_capacity(ECHO_RING_CAP),
        };
        e.set(text, caret_byte.unwrap_or(text.len()));
        e
    }

    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    pub(crate) fn caret(&self) -> usize {
        self.caret
    }

    #[cfg(test)]
    pub(crate) fn sel_end(&self) -> usize {
        self.sel_end
    }

    pub(crate) fn has_selection(&self) -> bool {
        self.sel_end > self.caret
    }

    pub(crate) fn text_before_caret(&self) -> &str {
        &self.text[..self.caret]
    }

    pub(crate) fn auto_space_at(&self) -> Option<usize> {
        self.auto_space_at
    }

    pub(crate) fn shadow_sel_utf16(&self) -> (u32, u32) {
        let s = self.doc_base_utf16 + u32::saturating_from(T::byte_to_utf16(&self.text, self.caret));
        let e = self.doc_base_utf16 + u32::saturating_from(T::byte_to_utf16(&self.text, self.sel_end));
        (s, e)
    }

    fn current_echo_state(&self) -> EchoState {
        let (sel_start_utf16, sel_end_utf16) = self.shadow_sel_utf16();
        EchoState {
            sel_start_utf16,
            sel_end_utf16,
            before_tail_hash: hash_before_tail(&self.text[..self.caret]),
            after_head_hash: hash_after_head(&self.text[self.sel_end..]),
            selected_hash: hash_bytes(&self.text.as_bytes()[self.caret..self.sel_end]),
        }
    }

    fn record_echo(&mut self) {
        let st = self.current_echo_state();
        if self.echo_ring.len() >= ECHO_RING_CAP {
            self.echo_ring.pop_front();
        }
        self.echo_ring.push_back(st);
    }

    // Hard-reset text and caret (byte offset).
    pub(crate) fn set(&mut self, text: &str, caret_byte: usize) {
        self.text = text.to_string();
        self.caret = T::clamp_byte_boundary(&self.text, caret_byte);
        self.sel_end = self.caret;
        self.doc_base_utf16 = 0;
        self.reset_ephemeral();
        self.echo_ring.clear();
        self.record_echo();
    }

    // Hard-reset from Android `InputConnection.getSurroundingText` on `StartInput`.
    pub(crate) fn start_input(
        &mut self,
        before_cursor: &str,
        selected: &str,
        after_cursor: &str,
        sel_start_utf16: u32,
        _sel_end_utf16: u32,
    ) {
        self.text.clear();
        self.text.reserve(before_cursor.len() + selected.len() + after_cursor.len());
        self.text.push_str(before_cursor);
        self.text.push_str(selected);
        self.text.push_str(after_cursor);
        self.caret = before_cursor.len();
        self.sel_end = self.caret + selected.len();
        let before_u16 = u32::saturating_from(T::utf16_len(before_cursor));
        self.doc_base_utf16 = sel_start_utf16.saturating_sub(before_u16);
        self.reset_ephemeral();
        self.echo_ring.clear();
        self.record_echo();
    }

    // Echo-suppressed sync on Android `onUpdateSelection`.
    // Returns `false` if suppressed as a lagging/current echo, or `true` if hard-synced.
    pub(crate) fn sync_context(
        &mut self,
        before_cursor: &str,
        selected: &str,
        after_cursor: &str,
        sel_start_utf16: u32,
        sel_end_utf16: u32,
    ) -> bool {
        let incoming = EchoState {
            sel_start_utf16,
            sel_end_utf16,
            before_tail_hash: hash_before_tail(before_cursor),
            after_head_hash: hash_after_head(after_cursor),
            selected_hash: hash_bytes(selected.as_bytes()),
        };
        let cur = self.current_echo_state();
        if incoming == cur {
            while self.echo_ring.len() > 1 {
                self.echo_ring.pop_front();
            }
            return false;
        }
        // Check in-flight ring entries for lagging `onUpdateSelection` echoes.
        let match_idx = self.echo_ring.iter().position(|e| {
            e.sel_start_utf16 == incoming.sel_start_utf16
                && e.sel_end_utf16 == incoming.sel_end_utf16
                && ((e.before_tail_hash == incoming.before_tail_hash
                    && e.after_head_hash == incoming.after_head_hash
                    && e.selected_hash == incoming.selected_hash)
                    || (cur.before_tail_hash == incoming.before_tail_hash
                        && cur.after_head_hash == incoming.after_head_hash
                        && cur.selected_hash == incoming.selected_hash))
        });
        if let Some(idx) = match_idx {
            for _ in 0..idx {
                self.echo_ring.pop_front();
            }
            return false;
        }
        self.start_input(before_cursor, selected, after_cursor, sel_start_utf16, sel_end_utf16);
        true
    }

    fn reset_ephemeral(&mut self) {
        self.hist.clear();
        self.hist_start = 0;
        self.correction = None;
        self.suppress = None;
        self.glide_mark = None;
        self.dictated = None;
        self.auto_space_at = None;
        self.space_key = None;
        self.pending.clear();
        self.version = self.version.wrapping_add(1);
    }

    pub(crate) fn word_start(&self) -> usize {
        T::word_start(&self.text, self.caret)
    }

    pub(crate) fn word_end(&self) -> usize {
        T::word_end(&self.text, self.caret)
    }

    pub(crate) fn current_word(&self) -> &str {
        if self.has_selection() {
            return "";
        }
        &self.text[self.word_start()..self.caret]
    }

    pub(crate) fn context(&self) -> &str {
        if self.has_selection() {
            return &self.text[..self.caret];
        }
        &self.text[..self.word_start()]
    }

    // Synchronised tap history entries for the current word without cloning.
    pub(crate) fn hist(&mut self) -> &[HistEntry] {
        if self.has_selection() {
            return &[];
        }
        self.sync_hist()
    }

    // Text before caret paired with synchronised tap history entries for key computation.
    pub(crate) fn state_key_parts(&mut self) -> (&str, &[HistEntry]) {
        let has_sel = self.has_selection();
        if !has_sel {
            let _ = self.sync_hist();
        }
        let hist = if has_sel { &[][..] } else { self.hist.as_slice() };
        (&self.text[..self.caret], hist)
    }

    // One tap per char of the current word; chars without history become exact taps.
    pub(crate) fn taps(&mut self) -> Vec<Tap> {
        self.hist().iter().map(|e| e.tap.clone()).collect()
    }

    // True when at least one char of the current word came from the on-screen keyboard.
    pub(crate) fn has_screen_tap(&mut self) -> bool {
        self.hist().iter().any(|e| e.tap.src.is_screen())
    }

    // True when the current word is a literal restored by undoing an autocorrect / merge.
    pub(crate) fn is_suppressed(&self) -> bool {
        let Some(s) = &self.suppress else {
            return false;
        };
        let start = self.word_start();
        s.start == start && self.text[start..self.caret] == s.text
    }

    // `[start, end)` byte range of the autocorrected word while a backspace would undo it.
    #[cfg(test)]
    pub(crate) fn correction_range(&self) -> Option<(usize, usize)> {
        let c = self.correction.as_ref()?;
        self.can_undo_correction().then_some((c.start, c.start + c.corrected.len()))
    }

    // Kind of correction a backspace would undo right now (`"ac"`/`"split"`/`"merge"`).
    pub(crate) fn undo_kind(&self) -> Option<UndoKind> {
        if self.can_undo_dictation() {
            return Some(UndoKind::Dictation);
        }
        if self.glide_range().is_some() {
            return Some(UndoKind::Glide);
        }
        if self.can_undo_correction() {
            return Some(match self.correction.as_ref().and_then(|c| c.kind) {
                Some(CorrectionKind::Split) => UndoKind::Split,
                Some(CorrectionKind::Merge) => UndoKind::Merge,
                None => UndoKind::Autocorrect,
            });
        }
        None
    }

    pub(crate) fn undo_info(&self) -> Option<UndoInfo> {
        self.undo_kind().map(|kind| UndoInfo { kind })
    }

    pub(crate) fn can_undo_correction(&self) -> bool {
        let Some(c) = &self.correction else {
            return false;
        };
        !self.has_selection()
            && self.caret == c.end
            && c.end <= self.text.len()
            && self.text.is_char_boundary(c.start)
            && self.text.is_char_boundary(c.end)
            && self.text[c.start..c.end].len() == c.corrected.len() + c.trigger.len()
            && self.text[c.start..c.end].starts_with(&c.corrected)
            && self.text[c.start..c.end].ends_with(&c.trigger)
    }

    fn sync_hist(&mut self) -> &[HistEntry] {
        let start = T::word_start(&self.text, self.caret);
        let word = &self.text[start..self.caret];
        if start != self.hist_start {
            self.hist.clear();
            self.hist_start = start;
        }
        let keep = self.hist.iter().zip(word.chars()).take_while(|(entry, ch)| entry.ch == *ch).count();
        self.hist.truncate(keep);
        for ch in word.chars().skip(keep) {
            self.hist.push(HistEntry { tap: exact_tap(ch), ch });
        }
        &self.hist
    }

    pub(crate) fn can_undo_dictation(&self) -> bool {
        let Some(d) = &self.dictated else {
            return false;
        };
        let end = d.start + d.inserted.len();
        !self.has_selection()
            && self.caret == d.caret
            && self.caret == end + usize::from(d.skip_space)
            && end <= self.text.len()
            && self.text.is_char_boundary(d.start)
            && self.text.is_char_boundary(end)
            && self.text[d.start..end] == d.inserted
            && (!d.skip_space || self.text[end..].starts_with(' '))
    }

    // Inserts a dictated transcript at the caret. Returns emitted `EditOp`s (empty if transcript was empty).
    #[must_use]
    pub(crate) fn insert_dictation(&mut self, transcript: &str, language: Option<&str>) -> Option<Vec<EditOp>> {
        let c = self.caret;
        let f = format_transcript(transcript, &self.text[..c], &self.text[self.sel_end..], language)?;
        self.begin();
        let ins = format!("{}{}{}", f.lead, f.text, f.trail);
        let cursor_delta = i32::from(f.skip_space);
        let new_caret = c + ins.len() + usize::from(f.skip_space);
        let op = EditOp::ReplaceSurrounding {
            delete_before_utf16: 0,
            delete_after_utf16: 0,
            insert: ins.clone(),
            cursor_delta_utf16: cursor_delta,
            expected_before: None,
        };
        self.replace_raw(c, self.sel_end, &ins, new_caret);
        self.hist.clear();
        self.dictated = Some(DictatedMark { start: c, inserted: ins, caret: self.caret, skip_space: f.skip_space });
        if f.auto_space && (!f.trail.is_empty() || f.skip_space) {
            self.auto_space_at = Some(self.caret);
        }
        Some(vec![op])
    }

    fn begin(&mut self) -> BeginSaved {
        BeginSaved {
            correction: self.correction.take(),
            auto_space: self.auto_space_at.take(),
            glide: self.glide_mark.take(),
            space_key: self.space_key.take(),
        }
    }

    // Inserts a glided word (`lead + word + space`, stepping over an existing space).
    #[must_use]
    pub(crate) fn commit_glide(&mut self, lead: &str, word: &str) -> Vec<EditOp> {
        self.begin();
        self.dictated = None;
        let c = self.caret;
        let own = !self.text[self.sel_end..].starts_with(' ');
        let ins = if own { format!("{lead}{word} ") } else { format!("{lead}{word}") };
        let cursor_delta = i32::from(!own);
        let op = EditOp::ReplaceSurrounding {
            delete_before_utf16: 0,
            delete_after_utf16: 0,
            insert: ins.clone(),
            cursor_delta_utf16: cursor_delta,
            expected_before: None,
        };
        self.replace_raw(c, self.sel_end, &ins, c + lead.len() + word.len() + 1);
        self.glide_mark = Some(GlideMark { start: c, lead: lead.to_string(), word: word.to_string(), own_trail: own });
        self.auto_space_at = Some(self.caret);
        vec![op]
    }

    // `[word_start, word_end)` byte range of the glided word while it can still be replaced or undone.
    pub(crate) fn glide_range(&self) -> Option<(usize, usize)> {
        let g = self.glide_mark.as_ref()?;
        if self.has_selection() {
            return None;
        }
        let ws = g.start + g.lead.len();
        let we = ws + g.word.len();
        let end = we + 1;
        if self.caret != end
            || end > self.text.len()
            || !self.text.is_char_boundary(g.start)
            || !self.text.is_char_boundary(end)
        {
            return None;
        }
        let expected = format!("{}{} ", g.lead, g.word);
        if self.text[g.start..end] != expected {
            return None;
        }
        Some((ws, we))
    }

    pub(crate) fn glided_word(&self) -> Option<&str> {
        self.glide_range()?;
        self.glide_mark.as_ref().map(|g| g.word.as_str())
    }

    // Replaces the glided word in place (from strip pick or async LM rescore).
    // When `async_guard` is true, attaches `expected_before` to the emitted `EditOp`.
    #[must_use]
    pub(crate) fn replace_glide(&mut self, word: &str, async_guard: bool) -> Option<Vec<EditOp>> {
        let (ws, we) = self.glide_range()?;
        if word.is_empty() {
            return None;
        }
        let old_word = self.glide_mark.as_ref()?.word.clone();
        if word == old_word {
            return Some(Vec::new());
        }
        let before_seg = self.text[ws..self.caret].to_string(); // "{old_word} "
        let delete_before_utf16 = u32::saturating_from(T::utf16_len(&before_seg));
        let insert = format!("{word} ");
        let op = EditOp::ReplaceSurrounding {
            delete_before_utf16,
            delete_after_utf16: 0,
            insert,
            cursor_delta_utf16: 0,
            expected_before: if async_guard { Some(before_seg) } else { None },
        };
        self.replace_raw(ws, we, word, ws + word.len() + 1);
        if let Some(g) = &mut self.glide_mark {
            g.word = word.to_string();
        }
        self.auto_space_at = Some(self.caret);
        Some(vec![op])
    }

    fn replace_raw(&mut self, start: usize, end: usize, s: &str, new_caret: usize) {
        self.text.replace_range(start..end, s);
        self.caret = T::clamp_byte_boundary(&self.text, new_caret);
        self.sel_end = self.caret;
        self.version = self.version.wrapping_add(1);
        self.prune_pending();
        self.record_echo();
    }

    // Remembers the current word before `trigger` ends it without a decision yet.
    pub(crate) fn defer_correction(&mut self, trigger: &str) -> Option<PendingCorrection> {
        if self.has_selection() {
            return None;
        }
        let start = self.word_start();
        if start >= self.caret || self.caret != self.word_end() {
            return None;
        }
        let literal = self.sync_hist().to_vec();
        let id = self.next_pending_id;
        self.next_pending_id += 1;
        let p = PendingCorrection {
            id,
            start,
            word: self.text[start..self.caret].to_string(),
            literal,
            trigger: trigger.to_string(),
        };
        self.pending.push(p.clone());
        if self.pending.len() > 8 {
            self.pending.remove(0);
        }
        Some(p)
    }

    pub(crate) fn is_pending(&self, id: u64) -> bool {
        self.pending.iter().any(|p| p.id == id)
    }

    pub(crate) fn forget_correction(&mut self, id: u64) {
        self.pending.retain(|p| p.id != id);
    }

    fn prune_pending(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let text = &self.text;
        let caret = self.caret;
        self.pending.retain(|p| {
            let end = p.start + p.word.len();
            caret > end
                && end <= text.len()
                && text.is_char_boundary(p.start)
                && text.is_char_boundary(end)
                && text[p.start..end] == p.word
                && !text[end..].chars().next().is_some_and(T::is_word_char)
        });
    }

    fn shift_marks(&mut self, end: usize, delta: isize) {
        let sh = |x: usize| -> usize { if x >= end { x.saturating_add_signed(delta) } else { x } };
        self.caret = sh(self.caret);
        self.sel_end = sh(self.sel_end);
        self.hist_start = sh(self.hist_start);
        if let Some(a) = &mut self.auto_space_at {
            *a = sh(*a);
        }
        if let Some(sk) = &mut self.space_key {
            sk.at = sh(sk.at);
        }
        if let Some(c) = &mut self.correction {
            c.start = sh(c.start);
            c.end = sh(c.end);
            if let Some((lw_start, _)) = &mut c.last_word {
                *lw_start = sh(*lw_start);
            }
        }
        if let Some(s) = &mut self.suppress {
            s.start = sh(s.start);
        }
        if let Some(g) = &mut self.glide_mark {
            g.start = sh(g.start);
        }
        if let Some(d) = &mut self.dictated {
            d.start = sh(d.start);
            d.caret = sh(d.caret);
        }
        for q in &mut self.pending {
            q.start = sh(q.start);
        }
    }

    // Applies a late autocorrect decision in place; emits a guarded `ReplaceSurrounding` op.
    #[must_use]
    pub(crate) fn apply_late_correction(&mut self, pending_id: u64, correction: &str) -> Option<Vec<EditOp>> {
        let pos = self.pending.iter().position(|p| p.id == pending_id)?;
        let p = self.pending.remove(pos);
        let end = p.start + p.word.len();
        if self.has_selection()
            || correction.is_empty()
            || correction == p.word
            || self.caret <= end
            || end > self.text.len()
            || !self.text.is_char_boundary(p.start)
            || !self.text.is_char_boundary(end)
            || self.text[p.start..end] != p.word
        {
            return None;
        }
        let before_seg = self.text[p.start..self.caret].to_string();
        let tail = self.text[end..self.caret].to_string();
        let delete_before_utf16 = u32::saturating_from(T::utf16_len(&before_seg));
        let insert = format!("{correction}{tail}");
        let op = EditOp::ReplaceSurrounding {
            delete_before_utf16,
            delete_after_utf16: 0,
            insert,
            cursor_delta_utf16: 0,
            expected_before: Some(before_seg),
        };
        let delta = correction.len().cast_signed() - p.word.len().cast_signed();
        self.text.replace_range(p.start..end, correction);
        self.shift_marks(end, delta);
        self.version = self.version.wrapping_add(1);
        let trig = p.start + correction.len();
        if self.caret == trig + p.trigger.len() && self.text[trig..self.caret] == p.trigger {
            let kind = if correction.contains(' ') { Some(CorrectionKind::Split) } else { None };
            self.correction = Some(Correction {
                start: p.start,
                literal: p.literal,
                corrected: correction.to_string(),
                trigger: p.trigger,
                end: self.caret,
                kind,
                original: None,
                last_word: None,
            });
        }
        self.record_echo();
        Some(vec![op])
    }

    // Applies a late MERGE decision in place; emits a guarded `ReplaceSurrounding` op.
    #[must_use]
    pub(crate) fn apply_late_merge(&mut self, pending_id: u64, start: usize, joined: &str) -> Option<Vec<EditOp>> {
        let pos = self.pending.iter().position(|p| p.id == pending_id)?;
        let p = self.pending[pos].clone();
        if self.has_selection() || start >= p.start {
            return None;
        }
        let end = p.start + p.word.len();
        if end > self.text.len()
            || !self.text.is_char_boundary(start)
            || !self.text.is_char_boundary(p.start)
            || !self.text.is_char_boundary(end)
        {
            return None;
        }
        let before = &self.text[start..p.start];
        // Previous word + single space, untouched (`/^[^\s]+ $/u`)
        let prev_word = before.strip_suffix(' ')?;
        if joined.is_empty()
            || prev_word.is_empty()
            || prev_word.chars().any(T::is_space)
            || self.caret <= end
            || self.text[p.start..end] != p.word
        {
            return None;
        }
        self.pending.remove(pos);
        let original = format!("{before}{}", p.word);
        let before_seg = self.text[start..self.caret].to_string();
        let tail = self.text[end..self.caret].to_string();
        let delete_before_utf16 = u32::saturating_from(T::utf16_len(&before_seg));
        let insert = format!("{joined}{tail}");
        let op = EditOp::ReplaceSurrounding {
            delete_before_utf16,
            delete_after_utf16: 0,
            insert,
            cursor_delta_utf16: 0,
            expected_before: Some(before_seg),
        };
        let delta = joined.len().cast_signed() - original.len().cast_signed();
        self.text.replace_range(start..end, joined);
        self.shift_marks(end, delta);
        self.version = self.version.wrapping_add(1);
        let trig = start + joined.len();
        if self.caret == trig + p.trigger.len() && self.text[trig..self.caret] == p.trigger {
            self.correction = Some(Correction {
                start,
                literal: p.literal.clone(),
                corrected: joined.to_string(),
                trigger: p.trigger,
                end: self.caret,
                kind: Some(CorrectionKind::Merge),
                original: Some(original),
                last_word: Some((p.start, p.literal)),
            });
        }
        self.record_echo();
        Some(vec![op])
    }

    // Inserts one typed character with its tap.
    #[must_use]
    pub(crate) fn type_char(&mut self, ch: &str, tap: Tap) -> Vec<EditOp> {
        let mut chars = ch.chars();
        let single = match (chars.next(), chars.next()) {
            (Some(c), None) => Some(c),
            _ => None,
        };
        let Some(c) = single else {
            return self.insert_text(ch);
        };
        self.begin();
        self.dictated = None;
        let had_sel = self.has_selection();
        let op = EditOp::ReplaceSurrounding {
            delete_before_utf16: 0,
            delete_after_utf16: 0,
            insert: ch.to_string(),
            cursor_delta_utf16: 0,
            expected_before: None,
        };
        if !had_sel && T::is_word_char(c) {
            let _ = self.sync_hist();
            self.replace_raw(self.caret, self.sel_end, ch, self.caret + ch.len());
            self.hist.push(HistEntry { ch: c, tap });
        } else {
            let start = self.caret;
            self.replace_raw(start, self.sel_end, ch, start + ch.len());
            if had_sel && T::is_word_char(c) {
                let _ = self.sync_hist();
                if let Some(last) = self.hist.last_mut()
                    && last.ch == c
                {
                    last.tap = tap;
                }
            }
        }
        vec![op]
    }

    // Inserts arbitrary text (paste / emoji): NFC-normalised, `\r\n?` -> `\n`, exact taps.
    #[must_use]
    pub(crate) fn insert_text(&mut self, s: &str) -> Vec<EditOp> {
        let nfc: String = s.nfc().collect();
        let mut clean = String::with_capacity(nfc.len());
        let mut chars = nfc.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\r' {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                clean.push('\n');
            } else {
                clean.push(c);
            }
        }
        if clean.is_empty() {
            return Vec::new();
        }
        self.begin();
        self.dictated = None;
        let start = self.caret;
        let op = EditOp::ReplaceSurrounding {
            delete_before_utf16: 0,
            delete_after_utf16: 0,
            insert: clean.clone(),
            cursor_delta_utf16: 0,
            expected_before: None,
        };
        self.replace_raw(start, self.sel_end, &clean, start + clean.len());
        vec![op]
    }

    // Backspace: deletes selection, or undoes dictation / glide / merge / split / autocorrect,
    // or deletes one extended grapheme cluster (or emits fallback hardware Backspace at start).
    #[must_use]
    pub(crate) fn backspace(&mut self) -> (BackspaceResult, Vec<EditOp>) {
        if self.has_selection() {
            self.begin();
            self.dictated = None;
            let start = self.caret;
            let op = EditOp::ReplaceSurrounding {
                delete_before_utf16: 0,
                delete_after_utf16: 0,
                insert: String::new(),
                cursor_delta_utf16: 0,
                expected_before: None,
            };
            self.replace_raw(start, self.sel_end, "", start);
            return (BackspaceResult::Deleted, vec![op]);
        }
        let d = if self.can_undo_dictation() { self.dictated.clone() } else { None };
        let undo = self.can_undo_correction();
        let glided = self.glide_range().is_some();
        let saved = self.begin();
        self.dictated = None;
        if let Some(d) = d {
            let end = d.start + d.inserted.len();
            let delete_before_utf16 = u32::saturating_from(T::utf16_len(&self.text[d.start..self.caret]));
            let insert = if d.skip_space { " ".to_string() } else { String::new() };
            let cursor_delta_utf16 = if d.skip_space { -1 } else { 0 };
            let op = EditOp::ReplaceSurrounding {
                delete_before_utf16,
                delete_after_utf16: 0,
                insert,
                cursor_delta_utf16,
                expected_before: None,
            };
            self.replace_raw(d.start, end, "", d.start);
            return (BackspaceResult::Undo, vec![op]);
        }
        if glided && let Some(g) = saved.glide {
            let end = g.start + g.lead.len() + g.word.len() + usize::from(g.own_trail);
            let delete_before_utf16 = u32::saturating_from(T::utf16_len(&self.text[g.start..self.caret]));
            let insert = if g.own_trail { String::new() } else { " ".to_string() };
            let cursor_delta_utf16 = if g.own_trail { 0 } else { -1 };
            let op = EditOp::ReplaceSurrounding {
                delete_before_utf16,
                delete_after_utf16: 0,
                insert,
                cursor_delta_utf16,
                expected_before: None,
            };
            self.replace_raw(g.start, end, "", g.start);
            return (BackspaceResult::Glide, vec![op]);
        }
        if undo && let Some(c) = saved.correction {
            if let (Some(original), Some((lw_start, lw_hist))) = (c.original, c.last_word) {
                let delete_before_utf16 = u32::saturating_from(T::utf16_len(&self.text[c.start..c.end]));
                let op = EditOp::ReplaceSurrounding {
                    delete_before_utf16,
                    delete_after_utf16: 0,
                    insert: original.clone(),
                    cursor_delta_utf16: 0,
                    expected_before: None,
                };
                self.replace_raw(c.start, c.end, &original, c.start + original.len());
                let sup_text: String = lw_hist.iter().map(|e| e.ch).collect();
                self.hist = lw_hist;
                self.hist_start = lw_start;
                self.suppress = Some(Suppress { start: lw_start, text: sup_text });
                return (BackspaceResult::Undo, vec![op]);
            }
            let lit: String = c.literal.iter().map(|e| e.ch).collect();
            let delete_before_utf16 = u32::saturating_from(T::utf16_len(&self.text[c.start..c.end]));
            let op = EditOp::ReplaceSurrounding {
                delete_before_utf16,
                delete_after_utf16: 0,
                insert: lit.clone(),
                cursor_delta_utf16: 0,
                expected_before: None,
            };
            self.replace_raw(c.start, c.end, &lit, c.start + lit.len());
            self.hist = c.literal;
            self.hist_start = c.start;
            self.suppress = Some(Suppress { start: c.start, text: lit });
            return (BackspaceResult::Undo, vec![op]);
        }
        if self.caret == 0 {
            return (BackspaceResult::None, vec![EditOp::SendKey { key: FallbackKey::Backspace }]);
        }
        let _ = self.sync_hist();
        let prev = T::prev_grapheme(&self.text, self.caret);
        let delete_before_utf16 = u32::saturating_from(T::utf16_len(&self.text[prev..self.caret]));
        let op = EditOp::ReplaceSurrounding {
            delete_before_utf16,
            delete_after_utf16: 0,
            insert: String::new(),
            cursor_delta_utf16: 0,
            expected_before: None,
        };
        self.replace_raw(prev, self.caret, "", prev);
        (BackspaceResult::Deleted, vec![op])
    }

    // Deletes back to the previous word boundary (or deletes active selection).
    #[must_use]
    pub(crate) fn delete_word_back(&mut self) -> (bool, Vec<EditOp>) {
        if self.has_selection() {
            let (res, ops) = self.backspace();
            return (res != BackspaceResult::None, ops);
        }
        self.begin();
        self.dictated = None;
        let p = T::prev_word_boundary(&self.text, self.caret);
        if p == self.caret {
            let ops = if self.caret == 0 { vec![EditOp::SendKey { key: FallbackKey::Backspace }] } else { Vec::new() };
            return (false, ops);
        }
        let delete_before_utf16 = u32::saturating_from(T::utf16_len(&self.text[p..self.caret]));
        let op = EditOp::ReplaceSurrounding {
            delete_before_utf16,
            delete_after_utf16: 0,
            insert: String::new(),
            cursor_delta_utf16: 0,
            expected_before: None,
        };
        self.replace_raw(p, self.caret, "", p);
        (true, vec![op])
    }

    // Moves the caret to byte index `pos` (clamped to char boundary); clears tap history.
    #[must_use]
    pub(crate) fn move_to(&mut self, pos: usize) -> Vec<EditOp> {
        let p = T::clamp_byte_boundary(&self.text, pos);
        self.begin();
        self.dictated = None;
        if p == self.caret && !self.has_selection() {
            return Vec::new();
        }
        let old_u16 = u32::saturating_from(T::byte_to_utf16(&self.text, self.caret));
        let new_u16 = u32::saturating_from(T::byte_to_utf16(&self.text, p));
        self.hist.clear();
        self.caret = p;
        self.sel_end = p;
        self.version = self.version.wrapping_add(1);
        self.prune_pending();
        self.record_echo();
        let delta_utf16 = if new_u16 >= old_u16 {
            i32::try_from(new_u16 - old_u16).unwrap_or(i32::MAX)
        } else {
            -i32::try_from(old_u16 - new_u16).unwrap_or(i32::MAX)
        };
        if delta_utf16 == 0 { Vec::new() } else { vec![EditOp::MoveCursor { delta_utf16 }] }
    }

    // Steps the caret by `delta_graphemes` extended grapheme clusters (space-bar drag).
    #[must_use]
    pub(crate) fn caret_step(&mut self, delta_graphemes: i32) -> Vec<EditOp> {
        let mut c = self.caret;
        let steps = delta_graphemes.unsigned_abs();
        for _ in 0..steps {
            c = if delta_graphemes > 0 { T::next_grapheme(&self.text, c) } else { T::prev_grapheme(&self.text, c) };
        }
        self.move_to(c)
    }

    // Commits a suggestion slot, replacing the whole current word (including word chars after caret).
    #[must_use]
    pub(crate) fn commit(&mut self, s: &Commit) -> Vec<EditOp> {
        self.begin();
        self.dictated = None;
        let start = if self.has_selection() { self.caret } else { self.word_start() };
        let end = if self.has_selection() { self.sel_end } else { self.word_end() };
        let before = T::cp_before(&self.text, start);
        let lead = if s.lead == " " && (start == 0 || before.is_some_and(T::is_space)) { "" } else { s.lead.as_str() };
        let ins = format!("{lead}{}", s.text);
        let delete_before_utf16 = u32::saturating_from(T::utf16_len(&self.text[start..self.caret]));
        let delete_after_utf16 = u32::saturating_from(T::utf16_len(&self.text[self.sel_end..end]));
        if s.trail == " " && self.text[end..].starts_with(' ') {
            let op = EditOp::ReplaceSurrounding {
                delete_before_utf16,
                delete_after_utf16,
                insert: ins.clone(),
                cursor_delta_utf16: 1,
                expected_before: None,
            };
            self.replace_raw(start, end, &ins, start + ins.len() + 1);
            self.auto_space_at = Some(self.caret);
            vec![op]
        } else {
            let full = format!("{ins}{}", s.trail);
            let op = EditOp::ReplaceSurrounding {
                delete_before_utf16,
                delete_after_utf16,
                insert: full.clone(),
                cursor_delta_utf16: 0,
                expected_before: None,
            };
            self.replace_raw(start, end, &full, start + full.len());
            if s.trail.ends_with(' ') {
                self.auto_space_at = Some(self.caret);
            }
            vec![op]
        }
    }

    // Space key with optional autocorrect and smart-space / double-space period handling.
    #[must_use]
    pub(crate) fn space(&mut self, correction: Option<&str>, smart: bool, now_ms: i64) -> (SpaceResult, Vec<EditOp>) {
        if self.has_selection() {
            self.begin();
            self.dictated = None;
            let start = self.caret;
            let op = EditOp::ReplaceSurrounding {
                delete_before_utf16: 0,
                delete_after_utf16: 0,
                insert: " ".to_string(),
                cursor_delta_utf16: 0,
                expected_before: None,
            };
            self.replace_raw(start, self.sel_end, " ", start + 1);
            self.space_key = Some(SpaceKey { at: self.caret, time_ms: now_ms });
            return (SpaceResult::Space, vec![op]);
        }
        let saved = self.begin();
        self.dictated = None;
        let c = self.caret;
        if smart && c >= 1 && self.text[..c].ends_with(' ') {
            let tapped = saved.space_key.is_some_and(|sk| sk.at == c);
            if tapped
                && let Some(sk) = saved.space_key
                && now_ms - sk.time_ms <= DOUBLE_SPACE_MS
                && c >= 2
                && let Some(prev) = T::cp_before(&self.text, c - 1)
                && (T::is_word_char(prev) || matches!(prev, ')' | '"' | '”' | '’' | '»'))
            {
                let op = EditOp::ReplaceSurrounding {
                    delete_before_utf16: 1,
                    delete_after_utf16: 0,
                    insert: ". ".to_string(),
                    cursor_delta_utf16: 0,
                    expected_before: None,
                };
                self.replace_raw(c - 1, c, ". ", c + 1);
                self.auto_space_at = Some(self.caret);
                return (SpaceResult::Period, vec![op]);
            }
            if saved.auto_space == Some(c) && !tapped {
                self.auto_space_at = Some(c);
                self.space_key = Some(SpaceKey { at: c, time_ms: now_ms });
                return (SpaceResult::Kept, Vec::new());
            }
        }
        if let Some(ops) = self.apply_correction(correction, " ") {
            self.space_key = Some(SpaceKey { at: self.caret, time_ms: now_ms });
            return (SpaceResult::Corrected, ops);
        }
        let op = EditOp::ReplaceSurrounding {
            delete_before_utf16: 0,
            delete_after_utf16: 0,
            insert: " ".to_string(),
            cursor_delta_utf16: 0,
            expected_before: None,
        };
        self.replace_raw(c, c, " ", c + 1);
        self.space_key = Some(SpaceKey { at: self.caret, time_ms: now_ms });
        (SpaceResult::Space, vec![op])
    }

    // Space-bar merge: replaces `start..caret` (previous word + space + current word) with `joined + " "`.
    #[must_use]
    pub(crate) fn merge_space(&mut self, start: usize, joined: &str, now_ms: i64) -> Option<Vec<EditOp>> {
        if self.has_selection() {
            return None;
        }
        let ws = self.word_start();
        if start >= ws || ws >= self.caret || self.caret != self.word_end() || joined.is_empty() {
            return None;
        }
        let hist = self.sync_hist().to_vec();
        self.begin();
        self.dictated = None;
        let original = self.text[start..self.caret].to_string();
        let delete_before_utf16 = u32::saturating_from(T::utf16_len(&original));
        let ins = format!("{joined} ");
        let op = EditOp::ReplaceSurrounding {
            delete_before_utf16,
            delete_after_utf16: 0,
            insert: ins.clone(),
            cursor_delta_utf16: 0,
            expected_before: None,
        };
        self.replace_raw(start, self.caret, &ins, start + ins.len());
        self.correction = Some(Correction {
            start,
            literal: hist.clone(),
            corrected: joined.to_string(),
            trigger: " ".to_string(),
            end: self.caret,
            kind: Some(CorrectionKind::Merge),
            original: Some(original),
            last_word: Some((ws, hist)),
        });
        self.space_key = Some(SpaceKey { at: self.caret, time_ms: now_ms });
        Some(vec![op])
    }

    // Sentence punctuation with autocorrect and smart-space handling.
    #[must_use]
    pub(crate) fn punct(&mut self, ch: &str, correction: Option<&str>, smart: bool) -> Vec<EditOp> {
        if self.has_selection() {
            self.begin();
            self.dictated = None;
            let start = self.caret;
            let op = EditOp::ReplaceSurrounding {
                delete_before_utf16: 0,
                delete_after_utf16: 0,
                insert: ch.to_string(),
                cursor_delta_utf16: 0,
                expected_before: None,
            };
            self.replace_raw(start, self.sel_end, ch, start + ch.len());
            return vec![op];
        }
        let saved = self.begin();
        self.dictated = None;
        let c = self.caret;
        if smart && saved.auto_space == Some(c) && c >= 1 && self.text[..c].ends_with(' ') {
            let ins = format!("{ch} ");
            let op = EditOp::ReplaceSurrounding {
                delete_before_utf16: 1,
                delete_after_utf16: 0,
                insert: ins.clone(),
                cursor_delta_utf16: 0,
                expected_before: None,
            };
            self.replace_raw(c - 1, c, &ins, c - 1 + ins.len());
            self.auto_space_at = Some(self.caret);
            return vec![op];
        }
        if let Some(ops) = self.apply_correction(correction, ch) {
            return ops;
        }
        let op = EditOp::ReplaceSurrounding {
            delete_before_utf16: 0,
            delete_after_utf16: 0,
            insert: ch.to_string(),
            cursor_delta_utf16: 0,
            expected_before: None,
        };
        self.replace_raw(c, c, ch, c + ch.len());
        vec![op]
    }

    fn apply_correction(&mut self, correction: Option<&str>, trigger: &str) -> Option<Vec<EditOp>> {
        let correction = correction?;
        let start = self.word_start();
        if start >= self.caret || self.caret != self.word_end() {
            return None;
        }
        let literal = self.sync_hist().to_vec();
        let delete_before_utf16 = u32::saturating_from(T::utf16_len(&self.text[start..self.caret]));
        let ins = format!("{correction}{trigger}");
        let op = EditOp::ReplaceSurrounding {
            delete_before_utf16,
            delete_after_utf16: 0,
            insert: ins.clone(),
            cursor_delta_utf16: 0,
            expected_before: None,
        };
        self.replace_raw(start, self.caret, &ins, start + ins.len());
        let kind = if correction.contains(' ') { Some(CorrectionKind::Split) } else { None };
        self.correction = Some(Correction {
            start,
            literal,
            corrected: correction.to_string(),
            trigger: trigger.to_string(),
            end: self.caret,
            kind,
            original: None,
            last_word: None,
        });
        Some(vec![op])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client_text as T;
    use crate::protocol::{EditOp, TapSrc};
    use crate::taps::{Tap, exact_tap};

    struct MockInputConnection {
        units: Vec<u16>,
        sel_start: usize,
        sel_end: usize,
    }

    impl MockInputConnection {
        fn from_editor(e: &Editor) -> Self {
            let units: Vec<u16> = e.text().encode_utf16().collect();
            let sel_start = T::byte_to_utf16(e.text(), e.caret());
            let sel_end = T::byte_to_utf16(e.text(), e.sel_end());
            Self { units, sel_start, sel_end }
        }

        fn text(&self) -> String {
            String::from_utf16(&self.units).expect("valid utf-16")
        }

        fn apply(&mut self, ops: &[EditOp]) {
            for op in ops {
                match op {
                    EditOp::ReplaceSurrounding {
                        delete_before_utf16,
                        delete_after_utf16,
                        insert,
                        cursor_delta_utf16,
                        expected_before,
                    } => {
                        let del_b = usize::try_from(*delete_before_utf16).unwrap();
                        let del_a = usize::try_from(*delete_after_utf16).unwrap();
                        if let Some(exp) = expected_before {
                            let got = String::from_utf16(&self.units[self.sel_start - del_b..self.sel_start]).unwrap();
                            assert_eq!(&got, exp, "expected_before mismatch!");
                        }
                        let start = self.sel_start - del_b;
                        let end = self.sel_end + del_a;
                        let ins: Vec<u16> = insert.encode_utf16().collect();
                        let ins_len = ins.len();
                        self.units.splice(start..end, ins);
                        let new_pos =
                            (start + ins_len).saturating_add_signed(isize::try_from(*cursor_delta_utf16).unwrap());
                        self.sel_start = new_pos;
                        self.sel_end = new_pos;
                    }
                    EditOp::MoveCursor { delta_utf16 } => {
                        let new_pos = self.sel_start.saturating_add_signed(isize::try_from(*delta_utf16).unwrap());
                        self.sel_start = new_pos;
                        self.sel_end = new_pos;
                    }
                    EditOp::PerformEditorAction | EditOp::SendKey { .. } => {}
                }
            }
        }

        fn assert_synced(&self, e: &Editor) {
            assert_eq!(self.text(), e.text());
            assert_eq!(self.sel_start, T::byte_to_utf16(e.text(), e.caret()));
            assert_eq!(self.sel_end, T::byte_to_utf16(e.text(), e.sel_end()));
        }
    }

    fn touch(ch: char) -> Tap {
        Tap { keys: vec![(ch, 0.9f64.ln()), ('x', 0.1f64.ln())], src: TapSrc::Touch, space: None }
    }

    fn type_word(e: &mut Editor, ic: &mut MockInputConnection, w: &str) {
        for ch in w.chars() {
            let s = ch.to_string();
            let ops = e.type_char(&s, touch(ch));
            ic.apply(&ops);
            ic.assert_synced(e);
        }
    }

    fn simple_touch(ch: char) -> Tap {
        Tap { keys: vec![(ch, 0.0)], src: TapSrc::Touch, space: None }
    }

    fn type_simple_word(e: &mut Editor, w: &str) {
        for ch in w.chars() {
            let s = ch.to_string();
            let _ = e.type_char(&s, simple_touch(ch));
        }
    }

    #[test]
    fn tap_history_context_backspace_move_and_hyphen() {
        let mut e = Editor::new("I like ", None);
        let mut ic = MockInputConnection::from_editor(&e);
        type_word(&mut e, &mut ic, "te");
        assert_eq!(e.current_word(), "te");
        assert_eq!(e.context(), "I like ");
        assert_eq!(e.taps(), vec![touch('t'), touch('e')]);
        assert!(e.has_screen_tap());

        let mut e2 = Editor::default();
        let mut ic2 = MockInputConnection::from_editor(&e2);
        type_word(&mut e2, &mut ic2, "tez");
        let (res, ops) = e2.backspace();
        ic2.apply(&ops);
        ic2.assert_synced(&e2);
        assert_eq!(res, BackspaceResult::Deleted);
        assert_eq!(e2.taps(), vec![touch('t'), touch('e')]);

        let mut e3 = Editor::new("hello world", None);
        let mut ic3 = MockInputConnection::from_editor(&e3);
        assert_eq!(e3.current_word(), "world");
        let ops = e3.move_to(3);
        ic3.apply(&ops);
        ic3.assert_synced(&e3);
        assert_eq!(e3.current_word(), "hel");
        assert_eq!(e3.taps(), vec![exact_tap('h'), exact_tap('e'), exact_tap('l')]);
        assert!(!e3.has_screen_tap());
        let ops = e3.type_char("p", touch('p'));
        ic3.apply(&ops);
        ic3.assert_synced(&e3);
        assert_eq!(e3.text(), "helplo world");
        let srcs: Vec<TapSrc> = e3.taps().into_iter().map(|t| t.src).collect();
        assert_eq!(srcs, vec![TapSrc::Exact, TapSrc::Exact, TapSrc::Exact, TapSrc::Touch]);

        let mut e4 = Editor::default();
        let mut ic4 = MockInputConnection::from_editor(&e4);
        type_word(&mut e4, &mut ic4, "abc");
        let _ = e4.move_to(0);
        let _ = e4.move_to(3);
        assert!(e4.taps().iter().all(|t| t.src == TapSrc::Exact));

        let mut e5 = Editor::default();
        let mut ic5 = MockInputConnection::from_editor(&e5);
        type_word(&mut e5, &mut ic5, "ab");
        let ops = e5.type_char("/", touch('/'));
        ic5.apply(&ops);
        assert_eq!(e5.current_word(), "");
        assert!(e5.taps().is_empty());

        let mut h = Editor::new("Ieri ", None);
        let mut ich = MockInputConnection::from_editor(&h);
        type_word(&mut h, &mut ich, "intr");
        let ops = h.type_char("-", touch('-'));
        ich.apply(&ops);
        type_word(&mut h, &mut ich, "o");
        assert_eq!(h.current_word(), "intr-o");
        assert_eq!(h.taps().len(), 6);
    }

    #[test]
    fn autocorrect_and_undo() {
        let mut e = Editor::new("I ", None);
        let mut ic = MockInputConnection::from_editor(&e);
        type_word(&mut e, &mut ic, "teh");
        let taps = e.taps();
        let (res, ops) = e.space(Some("the"), true, 0);
        ic.apply(&ops);
        ic.assert_synced(&e);
        assert_eq!(res, SpaceResult::Corrected);
        assert_eq!(e.text(), "I the ");
        assert!(e.can_undo_correction());
        let (bres, bops) = e.backspace();
        ic.apply(&bops);
        ic.assert_synced(&e);
        assert_eq!(bres, BackspaceResult::Undo);
        assert_eq!(e.text(), "I teh");
        assert_eq!(e.caret(), 5);
        assert_eq!(e.taps(), taps);
        assert!(e.is_suppressed());
        let (res2, ops2) = e.space(None, true, 1000);
        ic.apply(&ops2);
        ic.assert_synced(&e);
        assert_eq!(res2, SpaceResult::Space);
        assert_eq!(e.text(), "I teh ");

        let mut e2 = Editor::default();
        let mut ic2 = MockInputConnection::from_editor(&e2);
        type_word(&mut e2, &mut ic2, "teh");
        let (_, ops) = e2.space(Some("the"), true, 0);
        ic2.apply(&ops);
        type_word(&mut e2, &mut ic2, "a");
        let (_, ops) = e2.backspace();
        ic2.apply(&ops);
        assert_eq!(e2.text(), "the ");
        let (r, ops) = e2.backspace();
        ic2.apply(&ops);
        ic2.assert_synced(&e2);
        assert_eq!(r, BackspaceResult::Deleted);
        assert_eq!(e2.text(), "the");

        let mut e3 = Editor::default();
        let mut ic3 = MockInputConnection::from_editor(&e3);
        type_word(&mut e3, &mut ic3, "teh");
        let ops = e3.punct(",", Some("the"), true);
        ic3.apply(&ops);
        ic3.assert_synced(&e3);
        assert_eq!(e3.text(), "the,");
        let (r, ops) = e3.backspace();
        ic3.apply(&ops);
        ic3.assert_synced(&e3);
        assert_eq!(r, BackspaceResult::Undo);
        assert_eq!(e3.text(), "teh");

        let mut e4 = Editor::new("I tehxt", Some(5));
        let mut ic4 = MockInputConnection::from_editor(&e4);
        assert_eq!(e4.current_word(), "teh");
        let (r, ops) = e4.space(Some("the"), true, 0);
        ic4.apply(&ops);
        ic4.assert_synced(&e4);
        assert_eq!(r, SpaceResult::Space);
        assert_eq!(e4.text(), "I teh xt");
        assert!(!e4.can_undo_correction());

        let mut e5 = Editor::default();
        let mut ic5 = MockInputConnection::from_editor(&e5);
        type_word(&mut e5, &mut ic5, "teh");
        let _ = e5.space(Some("the"), true, 0);
        let _ = e5.backspace();
        let _ = e5.type_char("n", touch('n'));
        assert!(!e5.is_suppressed());
    }

    #[test]
    fn late_autocorrect_immediate_and_after_more_typing() {
        let mut e = Editor::new("I ", None);
        let mut ic = MockInputConnection::from_editor(&e);
        type_word(&mut e, &mut ic, "teh");
        let taps = e.taps();
        let p = e.defer_correction(" ").unwrap();
        let (_, ops) = e.space(None, true, 0);
        ic.apply(&ops);
        assert_eq!(e.text(), "I teh ");
        assert!(e.is_pending(p.id));
        let late_ops = e.apply_late_correction(p.id, "the").unwrap();
        ic.apply(&late_ops);
        ic.assert_synced(&e);
        assert_eq!(e.text(), "I the ");
        assert_eq!(e.correction_range(), Some((2, 5)));
        let (r, bops) = e.backspace();
        ic.apply(&bops);
        ic.assert_synced(&e);
        assert_eq!(r, BackspaceResult::Undo);
        assert_eq!(e.text(), "I teh");
        assert_eq!(e.taps(), taps);
        assert!(e.is_suppressed());

        let mut f = Editor::default();
        let mut icf = MockInputConnection::from_editor(&f);
        type_word(&mut f, &mut icf, "thsi");
        let p2 = f.defer_correction(",").unwrap();
        let ops = f.punct(",", None, true);
        icf.apply(&ops);
        let (_, ops) = f.space(None, true, 0);
        icf.apply(&ops);
        type_word(&mut f, &mut icf, "wrk");
        let wtaps = f.taps();
        let late_ops = f.apply_late_correction(p2.id, "this").unwrap();
        icf.apply(&late_ops);
        icf.assert_synced(&f);
        assert_eq!(f.text(), "this, wrk");
        assert_eq!(f.current_word(), "wrk");
        assert_eq!(f.taps(), wtaps);
        assert!(!f.can_undo_correction());
        let (r, bops) = f.backspace();
        icf.apply(&bops);
        icf.assert_synced(&f);
        assert_eq!(r, BackspaceResult::Deleted);
        assert_eq!(f.text(), "this, wr");

        let mut g = Editor::default();
        let mut icg = MockInputConnection::from_editor(&g);
        type_word(&mut g, &mut icg, "im");
        let a = g.defer_correction(" ").unwrap();
        let (_, ops) = g.space(None, true, 0);
        icg.apply(&ops);
        type_word(&mut g, &mut icg, "verry");
        let b = g.defer_correction(" ").unwrap();
        let (_, ops) = g.space(None, true, 2000);
        icg.apply(&ops);
        let ops = g.commit_glide("", "happy");
        icg.apply(&ops);
        assert_eq!(g.text(), "im verry happy ");
        let ops_a = g.apply_late_correction(a.id, "I'm").unwrap();
        icg.apply(&ops_a);
        icg.assert_synced(&g);
        assert_eq!(g.text(), "I'm verry happy ");
        let ops_b = g.apply_late_correction(b.id, "very").unwrap();
        icg.apply(&ops_b);
        icg.assert_synced(&g);
        assert_eq!(g.text(), "I'm very happy ");
        assert_eq!(g.glided_word(), Some("happy"));
        let ops_gl = g.replace_glide("glad", true).unwrap();
        icg.apply(&ops_gl);
        icg.assert_synced(&g);
        assert_eq!(g.text(), "I'm very glad ");
        assert_eq!(g.auto_space_at(), Some(g.caret()));

        let mut h = Editor::default();
        let mut ich = MockInputConnection::from_editor(&h);
        type_word(&mut h, &mut ich, "teh");
        let ph = h.defer_correction(" ").unwrap();
        let _ = h.space(None, true, 0);
        let _ = h.backspace();
        assert!(!h.is_pending(ph.id));
        let _ = h.space(None, true, 100);
        assert!(h.apply_late_correction(ph.id, "the").is_none());

        let mut k = Editor::default();
        let mut ick = MockInputConnection::from_editor(&k);
        type_word(&mut k, &mut ick, "teh");
        let pk = k.defer_correction(" ").unwrap();
        let (_, ops) = k.space(None, true, 0);
        ick.apply(&ops);
        let (r, ops) = k.space(None, true, 200);
        ick.apply(&ops);
        assert_eq!(r, SpaceResult::Period);
        assert_eq!(k.text(), "teh. ");
        let late_ops = k.apply_late_correction(pk.id, "the").unwrap();
        ick.apply(&late_ops);
        ick.assert_synced(&k);
        assert_eq!(k.text(), "the. ");
        assert!(!k.can_undo_correction());
    }

    #[test]
    fn suggestion_commit_and_smart_punctuation_and_double_space() {
        let mut e = Editor::new("I like coffee", Some(10));
        let mut ic = MockInputConnection::from_editor(&e);
        let ops = e.commit(&Commit { lead: String::new(), text: "tea".into(), trail: " ".into() });
        ic.apply(&ops);
        ic.assert_synced(&e);
        assert_eq!(e.text(), "I like tea ");
        assert_eq!(e.auto_space_at(), Some(11));

        let mut e2 = Editor::new("a cof b", Some(5));
        let mut ic2 = MockInputConnection::from_editor(&e2);
        let ops = e2.commit(&Commit { lead: String::new(), text: "coffee".into(), trail: " ".into() });
        ic2.apply(&ops);
        ic2.assert_synced(&e2);
        assert_eq!(e2.text(), "a coffee b");
        assert_eq!(e2.caret(), 9);

        let mut e3 = Editor::new("I like ", None);
        let mut ic3 = MockInputConnection::from_editor(&e3);
        let ops = e3.commit(&Commit { lead: String::new(), text: "tea".into(), trail: " ".into() });
        ic3.apply(&ops);
        let ops = e3.punct(",", None, true);
        ic3.apply(&ops);
        ic3.assert_synced(&e3);
        assert_eq!(e3.text(), "I like tea, ");

        let mut e4 = Editor::new("Nice day", None);
        let mut ic4 = MockInputConnection::from_editor(&e4);
        let (r1, ops) = e4.space(None, true, 1000);
        ic4.apply(&ops);
        assert_eq!(r1, SpaceResult::Space);
        let (r2, ops) = e4.space(None, true, 1000 + DOUBLE_SPACE_MS);
        ic4.apply(&ops);
        ic4.assert_synced(&e4);
        assert_eq!(r2, SpaceResult::Period);
        assert_eq!(e4.text(), "Nice day. ");
        let (r3, ops) = e4.space(None, true, 1000 + DOUBLE_SPACE_MS + 100);
        ic4.apply(&ops);
        ic4.assert_synced(&e4);
        assert_eq!(r3, SpaceResult::Kept);
        assert!(ops.is_empty());

        let mut e5 = Editor::new("Nice day", None);
        let _ = e5.space(None, true, 0);
        assert_eq!(e5.space(None, true, DOUBLE_SPACE_MS + 1).0, SpaceResult::Space);
        assert_eq!(e5.text(), "Nice day  ");

        let mut f = Editor::new("I like te", None);
        let mut icf = MockInputConnection::from_editor(&f);
        let ops = f.commit(&Commit { lead: String::new(), text: "tea".into(), trail: " ".into() });
        icf.apply(&ops);
        let (r1, ops1) = f.space(None, true, 0);
        icf.apply(&ops1);
        assert_eq!(r1, SpaceResult::Kept);
        let (r2, ops2) = f.space(None, true, 300);
        icf.apply(&ops2);
        icf.assert_synced(&f);
        assert_eq!(r2, SpaceResult::Period);
        assert_eq!(f.text(), "I like tea. ");
    }

    #[test]
    fn deletion_paste_emoji_clusters_and_glides() {
        let mut e = Editor::new("one two  ", None);
        let mut ic = MockInputConnection::from_editor(&e);
        let (_, ops) = e.delete_word_back();
        ic.apply(&ops);
        ic.assert_synced(&e);
        assert_eq!(e.text(), "one ");

        let mut p = Editor::default();
        let _ = p.insert_text("cafe\u{0301}");
        assert_eq!(p.text(), "café");
        assert_eq!(p.taps().len(), 4);

        let family = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}\u{1F466}";
        let flag = "\u{1F3F4}\u{E0067}\u{E0062}\u{E0073}\u{E0063}\u{E0074}\u{E007F}";
        let wave = "\u{1F44B}\u{1F3FD}";
        let mut em = Editor::new("hi there", Some(2));
        let mut icem = MockInputConnection::from_editor(&em);
        for s in [family, flag, wave] {
            let ops = em.insert_text(s);
            icem.apply(&ops);
            icem.assert_synced(&em);
        }
        for _ in 0..3 {
            let (r, ops) = em.backspace();
            assert_eq!(r, BackspaceResult::Deleted);
            icem.apply(&ops);
            icem.assert_synced(&em);
        }
        assert_eq!(em.text(), "hi there");
        assert_eq!(em.caret(), 2);

        let mut g = Editor::new("a  b", Some(2));
        let mut icg = MockInputConnection::from_editor(&g);
        let ops = g.commit_glide("", "big");
        icg.apply(&ops);
        icg.assert_synced(&g);
        assert_eq!(g.text(), "a big b");
        let (r, ops) = g.backspace();
        icg.apply(&ops);
        icg.assert_synced(&g);
        assert_eq!(r, BackspaceResult::Glide);
        assert_eq!(g.text(), "a  b");

        assert_eq!(glide_lead("", 0), "");
        assert_eq!(glide_lead("Hello", 5), " ");
        assert_eq!(glide_lead("Hello,", 6), " ");
        assert_eq!(glide_lead("Hi.", 3), " ");
        assert_eq!(glide_lead("Hi ", 3), "");
        assert_eq!(glide_lead("line\n", 5), "");
        assert_eq!(glide_lead("(", 1), "");
        assert_eq!(glide_lead("«", "«".len()), "");
        assert_eq!(glide_lead("l'", 2), "");
        assert_eq!(glide_lead("într-", "într-".len()), "");
    }

    #[test]
    fn echo_suppression_ring_buffer() {
        let mut e = Editor::default();
        e.start_input("Hello ", "", "", 6, 6);
        let _ = e.type_char("w", touch('w'));
        let _ = e.type_char("o", touch('o'));
        let _ = e.type_char("r", touch('r'));

        assert!(!e.sync_context("Hello w", "", "", 7, 7));
        assert_eq!(e.current_word(), "wor");
        assert_eq!(e.taps().len(), 3);
        assert!(e.has_screen_tap());

        assert!(!e.sync_context("Hello wor", "", "", 9, 9));
        assert_eq!(e.taps().len(), 3);

        assert!(e.sync_context("Hello w", "", "or", 7, 7));
        assert_eq!(e.current_word(), "w");
        assert!(!e.has_screen_tap());
    }

    #[test]
    fn dictation_undo_preserves_existing_space_and_host_sync() {
        let mut e = Editor::new("hello", None);
        let mut ic = MockInputConnection::from_editor(&e);
        let ops = e.insert_dictation("world", Some("en")).expect("dictation ops");
        ic.apply(&ops);
        ic.assert_synced(&e);
        assert_eq!(e.text(), "hello world ");
        assert!(e.can_undo_dictation());
        let (res, undo_ops) = e.backspace();
        assert_eq!(res, BackspaceResult::Undo);
        ic.apply(&undo_ops);
        ic.assert_synced(&e);
        assert_eq!(e.text(), "hello");
        assert_eq!(e.caret(), 5);

        let mut e2 = Editor::new("foo bar", Some(3));
        let mut ic2 = MockInputConnection::from_editor(&e2);
        let ops2 = e2.insert_dictation("hello", Some("en")).expect("dictation ops");
        ic2.apply(&ops2);
        ic2.assert_synced(&e2);
        assert_eq!(e2.text(), "foo hello bar");
        assert_eq!(e2.caret(), "foo hello ".len());
        assert!(e2.can_undo_dictation());
        let (res2, undo_ops2) = e2.backspace();
        assert_eq!(res2, BackspaceResult::Undo);
        ic2.apply(&undo_ops2);
        ic2.assert_synced(&e2);
        assert_eq!(e2.text(), "foo bar");
        assert_eq!(e2.caret(), 3);

        let mut e3 = Editor::new("😀 bar", Some("😀".len()));
        let mut ic3 = MockInputConnection::from_editor(&e3);
        let ops3 = e3.insert_dictation("hi", Some("en")).expect("dictation ops");
        ic3.apply(&ops3);
        ic3.assert_synced(&e3);
        assert_eq!(e3.text(), "😀 hi bar");
        let (res3, undo_ops3) = e3.backspace();
        assert_eq!(res3, BackspaceResult::Undo);
        ic3.apply(&undo_ops3);
        ic3.assert_synced(&e3);
        assert_eq!(e3.text(), "😀 bar");
        assert_eq!(e3.caret(), "😀".len());
    }

    #[test]
    fn editor_merge_space_and_backspace_undo() {
        let mut e = Editor::new("I was thinking ", None);
        type_simple_word(&mut e, "a");
        let _ = e.space(None, true, 0);
        type_simple_word(&mut e, "out");
        assert!(e.merge_space("I was thinking ".len(), "about", 5000).is_some());
        assert_eq!(e.text(), "I was thinking about ");
        assert_eq!(e.undo_kind(), Some(UndoKind::Merge));
        assert_eq!(e.correction_range(), Some((15, 20)));
        assert_eq!(e.backspace().0, BackspaceResult::Undo);
        assert_eq!(e.text(), "I was thinking a out");
        assert_eq!(e.current_word(), "out");
        assert_eq!(e.taps(), vec![simple_touch('o'), simple_touch('u'), simple_touch('t')]);
        assert!(e.is_suppressed());
    }

    #[test]
    fn editor_merge_space_requires_caret_at_word_end_after_start() {
        let mut e = Editor::new("a ", None);
        assert!(e.merge_space(0, "about", 0).is_none());
        type_simple_word(&mut e, "out");
        let _ = e.move_to(3);
        assert!(e.merge_space(0, "about", 0).is_none());
    }

    #[test]
    fn editor_late_merge_replaces_both_words_and_shifts_typed_text() {
        let mut e = Editor::new("I was thinking ", None);
        type_simple_word(&mut e, "a");
        let _ = e.space(None, true, 0);
        type_simple_word(&mut e, "out");
        let p = e.defer_correction(" ").unwrap();
        let _ = e.space(None, true, 5000);
        let ops = e.apply_late_merge(p.id, 15, "about").unwrap();
        assert_eq!(ops.len(), 1);
        assert_eq!(e.text(), "I was thinking about ");
        assert_eq!(e.undo_kind(), Some(UndoKind::Merge));
        assert_eq!(e.backspace().0, BackspaceResult::Undo);
        assert_eq!(e.text(), "I was thinking a out");

        let mut f = Editor::new("I was thinking ", None);
        type_simple_word(&mut f, "a");
        let _ = f.space(None, true, 0);
        type_simple_word(&mut f, "out");
        let q = f.defer_correction(" ").unwrap();
        let _ = f.space(None, true, 5000);
        type_simple_word(&mut f, "it");
        assert!(f.apply_late_merge(q.id, 15, "about").is_some());
        assert_eq!(f.text(), "I was thinking about it");
        assert_eq!(f.current_word(), "it");
        assert_eq!(f.taps(), vec![simple_touch('i'), simple_touch('t')]);
        assert_eq!(f.undo_kind(), None);

        let mut g = Editor::new("x a ", None);
        type_simple_word(&mut g, "out");
        let r = g.defer_correction(" ").unwrap();
        let _ = g.space(None, true, 5000);
        g.set("x b out ", 8);
        assert!(g.apply_late_merge(r.id, 2, "about").is_none());
    }

    #[test]
    fn editor_split_autocorrect_undone_like_autocorrect() {
        let mut e = Editor::new("I think ", None);
        type_simple_word(&mut e, "thisnis");
        assert_eq!(e.space(Some("this is"), true, 0).0, SpaceResult::Corrected);
        assert_eq!(e.text(), "I think this is ");
        assert_eq!(e.undo_kind(), Some(UndoKind::Split));
        assert_eq!(e.backspace().0, BackspaceResult::Undo);
        assert_eq!(e.text(), "I think thisnis");
        assert_eq!(e.taps().len(), 7);
    }
}
