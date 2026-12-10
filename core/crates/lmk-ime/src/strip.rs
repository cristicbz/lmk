//! Suggestion strip arrangement and client autocorrect policy.

use lmk_core::text::Mode;
use lmk_search::PredictReply;

use crate::protocol::{StripSlot, StripSlotKind};

// Internal strip slot data (carries `lead` and `trail` needed for commit).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SlotData {
    pub(crate) kind: StripSlotKind,
    pub(crate) lead: String,
    pub(crate) text: String,
    pub(crate) trail: String,
    pub(crate) display: String,
    pub(crate) bold: bool,
}

impl SlotData {
    pub(crate) fn to_strip_slot(&self) -> StripSlot {
        StripSlot { kind: self.kind, display: self.display.clone(), text: self.text.clone(), bold: self.bold }
    }
}

pub(crate) type Slots = [Option<SlotData>; 3];

// Strip after a glide: `[second best, glided word (bold), third best]`.
pub(crate) fn glide_slots(word: &str, alternatives: &[String]) -> Slots {
    let mk = |text: &str, bold: bool| SlotData {
        kind: StripSlotKind::Glide,
        lead: String::new(),
        text: text.to_string(),
        trail: " ".to_string(),
        display: text.to_string(),
        bold,
    };
    let alts: Vec<&str> = alternatives.iter().map(String::as_str).filter(|&a| a != word).collect();
    [alts.first().map(|&a| mk(a, false)), Some(mk(word, true)), alts.get(1).map(|&a| mk(a, false))]
}

// True when `target` only extends `literal` (`"thank"` -> `"Thanks"`, `"te"` -> `"tea"`).
pub(crate) fn is_completion_of(target: &str, literal: &str) -> bool {
    target.chars().count() > literal.chars().count() && target.to_lowercase().starts_with(&literal.to_lowercase())
}

// Autocorrect text the client would apply for this reply and word (`None` for no correction).
// Pure completions of the literal are skipped unless `allow_completions` is true, except when
// the completion adds an apostrophe or hyphen (`didn` -> `didn't`).
pub(crate) fn autocorrect_target(reply: Option<&PredictReply>, word: &str, allow_completions: bool) -> Option<String> {
    let ac = reply?.autocorrect.as_ref()?.text.as_str();
    if ac.is_empty() || word.is_empty() {
        return None;
    }
    if !allow_completions && is_completion_of(ac, word) {
        let word_chars = word.chars().count();
        let has_word_punct_in_tail = ac.chars().skip(word_chars).any(|c| matches!(c, '\'' | '’' | '-'));
        if !has_word_punct_in_tail {
            return None;
        }
    }
    Some(ac.to_string())
}

// 3-slot strip arrangement `[left, centre, right]`.
pub(crate) fn arrange_slots(reply: Option<&PredictReply>, word: &str, active_autocorrect: Option<&str>) -> Slots {
    let Some(reply) = reply else {
        return [None, None, None];
    };
    let trail = match reply.mode {
        Mode::Chunks => "",
        Mode::Words => " ",
    };
    let mut sug: Vec<SlotData> = reply
        .suggestions
        .iter()
        .map(|s| SlotData {
            kind: StripSlotKind::Suggestion,
            display: if s.lead == " " { s.text.clone() } else { format!("{}{}", s.lead, s.text) },
            lead: s.lead.clone(),
            text: s.text.clone(),
            trail: trail.to_string(),
            bold: false,
        })
        .collect();
    if let Some(ac) = active_autocorrect
        && !ac.is_empty()
    {
        let mut target = if let Some(i) = sug.iter().position(|s| s.text == ac) {
            sug.remove(i)
        } else {
            SlotData {
                kind: StripSlotKind::Suggestion,
                lead: String::new(),
                text: ac.to_string(),
                trail: trail.to_string(),
                display: ac.to_string(),
                bold: false,
            }
        };
        target.bold = true;
        sug.insert(0, target);
    }
    if word.is_empty() {
        return [sug.get(1).cloned(), sug.first().cloned(), sug.get(2).cloned()];
    }
    let lit = SlotData {
        kind: StripSlotKind::Literal,
        lead: String::new(),
        text: word.to_string(),
        trail: trail.to_string(),
        display: word.to_string(),
        bold: false,
    };
    let Some(centre) = sug.first().cloned() else {
        return [Some(lit), None, None];
    };
    let rest: Vec<SlotData> = sug.into_iter().skip(1).filter(|s| s.text != word).collect();
    if centre.text == word {
        return [rest.first().cloned(), Some(centre), rest.get(1).cloned()];
    }
    [Some(lit), Some(centre), rest.first().cloned()]
}

#[cfg(test)]
mod tests {
    use lmk_core::Candidate;
    use lmk_search::{PredictAutocorrect, PredictTimingInfo, Work};

    use super::*;
    use crate::protocol::StripSlotKind;

    fn sug(text: &str, lead: &str) -> Candidate {
        Candidate { text: text.to_string(), lead: lead.to_string(), lm: -1.0, spatial: 0.0, full: 0.0, end: 0.0 }
    }

    fn s(text: &str) -> Candidate {
        sug(text, "")
    }

    fn reply(suggestions: Vec<Candidate>, ac: Option<(&str, f64)>, mode: Mode) -> PredictReply {
        PredictReply {
            mode,
            language: "en".into(),
            suggestions,
            literal: None,
            autocorrect: ac.map(|(t, m)| PredictAutocorrect { text: t.into(), margin: m, split: false }),
            merge: None,
            merge_evaluated: false,
            explain: None,
            candidates: None,
            timing: PredictTimingInfo {
                total_ms: 0.0,
                prefill_ms: 0.0,
                search_ms: 0.0,
                steps: 0,
                beams: 0,
                cache_hit: false,
                work: Work::default(),
                fused: None,
            },
        }
    }

    #[test]
    fn no_reply_gives_empty_strip() {
        assert_eq!(arrange_slots(None, "x", None), [None, None, None]);
    }

    #[test]
    fn literal_left_best_centre_bold_if_autocorrect_runner_up_right() {
        let r = reply(vec![s("tea"), s("ten"), s("the")], Some(("tea", 9.0)), Mode::Words);
        let [l, c, rr] = arrange_slots(Some(&r), "tez", Some("tea"));
        let l = l.unwrap();
        let c = c.unwrap();
        let rr = rr.unwrap();
        assert_eq!(l.kind, StripSlotKind::Literal);
        assert_eq!(l.text, "tez");
        assert_eq!(l.display, "tez");
        assert_eq!(l.trail, " ");
        assert_eq!(c.text, "tea");
        assert!(c.bold);
        assert_eq!(rr.text, "ten");
        assert!(!rr.bold);
    }

    #[test]
    fn bold_only_when_autocorrect_active() {
        let r = reply(vec![s("tea")], Some(("tea", 9.0)), Mode::Words);
        assert!(!arrange_slots(Some(&r), "tez", None)[1].as_ref().unwrap().bold);
    }

    #[test]
    fn autocorrect_target_not_top_suggestion_moves_to_centre_bold() {
        let r = reply(vec![s("three"), s("through"), s("the")], Some(("the", 3.0)), Mode::Words);
        let [l, c, rr] = arrange_slots(Some(&r), "thr", Some("the"));
        assert_eq!(l.as_ref().unwrap().text, "thr");
        assert!(!l.as_ref().unwrap().bold);
        assert_eq!(c.as_ref().unwrap().text, "the");
        assert!(c.as_ref().unwrap().bold);
        assert_eq!(rr.as_ref().unwrap().text, "three");
        assert_eq!(autocorrect_target(Some(&r), "thr", false).as_deref(), Some("the"));

        let [_, c2, r2] = arrange_slots(Some(&r), "thr", None);
        assert_eq!(c2.as_ref().unwrap().text, "three");
        assert!(!c2.as_ref().unwrap().bold);
        assert_eq!(r2.as_ref().unwrap().text, "through");
    }

    #[test]
    fn autocorrect_target_missing_from_suggestions_added_to_centre() {
        let r = reply(vec![s("three"), s("through"), s("thru")], Some(("the", 3.0)), Mode::Words);
        let slots = arrange_slots(Some(&r), "thr", Some("the"));
        let displays: Vec<Option<&str>> = slots.iter().map(|x| x.as_ref().map(|y| y.display.as_str())).collect();
        assert_eq!(displays, vec![Some("thr"), Some("the"), Some("three")]);
        assert_eq!(slots.iter().filter(|x| x.as_ref().is_some_and(|y| y.bold)).count(), 1);
    }

    #[test]
    fn autocorrect_target_with_literal_among_suggestions() {
        let r = reply(vec![s("ten"), s("te"), s("tea")], Some(("tea", 3.0)), Mode::Words);
        let [l, c, rr] = arrange_slots(Some(&r), "te", Some("tea"));
        assert_eq!(l.unwrap().text, "te");
        assert_eq!(c.as_ref().unwrap().text, "tea");
        assert!(c.unwrap().bold);
        assert_eq!(rr.unwrap().text, "ten");
    }

    #[test]
    fn literal_among_suggestions_not_first() {
        let r = reply(vec![s("tea"), s("te"), s("ten")], None, Mode::Words);
        let [l, c, rr] = arrange_slots(Some(&r), "te", None);
        assert_eq!(l.as_ref().unwrap().text, "te");
        assert_eq!(l.unwrap().kind, StripSlotKind::Literal);
        assert_eq!(c.unwrap().text, "tea");
        assert_eq!(rr.unwrap().text, "ten");
    }

    #[test]
    fn typed_word_ranks_first_stays_centre_runner_up_goes_left() {
        let r = reply(vec![s("before"), s("beforehand"), s("befores")], None, Mode::Words);
        let [l, c, rr] = arrange_slots(Some(&r), "before", None);
        assert_eq!(l.unwrap().text, "beforehand");
        assert_eq!(c.as_ref().unwrap().text, "before");
        assert!(!c.unwrap().bold);
        assert_eq!(rr.unwrap().text, "befores");

        let r2 = reply(vec![s("are"), s("aren't")], None, Mode::Words);
        let [l2, c2, rr2] = arrange_slots(Some(&r2), "are", None);
        assert_eq!(l2.unwrap().text, "aren't");
        assert_eq!(c2.unwrap().text, "are");
        assert_eq!(rr2, None);

        let r3 = reply(vec![s("there"), s("therefore")], Some(("three", 4.0)), Mode::Words);
        let [l3, c3, rr3] = arrange_slots(Some(&r3), "there", Some("three"));
        assert_eq!(l3.as_ref().unwrap().text, "there");
        assert_eq!(l3.unwrap().kind, StripSlotKind::Literal);
        assert_eq!(c3.as_ref().unwrap().text, "three");
        assert!(c3.unwrap().bold);
        assert_eq!(rr3.unwrap().text, "therefore");
    }

    #[test]
    fn completion_adding_apostrophe_or_hyphen_is_applied() {
        let r = reply(vec![s("didn't")], Some(("didn't", 4.0)), Mode::Words);
        assert_eq!(autocorrect_target(Some(&r), "didn", false).as_deref(), Some("didn't"));
        let t = reply(vec![s("tea")], Some(("tea", 4.0)), Mode::Words);
        assert_eq!(autocorrect_target(Some(&t), "te", false), None);
    }

    #[test]
    fn empty_word_and_lead_space_and_chunks() {
        let r = reply(vec![s("tea"), s("coffee"), s("the")], None, Mode::Words);
        let [l, c, rr] = arrange_slots(Some(&r), "", None);
        assert_eq!(l.unwrap().text, "coffee");
        assert_eq!(c.unwrap().text, "tea");
        assert_eq!(rr.unwrap().text, "the");

        let r_lead = reply(vec![sug("world", " ")], None, Mode::Words);
        let c_lead = arrange_slots(Some(&r_lead), "", None)[1].clone().unwrap();
        assert_eq!(c_lead.lead, " ");
        assert_eq!(c_lead.text, "world");
        assert_eq!(c_lead.display, "world");

        let r_chunks = reply(vec![sug("们", "")], None, Mode::Chunks);
        let l_chunks = arrange_slots(Some(&r_chunks), "ab", None)[0].clone().unwrap();
        assert_eq!(l_chunks.kind, StripSlotKind::Literal);
        assert_eq!(l_chunks.trail, "");
    }

    #[test]
    fn autocorrect_target_policy() {
        assert!(is_completion_of("Thanks", "thank"));
        assert!(is_completion_of("tea", "te"));
        assert!(!is_completion_of("the", "teh"));
        assert!(!is_completion_of("café", "cafe"));
        assert!(!is_completion_of("I'm", "im"));

        let ac = |t: &str| reply(vec![s(t)], Some((t, 8.0)), Mode::Words);
        assert_eq!(autocorrect_target(Some(&ac("Thanks")), "thank", false), None);
        assert_eq!(autocorrect_target(Some(&ac("Thanks")), "thank", true).as_deref(), Some("Thanks"));
        assert_eq!(autocorrect_target(Some(&ac("the")), "teh", false).as_deref(), Some("the"));
        assert_eq!(autocorrect_target(Some(&ac("much")), "mich", false).as_deref(), Some("much"));
        assert_eq!(autocorrect_target(Some(&reply(vec![s("x")], None, Mode::Words)), "y", false), None);
        assert_eq!(autocorrect_target(Some(&ac("the")), "", false), None);
        assert_eq!(autocorrect_target(None, "teh", false), None);
    }

    #[test]
    fn glide_slots_arrangement() {
        let alts: Vec<String> = ["world", "would", "wild", "word"].iter().map(|s| (*s).to_string()).collect();
        let slots = glide_slots("world", &alts);
        let displays: Vec<Option<&str>> = slots.iter().map(|x| x.as_ref().map(|y| y.display.as_str())).collect();
        assert_eq!(displays, vec![Some("would"), Some("world"), Some("wild")]);
        assert!(slots.iter().all(|x| x.as_ref().unwrap().kind == StripSlotKind::Glide));
        assert!(slots[1].as_ref().unwrap().bold);
        assert!(!slots[0].as_ref().unwrap().bold);

        let single = glide_slots("hi", &["hi".to_string()]);
        assert!(single[0].is_none());
        assert_eq!(single[1].as_ref().unwrap().text, "hi");
        assert!(single[2].is_none());
    }
}
