//! Multi-language routing with hysteresis (`API.md` §6.2).
//!
//! Decides which selected language's tiny model serves each request (`predict`, `rank`, `emoji`,
//! `dictate`) while keeping a sticky `active` language so shared words or single code-switched
//! loanwords never thrash between models, whereas genuine switches (new sentence or 2+
//! consecutive words in the other language) flip immediately.

use lmk_core::lexicon::{DETECT_WORDS, Lexicons, PRIMARY_PRIOR, RECENCY, norm_word, words};
use lmk_core::text::last_chars;
use lmk_core::unicode::is_continua;
use lmk_num::LossyFrom;

// Hysteresis margin in nats (`S(best) - S(sticky) >= HYSTERESIS_MARGIN`).
// Prevents oscillation on shared/ambiguous words (e.g. `"am"`, `"a"`, `"in"`, `"la"`, `"ok"`)
// and keeps a single loanword inside an established sentence from flipping models.
pub(crate) const HYSTERESIS_MARGIN: f64 = 2.5;

// Per-word log-likelihood advantage (`ell(w, cand) - ell(w, sticky) >= WORD_STRONG_NATS`,
// ~10x higher frequency) required for each of the last 2 consecutive words to trigger an
// immediate mid-sentence switch.
pub(crate) const WORD_STRONG_NATS: f64 = 2.3;

// Per-word log-likelihood advantage (`~100x` higher frequency) marking a word as diagnostic
// after a sentence boundary (so even 1 unambiguous word like `"Salut"` or `"Mulțumesc"` at the
// start of a new sentence switches cleanly).
pub(crate) const WORD_DIAGNOSTIC_NATS: f64 = 4.6;

// Returns the trailing slice after the last sentence boundary (`.`, `!`, `?`, `…`, or `\n`),
// if a sentence boundary exists in `text`.
fn trailing_sentence(text: &str) -> Option<&str> {
    let mut split_at: Option<usize> = None;
    for (i, c) in text.char_indices() {
        if matches!(c, '.' | '!' | '?' | '…' | '\n') {
            split_at = Some(i + c.len_utf8());
        }
    }
    split_at.map(|idx| &text[idx..])
}

// Log-likelihood of normalized word `w` in language `code` (smoothed identically to
// `Lexicons::detect`).
fn word_logp(lex: &Lexicons, code: &str, w: &str) -> Option<f64> {
    let table = lex.counts(code)?;
    let total = lex.total(code)?;
    let count = f64::lossy_from(table.get(w).copied().unwrap_or(0));
    Some(((count + 0.2) / total).ln())
}

// Sticky multi-language router implementing `API.md` §6.2.
#[derive(Clone, Debug, Default)]
pub(crate) struct LanguageRouter {
    active: Option<String>,
}

impl LanguageRouter {
    pub(crate) fn new(primary: Option<&str>) -> Self {
        Self { active: primary.map(str::to_owned) }
    }

    #[cfg(test)]
    pub(crate) fn active(&self) -> Option<&str> {
        self.active.as_deref()
    }

    // Resets sticky state to `primary` (e.g. when starting input on an empty field).
    pub(crate) fn reset(&mut self, primary: Option<&str>) {
        self.active = primary.map(str::to_owned);
    }

    // Ensures the sticky language belongs to `selected`, falling back to `selected[0]`.
    pub(crate) fn sync_selected(&mut self, selected: &[String]) {
        if selected.is_empty() {
            self.active = None;
            return;
        }
        if !self.active.as_deref().is_some_and(|a| selected.iter().any(|s| s == a)) {
            self.active = Some(selected[0].clone());
        }
    }

    // Evaluates routing without mutating sticky state.
    pub(crate) fn peek(&self, context: &str, current_word: &str, selected: &[String], lex: &Lexicons) -> String {
        let mut copy = self.clone();
        copy.route(context, current_word, selected, lex)
    }

    // Routes `(context, current_word)` among `selected` languages using `lex`, updating and
    // returning the sticky active language code (`API.md` §6.2).
    pub(crate) fn route(&mut self, context: &str, current_word: &str, selected: &[String], lex: &Lexicons) -> String {
        let Some(primary) = selected.first().map(String::as_str) else {
            self.active = Some("en".to_string());
            return "en".to_string();
        };
        if selected.len() == 1 {
            self.active = Some(primary.to_string());
            return primary.to_string();
        }

        // Ensure sticky is still in the user's selection.
        let sticky = match self.active.as_deref() {
            Some(a) if selected.iter().any(|s| s == a) => a.to_string(),
            _ => primary.to_string(),
        };

        // Continua override (Chinese).
        if selected.iter().any(|s| s == "zh") {
            for ch in last_chars(context, 64).chars().rev() {
                if ch.is_alphabetic() {
                    if is_continua(ch) {
                        self.active = Some("zh".to_string());
                        return "zh".to_string();
                    }
                    break;
                }
            }
        }

        let lexed: Vec<&str> = selected.iter().map(String::as_str).filter(|c| lex.counts(c).is_some()).collect();
        if lexed.is_empty() {
            self.active = Some(sticky.clone());
            return sticky;
        }

        let recent = last_chars(context, 400);
        let all_ctx_words: Vec<String> = words(recent).into_iter().map(norm_word).collect();
        let sent_words: Option<Vec<String>> =
            trailing_sentence(recent).map(|s| words(s).into_iter().map(norm_word).collect());

        let is_known = |w: &String| lexed.iter().any(|c| lex.counts(c).is_some_and(|t| t.contains_key(w)));

        // Decide whether the trailing sentence supersedes earlier sentences.
        let mut use_sentence = false;
        let mut window_raw: Vec<String> = if let Some(ref sw) = sent_words {
            let sw_known: Vec<&String> = sw.iter().filter(|w| is_known(w)).collect();
            let has_diagnostic = sw_known.iter().any(|w| {
                let Some(s_lp) = word_logp(lex, &sticky, w) else {
                    return false;
                };
                lexed
                    .iter()
                    .filter(|&&c| c != sticky.as_str())
                    .filter_map(|&c| word_logp(lex, c, w))
                    .any(|lp| lp - s_lp >= WORD_DIAGNOSTIC_NATS)
            });
            if sw_known.len() >= 2 || has_diagnostic {
                use_sentence = true;
                sw.clone()
            } else if sw.is_empty() && current_word.chars().count() >= 2 {
                // Immediately after a sentence boundary with a diagnostic current word being typed.
                let nw = norm_word(current_word);
                let cur_diag = is_known(&nw)
                    && word_logp(lex, &sticky, &nw).is_some_and(|s_lp| {
                        lexed
                            .iter()
                            .filter(|&&c| c != sticky.as_str())
                            .filter_map(|&c| word_logp(lex, c, &nw))
                            .any(|lp| lp - s_lp >= WORD_DIAGNOSTIC_NATS)
                    });
                if cur_diag {
                    use_sentence = true;
                    vec![nw]
                } else {
                    all_ctx_words.clone()
                }
            } else {
                all_ctx_words.clone()
            }
        } else {
            all_ctx_words.clone()
        };

        // Include current word when at start of field / sentence (< 2 context words).
        if !use_sentence && window_raw.len() < 2 && current_word.chars().count() >= 2 {
            let nw = norm_word(current_word);
            if is_known(&nw) {
                window_raw.push(nw);
            }
        } else if use_sentence && window_raw.len() < 2 && current_word.chars().count() >= 2 {
            let nw = norm_word(current_word);
            if is_known(&nw) && window_raw.last() != Some(&nw) {
                window_raw.push(nw);
            }
        }

        let start = window_raw.len().saturating_sub(DETECT_WORDS);
        let ws: Vec<&String> = window_raw[start..].iter().filter(|w| is_known(w)).collect();

        if ws.is_empty() {
            // Empty context -> reset to primary; otherwise keep sticky.
            let next = if context.trim().is_empty() { primary.to_string() } else { sticky };
            self.active = Some(next.clone());
            return next;
        }

        // Compute recency-weighted log-likelihood scores S(c) over the window.
        let mut scores: Vec<(&str, f64)> = Vec::with_capacity(lexed.len());
        for &c in &lexed {
            let mut score = if c == primary { PRIMARY_PRIOR } else { 0.0 };
            for (k, w) in ws.iter().enumerate() {
                let weight = RECENCY.powf(f64::lossy_from(ws.len() - 1 - k));
                if let Some(lp) = word_logp(lex, c, w) {
                    score += weight * lp;
                }
            }
            scores.push((c, score));
        }

        let (best, best_score) =
            scores.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((primary, f64::NEG_INFINITY));

        if best == sticky.as_str() {
            self.active = Some(sticky.clone());
            return sticky;
        }

        let sticky_score = scores.iter().find(|&&(c, _)| c == sticky.as_str()).map_or(f64::NEG_INFINITY, |&(_, s)| s);

        // Rule 1: cumulative evidence beats hysteresis margin.
        if best_score - sticky_score >= HYSTERESIS_MARGIN {
            self.active = Some(best.to_string());
            return best.to_string();
        }

        // Rule 2: two consecutive strongly-preferring words in the current sentence.
        let sent_known: Vec<String> = match sent_words {
            Some(sw) => sw.into_iter().filter(|w| is_known(w)).collect(),
            None => all_ctx_words.into_iter().filter(|w| is_known(w)).collect(),
        };
        if sent_known.len() >= 2 {
            let w_prev = &sent_known[sent_known.len() - 2];
            let w_last = &sent_known[sent_known.len() - 1];
            if let (Some(s1), Some(s2)) = (word_logp(lex, &sticky, w_prev), word_logp(lex, &sticky, w_last)) {
                // Find the strongest candidate other than sticky that wins BOTH last 2 words by >= WORD_STRONG_NATS.
                let mut two_word_winner: Option<(&str, f64)> = None;
                for &c in &lexed {
                    if c == sticky.as_str() {
                        continue;
                    }
                    if let (Some(c1), Some(c2)) = (word_logp(lex, c, w_prev), word_logp(lex, c, w_last)) {
                        let d1 = c1 - s1;
                        let d2 = c2 - s2;
                        if d1 >= WORD_STRONG_NATS && d2 >= WORD_STRONG_NATS {
                            let sum = d1 + d2;
                            if two_word_winner.is_none_or(|(_, prev)| sum > prev) {
                                two_word_winner = Some((c, sum));
                            }
                        }
                    }
                }
                if let Some((winner, _)) = two_word_winner {
                    self.active = Some(winner.to_string());
                    return winner.to_string();
                }
            }
        }

        // Stay on sticky!
        self.active = Some(sticky.clone());
        sticky
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn load_en_ro_lex() -> Lexicons {
        let shared = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../shared");
        let meta = std::fs::read(shared.join("languages.json")).expect("languages.json");
        let mut lex = Lexicons::from_meta_json(&meta).expect("meta");
        for code in ["en", "ro", "de", "fr"] {
            let p = shared.join("lexicon").join(format!("{code}.tsv.gz"));
            if p.is_file() {
                lex.add_tsv_gz(code, &std::fs::read(&p).expect("read lex")).expect("add lex");
            }
        }
        lex
    }

    #[test]
    fn single_code_switched_word_does_not_thrash() {
        let lex = load_en_ro_lex();
        let sel = vec!["en".to_string(), "ro".to_string()];
        let mut r = LanguageRouter::new(Some("en"));

        assert_eq!(r.route("I want to eat ", "", &sel, &lex), "en");
        // Single Romanian word inside English sentence -> stays EN (no thrash).
        assert_eq!(r.route("I want to eat sarmale ", "", &sel, &lex), "en");
        assert_eq!(r.route("I want to eat sarmale tonight ", "", &sel, &lex), "en");

        // Now establish Romanian sentence.
        let mut r2 = LanguageRouter::new(Some("en"));
        assert_eq!(r2.route("Salut, mergem mâine la ", "", &sel, &lex), "ro");
        // Single English word inside Romanian sentence -> stays RO (no thrash).
        assert_eq!(r2.route("Salut, mergem mâine la meeting ", "", &sel, &lex), "ro");
        assert_eq!(r2.route("Salut, mergem mâine la meeting după ", "", &sel, &lex), "ro");
    }

    #[test]
    fn shared_words_do_not_oscillate_hysteresis() {
        let lex = load_en_ro_lex();
        let sel = vec!["en".to_string(), "ro".to_string()];
        let mut r = LanguageRouter::new(Some("en"));

        // Establish Romanian.
        assert_eq!(r.route("Bună, eu am ", "", &sel, &lex), "ro");
        // Shared ambiguous words ("a", "ok", "la") must NOT flip back to EN.
        assert_eq!(r.route("Bună, eu am a ", "", &sel, &lex), "ro");
        assert_eq!(r.route("Eu am ok ", "", &sel, &lex), "ro");
    }

    #[test]
    fn mid_sentence_two_word_switch_and_sentence_boundary_switch() {
        let lex = load_en_ro_lex();
        let sel = vec!["en".to_string(), "ro".to_string()];
        let mut r = LanguageRouter::new(Some("en"));

        // Long English sentence followed by 2 strongly Romanian words mid-sentence.
        assert_eq!(r.route("Yesterday we talked about the project timeline and ", "", &sel, &lex), "en");
        assert_eq!(r.route("Yesterday we talked about the project timeline and mâine ", "", &sel, &lex), "en");
        assert_eq!(r.route("Yesterday we talked about the project timeline and mâine mergem ", "", &sel, &lex), "ro");

        // Sentence boundary immediately lets a new English sentence flip back to EN.
        assert_eq!(r.route("Ne vedem mâine dimineață la birou. Can we ", "", &sel, &lex), "en");
    }

    #[test]
    fn empty_field_starts_primary_and_diagnostic_current_word_switches() {
        let lex = load_en_ro_lex();
        let sel = vec!["en".to_string(), "ro".to_string()];
        let mut r = LanguageRouter::new(Some("en"));

        assert_eq!(r.route("", "", &sel, &lex), "en");
        assert_eq!(r.route("", "mulțumesc", &sel, &lex), "ro");
        // Reset on new empty field returns to primary.
        r.reset(Some("en"));
        assert_eq!(r.route("", "", &sel, &lex), "en");
        assert_eq!(r.route("", "hello", &sel, &lex), "en");
    }

    #[test]
    fn sync_selected_drops_deselected_sticky() {
        let mut r = LanguageRouter::new(Some("ro"));
        r.sync_selected(&["en".to_string(), "fr".to_string()]);
        assert_eq!(r.active(), Some("en"));
    }
}
