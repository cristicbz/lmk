//! Tuning knobs, validated schema patches, and prompt header styles.

use serde::Deserialize;

use crate::align::Penalties;
pub use crate::lexicon::HeaderStyle;

/// Prediction, alignment, and autocorrect configuration parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// Penalty for a case mismatch (`a` vs `A`).
    pub case_penalty: f64,
    /// Penalty for a diacritic difference (`e` vs `é`).
    pub accent_penalty: f64,
    /// Penalty per skipped target character.
    pub skip_char: f64,
    /// Penalty per extra stray tap.
    pub extra_tap: f64,
    /// Penalty for adjacent character transposition.
    pub transpose: f64,
    /// Penalty for doubled or omitted repeated letter.
    pub double_letter: f64,
    /// Penalty for vowel-to-vowel substitution.
    pub vowel: f64,
    /// Extra penalty when the first character is edited.
    pub first_edit: f64,
    /// Penalty for skipping an apostrophe or hyphen.
    pub apostrophe: f64,
    /// Penalty per completion char after all taps are consumed.
    pub tail_char: f64,
    /// Base log-score margin required for autocorrect.
    pub autocorrect_margin: f64,
    /// Added margin required when the typed literal is in a selected lexicon.
    pub known_margin: f64,
    /// Margin reduction for accent/apostrophe/misspelling candidates.
    pub unknown_bonus: f64,
    /// Added margin when replacing a known capitalised mid-sentence word.
    pub name_margin: f64,
    /// Minimum ppm frequency to treat a word as known in a lexicon.
    pub known_ppm: f64,
    /// A capitalised mid-sentence literal (a name) rarer than this is never replaced.
    pub name_ppm: f64,
    /// Frequency threshold (ppm) below which a literal counts as rare.
    pub rare_ppm: f64,
    /// Frequency ratio required for misspelling bonus.
    pub dominance: f64,
    /// Frequency ratio required for accent bonus.
    pub accent_dominance: f64,
    /// Minimum surplus gap over the runner-up correction.
    pub runner_up: f64,
    /// Minimum word-boundary probability for non-literal strip suggestions.
    pub min_end_prob: f64,
    /// Suggestions that are no lexicon word need a total within this of the best one.
    pub junk_margin: f64,
    /// Minimum LM log-prob for autocorrect eligibility.
    pub autocorrect_min_lm: f64,
    /// Added autocorrect margin when there is no prior letter context.
    pub no_context_margin: f64,
    /// Maximum candidate rank eligible for autocorrect (`0` means shown `n` only).
    pub autocorrect_depth: usize,
    /// Required margin for a literal in no selected lexicon and not a word of the context
    /// (may be negative); `>= predict::OOV_MARGIN_OFF` turns the rule off.
    pub oov_margin: f64,
    /// Frequency dominance ratio triggering `oov_margin` on rare literals (`0` = off).
    pub typo_dominance: f64,
    /// Prompt header mode prepended ahead of editor context.
    pub header_style: HeaderStyle,
    /// Active beam search width.
    pub beams: usize,
    /// Per-step LM token expansion budget.
    pub topk: usize,
    /// Maximum subword tokens per predicted word.
    pub max_word_tokens: usize,
    /// Tap-aware proposal count per beam.
    pub tap_topk: usize,
    /// Edit-aware proposal count per beam.
    pub edit_topk: usize,
    /// Top LM token pool scanned by edit-aware DP proposals.
    pub edit_pool: usize,
    /// Number of complete-word early slots kept per beam step.
    pub word_slots: usize,
    /// Optimistic spatial cost estimate per unconsumed tap.
    pub future_tap: f64,
    /// Minimum beams reserved for forced decoding of the literal keystrokes.
    pub literal_beams: usize,
    /// Beam pruning log-score window behind the best beam.
    pub prune_margin: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            case_penalty: -2.0,
            accent_penalty: -0.5,
            skip_char: -5.0,
            extra_tap: -5.0,
            transpose: -3.5,
            double_letter: -1.5,
            vowel: -2.5,
            first_edit: -2.0,
            apostrophe: -0.5,
            tail_char: 0.0,
            autocorrect_margin: 0.5,
            known_margin: 2.0,
            unknown_bonus: 1.5,
            name_margin: 3.0,
            known_ppm: 0.01,
            name_ppm: 0.5,
            rare_ppm: 2.0,
            dominance: 20.0,
            accent_dominance: 3.0,
            runner_up: 0.0,
            min_end_prob: 0.1,
            junk_margin: 6.0,
            autocorrect_min_lm: -99.0,
            no_context_margin: 1.0,
            autocorrect_depth: 0,
            oov_margin: -2.0,
            typo_dominance: 0.0,
            header_style: HeaderStyle::Native,
            beams: 16,
            topk: 32,
            max_word_tokens: 8,
            tap_topk: 16,
            edit_topk: 16,
            edit_pool: 1024,
            word_slots: 8,
            future_tap: -1.5,
            literal_beams: 4,
            prune_margin: 10.0,
        }
    }
}

/// Schema-checked partial override of [`Params`] matching the [`Params`] fields of the same name.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamsPatch {
    /// Override for [`Params::case_penalty`].
    pub case_penalty: Option<f64>,
    /// Override for [`Params::accent_penalty`].
    pub accent_penalty: Option<f64>,
    /// Override for [`Params::skip_char`].
    pub skip_char: Option<f64>,
    /// Override for [`Params::extra_tap`].
    pub extra_tap: Option<f64>,
    /// Override for [`Params::transpose`].
    pub transpose: Option<f64>,
    /// Override for [`Params::double_letter`].
    pub double_letter: Option<f64>,
    /// Override for [`Params::vowel`].
    pub vowel: Option<f64>,
    /// Override for [`Params::first_edit`].
    pub first_edit: Option<f64>,
    /// Override for [`Params::apostrophe`].
    pub apostrophe: Option<f64>,
    /// Override for [`Params::tail_char`].
    pub tail_char: Option<f64>,
    /// Override for [`Params::future_tap`].
    pub future_tap: Option<f64>,
    /// Override for [`Params::autocorrect_margin`].
    pub autocorrect_margin: Option<f64>,
    /// Override for [`Params::known_margin`].
    pub known_margin: Option<f64>,
    /// Override for [`Params::unknown_bonus`].
    pub unknown_bonus: Option<f64>,
    /// Override for [`Params::name_margin`].
    pub name_margin: Option<f64>,
    /// Override for [`Params::known_ppm`].
    pub known_ppm: Option<f64>,
    /// Override for [`Params::name_ppm`].
    pub name_ppm: Option<f64>,
    /// Override for [`Params::rare_ppm`].
    pub rare_ppm: Option<f64>,
    /// Override for [`Params::dominance`].
    pub dominance: Option<f64>,
    /// Override for [`Params::accent_dominance`].
    pub accent_dominance: Option<f64>,
    /// Override for [`Params::runner_up`].
    pub runner_up: Option<f64>,
    /// Override for [`Params::min_end_prob`].
    pub min_end_prob: Option<f64>,
    /// Override for [`Params::junk_margin`].
    pub junk_margin: Option<f64>,
    /// Override for [`Params::autocorrect_min_lm`].
    pub autocorrect_min_lm: Option<f64>,
    /// Override for [`Params::no_context_margin`].
    pub no_context_margin: Option<f64>,
    /// Override for [`Params::oov_margin`].
    pub oov_margin: Option<f64>,
    /// Override for [`Params::typo_dominance`].
    pub typo_dominance: Option<f64>,
    /// Override for [`Params::header_style`].
    pub header_style: Option<HeaderStyle>,
    /// Override for [`Params::beams`].
    pub beams: Option<usize>,
    /// Override for [`Params::topk`].
    pub topk: Option<usize>,
    /// Override for [`Params::max_word_tokens`].
    pub max_word_tokens: Option<usize>,
    /// Override for [`Params::edit_topk`].
    pub edit_topk: Option<usize>,
    /// Override for [`Params::edit_pool`].
    pub edit_pool: Option<usize>,
    /// Override for [`Params::word_slots`].
    pub word_slots: Option<usize>,
    /// Override for [`Params::autocorrect_depth`].
    pub autocorrect_depth: Option<usize>,
}

impl Params {
    /// Alignment penalties derived from the knobs.
    pub fn penalties(&self) -> Penalties {
        Penalties {
            case: self.case_penalty,
            accent: self.accent_penalty,
            skip_char: self.skip_char,
            extra_tap: self.extra_tap,
            transpose: self.transpose,
            future_tap: self.future_tap,
            double_letter: self.double_letter,
            vowel: self.vowel,
            first_edit: self.first_edit,
            apostrophe: self.apostrophe,
            tail_char: self.tail_char,
        }
    }

    /// Clones `self`, overlays all `Some` fields in `patch`, and validates domain bounds.
    pub fn apply_patch(&self, patch: &ParamsPatch) -> Result<Self, String> {
        let mut next = self.clone();
        macro_rules! set_opt {
            ($($field:ident),+ $(,)?) => {
                $(if let Some(v) = patch.$field {
                    next.$field = v;
                })+
            };
        }
        set_opt!(
            case_penalty,
            accent_penalty,
            skip_char,
            extra_tap,
            transpose,
            double_letter,
            vowel,
            first_edit,
            apostrophe,
            tail_char,
            future_tap,
            autocorrect_margin,
            known_margin,
            unknown_bonus,
            name_margin,
            known_ppm,
            name_ppm,
            rare_ppm,
            dominance,
            accent_dominance,
            runner_up,
            min_end_prob,
            junk_margin,
            autocorrect_min_lm,
            no_context_margin,
            oov_margin,
            typo_dominance,
            header_style,
            beams,
            topk,
            max_word_tokens,
            edit_topk,
            edit_pool,
            word_slots,
            autocorrect_depth,
        );
        next.validate()?;
        Ok(next)
    }

    /// Verifies finiteness, non-positive penalty constraints, and integer bounds.
    pub fn validate(&self) -> Result<(), String> {
        for (name, val) in [
            ("case_penalty", self.case_penalty),
            ("accent_penalty", self.accent_penalty),
            ("skip_char", self.skip_char),
            ("extra_tap", self.extra_tap),
            ("transpose", self.transpose),
            ("double_letter", self.double_letter),
            ("vowel", self.vowel),
            ("first_edit", self.first_edit),
            ("apostrophe", self.apostrophe),
            ("tail_char", self.tail_char),
            ("future_tap", self.future_tap),
        ] {
            if !val.is_finite() {
                return Err(format!("param {name} must be finite"));
            }
            if val > 0.0 {
                return Err(format!("param {name} must be <= 0"));
            }
        }
        for (name, val) in [
            ("autocorrect_margin", self.autocorrect_margin),
            ("known_margin", self.known_margin),
            ("unknown_bonus", self.unknown_bonus),
            ("name_margin", self.name_margin),
            ("known_ppm", self.known_ppm),
            ("name_ppm", self.name_ppm),
            ("rare_ppm", self.rare_ppm),
            ("dominance", self.dominance),
            ("accent_dominance", self.accent_dominance),
            ("runner_up", self.runner_up),
            ("min_end_prob", self.min_end_prob),
            ("junk_margin", self.junk_margin),
            ("autocorrect_min_lm", self.autocorrect_min_lm),
            ("no_context_margin", self.no_context_margin),
            ("oov_margin", self.oov_margin),
            ("typo_dominance", self.typo_dominance),
        ] {
            if !val.is_finite() {
                return Err(format!("param {name} must be finite"));
            }
        }
        for (name, val, lo, hi) in [
            ("beams", self.beams, 1usize, 32usize),
            ("topk", self.topk, 1, 256),
            ("max_word_tokens", self.max_word_tokens, 1, 12),
            ("edit_topk", self.edit_topk, 0, 64),
            ("edit_pool", self.edit_pool, 16, 8192),
            ("word_slots", self.word_slots, 0, 8),
            ("autocorrect_depth", self.autocorrect_depth, 0, 20),
        ] {
            if !(lo..=hi).contains(&val) {
                return Err(format!("param {name} must be in [{lo}, {hi}]"));
            }
        }
        Ok(())
    }
}
