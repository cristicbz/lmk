//! Autocorrect margin and lexicon gate rules: context words count as known, out-of-lexicon
//! literals use `oov_margin`, eligibility depth widens candidates, and `explain_autocorrect`
//! agrees with `autocorrect`. (Reference fixture parity: tests/parity.rs.)

use lmk_core::align::{Aligner, Tap, TapSrc};
use lmk_core::lexicon::Language;
use lmk_core::predict::{AcGate, MarginRule, OOV_MARGIN_OFF, autocorrect, explain_autocorrect, finish, margin_rule};
use lmk_core::text::context_word;
use lmk_core::{Candidate, Lexicons, Params, ParamsPatch};

fn lex() -> Lexicons {
    let lang = Language {
        code: "en".into(),
        name: "English".into(),
        native: "English".into(),
        short: "EN".into(),
        has_lexicon: true,
        prompt: String::new(),
    };
    let mut lex = Lexicons::new(vec![lang], vec!["en".into()]);
    // 1M words: count = ppm
    lex.add("en", [("the", 600_000u64), ("weird", 100), ("wired", 50), ("meat", 40), ("meet", 200), ("of", 399_610)]);
    lex
}

fn taps(word: &str) -> Vec<Tap> {
    word.chars().map(|c| Tap::new(vec![(c, -0.1), ('x', -2.4)], TapSrc::Touch)).collect()
}

fn cand(text: &str, lm: f64, taps: &[Tap]) -> Candidate {
    let p = Params::default();
    let mut al = Aligner::new(taps, p.penalties()).unwrap();
    Candidate { text: text.into(), lead: String::new(), lm, spatial: al.spatial(text), full: al.full(text), end: 0.0 }
}

#[test]
fn context_words() {
    assert!(context_word("I met Kowalski yesterday. ", "kowalski"));
    assert!(context_word("'wierd' is how ", "wierd"));
    assert!(context_word("so-called wierd- ", "wierd"));
    assert!(context_word("it's wierd", "WIERD"));
    assert!(!context_word("wierdly enough ", "wierd"));
    assert!(!context_word("", "wierd"));
    assert!(!context_word("a b ", ""));
    // apostrophes and hyphens inside a word stay part of it
    assert!(context_word("don't stop ", "don't"));
    assert!(!context_word("don't stop ", "don"));
}

#[test]
fn oov_and_context_word_rules() {
    let lex = lex();
    let ts = taps("wierd");
    let lit = cand("wierd", -12.0, &ts);
    let weird = cand("weird", -6.0, &ts);
    let en = ["en"];
    // off: the misspelling bonus (unknown literal, target 20x more frequent)
    let mut p = Params { oov_margin: OOV_MARGIN_OFF, ..Params::default() };
    assert_eq!(margin_rule(1.0, "That is ", &lit, &weird, &en, "en", &p, &lex), (Some(0.5), MarginRule::Misspelling));
    // on: oov_margin, negative allowed, + no_context_margin at a text start
    p.oov_margin = -2.0;
    assert_eq!(margin_rule(1.0, "That is ", &lit, &weird, &en, "en", &p, &lex), (Some(-2.0), MarginRule::Oov));
    assert_eq!(margin_rule(2.0, "", &lit, &weird, &en, "en", &p, &lex), (Some(-1.0), MarginRule::Oov));
    // a word of the text is known: + known_margin
    assert_eq!(
        margin_rule(1.0, "He said wierd and ", &lit, &weird, &en, "en", &p, &lex),
        (Some(1.0 + p.known_margin), MarginRule::ContextWord)
    );
    // known literals are unchanged (meat -> meet)
    let ts2 = taps("meat");
    let (meat, meet) = (cand("meat", -9.0, &ts2), cand("meet", -5.0, &ts2));
    assert_eq!(
        margin_rule(1.0, "We should ", &meat, &meet, &en, "en", &p, &lex),
        (Some(1.0 + p.known_margin), MarginRule::Known)
    );
    // an unknown capitalised word mid-sentence is still never replaced
    let ts3 = taps("Wierd");
    let (lit3, c3) = (cand("Wierd", -12.0, &ts3), cand("Weird", -6.0, &ts3));
    assert_eq!(margin_rule(1.0, "That is ", &lit3, &c3, &en, "en", &p, &lex), (None, MarginRule::NameBlocked));
    // a negative margin corrects a literal whose total is higher, unless it is a context word
    let lit_better = Candidate { lm: weird.ac_total() - lit.full + 1.0, ..lit.clone() };
    assert!(lit_better.ac_total() > weird.ac_total());
    let ac = autocorrect("That is ", &ts, &p, &lit_better, std::slice::from_ref(&weird), &en, "en", &lex);
    assert_eq!(ac.map(|a| a.text), Some("weird".into()));
    let ac = autocorrect("wierd, that is ", &ts, &p, &lit_better, std::slice::from_ref(&weird), &en, "en", &lex);
    assert_eq!(ac, None);
}

#[test]
fn explain_matches_the_decision_and_depth_widens_it() {
    let lex = lex();
    let ts = taps("wierd");
    let lit = cand("wierd", -14.0, &ts);
    let cands =
        vec![cand("wierd", -14.0, &ts), cand("Wierd", -15.0, &ts), cand("wire", -7.0, &ts), cand("weird", -6.0, &ts)];
    let p = Params { oov_margin: -1.0, ..Params::default() };
    let ex = explain_autocorrect("That is ", &ts, &p, &lit, &cands, &["en"], "en", &lex);
    assert_eq!(ex[0].gate, Some(AcGate::Literal));
    assert_eq!(ex[1].gate, Some(AcGate::Literal));
    assert_eq!(ex[3].rule, Some(MarginRule::Oov));
    assert_eq!(ex[3].need, Some(-1.0));
    assert!((ex[3].margin - (cands[3].ac_total() - lit.ac_total())).abs() < 1e-12);
    // the n = 3 shown exclude weird: no correction; depth 4 lets it win (finish)
    let mut sorted = cands.clone();
    sorted.sort_by(|a, b| b.total().partial_cmp(&a.total()).unwrap());
    let shown_last = sorted.iter().position(|c| c.text == "weird").unwrap();
    let n = shown_last; // weird is just below the strip
    if n >= 1 {
        let got = finish("That is ", &ts, n, &p, &["en"], &lex, &sorted, Some(&lit)).unwrap();
        assert!(got.autocorrect.as_ref().is_none_or(|a| a.text != "weird"), "{got:?}");
        let deep = Params { autocorrect_depth: n + 1, ..p.clone() };
        let got = finish("That is ", &ts, n, &deep, &["en"], &lex, &sorted, Some(&lit)).unwrap();
        assert_eq!(got.shown.len(), n, "the strip is unchanged");
        assert_eq!(got.autocorrect.map(|a| a.text), Some("weird".into()));
    }
}

/// Rare lexicon word handling (full lexicons down to 0.02 ppm): a rare word of the lexicon is
/// known (kept unless the evidence is clear), a rare spelling of a much more frequent word keeps
/// the misspelling bonus, one `typo_dominance`× rarer than its target gets the out-of-lexicon
/// margin (a typo the lists kept), and a capitalised mid-sentence literal rarer than `name_ppm` is
/// never replaced.
#[test]
fn rare_lexicon_words() {
    let lang = Language {
        code: "ro".into(),
        name: "Romanian".into(),
        native: "Română".into(),
        short: "RO".into(),
        has_lexicon: true,
        prompt: String::new(),
    };
    let mut lex = Lexicons::new(vec![lang], vec!["ro".into()]);
    // 10M words: count / 10 = ppm (Dunlap + dunlap merge: 0.3 ppm)
    lex.add(
        "ro",
        [
            ("scumpesc", 1u64),
            ("scopesc", 0),
            ("cumpăr", 500),
            ("cu", 50_000),
            ("Dunlap", 2),
            ("dunlap", 1),
            ("de", 9_949_496),
        ],
    );
    let ro = ["ro"];
    let p = Params::default();
    assert_eq!((p.known_ppm, p.name_ppm, p.typo_dominance), (0.01, 0.5, 0.0));
    let ts = taps("scumpesc");
    let lit = cand("scumpesc", -14.0, &ts);
    // scumpesc (0.1 ppm) is a known word: + known_margin, not the out-of-lexicon margin
    let scopesc = cand("scopesc", -9.0, &ts);
    assert_eq!(
        margin_rule(0.5, "Nu se ", &lit, &scopesc, &ro, "ro", &p, &lex),
        (Some(0.5 + p.known_margin), MarginRule::Known)
    );
    // ... unless it is the rare spelling of a much more frequent word (cumpăr: 50 ppm, 500x)
    let cumpar = cand("cumpăr", -5.0, &ts);
    assert_eq!(margin_rule(0.5, "Nu se ", &lit, &cumpar, &ro, "ro", &p, &lex), (Some(0.5), MarginRule::Misspelling));
    // typo_dominance (off by default): a typo the lexicon kept, its target typo_dominance x more
    // frequent (cu: 5,000 ppm, 50,000x), needs the out-of-lexicon margin
    let cu = cand("cu", -5.0, &ts);
    assert_eq!(margin_rule(0.5, "Nu se ", &lit, &cu, &ro, "ro", &p, &lex), (Some(0.5), MarginRule::Misspelling));
    let td = Params { typo_dominance: 1_000.0, ..Params::default() };
    assert_eq!(margin_rule(0.5, "Nu se ", &lit, &cu, &ro, "ro", &td, &lex), (Some(-2.0), MarginRule::Typo));
    assert_eq!(margin_rule(0.5, "", &lit, &cu, &ro, "ro", &td, &lex), (Some(-1.0), MarginRule::Typo));
    assert_eq!(margin_rule(0.5, "Nu se ", &lit, &cumpar, &ro, "ro", &td, &lex), (Some(0.5), MarginRule::Misspelling));
    let pt = Params { typo_dominance: 400.0, ..Params::default() };
    assert_eq!(margin_rule(0.5, "Nu se ", &lit, &cumpar, &ro, "ro", &pt, &lex), (Some(-2.0), MarginRule::Typo));
    // a higher known_ppm (the old default was 0.1, for lexicons down to ~0.3 ppm): scumpesc
    // counts as out of lexicon
    let pk = Params { known_ppm: 0.2, ..Params::default() };
    assert_eq!(margin_rule(0.5, "Nu se ", &lit, &scopesc, &ro, "ro", &pk, &lex), (Some(-2.0), MarginRule::Oov));
    // a name in the lexicon (0.3 ppm < name_ppm) is never replaced mid-sentence; name_ppm 0.1
    // lets it be, with + name_margin
    let tn = taps("Dunlap");
    let (dunlap, dunbar) = (cand("Dunlap", -14.0, &tn), cand("Dunbar", -6.0, &tn));
    assert_eq!(margin_rule(0.5, "Poster de ", &dunlap, &dunbar, &ro, "ro", &p, &lex), (None, MarginRule::NameBlocked));
    let pn = Params { name_ppm: 0.1, ..Params::default() };
    assert_eq!(
        margin_rule(0.5, "Poster de ", &dunlap, &dunbar, &ro, "ro", &pn, &lex),
        (Some(0.5 + p.name_margin), MarginRule::Name)
    );
    // overrides: the new knobs are per-request params
    let o = Params::default()
        .apply_patch(&ParamsPatch {
            typo_dominance: Some(300.0),
            name_ppm: Some(0.2),
            known_ppm: Some(0.1),
            ..Default::default()
        })
        .unwrap();
    assert_eq!((o.typo_dominance, o.name_ppm, o.known_ppm), (300.0, 0.2, 0.1));
}
