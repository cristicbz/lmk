//! Tokenizer parity with HF `tokenizers` (fixtures in `tests/fixtures/tokenizer.json.gz`,
//! generated via `python -m lmkconv.tokfix fixtures` in `tools/lmkconv`): explicit edge cases
//! and FNV-1a digests across lexicon word forms.
//!
//! Needs `tokenizer.bin` (`models/qwen3-asr-0.6b/`, built by `lmkconv convert`, or
//! `LMK_MODEL_DIR`); skipped with a message when it is missing.

use std::io::Read;
use std::path::PathBuf;

use lmk_model::Tokenizer;
use serde_json::Value;

const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01B3;

fn fnv_ids(mut h: u64, ids: &[u32]) -> u64 {
    for &i in ids.iter().chain(std::iter::once(&u32::MAX)) {
        for b in i.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    h
}

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn model_dir() -> PathBuf {
    std::env::var_os("LMK_MODEL_DIR").map_or_else(|| repo().join("models/qwen3-asr-0.6b"), PathBuf::from)
}

fn load() -> Option<Tokenizer> {
    let p = model_dir().join("tokenizer.bin");
    if let Ok(b) = std::fs::read(&p) {
        Some(Tokenizer::from_bytes(&b).expect("valid tokenizer.bin"))
    } else {
        eprintln!("SKIPPED: {} not found (run `uv run lmkconv convert` in tools/lmkconv)", p.display());
        None
    }
}

fn fixtures() -> Value {
    let f = std::fs::File::open(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tokenizer.json.gz"))
        .unwrap();
    let mut s = String::new();
    flate2::read::GzDecoder::new(f).read_to_string(&mut s).unwrap();
    serde_json::from_str(&s).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| u32::try_from(x.as_u64().unwrap()).unwrap()).collect()
}

#[test]
fn explicit_cases_match_hf() {
    let Some(tk) = load() else { return };
    let fx = fixtures();
    let cases = fx["cases"].as_array().unwrap();
    let mut bad = 0;
    let mut out = Vec::new();
    for c in cases {
        let text = c["text"].as_str().unwrap();
        let want = ids(&c["ids"]);
        let got = tk.encode(text);
        if got != want {
            bad += 1;
            if bad <= 10 {
                eprintln!("MISMATCH {text:?}\n  want {want:?}\n  got  {got:?}");
            }
        }
        // HF default (special tokens matched)
        let want_sp = c.get("ids_special").map_or_else(|| want.clone(), ids);
        out.clear();
        tk.encode_into(text, true, &mut out);
        if out != want_sp {
            bad += 1;
            if bad <= 10 {
                eprintln!("MISMATCH (special) {text:?}\n  want {want_sp:?}\n  got  {out:?}");
            }
        }
        // decoding round-trips the (NFC-normalised) text when no added token is involved
        if !want.iter().any(|&i| tk.is_added(i)) {
            let dec = tk.decode_bytes(&got);
            let nfc: String = unicode_nfc(text);
            assert_eq!(dec, nfc.as_bytes(), "decode {text:?}");
        }
    }
    assert_eq!(bad, 0, "{bad} of {} cases differ", 2 * cases.len());
    eprintln!("{} cases x 2 modes match", cases.len());
}

fn unicode_nfc(s: &str) -> String {
    use unicode_normalization::UnicodeNormalization;
    s.nfc().collect()
}

#[test]
fn lexicon_words_match_hf() {
    let Some(tk) = load() else { return };
    let fx = fixtures();
    let chunk = usize::try_from(fx["chunk"].as_u64().unwrap()).unwrap();
    let mut words_total = 0;
    let mut bad_chunks = Vec::new();
    for (lang, v) in fx["lexicon"].as_object().unwrap() {
        let f = std::fs::File::open(repo().join(format!("shared/lexicon/{lang}.tsv.gz"))).unwrap();
        let mut s = String::new();
        flate2::read::GzDecoder::new(f).read_to_string(&mut s).unwrap();
        let words: Vec<&str> =
            s.lines().filter(|l| !l.trim().is_empty()).map(|l| l.split('\t').next().unwrap()).collect();
        assert_eq!(words.len() as u64, v["words"].as_u64().unwrap(), "{lang}: lexicon changed");
        words_total += words.len();
        for (form, hashes) in v["forms"].as_object().unwrap() {
            let hashes: Vec<&str> = hashes.as_array().unwrap().iter().map(|h| h.as_str().unwrap()).collect();
            for (ci, ws) in words.chunks(chunk).enumerate() {
                let mut h = FNV_OFFSET;
                for w in ws {
                    let cap: String = {
                        let mut c = w.chars();
                        c.next().map_or_default(|f| f.to_uppercase().chain(c).collect())
                    };
                    let text = match form.as_str() {
                        "w" => w.to_string(),
                        "sw" => format!(" {w}"),
                        "W" => cap,
                        "sW" => format!(" {cap}"),
                        f => panic!("form {f}"),
                    };
                    h = fnv_ids(h, &tk.encode(&text));
                }
                if format!("{h:016x}") != hashes[ci] {
                    bad_chunks.push(format!("{lang}/{form}/chunk {ci}"));
                }
            }
        }
    }
    assert!(bad_chunks.is_empty(), "{} chunks differ: {:?}", bad_chunks.len(), &bad_chunks[..bad_chunks.len().min(20)]);
    eprintln!("{words_total} lexicon words x 4 forms match");
}
