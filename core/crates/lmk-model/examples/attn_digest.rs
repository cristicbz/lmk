//! Digests of log-prob rows over long contexts (prefill blocks, a chained context, a decode
//! step with forked rows): compare builds after a change to the forward pass (the arithmetic
//! is deterministic, so the digests must not move unless the numerics changed).
//!
//!   cargo run --release -p lmk-model --example attn_digest -- <model dir>

use lmk_model::model::logprobs_digest;
use lmk_model::{LanguageModel, Qwen3Model};

fn main() {
    let dir = std::env::args().nth(1).expect("model dir");
    let bytes = std::fs::read(std::path::Path::new(&dir).join("model.lmq4")).expect("model.lmq4");
    let mut m = Qwen3Model::from_bytes(&bytes, 8).expect("model");
    let toks: Vec<u32> = (0..300).map(|i| 1000 + (i * 7919) % 50000).collect();
    let one = m.prefill(&toks, None);
    println!("prefill 300 (5 blocks): {:016x}", logprobs_digest(m.snapshot_logprobs(&one)));
    let mut chain = m.prefill(&toks[..100], None);
    for c in toks[100..].chunks(3) {
        chain = m.prefill(c, Some(&chain));
    }
    println!("chained 100 + 67 x 3: {:016x}", logprobs_digest(m.snapshot_logprobs(&chain)));
    m.begin(&chain);
    let a = m.step(&[0, 0, 0], &[11, 12, 13]).to_vec();
    let b = m.step(&[2, 0, 1, 1, 2], &[21, 22, 23, 24, 25]).to_vec();
    println!("decode 3 rows: {:016x}", logprobs_digest(&a));
    println!("decode 5 rows: {:016x}", logprobs_digest(&b));
}
